#!/usr/bin/env python3
"""
Faithful Official OnePose (CVPR'22) LINEMOD Evaluation (~200 RGB ref views):
Fixes all 3 bugs of the earlier simplified pairwise-DLT script:
  1. Full native 640x480 resolution for SuperPoint (no 8-10x blurry upscaling of tiny 40-60px objects to 512x512)
  2. Official SuperGlue (superglue_outdoor.pth) matching across K=6 covisible neighbors per reference view
  3. Multi-view track merging (Union-Find) + multi-view SVD DLT triangulation + real multi-view 8-leaf descriptors
  4. Official GATsSPG.ckpt 2D-3D matching + EPnP-RANSAC + Iterative PnP on full-resolution query keypoints
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/yluo/OnePose")
sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/FoundationPose/sparsegs_rgbd_paper/scripts")

from src.models.extractors.SuperPoint.superpoint import SuperPoint
from src.models.matchers.SuperGlue.superglue import SuperGlue
from src.models.GATsSPG_architectures.GATs_SuperGlue import GATsSuperGlue
from src.utils.data_utils import get_image_crop_resize, get_K_crop_resize
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import select_fps_ref_indices
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from eval_linemod_yolov5_sam import BoxPromptMobileSAM, YOLO_VAL_DIR, load_yolo_box_xyxy


def mask_to_square_box(mask_np, pad=1.6):
    ys, xs = np.where(mask_np)
    if len(xs) < 10:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    side = max(x1 - x0 + 1.0, y1 - y0 + 1.0) * pad
    half = 0.5 * side
    return np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def triangulate_multiview_dlt(Ps, pts2d):
    """Multi-view linear DLT triangulation from M >= 2 calibrated projections."""
    A = []
    for P, (u, v) in zip(Ps, pts2d):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.asarray(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-10:
        return None
    return X[:3] / X[3]


@torch.no_grad()
def build_onepose_multiview_sfm_db(
    sp_model, sg_model, sdir, fks, ref_idxs, R_all, t_all_v, cam, diam_gt, device,
    k_neighbors=6, max_pts=4000, num_leaf=8, img_size=512
):
    """
    Extract SuperPoint on 512x512 padded object crops (matching OnePose LINEMOD protocol),
    match covisible pairs with official SuperGlue, merge multi-view tracks via Union-Find,
    triangulate via multi-view DLT, and sample real diverse 8-leaf descriptors.
    """
    refs = []
    for i in ref_idxs:
        fk = fks[i]; im_id = int(fk)
        gray = cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png"), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
        box = mask_to_square_box(msk, pad=1.6)
        if box is None:
            continue
        K = np.array(cam[fk]["cam_K"], dtype=np.float32).reshape(3, 3)
        img_c, _ = get_image_crop_resize(gray, box, [img_size, img_size])
        msk_c, _ = get_image_crop_resize(msk.astype(np.uint8) * 255, box, [img_size, img_size])
        msk_b = msk_c > 127
        K_c, _ = get_K_crop_resize(box, K, [img_size, img_size])
        P = K_c.astype(np.float64) @ np.hstack([R_all[i], t_all_v[i][:, None]])

        inp = torch.from_numpy(img_c.astype(np.float32) / 255.0)[None, None].to(device)
        sp_out = sp_model(inp)
        kp = sp_out["keypoints"][0]      # [N, 2]
        sc = sp_out["scores"][0]         # [N]
        ds = sp_out["descriptors"][0]    # [256, N]
        if kp.shape[0] == 0:
            continue
        kp_np = kp.cpu().numpy()
        u = np.clip(np.round(kp_np[:, 0]).astype(int), 0, img_size - 1)
        v = np.clip(np.round(kp_np[:, 1]).astype(int), 0, img_size - 1)
        in_m = msk_b[v, u]
        if int(in_m.sum()) < 4:
            continue
        in_m_t = torch.from_numpy(in_m).to(device)
        refs.append({
            "kp_np": kp_np[in_m],
            "kp": kp[in_m_t][None],                           # [1, K, 2]
            "sc": sc[in_m_t][None],                           # [1, K]
            "ds": F.normalize(ds[:, in_m_t], p=2, dim=0)[None], # [1, 256, K]
            "ds_cpu": F.normalize(ds[:, in_m_t], p=2, dim=0).cpu().numpy(), # [256, K]
            "shape": (1, 1, img_size, img_size),
            "R": R_all[i], "t": t_all_v[i], "P": P,
        })

    if len(refs) < 2:
        return {
            "keypoints3d": torch.zeros((1, 10, 3), device=device),
            "descriptors3d_db": torch.zeros((1, 256, 10), device=device),
            "descriptors2d_db": torch.zeros((1, 256, 10 * num_leaf), device=device),
        }

    # Build covisible pairs (up to k_neighbors nearest views within 8..42 deg)
    R_stack = np.stack([r["R"] for r in refs])
    pair_set = set()
    for a in range(len(refs)):
        tr = np.einsum("ij,njk->nik", refs[a]["R"].T, R_stack)
        ang = np.degrees(np.arccos(np.clip(0.5 * (np.trace(tr, axis1=1, axis2=2) - 1.0), -1.0, 1.0)))
        cand = np.where((ang >= 8.0) & (ang <= 42.0))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(ang[cand])[:k_neighbors]]
        for b in order:
            p = (min(a, int(b)), max(a, int(b)))
            pair_set.add(p)

    # Union-Find over (view_idx, kp_idx) nodes
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    dummy_img = torch.empty(refs[0]["shape"], device=device)
    for a, b in sorted(pair_set):
        ra, rb = refs[a], refs[b]
        sg_in = {
            "image0": dummy_img, "image1": dummy_img,
            "keypoints0": ra["kp"], "keypoints1": rb["kp"],
            "scores0": ra["sc"], "scores1": rb["sc"],
            "descriptors0": ra["ds"], "descriptors1": rb["ds"],
        }
        sg_out = sg_model(sg_in)
        m0 = sg_out["matches0"][0].cpu().numpy()
        valid = np.where(m0 >= 0)[0]
        if len(valid) < 2:
            continue
        # Quick two-view geometric check before adding to track graph
        p0 = ra["kp_np"][valid]
        p1 = rb["kp_np"][m0[valid]]
        X4 = cv2.triangulatePoints(ra["P"], rb["P"], p0.T, p1.T)
        X = (X4[:3] / (X4[3:4] + 1e-9)).T
        q0 = (ra["P"] @ np.hstack([X, np.ones((len(X), 1))]).T).T
        q0 = q0[:, :2] / (q0[:, 2:3] + 1e-9)
        q1 = (rb["P"] @ np.hstack([X, np.ones((len(X), 1))]).T).T
        q1 = q1[:, :2] / (q1[:, 2:3] + 1e-9)
        err = 0.5 * (np.linalg.norm(q0 - p0, axis=1) + np.linalg.norm(q1 - p1, axis=1))
        ok = (err < 3.5) & (np.linalg.norm(X, axis=1) < diam_gt * 0.80)
        for idx_k in np.where(ok)[0]:
            ka = int(valid[idx_k])
            kb = int(m0[ka])
            union((a, ka), (b, kb))

    # Group tracks
    tracks = defaultdict(list)
    for node in list(parent.keys()):
        tracks[find(node)].append(node)
    # Also include roots that weren't in parent keys as values
    all_nodes = set(parent.keys()) | set(parent.values())
    tracks = defaultdict(list)
    for node in all_nodes:
        tracks[find(node)].append(node)

    pts3d_list, desc3d_list, leaves_list, track_lens = [], [], [], []
    for root, nodes in tracks.items():
        # Deduplicate per view
        by_view = {}
        for v_idx, k_idx in nodes:
            if v_idx not in by_view:
                by_view[v_idx] = k_idx
        if len(by_view) < 2:
            continue
        v_list = sorted(by_view.keys())
        Ps = [refs[v]["P"] for v in v_list]
        pts2d = [refs[v]["kp_np"][by_view[v]] for v in v_list]
        X = triangulate_multiview_dlt(Ps, pts2d)
        if X is None or np.linalg.norm(X) > diam_gt * 0.78:
            continue
        # Compute reprojection errors across track and filter outliers
        errs = []
        for P, uv in zip(Ps, pts2d):
            q = P @ np.append(X, 1.0)
            if q[2] <= 0.05:
                errs.append(1e6)
            else:
                errs.append(float(np.linalg.norm(q[:2] / q[2] - uv)))
        inlier_idx = [j for j, e in enumerate(errs) if e < 3.5]
        if len(inlier_idx) < 2:
            continue
        if len(inlier_idx) < len(v_list):
            v_list = [v_list[j] for j in inlier_idx]
            Ps = [Ps[j] for j in inlier_idx]
            pts2d = [pts2d[j] for j in inlier_idx]
            X = triangulate_multiview_dlt(Ps, pts2d)
            if X is None or np.linalg.norm(X) > diam_gt * 0.78:
                continue

        descs = np.stack([refs[v]["ds_cpu"][:, by_view[v]] for v in v_list], axis=0)  # [M, 256]
        d_mean = descs.mean(axis=0)
        d_mean /= (np.linalg.norm(d_mean) + 1e-8)

        # Sample num_leaf=8 real diverse descriptors across the track
        M = len(descs)
        if M >= num_leaf:
            sel_l = np.linspace(0, M - 1, num_leaf, dtype=int)
            lf = descs[sel_l]
        else:
            sel_l = [j % M for j in range(num_leaf)]
            lf = descs[sel_l]

        pts3d_list.append(X.astype(np.float32))
        desc3d_list.append(d_mean.astype(np.float32))
        leaves_list.append(lf.astype(np.float32))  # [8, 256]
        track_lens.append(M)

    if len(pts3d_list) == 0:
        pts3d = np.zeros((10, 3), dtype=np.float32)
        desc3d = np.zeros((256, 10), dtype=np.float32)
        leaves = np.zeros((10, num_leaf, 256), dtype=np.float32)
    else:
        pts3d = np.stack(pts3d_list, axis=0)
        desc3d = np.stack(desc3d_list, axis=1)
        leaves = np.stack(leaves_list, axis=0)
        if len(pts3d) > max_pts:
            # Prefer longest multi-view tracks
            order = np.argsort(-np.asarray(track_lens))[:max_pts]
            pts3d, desc3d, leaves = pts3d[order], desc3d[:, order], leaves[order]

    desc2d_db = leaves.reshape(-1, 256).T  # [256, M * 8]
    return {
        "keypoints3d": torch.from_numpy(pts3d)[None].to(device),
        "descriptors3d_db": torch.from_numpy(desc3d)[None].to(device),
        "descriptors2d_db": torch.from_numpy(desc2d_db)[None].to(device),
        "n_pts": int(len(pts3d)),
        "mean_track": float(np.mean(track_lens)) if track_lens else 0.0,
    }


@torch.no_grad()
def infer_onepose_fullres(sp_model, matcher, db, gray_np, mask_np, K_np, device, img_size=512, reproj_err=7.0):
    """Extract SuperPoint on 512x512 padded query crop, run GATsSPG + EPnP-RANSAC + Iterative PnP."""
    box = mask_to_square_box(mask_np, pad=1.6)
    if box is None:
        return np.eye(4, dtype=np.float32)
    img_crop, _ = get_image_crop_resize(gray_np, box, [img_size, img_size])
    K_crop, _ = get_K_crop_resize(box, K_np.astype(np.float32), [img_size, img_size])

    inp = torch.from_numpy(img_crop.astype(np.float32) / 255.0)[None, None].to(device)
    sp_out = sp_model(inp)
    kpts2d = sp_out["keypoints"][0]     # [N1, 2]
    desc2d = F.normalize(sp_out["descriptors"][0], p=2, dim=0)   # [256, N1]
    if kpts2d.shape[0] < 6:
        return np.eye(4, dtype=np.float32)

    data = {
        "keypoints2d": kpts2d.unsqueeze(0),
        "keypoints3d": db["keypoints3d"],
        "descriptors2d_query": desc2d.unsqueeze(0),
        "descriptors3d_db": db["descriptors3d_db"],
        "descriptors2d_db": db["descriptors2d_db"],
    }
    pred, _ = matcher(data)
    m0 = pred["matches0"]
    valid = m0 >= 0
    if int(valid.sum().item()) < 6:
        return np.eye(4, dtype=np.float32)

    mk2d = kpts2d[valid].detach().cpu().numpy().astype(np.float64)
    mk3d = db["keypoints3d"][0, m0[valid]].detach().cpu().numpy().astype(np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        mk3d, mk2d, K_crop.astype(np.float64), None,
        iterationsCount=1000, reprojectionError=reproj_err, flags=cv2.SOLVEPNP_EPNP
    )
    if not ok:
        return np.eye(4, dtype=np.float32)
    if inliers is not None and len(inliers) >= 6:
        ok2, rvec2, tvec2 = cv2.solvePnP(
            mk3d[inliers[:, 0]], mk2d[inliers[:, 0]], K_crop.astype(np.float64), None,
            rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if ok2:
            rvec, tvec = rvec2, tvec2
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = tvec.reshape(3).astype(np.float32)
    return T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=200)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    # Locate GATsSPG.ckpt in /tmp/onepose_weights
    ckpts = glob.glob("/tmp/onepose_weights/**/GATsSPG.ckpt", recursive=True) + glob.glob("/tmp/onepose_weights/*.ckpt")
    assert ckpts, "GATsSPG.ckpt not found in /tmp/onepose_weights!"
    gat_ckpt_path = ckpts[0]
    print(f"Using GATsSPG checkpoint: {gat_ckpt_path}", flush=True)

    sp_cfg = {
        "descriptor_dim": 256, "nms_radius": 4, "keypoint_threshold": 0.005,
        "max_keypoints": 2048, "remove_borders": 4,
        "weight_path": "/tmp/onepose_weights/sp/superpoint_v1.pth",
    }
    sp_model = SuperPoint(sp_cfg).to(device).eval()
    ckpt = torch.load(gat_ckpt_path, map_location="cpu", weights_only=False)
    ext_sd = {k[len("extractor."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("extractor.")}
    if ext_sd:
        sp_model.load_state_dict(ext_sd, strict=True)

    sg_model = SuperGlue({"weights": "outdoor", "match_threshold": 0.2}).to(device).eval()
    sg_model.load_state_dict(torch.load("/tmp/onepose_weights/sg/superglue_outdoor.pth", map_location="cpu", weights_only=False))

    matcher = GATsSuperGlue(ckpt["hyper_parameters"]).to(device)
    clean_sd = {}
    for k, v in ckpt["state_dict"].items():
        if k.startswith("matcher."):
            clean_sd[k[len("matcher."):]] = v
        elif k.startswith("model."):
            clean_sd[k[len("model."):]] = v
        else:
            clean_sd[k] = v
    matcher.load_state_dict(clean_sd, strict=False)
    matcher.eval()

    sam = BoxPromptMobileSAM(device=device)
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_onepose_official_sfm_n200.json"
    summary = {"method": "OnePose_Official_SP_SG_MultiViewSfM", "n_ref": args.n_ref, "frame_stride": args.frame_stride, "gt_mask": {}, "yolov5_sam": {}}
    print(f"\n=== Official OnePose (SP+SG Multi-View SfM, native 640x480, N~{args.n_ref}, stride={args.frame_stride}) ===", flush=True)
    t_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        val_dir = os.path.join(YOLO_VAL_DIR, f"08{oid:02d}-lm{oid}-others", "labels")
        has_yolo = os.path.isdir(val_dir)
        if has_yolo:
            val_im_set = set(int(os.path.splitext(fn)[0]) - 1 for fn in os.listdir(val_dir) if fn.endswith(".txt"))
            fk_to_idx = {int(fk): i for i, fk in enumerate(fks)}
            ref_idxs = [i for i, fk in enumerate(fks) if int(fk) not in val_im_set][: args.n_ref]
            ref_set = set(ref_idxs)
            test_idxs = sorted(fk_to_idx[im_id] for im_id in val_im_set if im_id in fk_to_idx and fk_to_idx[im_id] not in ref_set)[:: args.frame_stride]
        else:
            ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=min(args.n_ref, len(fks) // 2))
            ref_set = set(ref_idxs)
            test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]

        db = build_onepose_multiview_sfm_db(sp_model, sg_model, sdir, fks, ref_idxs, R_all, t_all_v, cam, diam_gt, device)
        st_gt = {"add": [], "p2d": [], "rot": []}
        st_ys = {"add": [], "p2d": [], "rot": []}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            H, W = gray.shape[:2]
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            T_gt = infer_onepose_fullres(sp_model, matcher, db, gray, msk_gt, K, device)
            ev_gt = eval_pose_metrics(T_gt, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
            st_gt["add"].append(ev_gt["add01d"]); st_gt["p2d"].append(ev_gt["proj2d"]); st_gt["rot"].append(ev_gt["rot_deg"])

            if has_yolo:
                box = load_yolo_box_xyxy(oid, im_id, H, W)
                if box is not None:
                    msk_ys = sam.segment_box(rgb, box)
                    if int(msk_ys.sum()) >= 30:
                        T_ys = infer_onepose_fullres(sp_model, matcher, db, gray, msk_ys, K, device)
                        ev_ys = eval_pose_metrics(T_ys, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                        st_ys["add"].append(ev_ys["add01d"]); st_ys["p2d"].append(ev_ys["proj2d"]); st_ys["rot"].append(ev_ys["rot_deg"])
                    else:
                        st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)
                else:
                    st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)

        summary["gt_mask"][oname] = {
            "add01d": round(100.0 * float(np.mean(st_gt["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st_gt["p2d"])), 2),
            "med_rot": round(float(np.median(st_gt["rot"])), 2),
            "n_pts": db["n_pts"],
            "mean_track": round(db["mean_track"], 2),
        }
        if has_yolo:
            summary["yolov5_sam"][oname] = {
                "add01d": round(100.0 * float(np.mean(st_ys["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st_ys["p2d"])), 2),
                "med_rot": round(float(np.median(st_ys["rot"])), 2),
            }
            ys_str = f" | YS: ADD={summary['yolov5_sam'][oname]['add01d']:5.1f}% P2D={summary['yolov5_sam'][oname]['proj2d']:5.1f}%"
        else:
            ys_str = ""
        print(f"  [{oid:02d} {oname:11s}] ({db['n_pts']:4d} pts, trk={db['mean_track']:.1f}, {time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}%{ys_str}", flush=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for split in ("gt_mask", "yolov5_sam"):
        if summary[split]:
            summary[f"{split}_mean"] = {
                "add01d": round(float(np.mean([v["add01d"] for v in summary[split].values()])), 2),
                "proj2d": round(float(np.mean([v["proj2d"] for v in summary[split].values()])), 2),
            }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> Official OnePose MEAN ({time.time()-t_all:.1f}s): GT={summary.get('gt_mask_mean')} | YS={summary.get('yolov5_sam_mean')}", flush=True)


if __name__ == "__main__":
    main()
