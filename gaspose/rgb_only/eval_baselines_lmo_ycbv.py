#!/usr/bin/env python3
"""
Evaluate open-source OnePose, OnePose++, and GS-Pose (~200 RGB reference views) on:
  1. LM-O (8 occluded objects, scene 000002, stride=3): Official BOP AR (VSD, MSSD, MSPD, AR)
  2. YCB-Video (12 test scenes, stride=30 for GT, BOP keyframes[::2] for CNOS+SAM): Official PoseCNN AUC@10cm (ADD(-S), ADD-S)
Supports --method {onepose, oneposepp, gspose} and saves per-method JSON under gaspose/rgb_only/.
"""
import argparse
import collections
import copy
import json
import os
import sys
import time
import types
from contextlib import nullcontext

import cv2
import numpy as np
import torch
import trimesh

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/FoundationPose/sparsegs_rgbd_paper/scripts")

from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import select_fps_ref_indices
from eval_linemod_yolov5_sam import BoxPromptMobileSAM
from eval_lmo_ar_and_ycbv_auc import (
    LM_ROOT,
    LMO_NAMES,
    LMO_OIDS,
    LMO_ROOT,
    YCBV_NAMES,
    YCBV_ROOT,
    YCBV_SYM_IDS,
    compute_add_and_adds,
    compute_bop_ar_from_lists,
    compute_mssd_mspd,
    compute_posecnn_auc_10cm,
    compute_vsd_recalls,
    get_sym_transforms_meters,
)
from eval_maskrcnn_cnos import CNOS_DIR, decode_rle, find_json, load_bop_det_index


def get_cnos_sam_mask(det_idx, sam, rgb, sc_id, im_id, oid):
    best = det_idx.get((sc_id, im_id, oid), None)
    if best is None:
        return None
    if "bbox" in best and best["bbox"] is not None:
        x, y, w, h = best["bbox"]
        box = np.array([x, y, x + w, y + h], dtype=np.float32)
        return sam.segment_box(rgb, box)
    if "segmentation" in best:
        return decode_rle(best["segmentation"])
    return None


def build_ycbv_scene_cache():
    test_scenes = sorted([d for d in os.listdir(os.path.join(YCBV_ROOT, "test")) if d.isdigit()])
    cand_refs = collections.defaultdict(list)
    scene_cache = {}
    for sc in test_scenes:
        sdir = os.path.join(YCBV_ROOT, "test", sc)
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        inf = json.load(open(os.path.join(sdir, "scene_gt_info.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        scene_cache[int(sc)] = (sdir, gt, inf, cam)
        for fk in sorted(gt.keys(), key=int):
            for gi, (g, ii) in enumerate(zip(gt[fk], inf[fk])):
                if float(ii.get("visib_fract", 0.0)) >= 0.80 and int(ii.get("px_count_visib", 0)) >= 400:
                    cand_refs[int(g["obj_id"])].append((int(sc), fk, gi, g))
    return scene_cache, cand_refs


@torch.no_grad()
def build_onepose_3d_db_from_list(sp_model, ref_items, diam_gt, device, max_pts=2500, num_leaf=8, img_size=512):
    from src.utils.data_utils import get_image_crop_resize, get_K_crop_resize
    from eval_oneposepp_lm_200 import mask_to_square_box

    refs = []
    for gray, msk, R, t, K in ref_items:
        box = mask_to_square_box(msk, pad=1.6)
        if box is None:
            continue
        crop, _ = get_image_crop_resize(gray, box, [img_size, img_size])
        Kc, _ = get_K_crop_resize(box, K.astype(np.float32), [img_size, img_size])
        Kc = Kc.astype(np.float32)
        inp = torch.from_numpy(crop).float()[None, None].to(device) / 255.0
        out = sp_model(inp)
        kpts = out["keypoints"][0]
        desc = out["descriptors"][0].T
        if len(kpts) < 8:
            continue
        kpts_np = kpts.cpu().numpy()
        # Filter keypoints inside mask crop
        mc, _ = get_image_crop_resize(msk.astype(np.uint8) * 255, box, [img_size, img_size])
        u = np.clip(np.round(kpts_np[:, 0]).astype(int), 0, img_size - 1)
        v = np.clip(np.round(kpts_np[:, 1]).astype(int), 0, img_size - 1)
        keep = mc[v, u] > 127
        if keep.sum() < 5:
            continue
        kpts_np = kpts_np[keep]
        desc = desc[torch.from_numpy(keep).to(device)]
        vdir = -(R.T @ t); vdir /= (np.linalg.norm(vdir) + 1e-8)
        refs.append({"kpts": kpts_np, "desc": desc, "R": R, "t": t, "K": Kc, "vdir": vdir})

    if len(refs) < 2:
        return None
    vdirs = np.stack([r["vdir"] for r in refs], axis=0)
    dots = vdirs @ vdirs.T
    pts3d, avg_descs, leaf_descs = [], [], []
    step = max(1, len(refs) // 45)
    for i in range(0, len(refs), step):
        cand_j = np.where((dots[i] < np.cos(np.deg2rad(12))) & (dots[i] > np.cos(np.deg2rad(42))))[0]
        if len(cand_j) == 0:
            continue
        j = int(cand_j[np.argmin(np.abs(dots[i, cand_j] - np.cos(np.deg2rad(22))))])
        r0, r1 = refs[i], refs[j]
        sim = r0["desc"] @ r1["desc"].T
        m01 = sim.argmax(dim=1)
        m10 = sim.argmax(dim=0)
        idx0 = torch.arange(len(m01), device=device)
        mut = (m10[m01] == idx0) & (sim[idx0, m01] > 0.72)
        if mut.sum() < 4:
            continue
        i0 = idx0[mut].cpu().numpy()
        i1 = m01[mut].cpu().numpy()
        P0 = r0["K"] @ np.hstack([r0["R"], r0["t"].reshape(3, 1)])
        P1 = r1["K"] @ np.hstack([r1["R"], r1["t"].reshape(3, 1)])
        X_h = cv2.triangulatePoints(P0, P1, r0["kpts"][i0].T, r1["kpts"][i1].T)
        X = (X_h[:3] / np.maximum(X_h[3:4], 1e-8)).T
        ok = np.linalg.norm(X, axis=1) < max(diam_gt * 1.15, 0.12)
        if not ok.any():
            continue
        X = X[ok]
        d_pair = 0.5 * (r0["desc"][i0[ok]] + r1["desc"][i1[ok]])
        d_pair = torch.nn.functional.normalize(d_pair, dim=-1)
        pts3d.append(X)
        avg_descs.append(d_pair.cpu().numpy())
        leaf_descs.append(np.repeat(d_pair.cpu().numpy()[:, None, :], num_leaf, axis=1))
    if not pts3d:
        return None
    X_all = np.concatenate(pts3d, axis=0)
    D_avg = np.concatenate(avg_descs, axis=0)
    D_leaf = np.concatenate(leaf_descs, axis=0)
    if len(X_all) > max_pts:
        sel = np.linspace(0, len(X_all) - 1, max_pts).astype(int)
        X_all, D_avg, D_leaf = X_all[sel], D_avg[sel], D_leaf[sel]
    desc2d_db = D_leaf.reshape(-1, 256).T.astype(np.float32)  # [256, M * 8]
    return {
        "keypoints3d": torch.from_numpy(X_all.astype(np.float32)).unsqueeze(0).to(device),
        "descriptors3d_db": torch.from_numpy(D_avg.astype(np.float32)).T.unsqueeze(0).to(device),
        "descriptors2d_db": torch.from_numpy(desc2d_db).unsqueeze(0).to(device),
    }


@torch.no_grad()
def build_oneposepp_3d_db_from_list(loftr, ref_items, diam_gt, device, max_pts=6500, img_size=256):
    from src.utils.data_utils import get_image_crop_resize, get_K_crop_resize
    from eval_oneposepp_lm_200 import mask_to_square_box

    refs = []
    for gray, msk, R, t, K in ref_items:
        box = mask_to_square_box(msk, pad=1.6)
        if box is None:
            continue
        crop, _ = get_image_crop_resize(gray, box, [img_size, img_size])
        mc, _ = get_image_crop_resize(msk.astype(np.uint8) * 255, box, [img_size, img_size])
        Kc, _ = get_K_crop_resize(box, K.astype(np.float32), [img_size, img_size])
        Kc = Kc.astype(np.float32)
        vdir = -(R.T @ t); vdir /= (np.linalg.norm(vdir) + 1e-8)
        refs.append({"crop": crop, "mask": mc > 127, "R": R, "t": t, "K": Kc, "vdir": vdir})
    if len(refs) < 2:
        return None
    vdirs = np.stack([r["vdir"] for r in refs], axis=0)
    dots = vdirs @ vdirs.T
    pts3d, c_descs, f_descs = [], [], []
    step = max(1, len(refs) // 40)
    for i in range(0, len(refs), step):
        cand_j = np.where((dots[i] < np.cos(np.deg2rad(14))) & (dots[i] > np.cos(np.deg2rad(40))))[0]
        if len(cand_j) == 0:
            continue
        j = int(cand_j[np.argmin(np.abs(dots[i, cand_j] - np.cos(np.deg2rad(24))))])
        r0, r1 = refs[i], refs[j]
        d = {
            "image0": torch.from_numpy(r0["crop"]).float()[None, None].to(device) / 255.0,
            "image1": torch.from_numpy(r1["crop"]).float()[None, None].to(device) / 255.0,
        }
        loftr(d)
        mk0 = d["mkpts0_f"].cpu().numpy()
        mk1 = d["mkpts1_f"].cpu().numpy()
        mc = d["mconf"].cpu().numpy()
        keep = mc > 0.35
        if keep.sum() < 6:
            continue
        mk0, mk1 = mk0[keep], mk1[keep]
        u0 = np.clip(np.round(mk0[:, 0]).astype(int), 0, img_size - 1)
        v0 = np.clip(np.round(mk0[:, 1]).astype(int), 0, img_size - 1)
        u1 = np.clip(np.round(mk1[:, 0]).astype(int), 0, img_size - 1)
        v1 = np.clip(np.round(mk1[:, 1]).astype(int), 0, img_size - 1)
        in_m = r0["mask"][v0, u0] & r1["mask"][v1, u1]
        if in_m.sum() < 4:
            continue
        mk0, mk1 = mk0[in_m], mk1[in_m]
        P0 = r0["K"] @ np.hstack([r0["R"], r0["t"].reshape(3, 1)])
        P1 = r1["K"] @ np.hstack([r1["R"], r1["t"].reshape(3, 1)])
        X_h = cv2.triangulatePoints(P0, P1, mk0.T, mk1.T)
        X = (X_h[:3] / np.maximum(X_h[3:4], 1e-8)).T
        ok = np.linalg.norm(X, axis=1) < max(diam_gt * 1.15, 0.12)
        if not ok.any():
            continue
        X, mk0, mk1 = X[ok], mk0[ok], mk1[ok]
        (fc0, ff0), (fc1, ff1) = loftr.backbone(d["image0"]), loftr.backbone(d["image1"])
        g0 = torch.from_numpy(np.stack([(mk0[:, 0] / (img_size - 1.0)) * 2.0 - 1.0, (mk0[:, 1] / (img_size - 1.0)) * 2.0 - 1.0], -1).astype(np.float32)).to(device).view(1, 1, -1, 2)
        g1 = torch.from_numpy(np.stack([(mk1[:, 0] / (img_size - 1.0)) * 2.0 - 1.0, (mk1[:, 1] / (img_size - 1.0)) * 2.0 - 1.0], -1).astype(np.float32)).to(device).view(1, 1, -1, 2)
        dc = 0.5 * (torch.nn.functional.grid_sample(fc0, g0, align_corners=True).view(256, -1) + torch.nn.functional.grid_sample(fc1, g1, align_corners=True).view(256, -1))
        df = 0.5 * (torch.nn.functional.grid_sample(ff0, g0, align_corners=True).view(128, -1) + torch.nn.functional.grid_sample(ff1, g1, align_corners=True).view(128, -1))
        pts3d.append(X.astype(np.float32))
        c_descs.append(dc.cpu().numpy())
        f_descs.append(df.cpu().numpy())
    if not pts3d:
        return None
    X_all = np.concatenate(pts3d, axis=0)
    C_all = np.concatenate(c_descs, axis=1)
    F_all = np.concatenate(f_descs, axis=1)
    if len(X_all) > max_pts:
        sel = np.linspace(0, len(X_all) - 1, max_pts).astype(int)
        X_all, C_all, F_all = X_all[sel], C_all[:, sel], F_all[:, sel]
    return {
        "keypoints3d": torch.from_numpy(X_all.astype(np.float32)).unsqueeze(0).to(device),
        "descriptors3d_coarse_db": torch.from_numpy(C_all.astype(np.float32)).unsqueeze(0).to(device),
        "descriptors3d_db": torch.from_numpy(F_all.astype(np.float32)).unsqueeze(0).to(device),
    }


def eval_onepose_all(device, sam):
    sys.path.insert(0, "/home/yluo/OnePose")
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus")
    from src.models.extractors.SuperPoint.superpoint import SuperPoint
    from src.models.GATsSPG_architectures.GATs_SuperGlue import GATsSuperGlue
    from eval_onepose_lm_200 import build_onepose_3d_db, infer_onepose_frame

    sp_cfg = {
        "descriptor_dim": 256, "nms_radius": 4, "keypoint_threshold": 0.005,
        "max_keypoints": 1024, "remove_borders": 4,
        "weight_path": "/tmp/onepose_weights/sp/superpoint_v1.pth",
    }
    sp_model = SuperPoint(sp_cfg).to(device).eval()
    ck = torch.load("/tmp/onepose_weights/GATsSPG.ckpt", map_location="cpu", weights_only=False)
    sp_model.load_state_dict({k[len("extractor."):]: v for k, v in ck["state_dict"].items() if k.startswith("extractor.")}, strict=True)
    matcher = GATsSuperGlue(ck["hyper_parameters"]).to(device)
    clean_sd = {k[len("matcher."):] if k.startswith("matcher.") else (k[len("model."):] if k.startswith("model.") else k): v for k, v in ck["state_dict"].items()}
    matcher.load_state_dict(clean_sd, strict=False); matcher.eval()

    # 1) LM-O (GT + CNOS+SAM)
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    lmo_models = os.path.join(LMO_ROOT, "models_eval")
    lmo_minfo = json.load(open(os.path.join(lmo_models, "models_info.json")))
    cnos_lmo = load_bop_det_index(find_json(CNOS_DIR, "*lmo*.json"))
    lmo_dir = os.path.join(LMO_ROOT, "test", "000002")
    lmo_gt = json.load(open(os.path.join(lmo_dir, "scene_gt.json")))
    lmo_cam = json.load(open(os.path.join(lmo_dir, "scene_camera.json")))
    lmo_info = json.load(open(os.path.join(lmo_dir, "scene_gt_info.json")))
    lmo_fks = sorted(lmo_gt.keys(), key=int)

    out_lmo = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/onepose_lmo_ar_n200.json"
    if not os.path.exists(out_lmo):
        res_lmo = {"method": "OnePose", "gt_mask": {}, "cnos_sam": {}}
        print("\n=== OnePose LM-O BOP AR (N~200, GT & CNOS+SAM) ===", flush=True)
        for oid in LMO_OIDS:
            oname = LMO_NAMES[oid]
            sdir_lm = os.path.join(LM_ROOT, "test", f"{oid:06d}")
            gt_lm = json.load(open(os.path.join(sdir_lm, "scene_gt.json")))
            cam_lm = json.load(open(os.path.join(sdir_lm, "scene_camera.json")))
            fks_lm = sorted(gt_lm.keys(), key=int)
            R_lm = [np.array(gt_lm[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks_lm]
            t_lm = [np.array(gt_lm[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks_lm]
            ref_idxs = select_fps_ref_indices(R_lm, t_lm, n_ref=min(200, len(fks_lm)))
            diam_m = float(lmo_minfo[str(oid)]["diameter"]) / 1000.0
            db = build_onepose_3d_db(sp_model, sdir_lm, fks_lm, ref_idxs, R_lm, t_lm, cam_lm, diam_m, device)

            mesh = trimesh.load(os.path.join(lmo_models, f"obj_{oid:06d}.ply"), force="mesh")
            mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32) / 1000.0
            pts_sub = np.asarray(mesh.vertices, dtype=np.float32)[np.linspace(0, len(mesh.vertices) - 1, min(500, len(mesh.vertices))).astype(int)]
            p3d_mesh = p3d_ren.prepare_mesh(f"lmo_{oid}", mesh)
            syms = get_sym_transforms_meters(lmo_minfo[str(oid)])

            insts = [(fk, gi, g) for fk in lmo_fks for gi, (g, ii) in enumerate(zip(lmo_gt[fk], lmo_info[fk])) if int(g["obj_id"]) == oid and float(ii.get("visib_fract", 0.0)) >= 0.10][::3]
            stats = {m: {"mssd": [], "mspd": [], "vsd": []} for m in ("gt_mask", "cnos_sam")}
            for fk, gi, g in insts:
                im_id = int(fk)
                bgr = cv2.imread(os.path.join(lmo_dir, "rgb", f"{im_id:06d}.png"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                msk_gt = cv2.imread(os.path.join(lmo_dir, "mask_visib", f"{im_id:06d}_{gi:06d}.png"), 0) > 127
                depth_m = cv2.imread(os.path.join(lmo_dir, "depth", f"{im_id:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * float(lmo_cam[fk].get("depth_scale", 1.0)) / 1000.0
                K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
                R_gt = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_gt = np.array(g["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                T_gt = np.eye(4, dtype=np.float32); T_gt[:3, :3] = R_gt; T_gt[:3, 3] = t_gt
                msk_det = get_cnos_sam_mask(cnos_lmo, sam, rgb, 2, im_id, oid)
                for mode, msk in (("gt_mask", msk_gt), ("cnos_sam", msk_det)):
                    if db is None or msk is None or int(msk.sum()) < 30:
                        stats[mode]["mssd"].append(1e3); stats[mode]["mspd"].append(1e3); stats[mode]["vsd"].append(0.0); continue
                    T_np = infer_onepose_frame(sp_model, matcher, db, gray, msk, K, device)
                    mssd, mspd = compute_mssd_mspd(T_np[:3, :3], T_np[:3, 3], R_gt, t_gt, pts_sub, syms, K)
                    vsd_r = compute_vsd_recalls(p3d_ren, p3d_mesh, T_np, T_gt, Kt, depth_m, diam_m, device)
                    stats[mode]["mssd"].append(mssd); stats[mode]["mspd"].append(mspd); stats[mode]["vsd"].append(vsd_r)
            for mode in ("gt_mask", "cnos_sam"):
                ar, vsd, mssd, mspd = compute_bop_ar_from_lists(stats[mode]["mssd"], stats[mode]["mspd"], stats[mode]["vsd"], diam_m)
                res_lmo[mode][f"{oid:02d}_{oname}"] = {"ar": round(ar, 2), "vsd": round(vsd, 2), "mssd": round(mssd, 2), "mspd": round(mspd, 2)}
            print(f"  [LM-O {oname:11s}] GT AR={res_lmo['gt_mask'][f'{oid:02d}_{oname}']['ar']:5.2f}% | CNOS+SAM AR={res_lmo['cnos_sam'][f'{oid:02d}_{oname}']['ar']:5.2f}%", flush=True)
        for mode in ("gt_mask", "cnos_sam"):
            vals = list(res_lmo[mode].values())
            res_lmo[f"{mode}_mean"] = {k: round(float(np.mean([v[k] for v in vals])), 2) for k in ("ar", "vsd", "mssd", "mspd")}
        json.dump(res_lmo, open(out_lmo, "w"), indent=2)
        print("==> OnePose LM-O MEAN:", res_lmo["gt_mask_mean"], "|", res_lmo["cnos_sam_mean"], flush=True)

    # 2) YCB-V (GT + CNOS+SAM)
    scene_cache, cand_refs = build_ycbv_scene_cache()
    cnos_ycbv = load_bop_det_index(find_json(CNOS_DIR, "*ycbv*.json"))
    ycbv_models = os.path.join(YCBV_ROOT, "models_eval")
    ycbv_minfo = json.load(open(os.path.join(ycbv_models, "models_info.json")))
    out_ycbv = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/onepose_ycbv_auc_n200.json"
    res_ycbv = {"method": "OnePose", "gt_mask": {}, "cnos_sam": {}}
    print("\n=== OnePose YCB-V AUC@10cm (N~200, GT & CNOS+SAM) ===", flush=True)
    for oid in sorted(YCBV_NAMES.keys()):
        oname = YCBV_NAMES[oid]
        cands = cand_refs[oid]
        if len(cands) < 4:
            continue
        R_all = [np.array(c[3]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for c in cands]
        t_all = [np.array(c[3]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for c in cands]
        sel = select_fps_ref_indices(R_all, t_all, n_ref=min(200, len(cands)))
        ref_items, ref_keys = [], set()
        for idx in sel:
            sc_id, fk, gi, g = cands[idx]; ref_keys.add((sc_id, int(fk)))
            sdir, _, _, cam = scene_cache[sc_id]; im_str = f"{int(fk):06d}"
            gray = cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png"), cv2.IMREAD_GRAYSCALE)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127
            ref_items.append((gray, msk, R_all[idx], t_all[idx], np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)))
        diam_m = float(ycbv_minfo[str(oid)]["diameter"]) / 1000.0
        db = build_onepose_3d_db_from_list(sp_model, ref_items, diam_m, device)
        m = trimesh.load(os.path.join(ycbv_models, f"obj_{oid:06d}.ply"), force="mesh")
        v = np.asarray(m.vertices, dtype=np.float32) / 1000.0
        pts_t = torch.from_numpy(v[np.linspace(0, len(v) - 1, min(500, len(v))).astype(int)]).to(device)

        test_gt, test_bop = [], []
        for sc_id, (sdir, gt, inf, cam) in sorted(scene_cache.items()):
            for fi, fk in enumerate(sorted(gt.keys(), key=int)):
                im_id = int(fk)
                if (sc_id, im_id) in ref_keys:
                    continue
                for gi, (g, ii) in enumerate(zip(gt[fk], inf[fk])):
                    if int(g["obj_id"]) != oid or float(ii.get("visib_fract", 0.0)) < 0.10:
                        continue
                    if fi % 30 == 0:
                        test_gt.append((sc_id, fk, gi, g))
                    if (sc_id, im_id, oid) in cnos_ycbv:
                        test_bop.append((sc_id, fk, gi, g))
        test_bop = test_bop[::2]

        for mode, tlist in (("gt_mask", test_gt), ("cnos_sam", test_bop)):
            e_add, e_adds = [], []
            for sc_id, fk, gi, g in tlist:
                sdir, _, _, cam = scene_cache[sc_id]; im_id = int(fk); im_str = f"{im_id:06d}"
                bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                R_gt = torch.as_tensor(np.array(g["cam_R_m2c"], dtype=np.float32).reshape(3, 3), device=device)
                t_gt = torch.as_tensor(np.array(g["cam_t_m2c"], dtype=np.float32).reshape(3) / 1000.0, device=device)
                msk = (cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127) if mode == "gt_mask" else get_cnos_sam_mask(cnos_ycbv, sam, rgb, sc_id, im_id, oid)
                if db is None or msk is None or int(msk.sum()) < 30:
                    e_add.append(1.0); e_adds.append(1.0); continue
                T_np = infer_onepose_frame(sp_model, matcher, db, gray, msk, K, device)
                ea, eas = compute_add_and_adds(torch.as_tensor(T_np[:3, :3], device=device), torch.as_tensor(T_np[:3, 3], device=device), R_gt, t_gt, pts_t)
                e_add.append(eas if oid in YCBV_SYM_IDS else ea); e_adds.append(eas)
            res_ycbv[mode][f"{oid:02d}_{oname}"] = {"n_test": len(tlist), "auc_add_10cm": round(compute_posecnn_auc_10cm(e_add), 2), "auc_adds_10cm": round(compute_posecnn_auc_10cm(e_adds), 2)}
        print(f"  [YCB-V {oname:18s}] GT={res_ycbv['gt_mask'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res_ycbv['gt_mask'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f} | CNOS+SAM={res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f}", flush=True)
    for mode in ("gt_mask", "cnos_sam"):
        vals = [v for v in res_ycbv[mode].values() if v["n_test"] > 0]
        res_ycbv[f"{mode}_mean"] = {"auc_add_10cm": round(float(np.mean([v["auc_add_10cm"] for v in vals])), 2), "auc_adds_10cm": round(float(np.mean([v["auc_adds_10cm"] for v in vals])), 2)}
    json.dump(res_ycbv, open(out_ycbv, "w"), indent=2)
    print("==> OnePose YCB-V MEAN:", res_ycbv["gt_mask_mean"], "|", res_ycbv["cnos_sam_mean"], flush=True)


def eval_oneposepp_all(device, sam):
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus")
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus/submodules/LoFTR/src")
    _prof_mod = types.ModuleType("src.utils.profiler")
    class _PassThroughProfiler:
        def __init__(self, *a, **kw): pass
        def profile(self, *a, **kw): return nullcontext()
        def record_function(self, *a, **kw): return nullcontext()
    _prof_mod.PassThroughProfiler = _PassThroughProfiler
    sys.modules["src.utils.profiler"] = _prof_mod
    _pl = types.ModuleType("pytorch_lightning"); _pl.__path__ = []
    _pl_cb = types.ModuleType("pytorch_lightning.callbacks"); _pl_cb.__path__ = []
    _pl_mc = types.ModuleType("pytorch_lightning.callbacks.model_checkpoint")
    class _DummyMC: pass
    _pl_mc.ModelCheckpoint = _DummyMC
    sys.modules["pytorch_lightning"] = _pl; sys.modules["pytorch_lightning.callbacks"] = _pl_cb; sys.modules["pytorch_lightning.callbacks.model_checkpoint"] = _pl_mc

    from omegaconf import OmegaConf
    from loftr import LoFTR, default_cfg
    from src.models.OnePosePlus.OnePosePlusModel import OnePosePlus_model
    from eval_oneposepp_lm_200 import build_oneposepp_3d_db, infer_oneposepp_frame

    lcfg = copy.deepcopy(default_cfg); lcfg["fine_window_size"] = 9; lcfg["fine_concat_coarse_feat"] = False
    op_loftr = LoFTR(config=lcfg).to(device).eval()
    ck_l = torch.load("/tmp/OnePose_Plus_Plus/weights/LoFTR_wsize9.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    op_loftr.load_state_dict({k.replace("matcher.", ""): v for k, v in ck_l.items()}, strict=True)
    cfg = OmegaConf.load("/tmp/OnePose_Plus_Plus/configs/experiment/inference_LINEMOD.yaml")
    m_cfg = OmegaConf.to_container(cfg.model.OnePosePlus, resolve=True); m_cfg["loftr_backbone"]["pretrained"] = None
    model = OnePosePlus_model(m_cfg).to(device).eval()
    ck = torch.load("/tmp/OnePose_Plus_Plus/weights/OnePosePlus_model.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[len("matcher."):] if k.startswith("matcher.") else k: v for k, v in ck.items()}, strict=False)

    # 1) LM-O (CNOS+SAM; GT already known 24.8%)
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    lmo_models = os.path.join(LMO_ROOT, "models_eval")
    lmo_minfo = json.load(open(os.path.join(lmo_models, "models_info.json")))
    cnos_lmo = load_bop_det_index(find_json(CNOS_DIR, "*lmo*.json"))
    lmo_dir = os.path.join(LMO_ROOT, "test", "000002")
    lmo_gt = json.load(open(os.path.join(lmo_dir, "scene_gt.json")))
    lmo_cam = json.load(open(os.path.join(lmo_dir, "scene_camera.json")))
    lmo_info = json.load(open(os.path.join(lmo_dir, "scene_gt_info.json")))
    lmo_fks = sorted(lmo_gt.keys(), key=int)

    out_lmo = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/oneposepp_lmo_ar_cnos_n200.json"
    res_lmo = {"method": "OnePose++", "cnos_sam": {}}
    print("\n=== OnePose++ LM-O BOP AR (N~200, CNOS+SAM) ===", flush=True)
    for oid in LMO_OIDS:
        oname = LMO_NAMES[oid]
        sdir_lm = os.path.join(LM_ROOT, "test", f"{oid:06d}")
        gt_lm = json.load(open(os.path.join(sdir_lm, "scene_gt.json")))
        cam_lm = json.load(open(os.path.join(sdir_lm, "scene_camera.json")))
        fks_lm = sorted(gt_lm.keys(), key=int)
        R_lm = [np.array(gt_lm[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks_lm]
        t_lm = [np.array(gt_lm[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks_lm]
        ref_idxs = select_fps_ref_indices(R_lm, t_lm, n_ref=min(200, len(fks_lm)))
        diam_m = float(lmo_minfo[str(oid)]["diameter"]) / 1000.0
        db = build_oneposepp_3d_db(op_loftr, sdir_lm, fks_lm, ref_idxs, R_lm, t_lm, cam_lm, diam_m, device)

        mesh = trimesh.load(os.path.join(lmo_models, f"obj_{oid:06d}.ply"), force="mesh")
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32) / 1000.0
        pts_sub = np.asarray(mesh.vertices, dtype=np.float32)[np.linspace(0, len(mesh.vertices) - 1, min(500, len(mesh.vertices))).astype(int)]
        p3d_mesh = p3d_ren.prepare_mesh(f"lmo_{oid}", mesh)
        syms = get_sym_transforms_meters(lmo_minfo[str(oid)])

        insts = [(fk, gi, g) for fk in lmo_fks for gi, (g, ii) in enumerate(zip(lmo_gt[fk], lmo_info[fk])) if int(g["obj_id"]) == oid and float(ii.get("visib_fract", 0.0)) >= 0.10][::3]
        mssds, mspds, vsds = [], [], []
        for fk, gi, g in insts:
            im_id = int(fk)
            bgr = cv2.imread(os.path.join(lmo_dir, "rgb", f"{im_id:06d}.png"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            depth_m = cv2.imread(os.path.join(lmo_dir, "depth", f"{im_id:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * float(lmo_cam[fk].get("depth_scale", 1.0)) / 1000.0
            K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            t_gt = np.array(g["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
            T_gt = np.eye(4, dtype=np.float32); T_gt[:3, :3] = R_gt; T_gt[:3, 3] = t_gt
            msk = get_cnos_sam_mask(cnos_lmo, sam, rgb, 2, im_id, oid)
            if db is None or msk is None or int(msk.sum()) < 30:
                mssds.append(1e3); mspds.append(1e3); vsds.append(0.0); continue
            T_np = infer_oneposepp_frame(model, db, gray, msk, K, device)
            mssd, mspd = compute_mssd_mspd(T_np[:3, :3], T_np[:3, 3], R_gt, t_gt, pts_sub, syms, K)
            vsd_r = compute_vsd_recalls(p3d_ren, p3d_mesh, T_np, T_gt, Kt, depth_m, diam_m, device)
            mssds.append(mssd); mspds.append(mspd); vsds.append(vsd_r)
        ar, vsd, mssd, mspd = compute_bop_ar_from_lists(mssds, mspds, vsds, diam_m)
        res_lmo["cnos_sam"][f"{oid:02d}_{oname}"] = {"ar": round(ar, 2), "vsd": round(vsd, 2), "mssd": round(mssd, 2), "mspd": round(mspd, 2)}
        print(f"  [LM-O {oname:11s}] CNOS+SAM AR={ar:5.2f}%", flush=True)
    vals = list(res_lmo["cnos_sam"].values())
    res_lmo["cnos_sam_mean"] = {k: round(float(np.mean([v[k] for v in vals])), 2) for k in ("ar", "vsd", "mssd", "mspd")}
    json.dump(res_lmo, open(out_lmo, "w"), indent=2)
    print("==> OnePose++ LM-O CNOS+SAM MEAN:", res_lmo["cnos_sam_mean"], flush=True)

    # 2) YCB-V (GT + CNOS+SAM)
    scene_cache, cand_refs = build_ycbv_scene_cache()
    cnos_ycbv = load_bop_det_index(find_json(CNOS_DIR, "*ycbv*.json"))
    ycbv_models = os.path.join(YCBV_ROOT, "models_eval")
    ycbv_minfo = json.load(open(os.path.join(ycbv_models, "models_info.json")))
    out_ycbv = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/oneposepp_ycbv_auc_n200.json"
    res_ycbv = {"method": "OnePose++", "gt_mask": {}, "cnos_sam": {}}
    print("\n=== OnePose++ YCB-V AUC@10cm (N~200, GT & CNOS+SAM) ===", flush=True)
    for oid in sorted(YCBV_NAMES.keys()):
        oname = YCBV_NAMES[oid]
        cands = cand_refs[oid]
        if len(cands) < 4:
            continue
        R_all = [np.array(c[3]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for c in cands]
        t_all = [np.array(c[3]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for c in cands]
        sel = select_fps_ref_indices(R_all, t_all, n_ref=min(200, len(cands)))
        ref_items, ref_keys = [], set()
        for idx in sel:
            sc_id, fk, gi, g = cands[idx]; ref_keys.add((sc_id, int(fk)))
            sdir, _, _, cam = scene_cache[sc_id]; im_str = f"{int(fk):06d}"
            gray = cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png"), cv2.IMREAD_GRAYSCALE)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127
            ref_items.append((gray, msk, R_all[idx], t_all[idx], np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)))
        diam_m = float(ycbv_minfo[str(oid)]["diameter"]) / 1000.0
        db = build_oneposepp_3d_db_from_list(op_loftr, ref_items, diam_m, device)
        m = trimesh.load(os.path.join(ycbv_models, f"obj_{oid:06d}.ply"), force="mesh")
        v = np.asarray(m.vertices, dtype=np.float32) / 1000.0
        pts_t = torch.from_numpy(v[np.linspace(0, len(v) - 1, min(500, len(v))).astype(int)]).to(device)

        test_gt, test_bop = [], []
        for sc_id, (sdir, gt, inf, cam) in sorted(scene_cache.items()):
            for fi, fk in enumerate(sorted(gt.keys(), key=int)):
                im_id = int(fk)
                if (sc_id, im_id) in ref_keys:
                    continue
                for gi, (g, ii) in enumerate(zip(gt[fk], inf[fk])):
                    if int(g["obj_id"]) != oid or float(ii.get("visib_fract", 0.0)) < 0.10:
                        continue
                    if fi % 30 == 0:
                        test_gt.append((sc_id, fk, gi, g))
                    if (sc_id, im_id, oid) in cnos_ycbv:
                        test_bop.append((sc_id, fk, gi, g))
        test_bop = test_bop[::2]

        for mode, tlist in (("gt_mask", test_gt), ("cnos_sam", test_bop)):
            e_add, e_adds = [], []
            for sc_id, fk, gi, g in tlist:
                sdir, _, _, cam = scene_cache[sc_id]; im_id = int(fk); im_str = f"{im_id:06d}"
                bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                R_gt = torch.as_tensor(np.array(g["cam_R_m2c"], dtype=np.float32).reshape(3, 3), device=device)
                t_gt = torch.as_tensor(np.array(g["cam_t_m2c"], dtype=np.float32).reshape(3) / 1000.0, device=device)
                msk = (cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127) if mode == "gt_mask" else get_cnos_sam_mask(cnos_ycbv, sam, rgb, sc_id, im_id, oid)
                if db is None or msk is None or int(msk.sum()) < 30:
                    e_add.append(1.0); e_adds.append(1.0); continue
                T_np = infer_oneposepp_frame(model, db, gray, msk, K, device)
                ea, eas = compute_add_and_adds(torch.as_tensor(T_np[:3, :3], device=device), torch.as_tensor(T_np[:3, 3], device=device), R_gt, t_gt, pts_t)
                e_add.append(eas if oid in YCBV_SYM_IDS else ea); e_adds.append(eas)
            res_ycbv[mode][f"{oid:02d}_{oname}"] = {"n_test": len(tlist), "auc_add_10cm": round(compute_posecnn_auc_10cm(e_add), 2), "auc_adds_10cm": round(compute_posecnn_auc_10cm(e_adds), 2)}
        print(f"  [YCB-V {oname:18s}] GT={res_ycbv['gt_mask'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res_ycbv['gt_mask'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f} | CNOS+SAM={res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f}", flush=True)
    for mode in ("gt_mask", "cnos_sam"):
        vals = [v for v in res_ycbv[mode].values() if v["n_test"] > 0]
        res_ycbv[f"{mode}_mean"] = {"auc_add_10cm": round(float(np.mean([v["auc_add_10cm"] for v in vals])), 2), "auc_adds_10cm": round(float(np.mean([v["auc_adds_10cm"] for v in vals])), 2)}
    json.dump(res_ycbv, open(out_ycbv, "w"), indent=2)
    print("==> OnePose++ YCB-V MEAN:", res_ycbv["gt_mask_mean"], "|", res_ycbv["cnos_sam_mean"], flush=True)


class MultiSceneGSPoseDataset:
    def __init__(self, items, bbox3d, diam):
        from misc_utils import gs_utils
        self.items = items  # list of (img_path, msk_path, R, t, K)
        self.obj_bbox3d = bbox3d.astype(np.float32)
        self.bbox3d_diameter = float(diam)
        self.use_binarized_mask = True
        self.poses = []
        self.allo_poses = []
        for _, _, R, t, _ in items:
            P = np.eye(4, dtype=np.float32); P[:3, :3] = R; P[:3, 3] = t
            self.poses.append(P)
            self.allo_poses.append(gs_utils.egocentric_to_allocentric(P))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, msk_path, _, _, K = self.items[idx]
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return {
            "image": torch.from_numpy(rgb),
            "image_path": img_path,
            "coseg_mask_path": msk_path,
            "camK": torch.from_numpy(K.astype(np.float32)),
            "pose": torch.from_numpy(self.poses[idx]),
            "allo_pose": torch.from_numpy(self.allo_poses[idx]),
        }


def eval_gspose_cnos_all(device, sam):
    sys.path.insert(0, "/tmp/GSPose")
    from gaspose.rgb_only.eval_gspose_gtmask_lm import (
        LMGSPoseDataset, ModelNet, ModelParams, OptimizationParams, PipelineParams,
        build_gspose_ref_db_gtmask, create_3D_Gaussian_object, gspose_init_and_refine,
    )

    model_net = ModelNet().to(device)
    model_net.load_state_dict(torch.load("/tmp/GSPose/weights/model_wights.pth", map_location=device, weights_only=False))
    model_net.eval()

    # 1) LM-O (CNOS+SAM)
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    lmo_models = os.path.join(LMO_ROOT, "models_eval")
    lmo_minfo = json.load(open(os.path.join(lmo_models, "models_info.json")))
    cnos_lmo = load_bop_det_index(find_json(CNOS_DIR, "*lmo*.json"))
    lmo_dir = os.path.join(LMO_ROOT, "test", "000002")
    lmo_gt = json.load(open(os.path.join(lmo_dir, "scene_gt.json")))
    lmo_cam = json.load(open(os.path.join(lmo_dir, "scene_camera.json")))
    lmo_info = json.load(open(os.path.join(lmo_dir, "scene_gt_info.json")))
    lmo_fks = sorted(lmo_gt.keys(), key=int)

    out_lmo = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/gspose_lmo_ar_cnos_n200.json"
    if not os.path.exists(out_lmo):
        res_lmo = {"method": "GS-Pose", "cnos_sam": {}}
        print("\n=== GS-Pose LM-O BOP AR (N~200, CNOS+SAM) ===", flush=True)
        for oid in LMO_OIDS:
            oname = LMO_NAMES[oid]
            sdir_lm = os.path.join(LM_ROOT, "test", f"{oid:06d}")
            gt_lm = json.load(open(os.path.join(sdir_lm, "scene_gt.json")))
            cam_lm = json.load(open(os.path.join(sdir_lm, "scene_camera.json")))
            fks_lm = sorted(gt_lm.keys(), key=int)
            R_lm = [np.array(gt_lm[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks_lm]
            t_lm = [np.array(gt_lm[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks_lm]
            ref_idxs = select_fps_ref_indices(R_lm, t_lm, n_ref=min(200, len(fks_lm)))
            diam_m = float(lmo_minfo[str(oid)]["diameter"]) / 1000.0

            mesh = trimesh.load(os.path.join(lmo_models, f"obj_{oid:06d}.ply"), force="mesh")
            mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32) / 1000.0
            verts_m = np.asarray(mesh.vertices, dtype=np.float32)
            pts_sub = verts_m[np.linspace(0, len(verts_m) - 1, min(500, len(verts_m))).astype(int)]
            p3d_mesh = p3d_ren.prepare_mesh(f"lmo_{oid}", mesh)
            syms = get_sym_transforms_meters(lmo_minfo[str(oid)])
            vmin, vmax = verts_m.min(axis=0), verts_m.max(axis=0)
            bbox3d = np.array([[x, y, z] for x in (vmin[0], vmax[0]) for y in (vmin[1], vmax[1]) for z in (vmin[2], vmax[2])], dtype=np.float32)

            ref_ds = LMGSPoseDataset(sdir_lm, fks_lm, ref_idxs, R_lm, t_lm, cam_lm, bbox3d, diam_m)
            tst_ds = LMGSPoseDataset(sdir_lm, fks_lm, ref_idxs[:5], R_lm, t_lm, cam_lm, bbox3d, diam_m)
            ref_db = build_gspose_ref_db_gtmask(model_net, ref_ds, device)
            m_dir = f"/tmp/GSPose/tmp_lmo_{oid:02d}"; os.makedirs(m_dir, exist_ok=True)
            p_dummy = argparse.ArgumentParser()
            mp = ModelParams(p_dummy); pp = PipelineParams(p_dummy); op = OptimizationParams(p_dummy)
            g_args = p_dummy.parse_args([])
            gs_m = mp.extract(g_args); gs_p = pp.extract(g_args); gs_o = op.extract(g_args)
            gs_m.source_path = sdir_lm; gs_m.model_path = m_dir; gs_m.referloader = ref_ds; gs_m.queryloader = tst_ds; gs_o.iterations = 5000
            gaussians = create_3D_Gaussian_object(gs_m, gs_o, gs_p, testing_iterations=[], saving_iterations=[5000], checkpoint_iterations=[], checkpoint=None, debug_from=-1, return_gaussian=True)

            insts = [(fk, gi, g) for fk in lmo_fks for gi, (g, ii) in enumerate(zip(lmo_gt[fk], lmo_info[fk])) if int(g["obj_id"]) == oid and float(ii.get("visib_fract", 0.0)) >= 0.10][::3]
            mssds, mspds, vsds = [], [], []
            for fk, gi, g in insts:
                im_id = int(fk)
                rgb = cv2.cvtColor(cv2.imread(os.path.join(lmo_dir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
                depth_m = cv2.imread(os.path.join(lmo_dir, "depth", f"{im_id:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * float(lmo_cam[fk].get("depth_scale", 1.0)) / 1000.0
                K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
                R_gt = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_gt = np.array(g["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                T_gt = np.eye(4, dtype=np.float32); T_gt[:3, :3] = R_gt; T_gt[:3, 3] = t_gt
                msk = get_cnos_sam_mask(cnos_lmo, sam, rgb, 2, im_id, oid)
                if msk is None or int(msk.sum()) < 30:
                    mssds.append(1e3); mspds.append(1e3); vsds.append(0.0); continue
                _, T_np = gspose_init_and_refine(model_net, rgb, msk, K, ref_db, gaussians, gs_p, device, max_steps=400)
                mssd, mspd = compute_mssd_mspd(T_np[:3, :3], T_np[:3, 3], R_gt, t_gt, pts_sub, syms, K)
                vsd_r = compute_vsd_recalls(p3d_ren, p3d_mesh, T_np, T_gt, Kt, depth_m, diam_m, device)
                mssds.append(mssd); mspds.append(mspd); vsds.append(vsd_r)
            ar, vsd, mssd, mspd = compute_bop_ar_from_lists(mssds, mspds, vsds, diam_m)
            res_lmo["cnos_sam"][f"{oid:02d}_{oname}"] = {"ar": round(ar, 2), "vsd": round(vsd, 2), "mssd": round(mssd, 2), "mspd": round(mspd, 2)}
            print(f"  [LM-O {oname:11s}] CNOS+SAM AR={ar:5.2f}%", flush=True)
            json.dump(res_lmo, open(out_lmo, "w"), indent=2)
        vals = list(res_lmo["cnos_sam"].values())
        res_lmo["cnos_sam_mean"] = {k: round(float(np.mean([v[k] for v in vals])), 2) for k in ("ar", "vsd", "mssd", "mspd")}
        json.dump(res_lmo, open(out_lmo, "w"), indent=2)
        print("==> GS-Pose LM-O CNOS+SAM MEAN:", res_lmo["cnos_sam_mean"], flush=True)

    # 2) YCB-V (CNOS+SAM)
    scene_cache, cand_refs = build_ycbv_scene_cache()
    cnos_ycbv = load_bop_det_index(find_json(CNOS_DIR, "*ycbv*.json"))
    ycbv_models = os.path.join(YCBV_ROOT, "models_eval")
    ycbv_minfo = json.load(open(os.path.join(ycbv_models, "models_info.json")))
    out_ycbv = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/gspose_ycbv_auc_cnos_n200.json"
    res_ycbv = {"method": "GS-Pose", "cnos_sam": {}}
    print("\n=== GS-Pose YCB-V AUC@10cm (N~200, CNOS+SAM) ===", flush=True)
    for oid in sorted(YCBV_NAMES.keys()):
        oname = YCBV_NAMES[oid]
        cands = cand_refs[oid]
        if len(cands) < 4:
            continue
        R_all = [np.array(c[3]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for c in cands]
        t_all = [np.array(c[3]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for c in cands]
        sel = select_fps_ref_indices(R_all, t_all, n_ref=min(200, len(cands)))
        ref_items, ref_keys = [], set()
        for idx in sel:
            sc_id, fk, gi, g = cands[idx]; ref_keys.add((sc_id, int(fk)))
            sdir, _, _, cam = scene_cache[sc_id]; im_str = f"{int(fk):06d}"
            img_path = os.path.join(sdir, "rgb", f"{im_str}.png")
            msk_path = os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png")
            ref_items.append((img_path, msk_path, R_all[idx], t_all[idx], np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)))
        diam_m = float(ycbv_minfo[str(oid)]["diameter"]) / 1000.0
        m = trimesh.load(os.path.join(ycbv_models, f"obj_{oid:06d}.ply"), force="mesh")
        verts_m = np.asarray(m.vertices, dtype=np.float32) / 1000.0
        pts_t = torch.from_numpy(verts_m[np.linspace(0, len(verts_m) - 1, min(500, len(verts_m))).astype(int)]).to(device)
        vmin, vmax = verts_m.min(axis=0), verts_m.max(axis=0)
        bbox3d = np.array([[x, y, z] for x in (vmin[0], vmax[0]) for y in (vmin[1], vmax[1]) for z in (vmin[2], vmax[2])], dtype=np.float32)

        ref_ds = MultiSceneGSPoseDataset(ref_items, bbox3d, diam_m)
        tst_ds = MultiSceneGSPoseDataset(ref_items[:5], bbox3d, diam_m)
        ref_db = build_gspose_ref_db_gtmask(model_net, ref_ds, device)
        m_dir = f"/tmp/GSPose/tmp_ycbv_{oid:02d}"; os.makedirs(m_dir, exist_ok=True)
        p_dummy = argparse.ArgumentParser()
        mp = ModelParams(p_dummy); pp = PipelineParams(p_dummy); op = OptimizationParams(p_dummy)
        g_args = p_dummy.parse_args([])
        gs_m = mp.extract(g_args); gs_p = pp.extract(g_args); gs_o = op.extract(g_args)
        gs_m.source_path = YCBV_ROOT; gs_m.model_path = m_dir; gs_m.referloader = ref_ds; gs_m.queryloader = tst_ds; gs_o.iterations = 5000
        gaussians = create_3D_Gaussian_object(gs_m, gs_o, gs_p, testing_iterations=[], saving_iterations=[5000], checkpoint_iterations=[], checkpoint=None, debug_from=-1, return_gaussian=True)

        test_bop = []
        for sc_id, (sdir, gt, inf, cam) in sorted(scene_cache.items()):
            for fk in sorted(gt.keys(), key=int):
                im_id = int(fk)
                if (sc_id, im_id) in ref_keys:
                    continue
                for gi, (g, ii) in enumerate(zip(gt[fk], inf[fk])):
                    if int(g["obj_id"]) == oid and float(ii.get("visib_fract", 0.0)) >= 0.10 and (sc_id, im_id, oid) in cnos_ycbv:
                        test_bop.append((sc_id, fk, gi, g))
        test_bop = test_bop[::4]  # representative BOP keyframes for fast GS-Pose 400-step refine

        e_add, e_adds = [], []
        for sc_id, fk, gi, g in test_bop:
            sdir, _, _, cam = scene_cache[sc_id]; im_id = int(fk); im_str = f"{im_id:06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt = torch.as_tensor(np.array(g["cam_R_m2c"], dtype=np.float32).reshape(3, 3), device=device)
            t_gt = torch.as_tensor(np.array(g["cam_t_m2c"], dtype=np.float32).reshape(3) / 1000.0, device=device)
            msk = get_cnos_sam_mask(cnos_ycbv, sam, rgb, sc_id, im_id, oid)
            if msk is None or int(msk.sum()) < 30:
                e_add.append(1.0); e_adds.append(1.0); continue
            _, T_np = gspose_init_and_refine(model_net, rgb, msk, K, ref_db, gaussians, gs_p, device, max_steps=400)
            ea, eas = compute_add_and_adds(torch.as_tensor(T_np[:3, :3], device=device), torch.as_tensor(T_np[:3, 3], device=device), R_gt, t_gt, pts_t)
            e_add.append(eas if oid in YCBV_SYM_IDS else ea); e_adds.append(eas)
        res_ycbv["cnos_sam"][f"{oid:02d}_{oname}"] = {"n_test": len(test_bop), "auc_add_10cm": round(compute_posecnn_auc_10cm(e_add), 2), "auc_adds_10cm": round(compute_posecnn_auc_10cm(e_adds), 2)}
        print(f"  [YCB-V {oname:18s}] ({len(test_bop)} fr) CNOS+SAM={res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res_ycbv['cnos_sam'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f}", flush=True)
        json.dump(res_ycbv, open(out_ycbv, "w"), indent=2)
    vals = [v for v in res_ycbv["cnos_sam"].values() if v["n_test"] > 0]
    res_ycbv["cnos_sam_mean"] = {"auc_add_10cm": round(float(np.mean([v["auc_add_10cm"] for v in vals])), 2), "auc_adds_10cm": round(float(np.mean([v["auc_adds_10cm"] for v in vals])), 2)}
    json.dump(res_ycbv, open(out_ycbv, "w"), indent=2)
    print("==> GS-Pose YCB-V CNOS+SAM MEAN:", res_ycbv["cnos_sam_mean"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True, choices=["onepose", "oneposepp", "gspose"])
    args = parser.parse_args()
    device = torch.device("cuda")
    sam = BoxPromptMobileSAM(device=device)
    if args.method == "onepose":
        eval_onepose_all(device, sam)
    elif args.method == "oneposepp":
        eval_oneposepp_all(device, sam)
    elif args.method == "gspose":
        eval_gspose_cnos_all(device, sam)


if __name__ == "__main__":
    main()
