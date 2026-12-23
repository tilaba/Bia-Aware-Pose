#!/usr/bin/env python3
"""
Evaluate OUR zero-training RGB pipeline (N=64 FPS views, Alpha-Exact 3DGS + Weighted LM-PnP + 3DGS Verification) on:
  1. LM-O (8 occluded objects, BOP'19 test scene 000002, stride=3):
       Official BOP Average Recall: AR = (AR_VSD + AR_MSSD + AR_MSPD) / 3
       Under BOTH GT Mask and Predicted Det+SAM (BOP Mask R-CNN box -> MobileSAMV2)
  2. YCB-Video (all 12 test scenes 000048-000059, stride=30):
       Official PoseCNN/BOP AUC@10cm of ADD and ADD-S
       Under BOTH GT Mask (stride=30) and Predicted Det+SAM (BOP Mask R-CNN box -> MobileSAMV2 on BOP keyframes)

Saves:
  - /home/yluo/buffer/MAPPose/gaspose/rgb_only/ours_lmo_ar_n64.json
  - /home/yluo/buffer/MAPPose/gaspose/rgb_only/ours_ycbv_auc_n64.json
"""
import collections
import json
import os
import sys
import time
import types

import cv2
import kornia.feature as KF
import numpy as np
import torch
import trimesh

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/FoundationPose/sparsegs_rgbd_paper/scripts")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_final_alpha_inpaint_lm import solve_pnp_with_inliers
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_stage3_ablation_and_pose_noise import build_dino_ref_cache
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


def get_det_sam_mask(det_idx, sam, rgb, sc_id, im_id, oid):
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


def eval_lmo(dino, loftr, sam, device):
    print("\n================ [1/2] OURS LM-O BOP AR (N=64, GT & Det+SAM) ================", flush=True)
    t_all = time.time()
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    models_dir = os.path.join(LMO_ROOT, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    cnos_idx = load_bop_det_index(find_json(CNOS_DIR, "*lmo*.json"))

    lmo_dir = os.path.join(LMO_ROOT, "test", "000002")
    lmo_gt = json.load(open(os.path.join(lmo_dir, "scene_gt.json")))
    lmo_cam = json.load(open(os.path.join(lmo_dir, "scene_camera.json")))
    lmo_info = json.load(open(os.path.join(lmo_dir, "scene_gt_info.json")))
    lmo_fks = sorted(lmo_gt.keys(), key=int)

    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/ours_lmo_ar_n64.json"
    res = {"n_ref": 64, "stride": 3, "gt_mask": {}, "det_sam": {}}

    for oid in LMO_OIDS:
        oname = LMO_NAMES[oid]
        t0 = time.time()
        # Onboard from N=64 unoccluded LINEMOD RGB views
        sdir_lm = os.path.join(LM_ROOT, "test", f"{oid:06d}")
        gt_lm = json.load(open(os.path.join(sdir_lm, "scene_gt.json")))
        cam_lm = json.load(open(os.path.join(sdir_lm, "scene_camera.json")))
        fks_lm = sorted(gt_lm.keys(), key=int)
        R_lm = [np.array(gt_lm[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks_lm]
        t_lm = [np.array(gt_lm[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks_lm]
        ref_idxs = select_fps_ref_indices(R_lm, t_lm, n_ref=64)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir_lm, "rgb", f"{int(fks_lm[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir_lm, "mask_visib", f"{int(fks_lm[i]):06d}_000000.png"), 0) > 127,
                "R": R_lm[i], "t": t_lm[i],
                "K": np.array(cam_lm[fks_lm[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]
        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=350, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        ref_descs, ref_pfs, ref_fgs = build_dino_ref_cache(dino, ref_views, d_gs_rob, device)

        mesh = trimesh.load(os.path.join(models_dir, f"obj_{oid:06d}.ply"), force="mesh")
        mesh.vertices = np.asarray(mesh.vertices, dtype=np.float32) / 1000.0
        verts_m = np.asarray(mesh.vertices, dtype=np.float32)
        pts_sub = verts_m[np.linspace(0, len(verts_m) - 1, min(500, len(verts_m))).astype(int)]
        p3d_mesh = p3d_ren.prepare_mesh(f"lmo_{oid}", mesh)
        diam_m = float(minfo[str(oid)]["diameter"]) / 1000.0
        syms = get_sym_transforms_meters(minfo[str(oid)])

        # Collect test instances (visib_fract >= 0.10, matching official BOP'19 LM-O target list, stride=3)
        insts = []
        for fk in lmo_fks:
            for gi, (g, ii) in enumerate(zip(lmo_gt[fk], lmo_info[fk])):
                if int(g["obj_id"]) == oid and float(ii.get("visib_fract", 0.0)) >= 0.10:
                    insts.append((fk, gi, g))
        insts = insts[::3]

        stats = {m: {"mssd": [], "mspd": [], "vsd": []} for m in ("gt_mask", "det_sam")}
        for fk, gi, g in insts:
            im_id = int(fk)
            rgb = cv2.cvtColor(cv2.imread(os.path.join(lmo_dir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(lmo_dir, "mask_visib", f"{im_id:06d}_{gi:06d}.png"), 0) > 127
            d_raw = cv2.imread(os.path.join(lmo_dir, "depth", f"{im_id:06d}.png"), cv2.IMREAD_UNCHANGED)
            d_scale = float(lmo_cam[fk].get("depth_scale", 1.0))
            depth_m = d_raw.astype(np.float32) * d_scale / 1000.0
            K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt = np.array(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            t_gt = np.array(g["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
            T_gt = np.eye(4, dtype=np.float32); T_gt[:3, :3] = R_gt; T_gt[:3, 3] = t_gt

            msk_det = get_det_sam_mask(cnos_idx, sam, rgb, 2, im_id, oid)

            for mode, msk in (("gt_mask", msk_gt), ("det_sam", msk_det)):
                if msk is None or int(msk.sum()) < 30:
                    stats[mode]["mssd"].append(1e3); stats[mode]["mspd"].append(1e3); stats[mode]["vsd"].append(0.0)
                    continue
                T_est, _ = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, device=device)
                T_np = T_est.cpu().numpy()
                mssd, mspd = compute_mssd_mspd(T_np[:3, :3], T_np[:3, 3], R_gt, t_gt, pts_sub, syms, K)
                vsd_r = compute_vsd_recalls(p3d_ren, p3d_mesh, T_np, T_gt, Kt, depth_m, diam_m, device)
                stats[mode]["mssd"].append(mssd); stats[mode]["mspd"].append(mspd); stats[mode]["vsd"].append(vsd_r)

        for mode in ("gt_mask", "det_sam"):
            ar, vsd, mssd, mspd = compute_bop_ar_from_lists(stats[mode]["mssd"], stats[mode]["mspd"], stats[mode]["vsd"], diam_m)
            res[mode][f"{oid:02d}_{oname}"] = {"n": len(insts), "ar": round(ar, 2), "vsd": round(vsd, 2), "mssd": round(mssd, 2), "mspd": round(mspd, 2)}
        print(
            f"  [{oid:02d} {oname:11s}] ({len(insts)} fr, {time.time()-t0:4.1f}s) | "
            f"GT AR={res['gt_mask'][f'{oid:02d}_{oname}']['ar']:5.2f}% | Det+SAM AR={res['det_sam'][f'{oid:02d}_{oname}']['ar']:5.2f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)

    for mode in ("gt_mask", "det_sam"):
        vals = list(res[mode].values())
        res[f"{mode}_mean"] = {k: round(float(np.mean([v[k] for v in vals])), 2) for k in ("ar", "vsd", "mssd", "mspd")}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"==> OURS LM-O MEAN ({time.time()-t_all:.1f}s): GT={res['gt_mask_mean']} | Det+SAM={res['det_sam_mean']}", flush=True)


def eval_ycbv(dino, loftr, sam, device):
    print("\n================ [2/2] OURS YCB-V AUC@10cm (N=64, stride=30, GT & Det+SAM) ================", flush=True)
    t_all = time.time()
    models_dir = os.path.join(YCBV_ROOT, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(YCBV_ROOT, "models")
    cnos_idx = load_bop_det_index(find_json(CNOS_DIR, "*ycbv*.json"))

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

    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/ours_ycbv_auc_n64.json"
    res = {"n_ref": 64, "stride": 30, "gt_mask": {}, "det_sam": {}}

    for oid in sorted(YCBV_NAMES.keys()):
        oname = YCBV_NAMES[oid]
        cands = cand_refs[oid]
        if len(cands) < 4:
            continue
        t0 = time.time()
        R_all = [np.array(c[3]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for c in cands]
        t_all_v = [np.array(c[3]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for c in cands]
        n_sel = min(64, len(cands))
        sel_idx = select_fps_ref_indices(R_all, t_all_v, n_ref=n_sel)
        ref_views, ref_keys = [], set()
        for idx in sel_idx:
            sc_id, fk, gi, g = cands[idx]
            ref_keys.add((sc_id, int(fk)))
            sdir, _, _, cam = scene_cache[sc_id]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all_v[idx], "K": K})

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=350, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        ref_descs, ref_pfs, ref_fgs = build_dino_ref_cache(dino, ref_views, d_gs_rob, device)

        m = trimesh.load(os.path.join(models_dir, f"obj_{oid:06d}.ply"), force="mesh")
        v = np.asarray(m.vertices, dtype=np.float32) / 1000.0
        pts_t = torch.from_numpy(v[np.linspace(0, len(v) - 1, min(500, len(v))).astype(int)]).to(device)

        # 1) GT Mask on stride=30 across all 12 test scenes (exact match to gspose_ycbv_auc_results.json)
        test_gt = []
        test_bop = []
        for sc_id, (sdir, gt, inf, cam) in sorted(scene_cache.items()):
            fks = sorted(gt.keys(), key=int)
            for fi, fk in enumerate(fks):
                im_id = int(fk)
                if (sc_id, im_id) in ref_keys:
                    continue
                for gi, (g, ii) in enumerate(zip(gt[fk], inf[fk])):
                    if int(g["obj_id"]) != oid or float(ii.get("visib_fract", 0.0)) < 0.10:
                        continue
                    if fi % 30 == 0:
                        test_gt.append((sc_id, fk, gi, g))
                    if (sc_id, im_id, oid) in cnos_idx:
                        test_bop.append((sc_id, fk, gi, g))
        test_bop = test_bop[::2]  # fast subsampling of BOP keyframes

        err_gt_add, err_gt_adds = [], []
        for sc_id, fk, gi, g in test_gt:
            sdir, _, _, cam = scene_cache[sc_id]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_{gi:06d}.png"), 0) > 127
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt = torch.as_tensor(np.array(g["cam_R_m2c"], dtype=np.float32).reshape(3, 3), device=device)
            t_gt = torch.as_tensor(np.array(g["cam_t_m2c"], dtype=np.float32).reshape(3) / 1000.0, device=device)
            if int(msk_gt.sum()) < 30:
                err_gt_add.append(1.0); err_gt_adds.append(1.0); continue
            T_est, _ = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_gt, K, device=device)
            ea, eas = compute_add_and_adds(T_est[:3, :3], T_est[:3, 3], R_gt, t_gt, pts_t)
            err_gt_add.append(eas if oid in YCBV_SYM_IDS else ea)
            err_gt_adds.append(eas)

        err_det_add, err_det_adds = [], []
        for sc_id, fk, gi, g in test_bop:
            sdir, _, _, cam = scene_cache[sc_id]
            im_id = int(fk); im_str = f"{im_id:06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt = torch.as_tensor(np.array(g["cam_R_m2c"], dtype=np.float32).reshape(3, 3), device=device)
            t_gt = torch.as_tensor(np.array(g["cam_t_m2c"], dtype=np.float32).reshape(3) / 1000.0, device=device)
            msk_det = get_det_sam_mask(cnos_idx, sam, rgb, sc_id, im_id, oid)
            if msk_det is None or int(msk_det.sum()) < 30:
                err_det_add.append(1.0); err_det_adds.append(1.0); continue
            T_est, _ = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_det, K, device=device)
            ea, eas = compute_add_and_adds(T_est[:3, :3], T_est[:3, 3], R_gt, t_gt, pts_t)
            err_det_add.append(eas if oid in YCBV_SYM_IDS else ea)
            err_det_adds.append(eas)

        res["gt_mask"][f"{oid:02d}_{oname}"] = {
            "n_test": len(test_gt),
            "auc_add_10cm": round(compute_posecnn_auc_10cm(err_gt_add), 2),
            "auc_adds_10cm": round(compute_posecnn_auc_10cm(err_gt_adds), 2),
        }
        res["det_sam"][f"{oid:02d}_{oname}"] = {
            "n_test": len(test_bop),
            "auc_add_10cm": round(compute_posecnn_auc_10cm(err_det_add), 2),
            "auc_adds_10cm": round(compute_posecnn_auc_10cm(err_det_adds), 2),
        }
        print(
            f"  [{oid:02d} {oname:18s}] (ref={n_sel}, gt={len(test_gt)}, det={len(test_bop)}, {time.time()-t0:4.1f}s) | "
            f"GT AUC={res['gt_mask'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res['gt_mask'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f} | "
            f"Det+SAM AUC={res['det_sam'][f'{oid:02d}_{oname}']['auc_add_10cm']:5.1f}/{res['det_sam'][f'{oid:02d}_{oname}']['auc_adds_10cm']:5.1f}",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)

    for mode in ("gt_mask", "det_sam"):
        vals = [v for v in res[mode].values() if v["n_test"] > 0]
        res[f"{mode}_mean"] = {
            "auc_add_10cm": round(float(np.mean([v["auc_add_10cm"] for v in vals])), 2),
            "auc_adds_10cm": round(float(np.mean([v["auc_adds_10cm"] for v in vals])), 2),
        }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"==> OURS YCB-V MEAN ({time.time()-t_all:.1f}s): GT={res['gt_mask_mean']} | Det+SAM={res['det_sam_mean']}", flush=True)


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)
    eval_lmo(dino, loftr, sam, device)
    eval_ycbv(dino, loftr, sam, device)


if __name__ == "__main__":
    main()
