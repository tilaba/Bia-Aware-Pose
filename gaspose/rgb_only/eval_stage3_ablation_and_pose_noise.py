#!/usr/bin/env python3
"""
Two targeted reviewer experiments on ALL 13 LINEMOD objects (N=64, stride=10):
  1. --mode stage3_ablation: Fine-grained Stage-3 Gated Inpainted-BG 6-DoF ablation under YOLOv5+MobileSAMV2
       - PnP+VER (no Stage-3)
       - +Naive Masked 6-DoF (no inpainting, no safety guard)
       - +Inpainted-BG 6-DoF (no luma/IoU safety guard)
       - +Inpainted-BG 6-DoF + Full Gate (Ours)
  2. --mode pose_noise: Reference camera pose calibration noise robustness
       - Injects (0°, 0mm), (0.5°, 1mm), (1.0°, 2mm), (2.0°, 5mm) Gaussian noise into N=64 reference poses
         prior to onboarding (hull + 3DGS + triangulation).
"""
import argparse
import json
import os
import sys
import time
import types

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_final_alpha_inpaint_lm import (
    compute_alpha_mask_iou,
    solve_pnp_with_inliers,
)
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_alpha_rgb_6dof_refine import (
    fit_alpha_exact_3dgs,
    refine_6dof_rgb_alpha,
)
from gaspose.rgb_only.test_inpaint_unmasked_6dof import refine_6dof_inpaint_unmasked


def build_dino_ref_cache(dino, ref_views, d_gs_rob, device):
    ref_rgbs, ref_msks = [], []
    for rv in ref_views:
        T = torch.eye(4, dtype=torch.float32, device=device)
        T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
        T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
        Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
        tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
        rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
        msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
        ref_rgbs.append((kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
        ref_msks.append(kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
    rd_l, rpf_l, rfg_l = [], [], []
    for s in range(0, len(ref_rgbs), 16):
        rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
        rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
    return torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)


def run_stage3_ablation(args):
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)
    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    variants = ("pnp_ver", "naive_masked", "inpaint_no_guard", "inpaint_full_gate")
    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_stage3_ablation_sam_n64_s10.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "variants": {v: {} for v in variants}}
    print("\n=== Stage-3 Gated Inpainted-BG 6-DoF Ablation (YOLOv5+SAM, N=64, stride=10) ===", flush=True)
    t0_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        yolo_boxes = load_yolo_boxes_for_obj(args.yolo_root, oid)

        ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all_v[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = fit_alpha_exact_3dgs(ref_views, iters=1600, crop_size=224, device="cuda")
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        ref_descs, ref_pfs, ref_fgs = build_dino_ref_cache(dino, ref_views, d_gs_rob, device)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        st = {v: {"add": [], "p2d": [], "5cm5": [], "rot": []} for v in variants}

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            if int(m_sam.sum()) < 50:
                for v in variants:
                    st[v]["add"].append(0.0); st[v]["p2d"].append(0.0); st[v]["5cm5"].append(0.0); st[v]["rot"].append(180.0)
                continue

            T_pnp, n_inl = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, device=device)
            is_small = d_gs_rob < 0.135
            fg_luma = float(rgb[m_sam].mean()) / 255.0
            trig_base = (n_inl < 120) or is_small
            trig_full = trig_base and (fg_luma >= 0.18 or n_inl < 45)

            if trig_base:
                T_masked = refine_6dof_rgb_alpha(gs, T_pnp, rgb, m_sam, K, n_steps=55, size=192)
                T_inp = refine_6dof_inpaint_unmasked(gs, T_pnp, rgb, m_sam, K, alpha_w=0.05, n_steps=55, size=192)
                if trig_full:
                    iou0 = compute_alpha_mask_iou(gs, T_pnp, rgb, m_sam, K, size=160)
                    iou1 = compute_alpha_mask_iou(gs, T_inp, rgb, m_sam, K, size=160)
                    T_full = T_inp if (iou1 >= iou0 - 0.02) else T_pnp
                else:
                    T_full = T_pnp
            else:
                T_masked = T_inp = T_full = T_pnp

            for v, Tc in (("pnp_ver", T_pnp), ("naive_masked", T_masked), ("inpaint_no_guard", T_inp), ("inpaint_full_gate", T_full)):
                ev = eval_pose_metrics(Tc.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                st[v]["add"].append(ev["add01d"]); st[v]["p2d"].append(ev["proj2d"]); st[v]["5cm5"].append(ev["5cm5deg"]); st[v]["rot"].append(ev["rot_deg"])

        for v in variants:
            summary["variants"][v][oname] = {
                "add01d": round(100.0 * float(np.mean(st[v]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[v]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[v]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[v]["rot"])), 2),
            }
        print(
            f"  [{oid:02d} {oname:11s}] PnP={summary['variants']['pnp_ver'][oname]['add01d']:5.1f}% | "
            f"Masked={summary['variants']['naive_masked'][oname]['add01d']:5.1f}% | "
            f"InpNoGuard={summary['variants']['inpaint_no_guard'][oname]['add01d']:5.1f}% | "
            f"FullGate={summary['variants']['inpaint_full_gate'][oname]['add01d']:5.1f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    summary["mean"] = {}
    for v in variants:
        vals = list(summary["variants"][v].values())
        summary["mean"][v] = {m: round(float(np.mean([r[m] for r in vals])), 2) for m in ("add01d", "proj2d", "5cm5deg", "med_rot")}
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> Stage-3 Ablation DONE ({time.time()-t0_all:.1f}s):", summary["mean"], flush=True)


def perturb_pose(R, t, rot_deg, trans_mm, rng):
    if rot_deg > 0:
        axis = rng.normal(size=3)
        axis /= (np.linalg.norm(axis) + 1e-8)
        ang = np.deg2rad(rng.normal(0.0, rot_deg))
        dR, _ = cv2.Rodrigues(axis * ang)
        R_n = dR @ R
    else:
        R_n = R.copy()
    if trans_mm > 0:
        t_n = t + rng.normal(0.0, trans_mm / 1000.0, size=3)
    else:
        t_n = t.copy()
    return R_n, t_n


def run_pose_noise(args):
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    noise_levels = [(0.0, 0.0), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0)]
    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_ref_pose_noise_n64_s10.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "levels": {}}
    print("\n=== Reference Pose Calibration Noise Robustness (N=64, PnP+VER, stride=10) ===", flush=True)
    t0_all = time.time()

    for rot_deg, trans_mm in noise_levels:
        key = f"rot{rot_deg:.1f}_t{trans_mm:.1f}"
        summary["levels"][key] = {"rot_deg": rot_deg, "trans_mm": trans_mm, "per_obj": {}}
        rng = np.random.default_rng(42)

        for oid, oname in LINEMOD_OBJECTS.items():
            sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
            gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
            cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
            fks = sorted(gt.keys(), key=int)
            R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
            t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

            ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
            ref_set = set(ref_idxs)
            ref_views = []
            for i in ref_idxs:
                R_n, t_n = perturb_pose(R_all[i], t_all_v[i], rot_deg, trans_mm, rng)
                ref_views.append({
                    "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                    "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                    "R": R_n, "t": t_n,
                    "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
                })

            gs = SparseRGB3DGSObject(device="cuda")
            gs.fit_from_rgb_views(ref_views, iters=350, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
            pts_gs = gs.means_obj.cpu().numpy()
            d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
            ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
            ref_descs, ref_pfs, ref_fgs = build_dino_ref_cache(dino, ref_views, d_gs_rob, device)

            mesh = load_mesh_meters(models_dir, oid)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
            diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
            is_sym = oid in SYMMETRIC_IDS

            test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
            adds, p2ds, f55s, rots = [], [], [], []
            for idx in test_idxs:
                fid = int(fks[idx])
                rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
                msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
                K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
                Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
                T_pnp, _ = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_gt, K, device=device)
                ev = eval_pose_metrics(T_pnp.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                adds.append(ev["add01d"]); p2ds.append(ev["proj2d"]); f55s.append(ev["5cm5deg"]); rots.append(ev["rot_deg"])

            summary["levels"][key]["per_obj"][oname] = {
                "add01d": round(100.0 * float(np.mean(adds)), 2),
                "proj2d": round(100.0 * float(np.mean(p2ds)), 2),
                "5cm5deg": round(100.0 * float(np.mean(f55s)), 2),
                "med_rot": round(float(np.median(rots)), 2),
            }

        vals = list(summary["levels"][key]["per_obj"].values())
        summary["levels"][key]["mean"] = {m: round(float(np.mean([r[m] for r in vals])), 2) for m in ("add01d", "proj2d", "5cm5deg", "med_rot")}
        print(f"  [Noise ({rot_deg:.1f} deg, {trans_mm:.1f} mm)] Mean: {summary['levels'][key]['mean']}", flush=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    print(f"==> Pose Noise Robustness DONE ({time.time()-t0_all:.1f}s)!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["stage3_ablation", "pose_noise", "both"])
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()
    torch.manual_seed(42); np.random.seed(42)

    if args.mode in ("stage3_ablation", "both"):
        run_stage3_ablation(args)
    if args.mode in ("pose_noise", "both"):
        run_pose_noise(args)


if __name__ == "__main__":
    main()
