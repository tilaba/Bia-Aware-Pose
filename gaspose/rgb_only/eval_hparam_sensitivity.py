#!/usr/bin/env python3
"""
Hyperparameter sensitivity study on ALL 13 LINEMOD objects (N=64, diagnostic stride=20, PnP+VER):
  - Soft-vote ratio: vote_ratio in {0.75, 0.82 (default), 0.90}
  - Opaque surface depth threshold: alpha_thresh in {0.50, 0.65 (default), 0.80}
  - Boundary weight width: sigma_px in {2.0, 4.0 (default), 8.0}
"""
import argparse
import json
import os
import sys
import time

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, solve_dinov2_loftr_fused
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    compute_boundary_reliability_weight,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf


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


def eval_config_on_obj(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, test_data, pts_t, diam_gt, is_sym, device):
    add_ok, p2d_ok, f55_ok, rots = [], [], [], []
    for item in test_data:
        _, _, T_best, _ = solve_dinov2_loftr_fused(
            dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs,
            item["rgb"], item["mask"], item["K"], top_k_ret=8, device=device,
        )
        K_t = torch.as_tensor(item["K"], dtype=torch.float32, device=device)
        m = eval_pose_metrics(
            T_best.cpu().numpy(), item["R"], item["t"], pts_t, K_t, diam_gt, is_sym, device
        )
        add_ok.append(m["add01d"])
        p2d_ok.append(m["proj2d"])
        f55_ok.append(m["5cm5deg"])
        rots.append(m["rot_deg"])
    return {
        "n_frames": len(add_ok),
        "add01d": round(float(np.mean(add_ok) * 100.0), 2),
        "proj2d": round(float(np.mean(p2d_ok) * 100.0), 2),
        "5cm5deg": round(float(np.mean(f55_ok) * 100.0), 2),
        "med_rot": round(float(np.median(rots)), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only_sigma", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    cfg_names = [
        "default_v82_a65_s4",
        "vote_075",
        "vote_090",
        "alpha_050",
        "alpha_080",
        "sigma_2",
        "sigma_8",
    ]
    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_hparam_sensitivity_n{args.n_ref}_s{args.frame_stride}.json"
    if args.only_sigma and os.path.exists(out_json):
        summary = json.load(open(out_json))
        print(f"[Resume] Loaded existing {out_json}; recomputing sigma_2 and sigma_8 only.", flush=True)
    else:
        summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "results": {c: {} for c in cfg_names}}

    t0_all = time.time()
    print(f"=== Hyperparameter Sensitivity (N={args.n_ref}, stride={args.frame_stride}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        test_data = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in test_idxs
        ]

        # 1. Default 3DGS (vote_ratio=0.82)
        torch.manual_seed(args.seed)
        gs_def = SparseRGB3DGSObject(device="cuda")
        gs_def.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05, vote_ratio=0.82)
        pts_gs = gs_def.means_obj.cpu().numpy()
        d_def = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_descs, ref_pfs, ref_fgs = build_dino_ref_cache(dino, ref_views, d_def, device)

        # Default cache (alpha=0.65, sigma=4.0)
        if not args.only_sigma:
            rc_def, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs_def, loftr, d_def, out_size=(320, 320), device=device, alpha_thresh=0.65, sigma_px=4.0)
            summary["results"]["default_v82_a65_s4"][oname] = eval_config_on_obj(dino, loftr, gs_def, rc_def, ref_descs, ref_pfs, ref_fgs, test_data, pts_t, diam_gt, is_sym, device)

        # Sigma sweeps (rebuild w_hyb cleanly via build_hybrid_tri_3dgs_ref_cache!)
        for sig, cname in [(2.0, "sigma_2"), (8.0, "sigma_8")]:
            rc_s, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs_def, loftr, d_def, out_size=(320, 320), device=device, alpha_thresh=0.65, sigma_px=sig)
            summary["results"][cname][oname] = eval_config_on_obj(dino, loftr, gs_def, rc_s, ref_descs, ref_pfs, ref_fgs, test_data, pts_t, diam_gt, is_sym, device)

        if not args.only_sigma:
            # Alpha threshold sweeps (reuse gs_def)
            for ath, cname in [(0.50, "alpha_050"), (0.80, "alpha_080")]:
                rc_a, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs_def, loftr, d_def, out_size=(320, 320), device=device, alpha_thresh=ath, sigma_px=4.0)
                summary["results"][cname][oname] = eval_config_on_obj(dino, loftr, gs_def, rc_a, ref_descs, ref_pfs, ref_fgs, test_data, pts_t, diam_gt, is_sym, device)

            # Soft-vote ratio sweeps
            for vr, cname in [(0.75, "vote_075"), (0.90, "vote_090")]:
                torch.manual_seed(args.seed)
                gs_v = SparseRGB3DGSObject(device="cuda")
                gs_v.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05, vote_ratio=vr)
                pts_v = gs_v.means_obj.cpu().numpy()
                d_v = float(np.linalg.norm(np.percentile(pts_v, 98, axis=0) - np.percentile(pts_v, 2, axis=0)))
                rd_v, rpf_v, rfg_v = build_dino_ref_cache(dino, ref_views, d_v, device)
                rc_v, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs_v, loftr, d_v, out_size=(320, 320), device=device, alpha_thresh=0.65, sigma_px=4.0)
                summary["results"][cname][oname] = eval_config_on_obj(dino, loftr, gs_v, rc_v, rd_v, rpf_v, rfg_v, test_data, pts_t, diam_gt, is_sym, device)

        r = summary["results"]
        print(
            f"  [{oid:02d} {oname:11s}] def={r['default_v82_a65_s4'][oname]['add01d']:5.1f} | "
            f"v75={r['vote_075'][oname]['add01d']:5.1f} v90={r['vote_090'][oname]['add01d']:5.1f} | "
            f"a50={r['alpha_050'][oname]['add01d']:5.1f} a80={r['alpha_080'][oname]['add01d']:5.1f} | "
            f"s2={r['sigma_2'][oname]['add01d']:5.1f} s8={r['sigma_8'][oname]['add01d']:5.1f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    summary["mean"] = {}
    print("\n=== ALL-13 MEAN ===", flush=True)
    for cname in cfg_names:
        vals = list(summary["results"][cname].values())
        summary["mean"][cname] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
        }
        m = summary["mean"][cname]
        print(f"  {cname:20s}: ADD={m['add01d']:5.2f}% | P2D={m['proj2d']:5.2f}% | 5cm5={m['5cm5deg']:5.2f}% | Rot={m['med_rot']:4.2f} deg", flush=True)

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved to {out_json} in {time.time()-t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
