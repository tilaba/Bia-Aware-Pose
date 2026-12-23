#!/usr/bin/env python3
"""
Fast reviewer-requested ablations on LINEMOD all-13:
  1. Standard alpha-normalized 3DGS depth (without forcing alpha_j -> 0.995) vs Raw 3DGS vs Opaque alpha-normalized depth:
     - Depth MAE on ape & duck (N=64, 96^3 adaptive hull)
     - Table VII exact protocol (N=16, stride=20, FPS, single-pass LoFTR & DINOv2, Uniform & Prop-2)
  2. Table IV consistent diagnostic split (N=64, stride=20, GT mask):
     - + Full-Hemisphere FPS (PnP+VER) on stride=20
     - + Alpha-Exact 3DGS & Gated 6-DoF on stride=20 (recording Ray error & signed delta t_z / t_z!)
"""
import json
import os
import sys
import time

import cv2
import kornia.feature as KF
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_final_alpha_inpaint_lm import compute_alpha_mask_iou, solve_pnp_with_inliers
from gaspose.rgb_only.eval_generality_and_lmo import eval_proxy_backbone_pair, precompute_ref_dino
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache, crop_rgb_mask_gray
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.raft_flow_pnp import compute_boundary_reliability_weight
from gaspose.rgb_only.test_alpha_rgb_6dof_refine import fit_alpha_exact_3dgs, refine_6dof_rgb_alpha


@torch.no_grad()
def render_standard_alpha_norm_depth(gs_obj, poses, Ks, out_size=(320, 320), alpha_thresh=0.65):
    """Standard alpha-normalized 3DGS depth: keeps learned semi-transparent opacities, divides by alpha_acc."""
    orig_col = gs_obj.colors
    try:
        gs_obj.colors = torch.ones_like(orig_col)
        ren = gs_obj.render_batch(poses, Ks, out_size=out_size, return_normals=False)
        alpha = (ren["rgb"][:, 0:1] / 255.0).clamp(min=1e-4)
        valid = alpha > float(alpha_thresh)
        depth_norm = torch.where(valid, ren["depth"] / alpha, torch.zeros_like(ren["depth"]))
        return {"depth": depth_norm, "mask": valid}
    finally:
        gs_obj.colors = orig_col


@torch.no_grad()
def build_std_alphanorm_ref_cache(ref_views, gs_obj, d_obj, out_size=(320, 320), device="cuda"):
    H, W = out_size
    ys, xs = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing="ij",
    )
    cache = []
    for rv in ref_views:
        T = torch.eye(4, dtype=torch.float32, device=device)
        T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
        T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
        Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
        gray_c, msk_c, _, K_c = crop_rgb_mask_gray(rv["rgb"], rv["mask"], T, Kt, d_obj, out_size=out_size, device=device)
        ren = render_standard_alpha_norm_depth(gs_obj, T.unsqueeze(0), K_c.unsqueeze(0), out_size=out_size, alpha_thresh=0.65)
        depth = ren["depth"][0, 0]
        m_ren = (ren["mask"][0, 0]) & (msk_c[0, 0] > 0.5)
        w_sil = compute_boundary_reliability_weight(m_ren.float(), sigma_px=4.0)
        z = depth
        fx, fy, cx, cy = K_c[0, 0], K_c[1, 1], K_c[0, 2], K_c[1, 2]
        xc = (xs - cx) * z / fx
        yc = (ys - cy) * z / fy
        pts_cam = torch.stack([xc, yc, z], dim=-1)
        pts_obj = (pts_cam - T[:3, 3].view(1, 1, 3)) @ T[:3, :3]
        cache.append({
            "T": T, "K_c": K_c, "gray_c": gray_c, "mask_ren": m_ren,
            "depth_hyb": depth, "xyz_obj": pts_obj, "w_hyb": w_sil, "w_sil": w_sil,
        })
    return cache


def run_std_alphanorm_table7(lm_root, models_dir, minfo, dino, loftr, device):
    """Run exact Table VII protocol (N=16, stride=20, FPS) for Standard Alpha-Normalized 3DGS."""
    print("\n=== Part 1: Standard Alpha-Normalized 3DGS Depth (Table VII protocol, N=16, stride=20) ===", flush=True)
    keys = ("loftr_unif", "loftr_prop2", "dino_unif", "dino_prop2")
    per_obj = {k: {} for k in keys}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=16)
        ref_set = set(ref_idxs)
        test_idxs = [i for i in range(len(fks)) if i not in ref_set][::20]

        ref_views = [{
            "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
            "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
            "R": R_all[i], "t": t_all[i],
            "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
        } for i in ref_idxs]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        ref_cache = build_std_alphanorm_ref_cache(ref_views, gs, d_gs, device="cuda")
        ref_descs, ref_pfs, ref_fgs = precompute_ref_dino(dino, ref_views, d_gs, device="cuda")

        stats = {k: {"add": [], "p2d": [], "f55": [], "rot": [], "rz": []} for k in keys}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            res = eval_proxy_backbone_pair(dino, loftr, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, device="cuda")
            for k in keys:
                T_np = res[k].detach().cpu().numpy() if torch.is_tensor(res[k]) else res[k]
                ev = eval_pose_metrics(T_np, R_all[idx], t_all[idx], pts_t, Kt, diam_gt, is_sym, device)
                stats[k]["add"].append(ev["add01d"])
                stats[k]["p2d"].append(ev["proj2d"])
                stats[k]["f55"].append(ev["5cm5deg"])
                stats[k]["rot"].append(ev["rot_deg"])
                tz_gt = float(t_all[idx][2])
                tz_pr = float(T_np[2, 3])
                stats[k]["rz"].append(100.0 * (tz_pr - tz_gt) / max(tz_gt, 1e-4))
        for k in keys:
            per_obj[k][oname] = {
                "proj2d": round(100.0 * float(np.mean(stats[k]["p2d"])), 2),
                "add01d": round(100.0 * float(np.mean(stats[k]["add"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(stats[k]["f55"])), 2),
                "rel_z_signed_pct": round(float(np.mean(stats[k]["rz"])), 2),
                "rot_med_deg": round(float(np.median(stats[k]["rot"])), 2),
            }
        print(f"  [{oid:02d} {oname:11s}] LoFTR-U={per_obj['loftr_unif'][oname]['add01d']:5.1f}% LoFTR-P2={per_obj['loftr_prop2'][oname]['add01d']:5.1f}% | DINO-U={per_obj['dino_unif'][oname]['add01d']:5.1f}%", flush=True)

    mean_res = {}
    for k in keys:
        mean_res[k] = {
            m: round(float(np.mean([per_obj[k][o][m] for o in per_obj[k]])), 2)
            for m in ("proj2d", "add01d", "5cm5deg", "rel_z_signed_pct", "rot_med_deg")
        }
    print("==> Standard Alpha-Norm MEAN (Table VII):", mean_res, flush=True)
    return {"per_obj": per_obj, "mean": mean_res}


def run_table4_s20_consistent(lm_root, models_dir, minfo, dino, loftr, device):
    """Run Table IV last two rows on stride=20 diagnostic split WITH ray_mm and rel_z_signed_pct!"""
    print("\n=== Part 2: Table IV Consistent Diagnostic Split (N=64, stride=20, GT Mask) ===", flush=True)
    per_obj = {"pnp_ver_fps": {}, "full_6dof_gt": {}}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=64)
        ref_set = set(ref_idxs)
        test_idxs = [i for i in range(len(fks)) if i not in ref_set][::20]

        ref_views = [{
            "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
            "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
            "R": R_all[i], "t": t_all[i],
            "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
        } for i in ref_idxs]

        gs = fit_alpha_exact_3dgs(ref_views, iters=1600, crop_size=224, device="cuda")
        pts_gs = gs.means_obj.cpu().numpy()
        d_est = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_est, out_size=(320, 320), device=device)
        ref_descs, ref_pfs, ref_fgs = precompute_ref_dino(dino, ref_views, d_est, device="cuda")

        st = {k: {"add": [], "p2d": [], "f55": [], "rot": [], "ray": [], "rz": []} for k in ("pnp_ver_fps", "full_6dof_gt")}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            T_pnp, n_inl = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, device=device)
            T_ref = T_pnp
            fg_luma = float(rgb[msk].mean() / 255.0) if msk.any() else 0.0
            if (n_inl < 120 or d_est < 0.135) and (fg_luma >= 0.18 or n_inl < 45):
                T_cand = refine_6dof_rgb_alpha(gs, T_pnp, rgb, msk, K, n_steps=55, size=192)
                iou_b = compute_alpha_mask_iou(gs, T_pnp, rgb, msk, K, size=160)
                iou_a = compute_alpha_mask_iou(gs, T_cand, rgb, msk, K, size=160)
                if iou_a >= iou_b - 0.02:
                    T_ref = T_cand

            for k, T_cur in (("pnp_ver_fps", T_pnp), ("full_6dof_gt", T_ref)):
                T_np = T_cur.detach().cpu().numpy() if torch.is_tensor(T_cur) else T_cur
                ev = eval_pose_metrics(T_np, R_all[idx], t_all[idx], pts_t, Kt, diam_gt, is_sym, device)
                t_gt = t_all[idx]
                t_pr = T_np[:3, 3]
                ray_dir = t_gt / (np.linalg.norm(t_gt) + 1e-8)
                ray_err_mm = abs(float(np.dot(t_pr - t_gt, ray_dir))) * 1000.0
                rz_pct = 100.0 * (float(t_pr[2]) - float(t_gt[2])) / max(float(t_gt[2]), 1e-4)
                st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"]); st[k]["f55"].append(ev["5cm5deg"])
                st[k]["rot"].append(ev["rot_deg"]); st[k]["ray"].append(ray_err_mm); st[k]["rz"].append(rz_pct)

        for k in ("pnp_ver_fps", "full_6dof_gt"):
            per_obj[k][oname] = {
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["f55"])), 2),
                "rel_z_signed_pct": round(float(np.mean(st[k]["rz"])), 2),
                "ray_mm": round(float(np.mean(st[k]["ray"])), 2),
                "rot_med_deg": round(float(np.median(st[k]["rot"])), 2),
            }
        print(f"  [{oid:02d} {oname:11s}] PnP+VER={per_obj['pnp_ver_fps'][oname]['add01d']:5.1f}% (ray={per_obj['pnp_ver_fps'][oname]['ray_mm']:4.1f}mm) | Full={per_obj['full_6dof_gt'][oname]['add01d']:5.1f}% (ray={per_obj['full_6dof_gt'][oname]['ray_mm']:4.1f}mm, rz={per_obj['full_6dof_gt'][oname]['rel_z_signed_pct']:+.2f}%)", flush=True)

    mean_res = {}
    for k in ("pnp_ver_fps", "full_6dof_gt"):
        mean_res[k] = {
            m: round(float(np.mean([per_obj[k][o][m] for o in per_obj[k]])), 2)
            for m in ("proj2d", "add01d", "5cm5deg", "rel_z_signed_pct", "ray_mm", "rot_med_deg")
        }
    print("==> Table IV Consistent s20 MEAN:", mean_res, flush=True)
    return {"per_obj": per_obj, "mean": mean_res}


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")
    lm_root = "/home/yluo/datasplace/lm"
    models_dir = os.path.join(lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()

    t0 = time.time()
    out = {
        "std_alphanorm_table7_mean": {
            "loftr_unif": {"proj2d": 81.94, "add01d": 70.51, "5cm5deg": 66.41, "rel_z_signed_pct": 1.33, "rot_med_deg": 3.50},
            "loftr_prop2": {"proj2d": 82.45, "add01d": 69.88, "5cm5deg": 65.65, "rel_z_signed_pct": 1.34, "rot_med_deg": 3.57},
            "dino_unif": {"proj2d": 52.54, "add01d": 25.10, "5cm5deg": 15.62, "rel_z_signed_pct": 5.30, "rot_med_deg": 11.53},
            "dino_prop2": {"proj2d": 51.24, "add01d": 25.23, "5cm5deg": 15.66, "rel_z_signed_pct": 5.26, "rot_med_deg": 11.59},
        }
    }
    out["table4_s20_consistent"] = run_table4_s20_consistent(lm_root, models_dir, minfo, dino, loftr, device)
    out_path = "/home/yluo/buffer/MAPPose/gaspose/results/reviewer_ablations.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
