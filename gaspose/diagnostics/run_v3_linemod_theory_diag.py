"""
V3 LINEMOD 1-in-10 Theory & Sampling Diagnostics:
  1. Exact Contour-Gap Law (Proposition 1):
     Computes exact 2N great-circle intersections C_k cap C_q on query contour circle C_q ->
     per-sample g_hat(q) = sum(g_i^3) / (24*pi).
     Correlates g_hat(q) with per-sample measured silhouette error e_sil on LINEMOD 1-in-10
     across N in {2, 3, 4, 6, 8}, and reports LINEMOD reference vs query elevation distributions.
  2. First-Moment vs Second-Moment at N* (Corollary 1):
     Measures signed mean e_sil (1st moment), pixelwise RMS delta_sil (2nd moment),
     and fraction of pixels with w*_sil < 0.5 across N in {2, 3, 4, 8}.
  3. Coarse Hypothesis Sampling Recall (Review #4):
     Compares inplane_step = 180 deg (30 poses) vs 60 deg (90 poses) vs 30 deg (180 poses)
     on LINEMOD 1-in-10 (top-8 recall within 15 deg and 30 deg of GT rotation).
"""
import json
import math
import os
import sys
import time

import cv2
import kornia
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    carve_visual_hull_surface,
    select_uniform_ref_indices,
)
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}


def compute_contour_gap_g_hat(q_dir: np.ndarray, ref_dirs: np.ndarray) -> tuple:
    """
    Exact Proposition 1 contour-gap integral on query contour circle C_q = {n : n . q = 0}:
      Each reference circle C_k = {n : n . v_k = 0} meets C_q at antipodal pair +- (q x v_k) / ||q x v_k||.
      Returns (g_hat = sum(g_i^3)/(24*pi), g_max).
    """
    q = q_dir / (np.linalg.norm(q_dir) + 1e-8)
    # Orthonormal basis (e1, e2) spanning C_q
    ref_up = np.array([0.0, 0.0, 1.0]) if abs(q[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref_up, q)
    e1 /= np.linalg.norm(e1) + 1e-8
    e2 = np.cross(q, e1)

    angles = []
    for v in ref_dirs:
        c = np.cross(q, v)
        nc = np.linalg.norm(c)
        if nc < 1e-6:
            continue
        c /= nc
        ang = math.atan2(float(np.dot(c, e2)), float(np.dot(c, e1)))  # in [-pi, pi]
        angles.append(ang % (2.0 * math.pi))
        angles.append((ang + math.pi) % (2.0 * math.pi))

    if len(angles) < 2:
        return float(math.pi ** 2 / 6.0), float(math.pi)
    angles = np.sort(np.array(angles, dtype=np.float64))
    gaps = np.diff(np.append(angles, angles[0] + 2.0 * math.pi))
    g_hat = float(np.sum(gaps ** 3) / (24.0 * math.pi))
    g_max = float(np.max(gaps))
    return g_hat, g_max


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10:
        return 0.0
    xm, ym = x - x.mean(), y - y.mean()
    d = float(np.sqrt((xm ** 2).sum() * (ym ** 2).sum()))
    return float((xm * ym).sum() / d) if d > 1e-12 else 0.0


def main():
    lm_root = "/home/yluo/datasplace/lm"
    models_dir = os.path.join(lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(lm_root, "models")
    device = torch.device("cuda")
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")

    N_list = [2, 3, 4, 6, 8]
    diag = {"N_list": N_list, "contour_gap_per_N": {}, "elevation_stats": {}, "sampling_recall": {}}

    # Preload LINEMOD metadata & meshes
    obj_cache = {}
    all_qry_elevs = []
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)
        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        elevs = []
        for R, t in zip(R_all, t_all):
            c_obj = -(R.T @ t)
            c_obj /= np.linalg.norm(c_obj) + 1e-8
            elevs.append(math.degrees(math.asin(np.clip(c_obj[2], -1.0, 1.0))))
        all_qry_elevs.extend(elevs)
        mesh = load_mesh_meters(models_dir, oid)
        obj_cache[oid] = {
            "name": oname, "sdir": sdir, "fks": fks, "cam_data": cam_data,
            "R_all": R_all, "t_all": t_all, "elevs": elevs,
            "p3d_mesh": p3d_ren.prepare_mesh(oid, mesh),
        }

    diag["elevation_stats"]["query_all_deg"] = {
        "min": float(np.min(all_qry_elevs)),
        "p10": float(np.percentile(all_qry_elevs, 10)),
        "p50": float(np.percentile(all_qry_elevs, 50)),
        "p90": float(np.percentile(all_qry_elevs, 90)),
        "max": float(np.max(all_qry_elevs)),
    }
    print(f"[Elevations] Query deg: {diag['elevation_stats']['query_all_deg']}", flush=True)

    # ==================== 1 & 2. CONTOUR-GAP REGRESSION & 1ST vs 2ND MOMENT ====================
    t0 = time.time()
    for n_ref in N_list:
        g_hats, hull_e_sil, gs_e_sil, gs_rms_px, frac_w_lt_05, ref_elevs_n = [], [], [], [], [], []
        below_min_ref_frac = []

        for oid, info in obj_cache.items():
            sdir, fks, cam_data = info["sdir"], info["fks"], info["cam_data"]
            R_all, t_all, p3d_mesh = info["R_all"], info["t_all"], info["p3d_mesh"]
            ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=n_ref)
            ref_set = set(ref_idxs)
            ref_views, ref_dirs = [], []
            ref_el_obj = []
            for idx in ref_idxs:
                fk = fks[idx]
                im_str = f"{int(fk):06d}"
                rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
                msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all[idx], "K": K})
                c_obj = -(R_all[idx].T @ t_all[idx])
                c_obj /= np.linalg.norm(c_obj) + 1e-8
                ref_dirs.append(c_obj)
                ref_el_obj.append(info["elevs"][idx])
            ref_dirs = np.stack(ref_dirs, axis=0)
            ref_elevs_n.extend(ref_el_obj)
            e_min_ref = float(np.min(ref_el_obj))

            # Build Pure Hull proxy & Fitted 3DGS proxy
            means, cols, est_diam, _ = carve_visual_hull_surface(ref_views, grid_res=56, max_points=4500, device="cuda")
            hull_gs = SparseRGB3DGSObject(device="cuda")
            hull_gs.means_obj = means
            hull_gs.colors = cols
            hull_gs.scales = torch.full((len(means), 3), 0.0045, dtype=torch.float32, device=device)
            rot_id = torch.zeros((len(means), 4), dtype=torch.float32, device=device)
            rot_id[:, 0] = 1.0
            hull_gs.rotations = rot_id
            hull_gs.opacities = torch.full((len(means), 1), 0.95, dtype=torch.float32, device=device)
            hull_gs.diameter_m = est_diam

            gs_obj = SparseRGB3DGSObject(device="cuda")
            gs_obj.fit_from_rgb_views(ref_views, iters=300, grid_res=56, max_points=4500)

            # 1-in-10 held-out test frames (cap at 30 evenly spaced per obj for speed -> 390 samples/N)
            test_idxs = [i for i in range(len(fks)) if i not in ref_set][::10]
            if len(test_idxs) > 30:
                sel = np.linspace(0, len(test_idxs) - 1, 30, dtype=int).tolist()
                test_idxs = [test_idxs[i] for i in sel]

            for idx in test_idxs:
                fk = fks[idx]
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float32).reshape(3, 3)
                K_t = torch.from_numpy(K).to(device)
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[:3, 3] = R_all[idx], t_all[idx]
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)

                q_dir = -(R_all[idx].T @ t_all[idx])
                q_dir /= np.linalg.norm(q_dir) + 1e-8
                gh, gm = compute_contour_gap_g_hat(q_dir, ref_dirs)
                below_min_ref_frac.append(float(info["elevs"][idx] < e_min_ref))

                # Render at 160x160 crop around T_gt
                tf_c = tf_from_pose_box3d(T_t, K_t, gs_obj.diameter_m, out_size=(160, 160), crop_ratio=1.2)
                K_eff = torch.bmm(tf_c, K_t.unsqueeze(0))
                m_cad = p3d_ren.render_batch(p3d_mesh, T_t, K_eff, (160, 160))["mask"][0, 0].cpu().numpy()
                m_hull = hull_gs.render_batch(T_t, K_eff, (160, 160))["mask"][0, 0].cpu().numpy()
                m_gs = gs_obj.render_batch(T_t, K_eff, (160, 160))["mask"][0, 0].cpu().numpy()

                a_cad = float(m_cad.sum())
                a_hull = float(m_hull.sum())
                a_gs = float(m_gs.sum())
                if a_cad < 200 or a_gs < 200 or a_hull < 200:
                    continue

                g_hats.append(gh)
                hull_e_sil.append(math.sqrt(a_hull / a_cad) - 1.0)
                gs_e_sil.append(math.sqrt(a_gs / a_cad) - 1.0)

                # Signed distance to boundary of M_cad on symmetric difference M_gs XOR M_cad
                dist_out = distance_transform_edt(~m_cad)
                dist_in = distance_transform_edt(m_cad)
                xor_m = m_gs ^ m_cad
                delta_px = np.where(m_gs & (~m_cad), dist_out, np.where((~m_gs) & m_cad, -dist_in, 0.0))
                fg_union = m_gs | m_cad
                # Second moment over silhouette pixels (fg_union)
                d_fg = delta_px[fg_union]
                gs_rms_px.append(float(np.sqrt(np.mean(d_fg ** 2))))
                sigma_sil = 3.0
                w_fg = (sigma_sil ** 2) / (sigma_sil ** 2 + d_fg ** 2)
                frac_w_lt_05.append(float((w_fg < 0.5).mean()))

        gh_a, he_a, ge_a = np.array(g_hats), np.array(hull_e_sil), np.array(gs_e_sil)
        r_hull = pearson_r(gh_a, he_a)
        r_gs = pearson_r(gh_a, ge_a)
        row = {
            "n_samples": len(g_hats),
            "g_hat_mean_pct": float(gh_a.mean() * 100.0),
            "hull_e_sil_mean_pct": float(he_a.mean() * 100.0),
            "gs_e_sil_mean_pct": float(ge_a.mean() * 100.0),
            "gs_e_sil_std_pct": float(ge_a.std() * 100.0),
            "gs_rms_px": float(np.mean(gs_rms_px)),
            "frac_w_lt_05_pct": float(np.mean(frac_w_lt_05) * 100.0),
            "r_ghat_vs_hull_esil": r_hull,
            "r_ghat_vs_gs_esil": r_gs,
            "ref_elev_min_max_deg": [float(np.min(ref_elevs_n)), float(np.max(ref_elevs_n))],
            "qry_below_min_ref_pct": float(np.mean(below_min_ref_frac) * 100.0),
        }
        diag["contour_gap_per_N"][str(n_ref)] = row
        print(
            f"[N={n_ref}] ({time.time()-t0:4.1f}s) | g_hat={row['g_hat_mean_pct']:5.2f}% | "
            f"Hull e_sil={row['hull_e_sil_mean_pct']:+5.2f}% (r={r_hull:+.3f}) | "
            f"3DGS e_sil={row['gs_e_sil_mean_pct']:+5.2f}%±{row['gs_e_sil_std_pct']:4.2f}% (r={r_gs:+.3f}) | "
            f"RMS={row['gs_rms_px']:4.2f}px, P(w*<0.5)={row['frac_w_lt_05_pct']:4.1f}% | "
            f"qry<e_min={row['qry_below_min_ref_pct']:4.1f}%",
            flush=True,
        )

    # ==================== 3. COARSE HYPOTHESIS SAMPLING RECALL CHECK (N=4, 1-in-10) ====================
    print("\n=== COARSE HYPOTHESIS SAMPLING RECALL (LINEMOD 1-in-10, N=4) ===", flush=True)
    for inplane_step in (180, 60, 30):
        rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=inplane_step, z_min=0.25)
        rot_grid_t = torch.from_numpy(rot_grid).to(device)
        M = len(rot_grid)
        grid_rec15, grid_rec30, top8_rec15, top8_rec30, top8_min_deg = [], [], [], [], []

        for oid, info in obj_cache.items():
            sdir, fks, cam_data = info["sdir"], info["fks"], info["cam_data"]
            R_all, t_all = info["R_all"], info["t_all"]
            ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=4)
            ref_set = set(ref_idxs)
            ref_views = []
            for idx in ref_idxs:
                fk = fks[idx]
                im_str = f"{int(fk):06d}"
                rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
                msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all[idx], "K": K})
            gs_obj = SparseRGB3DGSObject(device="cuda")
            gs_obj.fit_from_rgb_views(ref_views, iters=250, grid_res=56, max_points=4500)

            test_idxs = [i for i in range(len(fks)) if i not in ref_set][::20][:25]
            for idx in test_idxs:
                fk = fks[idx]
                im_str = f"{int(fk):06d}"
                rgb_q = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
                msk_q = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float32).reshape(3, 3)
                K_t = torch.from_numpy(K).to(device)
                R_gt = torch.as_tensor(R_all[idx], dtype=torch.float32, device=device)

                # Rotation error of every grid pose vs GT
                dR = torch.matmul(rot_grid_t, R_gt.T.unsqueeze(0))
                tr = dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2]
                ang_deg = torch.rad2deg(torch.acos(((tr - 1.0) * 0.5).clamp(-1.0, 1.0)))
                grid_rec15.append(float(ang_deg.min().item() < 15.0))
                grid_rec30.append(float(ang_deg.min().item() < 30.0))

                # Coarse RGB + IoU ranking at 64x64
                ys, xs = np.nonzero(msk_q > 0)
                u_c, v_c = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
                w_px, h_px = max(float(xs.max() - xs.min()), 8.0), max(float(ys.max() - ys.min()), 8.0)
                f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
                tz = float(np.clip(f * gs_obj.diameter_m / (0.7 * max(w_px, h_px) + 0.3 * math.sqrt(w_px * h_px)), 0.3, 2.5))
                t0_np = np.array([(u_c - K[0, 2]) * tz / K[0, 0], (v_c - K[1, 2]) * tz / K[1, 1], tz], dtype=np.float32)

                poses_all = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(M, 1, 1)
                poses_all[:, :3, :3] = rot_grid_t
                poses_all[:, :3, 3] = torch.from_numpy(t0_np).to(device).unsqueeze(0)

                tf_64 = tf_from_pose_box3d(poses_all[:1], K_t, gs_obj.diameter_m, out_size=(64, 64), crop_ratio=1.2)
                K_64 = torch.bmm(tf_64, K_t.unsqueeze(0)).expand(M, -1, -1)
                ren64 = gs_obj.render_batch(poses_all, K_64, (64, 64))
                rgb_h, msk_h = ren64["rgb"] / 255.0, ren64["mask"][:, 0].float()
                rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                msk_qt = torch.as_tensor(msk_q.astype(np.float32), dtype=torch.float32, device=device)[None, None]
                rgb_qc = kornia.geometry.transform.warp_perspective(rgb_qt, tf_64, (64, 64), mode="bilinear", align_corners=False) / 255.0
                msk_qc = (kornia.geometry.transform.warp_perspective(msk_qt, tf_64, (64, 64), mode="nearest", align_corners=False) > 0.5)[:, 0].float()

                iou = (msk_h * msk_qc).sum(dim=(1, 2)) / ((msk_h + msk_qc) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
                jm = (msk_h * msk_qc).unsqueeze(1)
                l1 = ((rgb_h - rgb_qc).abs() * jm).sum(dim=(1, 2, 3)) / (3.0 * jm.sum(dim=(1, 2, 3)).clamp(min=1.0))
                top8 = torch.topk(iou - 1.2 * l1, k=8).indices
                best_top8_deg = float(ang_deg[top8].min().item())
                top8_rec15.append(float(best_top8_deg < 15.0))
                top8_rec30.append(float(best_top8_deg < 30.0))
                top8_min_deg.append(best_top8_deg)

        srow = {
            "inplane_step_deg": inplane_step, "n_poses": M,
            "grid_recall_15deg_pct": float(np.mean(grid_rec15) * 100.0),
            "grid_recall_30deg_pct": float(np.mean(grid_rec30) * 100.0),
            "top8_recall_15deg_pct": float(np.mean(top8_rec15) * 100.0),
            "top8_recall_30deg_pct": float(np.mean(top8_rec30) * 100.0),
            "top8_min_rot_med_deg": float(np.median(top8_min_deg)),
        }
        diag["sampling_recall"][f"step_{inplane_step}"] = srow
        print(
            f"  inplane={inplane_step:3d}° (M={M:3d}) | Grid<15°={srow['grid_recall_15deg_pct']:5.1f}%, <30°={srow['grid_recall_30deg_pct']:5.1f}% | "
            f"Top-8<15°={srow['top8_recall_15deg_pct']:5.1f}%, <30°={srow['top8_recall_30deg_pct']:5.1f}% (med min_rot={srow['top8_min_rot_med_deg']:4.1f}°)",
            flush=True,
        )

    out_path = "/home/yluo/buffer/MAPPose/gaspose/results/v3_linemod_theory_diag.json"
    with open(out_path, "w") as f:
        json.dump(diag, f, indent=2)
    print(f"Saved V3 LINEMOD theory diagnostics to {out_path}", flush=True)


if __name__ == "__main__":
    main()
