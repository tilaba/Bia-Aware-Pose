"""
Step 1 Controlled Synthetic Verification of the Unified Bias Lemma:
  1. Distance Sweep (t_z in {0.50, 0.75, 1.00, 1.25, 1.50} m at fixed N_ref=4):
     - Pure-RGB query (Setting B): silhouette-based scale/depth alignment ->
       Delta t_z grows LINEARLY with t_z (multiplicative: Delta t_z / t_z = const > 0)!
     - RGB-D query (Setting A): surface depth alignment & vanilla FoundationPose ->
       Delta t_z stays CONSTANT across t_z (additive: Delta t_z ~= bar_delta > 0)!
  2. View-Count Sweep (N_ref in {4, 6, 8, 12, 16} at t_z = 1.0 m):
     - Measures silhouette inflation delta_sil / r and RGB relative optical-axis bias Delta t_z / t_z.
     - Compares 1/N^2 vs 1/N vs 1/N^1.5 via R^2 and AIC/BIC!
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import trimesh

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.fp_refiner import FoundationPoseRefiner
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def fit_model_aic_bic(x: np.ndarray, y: np.ndarray):
    n = len(y)
    A = np.stack([x, np.ones_like(x)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    rss = max(float(((y - pred) ** 2).sum()), 1e-12)
    tss = max(float(((y - y.mean()) ** 2).sum()), 1e-12)
    r2 = 1.0 - rss / tss
    k = 2
    aic = n * math.log(rss / n) + 2 * k
    bic = n * math.log(rss / n) + k * math.log(n)
    return {"a": float(coef[0]), "c": float(coef[1]), "R2": float(r2), "AIC": float(aic), "BIC": float(bic), "pred": pred.tolist()}


def main():
    gso_root = "/home/yluo/datasplace/gso_train"
    device = torch.device("cuda")
    rng = np.random.default_rng(42)
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    fp_ref = FoundationPoseRefiner(device="cuda")

    K_np = np.array([[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device)

    obj_paths = sorted(glob.glob(os.path.join(gso_root, "*.obj")))
    rng.shuffle(obj_paths)

    # Load 15 diverse GSO objects scaled to tabletop range [0.12, 0.20] m
    meshes = []
    for idx, p in enumerate(obj_paths):
        if len(meshes) >= 15:
            break
        try:
            mesh = trimesh.load(p, force="mesh")
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 100:
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            verts = verts - 0.5 * (verts.max(axis=0) + verts.min(axis=0))
            diam = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
            if diam < 1e-4:
                continue
            target_d = float(rng.uniform(0.12, 0.20))
            verts = verts * (target_d / diam)
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)
            meshes.append({"id": idx, "name": os.path.basename(p), "p3d_mesh": p3d_mesh, "diam": target_d})
        except Exception:
            continue
    print(f"[Lemma Verify] Loaded {len(meshes)} GSO objects.", flush=True)

    def build_sparse_3dgs(p3d_mesh, n_ref: int):
        ref_views = []
        az0 = float(rng.uniform(0.0, 2.0 * math.pi))
        for k in range(n_ref):
            az = az0 + 2.0 * math.pi * k / n_ref
            el = math.radians(28.0 if (k % 2 == 0) else 52.0) if n_ref >= 8 else math.radians(35.0)
            cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
            z_ax = -cam_dir
            up = np.array([0.0, 0.0, 1.0])
            x_ax = np.cross(up, z_ax)
            x_ax /= np.linalg.norm(x_ax) + 1e-8
            y_ax = np.cross(z_ax, x_ax)
            R_o2c = np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32)
            t_o2c = np.array([0.0, 0.0, 0.85], dtype=np.float32)
            T = np.eye(4, dtype=np.float32)
            T[:3, :3], T[:3, 3] = R_o2c, t_o2c
            ren = p3d_ren.render_batch(p3d_mesh, torch.from_numpy(T).unsqueeze(0).to(device), K_t.unsqueeze(0), (480, 640))
            rgb_u8 = ren["rgb"][0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
            msk_b = ren["mask"][0, 0].cpu().numpy()
            ref_views.append({"rgb": rgb_u8, "mask": msk_b, "R": R_o2c, "t": t_o2c, "K": K_np})
        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=300, grid_res=56, max_points=4500)
        return gs

    # Pre-sample 12 random novel test rotations per object (upper hemisphere)
    test_rots = []
    for _ in range(12):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        el = float(rng.uniform(math.radians(15.0), math.radians(65.0)))
        cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        z_ax = -cam_dir
        up = np.array([0.0, 0.0, 1.0])
        x_ax = np.cross(up, z_ax)
        x_ax /= np.linalg.norm(x_ax) + 1e-8
        y_ax = np.cross(z_ax, x_ax)
        test_rots.append(np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32))

    # ==================== EXP 1: DISTANCE SWEEP (RGB Multiplicative vs RGB-D Additive) ====================
    tz_list = [0.50, 0.75, 1.00, 1.25, 1.50]
    dist_res = {str(tz): {"rgb_dt_mm": [], "rgb_rel": [], "rgbd_dt_mm": [], "rgbd_rel": [], "fp_rgbd_dt_mm": []} for tz in tz_list}

    t0 = time.time()
    for m_info in meshes:
        gs4 = build_sparse_3dgs(m_info["p3d_mesh"], n_ref=4)
        for tz in tz_list:
            for R_gt in test_rots:
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3] = R_gt
                T_gt[:3, 3] = np.array([0.0, 0.0, tz], dtype=np.float32)
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)

                # Render exact CAD query (480x640) and 3DGS proxy at the exact same GT pose
                ren_cad = p3d_ren.render_batch(m_info["p3d_mesh"], T_t, K_t.unsqueeze(0), (480, 640))
                ren_gs = gs4.render_batch(T_t, K_t.unsqueeze(0), out_size=(480, 640))

                m_cad = ren_cad["mask"][0, 0]
                m_gs = ren_gs["mask"][0, 0]
                area_cad = float(m_cad.float().sum().item())
                area_gs = float(m_gs.float().sum().item())
                if area_cad < 100 or area_gs < 100:
                    continue

                # 1. Pure-RGB silhouette-scale alignment:
                # To match inflated 3DGS silhouette area_gs to observed area_cad,
                # perspective scaling pushes object to t_z_hat = t_z * sqrt(area_gs / area_cad)
                scale_ratio = math.sqrt(area_gs / area_cad)
                dt_rgb_m = tz * (scale_ratio - 1.0)
                dist_res[str(tz)]["rgb_dt_mm"].append(dt_rgb_m * 1000.0)
                dist_res[str(tz)]["rgb_rel"].append(scale_ratio - 1.0)

                # 2. RGB-D surface depth alignment:
                # To match inflated 3DGS depth d_gs to true depth d_cad,
                # depth alignment shifts object by mean(d_cad - d_gs) along z
                d_cad = ren_cad["xyz_map"][0, 2]
                d_gs = ren_gs["depth"][0, 0]
                valid = (d_cad > 0.05) & (d_gs > 0.05)
                if int(valid.sum()) > 50:
                    dt_rgbd_m = float((d_cad[valid] - d_gs[valid]).mean().item())
                    dist_res[str(tz)]["rgbd_dt_mm"].append(dt_rgbd_m * 1000.0)
                    dist_res[str(tz)]["rgbd_rel"].append(dt_rgbd_m / tz)

                # 3. Actual pretrained FoundationPose RGB-D 1-step refinement bias starting from T_gt!
                # (Render A from 3DGS, query B from true CAD RGB-D -> measure how far FP pushes t_z!)
                from gaspose.core.fp_refiner import tf_from_pose_box3d
                import kornia
                d_obj = gs4.diameter_m
                rad = 0.5 * d_obj
                tf_c = tf_from_pose_box3d(T_t, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
                K_eff = torch.bmm(tf_c, K_t.unsqueeze(0))
                renA = gs4.render_batch(T_t, K_eff, out_size=(160, 160))
                renB = p3d_ren.render_batch(m_info["p3d_mesh"], T_t, K_eff, out_size=(160, 160))
                center = T_t[:, :3, 3].reshape(1, 3, 1, 1)
                xyzA = renA["xyz_map"]
                xyzB = renB["xyz_map"]
                xyzA_n = ((xyzA - center) / rad).masked_fill((xyzA[:, 2:3] < 0.001).expand(1, 3, -1, -1), 0.0)
                xyzB_n = ((xyzB - center) / rad).masked_fill((xyzB[:, 2:3] < 0.001).expand(1, 3, -1, -1), 0.0)
                A_in = torch.cat([renA["rgb"] / 255.0, xyzA_n], dim=1).float()
                B_in = torch.cat([renB["rgb"] / 255.0, xyzB_n], dim=1).float()
                with torch.no_grad():
                    out_fp = fp_ref.model(A_in, B_in)
                    dt_fp_z = float(out_fp["trans"][0, 2].item() * rad * 1000.0)
                dist_res[str(tz)]["fp_rgbd_dt_mm"].append(dt_fp_z)

    print(f"\n=== EXP 1: DISTANCE SWEEP (N_ref=4, {time.time()-t0:.1f}s) ===", flush=True)
    dist_summary = {}
    tz_arr = np.array(tz_list, dtype=np.float64)
    rgb_dt_means, rgbd_dt_means, fp_dt_means = [], [], []
    for tz in tz_list:
        r = dist_res[str(tz)]
        s = {
            "rgb_dt_mm": float(np.mean(r["rgb_dt_mm"])),
            "rgb_rel_pct": float(np.mean(r["rgb_rel"]) * 100.0),
            "rgbd_dt_mm": float(np.mean(r["rgbd_dt_mm"])),
            "rgbd_rel_pct": float(np.mean(r["rgbd_rel"]) * 100.0),
            "fp_rgbd_dt_mm": float(np.mean(r["fp_rgbd_dt_mm"])),
        }
        dist_summary[str(tz)] = s
        rgb_dt_means.append(s["rgb_dt_mm"])
        rgbd_dt_means.append(s["rgbd_dt_mm"])
        fp_dt_means.append(s["fp_rgbd_dt_mm"])
        print(
            f"  t_z={tz:4.2f}m | RGB (Mult): dt_z={s['rgb_dt_mm']:+6.2f}mm (rel={s['rgb_rel_pct']:+5.2f}%) | "
            f"RGB-D (Add): dt_z={s['rgbd_dt_mm']:+6.2f}mm (rel={s['rgbd_rel_pct']:+5.2f}%) | "
            f"FP-RGBD 1-step dt_z={s['fp_rgbd_dt_mm']:+6.2f}mm",
            flush=True,
        )

    rgb_lin = fit_model_aic_bic(tz_arr, np.array(rgb_dt_means))
    rgbd_lin = fit_model_aic_bic(tz_arr, np.array(rgbd_dt_means))
    fp_lin = fit_model_aic_bic(tz_arr, np.array(fp_dt_means))
    print(f"  Linearity vs t_z: RGB slope={rgb_lin['a']:+.2f} mm/m (R^2={rgb_lin['R2']:.5f}) | "
          f"RGB-D slope={rgbd_lin['a']:+.2f} mm/m | FP-RGBD slope={fp_lin['a']:+.2f} mm/m", flush=True)

    # ==================== EXP 2: N_REF SWEEP (1/N^2 vs 1/N vs 1/N^1.5 with AIC/BIC) ====================
    N_list = [4, 6, 8, 12, 16]
    n_summary = {}
    rel_rgb_arr, dt_rgbd_arr, sil_iou_arr = [], [], []
    for n_ref in N_list:
        rel_list, dt_d_list, iou_list = [], [], []
        for m_info in meshes:
            gs = build_sparse_3dgs(m_info["p3d_mesh"], n_ref=n_ref)
            for R_gt in test_rots:
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[:3, 3] = R_gt, np.array([0.0, 0.0, 1.0], dtype=np.float32)
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)
                ren_cad = p3d_ren.render_batch(m_info["p3d_mesh"], T_t, K_t.unsqueeze(0), (480, 640))
                ren_gs = gs.render_batch(T_t, K_t.unsqueeze(0), out_size=(480, 640))
                m_cad = ren_cad["mask"][0, 0]
                m_gs = ren_gs["mask"][0, 0]
                a_cad = float(m_cad.float().sum().item())
                a_gs = float(m_gs.float().sum().item())
                if a_cad < 100 or a_gs < 100:
                    continue
                rel_list.append(math.sqrt(a_gs / a_cad) - 1.0)
                inter = float((m_cad & m_gs).float().sum().item())
                union = float((m_cad | m_gs).float().sum().item())
                iou_list.append(inter / max(union, 1.0))
                d_cad, d_gs = ren_cad["xyz_map"][0, 2], ren_gs["depth"][0, 0]
                v = (d_cad > 0.05) & (d_gs > 0.05)
                if int(v.sum()) > 50:
                    dt_d_list.append(float((d_cad[v] - d_gs[v]).mean().item() * 1000.0))

        s = {
            "rgb_rel_bias_pct": float(np.mean(rel_list) * 100.0),
            "sil_iou": float(np.mean(iou_list)),
            "rgbd_mean_delta_mm": float(np.mean(dt_d_list)),
        }
        n_summary[str(n_ref)] = s
        rel_rgb_arr.append(s["rgb_rel_bias_pct"])
        dt_rgbd_arr.append(s["rgbd_mean_delta_mm"])
        sil_iou_arr.append(s["sil_iou"])
        print(
            f"  [N={n_ref:2d}] RGB rel bias={s['rgb_rel_bias_pct']:+5.2f}% | Sil IoU={s['sil_iou']:.4f} | "
            f"RGB-D mean delta={s['rgbd_mean_delta_mm']:+5.2f}mm",
            flush=True,
        )

    Ns = np.array(N_list, dtype=np.float64)
    y_rgb = np.array(rel_rgb_arr, dtype=np.float64)
    y_rgbd = np.array(dt_rgbd_arr, dtype=np.float64)
    fits = {
        "rgb_invN2": fit_model_aic_bic(1.0 / (Ns ** 2), y_rgb),
        "rgb_invN15": fit_model_aic_bic(1.0 / (Ns ** 1.5), y_rgb),
        "rgb_invN1": fit_model_aic_bic(1.0 / Ns, y_rgb),
        "rgbd_invN2": fit_model_aic_bic(1.0 / (Ns ** 2), y_rgbd),
        "rgbd_invN15": fit_model_aic_bic(1.0 / (Ns ** 1.5), y_rgbd),
        "rgbd_invN1": fit_model_aic_bic(1.0 / Ns, y_rgbd),
    }
    print("\n=== EXP 2: DECAY LAW MODEL SELECTION (R^2, AIC, BIC) ===", flush=True)
    for k, v in fits.items():
        print(f"  {k:12s}: a={v['a']:7.2f}, c={v['c']:+5.2f}, R^2={v['R2']:.4f}, AIC={v['AIC']:+6.2f}, BIC={v['BIC']:+6.2f}", flush=True)

    out_path = "/home/yluo/buffer/MAPPose/gaspose/results/unified_rgb_rgbd_lemma.json"
    with open(out_path, "w") as f:
        json.dump({
            "distance_sweep": dist_summary,
            "distance_linearity": {"rgb": rgb_lin, "rgbd": rgbd_lin, "fp_rgbd": fp_lin},
            "n_sweep": n_summary,
            "decay_fits": fits,
        }, f, indent=2)
    print(f"Saved unified lemma results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
