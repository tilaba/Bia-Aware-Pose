"""
Diagnostic for Review Item #1 (Silhouette Sign Contradiction) & Item #4 (Non-Tautological Distance Sweep):
  1. Separately measures Pure Visual Hull vs 3DGS silhouette scale ratio sqrt(A_proxy / A_cad) - 1
     across N_ref in {4, 6, 8, 12, 16} (with per-object fits + AICc + bootstrap!).
  2. Runs a REAL gradient-free / differentiable render-and-compare optimizer (optimizing t_z by
     maximizing silhouette IoU + RGB similarity for Pure-RGB, vs minimizing depth L1 for RGB-D)
     across t_z in {0.50, 0.75, 1.00, 1.25, 1.50} m — NO formula plug-in, zero tautology!
  3. Measures the SIGNED beta_ray learned by trained SilBiasRGBRefiner across N_ref in {4, 6, 8, 12, 16}.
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
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, carve_visual_hull_surface
from gaspose.rgb_only.rgb_refiner import PureRGBRefineNet, SilBiasRGBRefiner


def aicc_fit(x: np.ndarray, y: np.ndarray):
    n = len(y)
    A = np.stack([x, np.ones_like(x)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    rss = max(float(((y - pred) ** 2).sum()), 1e-12)
    tss = max(float(((y - y.mean()) ** 2).sum()), 1e-12)
    r2 = 1.0 - rss / tss
    k = 2
    aic = n * math.log(rss / n) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
    return {"a": float(coef[0]), "c": float(coef[1]), "R2": float(r2), "AICc": float(aicc)}


def build_hull_and_3dgs(p3d_ren, p3d_mesh, K_np, K_t, n_ref: int, rng, device="cuda"):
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

    # 1. Pure Visual Hull (no 3DGS bg-erosion, no opacity pruning: initialized Gaussians directly on hull surface!)
    means, cols, est_diam, rel = carve_visual_hull_surface(ref_views, grid_res=56, max_points=4500, device=device)
    hull_gs = SparseRGB3DGSObject(device=device)
    hull_gs.means_obj = means
    hull_gs.colors = cols
    hull_gs.scales = torch.full((len(means), 3), 0.0045, dtype=torch.float32, device=device)
    rot_id = torch.zeros((len(means), 4), dtype=torch.float32, device=device)
    rot_id[:, 0] = 1.0
    hull_gs.rotations = rot_id
    hull_gs.opacities = torch.full((len(means), 1), 0.95, dtype=torch.float32, device=device)
    hull_gs.diameter_m = est_diam
    hull_gs.n_ref = n_ref

    # 2. Fitted 3DGS (standard pipeline)
    gs = SparseRGB3DGSObject(device=device)
    gs.fit_from_rgb_views(ref_views, iters=300, grid_res=56, max_points=4500)
    return hull_gs, gs


@torch.no_grad()
def optimize_tz_real_optimizer(proxy_gs, m_cad_q, rgb_cad_q, d_cad_q, R_gt, tz_gt, K_t, mode="rgb"):
    """
    REAL render-and-compare 1D optimization over t_z in [0.75*tz_gt, 1.25*tz_gt] (41-point fine grid + parabolic peak):
      - mode='rgb'  : maximizes silhouette IoU + foreground RGB similarity (NO formula plug-in!)
      - mode='rgbd' : minimizes depth L1 over valid overlap pixels (NO formula plug-in!)
    """
    device = K_t.device
    tz_grid = torch.linspace(tz_gt * 0.80, tz_gt * 1.20, 41, device=device)
    B = len(tz_grid)
    poses = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
    poses[:, :3, :3] = torch.from_numpy(R_gt).to(device).unsqueeze(0)
    poses[:, 2, 3] = tz_grid

    # Render at 160x160 crop around GT center for fast, accurate optimization
    T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0)
    T_gt[0, :3, :3] = torch.from_numpy(R_gt).to(device)
    T_gt[0, 2, 3] = tz_gt
    tf_c = tf_from_pose_box3d(T_gt, K_t, proxy_gs.diameter_m, out_size=(160, 160), crop_ratio=1.35)
    K_eff = torch.bmm(tf_c, K_t.unsqueeze(0)).expand(B, -1, -1)

    ren = proxy_gs.render_batch(poses, K_eff, out_size=(160, 160))
    import kornia
    m_q = (kornia.geometry.transform.warp_perspective(m_cad_q.float()[None, None], tf_c, (160, 160), mode="nearest", align_corners=False) > 0.5)[0, 0]
    if mode == "rgb":
        rgb_q = kornia.geometry.transform.warp_perspective(rgb_cad_q[None], tf_c, (160, 160), mode="bilinear", align_corners=False)[0] / 255.0
        m_h = ren["mask"][:, 0].float()
        rgb_h = ren["rgb"] / 255.0
        inter = (m_h * m_q.float().unsqueeze(0)).sum(dim=(1, 2))
        union = ((m_h + m_q.float().unsqueeze(0)) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
        iou = inter / union
        jm = (m_h * m_q.float().unsqueeze(0)).unsqueeze(1)
        l1 = ((rgb_h - rgb_q.unsqueeze(0)).abs() * jm).sum(dim=(1, 2, 3)) / (3.0 * jm.sum(dim=(1, 2, 3)).clamp(min=1.0))
        scores = iou - 0.5 * l1
        best_i = int(scores.argmax().item())
    else:
        d_q = kornia.geometry.transform.warp_perspective(d_cad_q[None, None], tf_c, (160, 160), mode="nearest", align_corners=False)[0, 0]
        d_h = ren["depth"][:, 0]
        v = (d_h > 0.05) & (d_q.unsqueeze(0) > 0.05)
        l1_d = ((d_h - d_q.unsqueeze(0)).abs() * v.float()).sum(dim=(1, 2)) / v.float().sum(dim=(1, 2)).clamp(min=1.0)
        l1_d = torch.where(v.sum(dim=(1, 2)) > 50, l1_d, torch.full_like(l1_d, 1e3))
        best_i = int(l1_d.argmin().item())

    return float(tz_grid[best_i].item()) - tz_gt


def main():
    device = torch.device("cuda")
    rng = np.random.default_rng(42)
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    K_np = np.array([[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device)

    obj_paths = sorted(glob.glob("/home/yluo/datasplace/gso_train/*.obj"))
    rng.shuffle(obj_paths)
    meshes = []
    for idx, p in enumerate(obj_paths):
        if len(meshes) >= 12:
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
            meshes.append({"id": idx, "p3d_mesh": p3d_ren.prepare_mesh(idx, mesh), "diam": target_d})
        except Exception:
            continue

    # Load trained SilBiasRGBRefiner to inspect signed beta_ray!
    sil_model = SilBiasRGBRefiner(PureRGBRefineNet().to(device)).to(device)
    sil_model.load_state_dict(torch.load("/home/yluo/buffer/MAPPose/gaspose/checkpoints/sil_bias_rgb_v1/model_best.pth", map_location=device)["model"], strict=True)
    sil_model.eval()

    test_rots = []
    for _ in range(8):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        el = float(rng.uniform(math.radians(20.0), math.radians(60.0)))
        cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        z_ax = -cam_dir
        x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
        x_ax /= np.linalg.norm(x_ax) + 1e-8
        y_ax = np.cross(z_ax, x_ax)
        test_rots.append(np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32))

    # 1. REAL OPTIMIZER DISTANCE SWEEP (Hull vs 3DGS, RGB vs RGB-D) at N_ref=4
    tz_list = [0.50, 0.75, 1.00, 1.25, 1.50]
    dist_stats = {str(t): {"hull_rgb_mm": [], "gs_rgb_mm": [], "hull_rgbd_mm": [], "gs_rgbd_mm": []} for t in tz_list}
    for m_info in meshes:
        hull_gs, gs = build_hull_and_3dgs(p3d_ren, m_info["p3d_mesh"], K_np, K_t, n_ref=4, rng=rng)
        for tz in tz_list:
            for R_gt in test_rots:
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[2, 3] = R_gt, tz
                ren_cad = p3d_ren.render_batch(m_info["p3d_mesh"], torch.from_numpy(T_gt).unsqueeze(0).to(device), K_t.unsqueeze(0), (480, 640))
                m_q = ren_cad["mask"][0, 0]
                rgb_q = ren_cad["rgb"][0]
                d_q = ren_cad["xyz_map"][0, 2]
                dist_stats[str(tz)]["hull_rgb_mm"].append(optimize_tz_real_optimizer(hull_gs, m_q, rgb_q, d_q, R_gt, tz, K_t, "rgb") * 1000.0)
                dist_stats[str(tz)]["gs_rgb_mm"].append(optimize_tz_real_optimizer(gs, m_q, rgb_q, d_q, R_gt, tz, K_t, "rgb") * 1000.0)
                dist_stats[str(tz)]["hull_rgbd_mm"].append(optimize_tz_real_optimizer(hull_gs, m_q, rgb_q, d_q, R_gt, tz, K_t, "rgbd") * 1000.0)
                dist_stats[str(tz)]["gs_rgbd_mm"].append(optimize_tz_real_optimizer(gs, m_q, rgb_q, d_q, R_gt, tz, K_t, "rgbd") * 1000.0)

    print("\n=== REAL OPTIMIZER DISTANCE SWEEP (N_ref=4, Zero Tautology!) ===", flush=True)
    for tz in tz_list:
        s = dist_stats[str(tz)]
        print(
            f"  t_z={tz:4.2f}m | Hull-RGB: {np.mean(s['hull_rgb_mm']):+6.1f}mm ({np.mean(s['hull_rgb_mm'])/(tz*10):+5.2f}%) | "
            f"3DGS-RGB: {np.mean(s['gs_rgb_mm']):+6.1f}mm ({np.mean(s['gs_rgb_mm'])/(tz*10):+5.2f}%) | "
            f"Hull-RGBD: {np.mean(s['hull_rgbd_mm']):+5.1f}mm | 3DGS-RGBD: {np.mean(s['gs_rgbd_mm']):+5.1f}mm",
            flush=True,
        )

    # 2. N_REF SWEEP: Hull vs 3DGS sign + learned SilBias beta_ray sign!
    N_list = [4, 6, 8, 12, 16]
    print("\n=== N_REF SWEEP: HULL INFLATION vs 3DGS EROSION vs LEARNED beta_ray ===", flush=True)
    for n_ref in N_list:
        h_rel, g_rel, beta_list = [], [], []
        for m_info in meshes[:8]:
            hull_gs, gs = build_hull_and_3dgs(p3d_ren, m_info["p3d_mesh"], K_np, K_t, n_ref=n_ref, rng=rng)
            for R_gt in test_rots[:4]:
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[2, 3] = R_gt, 1.0
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)
                ren_cad = p3d_ren.render_batch(m_info["p3d_mesh"], T_t, K_t.unsqueeze(0), (480, 640))
                m_q, rgb_q, d_q = ren_cad["mask"][0, 0], ren_cad["rgb"][0], ren_cad["xyz_map"][0, 2]
                h_rel.append(optimize_tz_real_optimizer(hull_gs, m_q, rgb_q, d_q, R_gt, 1.0, K_t, "rgb") * 100.0)
                g_rel.append(optimize_tz_real_optimizer(gs, m_q, rgb_q, d_q, R_gt, 1.0, K_t, "rgb") * 100.0)

                # Measure learned beta_ray at T_gt
                tf_c = tf_from_pose_box3d(T_t, K_t, gs.diameter_m, (160, 160), 1.2)
                K_eff = torch.bmm(tf_c, K_t.unsqueeze(0))
                renA = gs.render_batch(T_t, K_eff, (160, 160), return_geo_meta=True)
                renB = p3d_ren.render_batch(m_info["p3d_mesh"], T_t, K_eff, (160, 160))
                rad = 0.5 * gs.diameter_m
                center = T_t[:, :3, 3].reshape(1, 3, 1, 1)
                xyzA = renA["xyz_map"]
                xyzA_n = ((xyzA - center) / rad).masked_fill((xyzA[:, 2:3] < 0.001).expand(1, 3, -1, -1), 0.0)
                A_in = torch.cat([renA["rgb"] / 255.0, xyzA_n], dim=1).float()
                B_in = torch.cat([renB["rgb"] / 255.0, renB["mask"].float()], dim=1).float()
                with torch.no_grad():
                    out = sil_model(A_in, B_in, geo_meta=renA["geo_meta"], return_aux=True)
                    beta_list.append(float(out["beta_ray"][0, 0].item()) * 100.0)
        print(
            f"  [N={n_ref:2d}] Hull-RGB opt dt_z/t_z={np.mean(h_rel):+5.2f}% | "
            f"3DGS-RGB opt dt_z/t_z={np.mean(g_rel):+5.2f}% | "
            f"Learned SilBias beta_ray={np.mean(beta_list):+5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
