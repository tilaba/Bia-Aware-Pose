"""
P0 Theory Verification Experiment for Sparse Visual Hull Bias Theory:
  - Theorem 1 (One-sided Bias): Distribution of delta(u) = d_GT(u) - d_GS(u) on LINEMOD
    (both vs true CAD rendered depth and vs real Kinect sensor depth).
  - Proposition 2 (1/N^2 Decay Law): MAE(N) for N_ref in {4, 6, 8, 12, 16},
    fitted to MAE(N) = a / N^2 + c_concave (R^2, convex vs concave objects).
  - Proposition 3 (Pointwise Geometric Bias Predictor):
    Compute contact angle phi(x) and local curvature kappa(x) on Visual Hull surface ->
    delta_hat_cvx(x) = phi(x)^2 / (2 * kappa(x)), correlate with true delta(u)
    and compare against photometric col_std alone.
"""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    select_uniform_ref_indices,
)

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}


def compute_geometric_hull_cues(means: torch.Tensor, ref_views: list, k_nn: int = 16):
    """
    Estimate outward surface normal n(x), local curvature kappa(x), and minimum contact angle
    phi(x) = min_k |pi/2 - arccos(n(x) . v_k)| = min_k arcsin(|n(x) . v_k|)
    for each Gaussian center x in object frame.
    """
    N = means.shape[0]
    device = means.device
    # Center of mass for outward normal orientation
    com = means.mean(dim=0, keepdim=True)
    # Pairwise distances (N <= 4500 fits easily in GPU memory)
    dist2 = torch.cdist(means, means, p=2)  # (N, N)
    knn_d, knn_idx = torch.topk(dist2, k=min(k_nn + 1, N), largest=False, dim=-1)
    nbrs = means[knn_idx[:, 1:]]  # (N, k, 3)
    nbr_mean = nbrs.mean(dim=1, keepdim=True)
    diff = nbrs - nbr_mean  # (N, k, 3)
    cov = torch.bmm(diff.transpose(1, 2), diff) / float(diff.shape[1])  # (N, 3, 3)
    evals, evecs = torch.linalg.eigh(cov)  # ascending eigenvalues: 0=normal, 1,2=tangent
    normals = evecs[:, :, 0]  # (N, 3)
    # Orient outward away from center of mass
    outward = means - com
    flip = (normals * outward).sum(dim=-1, keepdim=True) < 0
    normals = torch.where(flip, -normals, normals)
    normals = normals / (normals.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    # Local curvature approximation via normal variation + quadratic height fit
    # For local neighborhood, h_i = (nbr_i - x) . n, r_i^2 = ||nbr_i - x||^2 - h_i^2
    # Local paraboloid: h ~= -0.5 * kappa * r^2 -> kappa ~= 2 * |mean(h)| / mean(r^2)
    rel = nbrs - means.unsqueeze(1)  # (N, k, 3)
    h = (rel * normals.unsqueeze(1)).sum(dim=-1)  # (N, k)
    r2 = (rel ** 2).sum(dim=-1) - h ** 2
    # Mean curvature magnitude (clamped to physical object radius range [5, 200] m^-1 -> r in [5mm, 20cm])
    kappa = (2.0 * h.abs().mean(dim=-1) / r2.clamp(min=1e-6).mean(dim=-1)).clamp(5.0, 150.0)

    # Reference viewing directions in object frame: v_k = -R_k^T t_k / ||t_k||
    v_dirs = []
    for v in ref_views:
        R = torch.as_tensor(v["R"], dtype=torch.float32, device=device)
        t = torch.as_tensor(v["t"], dtype=torch.float32, device=device).reshape(3)
        c_obj = -(R.T @ t)
        c_obj = c_obj / (c_obj.norm().clamp(min=1e-6))
        v_dirs.append(c_obj)
    V = torch.stack(v_dirs, dim=0)  # (N_ref, 3)

    # Rim contact happens where n(x) . v_k = 0 -> angle from nearest rim plane is arcsin(|n . v_k|)
    dots = (normals @ V.T).abs().clamp(0.0, 1.0)  # (N, N_ref)
    phi = torch.asin(dots.min(dim=-1).values)  # (N,) in [0, pi/2]

    # Proposition 3 geometric convex inflation predictor: delta_hat_cvx = phi^2 / (2 * kappa)
    delta_hat_cvx = (phi ** 2) / (2.0 * kappa)  # in meters
    return phi, kappa, delta_hat_cvx


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10:
        return 0.0
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt((xm ** 2).sum() * (ym ** 2).sum()))
    return float((xm * ym).sum() / denom) if denom > 1e-12 else 0.0


def main():
    lm_root = "/home/yluo/datasplace/lm"
    models_dir = os.path.join(lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(lm_root, "models")
    device = torch.device("cuda")
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")

    N_list = [4, 6, 8, 12, 16]
    # Test on all 13 LINEMOD objects, 30 evenly spaced held-out frames per object
    max_eval_frames = 30
    results = {"N_list": N_list, "per_N": {}, "per_object": {}}

    # Preload per-object metadata & meshes
    obj_cache = {}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        if not os.path.isdir(sdir):
            continue
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)
        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        mesh = load_mesh_meters(models_dir, oid)
        p3d_mesh = p3d_ren.prepare_mesh(oid, mesh)
        obj_cache[oid] = {
            "name": oname, "sdir": sdir, "fks": fks, "cam_data": cam_data,
            "R_all": R_all, "t_all": t_all, "p3d_mesh": p3d_mesh,
        }
        results["per_object"][f"{oid:02d}_{oname}"] = {}

    t0 = time.time()
    for n_ref in N_list:
        all_delta_cad = []
        all_delta_sensor = []
        all_pred_cvx = []
        all_pred_rel = []
        obj_maes_cad = []
        obj_maes_sensor = []
        obj_pos_frac_cad = []
        obj_pos_frac_sensor = []

        for oid, info in obj_cache.items():
            oname = info["name"]
            sdir = info["sdir"]
            fks = info["fks"]
            cam_data = info["cam_data"]
            R_all, t_all = info["R_all"], info["t_all"]
            p3d_mesh = info["p3d_mesh"]

            ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=n_ref)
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
            gs_obj.fit_from_rgb_views(ref_views, iters=300)

            # Compute Proposition 3 geometric cues on fitted Gaussian centers
            phi, kappa, delta_hat_cvx = compute_geometric_hull_cues(gs_obj.means_obj, ref_views)
            # Store as renderable 3-channel feature for fast splatting
            cvx_feat = (delta_hat_cvx * 100.0).clamp(0.0, 1.0).unsqueeze(-1).expand(-1, 3).contiguous()  # 0..10mm scaled

            test_idxs = [i for i in range(len(fks)) if i not in ref_set]
            sel = np.linspace(0, len(test_idxs) - 1, min(max_eval_frames, len(test_idxs)), dtype=int).tolist()
            eval_idxs = [test_idxs[i] for i in sel]

            d_cad_obj, d_sen_obj, p_cvx_obj, p_rel_obj = [], [], [], []
            for idx in eval_idxs:
                fk = fks[idx]
                im_str = f"{int(fk):06d}"
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                depth_raw = cv2.imread(os.path.join(sdir, "depth", f"{im_str}.png"), cv2.IMREAD_UNCHANGED)
                depth_scale = float(cam_data[fk].get("depth_scale", 1.0))
                depth_sen = depth_raw.astype(np.float32) * depth_scale / 1000.0
                msk_vis = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127

                H_img, W_img = depth_sen.shape
                H4, W4 = H_img // 4, W_img // 4
                K4 = K.copy()
                K4[0, :] *= 0.25
                K4[1, :] *= 0.25
                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[:3, 3] = R_all[idx], t_all[idx]
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)
                K4_t = torch.from_numpy(K4.astype(np.float32)).unsqueeze(0).to(device)

                # Render 3DGS depth + reliability
                ren_gs = gs_obj.render_batch(T_t, K4_t, out_size=(H4, W4), return_reliability=True)
                d_gs = ren_gs["depth"][0, 0].cpu().numpy()
                rel_gs = ren_gs["rel_map"][0, 0].cpu().numpy()

                # Render delta_hat_cvx by temporarily swapping reliability buffer
                old_rel = gs_obj.reliability
                gs_obj.reliability = cvx_feat
                ren_cvx = gs_obj.render_batch(T_t, K4_t, out_size=(H4, W4), return_reliability=True)
                gs_obj.reliability = old_rel
                pred_cvx_mm = ren_cvx["rel_map"][0, 0].cpu().numpy() * 10.0  # back to mm

                # Render true CAD depth
                ren_cad = p3d_ren.render_batch(p3d_mesh, T_t, K4_t, out_size=(H4, W4))
                d_cad = ren_cad["xyz_map"][0, 2].cpu().numpy()

                d_sen4 = cv2.resize(depth_sen, (W4, H4), interpolation=cv2.INTER_NEAREST)
                m_vis4 = cv2.resize(msk_vis.astype(np.uint8), (W4, H4), interpolation=cv2.INTER_NEAREST) > 0

                # Valid pixels where both CAD and 3DGS have depth
                v_cad = (d_gs > 0.05) & (d_cad > 0.05)
                if int(v_cad.sum()) > 10:
                    delta_cad_mm = (d_cad[v_cad] - d_gs[v_cad]) * 1000.0
                    d_cad_obj.append(delta_cad_mm)
                    p_cvx_obj.append(pred_cvx_mm[v_cad])
                    p_rel_obj.append(1.0 - rel_gs[v_cad])  # unreliability

                v_sen = m_vis4 & (d_gs > 0.05) & (d_sen4 > 0.05)
                if int(v_sen.sum()) > 10:
                    delta_sen_mm = (d_sen4[v_sen] - d_gs[v_sen]) * 1000.0
                    d_sen_obj.append(delta_sen_mm)

            d_cad_cat = np.concatenate(d_cad_obj)
            d_sen_cat = np.concatenate(d_sen_obj)
            p_cvx_cat = np.concatenate(p_cvx_obj)
            p_rel_cat = np.concatenate(p_rel_obj)

            # Subsample for global stats to avoid huge arrays
            step_sub = max(len(d_cad_cat) // 5000, 1)
            all_delta_cad.append(d_cad_cat[::step_sub])
            all_pred_cvx.append(p_cvx_cat[::step_sub])
            all_pred_rel.append(p_rel_cat[::step_sub])
            step_sub_s = max(len(d_sen_cat) // 5000, 1)
            all_delta_sensor.append(d_sen_cat[::step_sub_s])

            mae_cad = float(np.abs(d_cad_cat).mean())
            mae_sen = float(np.abs(d_sen_cat).mean())
            pos_cad = float((d_cad_cat > 0).mean())
            pos_sen = float((d_sen_cat > 0).mean())
            r_cvx = pearson_r(p_cvx_cat, np.abs(d_cad_cat))
            r_rel = pearson_r(p_rel_cat, np.abs(d_cad_cat))

            obj_maes_cad.append(mae_cad)
            obj_maes_sensor.append(mae_sen)
            obj_pos_frac_cad.append(pos_cad)
            obj_pos_frac_sensor.append(pos_sen)

            results["per_object"][f"{oid:02d}_{oname}"][str(n_ref)] = {
                "mae_cad_mm": mae_cad,
                "mean_delta_cad_mm": float(d_cad_cat.mean()),
                "median_delta_cad_mm": float(np.median(d_cad_cat)),
                "pos_frac_cad": pos_cad,
                "mae_sensor_mm": mae_sen,
                "pos_frac_sensor": pos_sen,
                "r_cvx_vs_abs_delta": r_cvx,
                "r_unrel_vs_abs_delta": r_rel,
            }

        g_cad = np.concatenate(all_delta_cad)
        g_sen = np.concatenate(all_delta_sensor)
        g_cvx = np.concatenate(all_pred_cvx)
        g_rel = np.concatenate(all_pred_rel)

        # Histogram of delta_cad in mm: [-30, -20, -10, -5, 0, 5, 10, 20, 30, 50]
        bins = [-50, -20, -10, -5, 0, 5, 10, 20, 30, 50, 100]
        hist_counts, _ = np.histogram(g_cad, bins=bins)
        hist_fracs = (hist_counts / max(len(g_cad), 1)).tolist()

        results["per_N"][str(n_ref)] = {
            "mae_cad_mm": float(np.mean(obj_maes_cad)),
            "mae_sensor_mm": float(np.mean(obj_maes_sensor)),
            "mean_delta_cad_mm": float(g_cad.mean()),
            "median_delta_cad_mm": float(np.median(g_cad)),
            "pos_frac_cad": float(np.mean(obj_pos_frac_cad)),
            "pos_frac_sensor": float(np.mean(obj_pos_frac_sensor)),
            "p10_p50_p90_cad_mm": [float(np.percentile(g_cad, p)) for p in (10, 50, 90)],
            "r_cvx_vs_abs_delta": pearson_r(g_cvx, np.abs(g_cad)),
            "r_unrel_vs_abs_delta": pearson_r(g_rel, np.abs(g_cad)),
            "hist_bins_mm": bins,
            "hist_fracs_cad": hist_fracs,
        }
        r = results["per_N"][str(n_ref)]
        print(
            f"[N={n_ref:2d}] ({time.time()-t0:5.1f}s) | "
            f"CAD: MAE={r['mae_cad_mm']:5.2f}mm, mean_d={r['mean_delta_cad_mm']:+5.2f}mm, "
            f"P(d>0)={r['pos_frac_cad']*100:5.1f}% | "
            f"Sensor: MAE={r['mae_sensor_mm']:5.2f}mm, P(d>0)={r['pos_frac_sensor']*100:5.1f}% | "
            f"r(cvx,|d|)={r['r_cvx_vs_abs_delta']:+.3f}, r(unrel,|d|)={r['r_unrel_vs_abs_delta']:+.3f}",
            flush=True,
        )

    # Fit Proposition 2: MAE(N) = a / N^2 + c_concave (and compare with a / N + c)
    Ns = np.array(N_list, dtype=np.float64)
    ys_cad = np.array([results["per_N"][str(n)]["mae_cad_mm"] for n in N_list], dtype=np.float64)
    ys_sen = np.array([results["per_N"][str(n)]["mae_sensor_mm"] for n in N_list], dtype=np.float64)

    def fit_law(x, y):
        A = np.stack([x, np.ones_like(x)], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return {"a": float(coef[0]), "c": float(coef[1]), "R2": r2, "pred": pred.tolist()}

    results["prop2_fits"] = {
        "cad_invN2": fit_law(1.0 / (Ns ** 2), ys_cad),
        "cad_invN1": fit_law(1.0 / Ns, ys_cad),
        "sensor_invN2": fit_law(1.0 / (Ns ** 2), ys_sen),
        "sensor_invN1": fit_law(1.0 / Ns, ys_sen),
    }

    print("\n=== Proposition 2 Decay Law Fits ===")
    for k, v in results["prop2_fits"].items():
        print(f"  {k:14s}: a={v['a']:7.2f}, c={v['c']:5.2f} mm, R^2={v['R2']:.4f}")

    out_path = "/home/yluo/buffer/MAPPose/gaspose/results/p0_hull_theory_verification.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved P0 verification to {out_path}")


if __name__ == "__main__":
    main()
