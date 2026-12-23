"""
Theorem 4 Empirical Verification on Trained TheoryGSRefineNet:
  Measures across N_ref in {4, 6, 8, 12, 16} on LINEMOD:
    1. ResAdapter translation correction direction: alignment with camera viewing ray (optical axis)
       and parallel energy fraction |dt_res . ray| / ||dt_res|| (Theorem 1 & 4).
    2. ResAdapter correction magnitude ||dt_res|| vs N_ref -> checks 1/N^2 decay (Proposition 2 & Theorem 4).
    3. Learned RelGate (`gate_mean`) & `pred_wopt` & `pred_delta` correlation with ground-truth
       theoretical optimal weight w*_gt = sigma0^2 / (sigma0^2 + delta_gt^2) and delta_gt!
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import depth2xyzmap, load_mesh_meters
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.theory_gs_refiner import TheoryGSRefineNet

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10:
        return 0.0
    xm, ym = x - x.mean(), y - y.mean()
    d = float(np.sqrt((xm ** 2).sum() * (ym ** 2).sum()))
    return float((xm * ym).sum() / d) if d > 1e-12 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/theory_gs_v1/model_best.pth")
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    args = parser.parse_args()

    device = torch.device("cuda")
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")

    model = TheoryGSRefineNet().to(device)
    ck = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    model.eval()

    N_list = [4, 6, 8, 12, 16]
    sigma0_sq = 0.010 ** 2
    results = {"ckpt": args.ckpt, "N_list": N_list, "per_N": {}}

    obj_cache = {}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)
        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        mesh = load_mesh_meters(models_dir, oid)
        obj_cache[oid] = {
            "name": oname, "sdir": sdir, "fks": fks, "cam_data": cam_data,
            "R_all": R_all, "t_all": t_all, "p3d_mesh": p3d_ren.prepare_mesh(oid, mesh),
        }

    for n_ref in N_list:
        dt_norm_mm, dt_ray_mm, ray_frac, alpha_ray_mm = [], [], [], []
        gate_vals, wopt_pred_vals, wopt_gt_vals, d_pred_vals, d_gt_vals = [], [], [], [], []

        for oid, info in obj_cache.items():
            sdir, fks, cam_data = info["sdir"], info["fks"], info["cam_data"]
            R_all, t_all, p3d_mesh = info["R_all"], info["t_all"], info["p3d_mesh"]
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
            d_obj = gs_obj.diameter_m
            radius = 0.5 * d_obj

            test_idxs = [i for i in range(len(fks)) if i not in ref_set]
            sel = np.linspace(0, len(test_idxs) - 1, min(15, len(test_idxs)), dtype=int).tolist()

            for s_i in sel:
                idx = test_idxs[s_i]
                fk = fks[idx]
                im_str = f"{int(fk):06d}"
                rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
                depth_raw = cv2.imread(os.path.join(sdir, "depth", f"{im_str}.png"), cv2.IMREAD_UNCHANGED)
                K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
                depth_m = depth_raw.astype(np.float32) * float(cam_data[fk].get("depth_scale", 1.0)) / 1000.0
                xyz_map = depth2xyzmap(depth_m, K)

                T_gt = np.eye(4, dtype=np.float32)
                T_gt[:3, :3], T_gt[:3, 3] = R_all[idx], t_all[idx]
                T_t = torch.from_numpy(T_gt).unsqueeze(0).to(device)
                K_t = torch.as_tensor(K, dtype=torch.float32, device=device)

                with torch.no_grad():
                    tf_c = tf_from_pose_box3d(T_t, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
                    K_eff = torch.bmm(tf_c, K_t.unsqueeze(0))
                    renA = gs_obj.render_batch(T_t, K_eff, out_size=(160, 160), return_geo_meta=True)
                    renA_cad = p3d_ren.render_batch(p3d_mesh, T_t, K_eff, out_size=(160, 160))

                    rgbA = renA["rgb"] / 255.0
                    xyzA = renA["xyz_map"]
                    geoA = renA["geo_meta"]

                    import kornia
                    rgb_qt = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                    xyz_qt = torch.as_tensor(xyz_map, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0)
                    rgbB = kornia.geometry.transform.warp_perspective(rgb_qt, tf_c, dsize=(160, 160), mode="bilinear", align_corners=False) / 255.0
                    xyzB = kornia.geometry.transform.warp_perspective(xyz_qt, tf_c, dsize=(160, 160), mode="nearest", align_corners=False)

                    center = T_t[:, :3, 3].reshape(1, 3, 1, 1)
                    xyzA_n = ((xyzA - center) / radius).masked_fill((xyzA[:, 2:3] < 0.001).expand(1, 3, -1, -1), 0.0)
                    xyzB_n = ((xyzB - center) / radius).masked_fill((xyzB[:, 2:3] < 0.001).expand(1, 3, -1, -1), 0.0)

                    A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
                    B_in = torch.cat([rgbB, xyzB_n], dim=1).float()
                    n_ref_t = torch.tensor([[float(n_ref)]], dtype=torch.float32, device=device)
                    ray_dir = T_t[:, :3, 3]
                    out = model(A_in, B_in, geo_meta=geoA, n_ref=n_ref_t, ray_dir=ray_dir, return_aux=True)

                    dt_vec = (out["dt_res"][0].float() * radius * 1000.0).cpu().numpy()  # mm
                    r_unit = (ray_dir[0] / ray_dir[0].norm()).cpu().numpy()
                    proj_ray = float(np.dot(dt_vec, r_unit))
                    norm_dt = float(np.linalg.norm(dt_vec))
                    dt_norm_mm.append(norm_dt)
                    dt_ray_mm.append(proj_ray)
                    ray_frac.append(abs(proj_ray) / max(norm_dt, 1e-6))
                    alpha_ray_mm.append(float(out["alpha_ray"][0, 0].item() * radius * 1000.0))

                    # Ground-truth delta & w* at 40x40
                    z_cad = renA_cad["xyz_map"][:, 2:3]
                    z_gs = xyzA[:, 2:3]
                    v160 = ((z_cad > 0.05) & (z_gs > 0.05)).float()
                    d160 = (z_cad - z_gs).clamp(-0.08, 0.08) * v160
                    w160 = (sigma0_sq / (sigma0_sq + d160 ** 2)) * v160
                    v40 = F.avg_pool2d(v160, 4, 4) > 0.5
                    if v40.any():
                        w40 = F.avg_pool2d(w160, 4, 4)[v40].cpu().numpy()
                        d40 = F.avg_pool2d(d160 / radius, 4, 4)[v40].cpu().numpy()
                        g40 = out["gate_mean"].float()[v40].cpu().numpy()
                        wp40 = out["pred_wopt"].float()[v40].cpu().numpy()
                        dp40 = out["pred_delta"].float()[v40].cpu().numpy()
                        gate_vals.append(g40)
                        wopt_pred_vals.append(wp40)
                        wopt_gt_vals.append(w40)
                        d_pred_vals.append(dp40)
                        d_gt_vals.append(d40)

        g_cat = np.concatenate(gate_vals)
        wp_cat = np.concatenate(wopt_pred_vals)
        wg_cat = np.concatenate(wopt_gt_vals)
        dp_cat = np.concatenate(d_pred_vals)
        dg_cat = np.concatenate(d_gt_vals)

        res_n = {
            "dt_norm_mean_mm": float(np.mean(dt_norm_mm)),
            "dt_ray_mean_mm": float(np.mean(dt_ray_mm)),
            "alpha_ray_mean_mm": float(np.mean(alpha_ray_mm)),
            "ray_parallel_frac": float(np.mean(ray_frac)),
            "r_gate_vs_wopt": pearson_r(g_cat, wg_cat),
            "r_wpred_vs_wopt": pearson_r(wp_cat, wg_cat),
            "r_dpred_vs_dgt": pearson_r(dp_cat, dg_cat),
            "gate_min_mean_max": [float(g_cat.min()), float(g_cat.mean()), float(g_cat.max())],
        }
        results["per_N"][str(n_ref)] = res_n
        print(
            f"[Theorem 4 | N={n_ref:2d}] ||dt_res||={res_n['dt_norm_mean_mm']:4.2f}mm, "
            f"dt_ray={res_n['dt_ray_mean_mm']:+5.2f}mm (ray_frac={res_n['ray_parallel_frac']*100:4.1f}%) | "
            f"r(gate,w*)={res_n['r_gate_vs_wopt']:+.3f}, r(w_hat,w*)={res_n['r_wpred_vs_wopt']:+.3f}, "
            f"r(d_hat,d_gt)={res_n['r_dpred_vs_dgt']:+.3f}",
            flush=True,
        )

    out_path = "/home/yluo/buffer/MAPPose/gaspose/results/theorem4_verification.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved Theorem 4 verification to {out_path}", flush=True)


if __name__ == "__main__":
    main()
