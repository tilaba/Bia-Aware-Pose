"""
V3 LINEMOD 1-in-10 Strictly Controlled Ablation & Pruning Evaluation (Setting B Pure-RGB):
  Compares 6 methods on exact same 3DGS, exact same 1-in-10 test frames (13 objects):
    1. baseline      : Frozen PureRGBRefineNet (0M)
    2. trivial_scale : Frozen baseline + 1-parameter global scale correction t_z <- t_z * exp(beta_glob(N))
    3. equal_info    : Same 6-ch cue + same 3-class CE & beta* supervision, NO (0,1) gate, NO theory structure
    4. gate_only     : ONLY exact-identity (0,1) RelGate [a_tilde = (G/0.95)*a], NO ResAdapter
    5. beta_only     : ONLY multiplicative viewing-ray ResAdapter (+ beta* supervision), NO RelGate
    6. full_v3       : BOTH exact-identity (0,1) RelGate + multiplicative ResAdapter + continuous w* + 3-class CE + beta*
  Reports Proj2D@5px, ADD(-S)-0.1d, 5cm5deg, SIGNED E[dt_z/t_z], STD(dt_z/t_z), |dt_z/t_z|, ray/lat mm, rot_med.
"""
import argparse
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
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS, run_pure_rgb_pose
from gaspose.rgb_only.rgb_refiner import PureRGBRefineNet
from gaspose.rgb_only.train_v3_ablations import V3AblationRGBRefiner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--backbone_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/pure_rgb_backbone_gso/model_best.pth")
    parser.add_argument("--n_ref", type=int, default=4)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--n_iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda")
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    # Load frozen backbone
    backbone = PureRGBRefineNet().to(device)
    ck_b = torch.load(args.backbone_ckpt, map_location=device)
    backbone.load_state_dict(ck_b["model"] if "model" in ck_b else ck_b, strict=True)
    backbone.eval()

    # Exact-identity init check (Review #3): freshly initialized V3AblationRGBRefiner must match baseline to <1e-5!
    with torch.no_grad():
        tmp = V3AblationRGBRefiner(backbone, variant="full_v3").to(device).eval()
        dA = torch.randn(2, 6, 160, 160, device=device)
        dB = torch.randn(2, 4, 160, 160, device=device)
        o0 = backbone(dA, dB)
        o1 = tmp(dA, dB)
        max_diff = max(float((o0[k] - o1[k]).abs().max().item()) for k in ("d_uv", "d_logz", "rot"))
        print(f"[Exact-Identity Init Check] max |V3_init - Baseline| = {max_diff:.2e}", flush=True)
        del tmp

    models = {"baseline": backbone}
    for v in ("equal_info", "gate_only", "beta_only", "full_v3"):
        p = f"/home/yluo/buffer/MAPPose/gaspose/checkpoints/v3_{v}/model_best.pth"
        if os.path.exists(p):
            m = V3AblationRGBRefiner(PureRGBRefineNet().to(device), variant=v).to(device)
            m.load_state_dict(torch.load(p, map_location=device)["model"], strict=True)
            m.eval()
            models[v] = m

    # Global 1-parameter scale factor fitted on GSO real optimizer (Table I): N=4 -> +1.94%, N=8 -> +3.47%
    beta_glob = 0.0194 if args.n_ref <= 4 else 0.0347
    method_order = ["baseline", "trivial_scale"] + [v for v in ("equal_info", "gate_only", "beta_only", "full_v3") if v in models]
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=180, z_min=0.25)

    print(f"\n================ V3 LINEMOD 1-IN-10 ABLATION (N_ref={args.n_ref}, stride={args.frame_stride}) ================", flush=True)
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "beta_glob": beta_glob, "methods": {m: {"per_object": {}} for m in method_order}}

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)
        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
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

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) > 512:
            verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
        pts_t = torch.from_numpy(verts).to(device)
        diam_gt = float(models_info[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        def gs_render_fn(poses, Ks, sz, need_meta):
            return gs_obj.render_batch(poses, Ks, out_size=sz, return_geo_meta=need_meta)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"add": [], "proj2d": [], "5cm5d": [], "rel_z": [], "abs_rel_z": [], "ray_mm": [], "lat_mm": [], "rot": []} for m in method_order}

        for idx in test_idxs:
            fk = fks[idx]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
            K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt, t_gt = R_all[idx], t_all[idx]
            R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
            t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)
            K_t = torch.as_tensor(K, dtype=torch.float32, device=device)
            pts_gt = pts_t @ R_gt_t.T + t_gt_t.unsqueeze(0)
            uv_gt = pts_gt @ K_t.T
            uv_gt = uv_gt[:, :2] / uv_gt[:, 2:3].clamp(min=1e-4)
            ray_u = t_gt / (np.linalg.norm(t_gt) + 1e-8)

            T_base = None
            for m in method_order:
                if m == "trivial_scale":
                    T_est = T_base.copy()
                    T_est[:3, 3] = T_est[:3, 3] * math.exp(beta_glob)
                else:
                    T_est = run_pure_rgb_pose(models[m], gs_render_fn, gs_obj.diameter_m, rgb, msk, K, rot_grid, n_iters=args.n_iters)
                    if m == "baseline":
                        T_base = T_est.copy()

                R_e, t_e = T_est[:3, :3], T_est[:3, 3]
                R_et = torch.as_tensor(R_e, dtype=torch.float32, device=device)
                t_et = torch.as_tensor(t_e, dtype=torch.float32, device=device)
                pts_e = pts_t @ R_et.T + t_et.unsqueeze(0)
                e_add = float(torch.linalg.norm(pts_e - pts_gt, dim=-1).mean().item()) if not is_sym else float(torch.cdist(pts_e, pts_gt).min(dim=-1).values.mean().item())
                uv_e = pts_e @ K_t.T
                uv_e = uv_e[:, :2] / uv_e[:, 2:3].clamp(min=1e-4)
                e_proj = float(torch.linalg.norm(uv_e - uv_gt, dim=-1).mean().item())
                dR = R_e @ R_gt.T
                rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
                dt_vec = t_e - t_gt
                tr_m = float(np.linalg.norm(dt_vec))
                dt_ray = float(np.dot(dt_vec, ray_u))
                dt_lat = float(np.linalg.norm(dt_vec - dt_ray * ray_u))
                rel_z = float((t_e[2] - t_gt[2]) / max(t_gt[2], 1e-4))

                st[m]["add"].append(float(e_add < 0.10 * diam_gt))
                st[m]["proj2d"].append(float(e_proj < 5.0))
                st[m]["5cm5d"].append(float(tr_m < 0.05 and rot_deg < 5.0))
                st[m]["rel_z"].append(rel_z)
                st[m]["abs_rel_z"].append(abs(rel_z))
                st[m]["ray_mm"].append(abs(dt_ray) * 1000.0)
                st[m]["lat_mm"].append(dt_lat * 1000.0)
                st[m]["rot"].append(rot_deg)

        line = f"  [{oid:02d} {oname:11s}]"
        for m in method_order:
            s = st[m]
            res_o = {
                "n_test": len(test_idxs),
                "add01d": float(np.mean(s["add"])),
                "proj2d_5px": float(np.mean(s["proj2d"])),
                "5cm5deg": float(np.mean(s["5cm5d"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_std_pct": float(np.std(s["rel_z"]) * 100.0),
                "rel_z_abs_pct": float(np.mean(s["abs_rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "lat_mm": float(np.mean(s["lat_mm"])),
                "rot_med_deg": float(np.median(s["rot"])),
            }
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = res_o
            line += f" {m[:4]}:{res_o['proj2d_5px']*100:4.1f}%/{res_o['add01d']*100:4.1f}% |"
        print(line, flush=True)

    print("\n================ V3 LINEMOD 1-IN-10 OVERALL SUMMARY ================", flush=True)
    for m in method_order:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys() if k != "n_test"}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:14s} | P2D@5={mr['proj2d_5px']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:4.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% (|.|={mr['rel_z_abs_pct']:4.2f}%) | "
            f"ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/v3_ablation_lm_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved V3 ablation to {out_path}", flush=True)


if __name__ == "__main__":
    main()
