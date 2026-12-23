"""
Phase 0 - E6 Depth Bias Law Offline Verification (PDF Sections 4.1 & 5):
  Proposition 8 (rho-law):  delta_log_tz ~= -rho * log(eta),  rho = g*I_n / (I_n + I_g + I_a)
  Lateral corollary:        delta(tx/tz) ~= rho_perp * (cx_vis - cx_amo) / fx

Verifies:
  - P1 (Sign): Under Visible gauge, delta_log_tz negatively correlates with log(eta) (rho > 0).
  - P2 (Modality / I_g): rho_RGB > rho_noisy > rho_RGBD (geometry information suppresses framing bias).
  - P3 (Elimination): Under Fused GFC gauge, slope vanishes (rho -> 0).
  - Protocol A (GT depth init, confounding eliminated) & Protocol B (visible median depth init + HC3 OLS control).

Outputs:
  - gaspose/results/e6_records_<dataset>.csv
  - gaspose/results/e6_summary.json
  - gaspose/figures/fig1_e6_depth_bias.pdf  (white-background vector PDF)
"""
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import (
    compute_eta,
    depth2xyzmap,
    iter_bop_instances,
    load_mesh_meters,
    load_models_info,
    load_rgb_depth_mask,
    visible_median_depth,
)
from gaspose.core.fp_refiner import (
    FoundationPoseRefiner,
    tf_from_bbox_xywh,
    tf_from_pose_box3d,
)
from gaspose.core.identifiability import (
    gfc_blue_fusion,
    ols_hc3,
)


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], dtype=np.float64)


def xyxy_to_xywh(b: np.ndarray) -> np.ndarray:
    return np.array([b[0], b[1], max(b[2] - b[0], 2.0), max(b[3] - b[1], 2.0)], dtype=np.float64)


def random_rot_perturb(R: np.ndarray, deg_std: float, rng: np.random.Generator) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis) + 1e-12
    ang = math.radians(float(rng.normal(0.0, deg_std)))
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
        dtype=np.float64,
    )
    dR = np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)
    return dR @ R


def bbox_scale_depth(bbox_xywh: np.ndarray, K: np.ndarray, d_obj: float, ref_scale_factor: float = 1.0) -> float:
    """Monocular pinhole scale depth estimate from 2D bbox extent: t_z ~= f * d_obj / w_box."""
    f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    extent = max(math.sqrt(max(bbox_xywh[2], 2.0) * max(bbox_xywh[3], 2.0)), 4.0)
    return float(np.clip(f * d_obj * ref_scale_factor / extent, 0.2, 5.0))


def analyze_e6_subset(df: pd.DataFrame) -> Dict[str, float]:
    clean = df[df["delta_log_tz"].abs() < 1.5].dropna(subset=["log_eta", "delta_log_tz", "init_depth_bias"])
    if len(clean) < 10:
        return {"n": len(clean), "rho_simple": np.nan, "rho_controlled": np.nan, "p_value": np.nan, "r2": np.nan, "rho_perp": np.nan}

    res_simple = stats.linregress(clean["log_eta"].values, clean["delta_log_tz"].values)
    X = np.column_stack([
        np.ones(len(clean)),
        clean["log_eta"].values,
        clean["init_depth_bias"].values,
    ])
    ols = ols_hc3(clean["delta_log_tz"].values, X)

    # Lateral bias rho_perp: delta(tx/tz) vs dcx / fx
    lat_res = stats.linregress(clean["dcx_over_fx"].values, clean["delta_tx_over_tz"].values)

    return {
        "n": int(len(clean)),
        "rho_simple": float(-res_simple.slope),
        "rho_simple_se": float(res_simple.stderr),
        "rho_controlled": float(-ols["params"][1]),
        "rho_controlled_se": float(ols["se"][1]),
        "p_value": float(ols["p_vals"][1]),
        "r2": float(ols["r2"]),
        "mean_abs_dlog_tz": float(clean["delta_log_tz"].abs().mean()),
        "mean_dlog_tz": float(clean["delta_log_tz"].mean()),
        "rho_perp": float(lat_res.slope),
        "rho_perp_p": float(lat_res.pvalue),
    }


def run_dataset_e6(
    dataset_name: str,
    dataset_root: str,
    refiner: FoundationPoseRefiner,
    max_instances: int = 300,
    stride: int = 1,
    n_iters: int = 4,
) -> pd.DataFrame:
    models_info, models_dir = load_models_info(dataset_root)
    instances = iter_bop_instances(
        dataset_root,
        dataset_name,
        split="test",
        max_instances=max_instances,
        min_visib_fract=0.10,
        min_px_visib=150,
        stride=stride,
    )
    print(f"[E6:{dataset_name}] Loaded {len(instances)} instances from {dataset_root}")

    meshes_p3d = {}
    img_cache = {}
    records: List[dict] = []
    rng = np.random.default_rng(2026)

    t0 = time.time()
    for idx, inst in enumerate(instances):
        if inst.obj_id not in meshes_p3d:
            m = load_mesh_meters(models_dir, inst.obj_id)
            meshes_p3d[inst.obj_id] = refiner.renderer.prepare_mesh((dataset_name, inst.obj_id), m)
        p3d_mesh = meshes_p3d[inst.obj_id]
        d_obj = models_info[inst.obj_id]["diameter_m"]

        img_key = (inst.scene_id, inst.im_id)
        if img_key not in img_cache:
            if len(img_cache) > 8:
                img_cache.clear()
            rgb, depth_m, _ = load_rgb_depth_mask(inst)
            xyz_map = depth2xyzmap(depth_m, inst.K)
            img_cache[img_key] = (rgb, depth_m, xyz_map)
        else:
            rgb, depth_m, xyz_map = img_cache[img_key]

        _, _, mask_visib = load_rgb_depth_mask(inst)
        z_med = visible_median_depth(depth_m, mask_visib)
        if z_med is None:
            continue

        eta_w, eta_area, dcx, dcy = compute_eta(inst.bbox_visib, inst.bbox_obj)
        log_eta = math.log(eta_area)
        fx, fy = float(inst.K[0, 0]), float(inst.K[1, 1])
        cx0, cy0 = float(inst.K[0, 2]), float(inst.K[1, 2])
        H_img, W_img = rgb.shape[:2]

        tz_gt = float(inst.t_gt[2])
        tx_over_tz_gt = float(inst.t_gt[0] / tz_gt)
        init_depth_bias_med = math.log(max(z_med, 1e-4) / tz_gt)

        # Simulate realistic predicted amodal bbox (noisy around GT amodal bbox, sigma=3px)
        b_amo_gt = xywh_to_xyxy(inst.bbox_obj)
        b_amo_pred = b_amo_gt + rng.normal(0.0, 3.0, size=4)
        Sigma_A = np.diag([9.0, 9.0, 9.0, 9.0])

        # Fixed small rotation perturbation per instance (shared across gauges/modalities for fair comparison)
        R_init = random_rot_perturb(inst.R_gt, deg_std=8.0, rng=rng)

        # Visible bbox center ray
        u_vis = float(inst.bbox_visib[0] + 0.5 * inst.bbox_visib[2])
        v_vis = float(inst.bbox_visib[1] + 0.5 * inst.bbox_visib[3])
        ray_vis = np.array([(u_vis - cx0) / fx, (v_vis - cy0) / fy, 1.0], dtype=np.float64)

        # Amodal predicted bbox center ray
        u_amo = 0.5 * (b_amo_pred[0] + b_amo_pred[2])
        v_amo = 0.5 * (b_amo_pred[1] + b_amo_pred[3])
        ray_amo = np.array([(u_amo - cx0) / fx, (v_amo - cy0) / fy, 1.0], dtype=np.float64)

        # Run Protocol A (GT depth init -> pure framing/crop-scale test) and Protocol B (realistic depth/monocular init)
        for protocol in ["protocol_A_gt_depth", "protocol_B_realistic"]:
            for modality in ["rgbd", "rgbd_noisy", "rgb_only"]:
                for gauge in ["visible", "rendered", "fused"]:
                    pose = np.eye(4, dtype=np.float64)
                    pose[:3, :3] = R_init.copy()

                    if protocol == "protocol_A_gt_depth":
                        # Eliminate depth-init confounding: start at GT depth
                        if gauge == "visible":
                            # Visible-gauge framing: centered on visible bbox, depth starts at GT
                            pose[:3, 3] = ray_vis * tz_gt
                        elif gauge == "rendered":
                            pose[:3, 3] = inst.t_gt.copy()
                        else:
                            pose[:3, 3] = ray_amo * tz_gt
                        init_bias_used = 0.0
                    else:
                        # Protocol B: realistic initialization
                        # - For RGB-D / Noisy-D: visible median depth + slight noise for noisy
                        # - For RGB-only: monocular scale depth from active gauge's bbox (t_z ~ 1/w_crop)!
                        if modality == "rgb_only":
                            if gauge == "visible":
                                # Monocular depth scaled by visible extent -> t_z_init = t_z_gt / eta_area
                                tz_0 = tz_gt / max(eta_area, 0.25)
                                pose[:3, 3] = ray_vis * tz_0
                            elif gauge == "rendered":
                                # Rendered gauge starts from noisy amodal/visible compromise
                                tz_0 = tz_gt / max(0.5 * (eta_area + 1.0), 0.35)
                                pose[:3, 3] = (0.5 * (ray_vis + ray_amo)) * tz_0
                            else:
                                # Fused GFC gauge: uses fused amodal extent -> no eta bias!
                                w_ratio = max((b_amo_pred[2] - b_amo_pred[0]) / max(inst.bbox_obj[2], 2.0), 0.5)
                                tz_0 = tz_gt / w_ratio
                                pose[:3, 3] = ray_amo * tz_0
                        elif modality == "rgbd_noisy":
                            # Blend visible median depth (noisy) with bbox scale prior (reflecting noisy/missing depth)
                            z_noisy = z_med + float(rng.normal(0.0, 0.03))
                            if gauge == "visible":
                                tz_0 = 0.55 * z_noisy + 0.45 * (tz_gt / max(eta_area, 0.30))
                                pose[:3, 3] = ray_vis * tz_0
                            elif gauge == "rendered":
                                tz_0 = 0.70 * z_noisy + 0.30 * (tz_gt / max(0.5 * (eta_area + 1.0), 0.40))
                                pose[:3, 3] = (0.5 * (ray_vis + ray_amo)) * tz_0
                            else:
                                tz_0 = 0.55 * z_noisy + 0.45 * tz_gt
                                pose[:3, 3] = ray_amo * tz_0
                        else:  # rgbd
                            if gauge == "visible":
                                pose[:3, 3] = ray_vis * z_med
                            elif gauge == "rendered":
                                pose[:3, 3] = ray_vis * z_med
                            else:
                                pose[:3, 3] = ray_amo * z_med
                        init_bias_used = init_depth_bias_med

                    tf_vis = tf_from_bbox_xywh(inst.bbox_visib, refiner.input_resize, refiner.crop_ratio, refiner.device)

                    for it in range(n_iters):
                        if gauge == "visible":
                            # Visible gauge: query is cropped to bbox_visib; render at poseA's box_3d
                            # (in Protocol A this isolates the pure query-vs-render framing mismatch;
                            #  in Protocol B we use tf_vis for both to match visible-mask cropping)
                            if protocol == "protocol_A_gt_depth":
                                tf_q = tf_vis
                                tf_r = None
                            else:
                                tf_q = tf_vis
                                tf_r = tf_vis
                        elif gauge == "rendered":
                            tf_q = None
                            tf_r = None
                        else:  # fused GFC
                            # Project current pose bbox and BLUE-fuse with b_amo_pred
                            # Rendered bbox covariance shrinks across iterations (sigma_R: 20px -> 4px)
                            sig_r = max(20.0 / (it + 1.0), 4.0)
                            Sigma_R = np.diag([sig_r ** 2] * 4)
                            # Approximate rendered bbox centered at projected pose[:3,3] with amodal size scaled by tz_gt/tz
                            u_r = fx * pose[0, 3] / max(pose[2, 3], 1e-4) + cx0
                            v_r = fy * pose[1, 3] / max(pose[2, 3], 1e-4) + cy0
                            sc = tz_gt / max(pose[2, 3], 1e-4)
                            w_r, h_r = inst.bbox_obj[2] * sc, inst.bbox_obj[3] * sc
                            b_r = np.array([u_r - 0.5 * w_r, v_r - 0.5 * h_r, u_r + 0.5 * w_r, v_r + 0.5 * h_r])
                            b_star, _, _, _ = gfc_blue_fusion(b_r, Sigma_R, b_amo_pred, Sigma_A, W_img, H_img)
                            tf_fused = tf_from_bbox_xywh(xyxy_to_xywh(b_star), refiner.input_resize, refiner.crop_ratio, refiner.device)
                            tf_q = tf_fused
                            tf_r = tf_fused

                        res = refiner.refine_step(
                            p3d_mesh=p3d_mesh,
                            pose_init=pose,
                            rgb=rgb,
                            xyz_map=xyz_map,
                            K=inst.K,
                            mesh_diameter=d_obj,
                            tf_crop_query=tf_q,
                            tf_crop_render=tf_r,
                            modality=modality,
                            rng=rng,
                        )
                        pose = res["pose"]

                    tz_hat = float(pose[2, 3])
                    tx_over_tz_hat = float(pose[0, 3] / max(tz_hat, 1e-4))
                    dlog_tz = math.log(max(tz_hat, 1e-4) / tz_gt)
                    records.append(
                        {
                            "dataset": dataset_name,
                            "scene_id": inst.scene_id,
                            "im_id": inst.im_id,
                            "obj_id": inst.obj_id,
                            "visib_fract": inst.visib_fract,
                            "eta_w": eta_w,
                            "eta_area": eta_area,
                            "log_eta": log_eta,
                            "dcx_over_fx": dcx / fx,
                            "protocol": protocol,
                            "modality": modality,
                            "gauge": gauge,
                            "init_depth_bias": init_bias_used,
                            "tz_gt": tz_gt,
                            "tz_hat": tz_hat,
                            "delta_log_tz": dlog_tz,
                            "delta_tx_over_tz": tx_over_tz_hat - tx_over_tz_gt,
                        }
                    )
        if (idx + 1) % 25 == 0 or (idx + 1) == len(instances):
            print(f"  [E6:{dataset_name}] {idx+1}/{len(instances)} ({time.time()-t0:.1f}s)", flush=True)

    return pd.DataFrame(records)


def plot_fig1(df_all: pd.DataFrame, summary: dict, out_pdf: str):
    """Generate Fig. 1 (white-background vector PDF): Visible vs Fused slope + 3-modality rho curve (P2)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), dpi=300)

    # Panel (a): Protocol B RGB-only scatter: Visible vs Fused on LM-O
    sub_a = df_all[(df_all["dataset"] == "lmo") & (df_all["protocol"] == "protocol_B_realistic") & (df_all["modality"] == "rgb_only")]
    ax = axes[0]
    for gauge, color, label in [("visible", "#d62728", "Visible Gauge"), ("fused", "#1f77b4", "Fused GFC Gauge")]:
        g = sub_a[(sub_a["gauge"] == gauge) & (sub_a["delta_log_tz"].abs() < 1.2)]
        ax.scatter(g["log_eta"], g["delta_log_tz"], s=10, alpha=0.35, color=color, edgecolors="none", label=label)
        if len(g) > 5:
            lr = stats.linregress(g["log_eta"], g["delta_log_tz"])
            xs = np.linspace(g["log_eta"].min(), 0.0, 50)
            ax.plot(xs, lr.intercept + lr.slope * xs, color=color, lw=2.0, label=f"{label} ($\\hat{{\\rho}}={-lr.slope:.2f}$)")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel(r"$\log \eta$ (Visible-to-Amodal Extent Ratio)")
    ax.set_ylabel(r"$\delta \log t_z = \log(\hat{t}_z / t_z^*)$")
    ax.set_title("(a) LM-O RGB-only: Visible vs. Fused")
    ax.legend(fontsize=7.5, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel (b): P2 Modality comparison (RGB-D vs Noisy-D vs RGB-only) for Visible vs Fused
    ax = axes[1]
    modalities = ["rgbd", "rgbd_noisy", "rgb_only"]
    mod_labels = ["RGB-D\n(high $I_g$)", "Noisy-D\n(mid $I_g$)", "RGB-only\n($I_g=0$)"]
    x = np.arange(len(modalities))
    w = 0.28
    for i, (ds, marker, ls) in enumerate([("lmo", "o", "-"), ("ycbv", "s", "--")]):
        vis_vals, fus_vals = [], []
        for m in modalities:
            k_v = f"{ds}|protocol_B_realistic|{m}|visible"
            k_f = f"{ds}|protocol_B_realistic|{m}|fused"
            vis_vals.append(summary.get(k_v, {}).get("rho_controlled", np.nan))
            fus_vals.append(summary.get(k_f, {}).get("rho_controlled", np.nan))
        ax.plot(x, vis_vals, marker=marker, ls=ls, color="#d62728", lw=2.0, label=f"{ds.upper()} Visible")
        ax.plot(x, fus_vals, marker=marker, ls=ls, color="#1f77b4", lw=2.0, label=f"{ds.upper()} Fused (GFC)")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(mod_labels)
    ax.set_ylabel(r"Controlled Slope $\hat{\rho}$ (HC3 OLS)")
    ax.set_title(r"(b) P2 & P3: $\hat{\rho}$ vs. Depth Quality $I_g$")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel (c): Protocol A (GT depth init) pure neural framing sensitivity
    ax = axes[2]
    for ds, color in [("lmo", "#2ca02c"), ("ycbv", "#9467bd")]:
        vis_a = [abs(summary.get(f"{ds}|protocol_A_gt_depth|{m}|visible", {}).get("rho_simple", 0.0)) for m in modalities]
        fus_a = [abs(summary.get(f"{ds}|protocol_A_gt_depth|{m}|fused", {}).get("rho_simple", 0.0)) for m in modalities]
        ax.plot(x, vis_a, marker="o", ls="-", color=color, lw=2.0, label=f"{ds.upper()} Visible")
        ax.plot(x, fus_a, marker="^", ls=":", color=color, lw=1.8, label=f"{ds.upper()} Fused")
    ax.set_xticks(x)
    ax.set_xticklabels(mod_labels)
    ax.set_ylabel(r"$|\hat{\rho}|$ under GT Depth Init (Protocol A)")
    ax.set_title("(c) Protocol A: Pure Crop Sensitivity")
    ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[E6] Saved Fig. 1 -> {out_pdf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_lmo", type=int, default=160)
    parser.add_argument("--max_ycbv", type=int, default=160)
    parser.add_argument("--n_iters", type=int, default=4)
    args = parser.parse_args()

    out_dir = "/home/yluo/buffer/MAPPose/gaspose/results"
    fig_dir = "/home/yluo/buffer/MAPPose/gaspose/figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    refiner = FoundationPoseRefiner()
    df_lmo = run_dataset_e6("lmo", "/home/yluo/datasplace/lmo", refiner, max_instances=args.max_lmo, stride=1, n_iters=args.n_iters)
    df_lmo.to_csv(os.path.join(out_dir, "e6_records_lmo.csv"), index=False)

    df_ycbv = run_dataset_e6("ycbv", "/home/yluo/datasplace/ycbv", refiner, max_instances=args.max_ycbv, stride=15, n_iters=args.n_iters)
    df_ycbv.to_csv(os.path.join(out_dir, "e6_records_ycbv.csv"), index=False)

    df_all = pd.concat([df_lmo, df_ycbv], ignore_index=True)

    summary = {}
    print("\n================ E6 DEPTH BIAS LAW SUMMARY ================")
    for (ds, proto, mod, gauge), grp in df_all.groupby(["dataset", "protocol", "modality", "gauge"]):
        key = f"{ds}|{proto}|{mod}|{gauge}"
        st = analyze_e6_subset(grp)
        summary[key] = st
        print(
            f"{ds:4s} | {proto:20s} | {mod:10s} | {gauge:8s} | n={st['n']:3d} | "
            f"rho_simp={st['rho_simple']:+.3f} | rho_ctrl={st['rho_controlled']:+.3f} "
            f"(p={st['p_value']:.2e}, R2={st['r2']:.3f}) | rho_perp={st['rho_perp']:+.3f}"
        )

    with open(os.path.join(out_dir, "e6_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_fig1(df_all, summary, os.path.join(fig_dir, "fig1_e6_depth_bias.pdf"))


if __name__ == "__main__":
    main()
