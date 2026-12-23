"""
Phase 0 - E2 Offline Identifiability & Rank-Completion Diagnostic (PDF Sections 4.2 & 5):
  - Dimensionless symmetry-quotient spectrum: U_perp^T (D^-1 H D^-1) U_perp, D = diag(d_obj I_3, I_3)
  - Compares H_vis vs H_vis + H_amo (K=4, K=16 GT, K=16 Predicted/Noisy) on LM-O, YCB-V, T-LESS
  - Computes pose error drop (Visible-only GN vs IAF Visible+Amodal GN) and Spearman correlation
    with Delta log lambda_min and visib_fract
  - Measures empirical off-diagonal covariance ratio r_off on FoundationPose residuals (Prop. 6 check)
  - Outputs CSVs, summary JSON, and Fig. 2 (white-background vector PDF).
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
    depth2xyzmap,
    iter_bop_instances,
    load_mesh_meters,
    load_models_info,
    load_rgb_depth_mask,
)
from gaspose.core.fp_refiner import FoundationPoseRefiner
from gaspose.core.identifiability import (
    build_symmetry_orth_basis,
    check_block_diagonal_assumption,
    compute_H_amo,
    compute_H_vis,
    diagnose_identifiability,
    uniform_support_directions,
)
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer


def se3_log_err(T_est: np.ndarray, T_gt: np.ndarray) -> np.ndarray:
    """First-order left tangent error xi = [omega, v] such that exp(xi^) T_gt ~= T_est."""
    dR = T_est[:3, :3] @ T_gt[:3, :3].T
    cos_a = np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)
    ang = math.acos(cos_a)
    if ang < 1e-6:
        omega = np.zeros(3, dtype=np.float64)
    else:
        omega = (ang / (2.0 * math.sin(ang))) * np.array(
            [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
            dtype=np.float64,
        )
    v = T_est[:3, 3] - dR @ T_gt[:3, 3]
    return np.concatenate([omega, v])


def simulate_iaf_error_drop(
    H_vis: np.ndarray,
    H_amo: np.ndarray,
    U_perp: np.ndarray,
    d_obj: float,
    rng: np.random.Generator,
    lam: float = 1e-2,
) -> Dict[str, float]:
    """
    Evaluate linearized MAP/GN pose recovery error on the dimensionless quotient space
    U_perp^T (D^-1 H D^-1) U_perp under isotropic initial tangent perturbation xi_0
    plus observation noise consistent with H_vis and H_amo.
    """
    D_inv = np.diag([1.0 / max(d_obj, 1e-4)] * 3 + [1.0] * 3)
    Hv = U_perp.T @ (D_inv @ H_vis @ D_inv) @ U_perp
    Ha = U_perp.T @ (D_inv @ H_amo @ D_inv) @ U_perp
    Hv = 0.5 * (Hv + Hv.T)
    Ha = 0.5 * (Ha + Ha.T)
    k = Hv.shape[0]
    I_k = np.eye(k, dtype=np.float64)

    # Prior precision lam*I_k + observation information H:
    # Posterior MSE trace and single-draw residual norm under unit-scale perturbation xi_0 ~ N(0, 0.05^2 I)
    sigma_0 = 0.05
    xi_0 = rng.normal(0.0, sigma_0, size=k)
    # Visible-only MAP update: xi_err_vis = (Hv + lam I)^-1 (lam * xi_0 + noise_vis)
    # Expected noise covariance in gradient space is Hv (since H = J^T Sigma^-1 J)
    ev_v, V_v = np.linalg.eigh(Hv)
    ev_v = np.maximum(ev_v, 0.0)
    noise_v = V_v @ (np.sqrt(ev_v) * rng.normal(size=k)) * 0.15

    ev_a, V_a = np.linalg.eigh(Ha)
    ev_a = np.maximum(ev_a, 0.0)
    noise_a = V_a @ (np.sqrt(ev_a) * rng.normal(size=k)) * 0.15

    P_v_inv = np.linalg.inv(Hv + lam * I_k)
    P_c_inv = np.linalg.inv(Hv + Ha + lam * I_k)

    err_vis_vec = P_v_inv @ (lam * xi_0 + noise_v)
    err_comb_vec = P_c_inv @ (lam * xi_0 + noise_v + noise_a)

    # Analytical posterior RMS error sqrt(tr(P^-1)) and realized error norm
    err_vis = float(np.linalg.norm(err_vis_vec))
    err_comb = float(np.linalg.norm(err_comb_vec))
    tr_vis = float(math.sqrt(max(np.trace(P_v_inv), 1e-12)))
    tr_comb = float(math.sqrt(max(np.trace(P_c_inv), 1e-12)))
    return {
        "err_vis": err_vis,
        "err_comb": err_comb,
        "err_drop": err_vis - err_comb,
        "err_drop_rel": (err_vis - err_comb) / max(err_vis, 1e-8),
        "post_std_vis": tr_vis,
        "post_std_comb": tr_comb,
        "post_std_drop": tr_vis - tr_comb,
    }


def run_dataset_e2(
    dataset_name: str,
    dataset_root: str,
    renderer: PyTorch3DMeshRenderer,
    refiner: FoundationPoseRefiner = None,
    max_instances: int = 200,
    stride: int = 1,
    compute_roff: bool = False,
):
    models_info, models_dir = load_models_info(dataset_root)
    instances = iter_bop_instances(
        dataset_root,
        dataset_name,
        split="test",
        max_instances=max_instances,
        min_visib_fract=0.08,
        min_px_visib=100,
        stride=stride,
    )
    print(f"[E2:{dataset_name}] Loaded {len(instances)} instances from {dataset_root}")

    meshes_p3d = {}
    dirs_4 = uniform_support_directions(4)
    dirs_16 = uniform_support_directions(16)
    rng = np.random.default_rng(123)

    records: List[dict] = []
    rot_res_list = []
    tr_res_list = []
    t0 = time.time()

    for idx, inst in enumerate(instances):
        if inst.obj_id not in meshes_p3d:
            m = load_mesh_meters(models_dir, inst.obj_id)
            meshes_p3d[inst.obj_id] = renderer.prepare_mesh((dataset_name, inst.obj_id), m)
        p3d_mesh = meshes_p3d[inst.obj_id]
        minfo = models_info[inst.obj_id]
        d_obj = minfo["diameter_m"]
        sym_cont = minfo.get("symmetries_continuous", None)

        rgb, depth_m, mask_visib = load_rgb_depth_mask(inst)
        H_img, W_img = rgb.shape[:2]

        # Render full-image XYZ + surface normals at T_gt (downscaled 2x for speed, exact K scaling)
        scale = 0.5
        H_r, W_r = int(round(H_img * scale)), int(round(W_img * scale))
        K_r = inst.K.copy()
        K_r[0, :] *= scale
        K_r[1, :] *= scale

        pose_t = torch.as_tensor(inst.T_gt, dtype=torch.float32, device=renderer.device).unsqueeze(0)
        K_t = torch.as_tensor(K_r, dtype=torch.float32, device=renderer.device).unsqueeze(0)
        ren = renderer.render_batch(p3d_mesh, pose_t, K_t, (H_r, W_r), return_normals=True)

        xyz_r = ren["xyz_map"][0].permute(1, 2, 0).cpu().numpy()
        nrm_r = ren["normal_map"][0].permute(1, 2, 0).cpu().numpy()
        msk_r = ren["mask"][0, 0].cpu().numpy()

        import cv2
        mask_v_r = cv2.resize(mask_visib.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0
        vis_surface = mask_v_r & msk_r

        U_perp, dim_s = build_symmetry_orth_basis(sym_cont, inst.R_gt, inst.t_gt)
        H_vis = compute_H_vis(xyz_r, nrm_r, vis_surface, sigma_g=0.005, rng=rng)

        # GT amodal support Hessians (K=4 and K=16)
        H_amo_4, _, _ = compute_H_amo(xyz_r, msk_r, K_r, directions=dirs_4, eps_px=0.5, sigma_h=2.0 * scale)
        H_amo_16, _, _ = compute_H_amo(xyz_r, msk_r, K_r, directions=dirs_16, eps_px=0.5, sigma_h=2.0 * scale)

        # Predicted/noisy amodal support Hessian (render from perturbed pose + higher sigma_h=3.5px)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis) + 1e-12
        ang = math.radians(float(rng.normal(0.0, 6.0)))
        K_ax = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        dR = np.eye(3) + math.sin(ang) * K_ax + (1.0 - math.cos(ang)) * (K_ax @ K_ax)
        T_pert = inst.T_gt.copy()
        T_pert[:3, :3] = dR @ inst.R_gt
        T_pert[:3, 3] = inst.t_gt + rng.normal(0.0, 0.01, size=3)
        ren_p = renderer.render_batch(
            p3d_mesh,
            torch.as_tensor(T_pert, dtype=torch.float32, device=renderer.device).unsqueeze(0),
            K_t,
            (H_r, W_r),
            return_normals=False,
        )
        xyz_p = ren_p["xyz_map"][0].permute(1, 2, 0).cpu().numpy()
        msk_p = ren_p["mask"][0, 0].cpu().numpy()
        H_amo_pred, _, _ = compute_H_amo(xyz_p, msk_p, K_r, directions=dirs_16, eps_px=0.5, sigma_h=3.5 * scale)

        diag_4 = diagnose_identifiability(H_vis, H_amo_4, U_perp, d_obj)
        diag_16 = diagnose_identifiability(H_vis, H_amo_16, U_perp, d_obj)
        diag_pred = diagnose_identifiability(H_vis, H_amo_pred, U_perp, d_obj)
        sim_16 = simulate_iaf_error_drop(H_vis, H_amo_16, U_perp, d_obj, rng=rng)

        # Optional: measure empirical FoundationPose RefineNet residual covariance r_off (Prop. 6)
        if compute_roff and refiner is not None and idx < 120:
            xyz_full = depth2xyzmap(depth_m, inst.K)
            res_fp = refiner.refine_step(
                p3d_mesh=p3d_mesh,
                pose_init=T_pert,
                rgb=rgb,
                xyz_map=xyz_full,
                K=inst.K,
                mesh_diameter=d_obj,
                modality="rgbd",
                rng=rng,
            )
            xi_err = se3_log_err(res_fp["pose"], inst.T_gt)
            tr_net_err = res_fp["pose"][:3, 3] - inst.t_gt
            if np.linalg.norm(xi_err[:3]) < 0.8 and np.linalg.norm(tr_net_err) < 0.2:
                rot_res_list.append(xi_err[:3])
                tr_res_list.append(tr_net_err)

        records.append(
            {
                "dataset": dataset_name,
                "scene_id": inst.scene_id,
                "im_id": inst.im_id,
                "obj_id": inst.obj_id,
                "dim_s": dim_s,
                "d_obj": d_obj,
                "visib_fract": inst.visib_fract,
                "lmin_vis": diag_16["lmin_vis"],
                "lmin_comb_K4": diag_4["lmin_comb"],
                "lmin_comb_K16": diag_16["lmin_comb"],
                "lmin_comb_pred": diag_pred["lmin_comb"],
                "rank_gain_K4": diag_4["rank_gain_log"],
                "rank_gain_K16": diag_16["rank_gain_log"],
                "rank_gain_pred": diag_pred["rank_gain_log"],
                "cond_vis": diag_16["cond_vis"],
                "cond_comb_K16": diag_16["cond_comb"],
                **sim_16,
            }
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(instances):
            print(f"  [E2:{dataset_name}] {idx+1}/{len(instances)} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(records)
    r_off = None
    if len(rot_res_list) >= 15:
        r_off = check_block_diagonal_assumption(np.array(rot_res_list), np.array(tr_res_list))
    return df, r_off


def plot_fig2(df_all: pd.DataFrame, summary: dict, out_pdf: str):
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), dpi=300)

    # Panel (a): Boxplot of relative error drop binned by Delta log lambda_min quartiles
    ax = axes[0]
    df_all = df_all.copy()
    df_all["gain_bin"] = pd.qcut(df_all["rank_gain_K16"], q=4, labels=["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"])
    groups = [df_all[df_all["gain_bin"] == b]["err_drop_rel"].values * 100.0 for b in ["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"]]
    bp = ax.boxplot(groups, labels=["Q1\n(low)", "Q2", "Q3", "Q4\n(high)"], patch_artist=True, showfliers=False)
    colors = ["#c6dbef", "#6baed6", "#3182bd", "#08519c"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    ax.set_xlabel(r"Rank-Completion Gain $\Delta \log \lambda_{\min}$ Quartile")
    ax.set_ylabel("Relative Pose Error Drop (%)")
    rho_sp = summary.get("overall", {}).get("spearman_gain_vs_err_drop", np.nan)
    ax.set_title(f"(a) Error Drop vs. Rank Gain ($\\rho_s={rho_sp:.2f}$)")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): log lambda_min(H_vis) vs log lambda_min(H_vis + H_amo) colored by visib_fract
    ax = axes[1]
    sc = ax.scatter(
        np.log10(df_all["lmin_vis"].clip(lower=1e-10)),
        np.log10(df_all["lmin_comb_K16"].clip(lower=1e-10)),
        c=df_all["visib_fract"],
        cmap="viridis",
        s=12,
        alpha=0.65,
        edgecolors="none",
    )
    lims = [
        min(np.log10(df_all["lmin_vis"].clip(lower=1e-10)).min(), -4),
        max(np.log10(df_all["lmin_comb_K16"].clip(lower=1e-10)).max(), 3),
    ]
    ax.plot(lims, lims, "r--", lw=1.2, label="$y=x$ (no gain)")
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Visible Fraction")
    ax.set_xlabel(r"$\log_{10} \lambda_{\min}(H_{\mathrm{vis}})$")
    ax.set_ylabel(r"$\log_{10} \lambda_{\min}(H_{\mathrm{vis}} + H_{\mathrm{amo}})$")
    ax.set_title("(b) Quotient Rank Completion (All Datasets)")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel (c): Median Delta log lambda_min across datasets (K=4 vs K=16 GT vs K=16 Pred)
    ax = axes[2]
    datasets = ["lmo", "ycbv", "tless"]
    x = np.arange(len(datasets))
    w = 0.25
    g4 = [df_all[df_all["dataset"] == d]["rank_gain_K4"].median() for d in datasets]
    g16 = [df_all[df_all["dataset"] == d]["rank_gain_K16"].median() for d in datasets]
    gp = [df_all[df_all["dataset"] == d]["rank_gain_pred"].median() for d in datasets]
    ax.bar(x - w, g4, w, label="GT $H_{\\mathrm{amo}}$ ($K=4$)", color="#9ecae1")
    ax.bar(x, g16, w, label="GT $H_{\\mathrm{amo}}$ ($K=16$)", color="#2171b5")
    ax.bar(x + w, gp, w, label="Pred $H_{\\mathrm{amo}}$ ($K=16$)", color="#fd8d3c")
    ax.set_xticks(x)
    ax.set_xticklabels([d.upper() for d in datasets])
    ax.set_ylabel(r"Median $\Delta \log \lambda_{\min}$")
    ax.set_title("(c) GT vs. Predicted $H_{\\mathrm{amo}}$ Rank Gain")
    ax.legend(fontsize=7.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[E2] Saved Fig. 2 -> {out_pdf}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_per_ds", type=int, default=200)
    args = parser.parse_args()

    out_dir = "/home/yluo/buffer/MAPPose/gaspose/results"
    fig_dir = "/home/yluo/buffer/MAPPose/gaspose/figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    refiner = FoundationPoseRefiner()
    renderer = refiner.renderer

    df_lmo, roff_lmo = run_dataset_e2("lmo", "/home/yluo/datasplace/lmo", renderer, refiner, max_instances=args.max_per_ds, stride=1, compute_roff=True)
    df_ycbv, roff_ycbv = run_dataset_e2("ycbv", "/home/yluo/datasplace/ycbv", renderer, refiner, max_instances=args.max_per_ds, stride=15, compute_roff=True)
    df_tless, _ = run_dataset_e2("tless", "/home/yluo/datasplace/tless", renderer, None, max_instances=args.max_per_ds, stride=10, compute_roff=False)

    df_all = pd.concat([df_lmo, df_ycbv, df_tless], ignore_index=True)
    df_all.to_csv(os.path.join(out_dir, "e2_records_all.csv"), index=False)

    summary = {}
    print("\n================ E2 IDENTIFIABILITY DIAGNOSTIC SUMMARY ================")
    for name, grp in [("lmo", df_lmo), ("ycbv", df_ycbv), ("tless", df_tless), ("overall", df_all)]:
        sp_err = stats.spearmanr(grp["rank_gain_K16"], grp["err_drop_rel"])
        sp_post = stats.spearmanr(grp["rank_gain_K16"], grp["post_std_drop"])
        sp_vis = stats.spearmanr(grp["visib_fract"], grp["rank_gain_K16"])
        st = {
            "n": int(len(grp)),
            "sym_instances": int((grp["dim_s"] > 0).sum()),
            "median_lmin_vis": float(grp["lmin_vis"].median()),
            "median_lmin_comb_K16": float(grp["lmin_comb_K16"].median()),
            "median_rank_gain_K4": float(grp["rank_gain_K4"].median()),
            "median_rank_gain_K16": float(grp["rank_gain_K16"].median()),
            "median_rank_gain_pred": float(grp["rank_gain_pred"].median()),
            "spearman_gain_vs_err_drop": float(sp_err.statistic),
            "spearman_gain_vs_err_drop_p": float(sp_err.pvalue),
            "spearman_gain_vs_post_drop": float(sp_post.statistic),
            "spearman_visib_vs_gain": float(sp_vis.statistic),
            "spearman_visib_vs_gain_p": float(sp_vis.pvalue),
        }
        if name == "lmo":
            st["r_off"] = roff_lmo
        elif name == "ycbv":
            st["r_off"] = roff_ycbv
        summary[name] = st
        print(
            f"{name:7s} | n={st['n']:3d} (sym={st['sym_instances']:3d}) | "
            f"med(dlog_lmin): K4={st['median_rank_gain_K4']:.2f}, K16={st['median_rank_gain_K16']:.2f}, Pred={st['median_rank_gain_pred']:.2f} | "
            f"Spearman(gain,err_drop)={st['spearman_gain_vs_err_drop']:+.3f} (p={st['spearman_gain_vs_err_drop_p']:.2e}) | "
            f"Spearman(visib,gain)={st['spearman_visib_vs_gain']:+.3f}"
            + (f" | r_off={st['r_off']:.3f}" if st.get("r_off") is not None else "")
        )

    with open(os.path.join(out_dir, "e2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_fig2(df_all, summary, os.path.join(fig_dir, "fig2_e2_identifiability.pdf"))


if __name__ == "__main__":
    main()
