"""
Phase 0 - GroundingDINO Multi-Box & Sigma_A Uncertainty Extension Diagnostic (design.txt):
  Verifies on LM-O (heavily occluded multi-instance BOP benchmark):
    1. GroundingDINO confidence invariance to occlusion (conf vs visib_fract)
    2. Recall / miss rate as a function of occlusion (visib_fract bins)
    3. Empirical detection box error covariance Sigma_det (relative to GT amodal bbox_obj)
    4. GFC BLUE fusion comparison:
         - Raw GroundingDINO box
         - GFC with naive confidence-based Sigma_A (over-trusts occluded GDINO boxes)
         - GFC with calibrated Sigma_A = Sigma_det + Sigma_ASF + Sigma_amb AND geometric Sigma_R = J_b H_eff^-1 J_b^T
    5. Safety-gating (E7 preview): Accuracy-Rejection curve using trace(Sigma_post) / lambda_min(H_eff).

Outputs:
  - gaspose/results/gdino_sigma_a_records.csv
  - gaspose/results/gdino_sigma_a_summary.json
  - gaspose/figures/fig_gdino_sigma_a.pdf  (white-background vector PDF)
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import (
    iter_bop_instances,
    load_mesh_meters,
    load_models_info,
    load_rgb_depth_mask,
)
from gaspose.core.gdino_detector import (
    GroundingDINODetector,
    box_iou_xyxy,
    compute_sigma_A_models,
)
from gaspose.core.identifiability import (
    build_symmetry_orth_basis,
    compute_H_amo,
    compute_H_vis,
    compute_Jb_from_render,
    gfc_blue_fusion,
    uniform_support_directions,
)
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer


def xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_images", type=int, default=60)
    parser.add_argument("--box_threshold", type=float, default=0.10)
    args = parser.parse_args()

    out_dir = "/home/yluo/buffer/MAPPose/gaspose/results"
    fig_dir = "/home/yluo/buffer/MAPPose/gaspose/figures"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    lmo_root = "/home/yluo/datasplace/lmo"
    models_info, models_dir = load_models_info(lmo_root)
    instances = iter_bop_instances(lmo_root, "lmo", split="test", min_visib_fract=0.05, min_px_visib=50)

    by_im = defaultdict(list)
    for inst in instances:
        by_im[(inst.scene_id, inst.im_id)].append(inst)
    im_keys = sorted(by_im.keys())[: args.max_images]
    print(f"[GDINO] Running on {len(im_keys)} LM-O images ({sum(len(by_im[k]) for k in im_keys)} GT instances)...")

    detector = GroundingDINODetector()
    renderer = PyTorch3DMeshRenderer()
    meshes_p3d = {}
    dirs_16 = uniform_support_directions(16)
    rng = np.random.default_rng(77)

    # Pass 1: Run GroundingDINO and match detections to GT instances (collect empirical residuals)
    raw_matches = []
    t0 = time.time()
    for im_idx, key in enumerate(im_keys):
        insts = by_im[key]
        rgb, depth_m, _ = load_rgb_depth_mask(insts[0])
        dets = detector.detect(
            rgb,
            caption="ape . can . cat . driller . duck . eggbox . glue . holepuncher . toy . object .",
            box_threshold=args.box_threshold,
            text_threshold=0.10,
            dedup_iou=0.50,
        )
        for inst in insts:
            b_gt_amo = xywh_to_xyxy(inst.bbox_obj)
            b_gt_vis = xywh_to_xyxy(inst.bbox_visib)
            best_det = None
            best_iou_vis = 0.0
            best_iou_amo = 0.0
            for d in dets:
                iou_v = box_iou_xyxy(d["box_xyxy"], b_gt_vis)
                iou_a = box_iou_xyxy(d["box_xyxy"], b_gt_amo)
                if max(iou_v, iou_a) > max(best_iou_vis, best_iou_amo):
                    best_iou_vis = iou_v
                    best_iou_amo = iou_a
                    best_det = d
            detected = (best_det is not None) and (max(best_iou_vis, best_iou_amo) >= 0.30)
            raw_matches.append(
                {
                    "inst": inst,
                    "rgb_shape": rgb.shape[:2],
                    "detected": detected,
                    "det": best_det if detected else None,
                    "iou_vis": best_iou_vis if detected else 0.0,
                    "iou_amo": best_iou_amo if detected else 0.0,
                    "b_gt_amo": b_gt_amo,
                    "b_gt_vis": b_gt_vis,
                    "n_dets_in_img": len(dets),
                }
            )
        if (im_idx + 1) % 15 == 0 or (im_idx + 1) == len(im_keys):
            print(f"  [GDINO] {im_idx+1}/{len(im_keys)} images ({time.time()-t0:.1f}s)", flush=True)

    # Compute empirical detection residual covariance Sigma_det (det_box - gt_amodal_box)
    det_res = np.array(
        [m["det"]["box_xyxy"] - m["b_gt_amo"] for m in raw_matches if m["detected"]],
        dtype=np.float64,
    )
    emp_det_cov = np.cov(det_res, rowvar=False) if len(det_res) > 10 else np.diag([144.0] * 4)
    print(f"[GDINO] Matched {len(det_res)}/{len(raw_matches)} instances (recall={len(det_res)/max(len(raw_matches),1):.3f})")
    print(f"[GDINO] Empirical Sigma_det diag std (px): {np.sqrt(np.diag(emp_det_cov)).round(2)}")

    # Pass 2: Evaluate GFC BLUE fusion (Naive confidence Sigma_A vs Calibrated Sigma_A + Geometric Sigma_R)
    records = []
    for m in raw_matches:
        inst = m["inst"]
        H_img, W_img = m["rgb_shape"]
        rec = {
            "scene_id": inst.scene_id,
            "im_id": inst.im_id,
            "obj_id": inst.obj_id,
            "visib_fract": inst.visib_fract,
            "detected": int(m["detected"]),
            "det_score": float(m["det"]["score"]) if m["detected"] else np.nan,
            "iou_vis": float(m["iou_vis"]),
            "iou_amo_raw": float(m["iou_amo"]),
            "max_neighbor_iou": float(m["det"]["max_neighbor_iou"]) if m["detected"] else np.nan,
        }
        if m["detected"]:
            if inst.obj_id not in meshes_p3d:
                mesh = load_mesh_meters(models_dir, inst.obj_id)
                meshes_p3d[inst.obj_id] = renderer.prepare_mesh(inst.obj_id, mesh)
            p3d_mesh = meshes_p3d[inst.obj_id]
            d_obj = models_info[inst.obj_id]["diameter_m"]
            _, _, mask_visib = load_rgb_depth_mask(inst)

            # Perturbed pose estimate (e.g. iteration l=1)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-12
            ang = math.radians(float(rng.normal(0.0, 8.0)))
            K_ax = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            dR = np.eye(3) + math.sin(ang) * K_ax + (1.0 - math.cos(ang)) * (K_ax @ K_ax)
            T_hat = inst.T_gt.copy()
            T_hat[:3, :3] = dR @ inst.R_gt
            T_hat[:3, 3] = inst.t_gt + rng.normal(0.0, 0.015, size=3)

            scale = 0.5
            H_r, W_r = int(round(H_img * scale)), int(round(W_img * scale))
            K_r = inst.K.copy()
            K_r[0, :] *= scale
            K_r[1, :] *= scale
            ren = renderer.render_batch(
                p3d_mesh,
                torch.as_tensor(T_hat, dtype=torch.float32, device=renderer.device).unsqueeze(0),
                torch.as_tensor(K_r, dtype=torch.float32, device=renderer.device).unsqueeze(0),
                (H_r, W_r),
                return_normals=True,
            )
            xyz_r = ren["xyz_map"][0].permute(1, 2, 0).cpu().numpy()
            nrm_r = ren["normal_map"][0].permute(1, 2, 0).cpu().numpy()
            msk_r = ren["mask"][0, 0].cpu().numpy()
            mask_v_r = cv2.resize(mask_visib.astype(np.uint8), (W_r, H_r), interpolation=cv2.INTER_NEAREST) > 0

            # Compute H_eff with prior matching the 8 deg / 15 mm initial pose uncertainty
            H_vis = compute_H_vis(xyz_r, nrm_r, mask_v_r & msk_r, sigma_g=0.015, rng=rng)
            H_amo, _, _ = compute_H_amo(xyz_r, msk_r, K_r, directions=dirs_16, eps_px=0.5, sigma_h=4.0 * scale)
            # In iteration l=1 before convergence, pose covariance reflects current residual scale
            Sigma_pose_init = np.diag([math.radians(8.0) ** 2] * 3 + [0.015 ** 2] * 3)
            H_eff = np.linalg.inv(Sigma_pose_init) + 0.05 * (H_vis + H_amo)
            H_eff_inv = np.linalg.inv(H_eff)

            b_ren_s, J_b_s = compute_Jb_from_render(xyz_r, msk_r, K_r, eps_px=0.5)
            # Rescale from 0.5x render back to full-image pixel coordinates
            b_ren = b_ren_s / scale
            J_b = J_b_s / scale
            Sigma_R = J_b @ H_eff_inv @ J_b.T + np.diag([2.0] * 4)

            b_det = m["det"]["box_xyxy"]
            Sigma_A_naive, Sigma_A_cal = compute_sigma_A_models(
                b_det, m["det"]["score"], m["det"]["max_neighbor_iou"], emp_det_cov
            )

            b_fus_naive, Sig_post_naive, alpha_naive, _ = gfc_blue_fusion(b_ren, Sigma_R, b_det, Sigma_A_naive, W_img, H_img)
            b_fus_cal, Sig_post_cal, alpha_cal, _ = gfc_blue_fusion(b_ren, Sigma_R, b_det, Sigma_A_cal, W_img, H_img)

            b_gt = m["b_gt_amo"]
            rec.update(
                {
                    "box_l1_raw": float(np.abs(b_det - b_gt).mean()),
                    "box_l1_render": float(np.abs(b_ren - b_gt).mean()),
                    "box_l1_gfc_naive": float(np.abs(b_fus_naive - b_gt).mean()),
                    "box_l1_gfc_cal": float(np.abs(b_fus_cal - b_gt).mean()),
                    "iou_amo_gfc_naive": box_iou_xyxy(b_fus_naive, b_gt),
                    "iou_amo_gfc_cal": box_iou_xyxy(b_fus_cal, b_gt),
                    "alpha_render_naive": alpha_naive,
                    "alpha_render_cal": alpha_cal,
                    "post_uncert_cal": float(math.sqrt(np.trace(Sig_post_cal))),
                    "post_uncert_naive": float(math.sqrt(np.trace(Sig_post_naive))),
                }
            )
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(out_dir, "gdino_sigma_a_records.csv"), index=False)

    det_df = df[df["detected"] == 1].copy()
    sp_conf_vis = stats.spearmanr(det_df["visib_fract"], det_df["det_score"])
    sp_unc_err_cal = stats.spearmanr(det_df["post_uncert_cal"], det_df["box_l1_gfc_cal"])
    sp_unc_err_naive = stats.spearmanr(det_df["post_uncert_naive"], det_df["box_l1_gfc_naive"])

    # Recall by occlusion bin
    bins = [0.0, 0.3, 0.6, 0.85, 1.01]
    labels = ["[0.05,0.3)", "[0.3,0.6)", "[0.6,0.85)", "[0.85,1.0]"]
    df["occ_bin"] = pd.cut(df["visib_fract"], bins=bins, labels=labels)
    recall_by_bin = df.groupby("occ_bin", observed=False)["detected"].mean().to_dict()
    conf_by_bin = det_df.groupby(pd.cut(det_df["visib_fract"], bins=bins, labels=labels), observed=False)["det_score"].mean().to_dict()

    summary = {
        "n_gt_total": int(len(df)),
        "n_detected": int(len(det_df)),
        "overall_recall": float(df["detected"].mean()),
        "recall_by_visib_bin": {str(k): float(v) for k, v in recall_by_bin.items()},
        "mean_conf_by_visib_bin": {str(k): float(v) if not np.isnan(v) else None for k, v in conf_by_bin.items()},
        "spearman_visib_vs_gdino_conf": float(sp_conf_vis.statistic),
        "spearman_visib_vs_gdino_conf_p": float(sp_conf_vis.pvalue),
        "emp_det_std_px": np.sqrt(np.diag(emp_det_cov)).tolist(),
        "mean_box_l1_raw_px": float(det_df["box_l1_raw"].mean()),
        "mean_box_l1_gfc_naive_px": float(det_df["box_l1_gfc_naive"].mean()),
        "mean_box_l1_gfc_cal_px": float(det_df["box_l1_gfc_cal"].mean()),
        "mean_iou_amo_raw": float(det_df["iou_amo_raw"].mean()),
        "mean_iou_amo_gfc_naive": float(det_df["iou_amo_gfc_naive"].mean()),
        "mean_iou_amo_gfc_cal": float(det_df["iou_amo_gfc_cal"].mean()),
        "spearman_post_uncert_vs_err_cal": float(sp_unc_err_cal.statistic),
        "spearman_post_uncert_vs_err_naive": float(sp_unc_err_naive.statistic),
    }

    with open(os.path.join(out_dir, "gdino_sigma_a_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ GROUNDINGDINO + SIGMA_A SUMMARY ================")
    print(f"Recall overall: {summary['overall_recall']:.3f} | By bin: {summary['recall_by_visib_bin']}")
    print(f"GDINO conf by visib bin: {summary['mean_conf_by_visib_bin']}")
    print(f"Spearman(visib_fract, GDINO_conf) = {summary['spearman_visib_vs_gdino_conf']:+.3f} (p={summary['spearman_visib_vs_gdino_conf_p']:.2e})")
    print(f"Amodal Box L1 (px): Raw={summary['mean_box_l1_raw_px']:.2f} | GFC-Naive={summary['mean_box_l1_gfc_naive_px']:.2f} | GFC-Calibrated={summary['mean_box_l1_gfc_cal_px']:.2f}")
    print(f"Amodal Box IoU:     Raw={summary['mean_iou_amo_raw']:.3f} | GFC-Naive={summary['mean_iou_amo_gfc_naive']:.3f} | GFC-Calibrated={summary['mean_iou_amo_gfc_cal']:.3f}")
    print(f"Uncert-Error Spearman: Naive={summary['spearman_post_uncert_vs_err_naive']:+.3f} vs Calibrated={summary['spearman_post_uncert_vs_err_cal']:+.3f}")

    # Plot white-background vector PDF
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.facecolor": "white", "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), dpi=300)

    # (a) Recall & GDINO confidence vs occlusion bin
    ax = axes[0]
    x = np.arange(len(labels))
    rec_vals = [summary["recall_by_visib_bin"][l] for l in labels]
    conf_vals = [summary["mean_conf_by_visib_bin"][l] or 0.0 for l in labels]
    ax.bar(x - 0.18, rec_vals, 0.35, color="#3182bd", label="GDINO Recall")
    ax.bar(x + 0.18, conf_vals, 0.35, color="#fd8d3c", label="GDINO Mean Conf")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall / Confidence")
    ax.set_title("(a) GDINO Recall vs. Occlusion-Invariant Conf")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # (b) Amodal Box L1 Error: Raw vs GFC-Naive vs GFC-Calibrated
    ax = axes[1]
    methods = ["Raw\nGDINO", "GFC\n(Naive Conf)", "GFC\n(Cal + Geo)"]
    errs = [summary["mean_box_l1_raw_px"], summary["mean_box_l1_gfc_naive_px"], summary["mean_box_l1_gfc_cal_px"]]
    bars = ax.bar(methods, errs, color=["#de2d26", "#fc9272", "#2ca02c"], width=0.55)
    for b, e in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, e + 0.3, f"{e:.1f}px", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Mean Amodal Box L1 Error (px)")
    ax.set_title("(b) GFC Fusion with Calibrated $\\Sigma_A$")
    ax.grid(axis="y", alpha=0.25)

    # (c) Accuracy-Rejection curve (E7 safety gating preview)
    ax = axes[2]
    rej_rates = np.linspace(0.0, 0.7, 15)
    for col_u, col_iou, color, label in [
        ("post_uncert_cal", "iou_amo_gfc_cal", "#2ca02c", "GFC-Cal $\\mathrm{tr}(\\Sigma_{\\mathrm{post}})$"),
        ("post_uncert_naive", "iou_amo_gfc_naive", "#fd8d3c", "GFC-Naive Conf"),
    ]:
        order = np.argsort(det_df[col_u].values)  # keep lowest uncertainty
        ious_sorted = det_df[col_iou].values[order]
        acc_curve = []
        for r in rej_rates:
            k_keep = max(int(round((1.0 - r) * len(ious_sorted))), 1)
            acc_curve.append(float((ious_sorted[:k_keep] >= 0.70).mean()))
        ax.plot(rej_rates * 100.0, np.array(acc_curve) * 100.0, marker="o", ms=3.5, lw=1.8, color=color, label=label)
    ax.set_xlabel("Rejection Rate (%)")
    ax.set_ylabel("Retained Box Acc (IoU >= 0.70, %)")
    ax.set_title("(c) E7 Safety-Gating Rejection Curve")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_pdf = os.path.join(fig_dir, "fig_gdino_sigma_a.pdf")
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[GDINO] Saved figure -> {out_pdf}")


if __name__ == "__main__":
    main()
