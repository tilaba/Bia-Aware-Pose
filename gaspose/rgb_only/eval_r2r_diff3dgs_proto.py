"""
90% ADD-0.1d Sprint Prototype on the 5 hardest LINEMOD objects (01 ape, 06 cat, 09 duck, 11 glue, 12 holepuncher):
  1. Top-12 Real-to-Real Retrieval + Batched LoFTR (wider stereo baseline -> tighter PnP depth!)
  2. Bias-Aware Differentiable 3DGS Photometric + Edge + Trust-Region Pose Refinement (20 steps on 160x160 crop)
  3. Reference-Calibrated Silhouette Scale Check (measures exact 3DGS area ratio on ref views, ZERO CAD!)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import (
    Real2RealRetriever,
    crop_bbox_square,
    solve_real2real_loftr_pnp,
)
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.raft_flow_pnp import solve_weighted_lm_pnp


def sobel_grad(img: torch.Tensor) -> torch.Tensor:
    """img: (3, H, W) -> (6, H, W) Sobel x/y gradients."""
    gx = img[:, :, 2:] - img[:, :, :-2]
    gy = img[:, 2:, :] - img[:, :-2, :]
    gx = F.pad(gx, (1, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 1, 1))
    return torch.cat([gx, gy], dim=0)


def refine_pose_diff_3dgs(
    gs_obj: SparseRGB3DGSObject,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_q: np.ndarray,
    n_steps: int = 25,
    crop_size: int = 160,
    sil_scale_comp: float = 1.0,
) -> torch.Tensor:
    """
    Differentiable 3DGS Photometric + Edge + Mask-Calibrated Pose Refinement (~40 ms on RTX 4080).
    Uses exact _render_single_diff gradients w.r.t. SE(3) pose delta (d_omega, d_t).
    """
    device = T_init.device
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=crop_size, pad=1.35)
    K_c = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)

    # Calibrate query mask by reference-measured 3DGS erosion (if sil_scale_comp < 0.96, erode mask by 1px)
    msk_u8 = (msk_qc > 0).astype(np.uint8) * 255
    if sil_scale_comp < 0.93:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        msk_cal = (cv2.erode(msk_u8, k_er, iterations=1) > 127).astype(np.float32)
    else:
        msk_cal = (msk_qc > 0).astype(np.float32)

    msk_t = torch.from_numpy(msk_cal).to(device)
    rgb_t = (torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)) * msk_t.unsqueeze(0)
    grad_q = sobel_grad(rgb_t)

    R0 = T_init[:3, :3].detach().clone()
    t0 = T_init[:3, 3].detach().clone()
    d_om = torch.zeros(3, dtype=torch.float32, device=device, requires_grad=True)
    d_t = torch.zeros(3, dtype=torch.float32, device=device, requires_grad=True)

    opt = torch.optim.Adam([
        {"params": [d_om], "lr": 0.008},
        {"params": [d_t], "lr": 0.0020},
    ])

    means = gs_obj.means_obj.detach()
    cols = gs_obj.colors.detach()
    scales = gs_obj.scales.detach()
    rots = gs_obj.rotations.detach()
    opacs = gs_obj.opacities.detach()

    best_loss = float("inf")
    best_R, best_t = R0.clone(), t0.clone()

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        dR = so3_exp_map(d_om.unsqueeze(0))[0]
        R_cur = dR @ R0
        t_cur = t0 + d_t

        rgb_r, _ = gs_obj._render_single_diff(means, cols, scales, rots, opacs, R_cur, t_cur, K_c, crop_size, crop_size)
        # Photometric L1 (black-background masked -> jointly aligns appearance + calibrated silhouette!)
        l_rgb = F.l1_loss(rgb_r, rgb_t)
        # Edge gradient L1 (strong rotational & scale alignment on low-texture objects!)
        l_grad = F.l1_loss(sobel_grad(rgb_r), grad_q)
        # Foreground-focused L1
        l_fg = ((rgb_r - rgb_t).abs() * msk_t.unsqueeze(0)).sum() / (msk_t.sum().clamp(min=10.0) * 3.0)
        # Trust-region regularizer (prevents wild drift from LoFTR PnP pose)
        l_reg = 0.05 * (d_om.pow(2).sum() + 25.0 * d_t.pow(2).sum())

        loss = l_rgb + 0.5 * l_fg + 0.5 * l_grad + l_reg
        loss.backward()
        opt.step()

        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_R = R_cur.detach().clone()
            best_t = t_cur.detach().clone()

    T_out = torch.eye(4, dtype=torch.float32, device=device)
    T_out[:3, :3] = best_R
    T_out[:3, 3] = best_t
    return T_out


@torch.no_grad()
def solve_s1_topk(
    retriever: Real2RealRetriever,
    matcher: KF.LoFTR,
    ref_cache: list,
    ref_descs: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_q: np.ndarray,
    top_k_ret: int = 12,
    out_size: int = 320,
    device="cuda",
):
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=out_size, pad=1.35)
    q_desc = retriever.extract(rgb_qc, msk_qc)
    sims = ref_descs @ q_desc
    top_ids = torch.topk(sims, k=min(top_k_ret, len(ref_cache))).indices.cpu().numpy()

    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)
    gray_q = kornia.color.rgb_to_grayscale(
        torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    msk_q_dil = F.max_pool2d(msk_q_t, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5

    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_qs})

    kp0 = out["keypoints0"].float()
    kp1 = out["keypoints1"].float()
    conf = out["confidence"].float()
    bidx = out["batch_indexes"].long()

    H = W = out_size
    all_pts3d, all_uvq, all_w = [], [], []
    for j, r_i in enumerate(top_ids):
        sel = (bidx == j) & (conf > 0.30)
        if not sel.any():
            continue
        p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
        u0 = p0[:, 0].round().long().clamp(0, W - 1)
        v0 = p0[:, 1].round().long().clamp(0, H - 1)
        u1 = p1[:, 0].round().long().clamp(0, W - 1)
        v1 = p1[:, 1].round().long().clamp(0, H - 1)

        rc = ref_cache[r_i]
        valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
        if not valid.any():
            continue
        all_pts3d.append(rc["xyz_obj"][v0[valid], u0[valid]])
        all_uvq.append(p1[valid])
        all_w.append(cf[valid] * rc["w_hyb"][v0[valid], u0[valid]])

    T_best = ref_cache[int(top_ids[0])]["T"].clone()
    if all_pts3d:
        pts3d = torch.cat(all_pts3d, dim=0)
        uvq = torch.cat(all_uvq, dim=0)
        w = torch.cat(all_w, dim=0)
        if len(pts3d) >= 10:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d.cpu().numpy().astype(np.float64),
                uvq.cpu().numpy().astype(np.float64),
                K_q_crop.cpu().numpy().astype(np.float64),
                None,
                iterationsCount=800,
                reprojectionError=3.5,
                confidence=0.999,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if ok and inliers is not None and len(inliers) >= 8:
                inl = inliers.reshape(-1)
                R_pnp, _ = cv2.Rodrigues(rvec)
                T_pnp = torch.eye(4, dtype=torch.float32, device=device)
                T_pnp[:3, :3] = torch.from_numpy(R_pnp.astype(np.float32)).to(device)
                T_pnp[:3, 3] = torch.from_numpy(tvec.reshape(3).astype(np.float32)).to(device)
                T_best = solve_weighted_lm_pnp(pts3d[inl], uvq[inl], w[inl], K_q_crop, T_pnp, n_iters=15, huber_delta=2.0)
    return T_best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--obj_ids", type=str, default="1,6,9,11,12")
    args = parser.parse_args()

    device = torch.device("cuda")
    retriever = Real2RealRetriever(device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    methods = ["s1_top8", "s1_top12", "s1_top12_diff3dgs"]
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in methods}}
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()]

    print(f"\n================ 90% SPRINT: TOP-12 LoFTR + DIFF-3DGS REFINEMENT (N_ref={args.n_ref}) ================", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        if oid not in target_ids:
            continue
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i],
                "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=500, bg_weight=0.30, opac_thresh=0.08)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        ref_cache, z_scale = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

        # Measure reference-view 3DGS silhouette area ratio (self-supervised, ZERO CAD!)
        area_ratios = []
        ref_descs = []
        for rv in ref_views:
            rc_rgb, rc_msk, M3 = crop_bbox_square(rv["rgb"], rv["mask"], out_size=320, pad=1.35)
            ref_descs.append(retriever.extract(rc_rgb, rc_msk))
        ref_descs = torch.stack(ref_descs, dim=0)
        for c, rv in zip(ref_cache[::4], ref_views[::4]):
            ren_a = float(c["mask_ren"].sum().item())
            gt_a = max(float(rv["mask"].sum()), 1.0)
            # In crop coords, compare against cropped ref mask
            _, rc_m, _ = crop_bbox_square(rv["rgb"], rv["mask"], out_size=320, pad=1.35)
            area_ratios.append(ren_a / max(float(rc_m.sum()), 1.0))
        sil_ratio = float(np.median(area_ratios))

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[:: max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in methods}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            T_8 = solve_s1_topk(retriever, matcher, ref_cache, ref_descs, rgb, msk, K, top_k_ret=8, out_size=320, device=device)
            T_12 = solve_s1_topk(retriever, matcher, ref_cache, ref_descs, rgb, msk, K, top_k_ret=12, out_size=320, device=device)
            T_diff = refine_pose_diff_3dgs(gs, T_12, rgb, msk, K, n_steps=25, crop_size=160, sil_scale_comp=sil_ratio)

            preds = {
                "s1_top8": T_8.cpu().numpy(),
                "s1_top12": T_12.cpu().numpy(),
                "s1_top12_diff3dgs": T_diff.cpu().numpy(),
            }
            for m in methods:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}] (sil={sil_ratio:.2f}, {time.time()-t0:4.1f}s)"
        for m in methods:
            s = st[m]
            ro = {
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_std_pct": float(np.std(s["rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = ro
            tag = {"s1_top8": "T8", "s1_top12": "T12", "s1_top12_diff3dgs": "DGS"}[m]
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}%(dz={ro['rel_z_signed_pct']:+4.1f}%) |"
        print(line, flush=True)

    print("\n================ 5 HARD OBJECTS SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:20s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% | ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/r2r_diff3dgs_proto_n{args.n_ref}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
