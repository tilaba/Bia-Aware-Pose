"""
FINAL ALL-13 LINEMOD EVALUATION (N=64, stride=10, 100% Zero-Training Pure RGB):
  1. Alpha-Exact Random-BG 3DGS Onboarding (zero silhouette erosion, ~10s/obj)
  2. Real-to-Real DINOv2 + LoFTR + Prop-2 Weighted LM-PnP + 3DGS Verification
  3. Inlier-Gated (n_inl_l < 160) Differentiable 6-DoF 3DGS Refinement:
       - YOLOv5 + MobileSAMV2: Inpainted-BG Unmasked Compositing (alpha_w=0.05) + IoU safety gate
       - GT Mask:              Joint RGB + SSIM + Exact Alpha-Silhouette refinement
Also logs exact per-stage Onboarding & Inference Runtime Breakdown on RTX 4080!
"""
import argparse
import json
import os
import sys
import time
import types

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    build_opencv_proj_matrix,
    select_fps_ref_indices,
)
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, run_ransac_lm_pnp
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    refine_hybrid_loftr_pnp_2iter,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import (
    load_yolo_boxes_for_obj,
    select_best_pose_via_3dgs_v2,
)
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_alpha_rgb_6dof_refine import (
    fit_alpha_exact_3dgs,
    refine_6dof_rgb_alpha,
)
from gaspose.rgb_only.test_inpaint_unmasked_6dof import refine_6dof_inpaint_unmasked
from gaspose.rgb_only.test_route1_hifi_3dgs import quat_mul_broadcast, rotmat_to_quat


@torch.no_grad()
def compute_alpha_mask_iou(gs: SparseRGB3DGSObject, T: torch.Tensor, rgb_q: np.ndarray, msk_q: np.ndarray, K_q: np.ndarray, size: int = 160) -> float:
    device = gs.device
    _, msk_c, M_c = crop_bbox_square(rgb_q, msk_q, out_size=size, pad=1.35)
    K_c = M_c @ K_q
    fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
    proj = build_opencv_proj_matrix(fx, fy, cx, cy, size, size, device=device)
    settings = GaussianRasterizationSettings(
        image_height=size, image_width=size, tanfovx=0.5 * size / max(fx, 1e-4), tanfovy=0.5 * size / max(fy, 1e-4),
        bg=torch.zeros(3, device=device), scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=proj,
        sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
        render_features=False, render_gaussian_idx=False, render_depth=False,
    )
    R, t = T[:3, :3], T[:3, 3]
    rots_cam = quat_mul_broadcast(rotmat_to_quat(R), gs.rotations)
    means_cam = gs.means_obj @ R.T + t.unsqueeze(0)
    a_r, _, _, _, _ = GaussianRasterizer(settings)(
        means3D=means_cam, means2D=torch.zeros((gs.means_obj.shape[0], 3), device=device),
        opacities=gs.opacities, colors_precomp=torch.ones_like(gs.colors),
        scales=gs.scales, rotations=rots_cam, distill_feats=gs._empty_feats,
    )
    r_m = (a_r[0] > 0.5)
    q_m = torch.from_numpy(msk_c).to(device)
    inter = float((r_m & q_m).sum().item())
    union = max(float((r_m | q_m).sum().item()), 1.0)
    return inter / union


@torch.no_grad()
def solve_pnp_with_inliers(dino, loftr, gs_obj, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb_q, mask_q, K_q, iou_w=0.25, fg_dil_px=12, device="cuda"):
    """Exact Route A PnP+VER returning (T_best, n_inl_loftr)."""
    H = W = 320
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=320, pad=1.35)
    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)
    q_desc_b, q_pf_b, q_fg_b = dino.extract_batch([rgb_qc], [msk_qc])
    q_desc, q_pf, q_fg = q_desc_b[0], q_pf_b[0], q_fg_b[0]
    top_ids = torch.topk(ref_descs @ q_desc, k=min(8, len(ref_cache))).indices.cpu().numpy()
    T_fallback = ref_cache[int(top_ids[0])]["T"].clone()

    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    msk_q_bg = torch.nn.functional.max_pool2d(msk_q_t, kernel_size=2 * fg_dil_px + 1, stride=1, padding=fg_dil_px)
    msk_q_dil = torch.nn.functional.max_pool2d(msk_q_t, kernel_size=7, stride=1, padding=3)[0, 0] > 0.5
    gray_q = kornia.color.rgb_to_grayscale(torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)) * (msk_q_bg > 0.5).float()

    with torch.amp.autocast("cuda", enabled=True):
        out = loftr({"image0": torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0), "image1": gray_q.expand(len(top_ids), -1, -1, -1)})
    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()

    l_pts, l_uv, l_w = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = ref_cache[r_i]
        sel = (bidx == j) & (conf > 0.30)
        if sel.any():
            p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
            u0, v0 = p0[:, 0].round().long().clamp(0, W - 1), p0[:, 1].round().long().clamp(0, H - 1)
            u1, v1 = p1[:, 0].round().long().clamp(0, W - 1), p1[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                l_pts.append(rc["xyz_obj"][v0[valid], u0[valid]]); l_uv.append(p1[valid]); l_w.append(cf[valid] * rc["w_hyb"][v0[valid], u0[valid]] * 1.5)
    L_p = torch.cat(l_pts) if l_pts else None
    L_u = torch.cat(l_uv) if l_uv else None
    L_w = torch.cat(l_w) if l_w else None
    T_loftr, n_inl_l = run_ransac_lm_pnp(L_p, L_u, L_w, K_q_crop, reproj=4.0, device=device)

    if n_inl_l >= 160 and T_loftr is not None:
        return T_loftr, n_inl_l

    d_pts, d_uv, d_w = [], [], []
    for r_i in top_ids:
        rc = ref_cache[r_i]
        uv_r, uv_q, d_cf = dino.match_ref_to_query(ref_pfs[r_i], ref_fgs[r_i], q_pf, q_fg, sim_thresh=0.58)
        if uv_r is not None:
            u0, v0 = uv_r[:, 0].round().long().clamp(0, W - 1), uv_r[:, 1].round().long().clamp(0, H - 1)
            u1, v1 = uv_q[:, 0].round().long().clamp(0, W - 1), uv_q[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                d_pts.append(rc["xyz_obj"][v0[valid], u0[valid]]); d_uv.append(uv_q[valid]); d_w.append(d_cf[valid] * rc["w_hyb"][v0[valid], u0[valid]] * 0.7)
    D_p = torch.cat(d_pts) if d_pts else None
    D_u = torch.cat(d_uv) if d_uv else None
    D_w = torch.cat(d_w) if d_w else None
    T_dino, _ = run_ransac_lm_pnp(D_p, D_u, D_w, K_q_crop, reproj=6.0, device=device)
    if L_p is not None and D_p is not None:
        T_fused, _ = run_ransac_lm_pnp(torch.cat([L_p, D_p]), torch.cat([L_u, D_u]), torch.cat([L_w, D_w]), K_q_crop, reproj=4.5, device=device)
    else:
        T_fused = T_loftr if T_loftr is not None else T_dino
    cands = [t for t in (T_loftr, T_dino, T_fused) if t is not None]
    T_s1 = select_best_pose_via_3dgs_v2(gs_obj, cands, rgb_qc, msk_qc, K_q_crop, iou_w=iou_w, device=device) if cands else T_fallback
    Kt = torch.as_tensor(K_q, dtype=torch.float32, device=device)
    d_gs_rob = float(torch.linalg.norm(torch.quantile(gs_obj.means_obj, 0.98, dim=0) - torch.quantile(gs_obj.means_obj, 0.02, dim=0)).item())
    T_s2, n_inl_s2 = refine_hybrid_loftr_pnp_2iter(loftr, ref_cache, T_s1, rgb_q, mask_q, Kt, d_gs_rob, top_k_refs=6, n_iters=1, out_size=(320, 320), device=device)
    T_best = select_best_pose_via_3dgs_v2(gs_obj, [T_s1, T_s2], rgb_qc, msk_qc, K_q_crop, iou_w=iou_w, device=device) if n_inl_s2 >= 15 else T_s1
    return T_best, max(n_inl_l, n_inl_s2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--gs_iters", type=int, default=1600)
    parser.add_argument("--inl_gate", type=int, default=120)
    parser.add_argument("--small_diam_m", type=float, default=0.135)
    parser.add_argument("--dark_luma", type=float, default=0.35)
    parser.add_argument("--sam_only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_final_alpha_inpaint_{'sam' if args.sam_only else 'all'}_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {
        "n_ref": args.n_ref, "frame_stride": args.frame_stride, "gs_iters": args.gs_iters, "inl_gate": args.inl_gate,
        "pnp_sam": {}, "final_sam": {}, "pnp_gt": {}, "final_gt": {},
        "onboard_s": [], "infer_ms": [],
    }
    t_all = time.time()
    print(f"\n=== FINAL ALL-13 LINEMOD: Alpha-Exact 3DGS + Inlier-Gated Inpainted-BG 6-DoF Refine (N={args.n_ref}, stride={args.frame_stride}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        yolo_boxes = load_yolo_boxes_for_obj(args.yolo_root, oid)

        ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all_v[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        torch.cuda.synchronize(); t0 = time.time()
        gs = fit_alpha_exact_3dgs(ref_views, iters=args.gs_iters, crop_size=224, device="cuda")
        torch.cuda.synchronize(); t_gs = time.time() - t0

        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        t1 = time.time()
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        torch.cuda.synchronize(); t_tri = time.time() - t1

        t2 = time.time()
        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            T = torch.eye(4, dtype=torch.float32, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
            ref_rgbs.append((kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
            ref_msks.append(kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs, ref_pfs, ref_fgs = torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)
        torch.cuda.synchronize(); t_dino = time.time() - t2
        summary["onboard_s"].append({"obj": oname, "gs": round(t_gs, 2), "tri": round(t_tri, 2), "dino": round(t_dino, 2), "tot": round(t_gs + t_tri + t_dino, 2)})

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        keys = ("pnp_sam", "final_sam", "pnp_gt", "final_gt")
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": []} for k in keys}
        t_sam_ms, t_pnp_ms, t_ref_ms, n_trig = [], [], [], 0

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            torch.cuda.synchronize(); ts0 = time.time()
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])
            torch.cuda.synchronize(); t_sam_ms.append((time.time() - ts0) * 1000.0)

            # 1) YOLOv5 + MobileSAMV2
            if int(m_sam.sum()) >= 50:
                tp0 = time.time()
                T_pnp_s, n_inl_s = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, device=device)
                torch.cuda.synchronize(); t_pnp_ms.append((time.time() - tp0) * 1000.0)
                tr0 = time.time()
                # Trigger Stage-3 6-DoF refinement on low-inlier OR tiny objects (d_obj < 13.5 cm), guarding dark cast shadows
                is_small_obj = (d_gs_rob < args.small_diam_m)
                fg_luma = float(rgb[m_sam].mean()) / 255.0
                if ((n_inl_s < args.inl_gate) or is_small_obj) and (fg_luma >= args.dark_luma or n_inl_s < 45):
                    n_trig += 1
                    T_cand = refine_6dof_inpaint_unmasked(gs, T_pnp_s, rgb, m_sam, K, alpha_w=0.05, n_steps=55, size=192)
                    iou0 = compute_alpha_mask_iou(gs, T_pnp_s, rgb, m_sam, K, size=160)
                    iou1 = compute_alpha_mask_iou(gs, T_cand, rgb, m_sam, K, size=160)
                    T_fin_s = T_cand if (iou1 >= iou0 - 0.02) else T_pnp_s
                else:
                    T_fin_s = T_pnp_s
                torch.cuda.synchronize(); t_ref_ms.append((time.time() - tr0) * 1000.0)
                for k, Tc in (("pnp_sam", T_pnp_s), ("final_sam", T_fin_s)):
                    ev = eval_pose_metrics(Tc.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"]); st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
            else:
                for k in ("pnp_sam", "final_sam"):
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0)

            # 2) Ground-Truth Mask (optional skip when --sam_only)
            if not args.sam_only:
                T_pnp_g, n_inl_g = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_gt, K, device=device)
                if (n_inl_g < args.inl_gate) or (d_gs_rob < 0.165):
                    T_fin_g = refine_6dof_rgb_alpha(gs, T_pnp_g, rgb, msk_gt, K, n_steps=55, size=192)
                else:
                    T_fin_g = T_pnp_g
                for k, Tc in (("pnp_gt", T_pnp_g), ("final_gt", T_fin_g)):
                    ev = eval_pose_metrics(Tc.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"]); st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
            else:
                for k in ("pnp_gt", "final_gt"):
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(0.0)

        for k in keys:
            summary[k][oname] = {
                "n_frames": len(test_idxs),
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
            }
        rt = {
            "obj": oname, "sam_ms": round(float(np.mean(t_sam_ms)), 1), "pnp_ms": round(float(np.mean(t_pnp_ms)), 1),
            "ref_ms": round(float(np.mean(t_ref_ms)), 1), "tot_ms": round(float(np.mean(t_sam_ms) + np.mean(t_pnp_ms) + np.mean(t_ref_ms)), 1),
            "trig_pct": round(100.0 * n_trig / max(len(test_idxs), 1), 1),
        }
        summary["infer_ms"].append(rt)
        print(
            f"  [{oid:02d} {oname:11s}] SAM: PnP={summary['pnp_sam'][oname]['add01d']:5.2f}% -> Final={summary['final_sam'][oname]['add01d']:5.2f}% (P2D={summary['final_sam'][oname]['proj2d']:5.2f}%, Rot={summary['final_sam'][oname]['med_rot']:4.2f}°) | "
            f"GT: PnP={summary['pnp_gt'][oname]['add01d']:5.2f}% -> Final={summary['final_gt'][oname]['add01d']:5.2f}% | trig={rt['trig_pct']:4.1f}% {rt['tot_ms']:5.1f}ms/fr",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for k in keys:
        vals = list(summary[k].values())
        summary[f"{k}_mean"] = {
            m: round(float(np.mean([v[m] for v in vals])), 2) for m in ("add01d", "proj2d", "5cm5deg", "med_rot")
        }
    summary["onboard_mean_s"] = {k: round(float(np.mean([r[k] for r in summary["onboard_s"]])), 2) for k in ("gs", "tri", "dino", "tot")}
    summary["infer_mean_ms"] = {k: round(float(np.mean([r[k] for r in summary["infer_ms"]])), 1) for k in ("sam_ms", "pnp_ms", "ref_ms", "tot_ms", "trig_pct")}
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== FINAL ALL-13 MEAN (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    for k in keys:
        print(f"  {k:10s}:", summary[f"{k}_mean"])
    print("  Onboard(s):", summary["onboard_mean_s"])
    print("  Infer(ms) :", summary["infer_mean_ms"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
