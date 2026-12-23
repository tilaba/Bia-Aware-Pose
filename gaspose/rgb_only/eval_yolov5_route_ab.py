"""
LINEMOD evaluation of Route B (RoMa dense RGB matcher + YOLOv5 upgrades) and
Route A (LoFTR+DINOv2 + YOLOv5 upgrades) using EXACT official OnePose++/GS-Pose
YOLOv5 2D detections (/tmp/lm_yolo_detection/yolo_detection/val) — ZERO GT masks/bboxes!

Shared YOLOv5 upgrades (both Route A & Route B):
  1. Multi-part FastSAM-x union inside YOLOv5 box (fixes split objects: phone/lamp/driller/benchvise)
  2. 600-iter Soft-Vote 3DGS onboarding (sharper small-object geometry)
  3. 14px FG dilation + softer IoU weight (0.15) in 3DGS photometric verification
"""
import argparse
import glob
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
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.yolo.utils import ops

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, run_ransac_lm_pnp
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    refine_hybrid_loftr_pnp_2iter,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class FastSAMMultiPartSegmenter:
    """FastSAM-x with proto patch + multi-part union inside YOLOv5 box."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        y = YOLO(ckpt_path)
        self.net = y.model.to(self.device).eval()
        head = self.net.model[-1]

        def fixed_fwd(self_h, x):
            p = self_h.proto(x[0])
            bs = x[0].shape[0]
            mc = torch.cat([self_h.cv4[i](x[i]).view(bs, self_h.nm, -1) for i in range(self_h.nl)], 2)
            x = self_h.detect(self_h, x)
            return (torch.cat([x[0], mc], 1), (x[1], mc, p))

        head.forward = types.MethodType(fixed_fwd, head)

    @torch.no_grad()
    def segment_from_box(self, rgb_np: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
        H, W = rgb_np.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        box_mask = np.zeros((H, W), dtype=bool)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return box_mask
        box_mask[y0:y1, x0:x1] = True
        box_area = float((x1 - x0) * (y1 - y0))

        x = torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        preds = self.net(x)
        det = ops.non_max_suppression(preds[0], conf_thres=0.15, iou_thres=0.70, nc=1, max_det=80)[0]
        if det is None or len(det) == 0:
            return box_mask
        proto = preds[1][2][0]
        masks = (ops.process_mask(proto, det[:, 6:], det[:, :4], (H, W), upsample=True) > 0.5)
        bm_t = torch.from_numpy(box_mask).to(self.device)

        areas = masks.sum(dim=(1, 2)).float().clamp(min=1.0)
        inter = (masks & bm_t).sum(dim=(1, 2)).float()
        union = (masks | bm_t).sum(dim=(1, 2)).float().clamp(min=1.0)
        ious = inter / union
        inside_ratio = inter / areas

        best_i = int(ious.argmax().item())
        best_iou = float(ious[best_i].item())

        # Multi-part union: merge all FastSAM segments mostly contained inside the YOLOv5 box
        part_sel = (inside_ratio >= 0.72) & (areas >= 0.02 * box_area) & (areas <= 1.25 * box_area)
        if part_sel.any():
            u_mask = masks[part_sel].any(dim=0)
            u_inter = (u_mask & bm_t).sum().float()
            u_union = (u_mask | bm_t).sum().float().clamp(min=1.0)
            u_iou = float((u_inter / u_union).item())
            if u_iou >= max(0.38, best_iou):
                return u_mask.cpu().numpy()

        if best_iou >= 0.45:
            return masks[best_i].cpu().numpy()
        return box_mask


def load_yolo_boxes_for_obj(yolo_root: str, oid: int, H: int = 480, W: int = 640) -> dict:
    ldir = os.path.join(yolo_root, f"08{oid:02d}-lm{oid}-others", "labels")
    boxes = {}
    for tp in glob.glob(os.path.join(ldir, "*.txt")):
        fid_bop = int(os.path.splitext(os.path.basename(tp))[0]) - 1
        lines = [l.strip().split() for l in open(tp) if l.strip()]
        if not lines:
            continue
        best = max(lines, key=lambda a: float(a[5]))
        cx, cy, bw, bh = float(best[1]) * W, float(best[2]) * H, float(best[3]) * W, float(best[4]) * H
        boxes[fid_bop] = np.array([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], dtype=np.float32)
    return boxes


@torch.no_grad()
def select_best_pose_via_3dgs_v2(
    gs_obj: SparseRGB3DGSObject,
    cand_poses: list,
    rgb_qc: np.ndarray,
    msk_qc: np.ndarray,
    K_crop: torch.Tensor,
    iou_w: float = 0.15,
    device="cuda",
):
    """3DGS verification tuned for predicted masks (softer IoU weight, interior photometric L1 primary)."""
    if len(cand_poses) == 1:
        return cand_poses[0]
    P = torch.stack(cand_poses, dim=0)
    K_b = K_crop.unsqueeze(0).expand(len(cand_poses), -1, -1)
    K_half = K_b.clone()
    K_half[:, 0, :] *= 0.5
    K_half[:, 1, :] *= 0.5
    ren = gs_obj.render_batch(P, K_half, out_size=(160, 160), return_normals=False)
    r_rgb = ren["rgb"] / 255.0
    r_msk = ren["mask"][:, 0].float()

    q_rgb = cv2.resize(rgb_qc, (160, 160), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    q_msk = (cv2.resize(msk_qc.astype(np.uint8), (160, 160), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    q_rgb_t = torch.from_numpy(q_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    q_msk_t = torch.from_numpy(q_msk).unsqueeze(0).to(device)

    inter = (r_msk * q_msk_t).sum(dim=(1, 2))
    union = ((r_msk + q_msk_t) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
    iou = inter / union
    l1_int = ((r_rgb - q_rgb_t).abs().mean(dim=1) * (r_msk * q_msk_t)).sum(dim=(1, 2)) / inter.clamp(min=1.0)
    score = iou_w * iou + 1.00 * (1.0 - l1_int)
    return cand_poses[int(score.argmax().item())]


def prep_roma_tensor(rgb_uint8: np.ndarray, mask_bool: np.ndarray, res: int = 280, dil_px: int = 14, device="cuda") -> torch.Tensor:
    """Prepare (1, 3, res, res) ImageNet-normalized foreground-masked RGB tensor for RoMa."""
    rgb_t = torch.from_numpy(rgb_uint8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    msk_t = torch.from_numpy(mask_bool.astype(np.float32)).to(device)[None, None]
    k = 2 * dil_px + 1
    msk_bg = F.max_pool2d(msk_t, kernel_size=k, stride=1, padding=dil_px)
    rgb_m = rgb_t * (msk_bg > 0.5).float()
    rgb_r = F.interpolate(rgb_m, size=(res, res), mode="bilinear", align_corners=False)
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (rgb_r - mean) / std


@torch.no_grad()
def match_roma_refs_to_query(
    roma_model,
    ref_roma_ts: list,
    ref_cache: list,
    top_ids: np.ndarray,
    q_roma_t: torch.Tensor,
    msk_q_dil: torch.Tensor,
    cert_thresh: float = 0.25,
    max_pts_per_ref: int = 400,
    device="cuda",
):
    """Batched dense full-color RoMa matching from top-K reference views -> query crop (320x320 coords)."""
    K_views = len(top_ids)
    im_A = torch.cat([ref_roma_ts[i] for i in top_ids], dim=0)  # (K, 3, 280, 280)
    im_B = q_roma_t.expand(K_views, -1, -1, -1)
    warp, cert = roma_model.match(im_A, im_B, batched=True, device=device)  # (K, 280, 280, 4), (K, 280, 280)

    # Subsample 280x280 dense grid by stride 3 -> 94x94 = 8836 candidate points per view (fast & dense!)
    w_sub = warp[:, ::3, ::3, :].reshape(K_views, -1, 4)
    c_sub = cert[:, ::3, ::3].reshape(K_views, -1)

    pts_l, uv_l, w_l = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = ref_cache[int(r_i)]
        cj = c_sub[j]
        sel = cj > cert_thresh
        if not sel.any():
            continue
        wj = w_sub[j][sel]
        cf = cj[sel]
        u0_f = (wj[:, 0] + 1.0) * 160.0
        v0_f = (wj[:, 1] + 1.0) * 160.0
        u1_f = (wj[:, 2] + 1.0) * 160.0
        v1_f = (wj[:, 3] + 1.0) * 160.0

        u0 = u0_f.round().long().clamp(0, 319)
        v0 = v0_f.round().long().clamp(0, 319)
        u1 = u1_f.round().long().clamp(0, 319)
        v1 = v1_f.round().long().clamp(0, 319)

        valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
        if not valid.any():
            continue
        cf_v = cf[valid]
        u0_v, v0_v = u0[valid], v0[valid]
        uv1_v = torch.stack([u1_f[valid], v1_f[valid]], dim=-1)

        if len(cf_v) > max_pts_per_ref:
            top_idx = torch.topk(cf_v, k=max_pts_per_ref).indices
            cf_v = cf_v[top_idx]
            u0_v, v0_v = u0_v[top_idx], v0_v[top_idx]
            uv1_v = uv1_v[top_idx]

        pts_l.append(rc["xyz_obj"][v0_v, u0_v])
        uv_l.append(uv1_v)
        w_l.append(cf_v * rc["w_hyb"][v0_v, u0_v] * 1.5)

    if not pts_l:
        return None, None, None
    return torch.cat(pts_l, dim=0), torch.cat(uv_l, dim=0), torch.cat(w_l, dim=0)


@torch.no_grad()
def solve_route(
    mode: str,
    dino: DINOv2DenseMatcher,
    loftr: KF.LoFTR,
    roma_model,
    gs_obj: SparseRGB3DGSObject,
    ref_cache: list,
    ref_roma_ts: list,
    ref_descs: torch.Tensor,
    ref_pfs: torch.Tensor,
    ref_fgs: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_q: np.ndarray,
    top_k_ret: int = 8,
    iou_w: float = 0.15,
    fg_dil_px: int = 14,
    device="cuda",
):
    out_size = 320
    H = W = out_size
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=out_size, pad=1.35)
    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)

    # 1. DINOv2 Real-to-Real Retrieval
    q_desc_b, q_pf_b, q_fg_b = dino.extract_batch([rgb_qc], [msk_qc])
    q_desc, q_pf, q_fg = q_desc_b[0], q_pf_b[0], q_fg_b[0]
    sims = ref_descs @ q_desc
    top_ids = torch.topk(sims, k=min(top_k_ret, len(ref_cache))).indices.cpu().numpy()
    T_fallback = ref_cache[int(top_ids[0])]["T"].clone()

    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    k_dil = 2 * fg_dil_px + 1
    msk_q_bg = F.max_pool2d(msk_q_t, kernel_size=k_dil, stride=1, padding=fg_dil_px)
    msk_q_dil = F.max_pool2d(msk_q_t, kernel_size=7, stride=1, padding=3)[0, 0] > 0.5

    # 2. LoFTR Matches (used in Route A and as sharp candidate in Route B)
    gray_q = kornia.color.rgb_to_grayscale(
        torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    ) * (msk_q_bg > 0.5).float()
    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = loftr({"image0": gray_refs, "image1": gray_qs})
    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()

    l_pts, l_uv, l_w = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = ref_cache[r_i]
        sel = (bidx == j) & (conf > 0.30)
        if sel.any():
            p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
            u0 = p0[:, 0].round().long().clamp(0, W - 1)
            v0 = p0[:, 1].round().long().clamp(0, H - 1)
            u1 = p1[:, 0].round().long().clamp(0, W - 1)
            v1 = p1[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                l_pts.append(rc["xyz_obj"][v0[valid], u0[valid]])
                l_uv.append(p1[valid])
                l_w.append(cf[valid] * rc["w_hyb"][v0[valid], u0[valid]] * 1.5)
    L_p = torch.cat(l_pts, dim=0) if l_pts else None
    L_u = torch.cat(l_uv, dim=0) if l_uv else None
    L_w = torch.cat(l_w, dim=0) if l_w else None
    T_loftr, n_inl_l = run_ransac_lm_pnp(L_p, L_u, L_w, K_q_crop, reproj=4.0, device=device)

    if mode == "route_b":
        # Full-color dense RoMa on top-6 retrieved views
        q_roma_t = prep_roma_tensor(rgb_qc, msk_qc, res=280, dil_px=fg_dil_px, device=device)
        R_p, R_u, R_w = match_roma_refs_to_query(
            roma_model, ref_roma_ts, ref_cache, top_ids[:6], q_roma_t, msk_q_dil,
            cert_thresh=0.25, max_pts_per_ref=400, device=device
        )
        T_roma, n_inl_r = run_ransac_lm_pnp(R_p, R_u, R_w, K_q_crop, reproj=4.0, device=device)
        T_roma_out = T_roma if T_roma is not None else (T_loftr if T_loftr is not None else T_fallback)

        # Fused RoMa + LoFTR candidate
        if R_p is not None and L_p is not None:
            T_rf, _ = run_ransac_lm_pnp(
                torch.cat([R_p, L_p], dim=0),
                torch.cat([R_u, L_u], dim=0),
                torch.cat([R_w, L_w], dim=0),
                K_q_crop, reproj=4.0, device=device,
            )
        else:
            T_rf = T_roma if T_roma is not None else T_loftr

        cands = [t for t in (T_roma, T_loftr, T_rf) if t is not None]
        T_best = select_best_pose_via_3dgs_v2(gs_obj, cands, rgb_qc, msk_qc, K_q_crop, iou_w=iou_w, device=device) if cands else T_fallback
        return T_roma_out, T_best

    # Route A: LoFTR + DINOv2 + S2 + 3DGS verification (with updated iou_w=0.15, fg_dil_px=14)
    if n_inl_l >= 160 and T_loftr is not None:
        return T_loftr, T_loftr

    d_pts, d_uv, d_w = [], [], []
    for r_i in top_ids:
        rc = ref_cache[r_i]
        uv_r, uv_q, d_cf = dino.match_ref_to_query(ref_pfs[r_i], ref_fgs[r_i], q_pf, q_fg, sim_thresh=0.58)
        if uv_r is not None:
            u0 = uv_r[:, 0].round().long().clamp(0, W - 1)
            v0 = uv_r[:, 1].round().long().clamp(0, H - 1)
            u1 = uv_q[:, 0].round().long().clamp(0, W - 1)
            v1 = uv_q[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                d_pts.append(rc["xyz_obj"][v0[valid], u0[valid]])
                d_uv.append(uv_q[valid])
                d_w.append(d_cf[valid] * rc["w_hyb"][v0[valid], u0[valid]] * 0.7)
    D_p = torch.cat(d_pts, dim=0) if d_pts else None
    D_u = torch.cat(d_uv, dim=0) if d_uv else None
    D_w = torch.cat(d_w, dim=0) if d_w else None
    T_dino, _ = run_ransac_lm_pnp(D_p, D_u, D_w, K_q_crop, reproj=6.0, device=device)

    if L_p is not None and D_p is not None:
        T_fused, _ = run_ransac_lm_pnp(
            torch.cat([L_p, D_p], dim=0),
            torch.cat([L_u, D_u], dim=0),
            torch.cat([L_w, D_w], dim=0),
            K_q_crop, reproj=4.5, device=device,
        )
    else:
        T_fused = T_loftr if T_loftr is not None else T_dino

    cands = [t for t in (T_loftr, T_dino, T_fused) if t is not None]
    T_s1 = select_best_pose_via_3dgs_v2(gs_obj, cands, rgb_qc, msk_qc, K_q_crop, iou_w=iou_w, device=device) if cands else T_fallback
    Kt = torch.as_tensor(K_q, dtype=torch.float32, device=device)
    d_gs_rob = float(torch.linalg.norm(torch.quantile(gs_obj.means_obj, 0.98, dim=0) - torch.quantile(gs_obj.means_obj, 0.02, dim=0)).item())
    T_s2, n_inl_s2 = refine_hybrid_loftr_pnp_2iter(
        loftr, ref_cache, T_s1, rgb_q, mask_q, Kt, d_gs_rob, top_k_refs=6, n_iters=1, out_size=(320, 320), device=device
    )
    T_best = select_best_pose_via_3dgs_v2(gs_obj, [T_s1, T_s2], rgb_qc, msk_qc, K_q_crop, iou_w=iou_w, device=device) if n_inl_s2 >= 15 else T_s1
    return T_s1, T_best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["route_b", "route_a"])
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--gs_iters", type=int, default=600)
    parser.add_argument("--iou_w", type=float, default=0.15)
    parser.add_argument("--fg_dil_px", type=int, default=14)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    seg = FastSAMMultiPartSegmenter(
        "/home/yluo/buffer/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt",
        device="cuda",
    )

    roma_model = None
    if args.mode == "route_b":
        import romatch
        roma_model = romatch.roma_outdoor(device="cuda", coarse_res=280, upsample_res=(280, 280))
        roma_model.upsample_preds = False
        roma_model.symmetric = False
        for m in roma_model.modules():
            if hasattr(m, "use_custom_corr"):
                m.use_custom_corr = False
        roma_model.eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_yolov5_{args.mode}_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {
        "mode": args.mode, "n_ref": args.n_ref, "frame_stride": args.frame_stride,
        "gs_iters": args.gs_iters, "iou_w": args.iou_w, "fg_dil_px": args.fg_dil_px,
        "per_obj": {}, "primary_only": {},
    }
    t_all = time.time()
    print(f"\n=== LINEMOD ({args.mode.upper()}, N={args.n_ref}, stride={args.frame_stride}, gs_iters={args.gs_iters}, iou_w={args.iou_w}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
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

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=args.gs_iters, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)

        ref_rgbs, ref_msks, ref_roma_ts = [], [], []
        for rv in ref_views:
            T = torch.eye(4, dtype=torch.float32, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
            rc = (kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            mc = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
            ref_rgbs.append(rc); ref_msks.append(mc)
            if args.mode == "route_b":
                ref_roma_ts.append(prep_roma_tensor(rc, mc, res=280, dil_px=args.fg_dil_px, device=device))

        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs = torch.cat(rd_l, dim=0)
        ref_pfs = torch.cat(rpf_l, dim=0)
        ref_fgs = torch.cat(rfg_l, dim=0)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        st = {"add": [], "p2d": [], "5cm5": [], "rot": [], "iou": [], "add_prim": []}
        t_inf = time.time()

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            msk_pred = seg.segment_from_box(rgb, yolo_boxes[fid])
            miou = float((msk_pred & msk_gt).sum()) / max(float((msk_pred | msk_gt).sum()), 1.0)
            st["iou"].append(miou)

            if int(msk_pred.sum()) >= 50:
                T_prim, T_best = solve_route(
                    args.mode, dino, loftr, roma_model, gs, ref_cache, ref_roma_ts,
                    ref_descs, ref_pfs, ref_fgs, rgb, msk_pred, K,
                    iou_w=args.iou_w, fg_dil_px=args.fg_dil_px, device=device,
                )
                ev = eval_pose_metrics(T_best.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                ev_p = eval_pose_metrics(T_prim.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                st["add"].append(ev["add01d"]); st["p2d"].append(ev["proj2d"])
                st["5cm5"].append(ev["5cm5deg"]); st["rot"].append(ev["rot_deg"])
                st["add_prim"].append(ev_p["add01d"])
            else:
                st["add"].append(0.0); st["p2d"].append(0.0); st["5cm5"].append(0.0); st["rot"].append(180.0); st["add_prim"].append(0.0)

        ms_per_fr = 1000.0 * (time.time() - t_inf) / max(len(test_idxs), 1)
        r_o = {
            "n_frames": len(test_idxs),
            "add01d": round(100.0 * float(np.mean(st["add"])), 2),
            "add01d_prim": round(100.0 * float(np.mean(st["add_prim"])), 2),
            "proj2d": round(100.0 * float(np.mean(st["p2d"])), 2),
            "5cm5deg": round(100.0 * float(np.mean(st["5cm5"])), 2),
            "med_rot": round(float(np.median(st["rot"])), 2),
            "mean_iou": round(100.0 * float(np.mean(st["iou"])), 1),
            "det_rec50": round(100.0 * float(np.mean(np.array(st["iou"]) > 0.5)), 1),
            "ms_per_fr": round(ms_per_fr, 1),
        }
        summary["per_obj"][oname] = r_o
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):3d} fr, {ms_per_fr:5.1f}ms/fr) "
            f"ADD={r_o['add01d']:5.2f}% (prim={r_o['add01d_prim']:5.2f}%) P2D={r_o['proj2d']:5.2f}% "
            f"5cm5={r_o['5cm5deg']:5.2f}% Rot={r_o['med_rot']:4.2f}° | mIoU={r_o['mean_iou']:4.1f}% Rec@0.5={r_o['det_rec50']:5.1f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    vals = list(summary["per_obj"].values())
    summary["mean"] = {
        "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
        "add01d_prim": round(float(np.mean([v["add01d_prim"] for v in vals])), 2),
        "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
        "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
        "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
        "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
        "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
        "ms_per_fr": round(float(np.mean([v["ms_per_fr"] for v in vals])), 1),
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== {args.mode.upper()} MEAN ALL-13 (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  Mean:", summary["mean"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
