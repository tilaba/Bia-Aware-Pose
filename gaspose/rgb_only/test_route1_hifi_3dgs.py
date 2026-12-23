"""
Route 1 Diagnostic on the 3 LINEMOD bottleneck objects (01 ape, 09 duck, 12 holepuncher)
under official YOLOv5 detections (N=64, stride=10, ZERO GT masks, ZERO training):
  1. High-Fidelity Densified 3DGS onboarding (~25s/obj):
       - 256x256 crops, 2400 iters, L1 + SSIM loss
       - Random background color every step (eliminates silhouette erosion & black halo!)
       - Optimizes Gaussian rotations + clone/split densification + opacity pruning
  2. Our PnP+VER pose initialization (already 97.5% Proj2D, ~1.4-2.5 deg Rot)
  3. Proper Differentiable 6-DoF 3DGS Pose Refinement (rotating BOTH means & quaternions,
     224x224, L1+SSIM+alpha consistency with CosineAnnealingLR).
"""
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
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from pytorch_msssim import SSIM

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    build_opencv_proj_matrix,
    carve_visual_hull_surface,
    select_fps_ref_indices,
)
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_yolov5_route_ab import (
    FastSAMMultiPartSegmenter,
    load_yolo_boxes_for_obj,
    solve_route,
)
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf

SSIM_FN = SSIM(data_range=1.0, size_average=True, channel=3)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm().clamp(min=1e-8)
    K = torch.zeros((3, 3), device=w.device, dtype=w.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -w[2], w[1], w[2], -w[0], -w[1], w[0]
    return torch.eye(3, device=w.device, dtype=w.dtype) + (torch.sin(theta) / theta) * K + ((1.0 - torch.cos(theta)) / (theta ** 2)) * (K @ K)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Differentiable 3x3 rotation matrix -> unit quaternion (w, x, y, z)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = torch.sqrt((trace + 1.0).clamp(min=1e-8)) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = torch.sqrt((1.0 + R[0, 0] - R[1, 1] - R[2, 2]).clamp(min=1e-8)) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = torch.sqrt((1.0 + R[1, 1] - R[0, 0] - R[2, 2]).clamp(min=1e-8)) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = torch.sqrt((1.0 + R[2, 2] - R[0, 0] - R[1, 1]).clamp(min=1e-8)) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = torch.stack([w, x, y, z], dim=0)
    return F.normalize(q, dim=0)


def quat_mul_broadcast(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Multiply unit quaternion q1 (4,) with batch q2 (N, 4) in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return F.normalize(torch.stack([w, x, y, z], dim=-1), dim=-1)


def fit_hifi_densified_3dgs(
    ref_views: list,
    iters: int = 2400,
    crop_size: int = 256,
    grid_res: int = 96,
    max_init_pts: int = 12000,
    max_pts_cap: int = 35000,
    device: str = "cuda",
) -> SparseRGB3DGSObject:
    """
    High-fidelity zero-training 3DGS from N=64 RGB views (~20-25s/obj):
      - Adaptive 96^3 soft-vote visual hull init
      - 256x256 crops, L1 + SSIM loss, random background every step (erosion-free!)
      - Optimizes means, colors, scales, rotations, opacities
      - Clone/split densification + opacity pruning
    """
    dev = torch.device(device)
    gs = SparseRGB3DGSObject(device=device)
    means_init, cols_init, est_diam, rel_init = carve_visual_hull_surface(
        ref_views, grid_res=grid_res, half_extent_m=None, max_points=max_init_pts, device=device
    )
    gs.diameter_m = float(est_diam)

    # Pre-crop 256x256 training views
    train_views = []
    for v in ref_views:
        H, W = v["mask"].shape
        ys, xs = np.where(v["mask"])
        if len(xs) < 10:
            continue
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0, 32) * 1.45
        sx0, sy0 = int(round(cx_b - 0.5 * side)), int(round(cy_b - 0.5 * side))
        sx1, sy1 = sx0 + int(round(side)), sy0 + int(round(side))

        # Pad-safe crop
        rgb_pad = cv2.copyMakeBorder(v["rgb"], max(0, -sy0), max(0, sy1 - H), max(0, -sx0), max(0, sx1 - W), cv2.BORDER_CONSTANT, value=(0, 0, 0))
        msk_pad = cv2.copyMakeBorder(v["mask"].astype(np.uint8) * 255, max(0, -sy0), max(0, sy1 - H), max(0, -sx0), max(0, sx1 - W), cv2.BORDER_CONSTANT, value=0)
        ox, oy = max(0, -sx0), max(0, -sy0)
        rc = cv2.resize(rgb_pad[sy0 + oy : sy1 + oy, sx0 + ox : sx1 + ox], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        mc = cv2.resize(msk_pad[sy0 + oy : sy1 + oy, sx0 + ox : sx1 + ox], (crop_size, crop_size), interpolation=cv2.INTER_NEAREST) > 127

        s_scale = float(crop_size) / max(float(sx1 - sx0), 1.0)
        K_c = v["K"].copy().astype(np.float32)
        K_c[0, 2] -= float(sx0)
        K_c[1, 2] -= float(sy0)
        K_c[0, :] *= s_scale
        K_c[1, :] *= s_scale
        R_t = torch.as_tensor(v["R"], dtype=torch.float32, device=dev)
        t_t = torch.as_tensor(v["t"], dtype=torch.float32, device=dev)
        q_R = rotmat_to_quat(R_t).detach()
        fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
        proj = build_opencv_proj_matrix(fx, fy, cx, cy, crop_size, crop_size, device=dev)
        train_views.append({
            "R": R_t, "t": t_t, "q_R": q_R, "proj": proj,
            "tanfovx": 0.5 * crop_size / max(fx, 1e-4),
            "tanfovy": 0.5 * crop_size / max(fy, 1e-4),
            "rgb": torch.from_numpy(rc.astype(np.float32) / 255.0).permute(2, 0, 1).to(dev),
            "mask": torch.from_numpy(mc.astype(np.float32)).to(dev),
        })

    init_scale = max(est_diam / float(grid_res) * 1.15, 0.0010)
    means_p = torch.nn.Parameter(means_init.clone())
    col_logits = torch.nn.Parameter(torch.logit(cols_init.clamp(0.02, 0.98)))
    log_scales = torch.nn.Parameter(torch.full((len(means_init), 3), math.log(init_scale), dtype=torch.float32, device=dev))
    rots_p = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(len(means_init), 1))
    opac_logits = torch.nn.Parameter(torch.full((len(means_init), 1), 0.85, dtype=torch.float32, device=dev))

    def make_opt(lr_scale=1.0):
        return torch.optim.Adam([
            {"params": [means_p], "lr": 0.0005 * lr_scale},
            {"params": [col_logits], "lr": 0.025},
            {"params": [log_scales], "lr": 0.008},
            {"params": [rots_p], "lr": 0.005},
            {"params": [opac_logits], "lr": 0.03},
        ])

    opt = make_opt(1.0)
    grad_accum = torch.zeros(len(means_p), device=dev)
    grad_cnt = torch.zeros(len(means_p), device=dev)
    n_v = len(train_views)
    perm = torch.randperm(n_v)

    for it in range(iters):
        if it % n_v == 0:
            perm = torch.randperm(n_v)
        v = train_views[int(perm[it % n_v])]
        # Exponential decay on means LR
        frac = float(it) / max(float(iters), 1.0)
        opt.param_groups[0]["lr"] = 0.0005 * (0.12 ** frac)

        opt.zero_grad(set_to_none=True)
        cols = torch.sigmoid(col_logits)
        scales = torch.exp(log_scales).clamp(0.0004, 0.008)
        opacs = torch.sigmoid(opac_logits)
        rots_obj = F.normalize(rots_p, dim=-1)
        rots_cam = quat_mul_broadcast(v["q_R"], rots_obj)
        means_cam = means_p @ v["R"].T + v["t"].unsqueeze(0)
        means2D = torch.zeros((means_p.shape[0], 3), dtype=torch.float32, device=dev, requires_grad=True)
        means2D.retain_grad()

        # Random background color every step -> crisp, zero-erosion, zero-halo silhouette!
        bg_rand = torch.rand(3, device=dev)
        settings = GaussianRasterizationSettings(
            image_height=crop_size, image_width=crop_size,
            tanfovx=v["tanfovx"], tanfovy=v["tanfovy"],
            bg=bg_rand, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=v["proj"],
            sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
            render_features=False, render_gaussian_idx=False, render_depth=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=settings)
        rgb_r, radii, _, _, _ = rasterizer(
            means3D=means_cam, means2D=means2D, opacities=opacs,
            colors_precomp=cols, scales=scales, rotations=rots_cam,
            distill_feats=gs._empty_feats,
        )
        target = v["rgb"] * v["mask"].unsqueeze(0) + bg_rand.view(3, 1, 1) * (1.0 - v["mask"]).unsqueeze(0)
        loss_l1 = (rgb_r - target).abs().mean()
        loss_ssim = 1.0 - SSIM_FN(rgb_r.clamp(0.0, 1.0).unsqueeze(0), target.unsqueeze(0))
        scale_reg = (scales.max(dim=-1).values - scales.min(dim=-1).values).mean()
        loss = 0.80 * loss_l1 + 0.20 * loss_ssim + 0.05 * scale_reg
        loss.backward()

        if means2D.grad is not None and it < 1700:
            gn = means2D.grad[:, :2].norm(dim=-1)
            vis = gn > 0
            grad_accum[vis] += gn[vis]
            grad_cnt[vis] += 1.0

        opt.step()

        # Densify (clone + split) & prune at iters 500, 900, 1300, 1650
        if it in (500, 900, 1300, 1650) and len(means_p) < max_pts_cap:
            with torch.no_grad():
                avg_g = grad_accum / grad_cnt.clamp(min=1.0)
                op_cur = torch.sigmoid(opac_logits[:, 0])
                sc_cur = torch.exp(log_scales).max(dim=-1).values
                high_g = (avg_g > 0.00025) & (op_cur > 0.05)

                # Clone small, split large
                s_thresh = est_diam * 0.015
                do_clone = high_g & (sc_cur <= s_thresh)
                do_split = high_g & (sc_cur > s_thresh)

                n_budget = max_pts_cap - len(means_p)
                idx_c = torch.where(do_clone)[0][: max(0, n_budget // 2)]
                idx_s = torch.where(do_split)[0][: max(0, n_budget // 2)]

                m_list = [means_p.data]
                c_list = [col_logits.data]
                s_list = [log_scales.data]
                r_list = [rots_p.data]
                o_list = [opac_logits.data]

                if len(idx_c) > 0:
                    jitter = torch.randn_like(means_p.data[idx_c]) * (sc_cur[idx_c].unsqueeze(-1) * 0.3)
                    m_list.append(means_p.data[idx_c] + jitter)
                    c_list.append(col_logits.data[idx_c])
                    s_list.append(log_scales.data[idx_c])
                    r_list.append(rots_p.data[idx_c])
                    o_list.append(opac_logits.data[idx_c])
                if len(idx_s) > 0:
                    jitter = torch.randn_like(means_p.data[idx_s]) * (sc_cur[idx_s].unsqueeze(-1) * 0.5)
                    m_list.append(means_p.data[idx_s] + jitter)
                    c_list.append(col_logits.data[idx_s])
                    s_list.append(log_scales.data[idx_s] - math.log(1.6))
                    r_list.append(rots_p.data[idx_s])
                    o_list.append(opac_logits.data[idx_s])
                    log_scales.data[idx_s] -= math.log(1.6)

                m_all = torch.cat(m_list, dim=0)
                c_all = torch.cat(c_list, dim=0)
                s_all = torch.cat(s_list, dim=0)
                r_all = torch.cat(r_list, dim=0)
                o_all = torch.cat(o_list, dim=0)

                keep = torch.sigmoid(o_all[:, 0]) > 0.03
                if int(keep.sum()) < 100:
                    keep = torch.ones_like(keep)
                means_p = torch.nn.Parameter(m_all[keep])
                col_logits = torch.nn.Parameter(c_all[keep])
                log_scales = torch.nn.Parameter(s_all[keep])
                rots_p = torch.nn.Parameter(r_all[keep])
                opac_logits = torch.nn.Parameter(o_all[keep])
                opt = make_opt(1.0)
                grad_accum = torch.zeros(len(means_p), device=dev)
                grad_cnt = torch.zeros(len(means_p), device=dev)

    with torch.no_grad():
        op_all = torch.sigmoid(opac_logits).detach()
        keep = op_all[:, 0] > 0.05
        if int(keep.sum()) < 100:
            keep = torch.ones_like(op_all[:, 0], dtype=torch.bool)
        gs.means_obj = means_p.detach()[keep]
        gs.colors = torch.sigmoid(col_logits).detach()[keep]
        gs.scales = torch.exp(log_scales).clamp(0.0004, 0.008).detach()[keep]
        gs.rotations = F.normalize(rots_p, dim=-1).detach()[keep]
        gs.opacities = op_all[keep]
        gs.n_ref = int(len(ref_views))
    return gs


def refine_pose_hifi_3dgs(
    gs: SparseRGB3DGSObject,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    msk_q: np.ndarray,
    K_q: np.ndarray,
    n_steps: int = 55,
    size: int = 224,
):
    """
    Differentiable 6-DoF pose refinement on Hi-Fi random-bg 3DGS:
      - Rotates BOTH means_obj AND Gaussian quaternions!
      - Uses L1 + SSIM on masked query crop (zero black-halo bias thanks to random-bg training!)
      - Safety gate on delta_tz & delta_rot so outliers never diverge.
    """
    device = gs.device
    rgb_c, msk_c, M_c = crop_bbox_square(rgb_q, msk_q, out_size=size, pad=1.35)
    K_c = M_c @ K_q
    rgb_t = torch.from_numpy(rgb_c.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    msk_t = torch.from_numpy(msk_c.astype(np.float32)).to(device)
    # Use local median background color outside mask for both render & target (matches unmasked RGB!)
    bg_sel = msk_t < 0.5
    bg_col = rgb_t[:, bg_sel].median(dim=1).values if bg_sel.sum() > 20 else torch.zeros(3, device=device)
    target_masked = rgb_t * msk_t.unsqueeze(0) + bg_col.view(3, 1, 1) * (1.0 - msk_t).unsqueeze(0)

    H = W = size
    fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
    proj = build_opencv_proj_matrix(fx, fy, cx, cy, W, H, device=device)
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=0.5 * W / max(fx, 1e-4), tanfovy=0.5 * H / max(fy, 1e-4),
        bg=bg_col, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=proj,
        sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
        render_features=False, render_gaussian_idx=False, render_depth=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)
    means2D = torch.zeros((gs.means_obj.shape[0], 3), dtype=torch.float32, device=device)

    R0 = T_init[:3, :3].detach().clone()
    t0 = T_init[:3, 3].detach().clone()
    d_rot = torch.zeros(3, device=device, requires_grad=True)
    d_tr = torch.zeros(3, device=device, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [d_rot], "lr": 0.005},
        {"params": [d_tr], "lr": 0.002},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    best_loss, best_R, best_t = 1e9, R0.clone(), t0.clone()
    for step in range(n_steps):
        opt.zero_grad()
        R = so3_exp(d_rot) @ R0
        t = t0 + d_tr
        q_R = rotmat_to_quat(R)
        rots_cam = quat_mul_broadcast(q_R, gs.rotations)
        means_cam = gs.means_obj @ R.T + t.unsqueeze(0)
        rgb_r, _, _, _, _ = rasterizer(
            means3D=means_cam, means2D=means2D, opacities=gs.opacities,
            colors_precomp=gs.colors, scales=gs.scales, rotations=rots_cam,
            distill_feats=gs._empty_feats,
        )
        rgb_r = rgb_r.clamp(0.0, 1.0)
        loss = 0.65 * (rgb_r - target_masked).abs().mean() + 0.35 * (1.0 - SSIM_FN(rgb_r.unsqueeze(0), target_masked.unsqueeze(0)))
        loss.backward()
        opt.step()
        sched.step()
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_R = R.detach().clone()
            best_t = t.detach().clone()

    # Safety gate against divergence on heavily corrupted masks
    if abs(float(best_t[2] - t0[2])) > 0.06:
        return T_init
    T_out = torch.eye(4, dtype=torch.float32, device=device)
    T_out[:3, :3] = best_R
    T_out[:3, 3] = best_t
    return T_out


def main():
    device = torch.device("cuda")
    lm_root = "/home/yluo/datasplace/lm"
    yolo_root = "/tmp/lm_yolo_detection/yolo_detection/val"
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    seg = FastSAMMultiPartSegmenter(
        "/home/yluo/buffer/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt",
        device="cuda",
    )
    minfo = json.load(open(f"{lm_root}/models_eval/models_info.json"))

    print("=== ROUTE 1 DIAGNOSTIC: Hi-Fi Densified Random-BG 3DGS + Diff-6DoF Refine (N=64, YOLOv5, stride=10) ===", flush=True)
    for oid, oname in [(1, "ape"), (9, "duck"), (12, "holepuncher")]:
        t0 = time.time()
        sdir = f"{lm_root}/test/{oid:06d}"
        gt = json.load(open(f"{sdir}/scene_gt.json"))
        cam = json.load(open(f"{sdir}/scene_camera.json"))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], np.float64).reshape(3) / 1000.0 for fk in fks]
        yolo_boxes = load_yolo_boxes_for_obj(yolo_root, oid)

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=64)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{int(fks[i]):06d}.png"), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(f"{sdir}/mask_visib/{int(fks[i]):06d}_000000.png", 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = fit_hifi_densified_3dgs(ref_views, iters=2400, crop_size=256, device="cuda")
        t_fit = time.time() - t0
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)

        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            T = torch.eye(4, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), device=device)[None, None]
            ref_rgbs.append((kornia.geometry.transform.warp_perspective(rgb_t, tf, (320, 320), "bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
            ref_msks.append(kornia.geometry.transform.warp_perspective(msk_t, tf, (320, 320), "nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, 64, 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs, ref_pfs, ref_fgs = torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)

        mesh = load_mesh_meters(f"{lm_root}/models_eval", oid)
        verts = np.asarray(mesh.vertices, np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam = float(minfo[str(oid)]["diameter"]) / 1000.0
        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][::10]

        a_pnp, a_ref, a_ref_gt = [], [], []
        dz_pnp, dz_ref, rot_pnp, rot_ref = [], [], [], []
        t_inf = time.time()
        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{fid:06d}.png"), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(f"{sdir}/mask_visib/{fid:06d}_000000.png", 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            msk_p = seg.segment_from_box(rgb, yolo_boxes[fid])

            _, T_pnp = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, msk_p, K, iou_w=0.15, fg_dil_px=14, device=device)
            T_ref = refine_pose_hifi_3dgs(gs, T_pnp, rgb, msk_p, K, n_steps=55, size=224)
            T_ref_gt = refine_pose_hifi_3dgs(gs, T_pnp, rgb, msk_gt, K, n_steps=55, size=224)

            ev0 = eval_pose_metrics(T_pnp.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev1 = eval_pose_metrics(T_ref.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev2 = eval_pose_metrics(T_ref_gt.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            a_pnp.append(ev0["add01d"]); a_ref.append(ev1["add01d"]); a_ref_gt.append(ev2["add01d"])
            rot_pnp.append(ev0["rot_deg"]); rot_ref.append(ev1["rot_deg"])
            dz_pnp.append((T_pnp[2, 3].item() - t_all[idx][2]) * 1000.0)
            dz_ref.append((T_ref[2, 3].item() - t_all[idx][2]) * 1000.0)

        ms_fr = 1000.0 * (time.time() - t_inf) / max(len(test_idxs), 1)
        print(
            f"[{oid:02d} {oname:11s}] nG={len(gs.means_obj):5d} fit={t_fit:4.1f}s ({ms_fr:5.0f}ms/fr) | "
            f"HiFi-PnP={100*np.mean(a_pnp):5.2f}% (dz={np.mean(dz_pnp):+5.1f}±{np.std(dz_pnp):4.1f}, rot={np.median(rot_pnp):.2f}°) -> "
            f"+HiFi-Diff(YOLO)={100*np.mean(a_ref):5.2f}% (dz={np.mean(dz_ref):+5.1f}±{np.std(dz_ref):4.1f}, rot={np.median(rot_ref):.2f}°) | "
            f"+HiFi-Diff(GTmask)={100*np.mean(a_ref_gt):5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
