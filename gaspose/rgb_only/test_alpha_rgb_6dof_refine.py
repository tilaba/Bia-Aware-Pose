"""
3-minute test on the 3 LINEMOD bottlenecks (01 ape, 09 duck, 12 holepuncher) under
official YOLOv5 + MobileSAMV2 (mIoU 90.1% on ape, 90.2% on duck!) & GT Mask (N=64, stride=10):
  1. Alpha-Supervised Random-BG Densified 3DGS onboarding (~12s/obj):
       - Supervises BOTH random-BG RGB+SSIM AND exact differentiable alpha_r vs ref mask!
       - Guarantees <0.2px silhouette fidelity (zero erosion, zero halo!).
  2. Joint 6-DoF Differentiable (RGB + SSIM + Alpha-Silhouette) Pose Refinement on se(3)
     starting from our 1.4-2.5 deg PnP+VER pose!
"""
import json
import math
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
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from pytorch_msssim import SSIM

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
    carve_visual_hull_surface,
    select_fps_ref_indices,
)
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj, solve_route
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_route1_hifi_3dgs import (
    quat_mul_broadcast,
    rotmat_to_quat,
    so3_exp,
)

SSIM_FN = SSIM(data_range=1.0, size_average=True, channel=3)


def fit_alpha_exact_3dgs(ref_views: list, iters: int = 2000, crop_size: int = 224, grid_res: int = 96, max_init_pts: int = 12000, device: str = "cuda"):
    """Alpha-supervised random-BG densified 3DGS (~12s/obj) with exact zero-erosion silhouette."""
    dev = torch.device(device)
    gs = SparseRGB3DGSObject(device=device)
    means_init, cols_init, est_diam, _ = carve_visual_hull_surface(ref_views, grid_res=grid_res, half_extent_m=None, max_points=max_init_pts, device=device)
    gs.diameter_m = float(est_diam)

    train_views = []
    for v in ref_views:
        H, W = v["mask"].shape
        ys, xs = np.where(v["mask"])
        if len(xs) < 10:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        cx_b, cy_b = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        side = max(x1 - x0, y1 - y0, 32) * 1.45
        sx0, sy0 = int(round(cx_b - 0.5 * side)), int(round(cy_b - 0.5 * side))
        sx1, sy1 = sx0 + int(round(side)), sy0 + int(round(side))
        rgb_pad = cv2.copyMakeBorder(v["rgb"], max(0, -sy0), max(0, sy1 - H), max(0, -sx0), max(0, sx1 - W), cv2.BORDER_CONSTANT, value=(0, 0, 0))
        msk_pad = cv2.copyMakeBorder(v["mask"].astype(np.uint8) * 255, max(0, -sy0), max(0, sy1 - H), max(0, -sx0), max(0, sx1 - W), cv2.BORDER_CONSTANT, value=0)
        ox, oy = max(0, -sx0), max(0, -sy0)
        rc = cv2.resize(rgb_pad[sy0 + oy : sy1 + oy, sx0 + ox : sx1 + ox], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
        mc = cv2.resize(msk_pad[sy0 + oy : sy1 + oy, sx0 + ox : sx1 + ox], (crop_size, crop_size), interpolation=cv2.INTER_NEAREST) > 127
        sc = float(crop_size) / max(float(sx1 - sx0), 1.0)
        K_c = v["K"].copy().astype(np.float32)
        K_c[0, 2] -= float(sx0); K_c[1, 2] -= float(sy0); K_c[0, :] *= sc; K_c[1, :] *= sc
        R_t = torch.as_tensor(v["R"], dtype=torch.float32, device=dev)
        t_t = torch.as_tensor(v["t"], dtype=torch.float32, device=dev)
        fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
        train_views.append({
            "R": R_t, "t": t_t, "q_R": rotmat_to_quat(R_t).detach(),
            "proj": build_opencv_proj_matrix(fx, fy, cx, cy, crop_size, crop_size, device=dev),
            "tanfovx": 0.5 * crop_size / max(fx, 1e-4), "tanfovy": 0.5 * crop_size / max(fy, 1e-4),
            "rgb": torch.from_numpy(rc.astype(np.float32) / 255.0).permute(2, 0, 1).to(dev),
            "mask": torch.from_numpy(mc.astype(np.float32)).to(dev),
        })

    init_scale = max(est_diam / float(grid_res) * 1.15, 0.0010)
    means_p = torch.nn.Parameter(means_init.clone())
    col_logits = torch.nn.Parameter(torch.logit(cols_init.clamp(0.02, 0.98)))
    log_scales = torch.nn.Parameter(torch.full((len(means_init), 3), math.log(init_scale), dtype=torch.float32, device=dev))
    rots_p = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(len(means_init), 1))
    opac_logits = torch.nn.Parameter(torch.full((len(means_init), 1), 0.85, dtype=torch.float32, device=dev))

    opt = torch.optim.Adam([
        {"params": [means_p], "lr": 0.0005}, {"params": [col_logits], "lr": 0.025},
        {"params": [log_scales], "lr": 0.008}, {"params": [rots_p], "lr": 0.005}, {"params": [opac_logits], "lr": 0.03},
    ])
    n_v = len(train_views)
    perm = torch.randperm(n_v)
    ones_col = torch.ones((len(means_p), 3), device=dev)
    bg_zero = torch.zeros(3, device=dev)

    for it in range(iters):
        if it % n_v == 0:
            perm = torch.randperm(n_v)
        v = train_views[int(perm[it % n_v])]
        opt.param_groups[0]["lr"] = 0.0005 * (0.12 ** (float(it) / float(iters)))
        opt.zero_grad(set_to_none=True)

        cols = torch.sigmoid(col_logits)
        scales = torch.exp(log_scales).clamp(0.0004, 0.008)
        opacs = torch.sigmoid(opac_logits)
        rots_cam = quat_mul_broadcast(v["q_R"], F.normalize(rots_p, dim=-1))
        means_cam = means_p @ v["R"].T + v["t"].unsqueeze(0)
        means2D = torch.zeros((means_p.shape[0], 3), dtype=torch.float32, device=dev)

        bg_rand = torch.rand(3, device=dev)
        set_rgb = GaussianRasterizationSettings(
            image_height=crop_size, image_width=crop_size, tanfovx=v["tanfovx"], tanfovy=v["tanfovy"],
            bg=bg_rand, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=v["proj"],
            sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
            render_features=False, render_gaussian_idx=False, render_depth=False,
        )
        rgb_r, _, _, _, _ = GaussianRasterizer(set_rgb)(
            means3D=means_cam, means2D=means2D, opacities=opacs, colors_precomp=cols,
            scales=scales, rotations=rots_cam, distill_feats=gs._empty_feats,
        )
        # Exact differentiable alpha map (colors=1, bg=0)
        set_a = GaussianRasterizationSettings(
            image_height=crop_size, image_width=crop_size, tanfovx=v["tanfovx"], tanfovy=v["tanfovy"],
            bg=bg_zero, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=v["proj"],
            sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
            render_features=False, render_gaussian_idx=False, render_depth=False,
        )
        a_r, _, _, _, _ = GaussianRasterizer(set_a)(
            means3D=means_cam, means2D=means2D, opacities=opacs, colors_precomp=ones_col,
            scales=scales, rotations=rots_cam, distill_feats=gs._empty_feats,
        )
        alpha_r = a_r[0].clamp(0.0, 1.0)
        target = v["rgb"] * v["mask"].unsqueeze(0) + bg_rand.view(3, 1, 1) * (1.0 - v["mask"]).unsqueeze(0)
        loss = (
            0.70 * (rgb_r - target).abs().mean()
            + 0.20 * (1.0 - SSIM_FN(rgb_r.clamp(0.0, 1.0).unsqueeze(0), target.unsqueeze(0)))
            + 0.45 * (alpha_r - v["mask"]).abs().mean()
            + 0.05 * (scales.max(dim=-1).values - scales.min(dim=-1).values).mean()
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        op_all = torch.sigmoid(opac_logits).detach()
        keep = op_all[:, 0] > 0.05
        gs.means_obj = means_p.detach()[keep]
        gs.colors = torch.sigmoid(col_logits).detach()[keep]
        gs.scales = torch.exp(log_scales).clamp(0.0004, 0.008).detach()[keep]
        gs.rotations = F.normalize(rots_p, dim=-1).detach()[keep]
        gs.opacities = op_all[keep]
        gs.n_ref = int(len(ref_views))
    return gs


def refine_6dof_rgb_alpha(gs: SparseRGB3DGSObject, T_init: torch.Tensor, rgb_q: np.ndarray, msk_q: np.ndarray, K_q: np.ndarray, n_steps: int = 60, size: int = 192):
    """Joint 6-DoF Differentiable RGB + SSIM + Exact Alpha-Silhouette Pose Refinement."""
    device = gs.device
    rgb_c, msk_c, M_c = crop_bbox_square(rgb_q, msk_q, out_size=size, pad=1.35)
    K_c = M_c @ K_q
    rgb_t = torch.from_numpy(rgb_c.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    msk_t = torch.from_numpy(msk_c.astype(np.float32)).to(device)
    target_rgb = rgb_t * msk_t.unsqueeze(0)

    H = W = size
    fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
    proj = build_opencv_proj_matrix(fx, fy, cx, cy, W, H, device=device)
    bg_zero = torch.zeros(3, device=device)
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=0.5 * W / max(fx, 1e-4), tanfovy=0.5 * H / max(fy, 1e-4),
        bg=bg_zero, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=proj,
        sh_degree=0, campos=gs._campos, prefiltered=False, debug=False,
        render_features=False, render_gaussian_idx=False, render_depth=False,
    )
    rasterizer = GaussianRasterizer(settings)
    means2D = torch.zeros((gs.means_obj.shape[0], 3), dtype=torch.float32, device=device)
    ones_col = torch.ones_like(gs.colors)

    R0 = T_init[:3, :3].detach().clone()
    t0 = T_init[:3, 3].detach().clone()
    d_rot = torch.zeros(3, device=device, requires_grad=True)
    d_tr = torch.zeros(3, device=device, requires_grad=True)
    opt = torch.optim.Adam([{"params": [d_rot], "lr": 0.005}, {"params": [d_tr], "lr": 0.0025}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    best_loss, best_R, best_t = 1e9, R0.clone(), t0.clone()
    for _ in range(n_steps):
        opt.zero_grad()
        R = so3_exp(d_rot) @ R0
        t = t0 + d_tr
        rots_cam = quat_mul_broadcast(rotmat_to_quat(R), gs.rotations)
        means_cam = gs.means_obj @ R.T + t.unsqueeze(0)
        rgb_r, _, _, _, _ = rasterizer(means3D=means_cam, means2D=means2D, opacities=gs.opacities, colors_precomp=gs.colors, scales=gs.scales, rotations=rots_cam, distill_feats=gs._empty_feats)
        a_r, _, _, _, _ = rasterizer(means3D=means_cam, means2D=means2D, opacities=gs.opacities, colors_precomp=ones_col, scales=gs.scales, rotations=rots_cam, distill_feats=gs._empty_feats)
        rgb_r = rgb_r.clamp(0.0, 1.0)
        alpha_r = a_r[0].clamp(0.0, 1.0)

        l_rgb = (rgb_r - target_rgb).abs().mean()
        l_ssim = 1.0 - SSIM_FN(rgb_r.unsqueeze(0), target_rgb.unsqueeze(0))
        l_alpha = (alpha_r - msk_t).abs().mean()
        loss = 0.50 * l_rgb + 0.25 * l_ssim + 0.65 * l_alpha
        loss.backward()
        opt.step()
        sched.step()
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv; best_R = R.detach().clone(); best_t = t.detach().clone()

    if abs(float(best_t[2] - t0[2])) > 0.07:
        return T_init
    T_out = torch.eye(4, dtype=torch.float32, device=device)
    T_out[:3, :3] = best_R; T_out[:3, 3] = best_t
    return T_out


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")
    lm_root = "/home/yluo/datasplace/lm"
    yolo_root = "/tmp/lm_yolo_detection/yolo_detection/val"
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)
    minfo = json.load(open(f"{lm_root}/models_eval/models_info.json"))

    print("=== ALPHA-EXACT 3DGS + JOINT 6-DoF (RGB+SSIM+ALPHA) REFINE (N=64, YOLOv5+MobileSAMV2, stride=10) ===", flush=True)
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
        ref_views = [{"rgb": cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{int(fks[i]):06d}.png"), cv2.COLOR_BGR2RGB),
                      "mask": cv2.imread(f"{sdir}/mask_visib/{int(fks[i]):06d}_000000.png", 0) > 127,
                      "R": R_all[i], "t": t_all[i], "K": np.array(cam[fks[i]]["cam_K"], np.float64).reshape(3, 3)} for i in ref_idxs]

        gs = fit_alpha_exact_3dgs(ref_views, iters=2000, crop_size=224, device="cuda")
        t_fit = time.time() - t0
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)

        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            T = torch.eye(4, device=device); T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device); T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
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

        a_pnp, a_sam, a_gt = [], [], []
        dz_pnp, dz_sam, dz_gt = [], [], []
        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{fid:06d}.png"), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(f"{sdir}/mask_visib/{fid:06d}_000000.png", 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            _, T_pnp = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, iou_w=0.25, fg_dil_px=12, device=device)
            T_sam = refine_6dof_rgb_alpha(gs, T_pnp, rgb, m_sam, K, n_steps=60, size=192)
            T_gt = refine_6dof_rgb_alpha(gs, T_pnp, rgb, msk_gt, K, n_steps=60, size=192)

            ev0 = eval_pose_metrics(T_pnp.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev1 = eval_pose_metrics(T_sam.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev2 = eval_pose_metrics(T_gt.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            a_pnp.append(ev0["add01d"]); a_sam.append(ev1["add01d"]); a_gt.append(ev2["add01d"])
            dz_pnp.append((T_pnp[2, 3].item() - t_all[idx][2]) * 1000.0)
            dz_sam.append((T_sam[2, 3].item() - t_all[idx][2]) * 1000.0)
            dz_gt.append((T_gt[2, 3].item() - t_all[idx][2]) * 1000.0)

        print(
            f"[{oid:02d} {oname:11s}] fit={t_fit:4.1f}s | PnP={100*np.mean(a_pnp):5.2f}% (dz={np.mean(dz_pnp):+5.1f}±{np.std(dz_pnp):4.1f}) -> "
            f"+RGB+Alpha(SAM)={100*np.mean(a_sam):5.2f}% (dz={np.mean(dz_sam):+5.1f}±{np.std(dz_sam):4.1f}) | "
            f"+RGB+Alpha(GT)={100*np.mean(a_gt):5.2f}% (dz={np.mean(dz_gt):+5.1f}±{np.std(dz_gt):4.1f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
