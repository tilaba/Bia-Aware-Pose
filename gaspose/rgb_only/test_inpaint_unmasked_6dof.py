"""
3-minute test of Inpainted-Background Unmasked Compositing on Alpha-Exact 3DGS
for the 3 LINEMOD bottlenecks (01 ape, 09 duck, 12 holepuncher) under official
YOLOv5 + MobileSAMV2 (ZERO GT mask in loss, ZERO training!):
  I_comp(xi) = I_3DGS(xi) + (1 - alpha_3DGS(xi)) * I_bg_inpaint
  L(xi)      = 0.65 * L1(I_comp, I_q_unmasked) + 0.35 * (1 - SSIM(I_comp, I_q_unmasked))
"""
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
    select_fps_ref_indices,
)
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj, solve_route
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_alpha_rgb_6dof_refine import fit_alpha_exact_3dgs
from gaspose.rgb_only.test_route1_hifi_3dgs import (
    quat_mul_broadcast,
    rotmat_to_quat,
    so3_exp,
)

SSIM_FN = SSIM(data_range=1.0, size_average=True, channel=3)


def refine_6dof_inpaint_unmasked(
    gs: SparseRGB3DGSObject,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    msk_q: np.ndarray,
    K_q: np.ndarray,
    alpha_w: float = 0.0,
    n_steps: int = 60,
    size: int = 192,
):
    """
    Mask-Free (Unmasked Real RGB) 6-DoF Differentiable 3DGS Refinement via Inpainted Background Compositing:
      I_comp = I_3DGS + (1 - alpha_3DGS) * I_bg_inpaint
    Compares directly against the 100% UNMASKED real query image rgb_c!
    """
    device = gs.device
    rgb_c, msk_c, M_c = crop_bbox_square(rgb_q, msk_q, out_size=size, pad=1.35)
    K_c = M_c @ K_q

    # Inpaint real background behind dilated mask (0.8 ms on 192x192!)
    msk_u8 = (msk_c.astype(np.uint8) * 255)
    msk_dil = cv2.dilate(msk_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    bg_inp = cv2.inpaint(rgb_c, msk_dil, 5, cv2.INPAINT_TELEA)

    target_unmasked = torch.from_numpy(rgb_c.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    bg_t = torch.from_numpy(bg_inp.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
    msk_t = torch.from_numpy(msk_c.astype(np.float32)).to(device)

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
        alpha_r = a_r[0].clamp(0.0, 1.0)
        rgb_comp = (rgb_r + (1.0 - alpha_r.unsqueeze(0)) * bg_t).clamp(0.0, 1.0)

        l_rgb = (rgb_comp - target_unmasked).abs().mean()
        l_ssim = 1.0 - SSIM_FN(rgb_comp.unsqueeze(0), target_unmasked.unsqueeze(0))
        loss = 0.65 * l_rgb + 0.35 * l_ssim
        if alpha_w > 0.0:
            loss = loss + alpha_w * (alpha_r - msk_t).abs().mean()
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

    print("=== INPAINTED-BG UNMASKED COMPOSITING 6-DoF REFINE (N=64, YOLOv5+MobileSAMV2, stride=10) ===", flush=True)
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

        a_pnp, a_inp0, a_inp15 = [], [], []
        dz_pnp, dz_inp0, dz_inp15 = [], [], []
        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{fid:06d}.png"), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fks[idx]]["cam_K"], np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            _, T_pnp = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, iou_w=0.25, fg_dil_px=12, device=device)
            T_0 = refine_6dof_inpaint_unmasked(gs, T_pnp, rgb, m_sam, K, alpha_w=0.0, n_steps=60, size=192)
            T_15 = refine_6dof_inpaint_unmasked(gs, T_pnp, rgb, m_sam, K, alpha_w=0.15, n_steps=60, size=192)

            ev0 = eval_pose_metrics(T_pnp.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev1 = eval_pose_metrics(T_0.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev2 = eval_pose_metrics(T_15.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            a_pnp.append(ev0["add01d"]); a_inp0.append(ev1["add01d"]); a_inp15.append(ev2["add01d"])
            dz_pnp.append((T_pnp[2, 3].item() - t_all[idx][2]) * 1000.0)
            dz_inp0.append((T_0[2, 3].item() - t_all[idx][2]) * 1000.0)
            dz_inp15.append((T_15[2, 3].item() - t_all[idx][2]) * 1000.0)

        print(
            f"[{oid:02d} {oname:11s}] fit={t_fit:4.1f}s | PnP={100*np.mean(a_pnp):5.2f}% (dz={np.mean(dz_pnp):+5.1f}±{np.std(dz_pnp):4.1f}) -> "
            f"+Inpaint(a=0.0)={100*np.mean(a_inp0):5.2f}% (dz={np.mean(dz_inp0):+5.1f}±{np.std(dz_inp0):4.1f}) | "
            f"+Inpaint(a=0.15)={100*np.mean(a_inp15):5.2f}% (dz={np.mean(dz_inp15):+5.1f}±{np.std(dz_inp15):4.1f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
