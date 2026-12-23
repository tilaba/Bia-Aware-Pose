"""
Quick 60-second test on the 3 hardest LINEMOD objects (01 ape, 09 duck, 12 holepuncher)
at N=64, stride=10: testing differentiable 3DGS photometric+SSIM pose refinement on top of
our zero-training PnP+VER pose T_best!
"""
import json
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
    select_fps_ref_indices,
)
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, solve_dinov2_loftr_fused
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf

SSIM_FN = SSIM(data_range=1.0, size_average=True, channel=3)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    theta = w.norm().clamp(min=1e-8)
    K = torch.zeros((3, 3), device=w.device, dtype=w.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -w[2], w[1], w[2], -w[0], -w[1], w[0]
    return torch.eye(3, device=w.device, dtype=w.dtype) + (torch.sin(theta) / theta) * K + ((1.0 - torch.cos(theta)) / (theta ** 2)) * (K @ K)


def refine_pose_diff_3dgs(gs: SparseRGB3DGSObject, T_init: torch.Tensor, rgb_q: np.ndarray, msk_q: np.ndarray, K_q: np.ndarray, n_steps: int = 40, size: int = 160):
    """Zero-training differentiable 3DGS render-and-compare refinement (photometric L1 + SSIM on masked crop)."""
    device = gs.device
    rgb_c, msk_c, M_c = crop_bbox_square(rgb_q, msk_q, out_size=size, pad=1.35)
    K_c = M_c @ K_q
    target = torch.from_numpy((rgb_c.astype(np.float32) / 255.0) * msk_c[..., None].astype(np.float32)).permute(2, 0, 1).to(device)
    msk_t = torch.from_numpy(msk_c.astype(np.float32)).to(device).unsqueeze(0)

    H = W = size
    fx, fy, cx, cy = float(K_c[0, 0]), float(K_c[1, 1]), float(K_c[0, 2]), float(K_c[1, 2])
    proj = build_opencv_proj_matrix(fx, fy, cx, cy, W, H, device=device)
    settings = GaussianRasterizationSettings(
        image_height=H, image_width=W,
        tanfovx=0.5 * W / max(fx, 1e-4), tanfovy=0.5 * H / max(fy, 1e-4),
        bg=gs._bg, scale_modifier=1.0, viewmatrix=gs._eye4, projmatrix=proj,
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
        {"params": [d_rot], "lr": 0.008},
        {"params": [d_tr], "lr": 0.003},
    ])

    best_loss = 1e9
    best_R, best_t = R0.clone(), t0.clone()
    for step in range(n_steps):
        opt.zero_grad()
        R = so3_exp(d_rot) @ R0
        t = t0 + d_tr
        means_cam = gs.means_obj @ R.T + t.unsqueeze(0)
        rgb_r, _, _, _, _ = rasterizer(
            means3D=means_cam, means2D=means2D, opacities=gs.opacities,
            colors_precomp=gs.colors, scales=gs.scales, rotations=gs.rotations,
            distill_feats=gs._empty_feats,
        )
        rgb_r = rgb_r.clamp(0.0, 1.0)
        loss_l1 = (rgb_r - target).abs().mean()
        loss_ssim = 1.0 - SSIM_FN(rgb_r.unsqueeze(0), target.unsqueeze(0))
        loss = 0.65 * loss_l1 + 0.35 * loss_ssim
        loss.backward()
        opt.step()
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_R = R.detach().clone()
            best_t = t.detach().clone()

    T_out = torch.eye(4, dtype=torch.float32, device=device)
    T_out[:3, :3] = best_R
    T_out[:3, 3] = best_t
    return T_out


def main():
    device = torch.device("cuda")
    lm_root = "/home/yluo/datasplace/lm"
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    models_dir = os.path.join(lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    for oid in (1, 9, 12):
        oname = LINEMOD_OBJECTS[oid]
        t0 = time.time()
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=64)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]
        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=600, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

        ref_rgbs, ref_msks = [], []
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

        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs, ref_pfs, ref_fgs = torch.cat(rd_l, dim=0), torch.cat(rpf_l, dim=0), torch.cat(rfg_l, dim=0)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][::10]
        base_add, ref_add, base_rot, ref_rot = [], [], [], []
        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            _, _, T_b, n_inl = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, device=device)
            ev_b = eval_pose_metrics(T_b.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam_gt, is_sym, device)
            base_add.append(ev_b["add01d"]); base_rot.append(ev_b["rot_deg"])

            T_r = refine_pose_diff_3dgs(gs, T_b, rgb, msk, K, n_steps=45, size=160) if n_inl < 160 else T_b
            ev_r = eval_pose_metrics(T_r.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam_gt, is_sym, device)
            ref_add.append(ev_r["add01d"]); ref_rot.append(ev_r["rot_deg"])

        print(
            f"[{oid:02d} {oname:11s}] Base ADD={100*np.mean(base_add):5.2f}% (Rot {np.median(base_rot):.2f}°) "
            f"-> +Diff3DGS ADD={100*np.mean(ref_add):5.2f}% (Rot {np.median(ref_rot):.2f}°) [{time.time()-t0:.1f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
