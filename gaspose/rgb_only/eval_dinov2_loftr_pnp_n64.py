"""
100% Pure-RGB N=64 Pipeline aiming for ~88-90% ADD-0.1d on LINEMOD (ZERO CAD, ZERO Query Depth, ZERO Training!):
  1. Adaptive 96^3 Soft-Vote Visual Hull + Low-Erosion 3DGS (1.4 mm voxels on small objects!)
  2. Multi-View LoFTR Triangulation -> sub-mm 3D surface points + self-supervised 3DGS depth de-biasing
  3. DINOv2 (vit_base_patch14_reg4_dinov2, 336x336 -> 24x24 dense RGB patches) for BOTH:
       (a) Real-to-Real masked viewpoint retrieval (beats ResNet50 on textureless objects!)
       (b) Dense RGB mutual-nearest-neighbor + 3x3 soft-argmax sub-patch 2D-3D matching!
  4. Multi-Hypothesis RANSAC-PnP + Proposition-2 Boundary-Weighted LM-PnP:
       - Candidate A: LoFTR-only (sub-pixel grayscale)
       - Candidate B: DINOv2-only (dense RGB semantic interior for textureless ape/duck/holepuncher!)
       - Candidate C: LoFTR + DINOv2 Fused
     Verified via 3DGS rendered Mask-IoU + Interior Photometric Consistency (eliminates outliers!).
"""
import argparse
import json
import os
import sys
import time

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    select_fps_ref_indices,
    select_uniform_ref_indices,
)
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    refine_hybrid_loftr_pnp_2iter,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_megapose_v4_linemod import refine_v4
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import MegaPoseRefinerNet, format_megapose_normals, megapose_crop_tf
from gaspose.rgb_only.raft_flow_pnp import solve_weighted_lm_pnp
from gaspose.rgb_only.train_gso_pnp_debiaser import PnPSilBiasDebiaserNet, apply_debias_update
from gaspose.rgb_only.train_megapose_v4_joint import MegaPoseSilBiasRefinerV4


class DINOv2DenseMatcher:
    """Frozen DINOv2-ViT-B/14-reg4 for Real-to-Real Retrieval + Dense RGB Sub-Patch Matching."""

    def __init__(self, img_size: int = 336, device: str = "cuda"):
        self.device = torch.device(device)
        self.img_size = img_size
        self.grid_n = img_size // 14  # 24 for 336
        self.model = timm.create_model(
            "vit_base_patch14_reg4_dinov2",
            pretrained=True,
            img_size=img_size,
            dynamic_img_size=True,
        ).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        # Patch center coordinates in [0, 320) crop space (we match on 320x320 crop resized to 336x336)
        coords_1d = (torch.arange(self.grid_n, dtype=torch.float32, device=self.device) + 0.5) * (320.0 / self.grid_n)
        gy, gx = torch.meshgrid(coords_1d, coords_1d, indexing="ij")
        self.patch_uv = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (576, 2)

    @torch.no_grad()
    def extract_batch(self, rgb_list: list, msk_list: list):
        """Returns (ret_descs (B, D_ret), patch_feats (B, 576, 768) L2-normalized, patch_fg (B, 576) bool)."""
        xs = []
        ms = []
        for rgb_c, msk_c in zip(rgb_list, msk_list):
            rgb_m = (rgb_c.astype(np.float32) / 255.0) * msk_c[..., None].astype(np.float32)
            xs.append(torch.from_numpy(rgb_m).permute(2, 0, 1))
            ms.append(torch.from_numpy(msk_c.astype(np.float32))[None])
        x = torch.stack(xs, dim=0).to(self.device)
        m = torch.stack(ms, dim=0).to(self.device)  # (B, 1, H, W)

        x_in = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x_in = (x_in - self.mean) / self.std
        with torch.amp.autocast("cuda", enabled=True):
            feats = self.model.forward_features(x_in).float()  # (B, 1 + 4 + 576, 768)
        n_prefix = feats.shape[1] - (self.grid_n * self.grid_n)
        patch_f = feats[:, n_prefix:, :]  # (B, 576, 768)
        patch_f = F.normalize(patch_f, dim=-1)

        # Downsample mask to 24x24 patch grid
        m_patch = F.adaptive_avg_pool2d(m, (self.grid_n, self.grid_n)).reshape(len(rgb_list), -1) > 0.35

        # Spatial 4x4 masked descriptor for viewpoint-sensitive real-to-real retrieval!
        pf_2d = (patch_f * m_patch.float().unsqueeze(-1)).transpose(1, 2).reshape(len(rgb_list), -1, self.grid_n, self.grid_n)
        ret_d = F.adaptive_avg_pool2d(pf_2d, (4, 4)).reshape(len(rgb_list), -1)
        ret_d = F.normalize(ret_d, dim=-1)
        return ret_d, patch_f, m_patch

    @torch.no_grad()
    def match_ref_to_query(
        self,
        ref_pf: torch.Tensor,
        ref_fg: torch.Tensor,
        qry_pf: torch.Tensor,
        qry_fg: torch.Tensor,
        sim_thresh: float = 0.58,
    ):
        """
        Mutual-Nearest-Neighbor + 3x3 soft-argmax sub-patch matching from ref -> query.
        Returns (uv_ref (M, 2), uv_qry (M, 2), conf (M,)) in 320x320 crop coordinates!
        """
        G = self.grid_n
        sim = ref_pf @ qry_pf.T  # (576, 576)
        # Mask out background patches
        sim = sim.masked_fill(~ref_fg.unsqueeze(1), -2.0)
        sim = sim.masked_fill(~qry_fg.unsqueeze(0), -2.0)

        best_q_for_r = sim.argmax(dim=1)  # (576,)
        best_r_for_q = sim.argmax(dim=0)  # (576,)
        r_ids = torch.arange(len(ref_pf), device=self.device)
        mutual = (best_r_for_q[best_q_for_r] == r_ids) & ref_fg
        max_sim = sim[r_ids, best_q_for_r]
        keep = mutual & (max_sim > sim_thresh)
        if not keep.any():
            return None, None, None

        r_sel = r_ids[keep]
        q_sel = best_q_for_r[keep]
        conf = max_sim[keep]

        # Vectorized 3x3 soft-argmax refinement in query patch grid for sub-patch precision (bit-exact math)
        uv_r = self.patch_uv[r_sel]
        sim_grid = sim[r_sel].reshape(-1, G, G)  # (K, G, G)
        sim_pad = F.pad(sim_grid.unsqueeze(1), (1, 1, 1, 1), mode="constant", value=-1e9).squeeze(1)  # (K, G+2, G+2)
        qy = q_sel // G
        qx = q_sel % G
        offs = torch.tensor([-1, 0, 1], device=self.device, dtype=torch.long)
        dy, dx = torch.meshgrid(offs, offs, indexing="ij")
        dy = dy.reshape(1, 9)
        dx = dx.reshape(1, 9)
        yy = (qy.unsqueeze(1) + 1 + dy)  # (K, 9) in [0, G+1]
        xx = (qx.unsqueeze(1) + 1 + dx)  # (K, 9)
        k_idx = torch.arange(len(r_sel), device=self.device).unsqueeze(1).expand(-1, 9)
        sub_s = sim_pad[k_idx, yy, xx]  # (K, 9)
        wts = torch.softmax((sub_s - sub_s.max(dim=1, keepdim=True).values) * 18.0, dim=1)  # (K, 9)
        step_px = 320.0 / G
        u_grid = ((qx.unsqueeze(1) + dx).float() + 0.5) * step_px
        v_grid = ((qy.unsqueeze(1) + dy).float() + 0.5) * step_px
        u_sub = (wts * u_grid).sum(dim=1)
        v_sub = (wts * v_grid).sum(dim=1)
        uv_q = torch.stack([u_sub, v_sub], dim=-1)
        return uv_r, uv_q, conf


def run_ransac_lm_pnp(pts3d: torch.Tensor, uvq: torch.Tensor, w: torch.Tensor, K_crop: torch.Tensor, reproj: float = 4.0, device="cuda"):
    if pts3d is None or len(pts3d) < 8:
        return None, 0
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d.cpu().numpy().astype(np.float64),
        uvq.cpu().numpy().astype(np.float64),
        K_crop.cpu().numpy().astype(np.float64),
        None,
        iterationsCount=800,
        reprojectionError=reproj,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return None, 0
    inl = inliers.reshape(-1)
    R_pnp, _ = cv2.Rodrigues(rvec)
    T_pnp = torch.eye(4, dtype=torch.float32, device=device)
    T_pnp[:3, :3] = torch.from_numpy(R_pnp.astype(np.float32)).to(device)
    T_pnp[:3, 3] = torch.from_numpy(tvec.reshape(3).astype(np.float32)).to(device)
    T_ref = solve_weighted_lm_pnp(pts3d[inl], uvq[inl], w[inl], K_crop, T_pnp, n_iters=15, huber_delta=2.0)
    return T_ref, len(inl)


@torch.no_grad()
def select_best_pose_via_3dgs(gs_obj: SparseRGB3DGSObject, cand_poses: list, rgb_qc: np.ndarray, msk_qc: np.ndarray, K_crop: torch.Tensor, device="cuda"):
    """Verify candidate PnP poses via 3DGS rendered Mask-IoU + Interior Photometric Consistency (1 batched render <2ms!)."""
    if len(cand_poses) == 1:
        return cand_poses[0]
    P = torch.stack(cand_poses, dim=0)  # (C, 4, 4)
    K_b = K_crop.unsqueeze(0).expand(len(cand_poses), -1, -1)
    # Render at 160x160 for ultra-fast verification
    K_half = K_b.clone()
    K_half[:, 0, :] *= 0.5
    K_half[:, 1, :] *= 0.5
    ren = gs_obj.render_batch(P, K_half, out_size=(160, 160), return_normals=False)
    r_rgb = ren["rgb"] / 255.0  # (C, 3, 160, 160)
    r_msk = ren["mask"][:, 0].float()  # (C, 160, 160)

    q_rgb = cv2.resize(rgb_qc, (160, 160), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    q_msk = (cv2.resize(msk_qc.astype(np.uint8), (160, 160), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    q_rgb_t = torch.from_numpy(q_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    q_msk_t = torch.from_numpy(q_msk).unsqueeze(0).to(device)

    inter = (r_msk * q_msk_t).sum(dim=(1, 2))
    union = ((r_msk + q_msk_t) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
    iou = inter / union
    # Photometric L1 inside intersection (erosion-invariant!) + softer IoU weight
    l1_int = ((r_rgb - q_rgb_t).abs().mean(dim=1) * (r_msk * q_msk_t)).sum(dim=(1, 2)) / inter.clamp(min=1.0)
    score = 0.40 * iou + 1.00 * (1.0 - l1_int)
    return cand_poses[int(score.argmax().item())]


@torch.no_grad()
def solve_dinov2_loftr_fused(
    dino: DINOv2DenseMatcher,
    matcher: KF.LoFTR,
    gs_obj: SparseRGB3DGSObject,
    ref_cache: list,
    ref_descs: torch.Tensor,
    ref_pfs: torch.Tensor,
    ref_fgs: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_q: np.ndarray,
    top_k_ret: int = 8,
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

    # 2. LoFTR Sub-Pixel Matches (foreground-focused: mask out cluttered desk background beyond 10px dilation!)
    gray_q = kornia.color.rgb_to_grayscale(
        torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    msk_q_bg = F.max_pool2d(msk_q_t, kernel_size=21, stride=1, padding=10)
    gray_q = gray_q * (msk_q_bg > 0.5).float()
    msk_q_dil = F.max_pool2d(msk_q_t, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5

    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_qs})

    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()

    l_pts, l_uv, l_w = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = ref_cache[r_i]
        # LoFTR matches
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
    T_fallback = ref_cache[int(top_ids[0])]["T"].clone()
    T_loftr_out = T_loftr if T_loftr is not None else T_fallback

    # Inlier-Gated Multi-Hypothesis Verification:
    # Very high sub-pixel LoFTR inlier count (>= 160) -> trust pure sub-pixel LoFTR PnP directly!
    # Otherwise (< 160, e.g. cat/duck/holepuncher/glue/ape) -> compute DINOv2 + Fused + S2 + 3DGS verification!
    if n_inl_l >= 160 and T_loftr is not None:
        T_fused_out = T_loftr_out
        T_best = T_loftr
    else:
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
        T_dino, n_inl_d = run_ransac_lm_pnp(D_p, D_u, D_w, K_q_crop, reproj=6.0, device=device)

        if L_p is not None and D_p is not None:
            F_p = torch.cat([L_p, D_p], dim=0)
            F_u = torch.cat([L_u, D_u], dim=0)
            F_w = torch.cat([L_w, D_w], dim=0)
            T_fused, n_inl_f = run_ransac_lm_pnp(F_p, F_u, F_w, K_q_crop, reproj=4.5, device=device)
        else:
            T_fused, n_inl_f = (T_loftr, n_inl_l) if T_loftr is not None else (T_dino, n_inl_d)
        T_fused_out = T_fused if T_fused is not None else T_loftr_out

        cands = [t for t in (T_loftr, T_dino, T_fused) if t is not None]
        T_s1 = select_best_pose_via_3dgs(gs_obj, cands, rgb_qc, msk_qc, K_q_crop, device=device) if cands else T_fallback
        Kt = torch.as_tensor(K_q, dtype=torch.float32, device=device)
        d_gs_rob = float(torch.linalg.norm(torch.quantile(gs_obj.means_obj, 0.98, dim=0) - torch.quantile(gs_obj.means_obj, 0.02, dim=0)).item())
        T_s2, n_inl_s2 = refine_hybrid_loftr_pnp_2iter(
            matcher, ref_cache, T_s1, rgb_q, mask_q, Kt, d_gs_rob, top_k_refs=6, n_iters=1, out_size=(320, 320), device=device
        )
        T_best = select_best_pose_via_3dgs(gs_obj, [T_s1, T_s2], rgb_qc, msk_qc, K_q_crop, device=device) if n_inl_s2 >= 15 else T_s1
    return T_loftr_out, T_fused_out, T_best, n_inl_l


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--obj_ids", type=str, default="")
    parser.add_argument("--use_fps", action="store_true")
    parser.add_argument("--bg_weight", type=float, default=0.15)
    parser.add_argument("--gs_iters", type=int, default=400)
    parser.add_argument("--debiaser_ckpt", type=str, default="")
    parser.add_argument("--sil4_ckpt", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    sil4_m = None
    if args.sil4_ckpt and os.path.exists(args.sil4_ckpt):
        sil4_m = MegaPoseSilBiasRefinerV4(MegaPoseRefinerNet().to(device)).to(device)
        sil4_m.load_state_dict(torch.load(args.sil4_ckpt, map_location=device, weights_only=False)["refiner"], strict=True)
        sil4_m.eval()

    debiaser = None
    if args.debiaser_ckpt and os.path.exists(args.debiaser_ckpt):
        debiaser = PnPSilBiasDebiaserNet().to(device)
        debiaser.load_state_dict(torch.load(args.debiaser_ckpt, map_location=device, weights_only=False)["model"], strict=True)
        debiaser.eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    methods = ["dino_ret_loftr", "dino_loftr_fused", "multi_hyp_3dgs_verif"]
    if sil4_m is not None:
        methods.append("verif_plus_sil4_lowinl")
    if debiaser is not None:
        methods.append("verif_plus_debiaser")
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in methods}}
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()] if args.obj_ids.strip() else list(LINEMOD_OBJECTS.keys())

    print(
        f"\n================ DINOv2 + LoFTR FUSED MULTI-HYPOTHESIS PNP (N_ref={args.n_ref}, stride={args.frame_stride}) ================",
        flush=True,
    )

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

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=args.n_ref) if args.use_fps else select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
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
        gs.fit_from_rgb_views(ref_views, iters=args.gs_iters, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=args.bg_weight, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        ref_cache, z_scale = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

        # Precompute DINOv2 descriptors & dense 24x24 RGB patch features for all N reference views (in chunks of 16)
        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            # IMPORTANT: align DINOv2 ref crops with ref_cache's EXACT megapose_crop_tf(320x320) so patch_uv maps 1:1 to ref_cache['xyz_obj']!
            T = torch.eye(4, dtype=torch.float32, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
            rc = (kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            mc = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
            ref_rgbs.append(rc)
            ref_msks.append(mc)

        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs = torch.cat(rd_l, dim=0)
        ref_pfs = torch.cat(rpf_l, dim=0)
        ref_fgs = torch.cat(rfg_l, dim=0)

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

            T_l, T_f, T_b, n_inl_l = solve_dinov2_loftr_fused(
                dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, top_k_ret=8, device=device
            )
            preds = {
                "dino_ret_loftr": T_l.cpu().numpy(),
                "dino_loftr_fused": T_f.cpu().numpy(),
                "multi_hyp_3dgs_verif": T_b.cpu().numpy(),
            }
            if sil4_m is not None:
                if n_inl_l < 40:
                    p_pol, _ = refine_v4(sil4_m, gs, T_b.unsqueeze(0), rgb, msk, Kt, d_gs_rob, n_iters=2)
                    preds["verif_plus_sil4_lowinl"] = p_pol[0].cpu().numpy()
                else:
                    preds["verif_plus_sil4_lowinl"] = T_b.cpu().numpy()
            if debiaser is not None:
                with torch.no_grad():
                    T_deb = T_b.unsqueeze(0)
                    rgb_qt = torch.as_tensor(rgb, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
                    msk_qt = torch.as_tensor(msk.astype(np.float32), dtype=torch.float32, device=device)[None, None]
                    for _ in range(2):
                        tf_d, Kc_d = megapose_crop_tf(T_deb, Kt, d_gs_rob, out_size=(160, 160), lamb=1.4)
                        q_c = kornia.geometry.transform.warp_perspective(rgb_qt, tf_d, dsize=(160, 160), mode="bilinear", align_corners=False)
                        m_q = (kornia.geometry.transform.warp_perspective(msk_qt, tf_d, dsize=(160, 160), mode="nearest", align_corners=False) > 0.5).float()
                        ren_d = gs.render_batch(T_deb, Kc_d, out_size=(160, 160), return_geo_meta=True, return_normals=True)
                        r_c = (ren_d["rgb"] / 255.0).float()
                        r_n = format_megapose_normals(ren_d["normal_map"], ren_d["mask"]).float()
                        with torch.amp.autocast("cuda", enabled=True):
                            b_r, d_xy, d_om = debiaser(q_c, r_c, r_n, ren_d["mask"].float(), m_q, geo_meta=ren_d["geo_meta"].float())
                        T_deb = apply_debias_update(T_deb, b_r.float(), d_xy.float(), d_om.float())
                    preds["verif_plus_debiaser"] = T_deb[0].cpu().numpy()
            for m in methods:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s)"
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
            tag = {"dino_ret_loftr": "DL", "dino_loftr_fused": "FUS", "multi_hyp_3dgs_verif": "VER", "verif_plus_sil4_lowinl": "S4L", "verif_plus_debiaser": "DEB"}[m]
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}%(r={ro['rot_med_deg']:3.1f}°,dz={ro['rel_z_signed_pct']:+4.1f}%) |"
        print(line, flush=True)

    print("\n================ DINOv2 + LoFTR FUSED SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:22s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% | ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    tag_s = "_fps" if args.use_fps else ""
    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/dinov2_loftr_pnp_lm_n{args.n_ref}_s{args.frame_stride}{tag_s}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved DINOv2+LoFTR results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
