"""
Multi-View RGB-Only 3DGS + FoundationPose Pipeline:
  1. Uses 3DGS reconstructed from 4-8 RGB reference views (no CAD, no ref depth).
  2. Generates multi-view 3DGS hypothesis renders (e.g., 42-84 views on SO(3)) for coarse RGB matching
     (appearance + silhouette IoU + color histogram similarity -> top-K coarse hypotheses).
  3. Refines top-K hypotheses with pretrained FoundationPose RefineNet (2023-10-28-18-33-37)
     where rendered A comes from 3DGS (RGB + 3DGS-rendered XYZ!), and query B can be:
       - 'rgb_only': pure RGB query (xyzB = 0)
       - 'pseudo_depth': query RGB + 3DGS-rendered depth proxy on visible mask (tests depth bootstrapping!)
       - 'rgbd_oracle': real sensor depth on query (upper-bound reference)
  4. Scores refined hypotheses using pretrained FoundationPose ScoreNetMultiPair (2024-01-11-20-02-45)
     + 3DGS RGB/silhouette consistency!
"""
import math
import os
from typing import Dict, List, Tuple

import kornia
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from pytorch3d.transforms import so3_exp_map

from gaspose.core.fp_refiner import (
    ConvBNReLU,
    PositionalEmbedding,
    RefineNet,
    ResnetBasicBlock,
    tf_from_pose_box3d,
)
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject


class ScoreNetMultiPair(nn.Module):
    """Exact FoundationPose ScoreNetMultiPair (2024-01-11-20-02-45) without nvdiffrast dependency."""

    def __init__(self, cfg, c_in: int = 6):
        super().__init__()
        self.cfg = cfg
        norm_layer = nn.BatchNorm2d if cfg.get("use_BN", True) else None
        self.encoderA = nn.Sequential(
            ConvBNReLU(C_in=c_in, C_out=64, kernel_size=7, stride=2, norm_layer=norm_layer),
            ConvBNReLU(C_in=64, C_out=128, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
        )
        self.encoderAB = nn.Sequential(
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ConvBNReLU(256, 512, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
        )
        embed_dim = 512
        self.att = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, bias=True, batch_first=True)
        self.att_cross = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=4, bias=True, batch_first=True)
        self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
        self.linear = nn.Linear(embed_dim, 1)

    def forward(self, A: torch.Tensor, B: torch.Tensor, L: int) -> torch.Tensor:
        bs = A.shape[0]
        x = torch.cat([A, B], dim=0)
        x = self.encoderA(x)
        ab = self.encoderAB(torch.cat((x[:bs], x[bs:]), dim=1))
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        ab, _ = self.att(ab, ab, ab)
        feats = ab.mean(dim=1).reshape(bs // L, L, -1)
        feats, _ = self.att_cross(feats, feats, feats)
        return self.linear(feats).reshape(bs // L, L)


def generate_so3_grid(n_views: int = 40, inplane_step_deg: int = 180, full_sphere: bool = True) -> np.ndarray:
    """
    Generate uniformly distributed Fibonacci-sphere SO(3) rotation hypotheses
    (n_views viewpoints x (360 / inplane_step_deg) in-plane rotations).
    Default: N=40 views x 180 deg step = 80 uniform SO(3) poses.
    """
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    rots = []
    for i in range(n_views):
        if full_sphere:
            z = 1.0 - 2.0 * (i + 0.5) / n_views
        else:
            z = 1.0 - 1.15 * (i + 0.5) / n_views
        z = max(min(z, 0.999), -0.999)
        r = math.sqrt(max(1.0 - z * z, 0.0))
        phi = 2.0 * math.pi * i / golden
        cam_dir = np.array([r * math.cos(phi), r * math.sin(phi), z], dtype=np.float64)
        cam_dir /= np.linalg.norm(cam_dir) + 1e-8

        z_axis = -cam_dir
        up = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(up, z_axis)
        x_axis /= np.linalg.norm(x_axis) + 1e-8
        y_axis = np.cross(z_axis, x_axis)
        R_c2o = np.stack([x_axis, y_axis, z_axis], axis=1)
        R_o2c_base = R_c2o.T

        for deg in range(0, 360, inplane_step_deg):
            ang = math.radians(deg)
            c, s = math.cos(ang), math.sin(ang)
            R_in = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            rots.append((R_in @ R_o2c_base).astype(np.float32))
    return np.stack(rots, axis=0)  # (M, 3, 3)


class RGB3DGSFoundationPose:
    def __init__(
        self,
        refiner_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37",
        scorer_dir: str = "/home/yluo/OneViewAll/weights/2024-01-11-20-02-45",
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        # Load FoundationPose RefineNet
        self.ref_cfg = OmegaConf.load(os.path.join(refiner_dir, "config.yml"))
        self.refiner = RefineNet(self.ref_cfg, c_in=int(self.ref_cfg.get("c_in", 6))).to(self.device)
        ckpt_r = torch.load(os.path.join(refiner_dir, "model_best.pth"), map_location=self.device)
        self.refiner.load_state_dict(ckpt_r["model"] if "model" in ckpt_r else ckpt_r, strict=True)
        self.refiner.eval()
        self.rot_normalizer = float(self.ref_cfg["rot_normalizer"])
        self.crop_ratio = float(self.ref_cfg.get("crop_ratio", 1.2))
        self.input_resize = (160, 160)

        # Load FoundationPose ScoreNetMultiPair
        self.scr_cfg = OmegaConf.load(os.path.join(scorer_dir, "config.yml"))
        self.scorer = ScoreNetMultiPair(self.scr_cfg, c_in=int(self.scr_cfg.get("c_in", 6))).to(self.device)
        ckpt_s = torch.load(os.path.join(scorer_dir, "model_best.pth"), map_location=self.device)
        self.scorer.load_state_dict(ckpt_s["model"] if "model" in ckpt_s else ckpt_s, strict=True)
        self.scorer.eval()

        self.rot_grid = generate_so3_grid(n_views=40, inplane_step_deg=180, full_sphere=True)  # 80 Fibonacci SO(3) poses

    def _estimate_monocular_t0(self, mask_q: np.ndarray, K: np.ndarray, d_obj: float) -> np.ndarray:
        """RGB-only monocular translation estimate from query mask bbox + 3DGS diameter."""
        ys, xs = np.nonzero(mask_q > 0)
        if len(xs) == 0:
            return np.array([0.0, 0.0, 0.8], dtype=np.float32)
        u_c = 0.5 * (xs.min() + xs.max())
        v_c = 0.5 * (ys.min() + ys.max())
        w_px = max(float(xs.max() - xs.min()), 8.0)
        h_px = max(float(ys.max() - ys.min()), 8.0)
        # Approximate projected diameter as max(w, h) -> t_z ~= f * d_obj / max(w, h)
        f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
        tz = float(np.clip(f * d_obj / max(w_px, h_px), 0.30, 2.50))
        tx = (u_c - K[0, 2]) * tz / K[0, 0]
        ty = (v_c - K[1, 2]) * tz / K[1, 1]
        return np.array([tx, ty, tz], dtype=np.float32)

    @torch.no_grad()
    def _select_coarse_hypotheses_3dgs(
        self,
        gs_obj: SparseRGB3DGSObject,
        rgb_q: np.ndarray,
        mask_q: np.ndarray,
        K: np.ndarray,
        t0: np.ndarray,
        top_k: int = 12,
        query_xyz: np.ndarray = None,
    ) -> torch.Tensor:
        """
        Render M=252 hypothesis views using 3DGS at 64x64 around t0 and rank against query
        via silhouette IoU + masked RGB L1 (+ depth L1 when query_xyz is available).
        Returns top_k poses (top_k, 4, 4).
        """
        M = len(self.rot_grid)
        d_obj = gs_obj.diameter_m
        poses = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(M, 1, 1)
        poses[:, :3, :3] = torch.from_numpy(self.rot_grid).to(self.device)
        poses[:, :3, 3] = torch.from_numpy(t0).to(self.device).unsqueeze(0)

        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        tf_64 = tf_from_pose_box3d(poses[:1], K_t, d_obj, out_size=(64, 64), crop_ratio=1.2)
        K_64 = torch.bmm(tf_64, K_t.unsqueeze(0)).expand(M, -1, -1)

        ren = gs_obj.render_batch(poses, K_64, out_size=(64, 64))
        rgb_h = ren["rgb"] / 255.0  # (M, 3, 64, 64)
        dep_h = ren["depth"][:, 0]  # (M, 64, 64)
        msk_h = ren["mask"][:, 0].float()  # (M, 64, 64)

        # Warp query RGB & mask to the exact same 64x64 crop
        rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0) / 255.0
        msk_qt = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        rgb_qc = kornia.geometry.transform.warp_perspective(rgb_qt, tf_64, dsize=(64, 64), mode="bilinear", align_corners=False)
        msk_qc = (kornia.geometry.transform.warp_perspective(msk_qt, tf_64, dsize=(64, 64), mode="nearest", align_corners=False) > 0.5).float()[:, 0]

        # 1. Silhouette IoU
        inter = (msk_h * msk_qc).sum(dim=(1, 2))
        union = ((msk_h + msk_qc) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
        iou = inter / union

        # 2. Masked RGB L1 similarity on intersection
        joint_m = (msk_h * msk_qc).unsqueeze(1)  # (M, 1, 64, 64)
        l1_rgb = ((rgb_h - rgb_qc).abs() * joint_m).sum(dim=(1, 2, 3)) / (3.0 * joint_m.sum(dim=(1, 2, 3)).clamp(min=1.0))

        score = iou - 1.2 * l1_rgb

        # 3. Depth L1 geometric consistency when query depth is available
        if query_xyz is not None:
            dep_qt = torch.as_tensor(query_xyz[..., 2], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
            dep_qc = kornia.geometry.transform.warp_perspective(dep_qt, tf_64, dsize=(64, 64), mode="nearest", align_corners=False)[:, 0]
            valid_d = (msk_h > 0.5) & (msk_qc > 0.5) & (dep_h > 0.05) & (dep_qc > 0.05)
            d_l1 = ((dep_h - dep_qc).abs() * valid_d.float()).sum(dim=(1, 2)) / valid_d.float().sum(dim=(1, 2)).clamp(min=1.0)
            score = score - (d_l1 / max(d_obj * 0.25, 0.01))

        top_idx = torch.topk(score, k=min(top_k, M)).indices
        top_poses = poses[top_idx].clone()

        if query_xyz is None:
            # Monocular scale fix only when query depth is absent
            area_q = msk_qc.sum().clamp(min=4.0)
            area_h = msk_h[top_idx].sum(dim=(1, 2)).clamp(min=4.0)
            scale_fix = torch.sqrt(area_h / area_q).clamp(0.7, 1.4)
            top_poses[:, :3, 3] = top_poses[:, :3, 3] * scale_fix.unsqueeze(-1)
        return top_poses

    @torch.no_grad()
    def estimate_pose(
        self,
        gs_obj: SparseRGB3DGSObject,
        rgb_q: np.ndarray,
        mask_q: np.ndarray,
        K: np.ndarray,
        query_xyz: np.ndarray = None,
        mode: str = "rgbd_oracle",  # 'rgb_only' | 'pseudo_depth' | 'rgbd_oracle'
        top_k: int = 80,
        n_iters: int = 5,
        direct_all_grid: bool = True,
    ) -> Dict:
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device)

        # Initial translation: median depth if rgbd_oracle, else monocular RGB-only
        if mode == "rgbd_oracle" and query_xyz is not None:
            valid = (mask_q > 0) & (query_xyz[..., 2] > 0.05)
            if int(valid.sum()) > 10:
                ys, xs = np.nonzero(mask_q > 0)
                u_c, v_c = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
                zc = float(np.median(query_xyz[..., 2][valid]))
                t0 = np.array([(u_c - K[0, 2]) * zc / K[0, 0], (v_c - K[1, 2]) * zc / K[1, 1], zc], dtype=np.float32)
            else:
                t0 = self._estimate_monocular_t0(mask_q, K, d_obj)
        else:
            t0 = self._estimate_monocular_t0(mask_q, K, d_obj)

        # Step 1: Direct all 80 Fibonacci poses into FoundationPose RefineNet (no heuristic pre-filtering!)
        if direct_all_grid:
            M = len(self.rot_grid)
            poses = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(M, 1, 1)
            poses[:, :3, :3] = torch.from_numpy(self.rot_grid).to(self.device)
            poses[:, :3, 3] = torch.from_numpy(t0).to(self.device).unsqueeze(0)
        else:
            poses = self._select_coarse_hypotheses_3dgs(
                gs_obj, rgb_q, mask_q, K, t0, top_k=top_k,
                query_xyz=query_xyz if mode == "rgbd_oracle" else None,
            )
        B = poses.shape[0]

        rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        msk_qt = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)
        if query_xyz is not None:
            xyz_qt = torch.as_tensor(query_xyz, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        else:
            xyz_qt = None

        # Step 2: FoundationPose RefineNet iterations using 3DGS renders!
        for _ in range(n_iters):
            tf_crops = tf_from_pose_box3d(poses, K_t, d_obj, out_size=self.input_resize, crop_ratio=self.crop_ratio)
            K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))
            ren = gs_obj.render_batch(poses, K_eff, out_size=self.input_resize)
            rgbA = ren["rgb"] / 255.0
            xyzA = ren["xyz_map"]

            rgbB = kornia.geometry.transform.warp_perspective(rgb_qt, tf_crops, dsize=self.input_resize, mode="bilinear", align_corners=False) / 255.0
            mskB = kornia.geometry.transform.warp_perspective(msk_qt, tf_crops, dsize=self.input_resize, mode="nearest", align_corners=False) > 0.5

            if mode == "rgbd_oracle" and xyz_qt is not None:
                xyzB = kornia.geometry.transform.warp_perspective(xyz_qt, tf_crops, dsize=self.input_resize, mode="nearest", align_corners=False)
            elif mode == "pseudo_depth":
                # Use 3DGS-rendered depth masked by query silhouette as geometric proxy!
                xyzB = xyzA * mskB.float()
            else:  # 'rgb_only'
                xyzB = torch.zeros_like(xyzA)

            center = poses[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = (xyzA - center) / radius
            xyzA_n = xyzA_n.masked_fill(invA.expand(B, 3, -1, -1) | (xyzA_n.abs() >= 2.0), 0.0)

            if mode == "rgb_only":
                xyzB_n = torch.zeros_like(xyzA_n)
            else:
                invB = xyzB[:, 2:3] < 0.001
                xyzB_n = (xyzB - center) / radius
                xyzB_n = xyzB_n.masked_fill(invB.expand(B, 3, -1, -1) | (xyzB_n.abs() >= 2.0), 0.0)

            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
            B_in = torch.cat([rgbB, xyzB_n], dim=1).float()
            with torch.amp.autocast("cuda", enabled=True):
                out = self.refiner(A_in, B_in)

            trans_delta = out["trans"].float() * radius
            rot_aa = torch.tanh(out["rot"].float()) * self.rot_normalizer
            rot_mat_delta = so3_exp_map(rot_aa).permute(0, 2, 1)
            poses[:, :3, 3] = poses[:, :3, 3] + trans_delta
            poses[:, :3, :3] = torch.bmm(rot_mat_delta, poses[:, :3, :3])

        # Step 3: Score refined hypotheses with FoundationPose ScoreNetMultiPair + 3DGS RGB/mask IoU
        tf_crops = tf_from_pose_box3d(poses, K_t, d_obj, out_size=self.input_resize, crop_ratio=1.1)
        K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))
        ren = gs_obj.render_batch(poses, K_eff, out_size=self.input_resize)
        rgbA = ren["rgb"] / 255.0
        xyzA = ren["xyz_map"]
        mskA = ren["mask"][:, 0].float()

        rgbB = kornia.geometry.transform.warp_perspective(rgb_qt, tf_crops, dsize=self.input_resize, mode="bilinear", align_corners=False) / 255.0
        mskB = (kornia.geometry.transform.warp_perspective(msk_qt, tf_crops, dsize=self.input_resize, mode="nearest", align_corners=False) > 0.5)[:, 0].float()

        if mode == "rgbd_oracle" and xyz_qt is not None:
            xyzB = kornia.geometry.transform.warp_perspective(xyz_qt, tf_crops, dsize=self.input_resize, mode="nearest", align_corners=False)
        elif mode == "pseudo_depth":
            xyzB = xyzA * mskB.unsqueeze(1)
        else:
            xyzB = torch.zeros_like(xyzA)

        center = poses[:, :3, 3].reshape(B, 3, 1, 1)
        xyzA_n = ((xyzA - center) / radius).masked_fill((xyzA[:, 2:3] < 0.001).expand(B, 3, -1, -1), 0.0)
        xyzB_n = torch.zeros_like(xyzA_n) if mode == "rgb_only" else ((xyzB - center) / radius).masked_fill((xyzB[:, 2:3] < 0.001).expand(B, 3, -1, -1), 0.0)

        with torch.amp.autocast("cuda", enabled=True):
            fp_scores = self.scorer(torch.cat([rgbA, xyzA_n], dim=1), torch.cat([rgbB, xyzB_n], dim=1), L=B)[0].float()

        # Combine ScoreNet with 3DGS silhouette IoU + foreground RGB similarity (crucial for RGB-only!)
        inter = (mskA * mskB).sum(dim=(1, 2))
        union = ((mskA + mskB) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
        iou = inter / union
        joint_m = (mskA * mskB).unsqueeze(1)
        rgb_sim = 1.0 - ((rgbA - rgbB).abs() * joint_m).sum(dim=(1, 2, 3)) / (3.0 * joint_m.sum(dim=(1, 2, 3)).clamp(min=1.0))

        if mode == "rgbd_oracle":
            total_score = fp_scores
        else:
            fp_norm = (fp_scores - fp_scores.mean()) / (fp_scores.std().clamp(min=1e-4))
            total_score = 0.4 * fp_norm + 2.0 * iou + 1.5 * rgb_sim

        best_idx = int(total_score.argmax().item())
        return {
            "pose": poses[best_idx].cpu().numpy(),
            "best_iou": float(iou[best_idx].item()),
            "best_fp_score": float(fp_scores[best_idx].item()),
        }
