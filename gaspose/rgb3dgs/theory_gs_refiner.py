"""
Theory-Driven Sparse-3DGS Pose Refiner & Scorer (Theorem 1-4):
  Upgrades UncertaintyGatedGSRefineNet / ScoreNet based on Sparse Visual Hull Bias Theory:
    1. 6-Channel Geometric + Photometric Reliability Cue (Proposition 3 & Theorem 1):
       [rel_map, contact_sin(phi), scale_norm, signed_z_diff (z_B - z_A), |z_B - z_A|, valid_A]
    2. Unconstrained-Lower-Bound Spatial Reliability Gate (Theorem 4):
       gate = 1.5 * sigmoid(RelGate(cue) + logit(2/3)) in (0, 1.5), zero-init -> starts at 1.0,
       capable of suppressing severely inflated Visual-Hull / concave regions all the way to 0!
    3. Explicit Auxiliary Bias & Optimal-Weight Heads (for exact GSO delta_gt = z_CAD - z_GS supervision):
       predicts pixelwise normalized bias delta_hat(u) and optimal weight w_hat(u) = sigma^2 / (sigma^2 + delta^2).
    4. Viewing-Ray Prior & N_ref-Conditioned Residual Bias Adapter (Theorem 1 & 4):
       explicitly conditions on [16/N_ref^2, 4/N_ref, ray_dir] and decomposes translation correction into
       an optical-axis (viewing-ray) bias term `alpha_ray * ray_dir` + general residual `dt_perp`.
"""
import math
import os
from typing import Dict, Optional

import kornia
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pytorch3d.transforms import so3_exp_map

from gaspose.core.fp_refiner import (
    ConvBNReLU,
    PositionalEmbedding,
    ResnetBasicBlock,
    tf_from_pose_box3d,
)
from gaspose.rgb3dgs.fp_rgb3dgs_pipeline import generate_so3_grid
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid

LOGIT_TWO_THIRDS = math.log(2.0)  # sigmoid(log(2)) = 2/3 -> 1.5 * (2/3) = 1.0 exact identity at init!


def build_theory_cue(
    A: torch.Tensor,
    B: torch.Tensor,
    geo_meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build 6-channel theory-driven cue at (N, 6, 160, 160):
      [rel_map, contact_sin, scale_norm, signed_z_diff (z_B - z_A), abs_z_diff, valid_A]
    """
    valid_A = (A[:, 5:6].abs() > 1e-4).float()
    valid_B = (B[:, 5:6].abs() > 1e-4).float()
    joint_v = valid_A * valid_B
    if geo_meta is None:
        rel_map = valid_A
        contact_sin = 0.5 * valid_A
        scale_norm = 0.5 * valid_A
    else:
        rel_map = geo_meta[:, 0:1]
        contact_sin = geo_meta[:, 1:2]
        scale_norm = geo_meta[:, 2:3]

    # Theorem 1: signed depth difference (z_B - z_A) > 0 indicates Visual Hull inflation!
    z_signed = (B[:, 5:6] - A[:, 5:6]).clamp(-2.0, 2.0) * joint_v
    z_abs = z_signed.abs()
    return torch.cat([rel_map, contact_sin, scale_norm, z_signed, z_abs, valid_A], dim=1)


class TheoryGSRefineNet(nn.Module):
    def __init__(self, cfg=None, c_in: int = 6):
        super().__init__()
        self.cfg = cfg if cfg is not None else {
            "use_BN": True,
            "rot_rep": "axis_angle",
            "rot_normalizer": 0.3490658503988659,
            "crop_ratio": 1.2,
            "input_resize": [160, 160],
            "normalize_xyz": True,
        }
        self.rot_normalizer = float(self.cfg.get("rot_normalizer", 0.3490658503988659))
        norm_layer = nn.BatchNorm2d if self.cfg.get("use_BN", True) else None

        # --- Frozen Pretrained FoundationPose Backbone & Heads (exact weight keys) ---
        self.encodeA = nn.Sequential(
            ConvBNReLU(C_in=c_in, C_out=64, kernel_size=7, stride=2, norm_layer=norm_layer),
            ConvBNReLU(C_in=64, C_out=128, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
        )
        self.encodeAB = nn.Sequential(
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(256, 256, bias=True, norm_layer=norm_layer),
            ConvBNReLU(256, 512, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(512, 512, bias=True, norm_layer=norm_layer),
        )
        embed_dim = 512
        self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
        self.trans_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(embed_dim, 3),
        )
        self.rot_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(embed_dim, 3),
        )

        # --- Module 1: Theory-Driven Spatial Reliability Gate (40x40, range (0, 1.5), init=1.0) ---
        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.rel_gate_out = nn.Conv2d(64, 128, kernel_size=1)
        nn.init.zeros_(self.rel_gate_out.weight)
        nn.init.zeros_(self.rel_gate_out.bias)

        # Auxiliary heads for explicit GSO delta_gt & w*_gt supervision (Theorem 1 & 4)
        self.aux_delta_head = nn.Conv2d(64, 1, kernel_size=1)
        self.aux_wopt_head = nn.Conv2d(64, 1, kernel_size=1)

        # --- Module 2: Viewing-Ray & N_ref-Conditioned Residual Bias Adapter ---
        self.rel_pool_proj = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Input: pooled_ab (512) + rel_feat (128) + [16/N^2, 4/N, ray_dir(3)] (5) = 645
        self.res_adapter = nn.Sequential(
            nn.Linear(embed_dim + 128 + 5, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 7),  # [alpha_ray (1), dt_perp (3), dr_res (3)]
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def load_foundationpose_weights(
        self, weights_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37"
    ):
        ckpt = torch.load(os.path.join(weights_dir, "model_best.pth"), map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]
        return self.load_state_dict(ckpt, strict=False)

    def freeze_foundationpose_backbone(self):
        fp_prefixes = ("encodeA.", "encodeAB.", "pos_embed.", "trans_head.", "rot_head.")
        for name, p in self.named_parameters():
            if name.startswith(fp_prefixes):
                p.requires_grad = False

    def forward(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        geo_meta: Optional[torch.Tensor] = None,
        n_ref: Optional[torch.Tensor] = None,
        ray_dir: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bs = A.shape[0]
        device = A.device
        rel_cue = build_theory_cue(A, B, geo_meta)

        x = torch.cat([A, B], dim=0)
        x = self.encodeA(x)
        a, b = x[:bs], x[bs:]

        rel_mid = self.rel_stem(rel_cue)  # (B, 64, 40, 40)
        # Theorem 4: unconstrained lower bound -> (0, 1.5), starts strictly at 1.0
        gate = 1.5 * torch.sigmoid(self.rel_gate_out(rel_mid) + LOGIT_TWO_THIRDS)
        a_gated = a * gate

        ab = self.encodeAB(torch.cat((a_gated, b), dim=1).contiguous())
        tokens = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))

        base_trans = self.trans_head(tokens).mean(dim=1)
        base_rot = self.rot_head(tokens).mean(dim=1)

        # Condition ResAdapter on Proposition 2 (1/N^2, 1/N) and Theorem 1 (viewing ray direction)
        if n_ref is None:
            n_ref_t = torch.full((bs, 1), 4.0, dtype=A.dtype, device=device)
        else:
            n_ref_t = n_ref.reshape(bs, 1).to(device=device, dtype=A.dtype).clamp(min=1.0)
        inv_n2 = 16.0 / (n_ref_t ** 2)
        inv_n1 = 4.0 / n_ref_t

        if ray_dir is None:
            ray_t = torch.tensor([0.0, 0.0, 1.0], dtype=A.dtype, device=device).unsqueeze(0).expand(bs, -1)
        else:
            ray_t = ray_dir.reshape(bs, 3).to(device=device, dtype=A.dtype)
            ray_t = ray_t / ray_t.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        rel_feat = self.rel_pool_proj(rel_mid)
        cond = torch.cat([tokens.mean(dim=1), rel_feat, inv_n2, inv_n1, ray_t], dim=-1)
        res_out = self.res_adapter(cond)

        alpha_ray = res_out[:, 0:1]
        dt_perp = res_out[:, 1:4]
        dr_res = res_out[:, 4:7]
        dt_res = alpha_ray * ray_t + dt_perp

        out = {
            "trans": base_trans + dt_res,
            "rot": base_rot + dr_res,
        }
        if return_aux:
            out["pred_delta"] = self.aux_delta_head(rel_mid)           # (B, 1, 40, 40)
            out["pred_wopt"] = torch.sigmoid(self.aux_wopt_head(rel_mid))  # (B, 1, 40, 40)
            out["gate_mean"] = (gate.mean(dim=1, keepdim=True) / 1.5).clamp(0.0, 1.0)  # (B, 1, 40, 40)
            out["alpha_ray"] = alpha_ray
            out["dt_res"] = dt_res
            out["dr_res"] = dr_res
        return out


class TheoryGSScoreNet(nn.Module):
    def __init__(self, cfg=None, c_in: int = 6):
        super().__init__()
        self.cfg = cfg if cfg is not None else {"use_BN": True}
        norm_layer = nn.BatchNorm2d if self.cfg.get("use_BN", True) else None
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

        # Unconstrained-lower-bound spatial RelGate (0, 1.5), zero-init -> starts at 1.0
        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.rel_gate_out = nn.Conv2d(64, 128, kernel_size=1)
        nn.init.zeros_(self.rel_gate_out.weight)
        nn.init.zeros_(self.rel_gate_out.bias)

    def load_foundationpose_weights(
        self, weights_dir: str = "/home/yluo/OneViewAll/weights/2024-01-11-20-02-45"
    ):
        ckpt = torch.load(os.path.join(weights_dir, "model_best.pth"), map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]
        return self.load_state_dict(ckpt, strict=False)

    def freeze_foundationpose_backbone(self):
        for name, p in self.named_parameters():
            if not (name.startswith("rel_stem.") or name.startswith("rel_gate_out.")):
                p.requires_grad = False

    def forward(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        L: int,
        geo_meta: Optional[torch.Tensor] = None,
        return_gate_mean: bool = False,
    ):
        bs = A.shape[0]
        rel_cue = build_theory_cue(A, B, geo_meta)
        x = torch.cat([A, B], dim=0)
        x = self.encoderA(x)
        a, b = x[:bs], x[bs:]

        rel_mid = self.rel_stem(rel_cue)
        gate = 1.5 * torch.sigmoid(self.rel_gate_out(rel_mid) + LOGIT_TWO_THIRDS)
        ab = self.encoderAB(torch.cat((a * gate, b), dim=1))
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        ab, _ = self.att(ab, ab, ab)
        feats = ab.mean(dim=1).reshape(bs // L, L, -1)
        feats, _ = self.att_cross(feats, feats, feats)
        scores = self.linear(feats).reshape(bs // L, L)
        if return_gate_mean:
            return scores, (gate.mean(dim=1, keepdim=True) / 1.5).clamp(0.0, 1.0)
        return scores


class TheoryGSPosePipeline:
    """End-to-end Theory-Driven Sparse-View RGB-3DGS Pose Estimation Pipeline."""

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        refiner_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37",
        scorer_dir: str = "/home/yluo/OneViewAll/weights/2024-01-11-20-02-45",
        z_min_prune: float = 0.25,
        n_views: int = 40,
        inplane_step_deg: int = 180,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.ref_cfg = OmegaConf.load(os.path.join(refiner_dir, "config.yml"))
        self.refiner = TheoryGSRefineNet(self.ref_cfg, c_in=6).to(self.device)
        self.scr_cfg = OmegaConf.load(os.path.join(scorer_dir, "config.yml"))
        self.scorer = TheoryGSScoreNet(self.scr_cfg, c_in=6).to(self.device)

        if ckpt_path is not None and os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=self.device)
            self.refiner.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
            if "scorer" in ck:
                self.scorer.load_state_dict(ck["scorer"], strict=True)
            else:
                self.scorer.load_foundationpose_weights(scorer_dir)
        else:
            self.refiner.load_foundationpose_weights(refiner_dir)
            self.scorer.load_foundationpose_weights(scorer_dir)

        self.refiner.eval()
        self.scorer.eval()
        self.rot_normalizer = float(self.ref_cfg["rot_normalizer"])
        self.crop_ratio = float(self.ref_cfg.get("crop_ratio", 1.2))
        self.input_resize = (160, 160)

        if z_min_prune > -0.99:
            self.rot_grid = generate_pruned_fibonacci_grid(
                n_views=n_views, inplane_step_deg=inplane_step_deg, z_min=z_min_prune
            )
        else:
            self.rot_grid = generate_so3_grid(n_views=n_views, inplane_step_deg=inplane_step_deg, full_sphere=True)

    @torch.no_grad()
    def _prep_inputs(self, gs_obj, poses, rgb_qt, xyz_qt, K_t, d_obj, crop_ratio):
        B = poses.shape[0]
        radius = 0.5 * d_obj
        tf_crops = tf_from_pose_box3d(poses, K_t, d_obj, out_size=self.input_resize, crop_ratio=crop_ratio)
        K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))
        ren = gs_obj.render_batch(poses, K_eff, out_size=self.input_resize, return_geo_meta=True)
        rgbA = ren["rgb"] / 255.0
        xyzA = ren["xyz_map"]
        geoA = ren["geo_meta"]

        rgbB = kornia.geometry.transform.warp_perspective(
            rgb_qt.expand(B, -1, -1, -1), tf_crops, dsize=self.input_resize, mode="bilinear", align_corners=False
        ) / 255.0
        xyzB = kornia.geometry.transform.warp_perspective(
            xyz_qt.expand(B, -1, -1, -1), tf_crops, dsize=self.input_resize, mode="nearest", align_corners=False
        )

        center = poses[:, :3, 3].reshape(B, 3, 1, 1)
        invA = xyzA[:, 2:3] < 0.001
        xyzA_n = ((xyzA - center) / radius).masked_fill(
            invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0
        )
        invB = xyzB[:, 2:3] < 0.001
        xyzB_n = ((xyzB - center) / radius).masked_fill(
            invB.expand(B, 3, -1, -1) | (((xyzB - center) / radius).abs() >= 2.0), 0.0
        )

        return torch.cat([rgbA, xyzA_n], dim=1).float(), torch.cat([rgbB, xyzB_n], dim=1).float(), geoA

    @torch.no_grad()
    def estimate_pose(
        self,
        gs_obj: SparseRGB3DGSObject,
        rgb_q: np.ndarray,
        mask_q: np.ndarray,
        K: np.ndarray,
        query_xyz: np.ndarray,
        n_iters: int = 5,
        prune_schedule=None,
    ) -> Dict:
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device)

        valid = (mask_q > 0) & (query_xyz[..., 2] > 0.05)
        ys, xs = np.nonzero(mask_q > 0)
        if len(xs) == 0:
            t0 = np.array([0.0, 0.0, 0.8], dtype=np.float32)
        else:
            u_c, v_c = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
            zc = float(np.median(query_xyz[..., 2][valid])) if int(valid.sum()) > 10 else 0.8
            t0 = np.array([(u_c - K[0, 2]) * zc / K[0, 0], (v_c - K[1, 2]) * zc / K[1, 1], zc], dtype=np.float32)

        M = len(self.rot_grid)
        poses = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(M, 1, 1)
        poses[:, :3, :3] = torch.from_numpy(self.rot_grid).to(self.device)
        poses[:, :3, 3] = torch.from_numpy(t0).to(self.device).unsqueeze(0)

        rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
        xyz_qt = torch.as_tensor(query_xyz, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
        n_ref_val = float(getattr(gs_obj, "n_ref", 4))

        for it in range(n_iters):
            B_cur = poses.shape[0]
            A_in, B_in, geoA = self._prep_inputs(gs_obj, poses, rgb_qt, xyz_qt, K_t, d_obj, self.crop_ratio)
            n_ref_t = torch.full((B_cur, 1), n_ref_val, dtype=torch.float32, device=self.device)
            ray_dir = poses[:, :3, 3]
            with torch.amp.autocast("cuda", enabled=True):
                out = self.refiner(A_in, B_in, geo_meta=geoA, n_ref=n_ref_t, ray_dir=ray_dir)
            trans_delta = out["trans"].float() * radius
            rot_aa = torch.tanh(out["rot"].float()) * self.rot_normalizer
            rot_mat_delta = so3_exp_map(rot_aa).permute(0, 2, 1)
            poses[:, :3, 3] = poses[:, :3, 3] + trans_delta
            poses[:, :3, :3] = torch.bmm(rot_mat_delta, poses[:, :3, :3])

            if prune_schedule is not None and (it + 1) < len(prune_schedule) and prune_schedule[it + 1] < poses.shape[0]:
                k_keep = int(prune_schedule[it + 1])
                A_s, B_s, geo_s = self._prep_inputs(gs_obj, poses, rgb_qt, xyz_qt, K_t, d_obj, 1.1)
                with torch.amp.autocast("cuda", enabled=True):
                    sc = self.scorer(A_s, B_s, L=poses.shape[0], geo_meta=geo_s)[0].float()
                top_idx = torch.topk(sc, k=k_keep).indices
                poses = poses[top_idx]

        A_s, B_s, geo_s = self._prep_inputs(gs_obj, poses, rgb_qt, xyz_qt, K_t, d_obj, 1.1)
        with torch.amp.autocast("cuda", enabled=True):
            scores = self.scorer(A_s, B_s, L=poses.shape[0], geo_meta=geo_s)[0].float()
        best_idx = int(scores.argmax().item())
        return {"pose": poses[best_idx].cpu().numpy(), "best_score": float(scores[best_idx].item())}
