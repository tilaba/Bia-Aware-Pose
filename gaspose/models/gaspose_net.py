"""
GASPoseNet (PDF Section 3 / Paper Section 3.7):
  Extends pretrained FoundationPose RefineNet backbone (encodeA, encodeAB, pos_embed) with:
    1. Pose Head + Heteroscedastic Log-Variance Head: (Delta theta, log sigma_net^2) in R^{B x 6}
    2. ASF Head (Amodal Support-Function Head): (h_hat_crop, log sigma_h^2) in R^{B x K}, default K=16
       (normalized crop coordinates [-1, 1]^2; K=4 strictly reduces to AMPR amodal bbox head)
    3. Confidence Head: s_conf in R^B
"""
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pytorch3d.transforms import so3_exp_map

from gaspose.core.fp_refiner import ConvBNReLU, PositionalEmbedding, ResnetBasicBlock


class GASPoseNet(nn.Module):
    def __init__(
        self,
        cfg=None,
        c_in: int = 6,
        K_dirs: int = 16,
        logvar_min: float = -6.0,
        logvar_max: float = 4.0,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else {
            "use_BN": True,
            "rot_rep": "axis_angle",
            "rot_normalizer": 0.3490658503988659,
            "crop_ratio": 1.2,
            "input_resize": [160, 160],
            "normalize_xyz": True,
        }
        self.K_dirs = int(K_dirs)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.rot_normalizer = float(self.cfg.get("rot_normalizer", 0.3490658503988659))

        norm_layer = nn.BatchNorm2d if self.cfg.get("use_BN", True) else None

        # --- Shared FoundationPose RefineNet Encoder (exact weight keys) ---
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

        # --- Head 1: Pretrained Pose Mean Heads + New Log-Variance Head ---
        self.trans_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(embed_dim, 3),
        )
        rot_out_dim = 3 if self.cfg.get("rot_rep", "axis_angle") == "axis_angle" else 6
        self.rot_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(embed_dim, rot_out_dim),
        )
        self.pose_logvar_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 6),  # [log_var_rot (3), log_var_tr (3)]
        )
        # Initialize pose log-variance conservatively (~log(0.05^2) ~ -3.5)
        nn.init.zeros_(self.pose_logvar_head[-1].weight)
        nn.init.constant_(self.pose_logvar_head[-1].bias, -3.5)

        # --- Head 2: ASF Head (Amodal Support-Function Head, K directions in [-1, 1]^2) ---
        self.asf_transformer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True
        )
        self.asf_mean_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.K_dirs),
        )
        self.asf_logvar_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.K_dirs),
        )
        nn.init.zeros_(self.asf_logvar_head[-1].weight)
        nn.init.constant_(self.asf_logvar_head[-1].bias, -2.5)

        # --- Head 3: Confidence Head ---
        self.conf_head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
        )

        # Register uniform K support directions on S^1 (angles 0, 2pi/K, ... -> includes +-e_x, +-e_y when 4 | K)
        angles = torch.linspace(0.0, 2.0 * math.pi, self.K_dirs + 1)[:-1]
        dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (K, 2)
        self.register_buffer("support_dirs", dirs)

    def load_foundationpose_weights(
        self,
        weights_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37",
    ):
        ckpt_path = os.path.join(weights_dir, "model_best.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]
        missing, unexpected = self.load_state_dict(ckpt, strict=False)
        return missing, unexpected

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        @A: (N, 6, 160, 160) rendered RGB [0,1] + normalized XYZ
        @B: (N, 6, 160, 160) query RGB [0,1] + normalized XYZ
        Returns dict:
          trans: (N, 3) normalized translation delta
          rot: (N, 3) raw rotation logits
          pose_logvar: (N, 6) clamped in [logvar_min, logvar_max]
          asf_h: (N, K) predicted amodal support values in normalized crop coords [-1, 1]^2
          asf_logvar: (N, K) clamped in [logvar_min, logvar_max]
          conf_logit: (N,) confidence logit
        """
        bs = A.shape[0]
        x = torch.cat([A, B], dim=0)
        x = self.encodeA(x)
        a, b = x[:bs], x[bs:]
        ab = self.encodeAB(torch.cat((a, b), dim=1).contiguous())  # (bs, 512, 20, 20)
        tokens = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))  # (bs, 400, 512)

        trans = self.trans_head(tokens).mean(dim=1)
        rot = self.rot_head(tokens).mean(dim=1)

        pooled = tokens.mean(dim=1)
        pose_logvar = self.pose_logvar_head(pooled).clamp(self.logvar_min, self.logvar_max)

        asf_tok = self.asf_transformer(tokens).mean(dim=1)
        # Support value in normalized crop [-1, 1]^2 (center=0, half-width=1), typically in [0.1, 1.5]
        asf_h = self.asf_mean_head(asf_tok)
        asf_logvar = self.asf_logvar_head(asf_tok).clamp(self.logvar_min, self.logvar_max)

        conf_logit = self.conf_head(pooled).squeeze(-1)

        return {
            "trans": trans,
            "rot": rot,
            "pose_logvar": pose_logvar,
            "asf_h": asf_h,
            "asf_logvar": asf_logvar,
            "conf_logit": conf_logit,
        }

    def decode_pose(
        self,
        pose_init: torch.Tensor,
        out: Dict[str, torch.Tensor],
        mesh_diameters: torch.Tensor,
    ) -> torch.Tensor:
        """Decode network (trans, rot) into camera-frame SE(3) pose (N, 4, 4)."""
        radius = (mesh_diameters * 0.5).reshape(-1, 1)
        trans_delta = out["trans"].float() * radius
        rot_aa = torch.tanh(out["rot"].float()) * self.rot_normalizer
        rot_mat_delta = so3_exp_map(rot_aa).permute(0, 2, 1)

        pose_out = pose_init.clone()
        pose_out[:, :3, 3] = pose_init[:, :3, 3] + trans_delta
        pose_out[:, :3, :3] = torch.bmm(rot_mat_delta, pose_init[:, :3, :3])
        return pose_out
