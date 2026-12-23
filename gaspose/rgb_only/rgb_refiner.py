"""
Setting B: 100% Pure-RGB Render-and-Compare Refiner (ZERO Query Depth!)
  - Branch A (Proxy Render): [rgbA (3), xyzA_norm (3)] rendered from 3D proxy (CAD or sparse 3DGS)
  - Branch B (Pure-RGB Query): [rgbB (3), maskB (1)] — NO query depth anywhere!
  - MegaPose-style Pure-RGB SE(3) parameterization:
      predicts (du, dv) in normalized crop coordinates, multiplicative depth scale d_logz
      (z' = z * exp(d_logz)), and axis-angle rotation rot_aa.
  - Also includes:
      1. SilBiasPlugin (Theory-driven depth-free 6-ch cue + (0, 1] RelGate + multiplicative
         optical-axis ResAdapter WITHOUT explicit N_ref input + aux silhouette-inflation head)
      2. GenericRGBAdapter (Equal-capacity control adapter with NO bias cues / NO sil supervision)
"""
import math
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.transforms import so3_exp_map

from gaspose.core.fp_refiner import ConvBNReLU, PositionalEmbedding, ResnetBasicBlock

LOGIT_095 = math.log(0.95 / 0.05)  # sigmoid(LOGIT_095) = 0.95 -> near-identity in (0, 1]


def decode_rgb_pose(
    pose_init: torch.Tensor,
    K: torch.Tensor,
    out: Dict[str, torch.Tensor],
    mesh_diameters: torch.Tensor,
    rot_normalizer: float = 0.3490658503988659,
) -> torch.Tensor:
    """
    MegaPose-style perspective-consistent pure-RGB SE(3) update:
      - d_logz: multiplicative depth update z_new = z_old * exp(clamp(d_logz, -0.35, 0.35))
      - (du, dv): 2D reprojection shift scaled by object radius / z_old -> exact (dx, dy) at z_new
      - rot_aa: tanh(rot) * rot_normalizer
    """
    B = pose_init.shape[0]
    radius = (mesh_diameters * 0.5).reshape(B)
    t_old = pose_init[:, :3, 3]
    z_old = t_old[:, 2].clamp(min=0.1)

    d_uv = out["d_uv"].float().clamp(-1.0, 1.0)  # normalized by radius
    d_logz = out["d_logz"].float().squeeze(-1).clamp(-0.35, 0.35)

    z_new = (z_old * torch.exp(d_logz)).clamp(0.15, 4.0)
    # Current projected center in normalized camera plane (x/z, y/z)
    xn_old = t_old[:, 0] / z_old
    yn_old = t_old[:, 1] / z_old
    # Shift in normalized camera plane proportional to angular radius (radius / z_old)
    ang_r = radius / z_old
    xn_new = xn_old + d_uv[:, 0] * ang_r
    yn_new = yn_old + d_uv[:, 1] * ang_r

    t_new = torch.stack([xn_new * z_new, yn_new * z_new, z_new], dim=-1)
    rot_aa = torch.tanh(out["rot"].float()) * rot_normalizer
    rot_mat_delta = so3_exp_map(rot_aa).permute(0, 2, 1)

    pose_new = pose_init.clone()
    pose_new[:, :3, 3] = t_new
    pose_new[:, :3, :3] = torch.bmm(rot_mat_delta, pose_init[:, :3, :3])
    return pose_new


def encode_rgb_pose_target(
    pose_init: torch.Tensor,
    pose_gt: torch.Tensor,
    mesh_diameters: torch.Tensor,
):
    """Exact inverse of decode_rgb_pose for supervised training."""
    B = pose_init.shape[0]
    radius = (mesh_diameters * 0.5).reshape(B)
    t_init = pose_init[:, :3, 3]
    t_gt = pose_gt[:, :3, 3]
    z_init = t_init[:, 2].clamp(min=0.1)
    z_gt = t_gt[:, 2].clamp(min=0.1)

    d_logz_gt = torch.log(z_gt / z_init).clamp(-0.5, 0.5).unsqueeze(-1)
    ang_r = (radius / z_init).clamp(min=1e-4)
    du_gt = ((t_gt[:, 0] / z_gt) - (t_init[:, 0] / z_init)) / ang_r
    dv_gt = ((t_gt[:, 1] / z_gt) - (t_init[:, 1] / z_init)) / ang_r
    d_uv_gt = torch.stack([du_gt, dv_gt], dim=-1).clamp(-1.5, 1.5)

    dR_t = torch.bmm(pose_init[:, :3, :3], pose_gt[:, :3, :3].transpose(1, 2))
    cos_a = ((dR_t[:, 0, 0] + dR_t[:, 1, 1] + dR_t[:, 2, 2] - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    ang = torch.acos(cos_a)
    sin_a = torch.sin(ang).clamp(min=1e-5)
    vee = 0.5 * torch.stack(
        [dR_t[:, 2, 1] - dR_t[:, 1, 2], dR_t[:, 0, 2] - dR_t[:, 2, 0], dR_t[:, 1, 0] - dR_t[:, 0, 1]],
        dim=-1,
    )
    rot_gt_aa = vee * (ang / sin_a).unsqueeze(-1)
    return d_uv_gt, d_logz_gt, rot_gt_aa


def build_depthfree_sil_cue(
    A: torch.Tensor,
    B: torch.Tensor,
    geo_meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build 6-channel DEPTH-FREE geometric-silhouette cue at (N, 6, 160, 160):
      [M_rel, M_phi (rim contact / hull edge), M_scale,
       sil_signed (M_render - M_query), |M_render - M_query|, edge_band(M_render)]
    Uses ZERO query depth!
    """
    m_ren = (A[:, 5:6].abs() > 1e-4).float()  # rendered silhouette from proxy
    m_qry = (B[:, 3:4] > 0.5).float()          # 2D query mask (pure RGB!)

    if geo_meta is None:
        m_rel = m_ren
        m_phi = 0.5 * m_ren
        m_scl = 0.5 * m_ren
    else:
        m_rel = geo_meta[:, 0:1]
        m_phi = geo_meta[:, 1:2]
        m_scl = geo_meta[:, 2:3]

    sil_signed = m_ren - m_qry  # +1 where proxy silhouette inflates beyond query mask!
    sil_abs = sil_signed.abs()
    # Silhouette boundary band via morphological erosion (3x3 min-pool)
    eroded = -F.max_pool2d(-m_ren, kernel_size=5, stride=1, padding=2)
    edge_band = (m_ren - eroded).clamp(0.0, 1.0)
    return torch.cat([m_rel, m_phi, m_scl, sil_signed, sil_abs, edge_band], dim=1)


class PureRGBRefineNet(nn.Module):
    """
    Clean Pure-RGB Render-and-Compare Backbone Refiner (Setting B):
      - A: (N, 6, 160, 160) rendered RGB + normalized proxy XYZ
      - B: (N, 4, 160, 160) query RGB + 2D binary mask (ZERO query depth!)
    """

    def __init__(self, rot_normalizer: float = 0.3490658503988659):
        super().__init__()
        self.rot_normalizer = float(rot_normalizer)
        norm_layer = nn.BatchNorm2d

        self.encodeA = nn.Sequential(
            ConvBNReLU(C_in=6, C_out=64, kernel_size=7, stride=2, norm_layer=norm_layer),
            ConvBNReLU(C_in=64, C_out=128, kernel_size=3, stride=2, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
            ResnetBasicBlock(128, 128, bias=True, norm_layer=norm_layer),
        )
        self.encodeB = nn.Sequential(
            ConvBNReLU(C_in=4, C_out=64, kernel_size=7, stride=2, norm_layer=norm_layer),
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
            nn.Linear(embed_dim, 3),  # [du, dv, d_logz]
        )
        self.rot_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(embed_dim, 3),
        )

    def init_from_foundationpose(self, weights_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37"):
        ckpt = torch.load(os.path.join(weights_dir, "model_best.pth"), map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]
        # Load matching keys (encodeA, encodeAB, pos_embed, trans_head, rot_head)
        self.load_state_dict(ckpt, strict=False)
        # Warm-start encodeB from encodeA's RGB conv channels (first 3 channels) + deep blocks
        with torch.no_grad():
            self.encodeB[0].net[0].weight[:, :3].copy_(self.encodeA[0].net[0].weight[:, :3])
            self.encodeB[0].net[0].weight[:, 3:4].zero_()
            self.encodeB[0].net[0].bias.copy_(self.encodeA[0].net[0].bias)
            for idx in (1, 2, 3):
                self.encodeB[idx].load_state_dict(self.encodeA[idx].state_dict())

    def forward_features(self, A: torch.Tensor, B: torch.Tensor):
        a = self.encodeA(A)
        b = self.encodeB(B)
        return a, b

    def forward_head(self, a: torch.Tensor, b: torch.Tensor):
        bs = a.shape[0]
        ab = self.encodeAB(torch.cat((a, b), dim=1).contiguous())
        tokens = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        tr = self.trans_head(tokens).mean(dim=1)
        rot = self.rot_head(tokens).mean(dim=1)
        return {"d_uv": tr[:, :2], "d_logz": tr[:, 2:3], "rot": rot, "pooled": tokens.mean(dim=1)}

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> Dict[str, torch.Tensor]:
        a, b = self.forward_features(A, B)
        out = self.forward_head(a, b)
        return {"d_uv": out["d_uv"], "d_logz": out["d_logz"], "rot": out["rot"]}


class SilBiasRGBRefiner(nn.Module):
    """
    Frozen PureRGBRefineNet + Theory-Driven Depth-Free SilBiasPlugin:
      - (0, 1] spatial RelGate on rendered features `a` (focuses on down-weighting silhouette borders & hull edges)
      - Multiplicative viewing-ray ResAdapter WITHOUT explicit N_ref input (so 1/N^2 emerges naturally!)
      - Auxiliary silhouette-inflation map head & global scale-bias head supervised on GSO!
    """

    def __init__(self, backbone: PureRGBRefineNet):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.rot_normalizer = backbone.rot_normalizer

        # Depth-free 6-ch cue stem -> 40x40
        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # (0, 1] RelGate (zero-init -> starts at sigmoid(LOGIT_095) = 0.95, can suppress inflated edges to 0!)
        self.rel_gate_out = nn.Conv2d(64, 128, kernel_size=1)
        nn.init.zeros_(self.rel_gate_out.weight)
        nn.init.zeros_(self.rel_gate_out.bias)

        # Auxiliary silhouette-inflation probability head (supervised by exact GSO sil_infl_gt!)
        self.aux_sil_head = nn.Conv2d(64, 1, kernel_size=1)

        # Multiplicative optical-axis ResAdapter (NO explicit N_ref input!)
        self.rel_pool = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.res_adapter = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6),  # [du_res (1), dv_res (1), beta_ray (1), dr_res (3)]
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        geo_meta: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        cue = build_depthfree_sil_cue(A, B, geo_meta)
        a, b = self.backbone.forward_features(A, B)

        rel_mid = self.rel_stem(cue)
        gate = torch.sigmoid(self.rel_gate_out(rel_mid) + LOGIT_095)  # strictly in (0, 1]
        a_gated = a * gate

        base = self.backbone.forward_head(a_gated, b)
        rel_feat = self.rel_pool(rel_mid)
        res = self.res_adapter(torch.cat([base["pooled"], rel_feat], dim=-1))

        d_uv = base["d_uv"] + res[:, :2]
        beta_ray = res[:, 2:3]
        d_logz = base["d_logz"] + beta_ray  # Multiplicative: z' = z * exp(d_logz_base + beta_ray)!
        rot = base["rot"] + res[:, 3:6]

        out = {"d_uv": d_uv, "d_logz": d_logz, "rot": rot}
        if return_aux:
            out["sil_infl_logit"] = self.aux_sil_head(rel_mid)  # (B, 1, 40, 40)
            out["gate_mean"] = gate.mean(dim=1, keepdim=True)   # (B, 1, 40, 40) in (0, 1]
            out["beta_ray"] = beta_ray
            out["duv_res"] = res[:, :2]
        return out


class GenericRGBAdapterRefiner(nn.Module):
    """
    Equal-Capacity Generic Adapter Control (~0.33M params, IDENTICAL capacity to SilBiasRGBRefiner):
      - Takes ONLY raw [rgbA, rgbB] (6 channels) — NO silhouette cue, NO hull metadata!
      - Additive residual feature modulation (NO (0,1] gate, NO explicit silhouette supervision)!
    """

    def __init__(self, backbone: PureRGBRefineNet):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.rot_normalizer = backbone.rot_normalizer

        self.feat_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.feat_add_out = nn.Conv2d(64, 128, kernel_size=1)
        nn.init.zeros_(self.feat_add_out.weight)
        nn.init.zeros_(self.feat_add_out.bias)

        self.feat_pool = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.res_adapter = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6),
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(self, A: torch.Tensor, B: torch.Tensor, geo_meta=None, return_aux: bool = False) -> Dict[str, torch.Tensor]:
        raw_pair = torch.cat([A[:, :3], B[:, :3]], dim=1)  # raw RGB pair only
        a, b = self.backbone.forward_features(A, B)
        mid = self.feat_stem(raw_pair)
        a_mod = a + self.feat_add_out(mid)  # generic additive residual
        base = self.backbone.forward_head(a_mod, b)
        res = self.res_adapter(torch.cat([base["pooled"], self.feat_pool(mid)], dim=-1))
        return {
            "d_uv": base["d_uv"] + res[:, :2],
            "d_logz": base["d_logz"] + res[:, 2:3],
            "rot": base["rot"] + res[:, 3:6],
        }
