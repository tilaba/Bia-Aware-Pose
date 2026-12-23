import math
import os
from typing import Optional, Tuple

import kornia
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pytorch3d.transforms import so3_exp_map

from .renderer_p3d import PyTorch3DMeshRenderer


class ConvBNReLU(nn.Module):
    def __init__(self, C_in, C_out, kernel_size=3, stride=1, groups=1, bias=True, dilation=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        padding = (kernel_size - 1) // 2
        layers = [nn.Conv2d(C_in, C_out, kernel_size, stride, padding, groups=groups, bias=bias, dilation=dilation)]
        if norm_layer is not None:
            layers.append(norm_layer(C_out))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResnetBasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=nn.BatchNorm2d, bias=False):
        super().__init__()
        self.norm_layer = norm_layer
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias)
        if self.norm_layer is not None:
            self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=bias)
        if self.norm_layer is not None:
            self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        if self.norm_layer is not None:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.norm_layer is not None:
            out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()[None]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class RefineNet(nn.Module):
    """Exact FoundationPose RefineNet architecture without nvdiffrast dependency."""

    def __init__(self, cfg, c_in=6):
        super().__init__()
        self.cfg = cfg
        norm_layer = nn.BatchNorm2d if cfg.get("use_BN", True) else None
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
            nn.Linear(512, 3),
        )
        rot_out_dim = 3 if cfg.get("rot_rep", "axis_angle") == "axis_angle" else 6
        self.rot_head = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=512, batch_first=True),
            nn.Linear(512, rot_out_dim),
        )

    def forward(self, A, B):
        bs = len(A)
        x = torch.cat([A, B], dim=0)
        x = self.encodeA(x)
        a, b = x[:bs], x[bs:]
        ab = self.encodeAB(torch.cat((a, b), dim=1).contiguous())
        ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0, 2, 1))
        return {
            "trans": self.trans_head(ab).mean(dim=1),
            "rot": self.rot_head(ab).mean(dim=1),
        }


def tf_from_bbox_xywh(bbox_xywh: np.ndarray, out_size: Tuple[int, int] = (160, 160), crop_ratio: float = 1.2, device="cuda") -> torch.Tensor:
    """Compute square crop homography (1, 3, 3) from [x, y, w, h] using max(w, h) * crop_ratio."""
    x, y, w, h = [float(v) for v in bbox_xywh]
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    radius = max(w, h, 4.0) * 0.5 * crop_ratio
    left = round(cx - radius)
    right = round(cx + radius)
    top = round(cy - radius)
    bottom = round(cy + radius)
    if right <= left:
        right = left + 2.0
    if bottom <= top:
        bottom = top + 2.0
    tf = torch.eye(3, dtype=torch.float32, device=device)
    tf[0, 2] = -left
    tf[1, 2] = -top
    scale = torch.eye(3, dtype=torch.float32, device=device)
    scale[0, 0] = float(out_size[1]) / (right - left)
    scale[1, 1] = float(out_size[0]) / (bottom - top)
    return (scale @ tf).unsqueeze(0)


def tf_from_pose_box3d(pose: torch.Tensor, K: torch.Tensor, mesh_diameter: float, out_size: Tuple[int, int] = (160, 160), crop_ratio: float = 1.2) -> torch.Tensor:
    """Exact FoundationPose compute_crop_window_tf_batch(method='box_3d') for (B, 4, 4)."""
    device = pose.device
    B = pose.shape[0]
    rad = mesh_diameter * crop_ratio * 0.5
    offsets = torch.tensor(
        [[0, 0, 0], [rad, 0, 0], [-rad, 0, 0], [0, rad, 0], [0, -rad, 0]],
        dtype=torch.float32,
        device=device,
    )
    pts = pose[:, :3, 3].unsqueeze(1) + offsets.unsqueeze(0)  # (B, 5, 3)
    proj = torch.einsum("ij,bnj->bni", K.float(), pts)
    uvs = proj[..., :2] / proj[..., 2:3].clamp(min=1e-4)
    center = uvs[:, 0]  # (B, 2)
    r_px = torch.abs(uvs - center.unsqueeze(1)).reshape(B, -1).max(dim=-1)[0].clamp(min=4.0)
    left = torch.round(center[:, 0] - r_px)
    right = torch.round(center[:, 0] + r_px)
    top = torch.round(center[:, 1] - r_px)
    bottom = torch.round(center[:, 1] + r_px)

    tf = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1, -1).clone()
    tf[:, 0, 2] = -left
    tf[:, 1, 2] = -top
    scale = torch.eye(3, dtype=torch.float32, device=device).unsqueeze(0).expand(B, -1, -1).clone()
    scale[:, 0, 0] = float(out_size[1]) / (right - left).clamp(min=2.0)
    scale[:, 1, 1] = float(out_size[0]) / (bottom - top).clamp(min=2.0)
    return torch.bmm(scale, tf)


class FoundationPoseRefiner:
    """Wrapper around pretrained FoundationPose RefineNet with PyTorch3D rendering and gauge control."""

    def __init__(
        self,
        weights_dir: str = "/home/yluo/OneViewAll/weights/2023-10-28-18-33-37",
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        cfg_path = os.path.join(weights_dir, "config.yml")
        ckpt_path = os.path.join(weights_dir, "model_best.pth")
        self.cfg = OmegaConf.load(cfg_path)
        self.input_resize = tuple(int(x) for x in self.cfg["input_resize"])  # (160, 160)
        self.crop_ratio = float(self.cfg.get("crop_ratio", 1.2))
        self.rot_normalizer = float(self.cfg["rot_normalizer"])
        self.normalize_xyz = bool(self.cfg.get("normalize_xyz", True))

        self.model = RefineNet(self.cfg, c_in=int(self.cfg.get("c_in", 6))).to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device)
        if "model" in ckpt:
            ckpt = ckpt["model"]
        self.model.load_state_dict(ckpt, strict=True)
        self.model.eval()
        self.renderer = PyTorch3DMeshRenderer(device=device)

    @torch.inference_mode()
    def refine_step(
        self,
        p3d_mesh,
        pose_init: np.ndarray,
        rgb: np.ndarray,
        xyz_map: np.ndarray,
        K: np.ndarray,
        mesh_diameter: float,
        tf_crop_query: Optional[torch.Tensor] = None,
        tf_crop_render: Optional[torch.Tensor] = None,
        modality: str = "rgbd",
        noise_std_m: float = 0.015,
        drop_prob: float = 0.5,
        rng: Optional[np.random.Generator] = None,
    ) -> dict:
        """
        Run one FoundationPose refinement step with configurable query/render crop gauges and modality.
        @modality: 'rgbd' | 'rgbd_noisy' | 'rgb_only'
        """
        pose_t = torch.as_tensor(pose_init, dtype=torch.float32, device=self.device).reshape(1, 4, 4)
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device).reshape(3, 3)

        if tf_crop_render is None:
            tf_crop_render = tf_from_pose_box3d(pose_t, K_t, mesh_diameter, self.input_resize, self.crop_ratio)
        if tf_crop_query is None:
            tf_crop_query = tf_crop_render

        K_render = torch.bmm(tf_crop_render, K_t.unsqueeze(0))
        rendered = self.renderer.render_batch(p3d_mesh, pose_t, K_render, self.input_resize, return_normals=False)
        rgbA = rendered["rgb"] / 255.0
        xyzA = rendered["xyz_map"]

        rgb_q = torch.as_tensor(rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
        rgbB = kornia.geometry.transform.warp_perspective(
            rgb_q, tf_crop_query, dsize=self.input_resize, mode="bilinear", align_corners=False
        )
        rgbB = rgbB / 255.0

        if modality == "rgb_only":
            xyzB = torch.zeros_like(xyzA)
        else:
            xyz_in = xyz_map.copy()
            if modality == "rgbd_noisy":
                if rng is None:
                    rng = np.random.default_rng(0)
                valid = xyz_in[..., 2] > 1e-4
                noise = rng.normal(0.0, noise_std_m, size=xyz_in[..., 2].shape).astype(np.float32)
                drop = rng.random(size=xyz_in[..., 2].shape) < drop_prob
                z_new = np.where(valid & (~drop), np.clip(xyz_in[..., 2] + noise, 0.05, 10.0), 0.0)
                scale = np.where(valid & (xyz_in[..., 2] > 1e-4), z_new / np.maximum(xyz_in[..., 2], 1e-6), 0.0)
                xyz_in = xyz_in * scale[..., None]
            xyz_q = torch.as_tensor(xyz_in, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
            xyzB = kornia.geometry.transform.warp_perspective(
                xyz_q, tf_crop_query, dsize=self.input_resize, mode="nearest", align_corners=False
            )

        # Normalize XYZ exactly as FoundationPose PairH5Dataset.transform_depth_to_xyzmap
        radius = float(mesh_diameter) * 0.5
        center = pose_t[:, :3, 3].reshape(1, 3, 1, 1)

        invA = xyzA[:, 2:3] < 0.001
        xyzA_n = (xyzA - center) / radius
        invA = invA.expand(1, 3, -1, -1) | (torch.abs(xyzA_n) >= 2.0)
        xyzA_n = xyzA_n.masked_fill(invA, 0.0)

        if modality == "rgb_only":
            xyzB_n = torch.zeros_like(xyzA_n)
        else:
            invB = xyzB[:, 2:3] < 0.001
            xyzB_n = (xyzB - center) / radius
            invB = invB.expand(1, 3, -1, -1) | (torch.abs(xyzB_n) >= 2.0)
            xyzB_n = xyzB_n.masked_fill(invB, 0.0)

        A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
        B_in = torch.cat([rgbB, xyzB_n], dim=1).float()
        with torch.amp.autocast("cuda", enabled=True):
            out = self.model(A_in, B_in)

        trans_delta = out["trans"].float() * radius
        rot_aa = torch.tanh(out["rot"].float()) * self.rot_normalizer
        rot_mat_delta = so3_exp_map(rot_aa).permute(0, 2, 1)

        pose_out = pose_t.clone()
        pose_out[:, :3, 3] = pose_t[:, :3, 3] + trans_delta
        pose_out[:, :3, :3] = torch.bmm(rot_mat_delta, pose_t[:, :3, :3])

        return {
            "pose": pose_out[0].cpu().numpy(),
            "trans_delta": trans_delta[0].cpu().numpy(),
            "rot_aa": rot_aa[0].cpu().numpy(),
        }
