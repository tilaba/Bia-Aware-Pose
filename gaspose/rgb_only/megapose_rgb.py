"""
Zero-Panda3D Pure-PyTorch MegaPose-RGB Wrapper (Setting B: 100% Pure-RGB, ZERO Query Depth!):
  Loads official 2M-scene pretrained MegaPose-RGB checkpoints with strict=True:
    - Coarse  : coarse-rgb-906902141  (ResNet34, 9-ch = [query_rgb(3), render_rgb(3), render_normals(3)] -> 1 score)
    - Refiner : refiner-rgb-653307694 (ResNet34, 27-ch = [query_rgb(3), 4 x (render_rgb(3) + render_normals(3))] -> 9D pose)
  Works seamlessly with BOTH PyTorch3D (Oracle CAD) and SparseRGB3DGSObject (4/8-view RGB 3DGS)!
"""
import math
import os
from typing import Callable, Dict, Tuple

import kornia
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet34

from gaspose.rgb_only.eval_setting_b_rgb import estimate_monocular_t0


def compute_rotation_matrix_from_ortho6d(poses: torch.Tensor) -> torch.Tensor:
    """Exact MegaPose/CosyPose 6D Gram-Schmidt rotation decoding."""
    x_raw = poses[..., 0:3]
    y_raw = poses[..., 3:6]
    x = x_raw / torch.norm(x_raw, p=2, dim=-1, keepdim=True).clamp(min=1e-6)
    z = torch.cross(x, y_raw, dim=-1)
    z = z / torch.norm(z, p=2, dim=-1, keepdim=True).clamp(min=1e-6)
    y = torch.cross(z, x, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def pose_update_megapose(
    TCO: torch.Tensor,
    K_crop: torch.Tensor,
    pose_outputs: torch.Tensor,
) -> torch.Tensor:
    """Exact MegaPose pose_update_with_reference_point (tOR = 0 -> tCR = TCO[:, :3, 3])."""
    dR = compute_rotation_matrix_from_ortho6d(pose_outputs[:, 0:6].float())
    vxvyvz = pose_outputs[:, 6:9].float()
    tCR = TCO[:, :3, 3]
    zsrc = tCR[:, 2:3]
    vz = vxvyvz[:, 2:3].clamp(0.2, 5.0)
    ztgt = (vz * zsrc).clamp(0.15, 4.0)
    vxvy = vxvyvz[:, :2]
    fxfy = K_crop[:, [0, 1], [0, 1]]
    xsrcysrc = tCR[:, :2]
    tCR_out = torch.cat(
        [((vxvy / fxfy) + (xsrcysrc / zsrc.clamp(min=1e-4))) * ztgt, ztgt],
        dim=-1,
    )
    TCO_out = TCO.clone()
    TCO_out[:, :3, 3] = tCR_out
    TCO_out[:, :3, :3] = torch.bmm(dR, TCO[:, :3, :3])
    return TCO_out


def make_front_3views(TCO: torch.Tensor) -> torch.Tensor:
    """
    Exact MegaPose `TCO+front_3views` (4 views per pose):
      View 0: TCO itself
      View 1: Look-at tCR from camera origin [0, 0, 0]
      View 2: Look-at tCR from [+r, 0, 0] (camera right, 45 deg)
      View 3: Look-at tCR from [-r, 0, 0] (camera left, 45 deg)
    Returns TCV_O of shape (B, 4, 4, 4) in OpenCV camera convention (+X right, +Y down, +Z forward).
    """
    B = TCO.shape[0]
    device = TCO.device
    tCR = TCO[:, :3, 3]  # (B, 3)
    rad = tCR.norm(dim=-1, keepdim=True).clamp(min=0.1)  # (B, 1)

    # OpenCV camera positions relative to cam0
    cam_offsets = torch.stack(
        [
            torch.zeros_like(tCR),
            torch.cat([rad, torch.zeros_like(rad), torch.zeros_like(rad)], dim=-1),
            torch.cat([-rad, torch.zeros_like(rad), torch.zeros_like(rad)], dim=-1),
        ],
        dim=1,
    )  # (B, 3, 3)

    # Build OpenCV look-at transform TC0_CV for each of the 3 views
    # In OpenCV: +Z points from cam_pos toward tCR, +Y is down (~[0, 1, 0]), +X = cross(up_down, +Z) -> right
    up_down = torch.tensor([0.0, 1.0, 0.0], device=device).view(1, 1, 3).expand(B, 3, 3)
    z_axis = tCR.unsqueeze(1) - cam_offsets
    z_axis = z_axis / z_axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    x_axis = torch.cross(up_down, z_axis, dim=-1)
    x_axis = x_axis / x_axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    y_axis = torch.cross(z_axis, x_axis, dim=-1)  # points down (+Y in OpenCV)

    # R_C0_CV has columns [x_axis, y_axis, z_axis], t_C0_CV = cam_offsets
    R_C0_CV = torch.stack([x_axis, y_axis, z_axis], dim=-1)  # (B, 3, 3, 3)
    # Invert rigid transform: R_CV_C0 = R_C0_CV^T, t_CV_C0 = -R_CV_C0 @ cam_offsets
    R_CV_C0 = R_C0_CV.transpose(-1, -2)
    t_CV_C0 = -torch.matmul(R_CV_C0, cam_offsets.unsqueeze(-1)).squeeze(-1)

    T_CV_C0 = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, 3, 1, 1)
    T_CV_C0[:, :, :3, :3] = R_CV_C0
    T_CV_C0[:, :, :3, 3] = t_CV_C0

    T_views_3 = torch.matmul(T_CV_C0, TCO.unsqueeze(1))  # (B, 3, 4, 4)
    return torch.cat([TCO.unsqueeze(1), T_views_3], dim=1)  # (B, 4, 4, 4)


def megapose_crop_tf(
    poses: torch.Tensor,
    K: torch.Tensor,
    d_obj: float,
    out_size: Tuple[int, int] = (240, 320),
    lamb: float = 1.4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MegaPose DeepIM-style 4:3 crop homography centered on projected object origin tCR:
      returns (tf_crop (B, 3, 3), K_crop (B, 3, 3)).
    """
    device = poses.device
    B = poses.shape[0]
    H_out, W_out = float(out_size[0]), float(out_size[1])
    aspect = W_out / H_out  # 4/3

    t = poses[:, :3, 3]
    z = t[:, 2].clamp(min=0.1)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    uc = fx * t[:, 0] / z + cx
    vc = fy * t[:, 1] / z + cy

    # Projected half-size of object diameter * lamb
    half_h = (0.5 * d_obj * lamb * fy / z).clamp(min=12.0)
    half_w = half_h * aspect

    left = uc - half_w
    top = vc - half_h
    sx = W_out / (2.0 * half_w)
    sy = H_out / (2.0 * half_h)

    tf = torch.zeros((B, 3, 3), dtype=torch.float32, device=device)
    tf[:, 0, 0] = sx
    tf[:, 1, 1] = sy
    tf[:, 0, 2] = -left * sx
    tf[:, 1, 2] = -top * sy
    tf[:, 2, 2] = 1.0

    K_crop = torch.bmm(tf, K.unsqueeze(0).expand(B, -1, -1))
    return tf, K_crop


class MegaPoseCoarseNet(nn.Module):
    """Exact state_dict match for official MegaPose `coarse-rgb-906902141` (220 keys, strict=True)."""

    def __init__(self):
        super().__init__()
        res = resnet34(weights=None)
        res.conv1 = nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
        res.fc = nn.Linear(512, 512, bias=True)
        # Official checkpoint nests ResNet under `backbone.backbone.*` and Linear under `backbone.head.0.*`
        self.backbone = nn.Module()
        self.backbone.backbone = res
        self.backbone.head = nn.Sequential(nn.Linear(512, 1, bias=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone.backbone(x)
        return self.backbone.head(feat).squeeze(-1)

    def forward_until_layer1(self, x: torch.Tensor) -> torch.Tensor:
        b = self.backbone.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        return x  # (B, 64, 60, 80)

    def forward_from_layer1(self, f1: torch.Tensor) -> torch.Tensor:
        b = self.backbone.backbone
        x = b.layer2(f1)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        x = torch.flatten(x, 1)
        feat = b.fc(x)
        return self.backbone.head(feat).squeeze(-1)


class MegaPoseRefinerNet(nn.Module):
    """Exact state_dict match for official MegaPose `refiner-rgb-653307694` (220 keys, strict=True)."""

    def __init__(self):
        super().__init__()
        res = resnet34(weights=None)
        res.conv1 = nn.Conv2d(27, 64, kernel_size=7, stride=2, padding=3, bias=False)
        res.fc = nn.Linear(512, 512, bias=True)
        self.backbone = res
        self.pose_fc = nn.Linear(512, 9, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pose_fc(self.backbone(x))

    def forward_until_layer1(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        return x  # (B, 64, H/4, W/4) = (B, 64, 60, 80)

    def forward_from_layer1(self, f1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone.layer2(f1)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        feat = self.backbone.fc(x)  # (B, 512)
        return self.pose_fc(feat), feat


def format_megapose_normals(normal_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Convert camera-frame unit normals (B, 3, H, W) in [-1, 1] to MegaPose [0, 1] normal image
    (0.5 * n + 0.5 on foreground, 0 on background).
    """
    # MegaPose Panda3D camera normals: +X right, +Y up, +Z toward camera -> flip Y and Z from OpenCV
    n_gl = torch.stack([normal_map[:, 0], -normal_map[:, 1], -normal_map[:, 2]], dim=1)
    n_01 = (0.5 * n_gl + 0.5).clamp(0.0, 1.0)
    return n_01 * mask.float()


def init_poses_from_bbox_3dpts(pts_obj: np.ndarray, rot_grid: np.ndarray, mask_q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Exact MegaPose-style per-rotation t0 init: project 2nd-98th pct 3D proxy coords to match 2D query bbox."""
    ys, xs = np.nonzero(mask_q > 0)
    if len(xs) == 0:
        M = len(rot_grid)
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], M, axis=0)
        poses[:, :3, :3] = rot_grid
        poses[:, 2, 3] = 0.85
        return poses
    u_c, v_c = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    w_q, h_q = max(float(xs.max() - xs.min()), 8.0), max(float(ys.max() - ys.min()), 8.0)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    M = len(rot_grid)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], M, axis=0)
    for i in range(M):
        R = rot_grid[i]
        p_rot = pts_obj @ R.T
        wx = max(float(np.percentile(p_rot[:, 0], 98) - np.percentile(p_rot[:, 0], 2)), 0.02)
        wy = max(float(np.percentile(p_rot[:, 1], 98) - np.percentile(p_rot[:, 1], 2)), 0.02)
        tz = float(np.clip(0.5 * (fx * wx / w_q + fy * wy / h_q), 0.30, 2.50))
        poses[i, :3, :3] = R
        poses[i, :3, 3] = [(u_c - cx) * tz / fx, (v_c - cy) * tz / fy, tz]
    return poses


class MegaPoseRGBPipeline:
    """End-to-end Pure-RGB MegaPose Pipeline (Coarse + 5-iter Refiner, ZERO query depth!)."""

    def __init__(
        self,
        ckpt_root: str = "/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_rgb",
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.render_size = (240, 320)

        self.coarse = MegaPoseCoarseNet().to(self.device)
        c_sd = torch.load(os.path.join(ckpt_root, "coarse", "checkpoint.pth.tar"), map_location=self.device, weights_only=False)
        self.coarse.load_state_dict(c_sd["state_dict"] if "state_dict" in c_sd else c_sd, strict=True)
        self.coarse.eval()

        self.refiner = MegaPoseRefinerNet().to(self.device)
        r_sd = torch.load(os.path.join(ckpt_root, "refiner", "checkpoint.pth.tar"), map_location=self.device, weights_only=False)
        self.refiner.load_state_dict(r_sd["state_dict"] if "state_dict" in r_sd else r_sd, strict=True)
        self.refiner.eval()

    @torch.no_grad()
    def score_coarse_hypotheses(
        self,
        render_fn: Callable,
        poses: torch.Tensor,
        rgb_q: np.ndarray,
        K_t: torch.Tensor,
        d_obj: float,
        chunk: int = 32,
    ) -> torch.Tensor:
        """Score M coarse hypotheses with official MegaPose CoarseNet (9-ch: query_rgb + render_rgb + render_normals)."""
        M = poses.shape[0]
        rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0) / 255.0
        scores = []
        for s in range(0, M, chunk):
            e = min(s + chunk, M)
            p_sub = poses[s:e]
            tf, K_crop = megapose_crop_tf(p_sub, K_t, d_obj, out_size=self.render_size, lamb=1.4)
            q_crop = kornia.geometry.transform.warp_perspective(
                rgb_qt.expand(e - s, -1, -1, -1), tf, dsize=self.render_size, mode="bilinear", align_corners=False
            )
            ren = render_fn(p_sub, K_crop, self.render_size, True)
            r_rgb = ren["rgb"] / 255.0
            r_nrm = format_megapose_normals(ren["normal_map"], ren["mask"])
            x = torch.cat([q_crop, r_rgb, r_nrm], dim=1)
            with torch.amp.autocast("cuda", enabled=True):
                sc = self.coarse(x).float()
            scores.append(sc)
        return torch.cat(scores, dim=0)

    @torch.no_grad()
    def refine_poses(
        self,
        render_fn: Callable,
        poses_init: torch.Tensor,
        rgb_q: np.ndarray,
        K_t: torch.Tensor,
        d_obj: float,
        n_iters: int = 5,
    ) -> torch.Tensor:
        """Run n_iters of official MegaPose-RGB 4-view Refiner (27-ch, ZERO query depth!)."""
        poses = poses_init.clone()
        B = poses.shape[0]
        rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0) / 255.0

        for _ in range(n_iters):
            tf0, K_crop0 = megapose_crop_tf(poses, K_t, d_obj, out_size=self.render_size, lamb=1.4)
            q_crop = kornia.geometry.transform.warp_perspective(
                rgb_qt.expand(B, -1, -1, -1), tf0, dsize=self.render_size, mode="bilinear", align_corners=False
            )
            # Generate 4 multiview poses (TCO + front_3views)
            TCV_O = make_front_3views(poses)  # (B, 4, 4, 4)
            TCV_flat = TCV_O.reshape(B * 4, 4, 4)
            _, KV_flat = megapose_crop_tf(TCV_flat, K_t, d_obj, out_size=self.render_size, lamb=1.4)
            # View 0 strictly uses K_crop0
            KV_4 = KV_flat.reshape(B, 4, 3, 3)
            KV_4[:, 0] = K_crop0
            KV_flat = KV_4.reshape(B * 4, 3, 3)

            ren = render_fn(TCV_flat, KV_flat, self.render_size, True)
            r_rgb = (ren["rgb"] / 255.0).reshape(B, 4, 3, self.render_size[0], self.render_size[1])
            r_nrm = format_megapose_normals(ren["normal_map"], ren["mask"]).reshape(B, 4, 3, self.render_size[0], self.render_size[1])
            renders = torch.cat([r_rgb, r_nrm], dim=2).reshape(B, 24, self.render_size[0], self.render_size[1])

            x = torch.cat([q_crop, renders], dim=1)  # (B, 27, 240, 320)
            with torch.amp.autocast("cuda", enabled=True):
                pose_out = self.refiner(x)
            poses = pose_update_megapose(poses, K_crop0, pose_out)
        return poses

    @torch.no_grad()
    def estimate_pose(
        self,
        render_fn: Callable,
        rgb_q: np.ndarray,
        mask_q: np.ndarray,
        K: np.ndarray,
        d_obj: float,
        rot_grid: np.ndarray,
        top_k: int = 5,
        n_iters: int = 5,
    ) -> np.ndarray:
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device)
        t0 = estimate_monocular_t0(mask_q, K, d_obj)
        M = len(rot_grid)
        poses_all = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(M, 1, 1)
        poses_all[:, :3, :3] = torch.from_numpy(rot_grid).to(self.device)
        poses_all[:, :3, 3] = torch.from_numpy(t0).to(self.device).unsqueeze(0)

        sc = self.score_coarse_hypotheses(render_fn, poses_all, rgb_q, K_t, d_obj)
        top_idx = torch.topk(sc, k=min(top_k, M)).indices
        poses_ref = self.refine_poses(render_fn, poses_all[top_idx], rgb_q, K_t, d_obj, n_iters=n_iters)
        sc_final = self.score_coarse_hypotheses(render_fn, poses_ref, rgb_q, K_t, d_obj)
        best_i = int(sc_final.argmax().item())
        return poses_ref[best_i].cpu().numpy()
