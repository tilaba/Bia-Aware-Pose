"""
On-the-fly GPU synthetic occluded training batch generator from GSO CAD meshes
(/home/yluo/datasplace/gso_train) using PyTorch3D.
Generates:
  - Random camera-frame T_gt and perturbed T_init
  - Synthetic foreground occluders (covering 0-70% of object silhouette) on query RGB & depth
  - Exact GT amodal support values h_gt(d_k) from unoccluded GT silhouette
  - Two randomly jittered gauge crops A_1, A_2 (+-15% shift, +-0.25 log-scale) for L_gauge.
"""
import glob
import math
import os
from typing import Dict, List, Tuple

import kornia
import numpy as np
import torch
import trimesh
from pytorch3d.transforms import so3_exp_map

from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.models.gfc_module import GFCModule, orig_support_to_crop_norm


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random SO(3) matrix via QR decomposition."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


class GSOSyntheticBatchGenerator:
    def __init__(
        self,
        gso_root: str = "/home/yluo/datasplace/gso_train",
        max_objects: int = 80,
        crop_size: Tuple[int, int] = (160, 160),
        crop_ratio: float = 1.2,
        img_size: Tuple[int, int] = (480, 640),
        device: str = "cuda",
        seed: int = 42,
    ):
        self.device = torch.device(device)
        self.crop_size = crop_size
        self.crop_ratio = crop_ratio
        self.H_img, self.W_img = img_size
        self.rng = np.random.default_rng(seed)
        self.renderer = PyTorch3DMeshRenderer(device=device)
        self.gfc = GFCModule(crop_size=crop_size, crop_ratio=crop_ratio)

        # Standard tabletop camera intrinsics (matching BOP PrimeSense/LM)
        self.K_base = torch.tensor(
            [[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=self.device,
        )

        obj_paths = sorted(glob.glob(os.path.join(gso_root, "*.obj")))
        if not obj_paths:
            raise FileNotFoundError(f"No .obj files found in {gso_root}")
        self.rng.shuffle(obj_paths)
        obj_paths = obj_paths[:max_objects]

        self.objects = []
        for idx, p in enumerate(obj_paths):
            try:
                mesh = trimesh.load(p, force="mesh")
                if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 20 or len(mesh.faces) < 20:
                    continue
                # Center mesh and ensure tabletop scale in meters [0.08, 0.28]
                verts = np.asarray(mesh.vertices, dtype=np.float64)
                verts = verts - 0.5 * (verts.max(axis=0) + verts.min(axis=0))
                diam = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
                if diam < 1e-4:
                    continue
                if diam > 0.40 or diam < 0.05:
                    target_d = float(self.rng.uniform(0.10, 0.24))
                    verts = verts * (target_d / diam)
                    diam = target_d
                mesh.vertices = verts
                p3d_mesh = self.renderer.prepare_mesh(idx, mesh)
                self.objects.append({"p3d_mesh": p3d_mesh, "diameter": diam, "name": os.path.basename(p)})
            except Exception:
                continue
        if not self.objects:
            raise RuntimeError(f"Failed to load any GSO meshes from {gso_root}")
        print(f"[GSO] Loaded {len(self.objects)} GSO CAD meshes into GPU cache.")

    def _jitter_bbox_xyxy(self, b_xyxy: torch.Tensor, shift_frac: float = 0.15, log_scale_std: float = 0.25) -> torch.Tensor:
        """Sample random gauge jitter around bbox: +-15% shift, +-0.25 log-scale (PDF Section 3)."""
        B = b_xyxy.shape[0]
        device = b_xyxy.device
        cx = 0.5 * (b_xyxy[:, 0] + b_xyxy[:, 2])
        cy = 0.5 * (b_xyxy[:, 1] + b_xyxy[:, 3])
        w = (b_xyxy[:, 2] - b_xyxy[:, 0]).clamp(min=12.0)
        h = (b_xyxy[:, 3] - b_xyxy[:, 1]).clamp(min=12.0)

        dx = (torch.rand(B, device=device) * 2.0 - 1.0) * shift_frac * w
        dy = (torch.rand(B, device=device) * 2.0 - 1.0) * shift_frac * h
        dlog_s = (torch.rand(B, device=device) * 2.0 - 1.0) * log_scale_std
        sc = torch.exp(dlog_s)

        nw = (w * sc).clamp(min=10.0)
        nh = (h * sc).clamp(min=10.0)
        ncx = cx + dx
        ncy = cy + dy
        return torch.stack([ncx - 0.5 * nw, ncy - 0.5 * nh, ncx + 0.5 * nw, ncy + 0.5 * nh], dim=-1)

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        support_dirs: torch.Tensor,
        p_occlude: float = 0.75,
        p_rgb_only: float = 0.20,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate a batch of size `batch_size` from a randomly chosen GSO object (fast single-mesh GPU batching!).
        Returns tensors ready for GASPoseNet + GASPoseLoss (A1, B1, A2, B2, pose_init, pose_gt, h_gt_crop1, ...).
        """
        obj = self.objects[int(self.rng.integers(0, len(self.objects)))]
        p3d_mesh = obj["p3d_mesh"]
        d_obj = float(obj["diameter"])
        radius = 0.5 * d_obj
        B = batch_size
        device = self.device

        # 1. Sample random GT poses in front of camera
        T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
        for i in range(B):
            T_gt[i, :3, :3] = torch.from_numpy(random_rotation_matrix(self.rng)).to(device)
            z = float(self.rng.uniform(0.55, 1.35))
            x = float(self.rng.uniform(-0.22, 0.22)) * z
            y = float(self.rng.uniform(-0.16, 0.16)) * z
            T_gt[i, :3, 3] = torch.tensor([x, y, z], dtype=torch.float32, device=device)

        # 2. Sample perturbed pose_init around T_gt (matching FoundationPose refiner training distribution)
        aa_pert = torch.randn(B, 3, device=device) * math.radians(10.0)
        aa_pert = aa_pert.clamp(-0.32, 0.32)
        dR_pert = so3_exp_map(aa_pert)
        dt_pert = (torch.randn(B, 3, device=device) * (0.12 * d_obj)).clamp(-0.35 * d_obj, 0.35 * d_obj)
        T_init = T_gt.clone()
        T_init[:, :3, :3] = torch.bmm(dR_pert, T_gt[:, :3, :3])
        T_init[:, :3, 3] = T_gt[:, :3, 3] + dt_pert

        K_batch = self.K_base.unsqueeze(0).expand(B, -1, -1)

        # 3. Render GT view at half-res (240x320) to get exact amodal bbox & exact GT support h_gt(d_k)
        H_s, W_s = self.H_img // 2, self.W_img // 2
        K_s = K_batch.clone()
        K_s[:, 0, :] *= 0.5
        K_s[:, 1, :] *= 0.5
        ren_gt = self.renderer.render_batch(p3d_mesh, T_gt, K_s, (H_s, W_s), return_normals=False)
        msk_gt = ren_gt["mask"][:, 0]  # (B, H_s, W_s)

        # Compute exact GT amodal support h_orig (B, K) and GT amodal bbox (B, 4) in full-image pixels
        vs, us = torch.meshgrid(
            torch.arange(H_s, device=device, dtype=torch.float32) * 2.0,
            torch.arange(W_s, device=device, dtype=torch.float32) * 2.0,
            indexing="ij",
        )
        uv_grid = torch.stack([us, vs], dim=-1).reshape(-1, 2)  # (M, 2)
        scores_all = torch.matmul(uv_grid, support_dirs.T)      # (M, K)
        msk_flat = msk_gt.reshape(B, -1)                        # (B, M)

        h_gt_orig = torch.zeros((B, support_dirs.shape[0]), dtype=torch.float32, device=device)
        b_gt_xyxy = torch.zeros((B, 4), dtype=torch.float32, device=device)
        for i in range(B):
            mi = msk_flat[i]
            if int(mi.sum()) < 5:
                b_gt_xyxy[i] = torch.tensor([240.0, 180.0, 400.0, 300.0], device=device)
                continue
            pts_uv = uv_grid[mi]
            h_gt_orig[i] = scores_all[mi].max(dim=0)[0]
            b_gt_xyxy[i, 0] = pts_uv[:, 0].min()
            b_gt_xyxy[i, 1] = pts_uv[:, 1].min()
            b_gt_xyxy[i, 2] = pts_uv[:, 0].max()
            b_gt_xyxy[i, 3] = pts_uv[:, 1].max()

        # 4. Sample two jittered gauge crops A_1, A_2 around b_gt_xyxy
        b1 = self._jitter_bbox_xyxy(b_gt_xyxy, shift_frac=0.15, log_scale_std=0.25)
        b2 = self._jitter_bbox_xyxy(b_gt_xyxy, shift_frac=0.15, log_scale_std=0.25)
        tf1 = self.gfc.bbox_xyxy_to_tf(b1)
        tf2 = self.gfc.bbox_xyxy_to_tf(b2)

        def build_pair_for_tf(tf_crop: torch.Tensor):
            K_eff = torch.bmm(tf_crop, K_batch)
            renA = self.renderer.render_batch(p3d_mesh, T_init, K_eff, self.crop_size, return_normals=False)
            renB = self.renderer.render_batch(p3d_mesh, T_gt, K_eff, self.crop_size, return_normals=False)

            rgbA = renA["rgb"] / 255.0
            xyzA = renA["xyz_map"]

            rgbB = renB["rgb"] / 255.0
            xyzB = renB["xyz_map"]
            mskB = renB["mask"]  # (B, 1, H, W)

            # Random background clutter on query B where background is empty
            bg_color = torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1
            bg_noise = torch.randn_like(rgbB) * 0.05
            rgbB = torch.where(mskB, rgbB, (bg_color + bg_noise).clamp(0.0, 1.0))

            # Synthetic foreground occlusion on query B (random rectangle covering 15%-65% of crop!)
            Hc, Wc = self.crop_size
            for i in range(B):
                if self.rng.random() < p_occlude:
                    occ_w = int(self.rng.integers(Wc // 5, int(Wc * 0.65)))
                    occ_h = int(self.rng.integers(Hc // 5, int(Hc * 0.65)))
                    x0 = int(self.rng.integers(0, Wc - occ_w + 1))
                    y0 = int(self.rng.integers(0, Hc - occ_h + 1))
                    occ_col = torch.rand((3, 1, 1), device=device)
                    rgbB[i, :, y0 : y0 + occ_h, x0 : x0 + occ_w] = occ_col
                    # Closer occluder depth (shifts z closer by 0.15m -> clipped or occluding)
                    xyzB[i, :, y0 : y0 + occ_h, x0 : x0 + occ_w] = 0.0

            # Depth noise + dropout + occasional RGB-only
            z_noise = torch.randn_like(xyzB[:, 2:3]) * 0.004
            xyzB = xyzB + torch.cat([torch.zeros_like(z_noise), torch.zeros_like(z_noise), z_noise], dim=1) * mskB.float()
            drop_mask = (torch.rand((B, 1, Hc, Wc), device=device) < 0.08)
            xyzB = xyzB.masked_fill(drop_mask.expand(-1, 3, -1, -1), 0.0)

            for i in range(B):
                if self.rng.random() < p_rgb_only:
                    xyzB[i] = 0.0

            # Normalize XYZ exactly like FoundationPose
            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = (xyzA - center) / radius
            invA = invA.expand(B, 3, -1, -1) | (torch.abs(xyzA_n) >= 2.0)
            xyzA_n = xyzA_n.masked_fill(invA, 0.0)

            invB = xyzB[:, 2:3] < 0.001
            xyzB_n = (xyzB - center) / radius
            invB = invB.expand(B, 3, -1, -1) | (torch.abs(xyzB_n) >= 2.0)
            xyzB_n = xyzB_n.masked_fill(invB, 0.0)

            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
            B_in = torch.cat([rgbB, xyzB_n], dim=1).float()
            h_gt_crop = orig_support_to_crop_norm(h_gt_orig, tf_crop, support_dirs, self.crop_size)
            return A_in, B_in, h_gt_crop

        A1, B1, h_gt_crop1 = build_pair_for_tf(tf1)
        A2, B2, _ = build_pair_for_tf(tf2)

        return {
            "A1": A1,
            "B1": B1,
            "A2": A2,
            "B2": B2,
            "pose_init": T_init,
            "pose_gt": T_gt,
            "h_gt_crop1": h_gt_crop1,
            "mesh_diameters": torch.full((B,), d_obj, dtype=torch.float32, device=device),
        }
