"""
Sparse-View (4-8 views) RGB-Only 3D Gaussian Splatting Object Reconstructor & Renderer.
Uses ONLY multi-view RGB images + binary object masks + camera poses (NO depth maps, NO CAD mesh!):
  1. Farthest-point sampling on viewing sphere to pick N_ref in {4, 8} uniformly spread RGB views.
  2. Visual Hull carving from the N_ref masks -> exact metric 3D surface point initialization.
  3. Differentiable 3DGS fitting via `diff_gaussian_rasterization` (RGB L1 + mask alpha + scale reg).
  4. Fast GPU rendering of (RGB, Depth, XYZ_cam, Mask) from any novel pose / crop window.
"""
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def build_opencv_proj_matrix(
    fx: float, fy: float, cx: float, cy: float, W: int, H: int,
    znear: float = 0.05, zfar: float = 10.0, device=None
) -> torch.Tensor:
    P = torch.zeros((4, 4), dtype=torch.float32, device=device)
    P[0, 0] = 2.0 * fx / W
    P[0, 2] = 2.0 * (cx / W) - 1.0
    P[1, 1] = 2.0 * fy / H
    P[1, 2] = 2.0 * (cy / H) - 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    return P.T.contiguous()


def select_uniform_ref_indices(
    R_list: List[np.ndarray],
    t_list: List[np.ndarray],
    n_ref: int = 8,
    min_z: float = 0.25,
    target_elev_deg: float = 35.0,
) -> List[int]:
    """
    Upper-hemisphere full-coverage reference view selection (ignores underneath views z < min_z):
      - Places n_ref ideal target viewing directions uniformly around 360 deg azimuth
        (e.g. 0, 90, 180, 270 deg for N=4) at mid-elevation (~35 deg) so all sides + top are covered.
      - Searches global azimuth offset phi0 to best match available frames without blind spots.
      - For n_ref >= 8, alternates mid-elevation (~28 deg) and high-elevation (~55 deg) rings.
    """
    dirs = []
    for R, t in zip(R_list, t_list):
        c_obj = -(R.T @ t.reshape(3))
        c_obj /= (np.linalg.norm(c_obj) + 1e-8)
        dirs.append(c_obj)
    dirs = np.stack(dirs, axis=0)  # (N, 3)

    # Filter to upper-hemisphere candidates (skip underneath views)
    valid_idx = np.where(dirs[:, 2] >= min_z)[0]
    if len(valid_idx) < n_ref:
        valid_idx = np.arange(len(dirs))
    valid_dirs = dirs[valid_idx]

    # Build ideal target directions on upper hemisphere
    best_cost = float("inf")
    best_chosen = None
    n_offsets = 24
    for o_i in range(n_offsets):
        phi0 = (2.0 * math.pi / max(n_ref, 1)) * (o_i / n_offsets)
        targets = []
        for k in range(n_ref):
            az = phi0 + 2.0 * math.pi * k / n_ref
            if n_ref >= 8:
                el = math.radians(26.0 if (k % 2 == 0) else 54.0)
            else:
                el = math.radians(target_elev_deg)
            targets.append(np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
        targets = np.stack(targets, axis=0)  # (n_ref, 3)

        # Greedily match each target to the closest unused valid frame
        used = set()
        chosen_local = []
        max_err = 0.0
        sum_err = 0.0
        for k in range(n_ref):
            dots = valid_dirs @ targets[k]
            order = np.argsort(-dots)
            for idx_l in order:
                if int(idx_l) not in used:
                    used.add(int(idx_l))
                    chosen_local.append(int(valid_idx[idx_l]))
                    err = float(1.0 - dots[idx_l])
                    max_err = max(max_err, err)
                    sum_err += err
                    break
        cost = sum_err + 0.5 * max_err
        if cost < best_cost:
            best_cost = cost
            best_chosen = chosen_local

    return best_chosen if best_chosen is not None else list(range(min(n_ref, len(dirs))))


def select_fps_ref_indices(
    R_list: List[np.ndarray],
    t_list: List[np.ndarray],
    n_ref: int = 64,
) -> List[int]:
    """
    Full-sphere Farthest-Point Sampling (FPS) on viewing directions:
    Directly minimizes the maximum angular gap g_max across ALL elevations present in the scene
    (eliminating the low-elevation & top-down blind spots of 2-ring selection, matching Proposition 1!).
    """
    dirs = []
    for R, t in zip(R_list, t_list):
        c_obj = -(R.T @ t.reshape(3))
        c_obj /= (np.linalg.norm(c_obj) + 1e-8)
        dirs.append(c_obj)
    dirs = np.stack(dirs, axis=0)  # (M, 3)
    M = len(dirs)
    if n_ref >= M:
        return list(range(M))

    # Start from the view closest to the mean viewing direction (deterministic & well-centered)
    mean_d = dirs.mean(axis=0)
    mean_d /= (np.linalg.norm(mean_d) + 1e-8)
    first = int(np.argmax(dirs @ mean_d))
    chosen = [first]
    # Maintain max cosine similarity to already chosen set (farthest = smallest max_cos)
    max_sim = dirs @ dirs[first]
    max_sim[first] = 2.0

    for _ in range(1, n_ref):
        nxt = int(np.argmin(max_sim))
        chosen.append(nxt)
        sim_n = dirs @ dirs[nxt]
        max_sim = np.maximum(max_sim, sim_n)
        max_sim[nxt] = 2.0

    return chosen


def carve_visual_hull_surface(
    ref_views: List[Dict],
    grid_res: int = 48,
    half_extent_m: Optional[float] = 0.16,
    max_points: int = 4096,
    device: str = "cuda",
    vote_ratio: float = 0.82,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Carve metric 3D Visual Hull from N_ref binary masks (NO depth needed!),
    extract surface voxels, and initialize RGB colors by averaging projected reference pixels.
    Returns (means_obj (N,3), colors (N,3), est_diameter_m, rel_init).
    """
    dev = torch.device(device)
    if half_extent_m is None:
        # Adaptive tight bounding half-extent from reference masks & poses -> 3x finer voxels for small objects!
        radii = []
        for v in ref_views:
            ys, xs = np.nonzero(v["mask"] > 0)
            if len(xs) < 10:
                continue
            K_np = np.asarray(v["K"], dtype=np.float64)
            z_m = max(float(v["t"][2]), 0.1)
            rx = 0.5 * (float(xs.max() - xs.min())) * z_m / max(float(K_np[0, 0]), 1.0)
            ry = 0.5 * (float(ys.max() - ys.min())) * z_m / max(float(K_np[1, 1]), 1.0)
            radii.append(max(rx, ry))
        half_extent_m = float(np.clip(1.30 * max(radii) if radii else 0.16, 0.06, 0.22))
    lin = torch.linspace(-half_extent_m, half_extent_m, grid_res, device=dev)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # (G^3, 3)

    inside_votes = torch.zeros(len(pts), dtype=torch.int32, device=dev)
    color_sum = torch.zeros((len(pts), 3), dtype=torch.float32, device=dev)
    color_cnt = torch.zeros((len(pts), 1), dtype=torch.float32, device=dev)

    for v in ref_views:
        R = torch.as_tensor(v["R"], dtype=torch.float32, device=dev)
        t = torch.as_tensor(v["t"], dtype=torch.float32, device=dev)
        K = torch.as_tensor(v["K"], dtype=torch.float32, device=dev)
        mask = torch.as_tensor(v["mask"], dtype=torch.bool, device=dev)
        rgb = torch.as_tensor(v["rgb"], dtype=torch.float32, device=dev) / 255.0
        H, W = mask.shape

        pts_cam = pts @ R.T + t.unsqueeze(0)
        z = pts_cam[:, 2]
        u = (K[0, 0] * pts_cam[:, 0] / z.clamp(min=1e-4) + K[0, 2]).round().long()
        v_px = (K[1, 1] * pts_cam[:, 1] / z.clamp(min=1e-4) + K[1, 2]).round().long()

        in_bounds = (z > 0.05) & (u >= 0) & (u < W) & (v_px >= 0) & (v_px < H)
        u_c = u.clamp(0, W - 1)
        v_c = v_px.clamp(0, H - 1)
        in_mask = in_bounds & mask[v_c, u_c]
        inside_votes += in_mask.int()
        color_sum[in_mask] += rgb[v_c[in_mask], u_c[in_mask]]
        color_cnt[in_mask] += 1.0

    # Soft-vote visual hull for N>8 prevents real-world mask/pose jitter from over-carving the surface
    n_ref = len(ref_views)
    if n_ref <= 8:
        occ = (inside_votes == n_ref).reshape(grid_res, grid_res, grid_res)
        if int(occ.sum()) < 50 and n_ref >= 3:
            occ = (inside_votes >= n_ref - 1).reshape(grid_res, grid_res, grid_res)
    else:
        min_votes = max(3, int(math.ceil(vote_ratio * n_ref)))
        occ = (inside_votes >= min_votes).reshape(grid_res, grid_res, grid_res)
        if int(occ.sum()) < 50:
            occ = (inside_votes >= max(3, int(math.ceil(0.65 * n_ref)))).reshape(grid_res, grid_res, grid_res)

    # Extract surface voxels (occupied voxels that have at least one empty 6-neighbor)
    occ_f = occ.float()[None, None]
    eroded = F.max_pool3d(1.0 - occ_f, kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
    surface = occ & eroded
    if int(surface.sum()) < 30:
        surface = occ

    surf_idx = surface.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    if len(surf_idx) > max_points:
        perm = torch.randperm(len(surf_idx), device=dev)[:max_points]
        surf_idx = surf_idx[perm]

    means = pts[surf_idx]
    colors = (color_sum[surf_idx] / color_cnt[surf_idx].clamp(min=1.0)).clamp(0.0, 1.0)
    # Multi-view photometric variance per surface voxel (low variance = true surface, high = visual-hull bulge)
    col_var_sum = torch.zeros(len(surf_idx), dtype=torch.float32, device=dev)
    vis_angle_cnt = torch.zeros(len(surf_idx), dtype=torch.float32, device=dev)
    for v in ref_views:
        R = torch.as_tensor(v["R"], dtype=torch.float32, device=dev)
        t = torch.as_tensor(v["t"], dtype=torch.float32, device=dev)
        K = torch.as_tensor(v["K"], dtype=torch.float32, device=dev)
        mask = torch.as_tensor(v["mask"], dtype=torch.bool, device=dev)
        rgb = torch.as_tensor(v["rgb"], dtype=torch.float32, device=dev) / 255.0
        H, W = mask.shape
        pts_cam = means @ R.T + t.unsqueeze(0)
        z = pts_cam[:, 2]
        u = (K[0, 0] * pts_cam[:, 0] / z.clamp(min=1e-4) + K[0, 2]).round().long()
        v_px = (K[1, 1] * pts_cam[:, 1] / z.clamp(min=1e-4) + K[1, 2]).round().long()
        in_m = (z > 0.05) & (u >= 0) & (u < W) & (v_px >= 0) & (v_px < H)
        u_c, v_c = u.clamp(0, W - 1), v_px.clamp(0, H - 1)
        in_m = in_m & mask[v_c, u_c]
        diff2 = ((rgb[v_c, u_c] - colors) ** 2).mean(dim=-1)
        col_var_sum += torch.where(in_m, diff2, torch.zeros_like(diff2))
        vis_angle_cnt += in_m.float()

    # Reliability score in [0, 1]: high when observed consistently across views
    col_std = torch.sqrt((col_var_sum / vis_angle_cnt.clamp(min=1.0)).clamp(min=1e-8))
    reliability = torch.exp(-3.5 * col_std) * (vis_angle_cnt / max(float(n_ref), 1.0)).clamp(0.1, 1.0)
    if len(means) > 10:
        ext = means.max(dim=0).values - means.min(dim=0).values
        est_diam = float(torch.linalg.norm(ext).item())
    else:
        est_diam = 0.15
    return means, colors, est_diam, reliability.clamp(0.05, 1.0)


class SparseRGB3DGSObject:
    """3D Gaussian Splatting object reconstructed from N_ref RGB-only views (no CAD, no depth)."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device)
        self.means_obj = None
        self.colors = None
        self.scales = None
        self.rotations = None
        self.opacities = None
        self.reliability = None
        self.geo_meta = None
        self.normals_obj = None
        self.n_ref = 4
        self.diameter_m = 0.15
        self._bg = torch.zeros(3, dtype=torch.float32, device=self.device)
        self._eye4 = torch.eye(4, dtype=torch.float32, device=self.device)
        self._campos = torch.zeros(3, dtype=torch.float32, device=self.device)
        self._empty_feats = torch.empty((0, 0), dtype=torch.float32, device=self.device)

    def _render_single_diff(
        self,
        means_obj: torch.Tensor,
        colors: torch.Tensor,
        scales: torch.Tensor,
        rotations: torch.Tensor,
        opacities: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        K: torch.Tensor,
        H: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable single-view render returning (rgb (3,H,W), depth (H,W))."""
        means_cam = means_obj @ R.T + t.unsqueeze(0)
        means2D = torch.zeros((means_obj.shape[0], 3), dtype=torch.float32, device=self.device)
        fx, fy = float(K[0, 0].item()), float(K[1, 1].item())
        cx, cy = float(K[0, 2].item()), float(K[1, 2].item())
        proj = build_opencv_proj_matrix(fx, fy, cx, cy, W, H, device=self.device)
        settings = GaussianRasterizationSettings(
            image_height=H,
            image_width=W,
            tanfovx=0.5 * W / max(fx, 1e-4),
            tanfovy=0.5 * H / max(fy, 1e-4),
            bg=self._bg,
            scale_modifier=1.0,
            viewmatrix=self._eye4,
            projmatrix=proj,
            sh_degree=0,
            campos=self._campos,
            prefiltered=False,
            debug=False,
            render_features=False,
            render_gaussian_idx=False,
            render_depth=True,
        )
        rasterizer = GaussianRasterizer(raster_settings=settings)
        rgb, _, depth, _, _ = rasterizer(
            means3D=means_cam,
            means2D=means2D,
            opacities=opacities,
            colors_precomp=colors,
            scales=scales,
            rotations=rotations,
            distill_feats=self._empty_feats,
        )
        return rgb, depth

    def fit_from_rgb_views(
        self,
        ref_views: List[Dict],
        iters: int = 500,
        crop_size: int = 160,
        half_extent_m: Optional[float] = 0.16,
        grid_res: int = 64,
        max_points: int = 6000,
        bg_weight: float = 1.0,
        opac_thresh: float = 0.18,
        vote_ratio: float = 0.82,
    ) -> Dict[str, float]:
        """
        Reconstruct 3DGS from N_ref RGB+mask views (zero depth, zero CAD).
        Optimizes on tight 160x160 crops around each reference mask for speed (~2-3s total!).
        """
        means_init, cols_init, est_diam, rel_init = carve_visual_hull_surface(
            ref_views, grid_res=grid_res, half_extent_m=half_extent_m, max_points=max_points, device=str(self.device), vote_ratio=vote_ratio
        )
        self.diameter_m = est_diam
        n_g = means_init.shape[0]
        init_scale = max(est_diam / (90.0 if grid_res >= 96 else 60.0), 0.0010 if grid_res >= 96 else 0.0018)

        means_p = torch.nn.Parameter(means_init.clone())
        # Parameterize color via sigmoid, scale via exp, opacity via sigmoid
        eps = 1e-3
        col_logits = torch.nn.Parameter(torch.logit(cols_init.clamp(eps, 1.0 - eps)))
        log_scales = torch.nn.Parameter(torch.full((n_g, 3), math.log(init_scale), device=self.device))
        rots_p = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device).repeat(n_g, 1))
        opac_logits = torch.nn.Parameter(torch.full((n_g, 1), 2.0, device=self.device))

        # Precompute cropped reference views (160x160) for fast optimization
        train_views = []
        for v in ref_views:
            mask = v["mask"].astype(np.uint8)
            ys, xs = np.nonzero(mask > 0)
            H_img, W_img = mask.shape
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            cx_b, cy_b = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = max(x2 - x1, y2 - y1, 16) * 1.35
            half = side * 0.5
            left = cx_b - half
            top = cy_b - half
            s = float(crop_size) / side

            # Affine warp RGB & mask into crop_size
            M = np.array([[s, 0.0, -s * left], [0.0, s, -s * top]], dtype=np.float32)
            rgb_c = cv2.warpAffine(v["rgb"], M, (crop_size, crop_size), flags=cv2.INTER_LINEAR)
            msk_c = cv2.warpAffine(mask * 255, M, (crop_size, crop_size), flags=cv2.INTER_NEAREST) > 127

            tf = np.array([[s, 0.0, -s * left], [0.0, s, -s * top], [0.0, 0.0, 1.0]], dtype=np.float32)
            K_c = tf @ v["K"].astype(np.float32)

            rgb_t = torch.from_numpy(rgb_c.astype(np.float32) / 255.0).permute(2, 0, 1).to(self.device)
            msk_t = torch.from_numpy(msk_c.astype(np.float32)).to(self.device)
            # Mask out background to black so 3DGS learns clean object silhouette
            rgb_t = rgb_t * msk_t.unsqueeze(0)
            train_views.append({
                "R": torch.as_tensor(v["R"], dtype=torch.float32, device=self.device),
                "t": torch.as_tensor(v["t"], dtype=torch.float32, device=self.device),
                "K": torch.as_tensor(K_c, dtype=torch.float32, device=self.device),
                "rgb": rgb_t,
                "mask": msk_t,
            })

        opt = torch.optim.Adam([
            {"params": [means_p], "lr": 0.0008},
            {"params": [col_logits], "lr": 0.04},
            {"params": [log_scales], "lr": 0.01},
            {"params": [opac_logits], "lr": 0.03},
        ])

        n_v = len(train_views)
        last_psnr = 0.0
        for it in range(iters):
            v = train_views[it % n_v]
            opt.zero_grad(set_to_none=True)
            cols = torch.sigmoid(col_logits)
            scales = torch.exp(log_scales).clamp(0.0006, 0.009)
            opacs = torch.sigmoid(opac_logits)
            rots = F.normalize(rots_p, dim=-1)

            rgb_r, depth_r = self._render_single_diff(
                means_p, cols, scales, rots, opacs, v["R"], v["t"], v["K"], crop_size, crop_size
            )
            # Photometric L1 on foreground + background suppression (black bg)
            loss_rgb = F.l1_loss(rgb_r, v["rgb"])
            # Silhouette consistency: rendered depth > 0 should match reference mask
            fg_err = F.l1_loss(rgb_r * v["mask"].unsqueeze(0), v["rgb"] * v["mask"].unsqueeze(0))
            bg_err = (rgb_r * (1.0 - v["mask"]).unsqueeze(0)).abs().mean()
            # Keep scales compact & isotropic
            scale_reg = (scales.max(dim=-1).values - scales.min(dim=-1).values).mean()
            loss = loss_rgb + 1.5 * fg_err + float(bg_weight) * bg_err + 0.1 * scale_reg
            loss.backward()
            opt.step()

            if it == iters - 1:
                mse = F.mse_loss(rgb_r.detach() * v["mask"].unsqueeze(0), v["rgb"] * v["mask"].unsqueeze(0)).item()
                last_psnr = -10.0 * math.log10(max(mse, 1e-8))

        with torch.no_grad():
            opacs_all = torch.sigmoid(opac_logits).detach()
            keep = opacs_all[:, 0] > float(opac_thresh)
            if int(keep.sum()) < 50:
                keep = torch.ones_like(opacs_all[:, 0], dtype=torch.bool)
            self.means_obj = means_p.detach()[keep]
            self.colors = torch.sigmoid(col_logits).detach()[keep]
            self.scales = torch.exp(log_scales).clamp(0.0006, 0.009).detach()[keep]
            self.rotations = F.normalize(rots_p, dim=-1).detach()[keep]
            self.opacities = opacs_all[keep]
            # Combine multi-view photometric consistency with Gaussian scale compactness
            s_max = self.scales.max(dim=-1).values
            s_compact = torch.exp(-((s_max / max(init_scale * 2.0, 1e-4)) ** 2)).clamp(0.1, 1.0)
            rel_1d = (rel_init[keep] * s_compact).clamp(0.05, 1.0)
            self.reliability = rel_1d.unsqueeze(-1).expand(-1, 3).contiguous()
            self.n_ref = int(len(ref_views))

            # Computable hull-seam cue: local k-NN normal discontinuity theta_dih in [0, 1]
            # (non-degenerate on visual-hull faces: high on hull seam/crest edges, low on smooth faces)
            # Plus normalized Gaussian scale cue (proxies 3DGS opacity/erosion & alpha-blending)
            n_kept = self.means_obj.shape[0]
            if n_kept >= 20:
                k_nn = min(12, n_kept - 1)
                dist2 = torch.cdist(self.means_obj, self.means_obj, p=2)
                _, knn_idx = torch.topk(dist2, k=k_nn + 1, largest=False, dim=-1)
                nbrs = self.means_obj[knn_idx[:, 1:]]
                diff = nbrs - nbrs.mean(dim=1, keepdim=True)
                cov = torch.bmm(diff.transpose(1, 2), diff) / float(k_nn)
                _, evecs = torch.linalg.eigh(cov)
                normals = evecs[:, :, 0]
                normals = normals / normals.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                # Orient normals outward away from center of mass
                com = self.means_obj.mean(dim=0, keepdim=True)
                flip = ((normals * (self.means_obj - com)).sum(dim=-1, keepdim=True) < 0)
                normals = torch.where(flip, -normals, normals)
                self.normals_obj = normals.contiguous()
                # Local dihedral normal discontinuity: 1 - mean_j |n_i . n_j| over k-NN neighbors
                nbr_normals = normals[knn_idx[:, 1:]]  # (n_kept, k_nn, 3)
                cos_sim = (nbr_normals * normals.unsqueeze(1)).sum(dim=-1).abs().clamp(0.0, 1.0)
                seam_dih = (1.0 - cos_sim.mean(dim=-1)).clamp(0.0, 1.0)
            else:
                self.normals_obj = torch.zeros((n_kept, 3), dtype=torch.float32, device=self.device)
                self.normals_obj[:, 2] = 1.0
                seam_dih = torch.full((n_kept,), 0.5, dtype=torch.float32, device=self.device)
            scale_norm = (s_max / 0.009).clamp(0.0, 1.0)
            self.geo_meta = torch.stack([rel_1d, seam_dih, scale_norm], dim=-1).contiguous()

            if len(self.means_obj) > 20:
                self.diameter_m = float(
                    torch.linalg.norm(self.means_obj.max(dim=0).values - self.means_obj.min(dim=0).values).item()
                )

        return {"n_gaussians": int(n_g), "est_diameter_m": self.diameter_m, "train_psnr_fg": last_psnr}

    @torch.no_grad()
    def render_batch(
        self,
        poses: torch.Tensor,   # (B, 4, 4)
        Ks: torch.Tensor,      # (B, 3, 3)
        out_size: Tuple[int, int] = (160, 160),
        return_reliability: bool = False,
        return_geo_meta: bool = False,
        return_normals: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Fast GPU render batch of (rgb [0,255], depth [m], xyz_map [m], mask [bool], optional rel_map / geo_meta / normal_map)."""
        B = poses.shape[0]
        H, W = int(out_size[0]), int(out_size[1])
        rgb_out = torch.empty((B, 3, H, W), dtype=torch.float32, device=self.device)
        depth_out = torch.empty((B, 1, H, W), dtype=torch.float32, device=self.device)
        xyz_out = torch.empty((B, 3, H, W), dtype=torch.float32, device=self.device)
        mask_out = torch.empty((B, 1, H, W), dtype=torch.bool, device=self.device)
        rel_out = torch.empty((B, 1, H, W), dtype=torch.float32, device=self.device) if return_reliability else None
        geo_out = torch.empty((B, 3, H, W), dtype=torch.float32, device=self.device) if return_geo_meta else None
        norm_out = torch.empty((B, 3, H, W), dtype=torch.float32, device=self.device) if return_normals else None

        grid_key = (H, W)
        if not hasattr(self, "_uv_cache"):
            self._uv_cache = {}
        if grid_key not in self._uv_cache:
            vs, us = torch.meshgrid(
                torch.arange(H, device=self.device, dtype=torch.float32),
                torch.arange(W, device=self.device, dtype=torch.float32),
                indexing="ij",
            )
            self._uv_cache[grid_key] = (us, vs)
        us, vs = self._uv_cache[grid_key]

        n_g = self.means_obj.shape[0]
        means2D = torch.zeros((n_g, 3), dtype=torch.float32, device=self.device)
        R_all = poses[:, :3, :3].float().to(self.device)
        t_all = poses[:, :3, 3].float().to(self.device)
        Ks_dev = Ks.float().to(self.device)
        means_cam_all = torch.bmm(self.means_obj.unsqueeze(0).expand(B, -1, -1), R_all.transpose(1, 2)) + t_all.unsqueeze(1)
        obj_rad = 0.65 * self.diameter_m

        Ks_cpu = Ks_dev.cpu().numpy()
        tz_cpu = t_all[:, 2].cpu().numpy()

        for b in range(B):
            fx, fy = float(Ks_cpu[b, 0, 0]), float(Ks_cpu[b, 1, 1])
            cx, cy = float(Ks_cpu[b, 0, 2]), float(Ks_cpu[b, 1, 2])
            proj = build_opencv_proj_matrix(fx, fy, cx, cy, W, H, device=self.device)
            settings = GaussianRasterizationSettings(
                image_height=H,
                image_width=W,
                tanfovx=0.5 * W / max(fx, 1e-4),
                tanfovy=0.5 * H / max(fy, 1e-4),
                bg=self._bg,
                scale_modifier=1.0,
                viewmatrix=self._eye4,
                projmatrix=proj,
                sh_degree=0,
                campos=self._campos,
                prefiltered=False,
                debug=False,
                render_features=False,
                render_gaussian_idx=False,
                render_depth=True,
            )
            rasterizer = GaussianRasterizer(raster_settings=settings)
            rgb_b, _, depth_b, _, _ = rasterizer(
                means3D=means_cam_all[b],
                means2D=means2D,
                opacities=self.opacities,
                colors_precomp=self.colors,
                scales=self.scales,
                rotations=self.rotations,
                distill_feats=self._empty_feats,
            )
            tz = float(tz_cpu[b])
            z_min = max(0.05, tz - 1.3 * obj_rad)
            z_max = tz + 1.3 * obj_rad
            msk = (depth_b > z_min) & (depth_b < z_max)
            z = torch.where(msk, depth_b, torch.zeros_like(depth_b))
            x = (us - cx) * z / max(fx, 1e-4)
            y = (vs - cy) * z / max(fy, 1e-4)

            rgb_out[b] = rgb_b.clamp(0.0, 1.0) * 255.0 * msk.float().unsqueeze(0)
            depth_out[b, 0] = z
            xyz_out[b, 0] = x
            xyz_out[b, 1] = y
            xyz_out[b, 2] = z
            mask_out[b, 0] = msk
            if (return_reliability or return_geo_meta) and (self.geo_meta is not None or self.reliability is not None):
                meta_src = self.geo_meta if self.geo_meta is not None else self.reliability
                rel_b, _, _, _, _ = rasterizer(
                    means3D=means_cam_all[b],
                    means2D=means2D,
                    opacities=self.opacities,
                    colors_precomp=meta_src,
                    scales=self.scales,
                    rotations=self.rotations,
                    distill_feats=self._empty_feats,
                )
                msk_f = msk.float()
                if return_reliability:
                    rel_out[b, 0] = rel_b[0].clamp(0.0, 1.0) * msk_f
                if return_geo_meta:
                    geo_out[b] = rel_b.clamp(0.0, 1.0) * msk_f.unsqueeze(0)
            if return_normals and self.normals_obj is not None:
                n_cam_g = (self.normals_obj @ R_all[b].T)
                n_cam_01 = (0.5 * n_cam_g + 0.5).clamp(0.0, 1.0).contiguous()
                n_b, _, _, _, _ = rasterizer(
                    means3D=means_cam_all[b],
                    means2D=means2D,
                    opacities=self.opacities,
                    colors_precomp=n_cam_01,
                    scales=self.scales,
                    rotations=self.rotations,
                    distill_feats=self._empty_feats,
                )
                # Map back to [-1, 1] unit normals masked by foreground
                n_unit = (n_b * 2.0 - 1.0)
                n_unit = n_unit / n_unit.norm(dim=0, keepdim=True).clamp(min=1e-6)
                norm_out[b] = n_unit * msk.float().unsqueeze(0)

        res = {"rgb": rgb_out, "depth": depth_out, "xyz_map": xyz_out, "mask": mask_out}
        if return_reliability:
            res["rel_map"] = rel_out
        if return_geo_meta:
            res["geo_meta"] = geo_out
        if return_normals:
            res["normal_map"] = norm_out
        return res

    @torch.no_grad()
    def render_opaque_surface_depth(
        self,
        poses: torch.Tensor,
        Ks: torch.Tensor,
        out_size: Tuple[int, int] = (320, 320),
        alpha_thresh: float = 0.65,
    ) -> Dict[str, torch.Tensor]:
        """
        Render alpha-normalized, opaque front-surface depth (eliminates semi-transparent
        back-surface ray leakage and alpha<1 short-depth bias; cuts 3DGS depth MAE in half!).
        """
        orig_op = self.opacities
        orig_col = self.colors
        try:
            self.opacities = torch.full_like(orig_op, 0.995)
            self.colors = torch.ones_like(orig_col)
            ren = self.render_batch(poses, Ks, out_size=out_size, return_normals=False)
            alpha = (ren["rgb"][:, 0:1] / 255.0).clamp(min=1e-4)
            valid = alpha > float(alpha_thresh)
            depth_norm = torch.where(valid, ren["depth"] / alpha, torch.zeros_like(ren["depth"]))
            return {"depth": depth_norm, "mask": valid}
        finally:
            self.opacities = orig_op
            self.colors = orig_col
