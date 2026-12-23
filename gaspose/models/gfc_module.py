"""
GFCModule: Batched Gauge-Fixed Cropping (PDF Sections 2.3 & 3, Proposition 5).
  - Supports 4 gauges for E4 ablation: 'visible', 'rendered', 'amodal', 'fused'
  - Supports log-size gauge constraint (det = s^2, default) and linear-size constraint (det = s^3 w*)
  - Zero-cost analytical bbox Jacobian J_b from 4 principal support directions (+-e_x, +-e_y)
  - BLUE fusion: b* = (Sigma_R^-1 + Sigma_A^-1)^-1 (Sigma_R^-1 b_R + Sigma_A^-1 b_A)
  - Automatic degeneracy fallback to rendered box when w* < 8 px or aspect_ratio > 8 or OOB.
  - Optional GroundingDINO detection covariance Sigma_det + Sigma_amb injection into Sigma_A.
"""
from typing import Optional, Tuple

import torch


def crop_support_to_orig_pixels(
    h_crop: torch.Tensor,
    logvar_crop: torch.Tensor,
    tf_to_crop: torch.Tensor,
    dirs: torch.Tensor,
    crop_size: Tuple[int, int] = (160, 160),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Map normalized crop-frame support values h_crop in [-1, 1] (where u_norm = 2*u_crop/W - 1)
    and their log-variances back to original image pixel coordinates!
    Since tf_to_crop is similarity [s, 0, t_x; 0, s, t_y; 0, 0, 1] with s = W_crop / w_orig:
      u_crop = (u_norm + 1) * (W_crop / 2) = s * u_orig + t_x
      => d^T u_orig = ( (d^T u_crop) - d^T t ) / s
    Note: for axis-aligned square crop s_x == s_y == s.
    @h_crop: (B, K) in normalized [-1, 1] coords
    @logvar_crop: (B, K)
    @tf_to_crop: (B, 3, 3)
    @dirs: (K, 2) unit vectors on S^1
    Returns (h_orig (B, K), var_orig (B, K)) in original image pixels / px^2.
    """
    H_c, W_c = float(crop_size[0]), float(crop_size[1])
    sx = tf_to_crop[:, 0, 0].clamp(min=1e-5)  # (B,)
    sy = tf_to_crop[:, 1, 1].clamp(min=1e-5)  # (B,)
    tx = tf_to_crop[:, 0, 2]                  # (B,)
    ty = tf_to_crop[:, 1, 2]                  # (B,)

    # Origin of normalized [-1, 1]^2 in original pixels:
    # u_crop = 0.5*W_c*(u_norm + 1) => u_orig = (0.5*W_c - tx)/sx + (0.5*W_c/sx)*u_norm
    cx_orig = (0.5 * W_c - tx) / sx  # (B,)
    cy_orig = (0.5 * H_c - ty) / sy  # (B,)
    half_w_orig = (0.5 * W_c) / sx   # (B,)
    half_h_orig = (0.5 * H_c) / sy   # (B,)

    dx = dirs[:, 0].unsqueeze(0)  # (1, K)
    dy = dirs[:, 1].unsqueeze(0)  # (1, K)
    # Effective half-extent along direction d (exact when half_w_orig == half_h_orig)
    scale_d = torch.sqrt((half_w_orig.unsqueeze(1) * dx) ** 2 + (half_h_orig.unsqueeze(1) * dy) ** 2)
    shift_d = cx_orig.unsqueeze(1) * dx + cy_orig.unsqueeze(1) * dy

    h_orig = shift_d + scale_d * h_crop
    var_orig = torch.exp(logvar_crop) * (scale_d ** 2)
    return h_orig, var_orig


def orig_support_to_crop_norm(
    h_orig: torch.Tensor,
    tf_to_crop: torch.Tensor,
    dirs: torch.Tensor,
    crop_size: Tuple[int, int] = (160, 160),
) -> torch.Tensor:
    """Inverse of crop_support_to_orig_pixels: maps GT pixel support h_orig -> normalized [-1, 1] crop space."""
    H_c, W_c = float(crop_size[0]), float(crop_size[1])
    sx = tf_to_crop[:, 0, 0].clamp(min=1e-5)
    sy = tf_to_crop[:, 1, 1].clamp(min=1e-5)
    tx = tf_to_crop[:, 0, 2]
    ty = tf_to_crop[:, 1, 2]

    cx_orig = (0.5 * W_c - tx) / sx
    cy_orig = (0.5 * H_c - ty) / sy
    half_w_orig = (0.5 * W_c) / sx
    half_h_orig = (0.5 * H_c) / sy

    dx = dirs[:, 0].unsqueeze(0)
    dy = dirs[:, 1].unsqueeze(0)
    scale_d = torch.sqrt((half_w_orig.unsqueeze(1) * dx) ** 2 + (half_h_orig.unsqueeze(1) * dy) ** 2).clamp(min=1e-4)
    shift_d = cx_orig.unsqueeze(1) * dx + cy_orig.unsqueeze(1) * dy
    return (h_orig - shift_d) / scale_d


def extract_amodal_bbox_from_asf(
    h_orig: torch.Tensor,
    var_orig: torch.Tensor,
    K_dirs: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract b_A = [x_min, y_min, x_max, y_max] and diagonal Sigma_A (B, 4, 4)
    from the 4 principal axes (+e_x, +e_y, -e_x, -e_y) of uniform K_dirs (4 | K_dirs).
    Angles: 0 -> +e_x (idx 0), pi/2 -> +e_y (idx K/4), pi -> -e_x (idx K/2), 3pi/2 -> -e_y (idx 3K/4).
    """
    assert K_dirs % 4 == 0, "K_dirs must be a multiple of 4 to contain +-e_x, +-e_y"
    q = K_dirs // 4
    idx_px, idx_py, idx_nx, idx_ny = 0, q, 2 * q, 3 * q
    x_min = -h_orig[:, idx_nx]
    y_min = -h_orig[:, idx_ny]
    x_max = h_orig[:, idx_px]
    y_max = h_orig[:, idx_py]
    b_A = torch.stack([x_min, y_min, x_max, y_max], dim=-1)  # (B, 4)
    v_diag = torch.stack(
        [var_orig[:, idx_nx], var_orig[:, idx_ny], var_orig[:, idx_px], var_orig[:, idx_py]],
        dim=-1,
    ).clamp(min=1.0)
    Sigma_A = torch.diag_embed(v_diag)  # (B, 4, 4)
    return b_A, Sigma_A


class GFCModule:
    """Batched Gauge-Fixed Cropping with BLUE fusion and degeneracy fallback."""

    def __init__(
        self,
        crop_size: Tuple[int, int] = (160, 160),
        crop_ratio: float = 1.2,
        param_mode: str = "log",  # 'log' (det = s^2) or 'linear' (det = s^3 w*)
    ):
        self.crop_size = crop_size
        self.crop_ratio = float(crop_ratio)
        self.param_mode = param_mode

    def blue_fuse_batch(
        self,
        b_render: torch.Tensor,
        Sigma_R: torch.Tensor,
        b_amo: torch.Tensor,
        Sigma_A: torch.Tensor,
        img_w: int = 640,
        img_h: int = 480,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Batched BLUE fusion (Proposition 5):
          @b_render, b_amo: (B, 4) [x1, y1, x2, y2]
          @Sigma_R, Sigma_A: (B, 4, 4)
        Returns (b_star (B, 4), Sigma_post (B, 4, 4), alpha_render (B,), fallback_mask (B,)).
        """
        B = b_render.shape[0]
        eye4 = torch.eye(4, dtype=b_render.dtype, device=b_render.device).unsqueeze(0).expand(B, -1, -1)
        P_R = torch.linalg.inv(Sigma_R + 1e-3 * eye4)
        P_A = torch.linalg.inv(Sigma_A + 1e-3 * eye4)
        P_post = P_R + P_A
        Sigma_post = torch.linalg.inv(P_post)
        rhs = torch.bmm(P_R, b_render.unsqueeze(-1)) + torch.bmm(P_A, b_amo.unsqueeze(-1))
        b_star = torch.bmm(Sigma_post, rhs).squeeze(-1)

        tr_R = P_R.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        tr_A = P_A.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        alpha_render = tr_R / (tr_R + tr_A).clamp(min=1e-8)

        w_star = b_star[:, 2] - b_star[:, 0]
        h_star = b_star[:, 3] - b_star[:, 1]
        ar = torch.maximum(w_star, h_star) / torch.minimum(w_star, h_star).clamp(min=1e-3)
        oob = (b_star[:, 2] < 0) | (b_star[:, 0] > img_w) | (b_star[:, 3] < 0) | (b_star[:, 1] > img_h)
        fallback = (w_star < 8.0) | (h_star < 8.0) | (ar > 8.0) | oob

        b_out = torch.where(fallback.unsqueeze(-1), b_render, b_star)
        Sigma_out = torch.where(fallback.view(B, 1, 1), Sigma_R, Sigma_post)
        alpha_out = torch.where(fallback, torch.ones_like(alpha_render), alpha_render)
        return b_out, Sigma_out, alpha_out, fallback

    def bbox_xyxy_to_tf(self, b_xyxy: torch.Tensor) -> torch.Tensor:
        """
        Convert (B, 4) [x1, y1, x2, y2] into square crop homography (B, 3, 3) mapping orig -> crop_size.
        Uses log-size transverse gauge constraint f_log (det = s^2) by default.
        """
        B = b_xyxy.shape[0]
        device = b_xyxy.device
        dtype = b_xyxy.dtype
        cx = 0.5 * (b_xyxy[:, 0] + b_xyxy[:, 2])
        cy = 0.5 * (b_xyxy[:, 1] + b_xyxy[:, 3])
        w = (b_xyxy[:, 2] - b_xyxy[:, 0]).clamp(min=8.0)
        h = (b_xyxy[:, 3] - b_xyxy[:, 1]).clamp(min=8.0)
        side = torch.maximum(w, h) * self.crop_ratio

        if self.param_mode == "log":
            # Transversal log-scale: sigma = log(w0) - log(side), s = exp(sigma)
            sigma = torch.log(torch.tensor(float(self.crop_size[1]), device=device, dtype=dtype)) - torch.log(side)
            s = torch.exp(sigma)
        else:
            # Linear scale constraint (for E4 ablation: det = s^3 w*)
            s = float(self.crop_size[1]) / side

        half_w = 0.5 * float(self.crop_size[1])
        half_h = 0.5 * float(self.crop_size[0])
        tf = torch.zeros((B, 3, 3), dtype=dtype, device=device)
        tf[:, 0, 0] = s
        tf[:, 1, 1] = s
        tf[:, 0, 2] = half_w - s * cx
        tf[:, 1, 2] = half_h - s * cy
        tf[:, 2, 2] = 1.0
        return tf

    def bbox_cov_to_beta_cov(self, b_xyxy: torch.Tensor, Sigma_b: torch.Tensor) -> torch.Tensor:
        """
        Propagate 4x4 bbox covariance Sigma_b [x1, y1, x2, y2] -> 3x3 gauge nuisance covariance
        Sigma_beta in normalized framing coordinates (dx/w, dy/h, d log w) (Proposition 5/6).
        """
        B = b_xyxy.shape[0]
        w = (b_xyxy[:, 2] - b_xyxy[:, 0]).clamp(min=8.0)
        h = (b_xyxy[:, 3] - b_xyxy[:, 1]).clamp(min=8.0)
        # J_f = d(cx/w, cy/h, log w) / d(x1, y1, x2, y2) in R^{3x4}
        J_f = torch.zeros((B, 3, 4), dtype=b_xyxy.dtype, device=b_xyxy.device)
        J_f[:, 0, 0] = 0.5 / w
        J_f[:, 0, 2] = 0.5 / w
        J_f[:, 1, 1] = 0.5 / h
        J_f[:, 1, 3] = 0.5 / h
        J_f[:, 2, 0] = -1.0 / w
        J_f[:, 2, 2] = 1.0 / w
        Sigma_beta = torch.bmm(torch.bmm(J_f, Sigma_b), J_f.transpose(1, 2))
        eye3 = torch.eye(3, dtype=b_xyxy.dtype, device=b_xyxy.device).unsqueeze(0).expand(B, -1, -1)
        return 0.5 * (Sigma_beta + Sigma_beta.transpose(1, 2)) + 1e-5 * eye3
