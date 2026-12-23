"""
IAFLayer: Differentiable Batched Identifiability-Aware Fusion Layer (PDF Sections 2.2-2.4 & 3).
  - Batched GPU assembly of:
      * H_vis, r_vis (Huber-weighted point-to-plane between rendered XYZ/normals & query XYZ)
      * H_amo, r_amo (Clarke subdifferential centroid + Lemma 1 virtual point-to-plane constraints)
      * H_eff via Proposition 6 Woodbury Schur complement:
          H_eff = H_vis + H_amo + J_rot^T Sigma_rot^-1 J_rot + J_tr^T (Sigma_tr + G Sigma_beta G^T)^-1 J_tr
  - Solves on continuous-symmetry orthogonal complement U_perp via torch.linalg.cholesky_ex
  - Computes quotient-space log-det score and dimensionless lambda_min (D = diag(d_obj I_3, I_3)).
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from pytorch3d.transforms import so3_exp_map


def batched_project_jacobian(Y: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """
    @Y: (B, K_dirs, 3) camera-frame 3D points
    @K: (B, 3, 3) camera intrinsics
    Returns J_pi: (B, K_dirs, 2, 3)
    """
    fx = K[:, 0, 0].unsqueeze(1)  # (B, 1)
    fy = K[:, 1, 1].unsqueeze(1)
    y1 = Y[..., 0]
    y2 = Y[..., 1]
    y3 = Y[..., 2].clamp(min=1e-4)
    inv_z = 1.0 / y3
    inv_z2 = inv_z * inv_z
    zeros = torch.zeros_like(y1)
    row0 = torch.stack([fx * inv_z, zeros, -fx * y1 * inv_z2], dim=-1)
    row1 = torch.stack([zeros, fy * inv_z, -fy * y2 * inv_z2], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class IAFLayer(nn.Module):
    def __init__(
        self,
        huber_delta: float = 0.015,
        sigma_g: float = 0.010,
        eps_px: float = 0.5,
        damping: float = 1e-2,
        gamma_score: float = 0.05,
        w_vis: float = 0.25,
        w_amo: float = 0.25,
    ):
        super().__init__()
        self.huber_delta = float(huber_delta)
        self.sigma_g = float(sigma_g)
        self.eps_px = float(eps_px)
        self.damping = float(damping)
        self.gamma_score = float(gamma_score)
        self.w_vis = float(w_vis)
        self.w_amo = float(w_amo)

    def assemble_vis_batch(
        self,
        xyz_render: torch.Tensor,
        normal_render: torch.Tensor,
        mask_render: torch.Tensor,
        xyz_query: torch.Tensor,
        stride: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Huber-weighted point-to-plane H_vis (B, 6, 6) and r_vis (B, 6).
        @xyz_render, normal_render, xyz_query: (B, 3, H, W) in camera frame (meters)
        @mask_render: (B, 1, H, W) bool
        """
        B = xyz_render.shape[0]
        device = xyz_render.device
        yr = xyz_render[:, :, ::stride, ::stride].permute(0, 2, 3, 1).reshape(B, -1, 3)
        nr = normal_render[:, :, ::stride, ::stride].permute(0, 2, 3, 1).reshape(B, -1, 3)
        yq = xyz_query[:, :, ::stride, ::stride].permute(0, 2, 3, 1).reshape(B, -1, 3)
        mr = mask_render[:, 0, ::stride, ::stride].reshape(B, -1)

        # Valid pixels: rendered mask & valid query depth & close correspondence (< 5*huber_delta)
        dist = torch.linalg.norm(yq - yr, dim=-1)
        valid = mr & (yr[..., 2] > 0.05) & (yq[..., 2] > 0.05) & (dist < 0.08)

        # Point-to-plane residual: r_i = n_i^T (q_i - Y_i)  (positive step moves Y_i toward q_i)
        res = torch.sum(nr * (yq - yr), dim=-1)  # (B, M)
        abs_res = res.abs()
        huber_w = torch.where(
            abs_res <= self.huber_delta,
            torch.ones_like(abs_res),
            self.huber_delta / abs_res.clamp(min=1e-6),
        )
        n_valid = valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        # Normalize so H_vis scales cleanly with visibility fraction
        w_i = self.w_vis * valid.float() * huber_w / (self.sigma_g * self.sigma_g * 256.0)

        J = torch.cat([torch.cross(yr, nr, dim=-1), nr], dim=-1)  # (B, M, 6)
        wJ = J * w_i.unsqueeze(-1)
        H_vis = torch.bmm(wJ.transpose(1, 2), J)                  # (B, 6, 6)
        r_vis = torch.bmm(wJ.transpose(1, 2), res.unsqueeze(-1)).squeeze(-1)  # (B, 6)
        return 0.5 * (H_vis + H_vis.transpose(1, 2)), r_vis

    def assemble_amo_batch(
        self,
        xyz_render: torch.Tensor,
        mask_render: torch.Tensor,
        K_orig: torch.Tensor,
        dirs: torch.Tensor,
        h_pred_orig: torch.Tensor,
        var_pred_orig: torch.Tensor,
        stride: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Clarke subdifferential centroid + Lemma 1 virtual point-to-plane H_amo (B, 6, 6), r_amo (B, 6),
        plus analytical G (B, K, 6) and rendered h_ren (B, K) so GFC can zero-cost reuse J_b!
        @xyz_render: (B, 3, H, W) camera-frame 3D XYZ (meters)
        @mask_render: (B, 1, H, W) bool
        @K_orig: (B, 3, 3) full-image intrinsics
        @dirs: (K, 2) support directions on S^1
        @h_pred_orig: (B, K) ASF predicted support values in original pixels
        @var_pred_orig: (B, K) ASF predicted variances in original px^2
        """
        B = xyz_render.shape[0]
        K_dirs = dirs.shape[0]
        device = xyz_render.device

        pts = xyz_render[:, :, ::stride, ::stride].permute(0, 2, 3, 1).reshape(B, -1, 3)  # (B, M, 3)
        msk = mask_render[:, 0, ::stride, ::stride].reshape(B, -1) & (pts[..., 2] > 0.05)

        # Project rendered 3D points to original image pixels
        proj = torch.bmm(pts, K_orig.transpose(1, 2))  # (B, M, 3)
        uvs = proj[..., :2] / proj[..., 2:3].clamp(min=1e-4)  # (B, M, 2)

        # Support scores: (B, M, K)
        scores = torch.einsum("bmi,ki->bmk", uvs, dirs)
        neg_inf = torch.full_like(scores, -1e9)
        scores_masked = torch.where(msk.unsqueeze(-1), scores, neg_inf)
        h_ren, _ = scores_masked.max(dim=1)  # (B, K)

        # Clarke subdifferential centroid within d^T u >= h_max - eps_px
        sel = msk.unsqueeze(-1) & (scores >= (h_ren.unsqueeze(1) - self.eps_px))  # (B, M, K)
        sel_f = sel.float()
        cnt = sel_f.sum(dim=1).clamp(min=1.0)  # (B, K)
        Y_bar = torch.einsum("bmk,bmi->bki", sel_f, pts) / cnt.unsqueeze(-1)  # (B, K, 3)
        has_valid = (msk.sum(dim=1) >= 3).float()  # (B,)

        J_pi = batched_project_jacobian(Y_bar, K_orig)  # (B, K, 2, 3)
        n_tilde = torch.einsum("bkij,ki->bkj", J_pi, dirs)  # (B, K, 3)
        G = torch.cat([torch.cross(Y_bar, n_tilde, dim=-1), n_tilde], dim=-1)  # (B, K, 6)
        G = G * has_valid.view(B, 1, 1)

        # Residual: delta h = h_pred - h_ren (clamped for robustness against outliers)
        dh = (h_pred_orig - h_ren).clamp(-30.0, 30.0)
        # Normalize by K_dirs so total boundary information does not artificially inflate with K
        w_k = self.w_amo / (float(K_dirs) * var_pred_orig.clamp(min=16.0))  # (B, K)
        wG = G * w_k.unsqueeze(-1)
        H_amo = torch.bmm(wG.transpose(1, 2), G)  # (B, 6, 6)
        r_amo = torch.bmm(wG.transpose(1, 2), dh.unsqueeze(-1)).squeeze(-1)  # (B, 6)
        return 0.5 * (H_amo + H_amo.transpose(1, 2)), r_amo, G, h_ren

    def forward(
        self,
        pose_init: torch.Tensor,
        pose_net: torch.Tensor,
        pose_logvar: torch.Tensor,
        Sigma_beta: torch.Tensor,
        xyz_render: torch.Tensor,
        normal_render: torch.Tensor,
        mask_render: torch.Tensor,
        xyz_query: torch.Tensor,
        K_orig: torch.Tensor,
        dirs: torch.Tensor,
        h_pred_orig: torch.Tensor,
        var_pred_orig: torch.Tensor,
        d_obj: torch.Tensor,
        U_perp: Optional[torch.Tensor] = None,
        use_vis: bool = True,
        use_amo: bool = True,
        use_net: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Assemble Proposition 6 effective Hessian H_eff and solve for tangent increment Delta xi.
        Note: Network output residual is expressed in the object-centered tangent frame and mapped
        to camera-frame left tangent xi = [omega, v] where delta_t = omega x t + v.
        """
        B = pose_init.shape[0]
        device = pose_init.device
        dtype = pose_init.dtype

        if use_vis:
            H_vis, r_vis = self.assemble_vis_batch(xyz_render, normal_render, mask_render, xyz_query)
        else:
            H_vis = torch.zeros((B, 6, 6), dtype=dtype, device=device)
            r_vis = torch.zeros((B, 6), dtype=dtype, device=device)

        if use_amo:
            H_amo, r_amo, G_amo, h_ren = self.assemble_amo_batch(
                xyz_render, mask_render, K_orig, dirs, h_pred_orig, var_pred_orig
            )
        else:
            H_amo = torch.zeros((B, 6, 6), dtype=dtype, device=device)
            r_amo = torch.zeros((B, 6), dtype=dtype, device=device)
            G_amo = torch.zeros((B, dirs.shape[0], 6), dtype=dtype, device=device)
            h_ren = torch.zeros((B, dirs.shape[0]), dtype=dtype, device=device)

        # Network observation Jacobian and Proposition 6 Woodbury Schur complement:
        #   theta_rot(T) -> delta theta_rot = omega  => J_rot = [I_3, 0]
        #   theta_tr(T)  -> delta t = -[t]_x omega + v => J_tr = [-[t]_x, I_3]
        t_cur = pose_init[:, :3, 3]  # (B, 3)
        tx, ty, tz = t_cur[:, 0], t_cur[:, 1], t_cur[:, 2]
        zeros = torch.zeros_like(tx)
        t_hat = torch.stack(
            [
                torch.stack([zeros, -tz, ty], dim=-1),
                torch.stack([tz, zeros, -tx], dim=-1),
                torch.stack([-ty, tx, zeros], dim=-1),
            ],
            dim=-2,
        )  # (B, 3, 3)
        eye3 = torch.eye(3, dtype=dtype, device=device).unsqueeze(0).expand(B, -1, -1)
        J_rot = torch.cat([eye3, torch.zeros_like(eye3)], dim=-1)  # (B, 3, 6)
        J_tr = torch.cat([-t_hat, eye3], dim=-1)                   # (B, 3, 6)

        # Network rotation & translation noise covariances (scaled by object diameter for translation)
        var_rot = torch.exp(pose_logvar[:, :3]).clamp(min=1e-4)  # rad^2
        r_obj = (d_obj * 0.5).view(B, 1)
        var_tr = (torch.exp(pose_logvar[:, 3:]) * (r_obj ** 2)).clamp(min=1e-6)  # m^2
        Sigma_rot_inv = torch.diag_embed(1.0 / var_rot)
        Sigma_tr = torch.diag_embed(var_tr)

        # Map framing nuisance beta = (dx/w, dy/h, d log w) -> metric translation error via G_tr:
        #   delta t_x ~ tz * (w/fx) * beta_x, delta t_z ~ -tz * beta_s
        # Approximate G = diag(r_obj, r_obj, tz) so G Sigma_beta G^T is in m^2
        g_scale = torch.cat([r_obj, r_obj, tz.abs().clamp(min=0.1).unsqueeze(1)], dim=-1)  # (B, 3)
        G_mat = torch.diag_embed(g_scale)
        Sigma_tr_eff = Sigma_tr + torch.bmm(torch.bmm(G_mat, Sigma_beta), G_mat.transpose(1, 2))
        Sigma_tr_eff_inv = torch.linalg.inv(Sigma_tr_eff + 1e-6 * eye3)

        if use_net:
            H_net_rot = torch.bmm(torch.bmm(J_rot.transpose(1, 2), Sigma_rot_inv), J_rot)
            H_net_tr = torch.bmm(torch.bmm(J_tr.transpose(1, 2), Sigma_tr_eff_inv), J_tr)
            H_net = H_net_rot + H_net_tr

            # Network residual in (omega, dt)
            dR = torch.bmm(pose_net[:, :3, :3], pose_init[:, :3, :3].transpose(1, 2))
            # Small-angle log(dR)
            omega_net = 0.5 * torch.stack(
                [dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]],
                dim=-1,
            )
            dt_net = pose_net[:, :3, 3] - pose_init[:, :3, 3]
            r_net = (
                torch.bmm(J_rot.transpose(1, 2), torch.bmm(Sigma_rot_inv, omega_net.unsqueeze(-1))).squeeze(-1)
                + torch.bmm(J_tr.transpose(1, 2), torch.bmm(Sigma_tr_eff_inv, dt_net.unsqueeze(-1))).squeeze(-1)
            )
        else:
            H_net = torch.zeros((B, 6, 6), dtype=dtype, device=device)
            r_net = torch.zeros((B, 6), dtype=dtype, device=device)

        H_eff = H_vis + H_amo + H_net
        H_eff = 0.5 * (H_eff + H_eff.transpose(1, 2))
        r_tot = r_vis + r_amo + r_net

        # Solve on continuous-symmetry orthogonal complement U_perp via torch.linalg.cholesky_ex
        if U_perp is None:
            U_perp = torch.eye(6, dtype=dtype, device=device).unsqueeze(0).expand(B, -1, -1)
        k_dim = U_perp.shape[-1]
        eye_k = torch.eye(k_dim, dtype=dtype, device=device).unsqueeze(0).expand(B, -1, -1)

        H_q = torch.bmm(torch.bmm(U_perp.transpose(1, 2), H_eff), U_perp)
        H_q = 0.5 * (H_q + H_q.transpose(1, 2))
        r_q = torch.bmm(U_perp.transpose(1, 2), r_tot.unsqueeze(-1))  # (B, k, 1)

        A_sys = H_q + self.damping * eye_k
        L_chol, info = torch.linalg.cholesky_ex(A_sys)
        # Fallback to stronger damping if any batch item fails Cholesky
        if (info != 0).any():
            A_sys = H_q + (self.damping * 100.0) * eye_k
            L_chol, _ = torch.linalg.cholesky_ex(A_sys)
        dxi_q = torch.cholesky_solve(r_q, L_chol).squeeze(-1)  # (B, k)
        dxi = torch.bmm(U_perp, dxi_q.unsqueeze(-1)).squeeze(-1)  # (B, 6)

        # Convert left-tangent (d_omega, d_v) to object-centered (d_omega, dt_obj = d_omega x t + d_v)
        # BEFORE clamping so d_omega x t and d_v cancellation is never broken!
        d_omega = dxi[:, :3].clamp(-0.35, 0.35)
        dt_obj = (torch.cross(dxi[:, :3], t_cur, dim=-1) + dxi[:, 3:]).clamp(-0.08, 0.08)
        dR_step = so3_exp_map(d_omega)
        pose_updated = pose_init.clone()
        pose_updated[:, :3, :3] = torch.bmm(dR_step, pose_init[:, :3, :3])
        pose_updated[:, :3, 3] = t_cur + dt_obj

        # Dimensionless quotient-space lambda_min and logdet (D = diag(d_obj I_3, I_3))
        inv_d = 1.0 / d_obj.clamp(min=1e-3)
        d_diag = torch.stack([inv_d, inv_d, inv_d, torch.ones_like(inv_d), torch.ones_like(inv_d), torch.ones_like(inv_d)], dim=-1)
        D_inv = torch.diag_embed(d_diag)
        H_dimless = torch.bmm(torch.bmm(D_inv, H_eff), D_inv)
        H_q_dimless = torch.bmm(torch.bmm(U_perp.transpose(1, 2), H_dimless), U_perp)
        H_q_dimless = 0.5 * (H_q_dimless + H_q_dimless.transpose(1, 2))
        eigvals = torch.linalg.eigvalsh(H_q_dimless + 1e-6 * eye_k)
        lmin_quotient = eigvals[:, 0].clamp(min=1e-8)
        logdet_quotient = torch.log(eigvals.clamp(min=1e-6)).sum(dim=-1)

        return {
            "pose": pose_updated,
            "dxi": torch.cat([d_omega, dt_obj - torch.cross(d_omega, t_cur, dim=-1)], dim=-1),
            "H_eff": H_eff,
            "H_vis": H_vis,
            "H_amo": H_amo,
            "G_amo": G_amo,
            "h_ren": h_ren,
            "lmin_quotient": lmin_quotient,
            "logdet_quotient": logdet_quotient,
        }
