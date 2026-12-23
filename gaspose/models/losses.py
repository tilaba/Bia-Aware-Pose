"""
GASPoseLoss (PDF Section 3 / Paper Section 3.7):
  L = L_pose + lambda_1 L_conf + lambda_2 L_ASF + lambda_3 L_gauge
  - L_pose: beta-NLL (beta=0.5) on (trans, rot) + smooth L1 anchor
  - L_ASF:  beta-NLL (beta=0.5) on K amodal support values in normalized crop [-1, 1]^2
  - L_conf: BCEWithLogitsLoss against soft accuracy target exp(-pose_err / (0.1 * d_obj))
  - L_gauge: Gauge-consistency loss across two randomly jittered crops A_1, A_2
      e_12 = log(T_hat_1 T_hat_2^-1)^v, weighted by stop-gradient Sigma_g = sg((Sigma_1 + Sigma_2)/2)
      with 20% epoch warmup (lambda_3 = 0 for first 20%, then linear ramp).
"""
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def beta_nll_loss(pred: torch.Tensor, target: torch.Tensor, logvar: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Seitzer et al. (ICLR 2022) beta-NLL loss for stable heteroscedastic variance learning."""
    var = torch.exp(logvar).clamp(min=1e-5)
    nll = 0.5 * ((pred - target) ** 2 / var + logvar)
    if beta > 0.0:
        nll = nll * (var.detach() ** beta)
    return nll.mean()


def se3_tangent_diff(T1: torch.Tensor, T2: torch.Tensor) -> torch.Tensor:
    """
    First-order camera-frame tangent difference e_12 = log(T_1 T_2^-1)^v in R^{B x 6}:
      dR = R_1 R_2^T,  omega ~= vee(0.5*(dR - dR^T)),  dt = t_1 - t_2
    """
    dR = torch.bmm(T1[:, :3, :3], T2[:, :3, :3].transpose(1, 2))
    omega = 0.5 * torch.stack(
        [dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]],
        dim=-1,
    )
    dt = T1[:, :3, 3] - T2[:, :3, 3]
    return torch.cat([omega, dt], dim=-1)


class GASPoseLoss(nn.Module):
    def __init__(
        self,
        lambda_conf: float = 0.2,
        lambda_asf: float = 1.0,
        lambda_gauge: float = 0.5,
        beta_nll: float = 0.5,
        rot_normalizer: float = 0.3490658503988659,
    ):
        super().__init__()
        self.lambda_conf = float(lambda_conf)
        self.lambda_asf = float(lambda_asf)
        self.lambda_gauge = float(lambda_gauge)
        self.beta_nll = float(beta_nll)
        self.rot_normalizer = float(rot_normalizer)

    def gauge_weight(self, progress: float) -> float:
        """0 for first 20% epochs, then linear warm-up to lambda_gauge."""
        if progress <= 0.20 or self.lambda_gauge <= 0.0:
            return 0.0
        ramp = min((progress - 0.20) / 0.30, 1.0)
        return self.lambda_gauge * ramp

    def forward(
        self,
        out1: Dict[str, torch.Tensor],
        pose_init: torch.Tensor,
        pose_gt: torch.Tensor,
        h_gt_crop1: torch.Tensor,
        mesh_diameters: torch.Tensor,
        out2: Dict[str, torch.Tensor] = None,
        pose_pred1: torch.Tensor = None,
        pose_pred2: torch.Tensor = None,
        progress: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        radius = (mesh_diameters * 0.5).reshape(-1, 1)

        # 1. Pose target in FoundationPose's egocentric parameterization
        dt_gt_norm = (pose_gt[:, :3, 3] - pose_init[:, :3, 3]) / radius
        dR_gt = torch.bmm(pose_gt[:, :3, :3], pose_init[:, :3, :3].transpose(1, 2))
        # Exact axis-angle of dR_gt^T (since FoundationPose uses so3_exp_map(aa).permute(0,2,1))
        dR_t = dR_gt.transpose(1, 2)
        cos_a = ((dR_t[:, 0, 0] + dR_t[:, 1, 1] + dR_t[:, 2, 2] - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        ang = torch.acos(cos_a)
        sin_a = torch.sin(ang).clamp(min=1e-5)
        vee = 0.5 * torch.stack(
            [dR_t[:, 2, 1] - dR_t[:, 1, 2], dR_t[:, 0, 2] - dR_t[:, 2, 0], dR_t[:, 1, 0] - dR_t[:, 0, 1]],
            dim=-1,
        )
        rot_gt_aa = vee * (ang / sin_a).unsqueeze(-1)
        rot_pred_aa = torch.tanh(out1["rot"].float()) * self.rot_normalizer

        pose_pred_vec = torch.cat([rot_pred_aa, out1["trans"].float()], dim=-1)
        pose_gt_vec = torch.cat([rot_gt_aa, dt_gt_norm], dim=-1)
        loss_pose = beta_nll_loss(pose_pred_vec, pose_gt_vec, out1["pose_logvar"].float(), beta=self.beta_nll)
        loss_pose = loss_pose + F.smooth_l1_loss(pose_pred_vec, pose_gt_vec)

        # 2. ASF Head beta-NLL loss in normalized crop coords [-1, 1]^2
        loss_asf = beta_nll_loss(out1["asf_h"].float(), h_gt_crop1.float(), out1["asf_logvar"].float(), beta=self.beta_nll)
        loss_asf = loss_asf + 0.5 * F.smooth_l1_loss(out1["asf_h"].float(), h_gt_crop1.float())

        # 3. Confidence head loss
        with torch.no_grad():
            trans_err_m = torch.linalg.norm(out1["trans"].float() * radius - (pose_gt[:, :3, 3] - pose_init[:, :3, 3]), dim=-1)
            rot_err_rad = torch.linalg.norm(rot_pred_aa - rot_gt_aa, dim=-1)
            # Soft accuracy target in [0, 1]
            conf_target = torch.exp(-(trans_err_m / (0.10 * mesh_diameters.clamp(min=1e-3)) + rot_err_rad / 0.25))
        loss_conf = F.binary_cross_entropy_with_logits(out1["conf_logit"].float(), conf_target)

        # 4. Gauge-consistency loss L_gauge across two jittered crops A_1, A_2
        w_g = self.gauge_weight(progress)
        if out2 is not None and pose_pred1 is not None and pose_pred2 is not None and w_g > 0.0:
            e12 = se3_tangent_diff(pose_pred1, pose_pred2)  # (B, 6) [rad, m]
            # Normalize translation component by radius to match pose_logvar units
            e12_norm = torch.cat([e12[:, :3], e12[:, 3:] / radius], dim=-1)
            var1 = torch.exp(out1["pose_logvar"].float())
            var2 = torch.exp(out2["pose_logvar"].float())
            sigma_g = (0.5 * (var1 + var2)).detach().clamp(min=1e-3)
            loss_gauge = ((e12_norm ** 2) / sigma_g).mean()
        else:
            loss_gauge = torch.zeros((), device=pose_init.device)

        total = loss_pose + self.lambda_conf * loss_conf + self.lambda_asf * loss_asf + w_g * loss_gauge
        return {
            "loss": total,
            "loss_pose": loss_pose.detach(),
            "loss_asf": loss_asf.detach(),
            "loss_conf": loss_conf.detach(),
            "loss_gauge": loss_gauge.detach(),
            "w_gauge": torch.tensor(w_g, device=pose_init.device),
        }
