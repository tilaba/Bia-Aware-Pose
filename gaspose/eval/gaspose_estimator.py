"""
GASPoseEstimator: Full L=4 Iterative GASPose Inference Pipeline (PDF Section 3):
  Per iteration l = 0..L-1:
    1. GFC: compute crop box b*_l (Visible / Rendered / Amodal / Fused BLUE) & Sigma_{beta,l}
    2. Render reference A (RGB + XYZ + Normals) & warp query B (RGB + XYZ)
    3. Forward GASPoseNet -> (pose_net, pose_logvar, asf_h, asf_logvar, conf_logit)
    4. Optional D-optimal direction selection (E5)
    5. IAF Layer -> (H_eff, Delta xi, lmin_quotient, logdet_quotient)
    6. Update pose & propagate Sigma_R = J_b H_eff^-1 J_b^T for next iteration's GFC!
"""
import time
from typing import Dict, List, Optional, Tuple

import kornia
import numpy as np
import torch

from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.models.gaspose_net import GASPoseNet
from gaspose.models.gfc_module import (
    GFCModule,
    crop_support_to_orig_pixels,
    extract_amodal_bbox_from_asf,
)
from gaspose.models.iaf_layer import IAFLayer


def select_d_optimal_indices(
    G_all: torch.Tensor,
    var_all: torch.Tensor,
    H_base: torch.Tensor,
    K_select: int,
) -> torch.Tensor:
    """
    Greedy D-optimal direction selection (Paper Section 3.3, submodular 1-1/e guarantee):
      pick d maximizing log(1 + w_d * g_d^T (H + eps I)^-1 g_d).
    @G_all: (K_total, 6), @var_all: (K_total,), @H_base: (6, 6)
    Returns indices (K_select,) long tensor.
    """
    K_tot = G_all.shape[0]
    K_sel = min(K_select, K_tot)
    device = G_all.device
    H_cur = H_base + 1e-2 * torch.eye(6, device=device, dtype=G_all.dtype)
    chosen = []
    avail = torch.ones(K_tot, dtype=torch.bool, device=device)
    w_all = 1.0 / var_all.clamp(min=1.0)

    for _ in range(K_sel):
        H_inv = torch.linalg.inv(H_cur)
        # quad_k = g_k^T H_inv g_k
        quad = torch.einsum("ki,ij,kj->k", G_all, H_inv, G_all).clamp(min=0.0)
        gain = torch.log1p(w_all * quad)
        gain = gain.masked_fill(~avail, -1e9)
        best = int(gain.argmax().item())
        chosen.append(best)
        avail[best] = False
        g = G_all[best].unsqueeze(1)
        H_cur = H_cur + w_all[best] * (g @ g.T)

    return torch.tensor(chosen, dtype=torch.long, device=device)


class GASPoseEstimator:
    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        K_dirs: int = 16,
        device: str = "cuda",
    ):
        self.device = torch.device(device)
        self.model = GASPoseNet(K_dirs=K_dirs).to(self.device)
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location=self.device)
            state = ckpt["model"] if "model" in ckpt else ckpt
            self.model.load_state_dict(state, strict=True)
        else:
            self.model.load_foundationpose_weights()
        self.model.eval()
        self.renderer = PyTorch3DMeshRenderer(device=device)
        self.iaf = IAFLayer().to(self.device)
        self.crop_size = (160, 160)

    @torch.no_grad()
    def estimate(
        self,
        p3d_mesh,
        pose_init: np.ndarray,
        rgb: np.ndarray,
        xyz_map: np.ndarray,
        K: np.ndarray,
        d_obj: float,
        bbox_visib_xyxy: np.ndarray,
        U_perp: Optional[np.ndarray] = None,
        n_iters: int = 4,
        gauge_mode: str = "fused",     # 'visible' | 'rendered' | 'amodal' | 'fused'
        param_mode: str = "log",       # 'log' (s^2) | 'linear' (s^3 w*)
        modality: str = "rgbd",        # 'rgbd' | 'rgb_only'
        use_iaf: bool = True,
        K_active: Optional[int] = None,
        dir_selection: str = "uniform",  # 'uniform' | 'd_optimal'
        ext_det_box_xyxy: Optional[np.ndarray] = None,
        ext_det_cov: Optional[np.ndarray] = None,
    ) -> Dict:
        t_start = time.perf_counter()
        H_img, W_img = rgb.shape[:2]
        gfc = GFCModule(crop_size=self.crop_size, crop_ratio=1.2, param_mode=param_mode)

        pose = torch.as_tensor(pose_init, dtype=torch.float32, device=self.device).reshape(1, 4, 4)
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device).reshape(1, 3, 3)
        d_t = torch.tensor([float(d_obj)], dtype=torch.float32, device=self.device)
        radius = 0.5 * float(d_obj)

        rgb_q = torch.as_tensor(rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)
        xyz_q = torch.as_tensor(xyz_map, dtype=torch.float32, device=self.device).permute(2, 0, 1).unsqueeze(0)

        b_vis = torch.as_tensor(bbox_visib_xyxy, dtype=torch.float32, device=self.device).reshape(1, 4)
        U_t = (
            torch.as_tensor(U_perp, dtype=torch.float32, device=self.device).unsqueeze(0)
            if U_perp is not None
            else torch.eye(6, dtype=torch.float32, device=self.device).unsqueeze(0)
        )

        # Initial rendered box estimate (projected 3D bounding sphere at pose_init)
        fx, fy = K_t[0, 0, 0], K_t[0, 1, 1]
        cx0, cy0 = K_t[0, 0, 2], K_t[0, 1, 2]

        def approx_render_box(p_cur: torch.Tensor) -> torch.Tensor:
            tc = p_cur[0, :3, 3]
            tz = tc[2].clamp(min=0.05)
            u = fx * tc[0] / tz + cx0
            v = fy * tc[1] / tz + cy0
            rad_px = (fx * radius / tz).clamp(min=8.0)
            return torch.stack([u - rad_px, v - rad_px, u + rad_px, v + rad_px]).unsqueeze(0)

        b_amo_prev = (
            torch.as_tensor(ext_det_box_xyxy, dtype=torch.float32, device=self.device).reshape(1, 4)
            if ext_det_box_xyxy is not None
            else None
        )
        Sigma_A_prev = (
            torch.as_tensor(ext_det_cov, dtype=torch.float32, device=self.device).reshape(1, 4, 4)
            if ext_det_cov is not None
            else None
        )
        H_eff_prev = None
        J_b_prev = None
        b_ren_prev = approx_render_box(pose)

        poses_hist = []
        alpha_hist = []
        fallback_hist = []
        last_H_eff = None
        last_lmin = 1e-6
        last_logdet = 0.0
        last_conf = 0.0

        for it in range(n_iters):
            # 1. GFC: Determine active crop box b_star and Sigma_beta
            b_ren_cur = b_ren_prev if it > 0 else approx_render_box(pose)
            if gauge_mode == "visible":
                b_star = b_vis
                w_v = (b_vis[:, 2] - b_vis[:, 0]).clamp(min=8.0)
                Sigma_b = torch.diag_embed(torch.stack([(0.25 * w_v) ** 2] * 4, dim=-1))
                alpha_r = 0.0
                fb = False
            elif gauge_mode == "rendered":
                b_star = b_ren_cur
                sig_r = max(18.0 / (it + 1.0), 4.0)
                Sigma_b = torch.eye(4, device=self.device).unsqueeze(0) * (sig_r ** 2)
                alpha_r = 1.0
                fb = False
            elif gauge_mode == "amodal":
                if b_amo_prev is not None:
                    b_star = b_amo_prev
                    Sigma_b = Sigma_A_prev
                else:
                    b_star = b_ren_cur
                    Sigma_b = torch.eye(4, device=self.device).unsqueeze(0) * 64.0
                alpha_r = 0.0
                fb = False
            else:  # 'fused' (GFC BLUE fusion)
                if it == 0 and b_amo_prev is None:
                    b_star = b_ren_cur
                    Sigma_b = torch.eye(4, device=self.device).unsqueeze(0) * (20.0 ** 2)
                    alpha_r = 1.0
                    fb = False
                else:
                    if H_eff_prev is not None and J_b_prev is not None:
                        H_inv = torch.linalg.inv(H_eff_prev + 1e-2 * torch.eye(6, device=self.device).unsqueeze(0))
                        Sigma_R = torch.bmm(torch.bmm(J_b_prev, H_inv), J_b_prev.transpose(1, 2)) + 4.0 * torch.eye(4, device=self.device).unsqueeze(0)
                    else:
                        sig_r = max(22.0 / (it + 1.0), 5.0)
                        Sigma_R = torch.eye(4, device=self.device).unsqueeze(0) * (sig_r ** 2)
                    b_star, Sigma_b, alpha_t, fb_t = gfc.blue_fuse_batch(
                        b_ren_cur, Sigma_R, b_amo_prev, Sigma_A_prev, W_img, H_img
                    )
                    alpha_r = float(alpha_t[0].item())
                    fb = bool(fb_t[0].item())

            Sigma_beta = gfc.bbox_cov_to_beta_cov(b_star, Sigma_b)
            tf_crop = gfc.bbox_xyxy_to_tf(b_star)
            K_eff = torch.bmm(tf_crop, K_t)

            # 2. Render reference A (RGB + XYZ + Normals) & warp query B
            ren = self.renderer.render_batch(p3d_mesh, pose, K_eff, self.crop_size, return_normals=True)
            rgbA = ren["rgb"] / 255.0
            xyzA = ren["xyz_map"]
            nrmA = ren["normal_map"]
            mskA = ren["mask"]

            rgbB = kornia.geometry.transform.warp_perspective(
                rgb_q, tf_crop, dsize=self.crop_size, mode="bilinear", align_corners=False
            ) / 255.0
            if modality == "rgb_only":
                xyzB = torch.zeros_like(xyzA)
            else:
                xyzB = kornia.geometry.transform.warp_perspective(
                    xyz_q, tf_crop, dsize=self.crop_size, mode="nearest", align_corners=False
                )

            center = pose[:, :3, 3].reshape(1, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = (xyzA - center) / radius
            xyzA_n = xyzA_n.masked_fill(invA.expand(1, 3, -1, -1) | (xyzA_n.abs() >= 2.0), 0.0)

            if modality == "rgb_only":
                xyzB_n = torch.zeros_like(xyzA_n)
            else:
                invB = xyzB[:, 2:3] < 0.001
                xyzB_n = (xyzB - center) / radius
                xyzB_n = xyzB_n.masked_fill(invB.expand(1, 3, -1, -1) | (xyzB_n.abs() >= 2.0), 0.0)

            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
            B_in = torch.cat([rgbB, xyzB_n], dim=1).float()

            # 3. Forward GASPoseNet
            with torch.amp.autocast("cuda", enabled=True):
                out = self.model(A_in, B_in)
            pose_net = self.model.decode_pose(pose, out, d_t)

            # Convert ASF predictions from crop coords -> original image pixels
            dirs_full = self.model.support_dirs
            h_pred_orig, var_pred_orig = crop_support_to_orig_pixels(
                out["asf_h"].float(), out["asf_logvar"].float(), tf_crop, dirs_full, self.crop_size
            )

            # Extract amodal bbox + Sigma_A for next iteration's GFC (optionally add external GDINO cov)
            b_A_asf, Sigma_A_asf = extract_amodal_bbox_from_asf(h_pred_orig, var_pred_orig, K_dirs=self.model.K_dirs)
            if ext_det_cov is not None and it == 0:
                Sigma_A_next = Sigma_A_asf + torch.as_tensor(ext_det_cov, dtype=torch.float32, device=self.device).reshape(1, 4, 4)
            else:
                Sigma_A_next = Sigma_A_asf

            # 4. Optional subset direction selection (E5: K_active in {4, 8, 16, 32}, uniform vs D-optimal)
            dirs_use = dirs_full
            h_use = h_pred_orig
            v_use = var_pred_orig
            if K_active is not None and K_active < self.model.K_dirs:
                if dir_selection == "uniform":
                    step = max(self.model.K_dirs // K_active, 1)
                    idx_k = torch.arange(0, self.model.K_dirs, step, device=self.device)[:K_active]
                else:
                    H_vis_tmp, _ = self.iaf.assemble_vis_batch(xyzA, nrmA, mskA, xyzB)
                    _, _, G_tmp, _ = self.iaf.assemble_amo_batch(
                        xyzA, mskA, K_t, dirs_full, h_pred_orig, var_pred_orig
                    )
                    idx_k = select_d_optimal_indices(G_tmp[0], var_pred_orig[0], H_vis_tmp[0], K_active)
                dirs_use = dirs_full[idx_k]
                h_use = h_pred_orig[:, idx_k]
                v_use = var_pred_orig[:, idx_k]

            # 5. IAF Layer
            iaf_out = self.iaf(
                pose_init=pose,
                pose_net=pose_net,
                pose_logvar=out["pose_logvar"].float(),
                Sigma_beta=Sigma_beta,
                xyz_render=xyzA,
                normal_render=nrmA,
                mask_render=mskA,
                xyz_query=xyzB,
                K_orig=K_t,
                dirs=dirs_use,
                h_pred_orig=h_use,
                var_pred_orig=v_use,
                d_obj=d_t,
                U_perp=U_t,
                use_vis=(modality != "rgb_only"),
                use_amo=True,
                use_net=True,
            )

            pose = iaf_out["pose"] if use_iaf else pose_net

            # Zero-cost reuse of Lemma 1 gradients for next iteration's J_b & b_ren
            if dirs_use.shape[0] == self.model.K_dirs and self.model.K_dirs % 4 == 0:
                q = self.model.K_dirs // 4
                idx4 = [2 * q, 3 * q, 0, q]  # -e_x, -e_y, +e_x, +e_y
                signs = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=self.device)
                b_ren_prev = iaf_out["h_ren"][:, idx4] * signs.unsqueeze(0)
                J_b_prev = iaf_out["G_amo"][:, idx4, :] * signs.view(1, 4, 1)
            else:
                b_ren_prev = approx_render_box(pose)
                J_b_prev = None

            b_amo_prev = b_A_asf
            Sigma_A_prev = Sigma_A_next
            H_eff_prev = iaf_out["H_eff"]

            last_H_eff = iaf_out["H_eff"][0].cpu().numpy()
            last_lmin = float(iaf_out["lmin_quotient"][0].item())
            last_logdet = float(iaf_out["logdet_quotient"][0].item())
            last_conf = float(torch.sigmoid(out["conf_logit"][0]).item())
            poses_hist.append(pose[0].cpu().numpy())
            alpha_hist.append(alpha_r)
            fallback_hist.append(fb)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "pose": poses_hist[-1],
            "poses_per_iter": poses_hist,
            "alpha_per_iter": alpha_hist,
            "fallback_per_iter": fallback_hist,
            "H_eff": last_H_eff,
            "lmin_quotient": last_lmin,
            "logdet_quotient": last_logdet,
            "conf": last_conf,
            "score": last_conf + 0.05 * last_logdet,
            "runtime_ms": elapsed_ms,
        }
