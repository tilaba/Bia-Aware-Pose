"""
V4 Combined Setting B Solution — Joint GSO Sparse-3DGS Training for MegaPose-RGB:
  1. Low-Erosion Sparse 3DGS (bg_weight=0.30, opac_thresh=0.08) -> mitigates silhouette shrinkage at source!
  2. MegaPoseSilBiasRefinerV4 (0.27M trainable params atop frozen 2M-scene MegaPose Refiner):
     - Exact-identity (0, 1) RelGate on ResNet34 layer1 (60x80x64)
     - ROTATION-PROTECTED ResAdapter: ZERO 6D rotation residual (protects MegaPose's 2M-scene rotation prior!),
       predicts ONLY [d_vx, d_vy, beta_ray] with multiplicative vz = vz_base * exp(beta_ray)
     - 2-STEP UNROLLED training + exact residual log-depth target beta*_exact = log(z_gt / z_base)!
  3. MegaPoseSilBiasCoarseNetV4 (0.03M trainable params atop frozen 2M-scene MegaPose CoarseNet):
     - Exact-identity (0, 1) RelGate on CoarseNet layer1 (60x80x64)
     - Trained jointly on GSO sparse 3DGS with Pairwise Ranking Loss (L=4 groups) + continuous w*_sil gate target!
"""
import argparse
import glob
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseCoarseNet,
    MegaPoseRefinerNet,
    format_megapose_normals,
    make_front_3views,
    megapose_crop_tf,
    pose_update_megapose,
)
from gaspose.rgb_only.rgb_refiner import LOGIT_095
from gaspose.rgb_only.train_megapose_silbias import (
    build_megapose_sil_cue,
    compute_v3_targets_240x320,
    random_so3,
)


class MegaPoseSilBiasCoarseNetV4(nn.Module):
    """Frozen Official MegaPoseCoarseNet + 0.030M exact-identity (0,1) RelGate on layer1."""

    def __init__(self, mp_coarse: MegaPoseCoarseNet):
        super().__init__()
        self.mp_coarse = mp_coarse
        for p in self.mp_coarse.parameters():
            p.requires_grad = False

        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.gate_out = nn.Conv2d(64, 64, kernel_size=1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def forward(self, x_9: torch.Tensor, m_ren: torch.Tensor, m_qry: torch.Tensor, geo_meta: Optional[torch.Tensor] = None, return_gate: bool = False):
        cue = build_megapose_sil_cue(m_ren, m_qry, geo_meta)
        rel_mid = self.rel_stem(cue)
        G = torch.sigmoid(self.gate_out(rel_mid) + LOGIT_095)
        f1 = self.mp_coarse.forward_until_layer1(x_9)
        f1_mod = (G / 0.95) * f1  # EXACT IDENTITY at init!
        scores = self.mp_coarse.forward_from_layer1(f1_mod)
        if return_gate:
            return scores, G.mean(dim=1, keepdim=True)
        return scores


class MegaPoseSilBiasRefinerV4(nn.Module):
    """
    Frozen Official MegaPoseRefinerNet + 0.27M Rotation-Protected V4 SilBias:
      - Exact-identity (0,1) RelGate on layer1 (60x80x64)
      - Translation-ONLY ResAdapter [d_vx, d_vy, beta_ray]: ZERO perturbation to MegaPose's 6D rotation head!
      - Multiplicative viewing-ray correction: vz_out = vz_base * exp(beta_ray)
    """

    def __init__(self, mp_refiner: MegaPoseRefinerNet):
        super().__init__()
        self.mp_refiner = mp_refiner
        for p in self.mp_refiner.parameters():
            p.requires_grad = False

        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.aux_cls3_head = nn.Conv2d(64, 3, kernel_size=1)
        self.gate_out = nn.Conv2d(64, 64, kernel_size=1)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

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
            nn.Linear(128, 3),  # [d_vx (1), d_vy (1), beta_ray (1)] — ROTATION PROTECTED!
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(self, x_27: torch.Tensor, m_ren: torch.Tensor, m_qry: torch.Tensor, geo_meta: Optional[torch.Tensor] = None, return_aux: bool = False):
        cue = build_megapose_sil_cue(m_ren, m_qry, geo_meta)
        rel_mid = self.rel_stem(cue)
        G = torch.sigmoid(self.gate_out(rel_mid) + LOGIT_095)
        f1 = self.mp_refiner.forward_until_layer1(x_27)
        f1_mod = (G / 0.95) * f1  # EXACT IDENTITY at init!

        base_pose, feat512 = self.mp_refiner.forward_from_layer1(f1_mod)
        res = self.res_adapter(torch.cat([feat512, self.rel_pool(rel_mid)], dim=-1))

        pose_out = base_pose.clone()
        # Rotation 0:6 is UNTOUCHED by ResAdapter (only cleaner via RelGate!)
        pose_out[:, 6:8] = base_pose[:, 6:8] + res[:, 0:2]
        beta_ray = res[:, 2:3]
        pose_out[:, 8:9] = base_pose[:, 8:9] * torch.exp(beta_ray.clamp(-0.35, 0.35))

        if return_aux:
            return pose_out, {
                "base_vz": base_pose[:, 8:9].detach(),
                "cls3_logits": self.aux_cls3_head(rel_mid),
                "gate_mean": G.mean(dim=1, keepdim=True),
                "beta_ray": beta_ray,
            }
        return pose_out


def build_low_erosion_gso_bank(gso_root: str, n_objects: int = 120, n_ref_choices=(4, 4, 6, 8, 12), seed: int = 42):
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    K_np = np.array([[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(dev)
    obj_paths = sorted(glob.glob(os.path.join(gso_root, "*.obj")))
    rng.shuffle(obj_paths)

    bank = []
    t0 = time.time()
    for idx, p in enumerate(obj_paths):
        if len(bank) >= n_objects:
            break
        try:
            mesh = trimesh.load(p, force="mesh")
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) < 30:
                continue
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            verts = verts - 0.5 * (verts.max(axis=0) + verts.min(axis=0))
            diam = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
            if diam < 1e-4:
                continue
            if diam > 0.28 or diam < 0.08:
                td = float(rng.uniform(0.10, 0.22))
                verts = verts * (td / diam)
                diam = td
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)

            n_ref = int(n_ref_choices[len(bank) % len(n_ref_choices)])
            ref_views = []
            az0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(n_ref):
                az = az0 + 2.0 * math.pi * k / n_ref
                el = float(rng.uniform(math.radians(20.0), math.radians(34.0)) if (n_ref >= 8 and k % 2 == 0) else rng.uniform(math.radians(22.0), math.radians(56.0)))
                cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
                z_ax = -cam_dir
                x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
                x_ax /= np.linalg.norm(x_ax) + 1e-8
                y_ax = np.cross(z_ax, x_ax)
                R_o2c = np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32)
                t_o2c = np.array([0.0, 0.0, float(rng.uniform(0.65, 1.05))], dtype=np.float32)
                T = np.eye(4, dtype=np.float32)
                T[:3, :3], T[:3, 3] = R_o2c, t_o2c
                ren = p3d_ren.render_batch(p3d_mesh, torch.from_numpy(T).unsqueeze(0).to(dev), K_t.unsqueeze(0), (480, 640))
                rgb_u8 = ren["rgb"][0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                msk_b = ren["mask"][0, 0].cpu().numpy()
                if int(msk_b.sum()) < 200:
                    continue
                ref_views.append({"rgb": rgb_u8, "mask": msk_b, "R": R_o2c, "t": t_o2c, "K": K_np})
            if len(ref_views) < 4:
                continue

            gs = SparseRGB3DGSObject(device="cuda")
            # Low-erosion 3DGS fitting (bg_weight=0.30, opac_thresh=0.08) + randomized iters for robustness!
            fit_it = int(rng.integers(220, 340))
            gs.fit_from_rgb_views(ref_views, iters=fit_it, grid_res=56, max_points=4500, bg_weight=0.30, opac_thresh=0.08)
            bank.append({"p3d_mesh": p3d_mesh, "gs_obj": gs, "diam_gt": diam, "n_ref": len(ref_views)})
            if len(bank) % 25 == 0:
                print(f"  [GSO-V4 Bank] Built {len(bank)}/{n_objects} low-erosion 3DGS objects ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue
    print(f"[GSO-V4 Bank] Ready: {len(bank)} objects in {time.time()-t0:.1f}s", flush=True)
    return bank, p3d_ren, K_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mp_root", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_rgb")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    render_size = (240, 320)

    bank, p3d_ren, K_t = build_low_erosion_gso_bank(args.gso_root, n_objects=120, seed=args.seed)

    # Load frozen official MegaPose Coarse & Refiner
    mp_c = MegaPoseCoarseNet().to(device)
    sdc = torch.load(os.path.join(args.mp_root, "coarse", "checkpoint.pth.tar"), map_location=device, weights_only=False)
    mp_c.load_state_dict(sdc["state_dict"] if "state_dict" in sdc else sdc, strict=True)
    mp_c.eval()

    mp_r = MegaPoseRefinerNet().to(device)
    sdr = torch.load(os.path.join(args.mp_root, "refiner", "checkpoint.pth.tar"), map_location=device, weights_only=False)
    mp_r.load_state_dict(sdr["state_dict"] if "state_dict" in sdr else sdr, strict=True)
    mp_r.eval()

    coarse_v4 = MegaPoseSilBiasCoarseNetV4(mp_c).to(device)
    refiner_v4 = MegaPoseSilBiasRefinerV4(mp_r).to(device)

    tr_c = [p for p in coarse_v4.parameters() if p.requires_grad]
    tr_r = [p for p in refiner_v4.parameters() if p.requires_grad]
    trainable = tr_c + tr_r
    print(f"[Train MegaPose-V4 Joint] Trainable params: Refiner={sum(p.numel() for p in tr_r)/1e6:.3f}M, Coarse={sum(p.numel() for p in tr_c)/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    save_dir = "/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_joint"
    os.makedirs(save_dir, exist_ok=True)
    coarse_v4.train(); coarse_v4.mp_coarse.eval()
    refiner_v4.train(); refiner_v4.mp_refiner.eval()

    best_loss = float("inf")
    hist = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh, gs_obj = item["p3d_mesh"], item["gs_obj"]
        pts_gs = gs_obj.means_obj
        d_obj = float(torch.linalg.norm(torch.quantile(pts_gs, 0.98, dim=0) - torch.quantile(pts_gs, 0.02, dim=0)).item())
        verts_obj = p3d_mesh.verts_packed()
        if len(verts_obj) > 256:
            verts_obj = verts_obj[torch.linspace(0, len(verts_obj) - 1, 256, dtype=torch.long, device=device)]
        B = args.batch_size  # 8 -> 2 groups of L=4 for CoarseNet ranking!

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.35))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.18, 0.18)) * z, float(rng.uniform(-0.14, 0.14)) * z, z], device=device)

            # Mix large (for CoarseNet ranking & step-1) and small perturbations
            rot_stds = torch.tensor([math.radians(4.0), math.radians(12.0), math.radians(28.0), math.radians(60.0)] * (B // 4), device=device)
            aa_p = torch.randn(B, 3, device=device) * rot_stds.unsqueeze(-1)
            dt_p = torch.stack([
                torch.randn(B, device=device) * 0.015,
                torch.randn(B, device=device) * 0.015,
                torch.randn(B, device=device) * 0.07,
            ], dim=-1)
            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            T_init[:, :3, 3] = T_gt[:, :3, 3] + dt_p
            pts_gt = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_gt[:, :3, :3].transpose(1, 2)) + T_gt[:, :3, 3].unsqueeze(1)

            # ---- Part A: CoarseNet Ranking Inputs (using T_init across 4 error scales!) ----
            tf_c, K_c = megapose_crop_tf(T_init, K_t, d_obj, out_size=render_size, lamb=1.4)
            ren_c_gs = gs_obj.render_batch(T_init, K_c, out_size=render_size, return_geo_meta=True, return_normals=True)
            ren_c_q = p3d_ren.render_batch(p3d_mesh, T_gt, K_c, out_size=render_size, return_normals=False)
            q_rgb_c = ren_c_q["rgb"] / 255.0
            m_qry_c = ren_c_q["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(q_rgb_c) * 0.08).clamp(0.0, 1.0)
            q_rgb_c = torch.where(m_qry_c > 0.5, (q_rgb_c * gain + bias).clamp(0.0, 1.0), bg)
            r_nrm_c = format_megapose_normals(ren_c_gs["normal_map"], ren_c_gs["mask"])
            x_9_c = torch.cat([q_rgb_c, ren_c_gs["rgb"] / 255.0, r_nrm_c], dim=1).float()

            ren_c_cad = p3d_ren.render_batch(p3d_mesh, T_init, K_c, out_size=render_size, return_normals=False)
            w_60_c, _, _ = compute_v3_targets_240x320(ren_c_gs["mask"].float(), ren_c_cad["mask"].float(), sigma_sil=4.0)
            pts_init = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_init[:, :3, :3].transpose(1, 2)) + T_init[:, :3, 3].unsqueeze(1)
            add_init = (pts_init - pts_gt).norm(dim=-1).mean(dim=-1) / max(d_obj, 0.05)

            # ---- Part B: Refiner 2-Step Unrolled Inputs (smaller perturbations inside refiner basin!) ----
            aa_r = (torch.randn(B, 3, device=device) * math.radians(12.0)).clamp(-0.32, 0.32)
            dt_r = torch.stack([
                torch.randn(B, device=device) * 0.012,
                torch.randn(B, device=device) * 0.012,
                torch.randn(B, device=device) * 0.06,
            ], dim=-1)
            T_cur = T_gt.clone()
            T_cur[:, :3, :3] = torch.bmm(so3_exp_map(aa_r), T_gt[:, :3, :3])
            T_cur[:, :3, 3] = T_gt[:, :3, 3] + dt_r

        optimizer.zero_grad(set_to_none=True)
        loss_ref_tot = torch.zeros((), device=device)
        loss_gate_r = torch.zeros((), device=device)
        loss_beta_r = torch.zeros((), device=device)

        # 2-Step Unrolled Refiner Training (exposes adapter to compounded multi-step bias!)
        for unroll_i in range(2):
            with torch.no_grad():
                tf0, K_crop0 = megapose_crop_tf(T_cur, K_t, d_obj, out_size=render_size, lamb=1.4)
                TCV_O = make_front_3views(T_cur)
                TCV_flat = TCV_O.reshape(B * 4, 4, 4)
                _, KV_flat = megapose_crop_tf(TCV_flat, K_t, d_obj, out_size=render_size, lamb=1.4)
                KV_4 = KV_flat.reshape(B, 4, 3, 3); KV_4[:, 0] = K_crop0; KV_flat = KV_4.reshape(B * 4, 3, 3)

                ren_gs = gs_obj.render_batch(TCV_flat, KV_flat, out_size=render_size, return_geo_meta=False, return_normals=True)
                ren_v0 = gs_obj.render_batch(T_cur, K_crop0, out_size=render_size, return_geo_meta=True, return_normals=False)
                r_rgb = (ren_gs["rgb"] / 255.0).reshape(B, 4, 3, render_size[0], render_size[1])
                r_nrm = format_megapose_normals(ren_gs["normal_map"], ren_gs["mask"]).reshape(B, 4, 3, render_size[0], render_size[1])
                renders_24 = torch.cat([r_rgb, r_nrm], dim=2).reshape(B, 24, render_size[0], render_size[1])

                ren_q = p3d_ren.render_batch(p3d_mesh, T_gt, K_crop0, out_size=render_size, return_normals=False)
                q_rgb = ren_q["rgb"] / 255.0
                m_qry = ren_q["mask"].float()
                q_rgb = torch.where(m_qry > 0.5, (q_rgb * gain + bias).clamp(0.0, 1.0), bg)
                x_27 = torch.cat([q_rgb, renders_24], dim=1).float()

                ren_cad0 = p3d_ren.render_batch(p3d_mesh, T_cur, K_crop0, out_size=render_size, return_normals=False)
                m_ren0 = ren_v0["mask"].float()
                w_60, cls_60, _ = compute_v3_targets_240x320(m_ren0, ren_cad0["mask"].float(), sigma_sil=4.0)

            with torch.amp.autocast("cuda", enabled=True):
                pose_raw, aux = refiner_v4(x_27, m_ren0, m_qry, geo_meta=ren_v0["geo_meta"], return_aux=True)
                T_pred = pose_update_megapose(T_cur, K_crop0, pose_raw)
                pts_pred = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_pred[:, :3, :3].transpose(1, 2)) + T_pred[:, :3, 3].unsqueeze(1)
                w_step = 0.4 if unroll_i == 0 else 1.0
                l_add = (pts_pred - pts_gt).abs().mean() / max(d_obj, 0.05)
                l_cls3 = F.cross_entropy(aux["cls3_logits"].float(), cls_60)
                l_gate = F.smooth_l1_loss(aux["gate_mean"].float(), w_60)
                # EXACT residual log-depth target: beta*_exact = log(z_gt / (z_cur * base_vz))!
                z_base = (T_cur[:, 2:3, 3] * aux["base_vz"].float().clamp(0.2, 5.0)).clamp(min=0.1)
                beta_exact = torch.log(T_gt[:, 2:3, 3] / z_base).clamp(-0.35, 0.35)
                l_beta = F.smooth_l1_loss(aux["beta_ray"].float(), beta_exact)

                loss_ref_tot = loss_ref_tot + w_step * (l_add + 0.15 * l_cls3 + 0.25 * l_gate + 1.0 * l_beta)
                loss_gate_r = loss_gate_r + l_gate.detach()
                loss_beta_r = loss_beta_r + l_beta.detach()
            T_cur = T_pred.detach()

        # CoarseNet Pairwise Ranking Loss (2 groups of L=4) + w*_sil gate supervision!
        with torch.amp.autocast("cuda", enabled=True):
            sc_c, g_c = coarse_v4(x_9_c, ren_c_gs["mask"].float(), m_qry_c, geo_meta=ren_c_gs["geo_meta"], return_gate=True)
            sc_grp = sc_c.float().reshape(B // 4, 4)
            err_grp = add_init.reshape(B // 4, 4)
            s_diff = sc_grp.unsqueeze(2) - sc_grp.unsqueeze(1)
            e_diff = err_grp.unsqueeze(1) - err_grp.unsqueeze(2)  # >0 when i better than j
            valid_p = e_diff > 0.05
            loss_rank = F.softplus(-s_diff[valid_p]).mean() if valid_p.any() else torch.zeros((), device=device)
            loss_c_gate = F.smooth_l1_loss(g_c.float(), w_60_c)
            loss = loss_ref_tot + 0.10 * loss_rank + 0.20 * loss_c_gate

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        hist.append({"tot": float(loss.item()), "ref": float(loss_ref_tot.item()), "rank": float(loss_rank.item()), "beta": float(loss_beta_r.item())})
        if step % 200 == 0 or step == 1 or step == args.steps:
            at = float(np.mean([r["tot"] for r in hist[-50:]]))
            ar = float(np.mean([r["ref"] for r in hist[-50:]]))
            ak = float(np.mean([r["rank"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            print(f"[MP-V4-Joint] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | tot={at:.4f} (ref={ar:.4f}, rank={ak:.4f}, beta={ab:.4f})", flush=True)
            if at < best_loss:
                best_loss = at
                torch.save({"refiner": refiner_v4.state_dict(), "coarse": coarse_v4.state_dict(), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"refiner": refiner_v4.state_dict(), "coarse": coarse_v4.state_dict(), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[MP-V4-Joint] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
