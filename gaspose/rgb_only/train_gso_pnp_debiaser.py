"""
Stage 2: GSO-Trained High-Precision SilBias PnP De-Biaser (ZERO LINEMOD data!):
  Designed specifically to polish Stage 1 (DINOv2 + LoFTR + 3DGS Weighted LM-PnP, already at ~2 deg rot & 95.5% P2D):
    - Input (15 ch at 160x160): [q_rgb (3), r_rgb (3), r_nrm (3), M_ren (1), M_qry (1), M_ren - M_qry (1), geo_meta (3)]
    - Exact-identity (0, 1) RelGate on silhouette-bias cues -> modulates appearance/normal features
    - Zero-initialized multiplicative viewing-ray de-biaser: t_out = t_cur * exp(beta_ray) + lateral d_xy + small rotation polish d_om
    - Trained on 60 GSO objects reconstructed with Adaptive 96^3 Soft-Vote 3DGS (N in {16, 32, 64})
      inside the tight high-precision PnP basin (rot <= 10 deg, |dz/z| <= 6%)!
"""
import argparse
import glob
import math
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb_only.megapose_rgb import format_megapose_normals, megapose_crop_tf
from gaspose.rgb_only.rgb_refiner import LOGIT_095
from gaspose.rgb_only.train_megapose_silbias import random_so3


def compute_gate_target_hw(m_gs: torch.Tensor, m_cad: torch.Tensor, sigma_sil: float = 3.0, out_hw=(40, 40)) -> torch.Tensor:
    B, _, H, W = m_gs.shape
    gs_np = (m_gs[:, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
    cad_np = (m_cad[:, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
    w_full = np.ones((B, 1, H, W), dtype=np.float32)
    s2 = float(sigma_sil) ** 2
    for i in range(B):
        xor = gs_np[i] ^ cad_np[i]
        if xor.any():
            d_out = cv2.distanceTransform(1 - cad_np[i], cv2.DIST_L2, 5)
            d_in = cv2.distanceTransform(cad_np[i], cv2.DIST_L2, 5)
            delta = np.where(xor > 0, np.where(gs_np[i] > 0, d_out, d_in), 0.0)
            w_full[i, 0] = s2 / (s2 + delta ** 2)
    return F.interpolate(torch.from_numpy(w_full).to(m_gs.device), size=out_hw, mode="area")


class PnPSilBiasDebiaserNet(nn.Module):
    """Lightweight (~0.35M) Exact-Identity High-Precision PnP De-Biaser with (0,1) RelGate + Multiplicative beta_ray."""

    def __init__(self):
        super().__init__()
        # Appearance + Normal stem (9 ch -> 64 ch at 40x40)
        self.app_stem = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # Depth-free Silhouette-Bias Cue stem (6 ch -> 64 ch at 40x40)
        self.cue_stem = nn.Sequential(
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

        # Shared encoder on gated features + cue features (128 ch -> 256 ch)
        self.enc = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6),  # [beta_ray (1), d_ux (1), d_uy (1), d_omega (3)]
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        q_rgb: torch.Tensor,
        r_rgb: torch.Tensor,
        r_nrm: torch.Tensor,
        m_ren: torch.Tensor,
        m_qry: torch.Tensor,
        geo_meta: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        B, _, H, W = q_rgb.shape
        if geo_meta is None:
            geo_meta = torch.zeros((B, 3, H, W), dtype=q_rgb.dtype, device=q_rgb.device)
        x_app = torch.cat([q_rgb, r_rgb, r_nrm], dim=1)
        x_cue = torch.cat([m_ren, m_qry, m_ren - m_qry, geo_meta], dim=1)

        f_app = self.app_stem(x_app)
        f_cue = self.cue_stem(x_cue)
        G = torch.sigmoid(self.gate_out(f_cue) + LOGIT_095)
        f_mod = (G / 0.95) * f_app  # Exact identity at init

        feat = self.enc(torch.cat([f_mod, f_cue], dim=1))
        out = self.head(feat)

        beta_ray = out[:, 0:1].clamp(-0.12, 0.12)
        d_xy_norm = out[:, 1:3].clamp(-0.04, 0.04)  # normalized by z (tangent space)
        d_om = out[:, 3:6].clamp(-0.08, 0.08)       # <= ~4.5 deg rotation polish

        if return_aux:
            return beta_ray, d_xy_norm, d_om, {"gate_mean": G.mean(dim=1, keepdim=True)}
        return beta_ray, d_xy_norm, d_om


def apply_debias_update(T_cur: torch.Tensor, beta_ray: torch.Tensor, d_xy_norm: torch.Tensor, d_om: torch.Tensor) -> torch.Tensor:
    """Apply multiplicative viewing-ray scale + lateral shift + small SO(3) rotation polish."""
    R_cur = T_cur[:, :3, :3]
    t_cur = T_cur[:, :3, 3]
    dR = so3_exp_map(d_om)
    R_new = torch.bmm(dR, R_cur)

    # Multiplicative update along viewing ray!
    scale = torch.exp(beta_ray)  # (B, 1)
    t_scaled = t_cur * scale
    z = t_scaled[:, 2:3].clamp(min=0.1)
    t_new = torch.cat([t_scaled[:, 0:2] + d_xy_norm * z, t_scaled[:, 2:3]], dim=-1)

    T_out = torch.eye(4, dtype=T_cur.dtype, device=T_cur.device).unsqueeze(0).repeat(T_cur.shape[0], 1, 1)
    T_out[:, :3, :3] = R_new
    T_out[:, :3, 3] = t_new
    return T_out


def build_gso_highres_bank(gso_root: str, n_objects: int = 60, n_ref_choices=(16, 32, 64), seed: int = 42):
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
            # Emphasize small-to-medium LINEMOD-scale objects (0.09m - 0.22m)!
            td = float(rng.uniform(0.09, 0.22))
            verts = verts * (td / diam)
            diam = td
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)

            n_ref = int(n_ref_choices[len(bank) % len(n_ref_choices)])
            ref_views = []
            az0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(n_ref):
                az = az0 + 2.0 * math.pi * k / n_ref
                el = float(rng.uniform(math.radians(18.0), math.radians(32.0)) if (k % 2 == 0) else rng.uniform(math.radians(40.0), math.radians(62.0)))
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
            if len(ref_views) < 8:
                continue

            gs_obj = SparseRGB3DGSObject(device="cuda")
            gs_obj.fit_from_rgb_views(ref_views, iters=450, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.30, opac_thresh=0.08)
            bank.append({"p3d_mesh": p3d_mesh, "gs_obj": gs_obj, "diam": diam, "n_ref": n_ref})
            if len(bank) % 15 == 0:
                print(f"  [GSO-96^3 Bank] Built {len(bank)}/{n_objects} objects ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue
    print(f"[GSO-96^3 Bank] Ready: {len(bank)} objects in {time.time()-t0:.1f}s", flush=True)
    return bank, p3d_ren, K_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_objects", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    bank, p3d_ren, K_t = build_gso_highres_bank(args.gso_root, n_objects=args.n_objects, seed=args.seed)
    model = PnPSilBiasDebiaserNet().to(device)
    print(f"[Train PnPSilBiasDebiaserNet] Params: {sum(p.numel() for p in model.parameters())/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    save_dir = "/home/yluo/buffer/MAPPose/gaspose/checkpoints/pnp_silbias_debiaser"
    os.makedirs(save_dir, exist_ok=True)
    model.train()

    crop_sz = (160, 160)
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
        B = args.batch_size

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.30))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.18, 0.18)) * z, float(rng.uniform(-0.14, 0.14)) * z, z], device=device)

            # High-precision Stage-1 PnP basin: rot ~3.5 deg, |dz/z| ~2.5% (centered slightly positive like real PnP!)
            aa = (torch.randn(B, 3, device=device) * math.radians(3.5)).clamp(-0.14, 0.14)
            rel_z_err = (torch.randn(B, 1, device=device) * 0.025 + 0.008).clamp(-0.08, 0.08)
            d_xy = torch.randn(B, 2, device=device) * 0.005

            T_cur = T_gt.clone()
            T_cur[:, :3, :3] = torch.bmm(so3_exp_map(aa), T_gt[:, :3, :3])
            T_cur[:, :3, 3] = T_gt[:, :3, 3] * (1.0 + rel_z_err)
            T_cur[:, :2, 3] = T_cur[:, :2, 3] + d_xy

            _, K_crop = megapose_crop_tf(T_cur, K_t, d_obj, out_size=crop_sz, lamb=1.4)
            ren_gs = gs_obj.render_batch(T_cur, K_crop, out_size=crop_sz, return_geo_meta=True, return_normals=True)
            ren_q = p3d_ren.render_batch(p3d_mesh, T_gt, K_crop, out_size=crop_sz, return_normals=False)
            ren_cad = p3d_ren.render_batch(p3d_mesh, T_cur, K_crop, out_size=crop_sz, return_normals=False)

            r_rgb = (ren_gs["rgb"] / 255.0).float()
            r_nrm = format_megapose_normals(ren_gs["normal_map"], ren_gs["mask"]).float()
            m_ren = ren_gs["mask"].float()
            geo_meta = ren_gs["geo_meta"].float()

            q_rgb = (ren_q["rgb"] / 255.0).float()
            m_qry = ren_q["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(q_rgb) * 0.08).clamp(0.0, 1.0)
            q_rgb = torch.where(m_qry > 0.5, (q_rgb * gain + bias).clamp(0.0, 1.0), bg)

            # Continuous Proposition-2 gate target downsampled to 40x40
            w_40 = compute_gate_target_hw(m_ren, ren_cad["mask"].float(), sigma_sil=3.0, out_hw=(40, 40))

            pts_gt = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_gt[:, :3, :3].transpose(1, 2)) + T_gt[:, :3, 3].unsqueeze(1)
            beta_gt = torch.log(T_gt[:, 2:3, 3] / T_cur[:, 2:3, 3].clamp(min=0.1)).clamp(-0.12, 0.12)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            beta_ray, d_xy_norm, d_om, aux = model(q_rgb, r_rgb, r_nrm, m_ren, m_qry, geo_meta=geo_meta, return_aux=True)
            T_pred = apply_debias_update(T_cur, beta_ray.float(), d_xy_norm.float(), d_om.float())
            pts_pred = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_pred[:, :3, :3].transpose(1, 2)) + T_pred[:, :3, 3].unsqueeze(1)

            l_add = (pts_pred - pts_gt).norm(dim=-1).mean() / max(d_obj, 0.05)
            l_beta = F.smooth_l1_loss(beta_ray.float(), beta_gt, beta=0.01)
            l_gate = F.smooth_l1_loss(aux["gate_mean"].float(), w_40)
            loss = l_add + 4.0 * l_beta + 0.25 * l_gate

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        hist.append({"tot": float(loss.item()), "add": float(l_add.item()), "beta": float(l_beta.item())})
        if step % 200 == 0 or step == 1 or step == args.steps:
            at = float(np.mean([r["tot"] for r in hist[-50:]]))
            aa = float(np.mean([r["add"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            print(f"[PnP-Debiaser] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | tot={at:.4f} (add={aa:.4f}, beta={ab:.5f})", flush=True)
            if at < best_loss:
                best_loss = at
                torch.save({"model": model.state_dict(), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[PnP-Debiaser] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
