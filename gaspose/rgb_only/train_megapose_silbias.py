"""
Train V3 SilBias Plugin + Equal-Information Control atop FROZEN Official MegaPose-RGB Refiner
(refiner-rgb-653307694, 2M-scene pretrained ResNet34, 27-ch 4-view input) on GSO Sparse 3DGS!
  - Exact-identity (0, 1) RelGate on ResNet layer1 (60x80x64): f1_mod = (G / 0.95) * f1
  - Multiplicative viewing-ray ResAdapter: vz = vz_base * exp(beta_ray)
  - Continuous WLS w*_sil + 3-class CE (match/infl/eros) + auxiliary beta* supervision
  - Trains BOTH 'sil_bias' AND 'equal_info' (same 6-ch cue + same supervision, NO (0,1) gate / mult structure)
"""
import argparse
import math
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.transforms import so3_exp_map
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.rgb3dgs.train_theory_gs_refiner import build_gso_sparse_3dgs_bank
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseRefinerNet,
    format_megapose_normals,
    make_front_3views,
    megapose_crop_tf,
    pose_update_megapose,
)
from gaspose.rgb_only.rgb_refiner import LOGIT_095


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def build_megapose_sil_cue(
    m_ren: torch.Tensor,
    m_qry: torch.Tensor,
    geo_meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """6-ch depth-free silhouette & hull-seam cue at (B, 6, 240, 320)."""
    if geo_meta is None:
        m_rel = m_ren
        m_seam = 0.5 * m_ren
        m_scl = 0.5 * m_ren
    else:
        m_rel, m_seam, m_scl = geo_meta[:, 0:1], geo_meta[:, 1:2], geo_meta[:, 2:3]
    sil_signed = m_ren - m_qry
    sil_abs = sil_signed.abs()
    eroded = -F.max_pool2d(-m_ren, kernel_size=7, stride=1, padding=3)
    edge_band = (m_ren - eroded).clamp(0.0, 1.0)
    return torch.cat([m_rel, m_seam, m_scl, sil_signed, sil_abs, edge_band], dim=1)


class MegaPoseSilBiasRefiner(nn.Module):
    """
    Frozen Official MegaPoseRefinerNet + 0.28M V3 SilBias (or Equal-Info Control):
      - variant='sil_bias'   : exact-identity (0,1) RelGate on layer1 + multiplicative vz * exp(beta_ray)
      - variant='equal_info' : same 6-ch cue & supervision, unbounded additive residual on layer1 + additive vz
    """

    def __init__(self, mp_refiner: MegaPoseRefinerNet, variant: str = "sil_bias"):
        super().__init__()
        assert variant in ("sil_bias", "equal_info")
        self.variant = variant
        self.mp_refiner = mp_refiner
        for p in self.mp_refiner.parameters():
            p.requires_grad = False

        # Downsample 240x320 -> 60x80 (exact match to ResNet34 layer1!)
        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.aux_cls3_head = nn.Conv2d(64, 3, kernel_size=1)
        self.feat_mod_out = nn.Conv2d(64, 64, kernel_size=1)
        nn.init.zeros_(self.feat_mod_out.weight)
        nn.init.zeros_(self.feat_mod_out.bias)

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
            nn.Linear(128, 9),  # [d_rot6d (6), d_vxvy (2), beta_ray (1)]
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(
        self,
        x_27: torch.Tensor,
        m_ren: torch.Tensor,
        m_qry: torch.Tensor,
        geo_meta: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        cue = build_megapose_sil_cue(m_ren, m_qry, geo_meta)
        rel_mid = self.rel_stem(cue)  # (B, 64, 60, 80)

        f1 = self.mp_refiner.forward_until_layer1(x_27)  # (B, 64, 60, 80)
        if self.variant == "sil_bias":
            G = torch.sigmoid(self.feat_mod_out(rel_mid) + LOGIT_095)
            f1_mod = (G / 0.95) * f1  # EXACT IDENTITY at init!
            gate_mean = G.mean(dim=1, keepdim=True)
        else:
            f1_mod = f1 + self.feat_mod_out(rel_mid)
            gate_mean = None

        base_pose, feat512 = self.mp_refiner.forward_from_layer1(f1_mod)
        res = self.res_adapter(torch.cat([feat512, self.rel_pool(rel_mid)], dim=-1))

        pose_out = base_pose.clone()
        pose_out[:, 0:6] = base_pose[:, 0:6] + res[:, 0:6]
        pose_out[:, 6:8] = base_pose[:, 6:8] + res[:, 6:8]
        beta_ray = res[:, 8:9]
        if self.variant == "sil_bias":
            # Multiplicative viewing-ray correction: vz_out = vz_base * exp(beta_ray)
            pose_out[:, 8:9] = base_pose[:, 8:9] * torch.exp(beta_ray.clamp(-0.35, 0.35))
        else:
            pose_out[:, 8:9] = base_pose[:, 8:9] + beta_ray

        if return_aux:
            return pose_out, {
                "cls3_logits": self.aux_cls3_head(rel_mid),
                "gate_mean": gate_mean,
                "beta_ray": beta_ray,
            }
        return pose_out


def compute_v3_targets_240x320(m_gs: torch.Tensor, m_cad: torch.Tensor, sigma_sil: float = 4.0):
    B = m_gs.shape[0]
    device = m_gs.device
    mg_np = (m_gs[:, 0].cpu().numpy() > 0.5)
    mc_np = (m_cad[:, 0].cpu().numpy() > 0.5)
    w_full = np.ones((B, 1, 240, 320), dtype=np.float32)
    cls_full = np.zeros((B, 1, 240, 320), dtype=np.float32)
    beta_gt = np.zeros((B, 1), dtype=np.float32)
    s2 = sigma_sil ** 2
    for i in range(B):
        mg, mc = mg_np[i], mc_np[i]
        d_out = distance_transform_edt(~mc)
        d_in = distance_transform_edt(mc)
        infl = mg & (~mc)
        eros = (~mg) & mc
        delta = np.where(infl, d_out, np.where(eros, -d_in, 0.0))
        w_full[i, 0] = s2 / (s2 + delta ** 2)
        cls_full[i, 0] = np.where(infl, 1.0, np.where(eros, 2.0, 0.0))
        ag, ac = float(mg.sum()), float(mc.sum())
        if ag > 50 and ac > 50:
            beta_gt[i, 0] = -0.5 * math.log(ag / ac)
    w_60 = F.avg_pool2d(torch.from_numpy(w_full).to(device), kernel_size=4, stride=4).clamp(0.05, 1.0)
    cls_60 = F.interpolate(torch.from_numpy(cls_full).to(device), size=(60, 80), mode="nearest")[:, 0].long()
    beta_t = torch.from_numpy(beta_gt).to(device).clamp(-0.25, 0.25)
    return w_60, cls_60, beta_t


def train_variant(variant: str, bank, p3d_ren, K_t, mp_ckpt: str, steps: int = 800, batch_size: int = 8, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")

    mp_ref = MegaPoseRefinerNet().to(device)
    sd = torch.load(mp_ckpt, map_location=device, weights_only=False)
    mp_ref.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd, strict=True)
    mp_ref.eval()

    model = MegaPoseSilBiasRefiner(mp_ref, variant=variant).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"\n[Train MegaPose-{variant}] Trainable params = {sum(p.numel() for p in trainable)/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    save_dir = f"/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_{variant}"
    os.makedirs(save_dir, exist_ok=True)
    model.train()
    model.mp_refiner.eval()  # strictly lock frozen MegaPose BN stats!

    render_size = (240, 320)
    best_loss = float("inf")
    hist = []
    t0 = time.time()

    for step in range(1, steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh, gs_obj = item["p3d_mesh"], item["gs_obj"]
        pts_gs = gs_obj.means_obj
        ext = torch.quantile(pts_gs, 0.98, dim=0) - torch.quantile(pts_gs, 0.02, dim=0)
        d_obj = float(torch.linalg.norm(ext).item())
        verts_obj = p3d_mesh.verts_packed()
        if len(verts_obj) > 256:
            verts_obj = verts_obj[torch.linspace(0, len(verts_obj) - 1, 256, dtype=torch.long, device=device)]
        B = batch_size

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.35))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.18, 0.18)) * z, float(rng.uniform(-0.14, 0.14)) * z, z], device=device)

            coarse = (step % 2 == 0)
            rot_std = math.radians(15.0) if coarse else math.radians(5.0)
            tr_xy = 0.015 if coarse else 0.005
            tr_z = 0.06 if coarse else 0.02
            aa_p = (torch.randn(B, 3, device=device) * rot_std).clamp(-0.38, 0.38)
            dt_p = torch.stack([
                torch.randn(B, device=device) * tr_xy,
                torch.randn(B, device=device) * tr_xy,
                torch.randn(B, device=device) * tr_z,
            ], dim=-1)
            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            T_init[:, :3, 3] = T_gt[:, :3, 3] + dt_p

            tf0, K_crop0 = megapose_crop_tf(T_init, K_t, d_obj, out_size=render_size, lamb=1.4)
            TCV_O = make_front_3views(T_init)  # (B, 4, 4, 4)
            TCV_flat = TCV_O.reshape(B * 4, 4, 4)
            _, KV_flat = megapose_crop_tf(TCV_flat, K_t, d_obj, out_size=render_size, lamb=1.4)
            KV_4 = KV_flat.reshape(B, 4, 3, 3)
            KV_4[:, 0] = K_crop0
            KV_flat = KV_4.reshape(B * 4, 3, 3)

            # Render 4 views from SPARSE 3DGS (RGB + normals; View 0 also gets geo_meta!)
            ren_gs = gs_obj.render_batch(TCV_flat, KV_flat, out_size=render_size, return_geo_meta=False, return_normals=True)
            ren_v0 = gs_obj.render_batch(T_init, K_crop0, out_size=render_size, return_geo_meta=True, return_normals=False)
            r_rgb = (ren_gs["rgb"] / 255.0).reshape(B, 4, 3, render_size[0], render_size[1])
            r_nrm = format_megapose_normals(ren_gs["normal_map"], ren_gs["mask"]).reshape(B, 4, 3, render_size[0], render_size[1])
            renders_24 = torch.cat([r_rgb, r_nrm], dim=2).reshape(B, 24, render_size[0], render_size[1])

            # Render query B from TRUE GSO CAD at T_gt with random clutter + color jitter
            ren_q = p3d_ren.render_batch(p3d_mesh, T_gt, K_crop0, out_size=render_size, return_normals=False)
            q_rgb = ren_q["rgb"] / 255.0
            m_qry = ren_q["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            q_rgb = (q_rgb * gain + bias).clamp(0.0, 1.0)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(q_rgb) * 0.08).clamp(0.0, 1.0)
            q_rgb = torch.where(m_qry > 0.5, q_rgb, bg)
            x_27 = torch.cat([q_rgb, renders_24], dim=1).float()

            # Exact CAD mask at T_init -> continuous V3 WLS target + 3-class CE + beta*
            ren_cad0 = p3d_ren.render_batch(p3d_mesh, T_init, K_crop0, out_size=render_size, return_normals=False)
            m_ren0 = ren_v0["mask"].float()
            w_60, cls_60, beta_gt = compute_v3_targets_240x320(m_ren0, ren_cad0["mask"].float(), sigma_sil=4.0)

            pts_gt = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_gt[:, :3, :3].transpose(1, 2)) + T_gt[:, :3, 3].unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            pose_raw, aux = model(x_27, m_ren0, m_qry, geo_meta=ren_v0["geo_meta"], return_aux=True)
            T_pred = pose_update_megapose(T_init, K_crop0, pose_raw)
            pts_pred = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_pred[:, :3, :3].transpose(1, 2)) + T_pred[:, :3, 3].unsqueeze(1)
            # Normalized ADD L1 loss (in units of object diameter -> scale-invariant across objects!)
            loss_pose = (pts_pred - pts_gt).abs().mean() / max(d_obj, 0.05)
            loss_cls3 = F.cross_entropy(aux["cls3_logits"].float(), cls_60)
            loss_gate = F.smooth_l1_loss(aux["gate_mean"].float(), w_60) if aux["gate_mean"] is not None else torch.zeros((), device=device)
            loss_beta = F.smooth_l1_loss(aux["beta_ray"].float(), beta_gt)
            loss = loss_pose + 0.15 * loss_cls3 + 0.25 * loss_gate + 0.40 * loss_beta

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        hist.append({"loss": float(loss.item()), "pose": float(loss_pose.item()), "gate": float(loss_gate.item()), "beta": float(loss_beta.item())})
        if step % 200 == 0 or step == 1 or step == steps:
            al = float(np.mean([r["loss"] for r in hist[-50:]]))
            ap = float(np.mean([r["pose"] for r in hist[-50:]]))
            ag = float(np.mean([r["gate"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            print(f"  [MP-{variant:10s}] step {step:3d}/{steps} ({time.time()-t0:4.1f}s) | tot={al:.4f} (add={ap:.4f}, gate={ag:.4f}, beta={ab:.4f})", flush=True)
            if al < best_loss:
                best_loss = al
                torch.save({"model": model.state_dict(), "variant": variant, "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "variant": variant, "step": steps}, os.path.join(save_dir, "model_last.pth"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mp_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_rgb/refiner/checkpoint.pth.tar")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()

    bank, p3d_ren, K_t = build_gso_sparse_3dgs_bank(args.gso_root, n_objects=120, n_ref_choices=(4, 4, 6, 8, 12), fit_iters=260, seed=42)
    for v in ("sil_bias", "equal_info"):
        train_variant(v, bank, p3d_ren, K_t, args.mp_ckpt, steps=args.steps, batch_size=8, seed=42)
    print("\nFinished training MegaPose-RGB SilBias & Equal-Info!", flush=True)


if __name__ == "__main__":
    main()
