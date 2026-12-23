"""
V3 Unified Pure-RGB Ablation Models & Shared-Bank GSO Trainer:
  Builds the GSO sparse-3DGS bank ONCE, then trains 4 strictly controlled variants on the exact
  same frozen PureRGBRefineNet backbone, exact same seeds, and exact same continuous V3 WLS targets:
    1. gate_only   : Exact-identity (0, 1) RelGate [a_tilde = (G / 0.95) * a], NO ResAdapter (beta = 0)
    2. beta_only   : Multiplicative viewing-ray ResAdapter (with beta* supervision), NO RelGate (G = 1)
    3. full_v3     : BOTH exact-identity (0, 1) RelGate + multiplicative ResAdapter + continuous w* + 3-class CE + beta*
    4. equal_info  : Equal-Information Equal-Capacity Control — SAME 6-ch cue + SAME 3-class CE & beta* supervision,
                     ONLY removing the theoretical structure (unbounded additive feature residual + unconstrained 3D delta)
"""
import argparse
import json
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
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.rgb3dgs.train_theory_gs_refiner import build_gso_sparse_3dgs_bank
from gaspose.rgb_only.rgb_refiner import (
    LOGIT_095,
    PureRGBRefineNet,
    build_depthfree_sil_cue,
    encode_rgb_pose_target,
)


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


class V3AblationRGBRefiner(nn.Module):
    """Unified wrapper supporting 'gate_only', 'beta_only', 'full_v3', and 'equal_info'."""

    def __init__(self, backbone: PureRGBRefineNet, variant: str = "full_v3"):
        super().__init__()
        assert variant in ("gate_only", "beta_only", "full_v3", "equal_info")
        self.variant = variant
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.rot_normalizer = backbone.rot_normalizer

        self.rel_stem = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # 3-class boundary head: 0=match, 1=inflation (M_gs>M_cad), 2=erosion (M_gs<M_cad)
        self.aux_cls3_head = nn.Conv2d(64, 3, kernel_size=1)

        if variant in ("gate_only", "full_v3", "equal_info"):
            self.feat_mod_out = nn.Conv2d(64, 128, kernel_size=1)
            nn.init.zeros_(self.feat_mod_out.weight)
            nn.init.zeros_(self.feat_mod_out.bias)

        if variant in ("beta_only", "full_v3", "equal_info"):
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
                nn.Linear(128, 6),  # [du, dv, beta_ray (or dz), dr(3)]
            )
            nn.init.zeros_(self.res_adapter[-1].weight)
            nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(self, A: torch.Tensor, B: torch.Tensor, geo_meta: Optional[torch.Tensor] = None, return_aux: bool = False) -> Dict[str, torch.Tensor]:
        cue = build_depthfree_sil_cue(A, B, geo_meta)
        a, b = self.backbone.forward_features(A, B)
        rel_mid = self.rel_stem(cue)

        gate_mean = None
        if self.variant in ("gate_only", "full_v3"):
            # EXACT IDENTITY at init: G = sigmoid(0 + logit(0.95)) = 0.95 -> (G / 0.95) = 1.000000!
            G = torch.sigmoid(self.feat_mod_out(rel_mid) + LOGIT_095)
            a_mod = (G / 0.95) * a
            gate_mean = G.mean(dim=1, keepdim=True)
        elif self.variant == "equal_info":
            # Same 6-ch cue, NO (0,1) gate bound -> unbounded additive feature residual (init=0 -> exact identity)
            a_mod = a + self.feat_mod_out(rel_mid)
        else:  # beta_only
            a_mod = a

        base = self.backbone.forward_head(a_mod, b)

        if self.variant in ("beta_only", "full_v3", "equal_info"):
            res = self.res_adapter(torch.cat([base["pooled"], self.rel_pool(rel_mid)], dim=-1))
            d_uv = base["d_uv"] + res[:, :2]
            beta_ray = res[:, 2:3]
            d_logz = base["d_logz"] + beta_ray
            rot = base["rot"] + res[:, 3:6]
        else:  # gate_only
            d_uv, d_logz, rot = base["d_uv"], base["d_logz"], base["rot"]
            beta_ray = torch.zeros_like(d_logz)

        out = {"d_uv": d_uv, "d_logz": d_logz, "rot": rot}
        if return_aux:
            out["cls3_logits"] = self.aux_cls3_head(rel_mid)
            out["gate_mean"] = gate_mean
            out["beta_ray"] = beta_ray
        return out


def compute_v3_continuous_targets(m_gs_160: torch.Tensor, m_cad_160: torch.Tensor, sigma_sil: float = 3.0):
    """
    Exact V3 continuous WLS target & 3-class boundary target + auxiliary beta* scale target:
      - w*_sil(u) = sigma_sil^2 / (sigma_sil^2 + delta_sil(u)^2), area-averaged to 40x40
      - cls3: 0=match, 1=inflation (M_gs>M_cad), 2=erosion (M_gs<M_cad) at 40x40
      - beta_gt = -log(sqrt(A_gs / A_cad)) (exact multiplicative scale correction!)
    """
    B = m_gs_160.shape[0]
    device = m_gs_160.device
    m_gs_np = (m_gs_160[:, 0].cpu().numpy() > 0.5)
    m_cad_np = (m_cad_160[:, 0].cpu().numpy() > 0.5)

    w_160 = np.ones((B, 1, 160, 160), dtype=np.float32)
    cls_160 = np.zeros((B, 1, 160, 160), dtype=np.float32)
    beta_gt = np.zeros((B, 1), dtype=np.float32)

    s2 = sigma_sil ** 2
    for i in range(B):
        mg, mc = m_gs_np[i], m_cad_np[i]
        d_out = distance_transform_edt(~mc)
        d_in = distance_transform_edt(mc)
        infl = mg & (~mc)
        eros = (~mg) & mc
        delta = np.where(infl, d_out, np.where(eros, -d_in, 0.0))
        w_160[i, 0] = s2 / (s2 + delta ** 2)
        cls_160[i, 0] = np.where(infl, 1.0, np.where(eros, 2.0, 0.0))
        a_g, a_c = float(mg.sum()), float(mc.sum())
        if a_g > 50 and a_c > 50:
            beta_gt[i, 0] = -0.5 * math.log(a_g / a_c)

    w_40 = F.avg_pool2d(torch.from_numpy(w_160).to(device), kernel_size=4, stride=4).clamp(0.05, 1.0)
    # Majority/nearest downsample for 3-class target at 40x40
    cls_40 = F.interpolate(torch.from_numpy(cls_160).to(device), size=(40, 40), mode="nearest")[:, 0].long()
    beta_t = torch.from_numpy(beta_gt).to(device).clamp(-0.25, 0.25)
    return w_40, cls_40, beta_t


def train_one_variant(variant: str, bank, p3d_ren, K_t, backbone_ckpt: str, steps: int = 800, batch_size: int = 16, seed: int = 42):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")

    backbone = PureRGBRefineNet().to(device)
    ck = torch.load(backbone_ckpt, map_location=device)
    backbone.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    backbone.eval()

    model = V3AblationRGBRefiner(backbone, variant=variant).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable) / 1e6
    print(f"\n[Train V3:{variant}] Trainable params = {n_params:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    save_dir = f"/home/yluo/buffer/MAPPose/gaspose/checkpoints/v3_{variant}"
    os.makedirs(save_dir, exist_ok=True)
    model.train()
    model.backbone.eval()

    best_loss = float("inf")
    hist = []
    t0 = time.time()
    for step in range(1, steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh, gs_obj = item["p3d_mesh"], item["gs_obj"]
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        B = batch_size
        d_t = torch.full((B,), d_obj, dtype=torch.float32, device=device)

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.35))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.2, 0.2)) * z, float(rng.uniform(-0.15, 0.15)) * z, z], device=device)

            coarse = (step % 2 == 0)
            rot_std = math.radians(14.0) if coarse else math.radians(5.0)
            uv_std = 0.10 if coarse else 0.04
            logz_std = 0.14 if coarse else 0.05
            aa_p = (torch.randn(B, 3, device=device) * rot_std).clamp(-0.34, 0.34)
            dlogz_p = (torch.randn(B, device=device) * logz_std).clamp(-0.30, 0.30)
            duv_p = (torch.randn(B, 2, device=device) * uv_std).clamp(-0.30, 0.30)

            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            z_init = T_gt[:, 2, 3] * torch.exp(dlogz_p)
            ang_r = radius / T_gt[:, 2, 3]
            T_init[:, 0, 3] = (T_gt[:, 0, 3] / T_gt[:, 2, 3] + duv_p[:, 0] * ang_r) * z_init
            T_init[:, 1, 3] = (T_gt[:, 1, 3] / T_gt[:, 2, 3] + duv_p[:, 1] * ang_r) * z_init
            T_init[:, 2, 3] = z_init

            tf_crops = tf_from_pose_box3d(T_init, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
            K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))

            renA = gs_obj.render_batch(T_init, K_eff, out_size=(160, 160), return_geo_meta=True)
            rgbA, xyzA, geoA, m_gs_160 = renA["rgb"] / 255.0, renA["xyz_map"], renA["geo_meta"], renA["mask"].float()
            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = ((xyzA - center) / radius).masked_fill(invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0)
            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()

            renA_cad = p3d_ren.render_batch(p3d_mesh, T_init, K_eff, out_size=(160, 160))
            w_40, cls_40, beta_gt = compute_v3_continuous_targets(m_gs_160, renA_cad["mask"].float(), sigma_sil=3.0)

            renB = p3d_ren.render_batch(p3d_mesh, T_gt, K_eff, out_size=(160, 160))
            rgbB, mskB = renB["rgb"] / 255.0, renB["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            rgbB = (rgbB * gain + bias).clamp(0.0, 1.0)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(rgbB) * 0.08).clamp(0.0, 1.0)
            rgbB = torch.where(mskB > 0.5, rgbB, bg)
            B_in = torch.cat([rgbB, mskB], dim=1).float()

            d_uv_gt, d_logz_gt, rot_gt_aa = encode_rgb_pose_target(T_init, T_gt, d_t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out = model(A_in, B_in, geo_meta=geoA, return_aux=True)
            rot_pred = torch.tanh(out["rot"].float()) * model.rot_normalizer
            loss_pose = (
                F.smooth_l1_loss(out["d_uv"].float(), d_uv_gt)
                + 2.5 * F.smooth_l1_loss(out["d_logz"].float(), d_logz_gt)
                + 2.5 * F.smooth_l1_loss(rot_pred, rot_gt_aa)
            )
            loss_cls3 = F.cross_entropy(out["cls3_logits"].float(), cls_40)
            loss_gate = F.smooth_l1_loss(out["gate_mean"].float(), w_40) if out["gate_mean"] is not None else torch.zeros((), device=device)
            loss_beta = F.smooth_l1_loss(out["beta_ray"].float(), beta_gt) if variant in ("beta_only", "full_v3", "equal_info") else torch.zeros((), device=device)
            loss = loss_pose + 0.20 * loss_cls3 + 0.30 * loss_gate + 0.50 * loss_beta

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()
        hist.append({"loss": float(loss.item()), "pose": float(loss_pose.item()), "cls3": float(loss_cls3.item()), "gate": float(loss_gate.item()), "beta": float(loss_beta.item())})
        if step % 200 == 0 or step == 1 or step == steps:
            al = float(np.mean([r["loss"] for r in hist[-50:]]))
            ap = float(np.mean([r["pose"] for r in hist[-50:]]))
            ag = float(np.mean([r["gate"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            print(f"  [{variant:10s}] step {step:3d}/{steps} ({time.time()-t0:4.1f}s) | tot={al:.4f} (pose={ap:.4f}, gate={ag:.4f}, beta={ab:.4f})", flush=True)
            if al < best_loss:
                best_loss = al
                torch.save({"model": model.state_dict(), "variant": variant, "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "variant": variant, "step": steps}, os.path.join(save_dir, "model_last.pth"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/pure_rgb_backbone_gso/model_best.pth")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()

    bank, p3d_ren, K_t = build_gso_sparse_3dgs_bank(args.gso_root, n_objects=120, n_ref_choices=(4, 4, 6, 8, 12), fit_iters=260, seed=42)
    for variant in ("gate_only", "beta_only", "full_v3", "equal_info"):
        train_one_variant(variant, bank, p3d_ren, K_t, args.backbone_ckpt, steps=args.steps, batch_size=16, seed=42)
    print("\nAll 4 V3 ablation variants finished training!", flush=True)


if __name__ == "__main__":
    main()
