"""
Lean, Fast V4 Refiner-Only Trainer on Low-Erosion GSO Sparse-3DGS Bank (ZERO LINEMOD data):
  - Keeps Official 2M-Scene MegaPose CoarseNet 100% FROZEN (proven superior to fine-tuning CoarseNet on 93 GSO objs!)
  - Trains ONLY the 0.299M V4 Refiner plugin with 2-Step Unrolled Training:
      * variant == 'sil_bias'   : Exact-identity (0, 1) RelGate on layer1 + Rotation-Protected multiplicative ResAdapter
                                  [d_vx, d_vy, beta_ray] with vz_out = vz_base * exp(beta_ray)
      * variant == 'equal_info' : Equal-information, equal-capacity (0.299M) control with the EXACT same 6-ch cue,
                                  2-step unrolling, and GSO supervision, but unconstrained additive feature residual
                                  (NO (0,1) gate bound) and unconstrained additive pose residual (NO multiplicative beta_ray).
"""
import argparse
import math
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseRefinerNet,
    format_megapose_normals,
    make_front_3views,
    megapose_crop_tf,
    pose_update_megapose,
)
from gaspose.rgb_only.train_megapose_silbias import (
    build_megapose_sil_cue,
    compute_v3_targets_240x320,
    random_so3,
)
from gaspose.rgb_only.train_megapose_v4_joint import (
    MegaPoseSilBiasRefinerV4,
    build_low_erosion_gso_bank,
)


class MegaPoseEqualInfoRefinerV4(nn.Module):
    """Equal-capacity (0.299M), equal-information V4 control WITHOUT (0,1) gate bound or multiplicative beta_ray."""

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
        self.feat_res = nn.Conv2d(64, 64, kernel_size=1)
        nn.init.zeros_(self.feat_res.weight)
        nn.init.zeros_(self.feat_res.bias)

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
            nn.Linear(128, 3),  # additive [d_vx, d_vy, d_vz] — same 3D translation output capacity
        )
        nn.init.zeros_(self.res_adapter[-1].weight)
        nn.init.zeros_(self.res_adapter[-1].bias)

    def forward(self, x_27: torch.Tensor, m_ren: torch.Tensor, m_qry: torch.Tensor, geo_meta: Optional[torch.Tensor] = None, return_aux: bool = False):
        cue = build_megapose_sil_cue(m_ren, m_qry, geo_meta)
        rel_mid = self.rel_stem(cue)
        delta_f = self.feat_res(rel_mid)
        f1 = self.mp_refiner.forward_until_layer1(x_27)
        f1_mod = f1 + delta_f  # unconstrained additive residual (exact identity at init)

        base_pose, feat512 = self.mp_refiner.forward_from_layer1(f1_mod)
        res = self.res_adapter(torch.cat([feat512, self.rel_pool(rel_mid)], dim=-1))

        pose_out = base_pose.clone()
        pose_out[:, 6:9] = base_pose[:, 6:9] + res[:, 0:3]  # unconstrained additive vz
        if return_aux:
            return pose_out, {
                "base_vz": base_pose[:, 8:9].detach(),
                "cls3_logits": self.aux_cls3_head(rel_mid),
                "gate_mean": torch.sigmoid(delta_f).mean(dim=1, keepdim=True),
                "beta_ray": res[:, 2:3],
            }
        return pose_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="sil_bias", choices=["sil_bias", "equal_info"])
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_objects", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    bank, p3d_ren, K_t = build_low_erosion_gso_bank(args.gso_root, n_objects=args.n_objects, seed=args.seed)
    ckpt_root = "/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_rgb"
    mp_ref = MegaPoseRefinerNet().to(device)
    r_sd = torch.load(os.path.join(ckpt_root, "refiner", "checkpoint.pth.tar"), map_location=device, weights_only=False)
    mp_ref.load_state_dict(r_sd["state_dict"] if "state_dict" in r_sd else r_sd, strict=True)
    mp_ref.eval()

    model = MegaPoseSilBiasRefinerV4(mp_ref).to(device) if args.variant == "sil_bias" else MegaPoseEqualInfoRefinerV4(mp_ref).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[Train MegaPose-V4 Refiner ({args.variant})] Trainable params: {sum(p.numel() for p in trainable)/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    save_dir = f"/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_{args.variant}"
    os.makedirs(save_dir, exist_ok=True)
    model.train()
    model.mp_refiner.eval()

    render_size = (240, 320)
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
                z = float(rng.uniform(0.55, 1.35))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.18, 0.18)) * z, float(rng.uniform(-0.14, 0.14)) * z, z], device=device)

            aa_r = (torch.randn(B, 3, device=device) * math.radians(12.0)).clamp(-0.32, 0.32)
            dt_r = torch.stack([
                torch.randn(B, device=device) * 0.012,
                torch.randn(B, device=device) * 0.012,
                torch.randn(B, device=device) * 0.06,
            ], dim=-1)
            T_cur = T_gt.clone()
            T_cur[:, :3, :3] = torch.bmm(so3_exp_map(aa_r), T_gt[:, :3, :3])
            T_cur[:, :3, 3] = T_gt[:, :3, 3] + dt_r
            pts_gt = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_gt[:, :3, :3].transpose(1, 2)) + T_gt[:, :3, 3].unsqueeze(1)

            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn((B, 3, render_size[0], render_size[1]), device=device) * 0.08).clamp(0.0, 1.0)

        optimizer.zero_grad(set_to_none=True)
        loss_tot = torch.zeros((), device=device)
        loss_add_log = 0.0
        loss_beta_log = 0.0

        # 2-Step Unrolled Refiner Training
        for unroll_i in range(2):
            with torch.no_grad():
                tf0, K_crop0 = megapose_crop_tf(T_cur, K_t, d_obj, out_size=render_size, lamb=1.4)
                TCV_O = make_front_3views(T_cur)
                TCV_flat = TCV_O.reshape(B * 4, 4, 4)
                _, KV_flat = megapose_crop_tf(TCV_flat, K_t, d_obj, out_size=render_size, lamb=1.4)
                KV_4 = KV_flat.reshape(B, 4, 3, 3)
                KV_4[:, 0] = K_crop0
                KV_flat = KV_4.reshape(B * 4, 3, 3)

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
                pose_raw, aux = model(x_27, m_ren0, m_qry, geo_meta=ren_v0["geo_meta"], return_aux=True)
                T_pred = pose_update_megapose(T_cur, K_crop0, pose_raw)
                pts_pred = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_pred[:, :3, :3].transpose(1, 2)) + T_pred[:, :3, 3].unsqueeze(1)
                w_step = 0.4 if unroll_i == 0 else 1.0
                l_add = (pts_pred - pts_gt).abs().mean() / max(d_obj, 0.05)
                l_cls3 = F.cross_entropy(aux["cls3_logits"].float(), cls_60)
                l_gate = F.smooth_l1_loss(aux["gate_mean"].float(), w_60)

                z_base = (T_cur[:, 2:3, 3] * aux["base_vz"].float().clamp(0.2, 5.0)).clamp(min=0.1)
                if args.variant == "sil_bias":
                    beta_exact = torch.log(T_gt[:, 2:3, 3] / z_base).clamp(-0.35, 0.35)
                else:
                    # Equal-info additive vz target
                    beta_exact = (T_gt[:, 2:3, 3] / T_cur[:, 2:3, 3].clamp(min=0.1) - aux["base_vz"].float()).clamp(-0.35, 0.35)
                l_beta = F.smooth_l1_loss(aux["beta_ray"].float(), beta_exact)

                loss_tot = loss_tot + w_step * (l_add + 0.15 * l_cls3 + 0.25 * l_gate + 1.0 * l_beta)
                loss_add_log += float(l_add.item()) * w_step
                loss_beta_log += float(l_beta.item()) * w_step
            T_cur = T_pred.detach()

        loss_tot.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        hist.append({"tot": float(loss_tot.item()), "add": loss_add_log, "beta": loss_beta_log})
        if step % 200 == 0 or step == 1 or step == args.steps:
            at = float(np.mean([r["tot"] for r in hist[-50:]]))
            aa = float(np.mean([r["add"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            print(f"[MP-V4-{args.variant}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | tot={at:.4f} (add={aa:.4f}, beta={ab:.4f})", flush=True)
            if at < best_loss:
                best_loss = at
                torch.save({"refiner": model.state_dict(), "variant": args.variant, "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"refiner": model.state_dict(), "variant": args.variant, "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[MP-V4-{args.variant}] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
