"""
Train Setting B Pure-RGB Adapters on frozen PureRGBRefineNet using GSO sparse 3DGS bank:
  - mode='sil_bias' : Theory-driven SilBiasRGBRefiner (depth-free 6-ch cue, (0,1] RelGate,
                      multiplicative optical-axis ResAdapter WITHOUT explicit N_ref input,
                      explicit GSO silhouette-inflation & scale-bias supervision!)
  - mode='generic'  : Equal-Capacity GenericRGBAdapterRefiner control (same ~0.33M params,
                      raw RGB pair only, NO silhouette cue, NO (0,1] gate, NO sil supervision!)
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb3dgs.train_theory_gs_refiner import build_gso_sparse_3dgs_bank
from gaspose.rgb_only.rgb_refiner import (
    GenericRGBAdapterRefiner,
    PureRGBRefineNet,
    SilBiasRGBRefiner,
    encode_rgb_pose_target,
)


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="sil_bias", choices=["sil_bias", "generic"])
    parser.add_argument("--exp_name", type=str, default="sil_bias_rgb_v1")
    parser.add_argument("--backbone_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/pure_rgb_backbone_gso/model_best.pth")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--n_objects", type=int, default=120)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda_sil", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    save_dir = os.path.join("/home/yluo/buffer/MAPPose/gaspose/checkpoints", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    bank, p3d_ren, K_t = build_gso_sparse_3dgs_bank(
        args.gso_root, n_objects=args.n_objects, n_ref_choices=(4, 4, 6, 8, 12), fit_iters=260, seed=args.seed
    )

    backbone = PureRGBRefineNet().to(device)
    ck = torch.load(args.backbone_ckpt, map_location=device)
    backbone.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
    backbone.eval()

    if args.mode == "sil_bias":
        model = SilBiasRGBRefiner(backbone).to(device)
    else:
        model = GenericRGBAdapterRefiner(backbone).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[Train:{args.exp_name} ({args.mode})] Trainable params: {sum(p.numel() for p in trainable)/1e6:.3f}M", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    history = []
    best_loss = float("inf")
    t0 = time.time()
    model.train()
    model.backbone.eval()  # Keep frozen backbone BN strictly locked

    for step in range(1, args.steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh = item["p3d_mesh"]
        gs_obj = item["gs_obj"]
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        B = args.batch_size
        d_t = torch.full((B,), d_obj, dtype=torch.float32, device=device)

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.35))
                T_gt[i, :3, 3] = torch.tensor(
                    [float(rng.uniform(-0.2, 0.2)) * z, float(rng.uniform(-0.15, 0.15)) * z, z], device=device
                )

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

            # Render A from SPARSE 3DGS + 3-ch geo_meta
            renA = gs_obj.render_batch(T_init, K_eff, out_size=(160, 160), return_geo_meta=True)
            rgbA = renA["rgb"] / 255.0
            xyzA = renA["xyz_map"]
            geoA = renA["geo_meta"]
            m_gs_160 = renA["mask"].float()

            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = ((xyzA - center) / radius).masked_fill(
                invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0
            )
            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()

            # Exact CAD silhouette at T_init -> ground-truth silhouette inflation & optimal (0,1] gate target!
            renA_cad = p3d_ren.render_batch(p3d_mesh, T_init, K_eff, out_size=(160, 160))
            m_cad_160 = renA_cad["mask"].float()
            # Silhouette mismatch (inflation or erosion) at 40x40
            sil_infl_160 = ((m_gs_160 > 0.5) & (m_cad_160 < 0.5)).float()
            sil_mismatch_160 = (m_gs_160 - m_cad_160).abs()
            sil_infl_40 = F.avg_pool2d(sil_infl_160, 4, 4).clamp(0.0, 1.0)
            # Optimal weight target in (0, 1]: 1 on interior matching pixels, ~0 on mismatched silhouette pixels!
            w_sil_gt_40 = (1.0 - F.avg_pool2d(sil_mismatch_160, 4, 4)).clamp(0.05, 1.0)

            # Pure-RGB Query B from true CAD at T_gt (ZERO query depth!)
            renB = p3d_ren.render_batch(p3d_mesh, T_gt, K_eff, out_size=(160, 160))
            rgbB = renB["rgb"] / 255.0
            mskB = renB["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.07, 0.07)
            rgbB = (rgbB * gain + bias).clamp(0.0, 1.0)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(rgbB) * 0.08).clamp(0.0, 1.0)
            rgbB = torch.where(mskB > 0.5, rgbB, bg)
            B_in = torch.cat([rgbB, mskB], dim=1).float()

            d_uv_gt, d_logz_gt, rot_gt_aa = encode_rgb_pose_target(T_init, T_gt, d_t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out = model(A_in, B_in, geo_meta=geoA, return_aux=(args.mode == "sil_bias"))
            rot_pred = torch.tanh(out["rot"].float()) * model.rot_normalizer
            loss_uv = F.smooth_l1_loss(out["d_uv"].float(), d_uv_gt)
            loss_z = F.smooth_l1_loss(out["d_logz"].float(), d_logz_gt)
            loss_rot = F.smooth_l1_loss(rot_pred, rot_gt_aa)

            if args.mode == "sil_bias" and args.lambda_sil > 0.0:
                loss_sil_cls = F.binary_cross_entropy_with_logits(out["sil_infl_logit"].float(), sil_infl_40)
                loss_gate = F.smooth_l1_loss(out["gate_mean"].float(), w_sil_gt_40)
                loss_sil = loss_sil_cls + loss_gate
            else:
                loss_sil = torch.zeros((), device=device)

            loss = loss_uv + 2.5 * loss_z + 2.5 * loss_rot + args.lambda_sil * loss_sil

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        history.append({"step": step, "loss": float(loss.item()), "uv": float(loss_uv.item()), "logz": float(loss_z.item()), "rot": float(loss_rot.item()), "sil": float(loss_sil.item())})
        if step % 200 == 0 or step == 1 or step == args.steps:
            avg_l = float(np.mean([r["loss"] for r in history[-50:]]))
            avg_z = float(np.mean([r["logz"] for r in history[-50:]]))
            avg_r = float(np.mean([r["rot"] for r in history[-50:]]))
            avg_s = float(np.mean([r["sil"] for r in history[-50:]]))
            print(f"[{args.exp_name}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | loss={avg_l:.4f} (logz={avg_z:.4f}, rot={avg_r:.4f}, sil={avg_s:.4f})", flush=True)
            if avg_l < best_loss:
                best_loss = avg_l
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[{args.exp_name}] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
