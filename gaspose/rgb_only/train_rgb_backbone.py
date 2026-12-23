"""
Train the clean-CAD Pure-RGB Backbone Refiner (PureRGBRefineNet) solely on GSO CAD meshes.
Zero query depth is used during training or inference (Setting B).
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
from gaspose.rgb_only.rgb_refiner import PureRGBRefineNet, encode_rgb_pose_target


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="pure_rgb_backbone_gso")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--n_objects", type=int, default=160)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    save_dir = os.path.join("/home/yluo/buffer/MAPPose/gaspose/checkpoints", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    K_np = np.array([[572.4114, 0.0, 325.2611], [0.0, 573.5704, 242.0489], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_t = torch.from_numpy(K_np).to(device)

    obj_paths = sorted(glob.glob(os.path.join(args.gso_root, "*.obj")))
    rng.shuffle(obj_paths)
    bank = []
    for idx, p in enumerate(obj_paths):
        if len(bank) >= args.n_objects:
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
                target_d = float(rng.uniform(0.10, 0.22))
                verts = verts * (target_d / diam)
                diam = target_d
            mesh.vertices = verts
            bank.append({"p3d_mesh": p3d_ren.prepare_mesh(idx, mesh), "diam": diam})
        except Exception:
            continue
    print(f"[PureRGB Backbone] Loaded {len(bank)} GSO CAD meshes.", flush=True)

    model = PureRGBRefineNet().to(device)
    model.init_from_foundationpose()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    history = []
    best_loss = float("inf")
    t0 = time.time()
    model.train()

    for step in range(1, args.steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh = item["p3d_mesh"]
        d_obj = item["diam"]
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

            # Mix coarse & fine RGB perturbations (including multiplicative depth scale error!)
            coarse = (step % 2 == 0)
            rot_std = math.radians(16.0) if coarse else math.radians(5.0)
            uv_std = 0.12 if coarse else 0.04
            logz_std = 0.14 if coarse else 0.05

            aa_p = (torch.randn(B, 3, device=device) * rot_std).clamp(-0.34, 0.34)
            dlogz_p = (torch.randn(B, device=device) * logz_std).clamp(-0.30, 0.30)
            duv_p = (torch.randn(B, 2, device=device) * uv_std).clamp(-0.30, 0.30)

            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            z_init = T_gt[:, 2, 3] * torch.exp(dlogz_p)
            ang_r = radius / T_gt[:, 2, 3]
            xn_i = T_gt[:, 0, 3] / T_gt[:, 2, 3] + duv_p[:, 0] * ang_r
            yn_i = T_gt[:, 1, 3] / T_gt[:, 2, 3] + duv_p[:, 1] * ang_r
            T_init[:, 0, 3] = xn_i * z_init
            T_init[:, 1, 3] = yn_i * z_init
            T_init[:, 2, 3] = z_init

            tf_crops = tf_from_pose_box3d(T_init, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
            K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))

            renA = p3d_ren.render_batch(p3d_mesh, T_init, K_eff, out_size=(160, 160))
            rgbA = renA["rgb"] / 255.0
            xyzA = renA["xyz_map"]
            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = ((xyzA - center) / radius).masked_fill(
                invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0
            )
            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()

            renB = p3d_ren.render_batch(p3d_mesh, T_gt, K_eff, out_size=(160, 160))
            rgbB = renB["rgb"] / 255.0
            mskB = renB["mask"].float()
            # Realistic color jitter & random background clutter (pure RGB query!)
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.75, 1.25)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.08, 0.08)
            rgbB = (rgbB * gain + bias).clamp(0.0, 1.0)
            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(rgbB) * 0.08).clamp(0.0, 1.0)
            rgbB = torch.where(mskB > 0.5, rgbB, bg)
            B_in = torch.cat([rgbB, mskB], dim=1).float()

            d_uv_gt, d_logz_gt, rot_gt_aa = encode_rgb_pose_target(T_init, T_gt, d_t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out = model(A_in, B_in)
            rot_pred = torch.tanh(out["rot"].float()) * model.rot_normalizer
            loss_uv = F.smooth_l1_loss(out["d_uv"].float(), d_uv_gt)
            loss_z = F.smooth_l1_loss(out["d_logz"].float(), d_logz_gt)
            loss_rot = F.smooth_l1_loss(rot_pred, rot_gt_aa)
            loss = loss_uv + 2.0 * loss_z + 2.5 * loss_rot

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
        optimizer.step()
        scheduler.step()

        history.append({"step": step, "loss": float(loss.item()), "uv": float(loss_uv.item()), "logz": float(loss_z.item()), "rot": float(loss_rot.item())})
        if step % 200 == 0 or step == 1 or step == args.steps:
            avg_l = float(np.mean([r["loss"] for r in history[-50:]]))
            avg_uv = float(np.mean([r["uv"] for r in history[-50:]]))
            avg_z = float(np.mean([r["logz"] for r in history[-50:]]))
            avg_r = float(np.mean([r["rot"] for r in history[-50:]]))
            print(f"[{args.exp_name}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | loss={avg_l:.4f} (uv={avg_uv:.4f}, logz={avg_z:.4f}, rot={avg_r:.4f})", flush=True)
            if avg_l < best_loss:
                best_loss = avg_l
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "args": vars(args), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[{args.exp_name}] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
