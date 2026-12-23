"""
Train UncertaintyGatedGSRefineNet (RelGate + ResAdapter, frozen FoundationPose backbone)
on FoundationPose's GSO dataset (/home/yluo/datasplace/gso_train):
  - For each GSO CAD mesh, render N_ref=4 random uniform RGB-only views -> fit REAL sparse-view
    Visual Hull + 3DGS model (with per-Gaussian multi-view reliability).
  - Generate training pairs where:
      * Reference A + Reliability Map U_A are rendered from the SPARSE N=4 3DGS model at perturbed T_init
      * Query B is rendered from the TRUE GSO CAD mesh at T_gt (with random background clutter + Kinect depth noise)
  - Trains RelGate + ResAdapter to explicitly bridge the N=4 sparse 3DGS -> real RGB-D domain gap!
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
from gaspose.rgb3dgs.sparse_gs_refiner import (
    UncertaintyGatedGSRefineNet,
    UncertaintyGatedScoreNet,
)


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def build_gso_sparse_3dgs_bank(
    gso_root: str,
    n_objects: int = 40,
    n_ref_choices=(4, 6),
    fit_iters: int = 300,
    device: str = "cuda",
    seed: int = 42,
):
    """Build a bank of (true PyTorch3D CAD mesh, sparse N=4..6 RGB-only 3DGS model) pairs from GSO."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    p3d_ren = PyTorch3DMeshRenderer(device=device)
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
            # Scale to LINEMOD/BOP tabletop object range [0.09, 0.24] m
            if diam > 0.28 or diam < 0.08:
                target_d = float(rng.uniform(0.10, 0.22))
                verts = verts * (target_d / diam)
                diam = target_d
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)

            # Sample N_ref uniform RGB-only reference views around the object
            n_ref = int(n_ref_choices[len(bank) % len(n_ref_choices)])
            ref_views = []
            az_offset = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(n_ref):
                az = az_offset + 2.0 * math.pi * k / n_ref
                el = float(rng.uniform(math.radians(15.0), math.radians(55.0)))
                cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
                z_ax = -cam_dir
                up = np.array([0.0, 0.0, 1.0])
                x_ax = np.cross(up, z_ax)
                x_ax /= np.linalg.norm(x_ax) + 1e-8
                y_ax = np.cross(z_ax, x_ax)
                R_o2c = np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32)
                dist = float(rng.uniform(0.65, 1.05))
                t_o2c = np.array([0.0, 0.0, dist], dtype=np.float32)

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

            gs_obj = SparseRGB3DGSObject(device=device)
            gs_obj.fit_from_rgb_views(ref_views, iters=fit_iters, grid_res=56, max_points=4500)
            bank.append({"p3d_mesh": p3d_mesh, "gs_obj": gs_obj, "diam_gt": diam, "n_ref": n_ref})
            if len(bank) % 10 == 0:
                print(f"  [GSO-3DGS Bank] Built {len(bank)}/{n_objects} sparse 3DGS objects ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue

    print(f"[GSO-3DGS Bank] Ready: {len(bank)} objects in {time.time()-t0:.1f}s")
    return bank, p3d_ren, K_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="sparse_gs_gated_joint_full")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--n_objects", type=int, default=110)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    save_dir = os.path.join("/home/yluo/buffer/MAPPose/gaspose/checkpoints", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    bank, p3d_ren, K_t = build_gso_sparse_3dgs_bank(args.gso_root, n_objects=args.n_objects, n_ref_choices=(4, 4, 6, 8), seed=args.seed)

    model = UncertaintyGatedGSRefineNet().to(device)
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"] if "model" in ck else ck, strict=True)
        print(f"[Train:{args.exp_name}] Resumed refiner from {args.resume}")
    else:
        model.load_foundationpose_weights()
    model.freeze_foundationpose_backbone()

    scorer = UncertaintyGatedScoreNet().to(device)
    if args.resume and os.path.exists(args.resume):
        ck_s = torch.load(args.resume, map_location=device)
        if "scorer" in ck_s:
            scorer.load_state_dict(ck_s["scorer"], strict=True)
            print(f"[Train:{args.exp_name}] Resumed scorer from {args.resume}")
        else:
            scorer.load_foundationpose_weights()
    else:
        scorer.load_foundationpose_weights()
    scorer.freeze_foundationpose_backbone()

    trainable_ref = [p for p in model.parameters() if p.requires_grad]
    trainable_scr = [p for p in scorer.parameters() if p.requires_grad]
    trainable = trainable_ref + trainable_scr
    print(f"[Train:{args.exp_name}] Trainable params: Refiner={sum(p.numel() for p in trainable_ref)/1e6:.2f}M, Scorer={sum(p.numel() for p in trainable_scr)/1e6:.2f}M")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    history = []
    best_loss = float("inf")
    t0 = time.time()
    model.train()
    scorer.train()
    # Keep frozen FoundationPose BN stats in eval mode so pretrained features never drift
    model.encodeA.eval()
    model.encodeAB.eval()
    scorer.encoderA.eval()
    scorer.encoderAB.eval()

    for step in range(1, args.steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh = item["p3d_mesh"]
        gs_obj = item["gs_obj"]
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        B = args.batch_size

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.30))
                T_gt[i, :3, 3] = torch.tensor([float(rng.uniform(-0.2, 0.2)) * z, float(rng.uniform(-0.15, 0.15)) * z, z], device=device)

            # Perturbed pose_init (mix of coarse 18 deg / 25 mm and fine 6 deg / 8 mm)
            rot_std = math.radians(16.0) if (step % 2 == 0) else math.radians(6.0)
            tr_std = 0.12 * d_obj if (step % 2 == 0) else 0.05 * d_obj
            aa_p = (torch.randn(B, 3, device=device) * rot_std).clamp(-0.34, 0.34)
            dt_p = (torch.randn(B, 3, device=device) * tr_std).clamp(-0.30 * d_obj, 0.30 * d_obj)
            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            T_init[:, :3, 3] = T_gt[:, :3, 3] + dt_p

            tf_crops = tf_from_pose_box3d(T_init, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
            K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))

            # Render A + Reliability U_A from SPARSE N=4 3DGS model!
            renA = gs_obj.render_batch(T_init, K_eff, out_size=(160, 160), return_reliability=True)
            rgbA = renA["rgb"] / 255.0
            xyzA = renA["xyz_map"]
            relA = renA["rel_map"]

            # Render B from TRUE GSO CAD mesh + realistic background clutter + Kinect depth noise!
            renB = p3d_ren.render_batch(p3d_mesh, T_gt, K_eff, out_size=(160, 160))
            rgbB = renB["rgb"] / 255.0
            xyzB = renB["xyz_map"]
            mskB = renB["mask"]

            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(rgbB) * 0.06).clamp(0.0, 1.0)
            rgbB = torch.where(mskB, rgbB, bg)
            # Kinect-like depth noise (3mm) + random dropout (8%)
            z_noise = torch.randn_like(xyzB[:, 2:3]) * 0.003 * mskB.float()
            xyzB = xyzB + torch.cat([torch.zeros_like(z_noise), torch.zeros_like(z_noise), z_noise], dim=1)
            drop = torch.rand((B, 1, 160, 160), device=device) < 0.08
            xyzB = xyzB.masked_fill(drop.expand(-1, 3, -1, -1), 0.0)

            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = ((xyzA - center) / radius).masked_fill(invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0)
            invB = xyzB[:, 2:3] < 0.001
            xyzB_n = ((xyzB - center) / radius).masked_fill(invB.expand(B, 3, -1, -1) | (((xyzB - center) / radius).abs() >= 2.0), 0.0)

            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
            B_in = torch.cat([rgbB, xyzB_n], dim=1).float()

            # Targets in FoundationPose parameterization
            dt_gt_norm = (T_gt[:, :3, 3] - T_init[:, :3, 3]) / radius
            dR_t = torch.bmm(T_init[:, :3, :3], T_gt[:, :3, :3].transpose(1, 2))
            cos_a = ((dR_t[:, 0, 0] + dR_t[:, 1, 1] + dR_t[:, 2, 2] - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            ang = torch.acos(cos_a)
            sin_a = torch.sin(ang).clamp(min=1e-5)
            vee = 0.5 * torch.stack(
                [dR_t[:, 2, 1] - dR_t[:, 1, 2], dR_t[:, 0, 2] - dR_t[:, 2, 0], dR_t[:, 1, 0] - dR_t[:, 0, 1]],
                dim=-1,
            )
            rot_gt_aa = vee * (ang / sin_a).unsqueeze(-1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out = model(A_in, B_in, rel_map=relA)
            rot_pred_aa = torch.tanh(out["rot"].float()) * model.rot_normalizer
            loss_tr = F.smooth_l1_loss(out["trans"].float(), dt_gt_norm)
            loss_rot = F.smooth_l1_loss(rot_pred_aa, rot_gt_aa)

            # Pairwise ranking loss for UncertaintyGatedScoreNet in groups of L=4 poses:
            # Pose with smaller combined (rot_err + trans_err) should get higher score!
            L_grp = 4
            n_grp = B // L_grp
            sc_logits = scorer(A_in[: n_grp * L_grp], B_in[: n_grp * L_grp], L=L_grp, rel_map=relA[: n_grp * L_grp]).float()
            pose_err = (rot_gt_aa[: n_grp * L_grp].norm(dim=-1) + dt_gt_norm[: n_grp * L_grp].norm(dim=-1)).reshape(n_grp, L_grp)
            # Pairwise logistic margin loss over all (i, j) with err_i + 0.05 < err_j
            s_diff = sc_logits.unsqueeze(2) - sc_logits.unsqueeze(1)  # (n_grp, L, L)
            e_diff = pose_err.unsqueeze(1) - pose_err.unsqueeze(2)    # >0 when i is better than j
            valid_pairs = e_diff > 0.05
            if valid_pairs.any():
                loss_score = F.softplus(-s_diff[valid_pairs]).mean()
            else:
                loss_score = torch.zeros((), device=device)

            loss = loss_tr + 2.0 * loss_rot + 0.05 * loss_score

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        history.append({"step": step, "loss": float(loss.item()), "loss_tr": float(loss_tr.item()), "loss_rot": float(loss_rot.item()), "loss_score": float(loss_score.item())})
        if step % 200 == 0 or step == 1 or step == args.steps:
            avg_l = float(np.mean([r["loss"] for r in history[-50:]]))
            avg_tr = float(np.mean([r["loss_tr"] for r in history[-50:]]))
            avg_rot = float(np.mean([r["loss_rot"] for r in history[-50:]]))
            avg_sc = float(np.mean([r["loss_score"] for r in history[-50:]]))
            print(f"[{args.exp_name}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | loss={avg_l:.4f} (tr={avg_tr:.4f}, rot={avg_rot:.4f}, scr={avg_sc:.4f})", flush=True)
            if avg_l < best_loss:
                best_loss = avg_l
                torch.save({"model": model.state_dict(), "scorer": scorer.state_dict(), "args": vars(args), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "scorer": scorer.state_dict(), "args": vars(args), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    with open(os.path.join(save_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Train:{args.exp_name}] Done! Saved to {save_dir}")


if __name__ == "__main__":
    main()
