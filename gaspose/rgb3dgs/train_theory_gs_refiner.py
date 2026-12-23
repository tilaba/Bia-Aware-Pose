"""
Train TheoryGSRefineNet & TheoryGSScoreNet (frozen FoundationPose backbone +
unconstrained RelGate + Viewing-Ray/N_ref ResAdapter + explicit delta_gt & w*_gt supervision)
on GSO (/home/yluo/datasplace/gso_train).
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
from gaspose.rgb3dgs.theory_gs_refiner import TheoryGSRefineNet, TheoryGSScoreNet


def random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q.astype(np.float32)


def build_gso_sparse_3dgs_bank(
    gso_root: str,
    n_objects: int = 150,
    n_ref_choices=(4, 4, 6, 8, 12),
    fit_iters: int = 260,
    device: str = "cuda",
    seed: int = 42,
):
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
            if diam > 0.28 or diam < 0.08:
                target_d = float(rng.uniform(0.10, 0.22))
                verts = verts * (target_d / diam)
                diam = target_d
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)

            n_ref = int(n_ref_choices[len(bank) % len(n_ref_choices)])
            ref_views = []
            az_offset = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(n_ref):
                az = az_offset + 2.0 * math.pi * k / n_ref
                if n_ref >= 8:
                    el = float(rng.uniform(math.radians(20.0), math.radians(34.0)) if (k % 2 == 0) else rng.uniform(math.radians(46.0), math.radians(62.0)))
                else:
                    el = float(rng.uniform(math.radians(18.0), math.radians(52.0)))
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
            bank.append({"p3d_mesh": p3d_mesh, "gs_obj": gs_obj, "diam_gt": diam, "n_ref": len(ref_views)})
            if len(bank) % 25 == 0:
                print(f"  [GSO-3DGS Bank] Built {len(bank)}/{n_objects} sparse 3DGS objects ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue

    print(f"[GSO-3DGS Bank] Ready: {len(bank)} objects in {time.time()-t0:.1f}s", flush=True)
    return bank, p3d_ren, K_t


def apply_random_occlusion(rgbB: torch.Tensor, xyzB: torch.Tensor, rng: np.random.Generator, prob: float = 0.30):
    """Simulate realistic foreground occluders (closer depth + random color) on query B for LM-O robustness."""
    B, _, H, W = rgbB.shape
    device = rgbB.device
    for i in range(B):
        if rng.random() >= prob:
            continue
        oh = int(rng.integers(H // 4, H // 2))
        ow = int(rng.integers(W // 4, W // 2))
        y0 = int(rng.integers(0, H - oh))
        x0 = int(rng.integers(0, W - ow))
        # Closer occluder depth: shift foreground depth closer by 0.05..0.15m
        valid_z = xyzB[i, 2][xyzB[i, 2] > 0.05]
        if valid_z.numel() < 10:
            continue
        z_occ = float(valid_z.min().item()) - float(rng.uniform(0.04, 0.14))
        z_occ = max(z_occ, 0.25)
        col = torch.tensor(rng.uniform(0.1, 0.9, size=3), dtype=rgbB.dtype, device=device).reshape(3, 1, 1)
        rgbB[i, :, y0 : y0 + oh, x0 : x0 + ow] = col
        xyzB[i, 2, y0 : y0 + oh, x0 : x0 + ow] = z_occ
    return rgbB, xyzB


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="theory_gs_v1")
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--n_objects", type=int, default=150)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda_delta", type=float, default=0.30, help="Explicit delta_gt supervision weight")
    parser.add_argument("--lambda_wopt", type=float, default=0.30, help="Explicit w*_gt gate supervision weight")
    parser.add_argument("--sigma0_m", type=float, default=0.010, help="Noise scale sigma_0 (m) in w* = sigma0^2 / (sigma0^2 + delta^2)")
    parser.add_argument("--occ_prob", type=float, default=0.30, help="Random foreground occlusion probability on query B")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    save_dir = os.path.join("/home/yluo/buffer/MAPPose/gaspose/checkpoints", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    bank, p3d_ren, K_t = build_gso_sparse_3dgs_bank(
        args.gso_root, n_objects=args.n_objects, n_ref_choices=(4, 4, 6, 8, 12), seed=args.seed
    )

    model = TheoryGSRefineNet().to(device)
    model.load_foundationpose_weights()
    model.freeze_foundationpose_backbone()

    scorer = TheoryGSScoreNet().to(device)
    scorer.load_foundationpose_weights()
    scorer.freeze_foundationpose_backbone()

    trainable_ref = [p for p in model.parameters() if p.requires_grad]
    trainable_scr = [p for p in scorer.parameters() if p.requires_grad]
    trainable = trainable_ref + trainable_scr
    print(
        f"[Train:{args.exp_name}] Trainable params: "
        f"Refiner={sum(p.numel() for p in trainable_ref)/1e6:.2f}M, "
        f"Scorer={sum(p.numel() for p in trainable_scr)/1e6:.2f}M",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

    history = []
    best_loss = float("inf")
    t0 = time.time()
    model.train()
    scorer.train()
    # Keep frozen FoundationPose BN stats strictly in eval mode
    model.encodeA.eval()
    model.encodeAB.eval()
    scorer.encoderA.eval()
    scorer.encoderAB.eval()

    sigma0_sq = args.sigma0_m ** 2

    for step in range(1, args.steps + 1):
        item = bank[int(rng.integers(0, len(bank)))]
        p3d_mesh = item["p3d_mesh"]
        gs_obj = item["gs_obj"]
        d_obj = gs_obj.diameter_m
        radius = 0.5 * d_obj
        n_ref_val = float(item["n_ref"])
        B = args.batch_size

        with torch.no_grad():
            T_gt = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).repeat(B, 1, 1)
            for i in range(B):
                T_gt[i, :3, :3] = torch.from_numpy(random_so3(rng)).to(device)
                z = float(rng.uniform(0.55, 1.30))
                T_gt[i, :3, 3] = torch.tensor(
                    [float(rng.uniform(-0.2, 0.2)) * z, float(rng.uniform(-0.15, 0.15)) * z, z], device=device
                )

            rot_std = math.radians(16.0) if (step % 2 == 0) else math.radians(6.0)
            tr_std = 0.12 * d_obj if (step % 2 == 0) else 0.05 * d_obj
            aa_p = (torch.randn(B, 3, device=device) * rot_std).clamp(-0.34, 0.34)
            dt_p = (torch.randn(B, 3, device=device) * tr_std).clamp(-0.30 * d_obj, 0.30 * d_obj)
            T_init = T_gt.clone()
            T_init[:, :3, :3] = torch.bmm(so3_exp_map(aa_p), T_gt[:, :3, :3])
            T_init[:, :3, 3] = T_gt[:, :3, 3] + dt_p

            tf_crops = tf_from_pose_box3d(T_init, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
            K_eff = torch.bmm(tf_crops, K_t.unsqueeze(0).expand(B, -1, -1))

            # 1. Render A + 3-channel geo_meta from SPARSE 3DGS at T_init
            renA = gs_obj.render_batch(T_init, K_eff, out_size=(160, 160), return_geo_meta=True)
            rgbA = renA["rgb"] / 255.0
            xyzA = renA["xyz_map"]
            geoA = renA["geo_meta"]

            # 2. Exact CAD depth at T_init -> Ground-Truth Visual Hull inflation delta_gt = z_CAD - z_GS!
            renA_cad = p3d_ren.render_batch(p3d_mesh, T_init, K_eff, out_size=(160, 160))
            z_cad_A = renA_cad["xyz_map"][:, 2:3]  # (B, 1, 160, 160)
            z_gs_A = xyzA[:, 2:3]
            valid_delta_160 = ((z_cad_A > 0.05) & (z_gs_A > 0.05)).float()
            delta_gt_m_160 = (z_cad_A - z_gs_A).clamp(-0.08, 0.08) * valid_delta_160
            wopt_gt_160 = (sigma0_sq / (sigma0_sq + delta_gt_m_160 ** 2)) * valid_delta_160

            # Downsample targets to 40x40 (matching RelGate feature map resolution)
            valid_delta_40 = F.avg_pool2d(valid_delta_160, kernel_size=4, stride=4) > 0.5
            delta_gt_norm_40 = F.avg_pool2d(delta_gt_m_160 / max(radius, 1e-3), kernel_size=4, stride=4)
            wopt_gt_40 = F.avg_pool2d(wopt_gt_160, kernel_size=4, stride=4).clamp(0.0, 1.0)

            # 3. Render Query B from TRUE GSO CAD mesh at T_gt + clutter + Kinect noise + random occlusion
            renB = p3d_ren.render_batch(p3d_mesh, T_gt, K_eff, out_size=(160, 160))
            rgbB = renB["rgb"] / 255.0
            xyzB = renB["xyz_map"]
            mskB = renB["mask"]

            bg = (torch.rand((B, 3, 1, 1), device=device) * 0.8 + 0.1 + torch.randn_like(rgbB) * 0.06).clamp(0.0, 1.0)
            rgbB = torch.where(mskB, rgbB, bg)
            if args.occ_prob > 0.0:
                rgbB, xyzB = apply_random_occlusion(rgbB, xyzB, rng, prob=args.occ_prob)
            z_noise = torch.randn_like(xyzB[:, 2:3]) * 0.003 * (xyzB[:, 2:3] > 0.05).float()
            xyzB = xyzB + torch.cat([torch.zeros_like(z_noise), torch.zeros_like(z_noise), z_noise], dim=1)
            drop = torch.rand((B, 1, 160, 160), device=device) < 0.08
            xyzB = xyzB.masked_fill(drop.expand(-1, 3, -1, -1), 0.0)

            center = T_init[:, :3, 3].reshape(B, 3, 1, 1)
            invA = xyzA[:, 2:3] < 0.001
            xyzA_n = ((xyzA - center) / radius).masked_fill(
                invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0
            )
            invB = xyzB[:, 2:3] < 0.001
            xyzB_n = ((xyzB - center) / radius).masked_fill(
                invB.expand(B, 3, -1, -1) | (((xyzB - center) / radius).abs() >= 2.0), 0.0
            )

            A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
            B_in = torch.cat([rgbB, xyzB_n], dim=1).float()
            n_ref_t = torch.full((B, 1), n_ref_val, dtype=torch.float32, device=device)
            ray_dir = T_init[:, :3, 3]

            # Pose targets in FoundationPose parameterization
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
            out = model(A_in, B_in, geo_meta=geoA, n_ref=n_ref_t, ray_dir=ray_dir, return_aux=True)
            rot_pred_aa = torch.tanh(out["rot"].float()) * model.rot_normalizer
            loss_tr = F.smooth_l1_loss(out["trans"].float(), dt_gt_norm)
            loss_rot = F.smooth_l1_loss(rot_pred_aa, rot_gt_aa)

            # Explicit Theorem 1 & 4 supervision on delta_gt and optimal weight w*_gt!
            if valid_delta_40.any():
                loss_delta = F.smooth_l1_loss(
                    out["pred_delta"].float()[valid_delta_40], delta_gt_norm_40[valid_delta_40]
                )
                loss_wopt_ref = (
                    F.smooth_l1_loss(out["pred_wopt"].float()[valid_delta_40], wopt_gt_40[valid_delta_40])
                    + 0.5 * F.smooth_l1_loss(out["gate_mean"].float()[valid_delta_40], wopt_gt_40[valid_delta_40])
                )
            else:
                loss_delta = torch.zeros((), device=device)
                loss_wopt_ref = torch.zeros((), device=device)

            # Pairwise ranking loss + w*_gt gate supervision for TheoryGSScoreNet
            L_grp = 4
            n_grp = B // L_grp
            sc_logits, sc_gate_mean = scorer(
                A_in[: n_grp * L_grp], B_in[: n_grp * L_grp], L=L_grp, geo_meta=geoA[: n_grp * L_grp], return_gate_mean=True
            )
            sc_logits = sc_logits.float()
            pose_err = (rot_gt_aa[: n_grp * L_grp].norm(dim=-1) + dt_gt_norm[: n_grp * L_grp].norm(dim=-1)).reshape(n_grp, L_grp)
            s_diff = sc_logits.unsqueeze(2) - sc_logits.unsqueeze(1)
            e_diff = pose_err.unsqueeze(1) - pose_err.unsqueeze(2)
            valid_pairs = e_diff > 0.05
            if valid_pairs.any():
                loss_score = F.softplus(-s_diff[valid_pairs]).mean()
            else:
                loss_score = torch.zeros((), device=device)

            if valid_delta_40[: n_grp * L_grp].any():
                loss_wopt_scr = 0.5 * F.smooth_l1_loss(
                    sc_gate_mean.float()[valid_delta_40[: n_grp * L_grp]], wopt_gt_40[: n_grp * L_grp][valid_delta_40[: n_grp * L_grp]]
                )
            else:
                loss_wopt_scr = torch.zeros((), device=device)

            loss_wopt = loss_wopt_ref + loss_wopt_scr
            loss = (
                loss_tr
                + 2.0 * loss_rot
                + 0.05 * loss_score
                + args.lambda_delta * loss_delta
                + args.lambda_wopt * loss_wopt
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=3.0)
        optimizer.step()
        scheduler.step()

        history.append({
            "step": step,
            "loss": float(loss.item()),
            "loss_tr": float(loss_tr.item()),
            "loss_rot": float(loss_rot.item()),
            "loss_score": float(loss_score.item()),
            "loss_delta": float(loss_delta.item()),
            "loss_wopt": float(loss_wopt.item()),
        })
        if step % 200 == 0 or step == 1 or step == args.steps:
            avg_l = float(np.mean([r["loss"] for r in history[-50:]]))
            avg_tr = float(np.mean([r["loss_tr"] for r in history[-50:]]))
            avg_rot = float(np.mean([r["loss_rot"] for r in history[-50:]]))
            avg_sc = float(np.mean([r["loss_score"] for r in history[-50:]]))
            avg_d = float(np.mean([r["loss_delta"] for r in history[-50:]]))
            avg_w = float(np.mean([r["loss_wopt"] for r in history[-50:]]))
            print(
                f"[{args.exp_name}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | "
                f"loss={avg_l:.4f} (tr={avg_tr:.4f}, rot={avg_rot:.4f}, scr={avg_sc:.4f}, d={avg_d:.4f}, w*={avg_w:.4f})",
                flush=True,
            )
            if avg_l < best_loss:
                best_loss = avg_l
                torch.save(
                    {"model": model.state_dict(), "scorer": scorer.state_dict(), "args": vars(args), "step": step, "loss": best_loss},
                    os.path.join(save_dir, "model_best.pth"),
                )

    torch.save(
        {"model": model.state_dict(), "scorer": scorer.state_dict(), "args": vars(args), "step": args.steps},
        os.path.join(save_dir, "model_last.pth"),
    )
    with open(os.path.join(save_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Train:{args.exp_name}] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
