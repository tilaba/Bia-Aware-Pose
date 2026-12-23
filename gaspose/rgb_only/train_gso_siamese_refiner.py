"""
GSO-Trained ConvNeXt-Tiny (LayerNorm, ZERO BatchNorm!) Siamese Render-and-Compare Refiner
(ZERO LINEMOD training data — 100% novel-object generalization from GSO synthetic objects!):

Key fixes over ResNet34-BN:
  1. Pure LayerNorm / GroupNorm everywhere (ZERO BatchNorm running-stat mismatch!)
  2. Background-composited rendering: r_comp = r_rgb * m_ren + q_rgb * (1 - m_ren)
     -> Outside the rendered 3DGS, q_rgb == r_comp identically!
     -> Scale error beta_ray produces a razor-sharp boundary ring in (q_rgb - r_comp)
        WITHOUT depending on noisy query masks m_qry (immune to FastSAM/YOLOv5 mask noise!).
  3. Held-out GSO scale-sweep validation printed every 500 steps.
"""
import argparse
import glob
import math
import os
import sys
import time

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.train_megapose_silbias import random_so3


class GSO3DGSConvNeXtRefiner(nn.Module):
    """LayerNorm/GroupNorm-only ConvNeXt-Tiny Siamese Render-and-Compare Refiner (zero query mask needed!)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # ConvNeXt-Tiny: pure LayerNorm (zero BatchNorm!), stride-8 (192 ch) and stride-16 (384 ch)
        self.backbone = timm.create_model(
            "convnext_tiny", pretrained=pretrained, features_only=True, out_indices=(1, 2)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Rendered silhouette stem (1 ch -> 32 ch at stride 16) using GroupNorm
        self.mask_stem = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
        )
        # Stride-8 fine diff compression: 192*2 -> 96 (downsampled to stride 16)
        self.fine_fuse = nn.Sequential(
            nn.Conv2d(384, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU(),
        )
        # Stride-16 fusion: [q16(384), r16(384), q16-r16(384), fine(96), mask(32)] = 1280 ch
        self.fuse = nn.Sequential(
            nn.Conv2d(1280, 384, 3, stride=1, padding=1), nn.GroupNorm(16, 384), nn.GELU(),
            nn.Conv2d(384, 256, 3, stride=2, padding=1), nn.GroupNorm(16, 256), nn.GELU(),
            nn.Conv2d(256, 256, 3, stride=2, padding=1), nn.GroupNorm(16, 256), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 6),  # [beta_ray(1), d_xy_norm(2), d_omega(3)]
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, q_rgb: torch.Tensor, r_rgb: torch.Tensor, m_ren: torch.Tensor):
        # Composite rendered 3DGS onto real query background -> exact background match!
        r_comp = r_rgb * m_ren + q_rgb * (1.0 - m_ren)
        qn = (q_rgb - self.mean) / self.std
        rn = (r_comp - self.mean) / self.std
        q8, q16 = self.backbone(qn)
        r8, r16 = self.backbone(rn)

        f_fine = self.fine_fuse(torch.cat([q8 - r8, q8 * r8], dim=1))
        f_msk = self.mask_stem(m_ren)
        if f_msk.shape[-2:] != q16.shape[-2:]:
            f_msk = F.interpolate(f_msk, size=q16.shape[-2:], mode="bilinear", align_corners=False)
        if f_fine.shape[-2:] != q16.shape[-2:]:
            f_fine = F.interpolate(f_fine, size=q16.shape[-2:], mode="bilinear", align_corners=False)

        x = torch.cat([q16, r16, q16 - r16, f_fine, f_msk], dim=1)
        out = self.head(self.fuse(x))
        beta_ray = out[:, 0:1].clamp(-0.18, 0.18)
        d_xy_norm = out[:, 1:3].clamp(-0.06, 0.06)
        d_om = out[:, 3:6].clamp(-0.12, 0.12)
        return beta_ray, d_xy_norm, d_om


def apply_refiner_update(T_cur: torch.Tensor, beta_ray: torch.Tensor, d_xy_norm: torch.Tensor, d_om: torch.Tensor, update_rot: bool = True) -> torch.Tensor:
    R_cur = T_cur[:, :3, :3]
    t_cur = T_cur[:, :3, 3]
    R_new = torch.bmm(so3_exp_map(d_om), R_cur) if update_rot else R_cur
    t_scaled = t_cur * torch.exp(beta_ray)
    z = t_scaled[:, 2:3].clamp(min=0.1)
    t_new = torch.cat([t_scaled[:, 0:2] + d_xy_norm * z, t_scaled[:, 2:3]], dim=-1)
    T_out = torch.eye(4, dtype=T_cur.dtype, device=T_cur.device).unsqueeze(0).repeat(T_cur.shape[0], 1, 1)
    T_out[:, :3, :3] = R_new
    T_out[:, :3, 3] = t_new
    return T_out


def synthesize_cluttered_bg(B: int, H: int, W: int, device: torch.device) -> torch.Tensor:
    c1 = F.interpolate(torch.rand((B, 3, 4, 4), device=device), size=(H, W), mode="bilinear", align_corners=False)
    c2 = F.interpolate(torch.rand((B, 3, 14, 14), device=device), size=(H, W), mode="nearest")
    c3 = torch.randn((B, 3, H, W), device=device) * 0.06
    w = torch.rand((B, 1, 1, 1), device=device)
    return (w * c1 + (1.0 - w) * c2 + c3).clamp(0.0, 1.0)


def build_gso_n64_bank(gso_root: str, n_objects: int = 60, seed: int = 42):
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
            td = float(rng.uniform(0.09, 0.24))
            verts = verts * (td / diam)
            diam = td
            mesh.vertices = verts
            p3d_mesh = p3d_ren.prepare_mesh(idx, mesh)

            n_ref = 64
            ref_views = []
            az0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for k in range(n_ref):
                az = az0 + 2.0 * math.pi * k / n_ref
                el = float(rng.uniform(math.radians(15.0), math.radians(72.0)))
                cam_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
                z_ax = -cam_dir
                x_ax = np.cross(np.array([0.0, 0.0, 1.0]), z_ax)
                x_ax /= np.linalg.norm(x_ax) + 1e-8
                y_ax = np.cross(z_ax, x_ax)
                R_o2c = np.stack([x_ax, y_ax, z_ax], axis=1).T.astype(np.float32)
                t_o2c = np.array([0.0, 0.0, float(rng.uniform(0.65, 1.15))], dtype=np.float32)
                T = np.eye(4, dtype=np.float32)
                T[:3, :3], T[:3, 3] = R_o2c, t_o2c
                ren = p3d_ren.render_batch(p3d_mesh, torch.from_numpy(T).unsqueeze(0).to(dev), K_t.unsqueeze(0), (480, 640))
                rgb_u8 = ren["rgb"][0].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                msk_b = ren["mask"][0, 0].cpu().numpy()
                if int(msk_b.sum()) < 150:
                    continue
                ref_views.append({"rgb": rgb_u8, "mask": msk_b, "R": R_o2c, "t": t_o2c, "K": K_np})
            if len(ref_views) < 16:
                continue

            gs_obj = SparseRGB3DGSObject(device="cuda")
            gs_obj.fit_from_rgb_views(ref_views, iters=450, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
            bank.append({"p3d_mesh": p3d_mesh, "gs_obj": gs_obj, "diam": diam})
            if len(bank) % 20 == 0:
                print(f"  [GSO-N64 Bank] Built {len(bank)}/{n_objects} objects ({time.time()-t0:.1f}s)", flush=True)
        except Exception:
            continue
    print(f"[GSO-N64 Bank] Ready: {len(bank)} objects in {time.time()-t0:.1f}s", flush=True)
    return bank, p3d_ren, K_t


@torch.no_grad()
def validate_scale_sweep(model, val_item, p3d_ren, K_t, device):
    model.eval()
    p3d_mesh, gs_obj = val_item["p3d_mesh"], val_item["gs_obj"]
    pts_gs = gs_obj.means_obj
    d_obj = float(torch.linalg.norm(torch.quantile(pts_gs, 0.98, dim=0) - torch.quantile(pts_gs, 0.02, dim=0)).item())
    rng = np.random.default_rng(123)
    T_gt = torch.eye(4, device=device)
    T_gt[:3, :3] = torch.from_numpy(random_so3(rng)).to(device)
    T_gt[:3, 3] = torch.tensor([0.05, -0.03, 0.85], device=device)
    scales = [0.90, 1.00, 1.10]
    T_b = T_gt.unsqueeze(0).repeat(3, 1, 1)
    for i, s in enumerate(scales):
        T_b[i, :3, 3] *= s
    _, K_crop = megapose_crop_tf(T_b, K_t, d_obj, out_size=(224, 224), lamb=1.4)
    ren_gs = gs_obj.render_batch(T_b, K_crop, out_size=(224, 224), return_normals=False)
    ren_op = gs_obj.render_opaque_surface_depth(T_b, K_crop, out_size=(224, 224), alpha_thresh=0.50)
    ren_q = p3d_ren.render_batch(p3d_mesh, T_gt.unsqueeze(0).repeat(3, 1, 1), K_crop, out_size=(224, 224), return_normals=False)
    bg = synthesize_cluttered_bg(3, 224, 224, device)
    q_rgb = torch.where(ren_q["mask"].float() > 0.5, (ren_q["rgb"] / 255.0).float(), bg)
    r_rgb = (ren_gs["rgb"] / 255.0).float()
    m_ren = ren_op["mask"].float()
    b, _, _ = model(q_rgb, r_rgb, m_ren)
    bs = [float(x) for x in b[:, 0].cpu().tolist()]
    model.train()
    return f"val_sweep[+0.105, 0.000, -0.095] -> [{bs[0]:+.3f}, {bs[1]:+.3f}, {bs[2]:+.3f}]"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gso_root", type=str, default="/home/yluo/datasplace/gso_train")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_objects", type=int, default=56)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")

    bank, p3d_ren, K_t = build_gso_n64_bank(args.gso_root, n_objects=args.n_objects, seed=args.seed)
    train_bank, val_item = bank[:-2], bank[-1]
    model = GSO3DGSConvNeXtRefiner(pretrained=True).to(device)
    print(f"[Train GSO3DGSConvNeXtRefiner] Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 8.0e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone.")], "lr": 4.0e-4},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)

    save_dir = "/home/yluo/buffer/MAPPose/gaspose/checkpoints/gso_convnext_refiner"
    os.makedirs(save_dir, exist_ok=True)
    model.train()

    crop_sz = (224, 224)
    best_loss = float("inf")
    hist = []
    t0 = time.time()

    for step in range(1, args.steps + 1):
        item = train_bank[int(rng.integers(0, len(train_bank)))]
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

            wide = (torch.rand(B, 1, device=device) < 0.45).float()
            rel_z_err = (torch.randn(B, 1, device=device) * (0.025 + 0.065 * wide)).clamp(-0.15, 0.15)
            aa = (torch.randn(B, 3, device=device) * math.radians(3.5)).clamp(-0.14, 0.14)
            d_xy = torch.randn(B, 2, device=device) * 0.006

            T_cur = T_gt.clone()
            T_cur[:, :3, :3] = torch.bmm(so3_exp_map(aa), T_gt[:, :3, :3])
            T_cur[:, :3, 3] = T_gt[:, :3, 3] * (1.0 + rel_z_err)
            T_cur[:, :2, 3] = T_cur[:, :2, 3] + d_xy

            _, K_crop = megapose_crop_tf(T_cur, K_t, d_obj, out_size=crop_sz, lamb=1.4)
            ren_gs = gs_obj.render_batch(T_cur, K_crop, out_size=crop_sz, return_normals=False)
            ren_op = gs_obj.render_opaque_surface_depth(T_cur, K_crop, out_size=crop_sz, alpha_thresh=0.50)
            ren_q = p3d_ren.render_batch(p3d_mesh, T_gt, K_crop, out_size=crop_sz, return_normals=False)

            r_rgb = (ren_gs["rgb"] / 255.0).float()
            m_ren = ren_op["mask"].float()

            q_rgb = (ren_q["rgb"] / 255.0).float()
            m_gt = ren_q["mask"].float()
            gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.72, 1.28)
            bias = torch.empty((B, 3, 1, 1), device=device).uniform_(-0.08, 0.08)
            bg = synthesize_cluttered_bg(B, crop_sz[0], crop_sz[1], device)
            q_rgb = torch.where(m_gt > 0.5, (q_rgb * gain + bias).clamp(0.0, 1.0), bg)
            q_rgb = (q_rgb + torch.randn_like(q_rgb) * 0.02).clamp(0.0, 1.0)

            pts_gt = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_gt[:, :3, :3].transpose(1, 2)) + T_gt[:, :3, 3].unsqueeze(1)
            beta_gt = torch.log(T_gt[:, 2:3, 3] / T_cur[:, 2:3, 3].clamp(min=0.1)).clamp(-0.18, 0.18)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            beta_ray, d_xy_norm, d_om = model(q_rgb, r_rgb, m_ren)
            T_pred = apply_refiner_update(T_cur, beta_ray.float(), d_xy_norm.float(), d_om.float(), update_rot=True)
            pts_pred = torch.bmm(verts_obj.unsqueeze(0).expand(B, -1, -1), T_pred[:, :3, :3].transpose(1, 2)) + T_pred[:, :3, 3].unsqueeze(1)
            l_add = (pts_pred - pts_gt).norm(dim=-1).mean() / max(d_obj, 0.05)
            l_beta = F.smooth_l1_loss(beta_ray.float(), beta_gt, beta=0.008)
            loss = l_add + 4.0 * l_beta

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        hist.append({"tot": float(loss.item()), "add": float(l_add.item()), "beta": float(l_beta.item())})
        if step % 250 == 0 or step == 1 or step == args.steps:
            at = float(np.mean([r["tot"] for r in hist[-50:]]))
            aa = float(np.mean([r["add"] for r in hist[-50:]]))
            ab = float(np.mean([r["beta"] for r in hist[-50:]]))
            vs = validate_scale_sweep(model, val_item, p3d_ren, K_t, device)
            print(f"[GSO-ConvNeXt] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | tot={at:.4f} (add={aa:.4f}, beta={ab:.5f}) | {vs}", flush=True)
            if at < best_loss:
                best_loss = at
                torch.save({"model": model.state_dict(), "step": step, "loss": best_loss}, os.path.join(save_dir, "model_best.pth"))

    torch.save({"model": model.state_dict(), "step": args.steps}, os.path.join(save_dir, "model_last.pth"))
    print(f"[GSO-ConvNeXt] Done! Saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()
