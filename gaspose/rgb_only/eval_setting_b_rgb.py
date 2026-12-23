"""
Setting B (100% Pure-RGB Multi-View Onboarding -> Single-Image Pure-RGB Query, ZERO Query Depth!)
Strictly Fair Evaluation on LINEMOD 13 Objects comparing:
  1. baseline_rgb : Frozen PureRGBRefineNet on sparse 3DGS (no adapter)
  2. generic_rgb  : Equal-capacity GenericRGBAdapterRefiner (same 0.33M params, no bias cues/supervision)
  3. sil_bias_rgb : Ours - SilBiasRGBRefiner (depth-free 6-ch cue, (0,1] gate, multiplicative ray adapter, no N input)
  4. oracle_cad   : Frozen PureRGBRefineNet using TRUE CAD mesh (upper bound)

Reports ALL Setting B RGB metrics:
  - Proj2D@5px (%), ADD(-S)-0.1d (%), 5cm5deg (%)
  - Relative optical-axis error |Delta t_z / t_z| (%) and signed Delta t_z / t_z (%)
  - Optical-axis vs lateral translation error decomposition (mm)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import kornia
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.fp_refiner import tf_from_pose_box3d
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
from gaspose.rgb_only.rgb_refiner import (
    GenericRGBAdapterRefiner,
    PureRGBRefineNet,
    SilBiasRGBRefiner,
    decode_rgb_pose,
)

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}
SYMMETRIC_IDS = {10, 11}


def estimate_monocular_t0(mask_q: np.ndarray, K: np.ndarray, d_obj: float) -> np.ndarray:
    """100% Pure-RGB monocular translation init from 2D mask bbox + proxy diameter (ZERO query depth!)."""
    ys, xs = np.nonzero(mask_q > 0)
    if len(xs) == 0:
        return np.array([0.0, 0.0, 0.85], dtype=np.float32)
    u_c = 0.5 * (xs.min() + xs.max())
    v_c = 0.5 * (ys.min() + ys.max())
    w_px = max(float(xs.max() - xs.min()), 8.0)
    h_px = max(float(ys.max() - ys.min()), 8.0)
    # Approximate projected sphere diameter via geometric mean / max of bbox
    f = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
    proj_d = 0.7 * max(w_px, h_px) + 0.3 * math.sqrt(w_px * h_px)
    tz = float(np.clip(f * d_obj / max(proj_d, 8.0), 0.30, 2.50))
    tx = (u_c - K[0, 2]) * tz / K[0, 0]
    ty = (v_c - K[1, 2]) * tz / K[1, 1]
    return np.array([tx, ty, tz], dtype=np.float32)


@torch.no_grad()
def run_pure_rgb_pose(
    refiner,
    proxy_render_fn,
    d_obj: float,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K: np.ndarray,
    rot_grid: np.ndarray,
    n_iters: int = 5,
    top_k_coarse: int = 8,
    device: str = "cuda",
):
    dev = torch.device(device)
    K_t = torch.as_tensor(K, dtype=torch.float32, device=dev)
    t0 = estimate_monocular_t0(mask_q, K, d_obj)
    radius = 0.5 * d_obj

    # Stage 1: Coarse RGB + Silhouette matching over upper-hemisphere Fibonacci grid (64x64)
    M = len(rot_grid)
    poses_all = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).repeat(M, 1, 1)
    poses_all[:, :3, :3] = torch.from_numpy(rot_grid).to(dev)
    poses_all[:, :3, 3] = torch.from_numpy(t0).to(dev).unsqueeze(0)

    tf_64 = tf_from_pose_box3d(poses_all[:1], K_t, d_obj, out_size=(64, 64), crop_ratio=1.2)
    K_64 = torch.bmm(tf_64, K_t.unsqueeze(0)).expand(M, -1, -1)
    ren64 = proxy_render_fn(poses_all, K_64, (64, 64), False)
    rgb_h = ren64["rgb"] / 255.0
    msk_h = ren64["mask"][:, 0].float()

    rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=dev).permute(2, 0, 1).unsqueeze(0)
    msk_qt = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=dev).unsqueeze(0).unsqueeze(0)
    rgb_qc = kornia.geometry.transform.warp_perspective(rgb_qt, tf_64, dsize=(64, 64), mode="bilinear", align_corners=False) / 255.0
    msk_qc = (kornia.geometry.transform.warp_perspective(msk_qt, tf_64, dsize=(64, 64), mode="nearest", align_corners=False) > 0.5)[:, 0].float()

    inter = (msk_h * msk_qc).sum(dim=(1, 2))
    union = ((msk_h + msk_qc) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
    iou = inter / union
    joint_m = (msk_h * msk_qc).unsqueeze(1)
    l1_rgb = ((rgb_h - rgb_qc).abs() * joint_m).sum(dim=(1, 2, 3)) / (3.0 * joint_m.sum(dim=(1, 2, 3)).clamp(min=1.0))
    coarse_sc = iou - 1.2 * l1_rgb
    top_idx = torch.topk(coarse_sc, k=min(top_k_coarse, M)).indices
    poses = poses_all[top_idx].clone()

    # Area-based monocular initial scale alignment
    area_q = msk_qc.sum().clamp(min=16.0)
    area_h = msk_h[top_idx].sum(dim=(1, 2)).clamp(min=16.0)
    scale_fix = torch.sqrt(area_h / area_q).clamp(0.65, 1.50)
    poses[:, :3, 3] = poses[:, :3, 3] * scale_fix.unsqueeze(-1)

    B = poses.shape[0]
    d_t = torch.full((B,), d_obj, dtype=torch.float32, device=dev)
    rgb_qB = rgb_qt.expand(B, -1, -1, -1)
    msk_qB = msk_qt.expand(B, -1, -1, -1)

    # Stage 2: Iterative Pure-RGB Render-and-Compare Refinement (ZERO query depth!)
    for _ in range(n_iters):
        tf_c = tf_from_pose_box3d(poses, K_t, d_obj, out_size=(160, 160), crop_ratio=1.2)
        K_eff = torch.bmm(tf_c, K_t.unsqueeze(0).expand(B, -1, -1))
        ren = proxy_render_fn(poses, K_eff, (160, 160), True)
        rgbA = ren["rgb"] / 255.0
        xyzA = ren["xyz_map"]
        geoA = ren.get("geo_meta", None)

        rgbB = kornia.geometry.transform.warp_perspective(rgb_qB, tf_c, dsize=(160, 160), mode="bilinear", align_corners=False) / 255.0
        mskB = (kornia.geometry.transform.warp_perspective(msk_qB, tf_c, dsize=(160, 160), mode="nearest", align_corners=False) > 0.5).float()

        center = poses[:, :3, 3].reshape(B, 3, 1, 1)
        invA = xyzA[:, 2:3] < 0.001
        xyzA_n = ((xyzA - center) / radius).masked_fill(
            invA.expand(B, 3, -1, -1) | (((xyzA - center) / radius).abs() >= 2.0), 0.0
        )
        A_in = torch.cat([rgbA, xyzA_n], dim=1).float()
        B_in = torch.cat([rgbB, mskB], dim=1).float()

        with torch.amp.autocast("cuda", enabled=True):
            if isinstance(refiner, PureRGBRefineNet):
                out = refiner(A_in, B_in)
            else:
                out = refiner(A_in, B_in, geo_meta=geoA)
        poses = decode_rgb_pose(poses, K_t, out, d_t, rot_normalizer=refiner.rot_normalizer)

    # Stage 3: Pure-RGB Silhouette IoU + Foreground Appearance Selection (ZERO query depth!)
    tf_c = tf_from_pose_box3d(poses, K_t, d_obj, out_size=(160, 160), crop_ratio=1.15)
    K_eff = torch.bmm(tf_c, K_t.unsqueeze(0).expand(B, -1, -1))
    ren = proxy_render_fn(poses, K_eff, (160, 160), False)
    rgbA = ren["rgb"] / 255.0
    mskA = ren["mask"][:, 0].float()
    rgbB = kornia.geometry.transform.warp_perspective(rgb_qB, tf_c, dsize=(160, 160), mode="bilinear", align_corners=False) / 255.0
    mskB = (kornia.geometry.transform.warp_perspective(msk_qB, tf_c, dsize=(160, 160), mode="nearest", align_corners=False) > 0.5)[:, 0].float()

    inter = (mskA * mskB).sum(dim=(1, 2))
    union = ((mskA + mskB) > 0.5).float().sum(dim=(1, 2)).clamp(min=1.0)
    iou = inter / union
    joint_m = (mskA * mskB).unsqueeze(1)
    rgb_sim = 1.0 - ((rgbA - rgbB).abs() * joint_m).sum(dim=(1, 2, 3)) / (3.0 * joint_m.sum(dim=(1, 2, 3)).clamp(min=1.0))
    final_sc = 1.5 * iou + 1.0 * rgb_sim
    best_i = int(final_sc.argmax().item())
    return poses[best_i].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--backbone_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/pure_rgb_backbone_gso/model_best.pth")
    parser.add_argument("--sil_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/sil_bias_rgb_v1/model_best.pth")
    parser.add_argument("--gen_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/generic_rgb_v1/model_best.pth")
    parser.add_argument("--n_ref", type=int, default=8)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--n_iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda")
    p3d_ren = PyTorch3DMeshRenderer(device="cuda")
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    # Load frozen PureRGB backbone + SilBias + Generic Control
    backbone = PureRGBRefineNet().to(device)
    ck_b = torch.load(args.backbone_ckpt, map_location=device)
    backbone.load_state_dict(ck_b["model"] if "model" in ck_b else ck_b, strict=True)
    backbone.eval()

    models = {"baseline_rgb": backbone, "oracle_cad": backbone}
    if os.path.exists(args.gen_ckpt):
        gen_m = GenericRGBAdapterRefiner(PureRGBRefineNet().to(device)).to(device)
        gen_m.load_state_dict(torch.load(args.gen_ckpt, map_location=device)["model"], strict=True)
        gen_m.eval()
        models["generic_rgb"] = gen_m
    if os.path.exists(args.sil_ckpt):
        sil_m = SilBiasRGBRefiner(PureRGBRefineNet().to(device)).to(device)
        sil_m.load_state_dict(torch.load(args.sil_ckpt, map_location=device)["model"], strict=True)
        sil_m.eval()
        models["sil_bias_rgb"] = sil_m

    method_order = [m for m in ("baseline_rgb", "generic_rgb", "sil_bias_rgb", "oracle_cad") if m in models]
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=180, z_min=0.25)

    print(f"\n================ SETTING B (100% PURE-RGB) LINEMOD N_ref={args.n_ref}, stride={args.frame_stride} ================", flush=True)
    summary = {"setting": "B_pure_rgb", "n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in method_order}}

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)
        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = []
        for idx in ref_idxs:
            fk = fks[idx]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
            K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all[idx], "K": K})

        gs_obj = SparseRGB3DGSObject(device="cuda")
        gs_obj.fit_from_rgb_views(ref_views, iters=350)

        mesh = load_mesh_meters(models_dir, oid)
        p3d_mesh = p3d_ren.prepare_mesh(oid, mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) > 512:
            verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
        pts_t = torch.from_numpy(verts).to(device)
        diam_gt = float(models_info[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        def gs_render_fn(poses, Ks, sz, need_meta):
            return gs_obj.render_batch(poses, Ks, out_size=sz, return_geo_meta=need_meta)

        def cad_render_fn(poses, Ks, sz, need_meta):
            return p3d_ren.render_batch(p3d_mesh, poses, Ks, out_size=sz)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"add": [], "proj2d": [], "5cm5d": [], "rel_z": [], "abs_rel_z": [], "ray_mm": [], "lat_mm": [], "rot": []} for m in method_order}

        for idx in test_idxs:
            fk = fks[idx]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
            K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt, t_gt = R_all[idx], t_all[idx]
            R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
            t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)
            K_t = torch.as_tensor(K, dtype=torch.float32, device=device)

            pts_gt = pts_t @ R_gt_t.T + t_gt_t.unsqueeze(0)
            uv_gt = (pts_gt @ K_t.T)
            uv_gt = uv_gt[:, :2] / uv_gt[:, 2:3].clamp(min=1e-4)

            ray_u = t_gt / (np.linalg.norm(t_gt) + 1e-8)

            for m in method_order:
                rfn = cad_render_fn if m == "oracle_cad" else gs_render_fn
                d_use = diam_gt if m == "oracle_cad" else gs_obj.diameter_m
                T_est = run_pure_rgb_pose(models[m], rfn, d_use, rgb, msk, K, rot_grid, n_iters=args.n_iters)
                R_e, t_e = T_est[:3, :3], T_est[:3, 3]
                R_et = torch.as_tensor(R_e, dtype=torch.float32, device=device)
                t_et = torch.as_tensor(t_e, dtype=torch.float32, device=device)

                pts_e = pts_t @ R_et.T + t_et.unsqueeze(0)
                if not is_sym:
                    e_add = float(torch.linalg.norm(pts_e - pts_gt, dim=-1).mean().item())
                else:
                    e_add = float(torch.cdist(pts_e, pts_gt).min(dim=-1).values.mean().item())
                uv_e = pts_e @ K_t.T
                uv_e = uv_e[:, :2] / uv_e[:, 2:3].clamp(min=1e-4)
                e_proj = float(torch.linalg.norm(uv_e - uv_gt, dim=-1).mean().item())

                dR = R_e @ R_gt.T
                rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
                dt_vec = t_e - t_gt
                tr_m = float(np.linalg.norm(dt_vec))
                dt_ray = float(np.dot(dt_vec, ray_u))
                dt_lat = float(np.linalg.norm(dt_vec - dt_ray * ray_u))
                rel_z = float((t_e[2] - t_gt[2]) / max(t_gt[2], 1e-4))

                st[m]["add"].append(float(e_add < 0.10 * diam_gt))
                st[m]["proj2d"].append(float(e_proj < 5.0))
                st[m]["5cm5d"].append(float(tr_m < 0.05 and rot_deg < 5.0))
                st[m]["rel_z"].append(rel_z)
                st[m]["abs_rel_z"].append(abs(rel_z))
                st[m]["ray_mm"].append(abs(dt_ray) * 1000.0)
                st[m]["lat_mm"].append(dt_lat * 1000.0)
                st[m]["rot"].append(rot_deg)

        line = f"  [{oid:02d} {oname:11s}]"
        for m in method_order:
            s = st[m]
            res_o = {
                "add01d": float(np.mean(s["add"])),
                "proj2d_5px": float(np.mean(s["proj2d"])),
                "5cm5deg": float(np.mean(s["5cm5d"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_abs_pct": float(np.mean(s["abs_rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "lat_mm": float(np.mean(s["lat_mm"])),
                "rot_med_deg": float(np.median(s["rot"])),
            }
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = res_o
            line += f" {m[:4]}:P2D={res_o['proj2d_5px']*100:4.1f}%,ADD={res_o['add01d']*100:4.1f}%,|dz/z|={res_o['rel_z_abs_pct']:4.1f}% |"
        print(line, flush=True)

    print("\n================ SETTING B (PURE-RGB) OVERALL MEAN ================", flush=True)
    for m in method_order:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:13s} | Proj2D@5px={mr['proj2d_5px']*100:5.2f}% | ADD(-S)={mr['add01d']*100:5.2f}% | "
            f"5cm5°={mr['5cm5deg']*100:5.2f}% | |dz/z|={mr['rel_z_abs_pct']:4.2f}% (signed {mr['rel_z_signed_pct']:+5.2f}%) | "
            f"ray={mr['ray_mm']:5.1f}mm, lat={mr['lat_mm']:4.1f}mm, rot_med={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/setting_b_pure_rgb_lm_n{args.n_ref}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Setting B results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
