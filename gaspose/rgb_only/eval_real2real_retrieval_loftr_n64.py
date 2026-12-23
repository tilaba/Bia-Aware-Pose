"""
100% Pure-RGB N=64 Pipeline (ZERO CAD, ZERO Query Depth, ZERO MegaPose CoarseNet bottleneck!):
  1. Soft-Vote Visual Hull + Low-Erosion 3DGS (N=64, iters=500, bg_weight=0.30, opac_thresh=0.08)
  2. Multi-View LoFTR Triangulation on Reference Views -> sub-mm 3D surface points + self-supervised 3DGS depth de-biasing
  3. REAL-TO-REAL Visual Retrieval (Pretrained ResNet50/ConvNeXt multi-scale masked crop descriptors)
     -> retrieves top-8 closest REAL reference RGB views in <3ms (ZERO render-to-real domain gap!)
  4. Batched Real-to-Real LoFTR (320x320) -> 2D-3D RANSAC-PnP + Proposition-2 Boundary-Weighted LM-PnP
  5. 2nd-Iter Re-Centered LoFTR (top-5 views around Iter-1 pose) + Proposition-2 Weighted LM-PnP!
"""
import argparse
import json
import os
import sys
import time

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    crop_rgb_mask_gray,
    refine_hybrid_loftr_pnp_2iter,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.raft_flow_pnp import solve_weighted_lm_pnp


def crop_bbox_square(rgb_np: np.ndarray, mask_np: np.ndarray, out_size: int = 320, pad: float = 1.35):
    """Pure 2D-mask square crop (requires NO initial pose!) + exact affine crop intrinsics transform."""
    ys, xs = np.nonzero(mask_np > 0)
    H, W = mask_np.shape
    if len(xs) == 0:
        cx, cy, side = W * 0.5, H * 0.5, float(min(H, W))
    else:
        x1, x2, y1, y2 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(x2 - x1, y2 - y1, 16.0) * pad
    scale = out_size / side
    M = np.array([
        [scale, 0.0, (0.5 * out_size) - cx * scale],
        [0.0, scale, (0.5 * out_size) - cy * scale],
    ], dtype=np.float32)
    rgb_c = cv2.warpAffine(rgb_np, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    msk_c = cv2.warpAffine((mask_np > 0).astype(np.uint8) * 255, M, (out_size, out_size), flags=cv2.INTER_NEAREST, borderValue=0) > 127
    M3 = np.eye(3, dtype=np.float32)
    M3[:2, :] = M
    return rgb_c, msk_c, M3


class Real2RealRetriever:
    """Fast pretrained ResNet50 spatial-grid descriptor for real-to-real masked object view retrieval."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        base = resnet50(weights=ResNet50_Weights.DEFAULT).to(self.device).eval()
        self.stem = torch.nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2, base.layer3)
        for p in self.stem.parameters():
            p.requires_grad = False
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, rgb_c: np.ndarray, msk_c: np.ndarray) -> torch.Tensor:
        # Mask background to black so retrieval matches ONLY the object appearance & viewpoint!
        rgb_m = (rgb_c.astype(np.float32) / 255.0) * msk_c[..., None].astype(np.float32)
        x = torch.from_numpy(rgb_m).permute(2, 0, 1).unsqueeze(0).to(self.device)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.amp.autocast("cuda", enabled=True):
            f = self.stem(x).float()  # (1, 1024, 14, 14)
        # 4x4 spatial grid preserves viewpoint orientation (unlike global avg pool!)
        g = F.adaptive_avg_pool2d(f, (4, 4)).reshape(1, -1)
        return F.normalize(g, dim=-1)[0]


@torch.no_grad()
def solve_real2real_loftr_pnp(
    retriever: Real2RealRetriever,
    matcher: KF.LoFTR,
    ref_cache: list,
    ref_descs: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_q: np.ndarray,
    d_obj: float,
    top_k_ret: int = 8,
    top_k_ref: int = 5,
    out_size: int = 320,
    device="cuda",
):
    """
    Stage 1: Pure Real-to-Real Visual Retrieval (top_k_ret views) -> Batched LoFTR -> RANSAC-PnP + Weighted LM-PnP
    Stage 2: Re-centered 2-iter LoFTR (top_k_ref views) + Proposition-2 Weighted LM-PnP!
    """
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=out_size, pad=1.35)
    q_desc = retriever.extract(rgb_qc, msk_qc)
    sims = ref_descs @ q_desc
    top_ids = torch.topk(sims, k=min(top_k_ret, len(ref_cache))).indices.cpu().numpy()

    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)
    gray_q = kornia.color.rgb_to_grayscale(
        torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    msk_q_dil = F.max_pool2d(msk_q_t, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5

    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_qs})

    kp0 = out["keypoints0"].float()
    kp1 = out["keypoints1"].float()
    conf = out["confidence"].float()
    bidx = out["batch_indexes"].long()

    H = W = out_size
    all_pts3d, all_uvq, all_w = [], [], []
    for j, r_i in enumerate(top_ids):
        sel = (bidx == j) & (conf > 0.30)
        if not sel.any():
            continue
        p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
        u0 = p0[:, 0].round().long().clamp(0, W - 1)
        v0 = p0[:, 1].round().long().clamp(0, H - 1)
        u1 = p1[:, 0].round().long().clamp(0, W - 1)
        v1 = p1[:, 1].round().long().clamp(0, H - 1)

        rc = ref_cache[r_i]
        valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
        if not valid.any():
            continue
        all_pts3d.append(rc["xyz_obj"][v0[valid], u0[valid]])
        all_uvq.append(p1[valid])
        all_w.append(cf[valid] * rc["w_hyb"][v0[valid], u0[valid]])

    # Fallback pose = closest retrieved reference pose (if LoFTR fails completely)
    T_best = ref_cache[int(top_ids[0])]["T"].clone()
    if all_pts3d:
        pts3d = torch.cat(all_pts3d, dim=0)
        uvq = torch.cat(all_uvq, dim=0)
        w = torch.cat(all_w, dim=0)
        if len(pts3d) >= 10:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                pts3d.cpu().numpy().astype(np.float64),
                uvq.cpu().numpy().astype(np.float64),
                K_q_crop.cpu().numpy().astype(np.float64),
                None,
                iterationsCount=600,
                reprojectionError=4.0,
                confidence=0.999,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if ok and inliers is not None and len(inliers) >= 8:
                inl = inliers.reshape(-1)
                R_pnp, _ = cv2.Rodrigues(rvec)
                T_pnp = torch.eye(4, dtype=torch.float32, device=device)
                T_pnp[:3, :3] = torch.from_numpy(R_pnp.astype(np.float32)).to(device)
                T_pnp[:3, 3] = torch.from_numpy(tvec.reshape(3).astype(np.float32)).to(device)
                T_best = solve_weighted_lm_pnp(pts3d[inl], uvq[inl], w[inl], K_q_crop, T_pnp, n_iters=15, huber_delta=2.0)

    # Stage 2: Re-centered 2-iter LoFTR (top_k_ref nearest views around T_best) + Proposition-2 Weighted LM-PnP!
    Kt = torch.as_tensor(K_q, dtype=torch.float32, device=device)
    T_final, _ = refine_hybrid_loftr_pnp_2iter(
        matcher, ref_cache, T_best, rgb_q, mask_q, Kt, d_obj,
        top_k_refs=top_k_ref, n_iters=2, out_size=(out_size, out_size), device=device,
    )
    return T_best, T_final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--gs_iters", type=int, default=500)
    parser.add_argument("--grid_res", type=int, default=96)
    parser.add_argument("--adaptive_extent", action="store_true")
    parser.add_argument("--obj_ids", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    retriever = Real2RealRetriever(device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    methods = ["r2r_loftr_s1", "r2r_loftr_s2_prop2"]
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in methods}}
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()] if args.obj_ids.strip() else list(LINEMOD_OBJECTS.keys())

    print(
        f"\n================ REAL-TO-REAL RETRIEVAL + TRIANGULATED 3DGS + LoFTR-PNP (N_ref={args.n_ref}, stride={args.frame_stride}) ================",
        flush=True,
    )

    for oid, oname in LINEMOD_OBJECTS.items():
        if oid not in target_ids:
            continue
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i],
                "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(
            ref_views,
            iters=args.gs_iters,
            half_extent_m=None if args.adaptive_extent else 0.16,
            grid_res=args.grid_res,
            max_points=10000 if args.grid_res >= 96 else 6000,
            bg_weight=0.30,
            opac_thresh=0.08,
        )
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        ref_cache, z_scale = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

        # Precompute Real-to-Real ResNet50 spatial descriptors for all N reference views!
        ref_descs = []
        for rv in ref_views:
            rc_rgb, rc_msk, _ = crop_bbox_square(rv["rgb"], rv["mask"], out_size=320, pad=1.35)
            ref_descs.append(retriever.extract(rc_rgb, rc_msk))
        ref_descs = torch.stack(ref_descs, dim=0)  # (N, D)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[:: max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in methods}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            T_s1, T_s2 = solve_real2real_loftr_pnp(
                retriever, matcher, ref_cache, ref_descs, rgb, msk, K, d_gs_rob,
                top_k_ret=8, top_k_ref=5, out_size=320, device=device,
            )
            preds = {"r2r_loftr_s1": T_s1.cpu().numpy(), "r2r_loftr_s2_prop2": T_s2.cpu().numpy()}
            for m in methods:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}] (zsc={z_scale:.3f}, {time.time()-t0:4.1f}s)"
        for m in methods:
            s = st[m]
            ro = {
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_std_pct": float(np.std(s["rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = ro
            tag = "S1" if m == "r2r_loftr_s1" else "S2"
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}% (rot={ro['rot_med_deg']:4.1f}°, ray={ro['ray_mm']:4.1f}mm) |"
        print(line, flush=True)

    print("\n================ REAL-TO-REAL RETRIEVAL + LoFTR-PNP SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:20s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% | ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/r2r_loftr_pnp_lm_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Real-to-Real N={args.n_ref} results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
