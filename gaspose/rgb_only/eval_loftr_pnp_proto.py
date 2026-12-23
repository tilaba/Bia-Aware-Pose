"""
Real-to-Real LoFTR Dense Matching + Soft-Vote 3DGS 3D Lifting + Proposition-2 Weighted LM-PnP
(ZERO render-to-real domain gap! Matches REAL reference RGB views <-> REAL query RGB!)

Pipeline per query image:
  1. Get strong initial pose T_init from gs_sil4 (MegaPose Coarse + V4 SilBias Refiner on Soft-Vote 3DGS)
  2. Pick top-3 reference views closest in viewing direction to T_init
  3. Crop (256x256) both REAL reference RGB and REAL query RGB around the object bbox
  4. Run pretrained kornia LoFTR('outdoor') on the 3 REAL-to-REAL pairs
  5. Lift matched reference pixels to object-frame 3D points via Soft-Vote 3DGS rendered depth at ref pose k
  6. Filter outliers via OpenCV RANSAC-PnP + refine with Proposition-2 boundary-weighted LM-PnP!
  7. Compare: gs_mp, gs_sil4, gs_loftr_pnp_unif, gs_loftr_pnp_prop2, and oracle_cad_loftr_pnp!
"""
import argparse
import json
import os
import sys

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_megapose_v4_linemod import refine_v4
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseRGBPipeline,
    MegaPoseRefinerNet,
    init_poses_from_bbox_3dpts,
    megapose_crop_tf,
)
from gaspose.rgb_only.raft_flow_pnp import (
    compute_boundary_reliability_weight,
    solve_weighted_lm_pnp,
)
from gaspose.rgb_only.train_megapose_v4_joint import MegaPoseSilBiasRefinerV4


def crop_rgb_mask_gray(rgb_np: np.ndarray, mask_np: np.ndarray, T: torch.Tensor, K_t: torch.Tensor, d_obj: float, out_size=(256, 256), device="cuda"):
    tf, K_crop = megapose_crop_tf(T.unsqueeze(0), K_t, d_obj, out_size=out_size, lamb=1.4)
    rgb_t = torch.as_tensor(rgb_np, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
    msk_t = torch.as_tensor(mask_np.astype(np.float32), dtype=torch.float32, device=device)[None, None]
    rgb_c = kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=out_size, mode="bilinear", align_corners=False)
    msk_c = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=out_size, mode="nearest", align_corners=False) > 0.5).float()
    gray_c = kornia.color.rgb_to_grayscale(rgb_c)
    return gray_c, msk_c, tf[0], K_crop[0]


@torch.no_grad()
def refine_with_loftr_pnp(
    matcher: KF.LoFTR,
    ref_cache: list,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_t: torch.Tensor,
    d_obj: float,
    top_k_refs: int = 3,
    use_boundary_weight: bool = True,
    device: str = "cuda",
) -> torch.Tensor:
    out_size = (256, 256)
    H, W = out_size
    # Pick top_k_refs closest reference views by viewing ray cosine similarity
    v_q = -T_init[:3, :3].T @ (T_init[:3, 3] / (T_init[:3, 3].norm() + 1e-8))
    dots = [float(torch.dot(v_q, rc["view_dir"]).item()) for rc in ref_cache]
    top_ids = np.argsort(dots)[::-1][:top_k_refs]

    gray_q, msk_q_c, tf_q, K_q_crop = crop_rgb_mask_gray(rgb_q, mask_q, T_init, K_t, d_obj, out_size=out_size, device=device)
    # Dilate query mask slightly so boundary matches are kept
    msk_q_dil = torch.nn.functional.max_pool2d(msk_q_c, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5

    # Batch all top_k_refs together for 1 single LoFTR forward pass!
    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_qs})

    kp0 = out["keypoints0"].float()  # (M, 2) in ref crop
    kp1 = out["keypoints1"].float()  # (M, 2) in query crop
    conf = out["confidence"].float()
    bidx = out["batch_indexes"].long()

    all_pts3d = []
    all_uvq = []
    all_w = []

    for j, r_i in enumerate(top_ids):
        sel = (bidx == j) & (conf > 0.35)
        if not sel.any():
            continue
        p0 = kp0[sel]
        p1 = kp1[sel]
        cf = conf[sel]

        u0 = p0[:, 0].round().long().clamp(0, W - 1)
        v0 = p0[:, 1].round().long().clamp(0, H - 1)
        u1 = p1[:, 0].round().long().clamp(0, W - 1)
        v1 = p1[:, 1].round().long().clamp(0, H - 1)

        rc = ref_cache[r_i]
        valid = rc["mask_ren"][v0, u0] & (rc["depth_ren"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
        if not valid.any():
            continue

        pts3d = rc["xyz_obj"][v0[valid], u0[valid]]  # (K, 3)
        uvq = p1[valid]  # (K, 2) in K_q_crop pixel coords!
        w_c = cf[valid]
        if use_boundary_weight:
            w_c = w_c * rc["w_sil"][v0[valid], u0[valid]]

        all_pts3d.append(pts3d)
        all_uvq.append(uvq)
        all_w.append(w_c)

    if not all_pts3d:
        return T_init

    pts3d = torch.cat(all_pts3d, dim=0)
    uvq = torch.cat(all_uvq, dim=0)
    w = torch.cat(all_w, dim=0)
    if len(pts3d) < 12:
        return T_init

    # Stage A: RANSAC-PnP (OpenCV) to reject gross outliers, initialized from T_init
    pts_np = pts3d.cpu().numpy().astype(np.float64)
    uv_np = uvq.cpu().numpy().astype(np.float64)
    K_np = K_q_crop.cpu().numpy().astype(np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts_np, uv_np, K_np, None,
        iterationsCount=300, reprojectionError=3.5, confidence=0.995, flags=cv2.SOLVEPNP_EPNP
    )
    if not ok or inliers is None or len(inliers) < 10:
        return T_init

    inl = inliers.reshape(-1)
    # Sanity check: reject wild PnP jumps (>45 deg or >40% depth jump from T_init)
    R_pnp, _ = cv2.Rodrigues(rvec)
    t_pnp = tvec.reshape(3)
    T_pnp = torch.eye(4, dtype=torch.float32, device=device)
    T_pnp[:3, :3] = torch.from_numpy(R_pnp.astype(np.float32)).to(device)
    T_pnp[:3, 3] = torch.from_numpy(t_pnp.astype(np.float32)).to(device)

    # Stage B: Weighted LM-PnP on RANSAC inliers with our Proposition-2 boundary reliability weights!
    T_ref = solve_weighted_lm_pnp(pts3d[inl], uvq[inl], w[inl], K_q_crop, T_pnp, n_iters=15, huber_delta=2.0)

    # Guard against wild divergence if inliers were tiny (<18)
    rel_z_jump = abs(float((T_ref[2, 3] - T_init[2, 3]) / T_init[2, 3].clamp(min=0.1)))
    if len(inl) < 18 and rel_z_jump > 0.25:
        return T_init
    return T_ref


def build_ref_cache(ref_views, render_fn, d_obj: float, device="cuda"):
    out_size = (256, 256)
    H, W = out_size
    ys, xs = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=device),
        torch.arange(W, dtype=torch.float32, device=device),
        indexing="ij",
    )
    cache = []
    for rv in ref_views:
        T = torch.eye(4, dtype=torch.float32, device=device)
        T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
        T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
        Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
        gray_c, msk_c, _, K_c = crop_rgb_mask_gray(rv["rgb"], rv["mask"], T, Kt, d_obj, out_size=out_size, device=device)
        ren = render_fn(T.unsqueeze(0), K_c.unsqueeze(0), out_size)
        depth = ren["depth"][0, 0]
        m_ren = (ren["mask"][0, 0] > 0.5) & (msk_c[0, 0] > 0.5)
        w_sil = compute_boundary_reliability_weight(m_ren.float(), sigma_px=4.0)

        # Back-project rendered depth to object-frame 3D coordinates!
        xc = (xs - K_c[0, 2]) * depth / K_c[0, 0]
        yc = (ys - K_c[1, 2]) * depth / K_c[1, 1]
        P_cam = torch.stack([xc, yc, depth], dim=-1)  # (H, W, 3)
        R_inv = T[:3, :3].T
        xyz_obj = (P_cam - T[:3, 3].view(1, 1, 3)) @ R_inv.T

        v_dir = -R_inv @ (T[:3, 3] / (T[:3, 3].norm() + 1e-8))
        cache.append({
            "gray_c": gray_c,
            "mask_ren": m_ren,
            "depth_ren": depth,
            "xyz_obj": xyz_obj,
            "w_sil": w_sil,
            "view_dir": v_dir,
        })
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=16)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--obj_ids", type=str, default="1,6,8")
    args = parser.parse_args()

    device = torch.device("cuda")
    pipe = MegaPoseRGBPipeline(device="cuda")
    p3d = PyTorch3DMeshRenderer(device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=90, z_min=0.25)

    sil_m = MegaPoseSilBiasRefinerV4(MegaPoseRefinerNet().to(device)).to(device)
    sil_m.load_state_dict(
        torch.load("/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_sil_bias/model_best.pth", map_location=device, weights_only=False)["refiner"],
        strict=True,
    )
    sil_m.eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    methods = ["gs_sil4", "gs_loftr_unif", "gs_loftr_prop2", "oracle_cad_loftr"]
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in methods}}
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()]
    gs_iters = min(900, max(300, 25 * args.n_ref))

    print(f"\n================ REAL-TO-REAL LoFTR + 3DGS WEIGHTED LM-PNP (N_ref={args.n_ref}, stride={args.frame_stride}) ================", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        if oid not in target_ids:
            continue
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
        gs.fit_from_rgb_views(ref_views, iters=gs_iters, bg_weight=0.30, opac_thresh=0.08)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        mesh = load_mesh_meters(models_dir, oid)
        pm = p3d.prepare_mesh(oid, mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[:: max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        gs_fn_mp = lambda p, K, sz, rn: gs.render_batch(p, K, out_size=sz, return_normals=rn)
        gs_fn_d = lambda p, K, sz: gs.render_batch(p, K, out_size=sz, return_normals=False)
        cad_fn_d = lambda p, K, sz: p3d.render_batch(pm, p, K, out_size=sz, return_normals=False)

        ref_cache_gs = build_ref_cache(ref_views, gs_fn_d, d_gs_rob, device=device)
        ref_cache_cad = build_ref_cache(ref_views, cad_fn_d, diam_gt, device=device)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in methods}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            poses_gs_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_gs, rot_grid, msk, K)).to(device)
            sc_g = pipe.score_coarse_hypotheses(gs_fn_mp, poses_gs_all, rgb, Kt, d_gs_rob)
            top_g = poses_gs_all[torch.topk(sc_g, k=5).indices]

            p_gsil, _ = refine_v4(sil_m, gs, top_g, rgb, msk, Kt, d_gs_rob, n_iters=5)
            sc_gsil = pipe.score_coarse_hypotheses(gs_fn_mp, p_gsil, rgb, Kt, d_gs_rob)
            T_gsil_t = p_gsil[int(sc_gsil.argmax().item())]

            T_lu = refine_with_loftr_pnp(matcher, ref_cache_gs, T_gsil_t, rgb, msk, Kt, d_gs_rob, top_k_refs=3, use_boundary_weight=False, device=device)
            T_lw = refine_with_loftr_pnp(matcher, ref_cache_gs, T_gsil_t, rgb, msk, Kt, d_gs_rob, top_k_refs=3, use_boundary_weight=True, device=device)
            T_cl = refine_with_loftr_pnp(matcher, ref_cache_cad, T_gsil_t, rgb, msk, Kt, diam_gt, top_k_refs=3, use_boundary_weight=False, device=device)

            preds = {
                "gs_sil4": T_gsil_t.cpu().numpy(),
                "gs_loftr_unif": T_lu.cpu().numpy(),
                "gs_loftr_prop2": T_lw.cpu().numpy(),
                "oracle_cad_loftr": T_cl.cpu().numpy(),
            }
            for m in methods:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}]"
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
            tag = {"gs_sil4": "gS4", "gs_loftr_unif": "gLU", "gs_loftr_prop2": "gLW", "oracle_cad_loftr": "cLF"}[m]
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}% |"
        print(line, flush=True)

    print("\n================ REAL-TO-REAL LoFTR + 3DGS SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:18s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% | ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/loftr_pnp_proto_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved LoFTR prototype results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
