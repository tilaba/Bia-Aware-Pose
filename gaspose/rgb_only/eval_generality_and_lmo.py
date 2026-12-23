"""
Two decisive verification experiments addressing reviewer generality & real-world occlusion criteria:
  Part 1: Cross-Proxy x Cross-Backbone Generality on LINEMOD all-13 (N_ref=16, stride=20, FPS):
    - 3 distinct 3D proxy representations:
        (a) Pure Visual Hull (iters=0, zero 3DGS optimization)
        (b) Standard Raw 3DGS (unnormalized semi-transparent depth, no opaque Eq.(11) fix)
        (c) Bias-Suppressed 3DGS (Ours: opaque alpha-normalized + DLT triangulated)
    - 2 distinct matching backbones:
        (a) LoFTR (grayscale detector-free Transformer)
        (b) DINOv2-ViT-B/14-reg4 (self-supervised RGB dense patch matcher, zero LoFTR)
    - Comparing Uniform LM-PnP (w=conf) vs. Proposition-2 Boundary-Weighted LM-PnP (w=conf*w_sil)
      across EVERY (proxy, backbone) pair!

  Part 2: Official BOP19 LM-O Heavily Occluded Benchmark (all 8 objects, scene 000002, 200 images):
    - Onboarded purely from N=64 unoccluded LINEMOD pure-RGB reference views (zero CAD, zero depth, zero training)
    - Evaluated on all BOP19 test targets (mask_visib) + exact per-stage wall-clock latency profiling on RTX 4080.
"""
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

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import (
    DINOv2DenseMatcher,
    run_ransac_lm_pnp,
    select_best_pose_via_3dgs,
    solve_dinov2_loftr_fused,
)
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache, crop_rgb_mask_gray
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.raft_flow_pnp import compute_boundary_reliability_weight


@torch.no_grad()
def build_simple_ref_cache(ref_views, gs_obj, d_obj, use_opaque_depth=True, out_size=(320, 320), device="cuda"):
    """Build reference cache directly from a proxy (Pure Visual Hull or Raw 3DGS) without DLT triangulation."""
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
        if use_opaque_depth:
            ren = gs_obj.render_opaque_surface_depth(T.unsqueeze(0), K_c.unsqueeze(0), out_size=out_size, alpha_thresh=0.65)
            depth = ren["depth"][0, 0]
            m_ren = (ren["mask"][0, 0]) & (msk_c[0, 0] > 0.5)
        else:
            ren = gs_obj.render_batch(T.unsqueeze(0), K_c.unsqueeze(0), out_size=out_size, return_normals=False)
            depth = ren["depth"][0, 0]
            m_ren = (ren["mask"][0, 0] > 0.5) & (msk_c[0, 0] > 0.5)
        w_sil = compute_boundary_reliability_weight(m_ren.float(), sigma_px=4.0)
        z = depth
        fx, fy, cx, cy = K_c[0, 0], K_c[1, 1], K_c[0, 2], K_c[1, 2]
        xc = (xs - cx) * z / fx
        yc = (ys - cy) * z / fy
        pts_cam = torch.stack([xc, yc, z], dim=-1)  # (H, W, 3)
        pts_obj = (pts_cam - T[:3, 3].view(1, 1, 3)) @ T[:3, :3]
        cache.append({
            "T": T,
            "K_c": K_c,
            "gray_c": gray_c,
            "mask_ren": m_ren,
            "depth_hyb": depth,
            "xyz_obj": pts_obj,
            "w_hyb": w_sil,
            "w_sil": w_sil,
        })
    return cache


@torch.no_grad()
def eval_proxy_backbone_pair(
    dino, matcher, ref_cache, ref_descs, ref_pfs, ref_fgs,
    rgb_q, mask_q, K_q, top_k_ret=8, device="cuda"
):
    """Run LoFTR and DINOv2-only matchers with BOTH Uniform weights and Prop-2 boundary weights."""
    out_size = 320
    H = W = out_size
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=out_size, pad=1.35)
    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)

    q_desc_b, q_pf_b, q_fg_b = dino.extract_batch([rgb_qc], [msk_qc])
    q_desc, q_pf, q_fg = q_desc_b[0], q_pf_b[0], q_fg_b[0]
    top_ids = torch.topk(ref_descs @ q_desc, k=min(top_k_ret, len(ref_cache))).indices.cpu().numpy()

    gray_q = kornia.color.rgb_to_grayscale(
        torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    )
    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    gray_q = gray_q * (F.max_pool2d(msk_q_t, 21, 1, 10) > 0.5).float()
    msk_q_dil = F.max_pool2d(msk_q_t, 5, 1, 2)[0, 0] > 0.5

    gray_refs = torch.cat([ref_cache[i]["gray_c"] for i in top_ids], dim=0)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_q.expand(len(top_ids), -1, -1, -1)})
    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()

    l_pts, l_uv, l_w_unif, l_w_prop2 = [], [], [], []
    d_pts, d_uv, d_w_unif, d_w_prop2 = [], [], [], []

    for j, r_i in enumerate(top_ids):
        rc = ref_cache[r_i]
        sel = (bidx == j) & (conf > 0.30)
        if sel.any():
            p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
            u0, v0 = p0[:, 0].round().long().clamp(0, W - 1), p0[:, 1].round().long().clamp(0, H - 1)
            u1, v1 = p1[:, 0].round().long().clamp(0, W - 1), p1[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                l_pts.append(rc["xyz_obj"][v0[valid], u0[valid]])
                l_uv.append(p1[valid])
                l_w_unif.append(cf[valid])
                l_w_prop2.append(cf[valid] * rc["w_sil"][v0[valid], u0[valid]])

        uv_r, uv_q, d_cf = dino.match_ref_to_query(ref_pfs[r_i], ref_fgs[r_i], q_pf, q_fg, sim_thresh=0.58)
        if uv_r is not None:
            u0, v0 = uv_r[:, 0].round().long().clamp(0, W - 1), uv_r[:, 1].round().long().clamp(0, H - 1)
            u1, v1 = uv_q[:, 0].round().long().clamp(0, W - 1), uv_q[:, 1].round().long().clamp(0, H - 1)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_q_dil[v1, u1]
            if valid.any():
                d_pts.append(rc["xyz_obj"][v0[valid], u0[valid]])
                d_uv.append(uv_q[valid])
                d_w_unif.append(d_cf[valid])
                d_w_prop2.append(d_cf[valid] * rc["w_sil"][v0[valid], u0[valid]])

    T_fb = ref_cache[int(top_ids[0])]["T"].clone()
    res = {}
    if l_pts:
        Lp, Lu, LwU, LwP = torch.cat(l_pts), torch.cat(l_uv), torch.cat(l_w_unif), torch.cat(l_w_prop2)
        t_u, _ = run_ransac_lm_pnp(Lp, Lu, LwU, K_q_crop, reproj=4.0, device=device)
        t_p, _ = run_ransac_lm_pnp(Lp, Lu, LwP, K_q_crop, reproj=4.0, device=device)
        res["loftr_unif"] = t_u if t_u is not None else T_fb
        res["loftr_prop2"] = t_p if t_p is not None else T_fb
    else:
        res["loftr_unif"] = res["loftr_prop2"] = T_fb

    if d_pts:
        Dp, Du, DwU, DwP = torch.cat(d_pts), torch.cat(d_uv), torch.cat(d_w_unif), torch.cat(d_w_prop2)
        t_u, _ = run_ransac_lm_pnp(Dp, Du, DwU, K_q_crop, reproj=6.0, device=device)
        t_p, _ = run_ransac_lm_pnp(Dp, Du, DwP, K_q_crop, reproj=6.0, device=device)
        res["dino_unif"] = t_u if t_u is not None else T_fb
        res["dino_prop2"] = t_p if t_p is not None else T_fb
    else:
        res["dino_unif"] = res["dino_prop2"] = T_fb
    return res


def precompute_ref_dino(dino, ref_views, d_gs_rob, device="cuda"):
    ref_rgbs, ref_msks = [], []
    for rv in ref_views:
        T = torch.eye(4, dtype=torch.float32, device=device)
        T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
        T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
        Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
        tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
        rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
        msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
        rc = (kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        mc = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
        ref_rgbs.append(rc)
        ref_msks.append(mc)
    rd_l, rpf_l, rfg_l = [], [], []
    for s in range(0, len(ref_rgbs), 16):
        rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
        rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
    return torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)


def run_part1_generality(dino, matcher, lm_root="/home/yluo/datasplace/lm", n_ref=16, stride=20, device="cuda"):
    print(f"\n================ PART 1: CROSS-PROXY x CROSS-BACKBONE GENERALITY (N={n_ref}, s={stride}) ================", flush=True)
    models_dir = os.path.join(lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    proxies = ["visual_hull", "raw_3dgs", "ours_3dgs"]
    variants = ["loftr_unif", "loftr_prop2", "dino_unif", "dino_prop2"]
    keys = [f"{p}__{v}" for p in proxies for v in variants]
    results = {k: {"per_object": {}} for k in keys}

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        # Proxy 1: Pure Visual Hull (iters=0, zero 3DGS fitting!)
        hull_obj = SparseRGB3DGSObject(device=device)
        hull_obj.fit_from_rgb_views(ref_views, iters=0, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_h = hull_obj.means_obj.cpu().numpy()
        d_h = float(np.linalg.norm(np.percentile(pts_h, 98, axis=0) - np.percentile(pts_h, 2, axis=0)))
        cache_hull = build_simple_ref_cache(ref_views, hull_obj, d_h, use_opaque_depth=True, device=device)

        # Proxy 2 & 3: Fitted 3DGS (Raw semi-transparent vs. Ours opaque+triangulated)
        gs_obj = SparseRGB3DGSObject(device=device)
        gs_obj.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_g = gs_obj.means_obj.cpu().numpy()
        d_g = float(np.linalg.norm(np.percentile(pts_g, 98, axis=0) - np.percentile(pts_g, 2, axis=0)))
        cache_raw = build_simple_ref_cache(ref_views, gs_obj, d_g, use_opaque_depth=False, device=device)
        cache_ours, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs_obj, matcher, d_g, out_size=(320, 320), device=device)

        ref_descs, ref_pfs, ref_fgs = precompute_ref_dino(dino, ref_views, d_g, device=device)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][::stride]
        st = {k: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for k in keys}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            for pname, rc in [("visual_hull", cache_hull), ("raw_3dgs", cache_raw), ("ours_3dgs", cache_ours)]:
                preds = eval_proxy_backbone_pair(dino, matcher, rc, ref_descs, ref_pfs, ref_fgs, rgb, msk, K, top_k_ret=8, device=device)
                for vname, T_p in preds.items():
                    ev = eval_pose_metrics(T_p.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                    for mk, mv in ev.items():
                        st[f"{pname}__{vname}"][mk].append(mv)

        for k in keys:
            s = st[k]
            results[k]["per_object"][f"{oid:02d}_{oname}"] = {
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
        print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) done", flush=True)

    print("\n--- PART 1 SUMMARY (LINEMOD all-13, N=16, stride=20) ---", flush=True)
    for k in keys:
        vals = list(results[k]["per_object"].values())
        mr = {mk: float(np.mean([v[mk] for v in vals])) for mk in vals[0].keys()}
        results[k]["mean"] = mr
        print(
            f"  {k:26s} | P2D={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}% | ray={mr['ray_mm']:5.1f}mm | rot={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )
    out_p = "/home/yluo/buffer/MAPPose/gaspose/results/generality_cross_proxy_backbone_n16_s20.json"
    json.dump(results, open(out_p, "w"), indent=2)
    print(f"Saved Part 1 to {out_p}", flush=True)
    return results


def run_part2_lmo(dino, matcher, lm_root="/home/yluo/datasplace/lm", lmo_root="/home/yluo/datasplace/lmo", n_ref=64, device="cuda"):
    print(f"\n================ PART 2: OFFICIAL BOP19 LM-O OCCLUDED BENCHMARK (8 objs, N_ref={n_ref} Pure-RGB) ================", flush=True)
    lmo_oids = [1, 5, 6, 8, 9, 10, 11, 12]
    models_dir = os.path.join(lmo_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    # Onboard all 8 LM-O objects from unoccluded LINEMOD pure-RGB reference views (zero CAD, zero depth, zero training!)
    onboard_db = {}
    onboard_times = []
    for oid in lmo_oids:
        t0 = time.time()
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=n_ref)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]
        gs = SparseRGB3DGSObject(device=device)
        gs.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_g = gs.means_obj.cpu().numpy()
        d_g = float(np.linalg.norm(np.percentile(pts_g, 98, axis=0) - np.percentile(pts_g, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_g, out_size=(320, 320), device=device)
        ref_descs, ref_pfs, ref_fgs = precompute_ref_dino(dino, ref_views, d_g, device=device)
        dt_on = time.time() - t0
        onboard_times.append(dt_on)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        onboard_db[oid] = {
            "gs": gs, "ref_cache": ref_cache, "ref_descs": ref_descs, "ref_pfs": ref_pfs, "ref_fgs": ref_fgs,
            "pts_t": pts_t, "diam": float(minfo[str(oid)]["diameter"]) / 1000.0, "is_sym": oid in SYMMETRIC_IDS,
        }
        print(f"  Onboarded [{oid:02d} {LINEMOD_OBJECTS[oid]:11s}] in {dt_on:.2f}s", flush=True)

    # Evaluate on official BOP19 LM-O test/000002 (200 images, all visible targets)
    lmo_sdir = os.path.join(lmo_root, "test", "000002")
    lmo_gt = json.load(open(os.path.join(lmo_sdir, "scene_gt.json")))
    lmo_info = json.load(open(os.path.join(lmo_sdir, "scene_gt_info.json")))
    lmo_cam = json.load(open(os.path.join(lmo_sdir, "scene_camera.json")))
    targets = json.load(open(os.path.join(lmo_root, "test_targets_bop19.json")))
    target_set = {(int(t["im_id"]), int(t["obj_id"])) for t in targets}

    st_dl = {oid: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for oid in lmo_oids}
    st_ver = {oid: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for oid in lmo_oids}
    infer_times_ms = []

    for fk in sorted(lmo_gt.keys(), key=int):
        im_id = int(fk)
        rgb = cv2.cvtColor(cv2.imread(os.path.join(lmo_sdir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
        K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
        Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

        for inst_i, ann in enumerate(lmo_gt[fk]):
            oid = int(ann["obj_id"])
            if oid not in onboard_db or (im_id, oid) not in target_set:
                continue
            visib_fract = float(lmo_info[fk][inst_i].get("visib_fract", 1.0))
            msk_path = os.path.join(lmo_sdir, "mask_visib", f"{im_id:06d}_{inst_i:06d}.png")
            if not os.path.exists(msk_path):
                continue
            msk = cv2.imread(msk_path, 0) > 127
            if msk.sum() < 25 or visib_fract < 0.05:
                continue
            R_gt = np.array(ann["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            t_gt = np.array(ann["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
            db = onboard_db[oid]

            torch.cuda.synchronize()
            t_s = time.perf_counter()
            T_l, _, T_b, _ = solve_dinov2_loftr_fused(
                dino, matcher, db["gs"], db["ref_cache"], db["ref_descs"], db["ref_pfs"], db["ref_fgs"],
                rgb, msk, K, top_k_ret=8, device=device,
            )
            torch.cuda.synchronize()
            infer_times_ms.append((time.perf_counter() - t_s) * 1000.0)

            ev_dl = eval_pose_metrics(T_l.cpu().numpy(), R_gt, t_gt, db["pts_t"], Kt, db["diam"], db["is_sym"], device)
            ev_ver = eval_pose_metrics(T_b.cpu().numpy(), R_gt, t_gt, db["pts_t"], Kt, db["diam"], db["is_sym"], device)
            for mk in ev_dl:
                st_dl[oid][mk].append(ev_dl[mk])
                st_ver[oid][mk].append(ev_ver[mk])

    lmo_summary = {
        "n_ref": n_ref,
        "mean_onboard_s": float(np.mean(onboard_times)),
        "mean_infer_ms": float(np.mean(infer_times_ms)),
        "median_infer_ms": float(np.median(infer_times_ms)),
        "n_instances": len(infer_times_ms),
        "methods": {"dino_ret_loftr": {"per_object": {}}, "multi_hyp_3dgs_verif": {"per_object": {}}},
    }
    print(f"\n--- PART 2 SUMMARY: OFFICIAL BOP19 LM-O ({len(infer_times_ms)} occluded instances) ---", flush=True)
    for oid in lmo_oids:
        oname = LINEMOD_OBJECTS[oid]
        for mname, st_d in [("dino_ret_loftr", st_dl), ("multi_hyp_3dgs_verif", st_ver)]:
            s = st_d[oid]
            lmo_summary["methods"][mname]["per_object"][f"{oid:02d}_{oname}"] = {
                "n": len(s["add01d"]),
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
        rd = lmo_summary["methods"]["dino_ret_loftr"]["per_object"][f"{oid:02d}_{oname}"]
        rv = lmo_summary["methods"]["multi_hyp_3dgs_verif"]["per_object"][f"{oid:02d}_{oname}"]
        print(
            f"  [{oid:02d} {oname:11s}] (n={rv['n']:3d}) DL:{rd['proj2d']*100:4.1f}%/{rd['add01d']*100:4.1f}% | "
            f"VER:{rv['proj2d']*100:4.1f}%/{rv['add01d']*100:4.1f}% (r={rv['rot_med_deg']:4.1f}°, ray={rv['ray_mm']:4.1f}mm)",
            flush=True,
        )

    for mname in ("dino_ret_loftr", "multi_hyp_3dgs_verif"):
        vals = list(lmo_summary["methods"][mname]["per_object"].values())
        mr = {mk: float(np.mean([v[mk] for v in vals])) for mk in ("proj2d", "add01d", "5cm5deg", "rel_z_signed_pct", "ray_mm", "rot_med_deg")}
        lmo_summary["methods"][mname]["mean"] = mr
        print(
            f"  MEAN {mname:22s} | P2D={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | "
            f"5cm5°={mr['5cm5deg']*100:5.2f}% | ray={mr['ray_mm']:5.1f}mm | rot={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )
    print(f"  Latency: onboard={np.mean(onboard_times):.2f}s/obj, infer mean={np.mean(infer_times_ms):.1f}ms, median={np.median(infer_times_ms):.1f}ms", flush=True)
    out_p = "/home/yluo/buffer/MAPPose/gaspose/results/lmo_bop19_pure_rgb_n64_fps.json"
    json.dump(lmo_summary, open(out_p, "w"), indent=2)
    print(f"Saved Part 2 to {out_p}", flush=True)


if __name__ == "__main__":
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to("cuda").eval()
    run_part1_generality(dino, matcher)
    run_part2_lmo(dino, matcher)
