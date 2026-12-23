"""
2-minute test on the 3 LINEMOD bottlenecks (01 ape, 09 duck, 12 holepuncher) under
official YOLOv5 + MobileSAMV2 (N=64, stride=10, ZERO training):
  Testing High-Res Zoomed LoFTR (480x480, lamb=1.20, pad=1.18 -> 4.4x more LoFTR coarse tokens!)
  + Top-3 Neighbor Triangulation + Multi-Scale (320 + 480) Verified PnP!
"""
import json
import os
import sys
import time
import types

import cv2
import kornia
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, run_ransac_lm_pnp
from gaspose.rgb_only.eval_loftr_3dgs_n64 import (
    build_hybrid_tri_3dgs_ref_cache,
    crop_rgb_mask_gray,
    triangulate_two_views,
)
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import (
    load_yolo_boxes_for_obj,
    select_best_pose_via_3dgs_v2,
    solve_route,
)
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.raft_flow_pnp import compute_boundary_reliability_weight


@torch.no_grad()
def build_hires_multi_tri_cache(ref_views, gs_obj, matcher, d_obj, out_size=(480, 480), lamb=1.22, n_nbrs=3, device="cuda"):
    """Build 480x480 zoomed reference cache with Top-3 neighbor triangulation (3x denser exact 3D points!)."""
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
        tf, K_c = megapose_crop_tf(T.unsqueeze(0), Kt, d_obj, out_size=out_size, lamb=lamb)
        K_c = K_c[0]
        rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
        msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
        rgb_c = kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=out_size, mode="bilinear", align_corners=False)
        msk_c = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=out_size, mode="nearest", align_corners=False) > 0.5).float()
        msk_dil = F.max_pool2d(msk_c, kernel_size=29, stride=1, padding=14)
        gray_c = kornia.color.rgb_to_grayscale(rgb_c) * (msk_dil > 0.5).float()

        ren = gs_obj.render_opaque_surface_depth(T.unsqueeze(0), K_c.unsqueeze(0), out_size=out_size, alpha_thresh=0.65)
        depth = ren["depth"][0, 0]
        m_ren = (ren["mask"][0, 0]) & (msk_c[0, 0] > 0.5)
        w_sil = compute_boundary_reliability_weight(m_ren.float(), sigma_px=5.5)

        R_inv = T[:3, :3].T
        v_dir = -R_inv @ (T[:3, 3] / (T[:3, 3].norm() + 1e-8))
        P_proj = (K_c @ T[:3, :4]).cpu().numpy()
        cache.append({
            "T": T, "K_c": K_c, "P_proj": P_proj, "gray_c": gray_c,
            "mask_ren": m_ren, "depth_gs": depth, "w_sil": w_sil, "view_dir": v_dir,
        })

    # Top-3 neighbor triangulation
    N = len(cache)
    vdirs = torch.stack([c["view_dir"] for c in cache], dim=0)
    sim = vdirs @ vdirs.T
    sim.fill_diagonal_(-2.0)

    pair_i, pair_j = [], []
    for i in range(N):
        dots = sim[i].cpu().numpy()
        cand = np.where((dots >= 0.76) & (dots <= 0.965))[0]
        if len(cand) > 0:
            order = cand[np.argsort(dots[cand])[::-1][:n_nbrs]]
        else:
            order = np.argsort(dots)[::-1][:n_nbrs]
        for j in order:
            pair_i.append(i); pair_j.append(int(j))

    depth_ratios = []
    tri_sum = [torch.zeros((H, W), dtype=torch.float32, device=device) for _ in range(N)]
    tri_cnt = [torch.zeros((H, W), dtype=torch.float32, device=device) for _ in range(N)]

    chunk = 8
    for s in range(0, len(pair_i), chunk):
        e = min(s + chunk, len(pair_i))
        g0 = torch.cat([cache[pair_i[k]]["gray_c"] for k in range(s, e)], dim=0)
        g1 = torch.cat([cache[pair_j[k]]["gray_c"] for k in range(s, e)], dim=0)
        with torch.amp.autocast("cuda", enabled=True):
            out = matcher({"image0": g0, "image1": g1})
        kp0 = out["keypoints0"].float().cpu().numpy()
        kp1 = out["keypoints1"].float().cpu().numpy()
        conf = out["confidence"].float().cpu().numpy()
        bidx = out["batch_indexes"].long().cpu().numpy()

        for loc_k in range(e - s):
            i, j = pair_i[s + loc_k], pair_j[s + loc_k]
            sel = (bidx == loc_k) & (conf > 0.45)
            if sel.sum() < 6:
                continue
            p0, p1 = kp0[sel], kp1[sel]
            X_tri = triangulate_two_views(cache[i]["P_proj"], cache[j]["P_proj"], p0, p1)
            Ti, Tj = cache[i]["T"].cpu().numpy(), cache[j]["T"].cpu().numpy()
            Ki, Kj = cache[i]["K_c"].cpu().numpy(), cache[j]["K_c"].cpu().numpy()
            Pc_i = X_tri @ Ti[:3, :3].T + Ti[:3, 3]
            Pc_j = X_tri @ Tj[:3, :3].T + Tj[:3, 3]
            zi, zj = Pc_i[:, 2], Pc_j[:, 2]
            ok_z = (zi > 0.15) & (zj > 0.15)
            uv_i = (Pc_i[:, :2] / np.maximum(zi[:, None], 1e-4)) * np.array([[Ki[0, 0], Ki[1, 1]]]) + np.array([[Ki[0, 2], Ki[1, 2]]])
            uv_j = (Pc_j[:, :2] / np.maximum(zj[:, None], 1e-4)) * np.array([[Kj[0, 0], Kj[1, 1]]]) + np.array([[Kj[0, 2], Kj[1, 2]]])
            err_i = np.linalg.norm(uv_i - p0, axis=-1)
            err_j = np.linalg.norm(uv_j - p1, axis=-1)
            u0 = np.clip(np.round(p0[:, 0]).astype(int), 0, W - 1)
            v0 = np.clip(np.round(p0[:, 1]).astype(int), 0, H - 1)
            m_i = cache[i]["mask_ren"].cpu().numpy()[v0, u0]
            z_gs_i = cache[i]["depth_gs"].cpu().numpy()[v0, u0]
            w_i = cache[i]["w_sil"].cpu().numpy()[v0, u0]
            ok = ok_z & m_i & (z_gs_i > 0.05) & (err_i < 2.0) & (err_j < 2.0) & (np.abs(zi - z_gs_i) < 0.04)
            if ok.sum() < 4:
                continue
            ok_int = ok & (w_i > 0.5)
            if ok_int.sum() >= 3:
                depth_ratios.append(zi[ok_int] / z_gs_i[ok_int])
            for uu, vv, zz in zip(u0[ok], v0[ok], zi[ok]):
                tri_sum[i][max(0, vv - 1) : min(H, vv + 2), max(0, uu - 1) : min(W, uu + 2)] += float(zz)
                tri_cnt[i][max(0, vv - 1) : min(H, vv + 2), max(0, uu - 1) : min(W, uu + 2)] += 1.0

    z_scale = float(np.clip(np.median(np.concatenate(depth_ratios)), 0.95, 1.05)) if depth_ratios else 1.0
    for i, c in enumerate(cache):
        z_deb = c["depth_gs"] * z_scale
        has_tri = tri_cnt[i] > 0.5
        td = torch.where(has_tri, tri_sum[i] / tri_cnt[i].clamp(min=1.0), torch.zeros_like(z_deb))
        z_hyb = torch.where(has_tri, td, z_deb)
        w_hyb = torch.where(has_tri, torch.clamp(c["w_sil"] * 1.30, max=1.0), c["w_sil"])
        Kc, T = c["K_c"], c["T"]
        xc = (xs - Kc[0, 2]) * z_hyb / Kc[0, 0]
        yc = (ys - Kc[1, 2]) * z_hyb / Kc[1, 1]
        P_cam = torch.stack([xc, yc, z_hyb], dim=-1)
        c["xyz_obj"] = (P_cam - T[:3, 3].view(1, 1, 3)) @ T[:3, :3]
        c["depth_hyb"] = z_hyb
        c["w_hyb"] = w_hyb
    return cache, z_scale


@torch.no_grad()
def solve_hires_zoomed_pnp(
    matcher, cache_hr, gs_obj, T_init, rgb_q, mask_q, K_q, d_obj, top_k=8, out_size=480, lamb=1.22, device="cuda"
):
    """High-res 480x480 zoomed re-centered LoFTR PnP around T_init (4.4x more coarse tokens on tiny objects!)."""
    H = W = out_size
    Kt = torch.as_tensor(K_q, dtype=torch.float32, device=device)
    v_q = -T_init[:3, :3].T @ (T_init[:3, 3] / (T_init[:3, 3].norm() + 1e-8))
    dots = [float(torch.dot(v_q, rc["view_dir"]).item()) for rc in cache_hr]
    top_ids = np.argsort(dots)[::-1][:top_k]

    tf, K_c = megapose_crop_tf(T_init.unsqueeze(0), Kt, d_obj, out_size=(H, W), lamb=lamb)
    K_q_crop = K_c[0]
    rgb_t = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
    msk_t = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=device)[None, None]
    rgb_c = kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(H, W), mode="bilinear", align_corners=False)
    msk_c = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(H, W), mode="nearest", align_corners=False) > 0.5).float()
    msk_bg = F.max_pool2d(msk_c, kernel_size=29, stride=1, padding=14)
    msk_dil = F.max_pool2d(msk_c, kernel_size=9, stride=1, padding=4)[0, 0] > 0.5
    gray_q = kornia.color.rgb_to_grayscale(rgb_c) * (msk_bg > 0.5).float()

    gray_refs = torch.cat([cache_hr[i]["gray_c"] for i in top_ids], dim=0)
    gray_qs = gray_q.expand(len(top_ids), -1, -1, -1)
    with torch.amp.autocast("cuda", enabled=True):
        out = matcher({"image0": gray_refs, "image1": gray_qs})
    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()

    pts_l, uv_l, w_l = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = cache_hr[r_i]
        sel = (bidx == j) & (conf > 0.30)
        if not sel.any():
            continue
        p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
        u0 = p0[:, 0].round().long().clamp(0, W - 1)
        v0 = p0[:, 1].round().long().clamp(0, H - 1)
        u1 = p1[:, 0].round().long().clamp(0, W - 1)
        v1 = p1[:, 1].round().long().clamp(0, H - 1)
        valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_dil[v1, u1]
        if valid.any():
            pts_l.append(rc["xyz_obj"][v0[valid], u0[valid]])
            uv_l.append(p1[valid])
            w_l.append(cf[valid] * rc["w_hyb"][v0[valid], u0[valid]])

    if not pts_l:
        return T_init, 0
    T_hr, n_inl = run_ransac_lm_pnp(torch.cat(pts_l), torch.cat(uv_l), torch.cat(w_l), K_q_crop, reproj=4.0, device=device)
    if T_hr is None or n_inl < 15:
        return T_init, n_inl
    # Verify T_hr vs T_init via 3DGS
    rgb_qc_np = (rgb_c[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    msk_qc_np = msk_c[0, 0].cpu().numpy() > 0.5
    # Scale K_q_crop from 480 -> 320 for select_best_pose_via_3dgs_v2 (which halves to 160!)
    K_320 = K_q_crop.clone()
    K_320[0, :] *= (320.0 / float(W))
    K_320[1, :] *= (320.0 / float(H))
    rgb_320 = cv2.resize(rgb_qc_np, (320, 320), interpolation=cv2.INTER_LINEAR)
    msk_320 = cv2.resize(msk_qc_np.astype(np.uint8), (320, 320), interpolation=cv2.INTER_NEAREST) > 0
    T_ver = select_best_pose_via_3dgs_v2(gs_obj, [T_init, T_hr], rgb_320, msk_320, K_320, iou_w=0.25, device=device)
    return T_hr, T_ver, n_inl


def main():
    device = torch.device("cuda")
    lm_root = "/home/yluo/datasplace/lm"
    yolo_root = "/tmp/lm_yolo_detection/yolo_detection/val"
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)
    minfo = json.load(open(f"{lm_root}/models_eval/models_info.json"))

    print("=== 480x480 ZOOMED LoFTR + TOP-3 TRIANGULATION DIAGNOSTIC (N=64, YOLOv5+MobileSAMV2, stride=10) ===", flush=True)
    for oid, oname in [(1, "ape"), (9, "duck"), (12, "holepuncher")]:
        sdir = f"{lm_root}/test/{oid:06d}"
        gt = json.load(open(f"{sdir}/scene_gt.json"))
        cam = json.load(open(f"{sdir}/scene_camera.json"))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], np.float64).reshape(3) / 1000.0 for fk in fks]
        yolo_boxes = load_yolo_boxes_for_obj(yolo_root, oid)

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=64)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{int(fks[i]):06d}.png"), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(f"{sdir}/mask_visib/{int(fks[i]):06d}_000000.png", 0) > 127,
                "R": R_all[i], "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=600, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        cache_hr, z_sc_hr = build_hires_multi_tri_cache(ref_views, gs, loftr, d_gs_rob, out_size=(480, 480), lamb=1.22, n_nbrs=3, device=device)

        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            T = torch.eye(4, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), device=device)[None, None]
            ref_rgbs.append((kornia.geometry.transform.warp_perspective(rgb_t, tf, (320, 320), "bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
            ref_msks.append(kornia.geometry.transform.warp_perspective(msk_t, tf, (320, 320), "nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, 64, 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs, ref_pfs, ref_fgs = torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)

        mesh = load_mesh_meters(f"{lm_root}/models_eval", oid)
        verts = np.asarray(mesh.vertices, np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam = float(minfo[str(oid)]["diameter"]) / 1000.0
        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][::10]

        a_base, a_hr, a_ver, inl_l = [], [], [], []
        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(f"{sdir}/rgb/{fid:06d}.png"), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fks[idx]]["cam_K"], np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            _, T_base = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, iou_w=0.25, fg_dil_px=12, device=device)
            res = solve_hires_zoomed_pnp(loftr, cache_hr, gs, T_base, rgb, m_sam, K, d_gs_rob, top_k=8, out_size=480, lamb=1.22, device=device)
            if len(res) == 3:
                T_hr, T_ver, n_inl = res
            else:
                T_hr, T_ver, n_inl = T_base, T_base, res[1]
            inl_l.append(n_inl)
            ev0 = eval_pose_metrics(T_base.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev1 = eval_pose_metrics(T_hr.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            ev2 = eval_pose_metrics(T_ver.cpu().numpy(), R_all[idx], t_all[idx], pts_t, Kt, diam, False, device)
            a_base.append(ev0["add01d"]); a_hr.append(ev1["add01d"]); a_ver.append(ev2["add01d"])
        print(
            f"[{oid:02d} {oname:11s}] z_sc_hr={z_sc_hr:.4f} med_inl_480={np.median(inl_l):5.0f} | "
            f"Base(320)={100*np.mean(a_base):5.2f}% -> +HiRes(480)={100*np.mean(a_hr):5.2f}% | +HiRes+Verif={100*np.mean(a_ver):5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
