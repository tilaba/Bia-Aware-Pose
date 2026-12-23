#!/usr/bin/env python3
"""
Reference-robustness control (FPS vs predefined Fibonacci-lattice reference selection; GT vs SAM-predicted reference masks).
Query masks are GT visible masks; the predicted-mask pipeline (inpainted-BG objective, all gates) is unchanged.

(Previous docstring)
Table V control (Oracle mask, both objectives on the SAME frames): *_sam keys = GT visible mask fed to the unchanged predicted-mask
pipeline (inpainted-BG 6-DoF, alpha_w=0.05, all gates); final_gt = GT mask with the masked-alpha objective (as in Table V oracle row).
Test set = all non-reference frames (YOLO labels not needed).

(Original docstring)
UNIFIED FULL-LINEMOD EVALUATION (ALL 13 OBJECTS, FULL TEST SPLIT stride=1, N=64, 100% ZERO-TRAINING RGB):
Single unified pass producing 100% consistent numbers across Table I, Table II, Table IV, Table V (top), Table VI,
plus zero-overhead gate sensitivity (inl_gate in {80, 120, 160}):
  - pnp_sam            : YOLOv5 + MobileSAMV2 -> PnP+VER (no Stage-3)
  - naive_masked_sam   : + Naive Masked 6-DoF (no inpainting, no guard)
  - inpaint_noguard_sam: + Inpainted-BG 6-DoF (no luma/IoU safety guard)
  - final_sam          : + Inpainted-BG 6-DoF + Full Gate (Ours, dark_luma=0.35, IoU >= -0.02)
  - gate_80_sam        : Same with inl_gate=80
  - gate_160_sam       : Same with inl_gate=160
  - pnp_gt             : GT Mask -> PnP+VER
  - final_gt           : GT Mask -> Alpha-Exact 3DGS + Gated 6-DoF (Ours)
"""
import argparse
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

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_final_alpha_inpaint_lm import (
    compute_alpha_mask_iou,
    solve_pnp_with_inliers,
)
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_alpha_rgb_6dof_refine import (
    fit_alpha_exact_3dgs,
    refine_6dof_rgb_alpha,
)
from gaspose.rgb_only.test_inpaint_unmasked_6dof import refine_6dof_inpaint_unmasked


def select_fib_ref_indices(R_list, t_list, n_ref=64):
    """Predefined upper-hemisphere Fibonacci lattice (object-independent) + one-to-one nearest-angle frame matching."""
    dirs = np.stack([(-(R.T @ t.reshape(3))) / (np.linalg.norm(t) + 1e-8) for R, t in zip(R_list, t_list)])
    dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
    z_min = float(np.percentile(dirs[:, 2], 1.0))
    z_min = max(0.0, min(z_min, 0.5))
    ga = np.pi * (3.0 - np.sqrt(5.0))
    i = np.arange(n_ref)
    z = z_min + (1.0 - z_min) * (i + 0.5) / n_ref
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    u = np.stack([r * np.cos(ga * i), r * np.sin(ga * i), z], axis=1)
    sim = u @ dirs.T
    chosen, used, angs = [], set(), []
    order = np.argsort(-sim.max(axis=1))
    assign = {}
    for m in order:
        for j in np.argsort(-sim[m]):
            if int(j) not in used:
                used.add(int(j)); assign[int(m)] = int(j); break
    for m in range(n_ref):
        chosen.append(assign[m]); angs.append(float(np.degrees(np.arccos(np.clip(sim[m, assign[m]], -1, 1)))))
    sel = dirs[chosen]
    cover = float(np.degrees(np.arccos(np.clip(np.max(dirs @ sel.T, axis=1), -1, 1)).max()))
    return chosen, {"eps_pool_mean_deg": round(float(np.mean(angs)), 3), "eps_pool_max_deg": round(float(np.max(angs)), 3), "pool_cover_max_deg": round(cover, 3), "z_min": round(z_min, 3)}


def ref_mask_for(sdir, fks, i, args, sam, rng):
    fid = int(fks[i])
    gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
    if args.ref_mask == "gt":
        return gt
    ys, xs = np.where(gt)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    w, h = x1 - x0, y1 - y0
    j = lambda: rng.normal(0.0, args.box_jitter)
    box = np.array([x0 + j() * w, y0 + j() * h, x1 + j() * w, y1 + j() * h], dtype=np.float32)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
    m = sam.segment_from_box(rgb, box)
    return m if int(m.sum()) >= 50 else gt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--gs_iters", type=int, default=1600)
    parser.add_argument("--inl_gate", type=int, default=120)
    parser.add_argument("--small_diam_m", type=float, default=0.135)
    parser.add_argument("--dark_luma", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ref_select", type=str, default="fps", choices=["fps", "fib"])
    parser.add_argument("--ref_mask", type=str, default="gt", choices=["gt", "sam"])
    parser.add_argument("--box_jitter", type=float, default=0.03)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device) if args.ref_mask == "sam" else None
    rng = np.random.default_rng(args.seed)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_refrobust_{args.ref_select}_{args.ref_mask}ref_n{args.n_ref}_s{args.frame_stride}.json"

    keys = (
        "pnp_sam",
        "inpaint_noguard_sam",
        "final_sam",
    )
    summary = {
        "n_ref": args.n_ref,
        "frame_stride": args.frame_stride,
        "gs_iters": args.gs_iters,
        "inl_gate": args.inl_gate,
        "dark_luma": args.dark_luma,
        "small_diam_m": args.small_diam_m,
        "results": {k: {} for k in keys},
        "onboard_s": [],
        "infer_ms": [],
    }
    if os.path.exists(out_json):
        try:
            prev = json.load(open(out_json))
            if prev.get("frame_stride") == args.frame_stride and prev.get("n_ref") == args.n_ref:
                summary = prev
                print(f"[Resume] Loaded {len(summary['results']['final_sam'])} completed objects from {out_json}", flush=True)
        except Exception:
            pass

    t_all = time.time()
    print(f"\n=== UNIFIED FULL-LINEMOD (N={args.n_ref}, stride={args.frame_stride}, dark_luma={args.dark_luma}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        if oname in summary["results"]["final_sam"]:
            print(f"  [{oid:02d} {oname:11s}] already done, skipping.", flush=True)
            continue

        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        if args.ref_select == "fps":
            ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
            sel_stats = {}
        else:
            ref_idxs, sel_stats = select_fib_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        summary.setdefault("ref_select_stats", {})[oname] = sel_stats
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": ref_mask_for(sdir, fks, i, args, sam, rng),
                "R": R_all[i], "t": t_all_v[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        torch.cuda.synchronize(); t0 = time.time()
        gs = fit_alpha_exact_3dgs(ref_views, iters=args.gs_iters, crop_size=224, device="cuda")
        torch.cuda.synchronize(); t_gs = time.time() - t0

        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        t1 = time.time()
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        torch.cuda.synchronize(); t_tri = time.time() - t1

        t2 = time.time()
        ref_rgbs, ref_msks = [], []
        for rv in ref_views:
            T = torch.eye(4, dtype=torch.float32, device=device)
            T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
            T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
            Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
            tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_gs_rob, out_size=(320, 320), lamb=1.4)
            rgb_t = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
            msk_t = torch.as_tensor(rv["mask"].astype(np.float32), dtype=torch.float32, device=device)[None, None]
            ref_rgbs.append((kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=(320, 320), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8))
            ref_msks.append(kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=(320, 320), mode="nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs, ref_pfs, ref_fgs = torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)
        torch.cuda.synchronize(); t_dino = time.time() - t2
        summary["onboard_s"].append({"obj": oname, "gs": round(t_gs, 2), "tri": round(t_tri, 2), "dino": round(t_dino, 2), "tot": round(t_gs + t_tri + t_dino, 2)})

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        # Full test split (all non-reference frames that have YOLOv5 detections)
        test_idxs = [i for i in range(len(fks)) if (i not in ref_set)][:: args.frame_stride]
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": []} for k in keys}
        t_sam_ms, t_pnp_ms, t_ref_ms, n_trig = [], [], [], 0
        t_obj = time.time()

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            torch.cuda.synchronize(); ts0 = time.time()
            m_sam = msk_gt
            torch.cuda.synchronize(); t_sam_ms.append((time.time() - ts0) * 1000.0)

            # 1) YOLOv5 + MobileSAMV2 branch
            if int(m_sam.sum()) >= 50:
                tp0 = time.time()
                T_pnp_s, n_inl_s = solve_pnp_with_inliers(dino, loftr, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, device=device)
                torch.cuda.synchronize(); t_pnp_ms.append((time.time() - tp0) * 1000.0)

                is_small_obj = (d_gs_rob < args.small_diam_m)
                fg_luma = float(rgb[m_sam].mean()) / 255.0
                luma_ok = (fg_luma >= args.dark_luma) or (n_inl_s < 45)

                trig_120_base = (n_inl_s < args.inl_gate) or is_small_obj
                trig_160_base = (n_inl_s < 160) or is_small_obj
                trig_80_base = (n_inl_s < 80) or is_small_obj

                T_masked_s = T_pnp_s
                T_inp_s = T_pnp_s
                T_fin_s = T_pnp_s
                T_g80_s = T_pnp_s
                T_g160_s = T_pnp_s

                if trig_160_base:
                    tr0 = time.time()
                    T_cand = refine_6dof_inpaint_unmasked(gs, T_pnp_s, rgb, m_sam, K, alpha_w=0.05, n_steps=55, size=192)
                    iou0 = compute_alpha_mask_iou(gs, T_pnp_s, rgb, m_sam, K, size=160)
                    iou1 = compute_alpha_mask_iou(gs, T_cand, rgb, m_sam, K, size=160)
                    torch.cuda.synchronize()
                    t_ref_this = (time.time() - tr0) * 1000.0
                    T_gated = T_cand if (luma_ok and (iou1 >= iou0 - 0.02)) else T_pnp_s

                    if trig_120_base:
                        T_inp_s = T_cand
                        if luma_ok:
                            n_trig += 1
                            t_ref_ms.append(t_ref_this)
                            T_fin_s = T_gated
                        else:
                            t_ref_ms.append(0.0)
                    else:
                        t_ref_ms.append(0.0)

                    if trig_80_base:
                        T_g80_s = T_gated
                    T_g160_s = T_gated
                else:
                    t_ref_ms.append(0.0)

                for k, Tc in (
                    ("pnp_sam", T_pnp_s),
                    ("inpaint_noguard_sam", T_inp_s),
                    ("final_sam", T_fin_s),
                ):
                    ev = eval_pose_metrics(Tc.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"]); st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
            else:
                for k in ("pnp_sam", "inpaint_noguard_sam", "final_sam"):
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0)


        for k in keys:
            summary["results"][k][oname] = {
                "n_frames": len(test_idxs),
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
            }
        rt = {
            "obj": oname, "n_frames": len(test_idxs),
            "sam_ms": round(float(np.mean(t_sam_ms)), 1), "pnp_ms": round(float(np.mean(t_pnp_ms)), 1),
            "ref_ms": round(float(np.mean(t_ref_ms)), 1), "tot_ms": round(float(np.mean(t_sam_ms) + np.mean(t_pnp_ms) + np.mean(t_ref_ms)), 1),
            "trig_pct": round(100.0 * n_trig / max(len(test_idxs), 1), 1),
        }
        summary["infer_ms"].append(rt)
        r_s = summary["results"]["final_sam"][oname]
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):4d} fr, {time.time()-t_obj:5.1f}s) | "
            f"SAM: PnP={summary['results']['pnp_sam'][oname]['add01d']:5.2f}% "
            f"Inp={summary['results']['inpaint_noguard_sam'][oname]['add01d']:5.2f}% Final={r_s['add01d']:5.2f}% (P2D={r_s['proj2d']:5.2f}%, Rot={r_s['med_rot']:4.2f}°) | trig={rt['trig_pct']:4.1f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    summary["mean"] = {}
    for k in keys:
        vals = list(summary["results"][k].values())
        summary["mean"][k] = {
            m: round(float(np.mean([v[m] for v in vals])), 2) for m in ("add01d", "proj2d", "5cm5deg", "med_rot")
        }
    summary["onboard_mean_s"] = {k: round(float(np.mean([r[k] for r in summary["onboard_s"]])), 2) for k in ("gs", "tri", "dino", "tot")}
    summary["infer_mean_ms"] = {k: round(float(np.mean([r[k] for r in summary["infer_ms"]])), 1) for k in ("sam_ms", "pnp_ms", "ref_ms", "tot_ms", "trig_pct")}
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== UNIFIED FULL-LINEMOD MEAN ({time.time()-t_all:.1f}s) ===")
    for k in keys:
        print(f"  {k:20s}: {summary['mean'][k]}")
    print("  Onboard(s):", summary["onboard_mean_s"])
    print("  Infer(ms) :", summary["infer_mean_ms"])
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
