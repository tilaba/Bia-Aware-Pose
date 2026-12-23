"""
Final All-13 LINEMOD Evaluation (N=64, stride=10, ZERO training) of our
Inlier-Gated Multi-Scale (320 + 480 Zoomed LoFTR + Top-3 Neighbor Triangulation) Pipeline
under BOTH:
  1. Official OnePose++/GS-Pose YOLOv5 + MobileSAMV2 (zero GT masks)
  2. Ground-Truth Mask
Also records exact per-stage Onboarding & Inference Runtime breakdown (ms / s) on RTX 4080!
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
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj, solve_route
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.test_hires_zoomed_loftr import (
    build_hires_multi_tri_cache,
    solve_hires_zoomed_pnp,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--gs_iters", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_final_multiscale_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {
        "n_ref": args.n_ref, "frame_stride": args.frame_stride, "gs_iters": args.gs_iters,
        "yolov5_sam": {}, "gt_mask": {}, "runtime_onboard_s": [], "runtime_infer_ms": [],
    }
    t_all = time.time()
    print(f"\n=== FINAL ALL-13 LINEMOD: Inlier-Gated Multi-Scale (320+480) (N={args.n_ref}, stride={args.frame_stride}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]
        yolo_boxes = load_yolo_boxes_for_obj(args.yolo_root, oid)

        ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i], "t": t_all_v[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        # Timed Onboarding Breakdown
        torch.cuda.synchronize()
        t_ob0 = time.time()
        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=args.gs_iters, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        torch.cuda.synchronize()
        t_gs = time.time() - t_ob0

        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        t_tri0 = time.time()
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)
        cache_hr, _ = build_hires_multi_tri_cache(ref_views, gs, loftr, d_gs_rob, out_size=(480, 480), lamb=1.22, n_nbrs=3, device=device)
        torch.cuda.synchronize()
        t_tri = time.time() - t_tri0

        t_dino0 = time.time()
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
        torch.cuda.synchronize()
        t_dino = time.time() - t_dino0
        summary["runtime_onboard_s"].append({"obj": oname, "hull_3dgs": round(t_gs, 2), "tri_cache": round(t_tri, 2), "dino_cache": round(t_dino, 2), "total": round(t_gs + t_tri + t_dino, 2)})

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": [], "dz": []} for k in ("sam", "gt")}
        t_sam_ms, t_s1_ms, t_hr_ms, hr_triggers = [], [], [], 0

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            torch.cuda.synchronize()
            ts0 = time.time()
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])
            torch.cuda.synchronize()
            t_sam_ms.append((time.time() - ts0) * 1000.0)

            for k, m_use in (("sam", m_sam), ("gt", msk_gt)):
                if int(m_use.sum()) >= 50:
                    torch.cuda.synchronize()
                    tp0 = time.time()
                    _, T_base = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_use, K, iou_w=0.25, fg_dil_px=12, device=device)
                    torch.cuda.synchronize()
                    t_p1 = (time.time() - tp0) * 1000.0

                    # Always run 480 zoomed PnP + 3DGS verification (clean, uniform multi-scale verification!)
                    th0 = time.time()
                    res = solve_hires_zoomed_pnp(loftr, cache_hr, gs, T_base, rgb, m_use, K, d_gs_rob, top_k=8, out_size=480, lamb=1.22, device=device)
                    T_final = res[1] if len(res) == 3 else T_base
                    torch.cuda.synchronize()
                    t_p2 = (time.time() - th0) * 1000.0

                    if k == "sam":
                        t_s1_ms.append(t_p1); t_hr_ms.append(t_p2)
                    ev = eval_pose_metrics(T_final.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"])
                    st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
                    st[k]["dz"].append((T_final[2, 3].item() - t_all_v[idx][2]) / max(t_all_v[idx][2], 1e-4) * 100.0)
                else:
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0); st[k]["dz"].append(0.0)

        for k, key_out in (("sam", "yolov5_sam"), ("gt", "gt_mask")):
            summary[key_out][oname] = {
                "n_frames": len(test_idxs),
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
                "dz_pct_mean": round(float(np.mean(st[k]["dz"])), 2),
            }
        summary["runtime_infer_ms"].append({
            "obj": oname, "sam_ms": round(float(np.mean(t_sam_ms)), 1),
            "stage12_320_ms": round(float(np.mean(t_s1_ms)), 1),
            "hires_480_ms": round(float(np.mean(t_hr_ms)), 1),
            "total_ms": round(float(np.mean(t_sam_ms) + np.mean(t_s1_ms) + np.mean(t_hr_ms)), 1),
        })
        rs, rg = summary["yolov5_sam"][oname], summary["gt_mask"][oname]
        rt = summary["runtime_infer_ms"][-1]
        print(
            f"  [{oid:02d} {oname:11s}] YOLOv5+SAM: ADD={rs['add01d']:5.2f}% P2D={rs['proj2d']:5.2f}% 5cm5={rs['5cm5deg']:5.2f}% Rot={rs['med_rot']:4.2f}° | "
            f"GT: ADD={rg['add01d']:5.2f}% P2D={rg['proj2d']:5.2f}% | {rt['total_ms']:5.1f}ms/fr",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for key_out in ("yolov5_sam", "gt_mask"):
        vals = list(summary[key_out].values())
        summary[f"{key_out}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
            "dz_pct_mean": round(float(np.mean([v["dz_pct_mean"] for v in vals])), 2),
        }
    summary["runtime_onboard_mean_s"] = {
        k: round(float(np.mean([r[k] for r in summary["runtime_onboard_s"]])), 2)
        for k in ("hull_3dgs", "tri_cache", "dino_cache", "total")
    }
    summary["runtime_infer_mean_ms"] = {
        k: round(float(np.mean([r[k] for r in summary["runtime_infer_ms"]])), 1)
        for k in ("sam_ms", "stage12_320_ms", "hires_480_ms", "total_ms")
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== FINAL ALL-13 MEAN (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  YOLOv5+SAM:", summary["yolov5_sam_mean"])
    print("  GT Mask   :", summary["gt_mask_mean"])
    print("  Onboard(s):", summary["runtime_onboard_mean_s"])
    print("  Infer(ms) :", summary["runtime_infer_mean_ms"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
