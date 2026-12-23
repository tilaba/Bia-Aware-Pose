"""
LINEMOD all-13 evaluation (N=64, stride=10, zero training, zero GT masks) comparing:
  1. Official OnePose++/GS-Pose YOLOv5 2D box ONLY (no SAM)
  2. Official OnePose++/GS-Pose YOLOv5 2D box -> MobileSAMV2 (EfficientViT-L2) box-prompted mask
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


def box_to_mask(box_xyxy: np.ndarray, H: int, W: int) -> np.ndarray:
    x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    m = np.zeros((H, W), dtype=bool)
    if x1 > x0 + 2 and y1 > y0 + 2:
        m[y0:y1, x0:x1] = True
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--gs_iters", type=int, default=600)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_yolov5_box_vs_mobilesam_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "yolov5_box": {}, "yolov5_mobilesam": {}}
    t_all = time.time()
    print(f"\n=== LINEMOD (N={args.n_ref}, stride={args.frame_stride}): YOLOv5-Box vs YOLOv5+MobileSAMV2 ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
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

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=args.gs_iters, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, loftr, d_gs_rob, out_size=(320, 320), device=device)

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

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": [], "iou": []} for k in ("box", "sam")}

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            H, W = rgb.shape[:2]
            m_box = box_to_mask(yolo_boxes[fid], H, W)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            for k, m_use, iou_w in (("box", m_box, 0.05), ("sam", m_sam, 0.25)):
                miou = float((m_use & msk_gt).sum()) / max(float((m_use | msk_gt).sum()), 1.0)
                st[k]["iou"].append(miou)
                if int(m_use.sum()) >= 50:
                    _, T_pr = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_use, K, iou_w=iou_w, fg_dil_px=12, device=device)
                    ev = eval_pose_metrics(T_pr.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"])
                    st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
                else:
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0)

        for k, key_out in (("box", "yolov5_box"), ("sam", "yolov5_mobilesam")):
            summary[key_out][oname] = {
                "n_frames": len(test_idxs),
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
                "mean_iou": round(100.0 * float(np.mean(st[k]["iou"])), 1),
                "det_rec50": round(100.0 * float(np.mean(np.array(st[k]["iou"]) > 0.5)), 1),
            }
        rb, rs = summary["yolov5_box"][oname], summary["yolov5_mobilesam"][oname]
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):3d} fr, {time.time()-t0:4.1f}s) | "
            f"YOLOv5-Box: ADD={rb['add01d']:5.2f}% P2D={rb['proj2d']:5.2f}% (mIoU={rb['mean_iou']:4.1f}%) | "
            f"YOLOv5+SAM: ADD={rs['add01d']:5.2f}% P2D={rs['proj2d']:5.2f}% 5cm5={rs['5cm5deg']:5.2f}% Rot={rs['med_rot']:4.2f}° (mIoU={rs['mean_iou']:4.1f}% Rec={rs['det_rec50']:5.1f}%)",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for key_out in ("yolov5_box", "yolov5_mobilesam"):
        vals = list(summary[key_out].values())
        summary[f"{key_out}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
            "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
            "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ALL-13 MEAN (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  YOLOv5-Box      :", summary["yolov5_box_mean"])
    print("  YOLOv5+MobileSAM:", summary["yolov5_mobilesam_mean"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
