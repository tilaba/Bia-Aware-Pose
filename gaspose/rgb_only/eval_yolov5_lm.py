"""
LINEMOD evaluation of our zero-training RGB pipeline (N=64) using the EXACT official
OnePose++ / GS-Pose YOLOv5 2D detections (/tmp/lm_yolo_detection/yolo_detection/val)
paired with FastSAM-x box-matched mask extraction (zero GT masks, zero GT bboxes!).
"""
import argparse
import glob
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
from ultralytics import YOLO
from ultralytics.yolo.utils import ops

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, solve_dinov2_loftr_fused
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf


class FastSAMBoxSegmenter:
    """FastSAM-x with in-memory proto patch: converts a YOLOv5 2D bbox into a clean foreground mask."""

    def __init__(self, ckpt_path: str, device: str = "cuda"):
        self.device = torch.device(device)
        y = YOLO(ckpt_path)
        self.net = y.model.to(self.device).eval()
        head = self.net.model[-1]

        def fixed_fwd(self_h, x):
            p = self_h.proto(x[0])
            bs = x[0].shape[0]
            mc = torch.cat([self_h.cv4[i](x[i]).view(bs, self_h.nm, -1) for i in range(self_h.nl)], 2)
            x = self_h.detect(self_h, x)
            return (torch.cat([x[0], mc], 1), (x[1], mc, p))

        head.forward = types.MethodType(fixed_fwd, head)

    @torch.no_grad()
    def segment_from_box(self, rgb_np: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
        H, W = rgb_np.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        box_mask = np.zeros((H, W), dtype=bool)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return box_mask
        box_mask[y0:y1, x0:x1] = True

        x = torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        preds = self.net(x)
        det = ops.non_max_suppression(preds[0], conf_thres=0.15, iou_thres=0.70, nc=1, max_det=80)[0]
        if det is None or len(det) == 0:
            return box_mask
        proto = preds[1][2][0]
        masks = (ops.process_mask(proto, det[:, 6:], det[:, :4], (H, W), upsample=True) > 0.5)
        bm_t = torch.from_numpy(box_mask).to(self.device)
        inter = (masks & bm_t).sum(dim=(1, 2)).float()
        union = (masks | bm_t).sum(dim=(1, 2)).float().clamp(min=1.0)
        ious = inter / union
        best_i = int(ious.argmax().item())
        if float(ious[best_i].item()) >= 0.45:
            return masks[best_i].cpu().numpy()
        return box_mask


def load_yolo_boxes_for_obj(yolo_root: str, oid: int, H: int = 480, W: int = 640) -> dict:
    """Returns dict[bop_frame_id -> np.array([x0, y0, x1, y1])] (1-indexed txt -> 0-indexed BOP)."""
    ldir = os.path.join(yolo_root, f"08{oid:02d}-lm{oid}-others", "labels")
    boxes = {}
    for tp in glob.glob(os.path.join(ldir, "*.txt")):
        fid_bop = int(os.path.splitext(os.path.basename(tp))[0]) - 1
        lines = [l.strip().split() for l in open(tp) if l.strip()]
        if not lines:
            continue
        best = max(lines, key=lambda a: float(a[5]))
        cx, cy, bw, bh = float(best[1]) * W, float(best[2]) * H, float(best[3]) * W, float(best[4]) * H
        boxes[fid_bop] = np.array([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], dtype=np.float32)
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    seg = FastSAMBoxSegmenter("/home/yluo/buffer/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt", device="cuda")

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_yolov5_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "yolov5_fastsam": {}}
    t_all = time.time()
    print(f"\n=== LINEMOD (N={args.n_ref}, stride={args.frame_stride}): Official OnePose++/GS-Pose YOLOv5 + FastSAM ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        yolo_boxes = load_yolo_boxes_for_obj(args.yolo_root, oid)
        # Keep official YOLOv5 test frames (and exclude reference frames from testing)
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
        gs.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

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
            ref_rgbs.append(rc); ref_msks.append(mc)

        rd_l, rpf_l, rfg_l = [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
        ref_descs = torch.cat(rd_l, dim=0)
        ref_pfs = torch.cat(rpf_l, dim=0)
        ref_fgs = torch.cat(rfg_l, dim=0)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        # Evaluate on official YOLOv5 val/test frames (excluding ref_set)
        test_idxs = [i for i in range(len(fks)) if (i not in ref_set and int(fks[i]) in yolo_boxes)][:: args.frame_stride]
        st = {"add": [], "p2d": [], "5cm5": [], "rot": [], "iou": []}

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            msk_pred = seg.segment_from_box(rgb, yolo_boxes[fid])
            miou = float((msk_pred & msk_gt).sum()) / max(float((msk_pred | msk_gt).sum()), 1.0)
            st["iou"].append(miou)

            if int(msk_pred.sum()) >= 50:
                _, _, T_pr, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_pred, K, device=device)
                ev = eval_pose_metrics(T_pr.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                st["add"].append(ev["add01d"]); st["p2d"].append(ev["proj2d"])
                st["5cm5"].append(ev["5cm5deg"]); st["rot"].append(ev["rot_deg"])
            else:
                st["add"].append(0.0); st["p2d"].append(0.0); st["5cm5"].append(0.0); st["rot"].append(180.0)

        r_o = {
            "n_frames": len(test_idxs),
            "add01d": round(100.0 * float(np.mean(st["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st["p2d"])), 2),
            "5cm5deg": round(100.0 * float(np.mean(st["5cm5"])), 2),
            "med_rot": round(float(np.median(st["rot"])), 2),
            "mean_iou": round(100.0 * float(np.mean(st["iou"])), 1),
            "det_rec50": round(100.0 * float(np.mean(np.array(st["iou"]) > 0.5)), 1),
        }
        summary["yolov5_fastsam"][oname] = r_o
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):3d} fr, {time.time()-t0:4.1f}s) "
            f"ADD={r_o['add01d']:5.2f}% P2D={r_o['proj2d']:5.2f}% 5cm5={r_o['5cm5deg']:5.2f}% "
            f"Rot={r_o['med_rot']:4.2f}° | mIoU={r_o['mean_iou']:4.1f}% Rec@0.5={r_o['det_rec50']:5.1f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    vals = list(summary["yolov5_fastsam"].values())
    summary["yolov5_fastsam_mean"] = {
        "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
        "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
        "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
        "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
        "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
        "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== YOLOv5 + FastSAM MEAN ALL-13 (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  Mean:", summary["yolov5_fastsam_mean"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
