"""
Full LINEMOD (stride=1, all 13 objects, N=64) evaluation using LINEMOD Mask R-CNN predicted masks
(lm_maskrcnn_model.pth loaded cleanly into torchvision R50-FPN, 0 missing/unexpected keys).
Runs batched Mask R-CNN (batch=16) and skips redundant GT-mask pose solve (already logged at 91.20% ADD).
Saves incremental JSON after every object.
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

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, solve_dinov2_loftr_fused
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_maskrcnn_lm_s10 import load_d2_lm_maskrcnn
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--det_batch", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    maskrcnn = load_d2_lm_maskrcnn("/home/yluo/buffer/OVE6D-pose/checkpoints/lm_maskrcnn_model.pth", device="cuda")

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_maskrcnn_n{args.n_ref}_s{args.frame_stride}.json"
    if os.path.exists(out_json):
        summary = json.load(open(out_json))
        print(f"Resuming from {out_json} ({len(summary.get('mask_rcnn', {}))} objects already done)", flush=True)
    else:
        summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "mask_rcnn": {}}
    t_all = time.time()
    print(f"\n=== FULL LINEMOD (stride={args.frame_stride}, N={args.n_ref}): LINEMOD Mask R-CNN Predicted Masks ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        if oname in summary["mask_rcnn"]:
            print(f"  [{oid:02d} {oname:11s}] already saved -> skip", flush=True)
            continue
        torch.cuda.empty_cache()
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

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

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {"add": [], "p2d": [], "5cm5": [], "rot": [], "rel_z": [], "ray_mm": [], "iou": []}

        # Process in chunks of det_batch for fast batched Mask R-CNN inference
        for b0 in range(0, len(test_idxs), args.det_batch):
            chunk = test_idxs[b0 : b0 + args.det_batch]
            bgrs, rgbs, msk_gts = [], [], []
            for idx in chunk:
                im = f"{int(fks[idx]):06d}"
                bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im}.png"))
                bgrs.append(bgr)
                rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                msk_gts.append(cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127)

            xs_bgr = [torch.from_numpy(b.copy()).permute(2, 0, 1).float().to(device) / 255.0 for b in bgrs]
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
                outs = maskrcnn(xs_bgr)

            for idx, rgb, msk_gt, out in zip(chunk, rgbs, msk_gts, outs):
                keep = out["labels"] == oid
                if keep.any():
                    best = out["scores"][keep].argmax()
                    msk_pred = (out["masks"][keep][best, 0] > 0.5).cpu().numpy()
                else:
                    msk_pred = np.zeros_like(msk_gt, dtype=bool)

                miou = float((msk_pred & msk_gt).sum()) / max(float((msk_pred | msk_gt).sum()), 1.0)
                st["iou"].append(miou)

                K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
                R_gt, t_gt = R_all[idx], t_all_v[idx]
                Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

                if int(msk_pred.sum()) >= 50:
                    _, _, T_pr_m, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_pred, K, device=device)
                    m_pr = eval_pose_metrics(T_pr_m.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                    st["add"].append(m_pr["add01d"]); st["p2d"].append(m_pr["proj2d"])
                    st["5cm5"].append(m_pr["5cm5deg"]); st["rot"].append(m_pr["rot_deg"])
                    st["rel_z"].append(m_pr["rel_z"]); st["ray_mm"].append(m_pr["ray_mm"])
                else:
                    st["add"].append(0.0); st["p2d"].append(0.0); st["5cm5"].append(0.0)
                    st["rot"].append(180.0); st["rel_z"].append(0.0); st["ray_mm"].append(200.0)

        det_hits = np.array(st["iou"]) > 0.5
        cond_add = float(np.mean(np.array(st["add"])[det_hits])) * 100.0 if det_hits.any() else 0.0
        r_o = {
            "n_frames": len(test_idxs),
            "add01d": round(100.0 * float(np.mean(st["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st["p2d"])), 2),
            "5cm5deg": round(100.0 * float(np.mean(st["5cm5"])), 2),
            "med_rot": round(float(np.median(st["rot"])), 2),
            "ray_mm": round(float(np.mean(st["ray_mm"])), 2),
            "rel_z_signed_pct": round(100.0 * float(np.mean(st["rel_z"])), 2),
            "mean_iou": round(100.0 * float(np.mean(st["iou"])), 1),
            "det_rec50": round(100.0 * float(np.mean(det_hits)), 1),
            "cond_add01d": round(cond_add, 2),
        }
        summary["mask_rcnn"][oname] = r_o
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):4d} fr, {time.time()-t0:5.1f}s) "
            f"ADD={r_o['add01d']:5.2f}% P2D={r_o['proj2d']:5.2f}% 5cm5={r_o['5cm5deg']:5.2f}% "
            f"Rot={r_o['med_rot']:4.2f}° | mIoU={r_o['mean_iou']:4.1f}% Rec@0.5={r_o['det_rec50']:5.1f}% CondADD={r_o['cond_add01d']:5.2f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    vals = list(summary["mask_rcnn"].values())
    summary["mask_rcnn_mean"] = {
        "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
        "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
        "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
        "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
        "ray_mm": round(float(np.mean([v["ray_mm"] for v in vals])), 2),
        "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
        "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
        "cond_add01d": round(float(np.mean([v["cond_add01d"] for v in vals])), 2),
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== FULL LINEMOD MEAN (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  Mask R-CNN:", summary["mask_rcnn_mean"])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
