"""
Fast 1-in-10 (stride=10) LINEMOD all-13 evaluation comparing:
  1. GT Mask
  2. LINEMOD Mask R-CNN (lm_maskrcnn_model.pth loaded cleanly into torchvision R50-FPN, 0 missing/unexpected keys)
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
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.transform import GeneralizedRCNNTransform

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_fps_ref_indices
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, solve_dinov2_loftr_fused
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf


def load_d2_lm_maskrcnn(ckpt_path: str, device: str = "cuda"):
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=16, min_size=800, max_size=1333)
    for lname in ("layer2", "layer3", "layer4"):
        blk = getattr(model.backbone.body, lname)[0]
        blk.conv1.stride = (2, 2)
        blk.conv2.stride = (1, 1)
    model.transform = GeneralizedRCNNTransform(
        min_size=800,
        max_size=1333,
        image_mean=[103.530 / 255.0, 116.280 / 255.0, 123.675 / 255.0],
        image_std=[1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0],
    )
    model.roi_heads.score_thresh = 0.01
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("backbone.bottom_up.stem."):
            nk = k.replace("backbone.bottom_up.stem.conv1.", "backbone.body.conv1.").replace("backbone.body.conv1.norm.", "backbone.body.bn1.")
            new_sd[nk] = v
        elif k.startswith("backbone.bottom_up.res"):
            stage = int(k.split(".")[2][3:]) - 1
            rest = ".".join(k.split(".")[3:])
            rest = rest.replace(".shortcut.norm.", ".downsample.1.").replace(".shortcut.", ".downsample.0.")
            rest = rest.replace(".conv1.norm.", ".bn1.").replace(".conv2.norm.", ".bn2.").replace(".conv3.norm.", ".bn3.")
            new_sd[f"backbone.body.layer{stage}.{rest}"] = v
        elif k.startswith("backbone.fpn_lateral"):
            idx = int(k.split(".")[1][-1]) - 2
            new_sd[f"backbone.fpn.inner_blocks.{idx}.0.{k.split('.')[-1]}"] = v
        elif k.startswith("backbone.fpn_output"):
            idx = int(k.split(".")[1][-1]) - 2
            new_sd[f"backbone.fpn.layer_blocks.{idx}.0.{k.split('.')[-1]}"] = v
        elif k.startswith("proposal_generator.rpn_head."):
            nk = k.replace("proposal_generator.rpn_head.conv.", "rpn.head.conv.0.0.")
            nk = nk.replace("proposal_generator.rpn_head.objectness_logits.", "rpn.head.cls_logits.")
            nk = nk.replace("proposal_generator.rpn_head.anchor_deltas.", "rpn.head.bbox_pred.")
            new_sd[nk] = v
        elif k.startswith("roi_heads.box_head.fc1."):
            new_sd[k.replace("roi_heads.box_head.fc1.", "roi_heads.box_head.fc6.")] = v
        elif k.startswith("roi_heads.box_head.fc2."):
            new_sd[k.replace("roi_heads.box_head.fc2.", "roi_heads.box_head.fc7.")] = v
        elif k == "roi_heads.box_predictor.cls_score.weight":
            new_sd[k] = torch.cat([v[15:16], v[:15]], dim=0)
        elif k == "roi_heads.box_predictor.cls_score.bias":
            new_sd[k] = torch.cat([v[15:16], v[:15]], dim=0)
        elif k == "roi_heads.box_predictor.bbox_pred.weight":
            new_sd[k] = torch.cat([torch.zeros(4, v.shape[1]), v], dim=0)
        elif k == "roi_heads.box_predictor.bbox_pred.bias":
            new_sd[k] = torch.cat([torch.zeros(4), v], dim=0)
        elif k.startswith("roi_heads.mask_head.mask_fcn"):
            idx = int(k.split(".")[2][-1]) - 1
            new_sd[f"roi_heads.mask_head.{idx}.0.{k.split('.')[-1]}"] = v
        elif k.startswith("roi_heads.mask_head.deconv."):
            new_sd[k.replace("roi_heads.mask_head.deconv.", "roi_heads.mask_predictor.conv5_mask.")] = v
        elif k == "roi_heads.mask_head.predictor.weight":
            new_sd["roi_heads.mask_predictor.mask_fcn_logits.weight"] = torch.cat([torch.zeros(1, v.shape[1], 1, 1), v], dim=0)
        elif k == "roi_heads.mask_head.predictor.bias":
            new_sd["roi_heads.mask_predictor.mask_fcn_logits.bias"] = torch.cat([torch.zeros(1), v], dim=0)
    missing, unexpected = model.load_state_dict(new_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    maskrcnn = load_d2_lm_maskrcnn("/home/yluo/buffer/OVE6D-pose/checkpoints/lm_maskrcnn_model.pth", device="cuda")

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "gt_mask": {}, "mask_rcnn": {}}
    t_all = time.time()
    print(f"\n=== LINEMOD stride={args.frame_stride} (N={args.n_ref}): GT Mask vs. LINEMOD Mask R-CNN ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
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
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": [], "iou": []} for k in ("gt_mask", "mask_rcnn")}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im}.png"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt, t_gt = R_all[idx], t_all_v[idx]
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            # 1. GT Mask
            _, _, T_gt_m, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_gt, K, device=device)
            m_gt = eval_pose_metrics(T_gt_m.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
            st["gt_mask"]["add"].append(m_gt["add01d"]); st["gt_mask"]["p2d"].append(m_gt["proj2d"])
            st["gt_mask"]["5cm5"].append(m_gt["5cm5deg"]); st["gt_mask"]["rot"].append(m_gt["rot_deg"])
            st["gt_mask"]["iou"].append(1.0)

            # 2. Mask R-CNN predicted mask
            x_bgr = torch.from_numpy(bgr.copy()).permute(2, 0, 1).float().to(device) / 255.0
            with torch.no_grad():
                out = maskrcnn([x_bgr])[0]
            keep = out["labels"] == oid
            if keep.any():
                best = out["scores"][keep].argmax()
                msk_pred = (out["masks"][keep][best, 0] > 0.5).cpu().numpy()
            else:
                msk_pred = np.zeros_like(msk_gt, dtype=bool)

            miou = float((msk_pred & msk_gt).sum()) / max(float((msk_pred | msk_gt).sum()), 1.0)
            st["mask_rcnn"]["iou"].append(miou)
            if int(msk_pred.sum()) >= 50:
                _, _, T_pr_m, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_pred, K, device=device)
                m_pr = eval_pose_metrics(T_pr_m.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                st["mask_rcnn"]["add"].append(m_pr["add01d"]); st["mask_rcnn"]["p2d"].append(m_pr["proj2d"])
                st["mask_rcnn"]["5cm5"].append(m_pr["5cm5deg"]); st["mask_rcnn"]["rot"].append(m_pr["rot_deg"])
            else:
                st["mask_rcnn"]["add"].append(0.0); st["mask_rcnn"]["p2d"].append(0.0)
                st["mask_rcnn"]["5cm5"].append(0.0); st["mask_rcnn"]["rot"].append(180.0)

        for k in ("gt_mask", "mask_rcnn"):
            summary[k][oname] = {
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
                "mean_iou": round(100.0 * float(np.mean(st[k]["iou"])), 1),
                "det_rec50": round(100.0 * float(np.mean(np.array(st[k]["iou"]) > 0.5)), 1),
            }
        g_o, r_o = summary["gt_mask"][oname], summary["mask_rcnn"][oname]
        print(
            f"  [{oid:02d} {oname:11s}] GT: ADD={g_o['add01d']:5.1f}% P2D={g_o['proj2d']:5.1f}% | "
            f"MaskRCNN: ADD={r_o['add01d']:5.1f}% P2D={r_o['proj2d']:5.1f}% (mIoU={r_o['mean_iou']:4.1f}%, Rec@0.5={r_o['det_rec50']:4.1f}%) [{time.time()-t0:.1f}s]",
            flush=True,
        )

    for k in ("gt_mask", "mask_rcnn"):
        vals = list(summary[k].values())
        summary[f"{k}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
            "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
            "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
        }

    print(f"\n=== MEAN ALL-13 LINEMOD (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  GT Mask   :", summary["gt_mask_mean"])
    print("  Mask R-CNN:", summary["mask_rcnn_mean"])

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_maskrcnn_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
