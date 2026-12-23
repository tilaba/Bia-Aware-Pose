"""
Fast 1-in-10 (stride=10) LINEMOD evaluation comparing:
  1. GT Mask (reference baseline)
  2. Model-Free CNOS (FastSAM-x proposals + DINOv2 CLS top-5 template scoring from N real RGB reference views)
Zero CAD models, zero depth sensors, zero task-specific training, zero GT masks at test time!
"""
import argparse
import json
import os
import sys
import time
import types

import cv2
import kornia.feature as KF
import numpy as np
import torch
import torch.nn.functional as F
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
import kornia


class ModelFreeCNOS:
    """FastSAM-x class-agnostic mask proposals + DINOv2 CLS top-5 real-template scoring."""

    def __init__(self, fastsam_ckpt: str, dino_model, device: str = "cuda"):
        self.device = torch.device(device)
        y = YOLO(fastsam_ckpt)
        self.net = y.model.to(self.device).eval()
        head = self.net.model[-1]

        def fixed_fwd(self_h, x):
            p = self_h.proto(x[0])
            bs = x[0].shape[0]
            mc = torch.cat([self_h.cv4[i](x[i]).view(bs, self_h.nm, -1) for i in range(self_h.nl)], 2)
            x = self_h.detect(self_h, x)
            return (torch.cat([x[0], mc], 1), (x[1], mc, p))

        head.forward = types.MethodType(fixed_fwd, head)
        self.dino = dino_model
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_cls_batch(self, rgb_crops: list, msk_crops: list, size: int = 224) -> torch.Tensor:
        xs = []
        for rgb_c, msk_c in zip(rgb_crops, msk_crops):
            rgb_m = (rgb_c.astype(np.float32) / 255.0) * msk_c[..., None].astype(np.float32)
            xs.append(torch.from_numpy(rgb_m).permute(2, 0, 1))
        x = torch.stack(xs, dim=0).to(self.device)
        x_in = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        x_in = (x_in - self.mean) / self.std
        with torch.amp.autocast("cuda", enabled=True):
            feats = self.dino.forward_features(x_in).float()
        cls_tok = F.normalize(feats[:, 0, :], dim=-1)
        return cls_tok

    @torch.no_grad()
    def predict_mask(self, rgb_np: np.ndarray, ref_cls: torch.Tensor) -> tuple:
        H, W = rgb_np.shape[:2]
        x = torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        preds = self.net(x)
        det = ops.non_max_suppression(preds[0], conf_thres=0.20, iou_thres=0.70, nc=1, max_det=80)[0]
        if det is None or len(det) == 0:
            return np.zeros((H, W), dtype=bool), 0.0
        proto = preds[1][2][0]
        masks = (ops.process_mask(proto, det[:, 6:], det[:, :4], (H, W), upsample=True) > 0.5).cpu().numpy()

        crops_rgb, crops_msk, valid_masks = [], [], []
        for m in masks:
            area = int(m.sum())
            if area < 150 or area > 0.40 * H * W:
                continue
            ys, xs = np.where(m)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            side = int(max(y1 - y0, x1 - x0) * 1.15)
            cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
            ny0, ny1 = max(0, cy - side // 2), min(H, cy + side // 2)
            nx0, nx1 = max(0, cx - side // 2), min(W, cx + side // 2)
            if ny1 <= ny0 + 4 or nx1 <= nx0 + 4:
                continue
            crops_rgb.append(cv2.resize(rgb_np[ny0:ny1, nx0:nx1], (224, 224), interpolation=cv2.INTER_LINEAR))
            crops_msk.append(cv2.resize(m[ny0:ny1, nx0:nx1].astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST) > 0)
            valid_masks.append(m)

        if not valid_masks:
            return np.zeros((H, W), dtype=bool), 0.0

        # Score proposals in batches of 32 against N real reference CLS tokens (CNOS top-5 mean cosine sim)
        cls_list = []
        for s in range(0, len(crops_rgb), 32):
            cls_list.append(self.extract_cls_batch(crops_rgb[s : s + 32], crops_msk[s : s + 32]))
        prop_cls = torch.cat(cls_list, dim=0)  # (M, 768)
        sim = prop_cls @ ref_cls.T  # (M, N)
        k_top = min(5, sim.shape[1])
        scores = sim.topk(k_top, dim=1).values.mean(dim=1)
        best_i = int(scores.argmax().item())
        return valid_masks[best_i], float(scores[best_i].item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()
    cnos = ModelFreeCNOS(
        "/home/yluo/buffer/SAM-6D/SAM-6D/Instance_Segmentation_Model/checkpoints/FastSAM/FastSAM-x.pt",
        dino.model,
        device="cuda",
    )

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "gt_mask": {}, "cnos_fastsam": {}}
    t_all_start = time.time()

    print(f"\n=== LINEMOD stride={args.frame_stride} (N={args.n_ref}): GT Mask vs. Model-Free CNOS (FastSAM-x + DINOv2) ===", flush=True)
    for oid, oname in LINEMOD_OBJECTS.items():
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_fps_ref_indices(R_all, t_all, n_ref=args.n_ref)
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

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=400, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ref_cache, _ = build_hybrid_tri_3dgs_ref_cache(ref_views, gs, matcher, d_gs_rob, out_size=(320, 320), device=device)

        # Build DINOv2 patch cache + CNOS CLS templates from the same N real reference views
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

        rd_l, rpf_l, rfg_l, rcls_l = [], [], [], []
        for s in range(0, len(ref_rgbs), 16):
            rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
            rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
            rcls_l.append(cnos.extract_cls_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16]))
        ref_descs = torch.cat(rd_l, dim=0)
        ref_pfs = torch.cat(rpf_l, dim=0)
        ref_fgs = torch.cat(rfg_l, dim=0)
        ref_cls = torch.cat(rcls_l, dim=0)

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": [], "iou": []} for k in ("gt_mask", "cnos_fastsam")}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            R_gt, t_gt = R_all[idx], t_all[idx]
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            # 1. GT Mask
            _, _, T_gt_m, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_gt, K, device=device)
            m_gt = eval_pose_metrics(T_gt_m.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
            st["gt_mask"]["add"].append(m_gt["add01d"]); st["gt_mask"]["p2d"].append(m_gt["proj2d"])
            st["gt_mask"]["5cm5"].append(m_gt["5cm5deg"]); st["gt_mask"]["rot"].append(m_gt["rot_deg"])
            st["gt_mask"]["iou"].append(1.0)

            # 2. Model-Free CNOS (FastSAM-x + DINOv2)
            msk_pred, _ = cnos.predict_mask(rgb, ref_cls)
            inter = float((msk_pred & msk_gt).sum())
            union = float((msk_pred | msk_gt).sum())
            miou = inter / max(union, 1.0)
            st["cnos_fastsam"]["iou"].append(miou)
            if int(msk_pred.sum()) >= 50:
                _, _, T_pr_m, _ = solve_dinov2_loftr_fused(dino, matcher, gs, ref_cache, ref_descs, ref_pfs, ref_fgs, rgb, msk_pred, K, device=device)
                m_pr = eval_pose_metrics(T_pr_m.cpu().numpy(), R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                st["cnos_fastsam"]["add"].append(m_pr["add01d"]); st["cnos_fastsam"]["p2d"].append(m_pr["proj2d"])
                st["cnos_fastsam"]["5cm5"].append(m_pr["5cm5deg"]); st["cnos_fastsam"]["rot"].append(m_pr["rot_deg"])
            else:
                st["cnos_fastsam"]["add"].append(0.0); st["cnos_fastsam"]["p2d"].append(0.0)
                st["cnos_fastsam"]["5cm5"].append(0.0); st["cnos_fastsam"]["rot"].append(180.0)

        for k in ("gt_mask", "cnos_fastsam"):
            summary[k][oname] = {
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
                "mean_iou": round(100.0 * float(np.mean(st[k]["iou"])), 1),
                "det_rec50": round(100.0 * float(np.mean(np.array(st[k]["iou"]) > 0.5)), 1),
            }
        g_o, c_o = summary["gt_mask"][oname], summary["cnos_fastsam"][oname]
        print(
            f"  [{oid:02d} {oname:11s}] GT: ADD={g_o['add01d']:5.1f}% P2D={g_o['proj2d']:5.1f}% | "
            f"CNOS-FastSAM: ADD={c_o['add01d']:5.1f}% P2D={c_o['proj2d']:5.1f}% (mIoU={c_o['mean_iou']:4.1f}%, Rec@0.5={c_o['det_rec50']:4.1f}%) [{time.time()-t0:.1f}s]",
            flush=True,
        )

    for k in ("gt_mask", "cnos_fastsam"):
        vals = list(summary[k].values())
        summary[f"{k}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
            "mean_iou": round(float(np.mean([v["mean_iou"] for v in vals])), 1),
            "det_rec50": round(float(np.mean([v["det_rec50"] for v in vals])), 1),
        }

    print(f"\n=== MEAN ALL-13 LINEMOD (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all_start:.1f}s) ===")
    print("  GT Mask      :", summary["gt_mask_mean"])
    print("  CNOS-FastSAM :", summary["cnos_fastsam_mean"])

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_pred_masks_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
