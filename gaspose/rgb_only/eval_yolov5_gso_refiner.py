"""
LINEMOD evaluation of our GSO-Trained Siamese Render-and-Compare Refiner atop our
LoFTR+DINOv2+3DGS PnP+VER pose (N=64, official OnePose++/GS-Pose YOLOv5 detections,
ZERO LINEMOD training data, ZERO GT query masks!).

Evaluates BOTH:
  - Base (Zero-Training Route A, YOLOv5)
  - +GSO-Refiner (Ray+XY, 2-iter, keeps PnP rotation intact)
  - +GSO-Refiner (6-DoF, 2-iter)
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
from gaspose.rgb_only.eval_yolov5_route_ab import (
    load_yolo_boxes_for_obj,
    solve_route,
)
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.train_gso_siamese_refiner import (
    GSO3DGSConvNeXtRefiner,
    apply_refiner_update,
)


class BoxPromptMobileSAM:
    """Official YOLOv5 2D box -> MobileSAMV2 (EfficientViT-L2) box-prompted foreground mask."""

    def __init__(self, device: torch.device):
        self.device = device
        msam, _, predictor = torch.hub.load(
            "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main",
            "mobilesamv2_efficientvit_l2",
            source="local",
        )
        self.msam = msam.to(device).eval()
        self.pred = predictor

    @torch.no_grad()
    def segment_from_box(self, rgb_u8: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
        self.pred.set_image(rgb_u8)
        b_np = np.asarray(box_xyxy, dtype=np.float32).reshape(1, 4)
        b_t = torch.from_numpy(self.pred.transform.apply_boxes(b_np, self.pred.original_size)).to(self.device)
        sp, dp = self.msam.prompt_encoder(points=None, boxes=b_t, masks=None)
        lr, _ = self.msam.mask_decoder(
            image_embeddings=self.pred.features,
            image_pe=self.msam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sp,
            dense_prompt_embeddings=dp,
            multimask_output=False,
            simple_type=True,
        )
        masks = self.pred.model.postprocess_masks(lr, self.pred.input_size, self.pred.original_size)
        return (masks[0, 0] > 0.0).cpu().numpy()


@torch.no_grad()
def apply_gso_siamese_refiner(
    refiner: GSO3DGSConvNeXtRefiner,
    gs_obj: SparseRGB3DGSObject,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    msk_q: np.ndarray,
    K_t: torch.Tensor,
    d_obj: float,
    n_iters: int = 2,
    update_rot: bool = True,
    crop_sz=(224, 224),
    device="cuda",
):
    T_cur = T_init.unsqueeze(0).clone()
    rgb_t = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0

    for _ in range(n_iters):
        tf, K_crop = megapose_crop_tf(T_cur, K_t, d_obj, out_size=crop_sz, lamb=1.4)
        q_rgb = kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=crop_sz, mode="bilinear", align_corners=False)

        ren_gs = gs_obj.render_batch(T_cur, K_crop, out_size=crop_sz, return_normals=False)
        ren_op = gs_obj.render_opaque_surface_depth(T_cur, K_crop, out_size=crop_sz, alpha_thresh=0.50)
        r_rgb = (ren_gs["rgb"] / 255.0).float()
        m_ren = ren_op["mask"].float()

        with torch.amp.autocast("cuda", enabled=True):
            beta_ray, d_xy_norm, d_om = refiner(q_rgb, r_rgb, m_ren)
        T_cur = apply_refiner_update(T_cur, beta_ray.float(), d_xy_norm.float(), d_om.float(), update_rot=update_rot)
    return T_cur[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/gso_convnext_refiner/model_best.pth")
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--n_iters", type=int, default=2)
    parser.add_argument("--obj_ids", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    seg = BoxPromptMobileSAM(device=device)
    refiner = GSO3DGSConvNeXtRefiner(pretrained=False).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    refiner.load_state_dict(ck["model"], strict=True)
    refiner.eval()
    print(f"Loaded GSO Siamese Refiner from {args.ckpt} (step={ck.get('step')})", flush=True)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()] if args.obj_ids.strip() else list(LINEMOD_OBJECTS.keys())

    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_yolov5_gso_refiner_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "n_iters": args.n_iters, "per_obj": {}}
    t_all = time.time()
    print(f"\n=== LINEMOD YOLOv5 + GSO-Trained Siamese Refiner (N={args.n_ref}, stride={args.frame_stride}, iters={args.n_iters}) ===", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        if oid not in target_ids:
            continue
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
        gs.fit_from_rgb_views(ref_views, iters=600, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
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
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": []} for k in ("base", "gso_t", "gso_6d")}
        t_inf = time.time()

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            msk_p = seg.segment_from_box(rgb, yolo_boxes[fid])

            if int(msk_p.sum()) >= 50:
                _, T_base = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, msk_p, K, iou_w=0.15, fg_dil_px=14, device=device)
                T_gso_t = apply_gso_siamese_refiner(refiner, gs, T_base, rgb, msk_p, Kt, d_gs_rob, n_iters=args.n_iters, update_rot=False, device=device)
                T_gso_6 = apply_gso_siamese_refiner(refiner, gs, T_base, rgb, msk_p, Kt, d_gs_rob, n_iters=args.n_iters, update_rot=True, device=device)
                for k, T_c in (("base", T_base), ("gso_t", T_gso_t), ("gso_6d", T_gso_6)):
                    ev = eval_pose_metrics(T_c.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"])
                    st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
            else:
                for k in ("base", "gso_t", "gso_6d"):
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0)

        ms_fr = 1000.0 * (time.time() - t_inf) / max(len(test_idxs), 1)
        r_o = {}
        for k in ("base", "gso_t", "gso_6d"):
            r_o[k] = {
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
            }
        r_o["ms_per_fr"] = round(ms_fr, 1)
        summary["per_obj"][oname] = r_o
        print(
            f"  [{oid:02d} {oname:11s}] Base={r_o['base']['add01d']:5.2f}% | "
            f"+GSO(t-only)={r_o['gso_t']['add01d']:5.2f}% (P2D={r_o['gso_t']['proj2d']:5.2f}%) | "
            f"+GSO(6DoF)={r_o['gso_6d']['add01d']:5.2f}% (P2D={r_o['gso_6d']['proj2d']:5.2f}%, Rot={r_o['gso_6d']['med_rot']:4.2f}°)",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    if len(summary["per_obj"]) == 13:
        vals = list(summary["per_obj"].values())
        summary["mean"] = {
            k: {
                "add01d": round(float(np.mean([v[k]["add01d"] for v in vals])), 2),
                "proj2d": round(float(np.mean([v[k]["proj2d"] for v in vals])), 2),
                "5cm5deg": round(float(np.mean([v[k]["5cm5deg"] for v in vals])), 2),
                "med_rot": round(float(np.mean([v[k]["med_rot"] for v in vals])), 2),
            }
            for k in ("base", "gso_t", "gso_6d")
        }
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n=== ALL-13 MEAN (N={args.n_ref}, YOLOv5, {time.time()-t_all:.1f}s) ===")
        for k in ("base", "gso_t", "gso_6d"):
            print(f"  {k:8s}:", summary["mean"][k])
        print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
