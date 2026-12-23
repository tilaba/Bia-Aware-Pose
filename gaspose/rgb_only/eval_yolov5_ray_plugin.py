"""
LINEMOD all-13 evaluation (N=64, stride=10) of our GSO-Trained Pure-RGB Spatial Viewing-Ray Plugin
(GSOSpatialRayPlugin, ZERO LINEMOD training, ZERO CAD, ZERO depth) on BOTH:
  - Official YOLOv5 + MobileSAMV2 (zero GT masks)
  - Ground-Truth Mask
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
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.eval_yolov5_gso_refiner import BoxPromptMobileSAM
from gaspose.rgb_only.eval_yolov5_route_ab import load_yolo_boxes_for_obj, solve_route
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.train_gso_ray_plugin import GSOSpatialRayPlugin, apply_ray_update


@torch.no_grad()
def apply_ray_plugin(
    plugin: GSOSpatialRayPlugin,
    gs_obj: SparseRGB3DGSObject,
    T_init: torch.Tensor,
    rgb_q: np.ndarray,
    msk_q: np.ndarray,
    K_t: torch.Tensor,
    d_obj: float,
    n_iters: int = 2,
    crop_sz=(224, 224),
    device="cuda",
):
    T_cur = T_init.unsqueeze(0).clone()
    rgb_t = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
    msk_t = torch.as_tensor(msk_q.astype(np.float32), dtype=torch.float32, device=device)[None, None]
    for _ in range(n_iters):
        tf, K_crop = megapose_crop_tf(T_cur, K_t, d_obj, out_size=crop_sz, lamb=1.4)
        q_rgb = kornia.geometry.transform.warp_perspective(rgb_t, tf, dsize=crop_sz, mode="bilinear", align_corners=False)
        m_qry = (kornia.geometry.transform.warp_perspective(msk_t, tf, dsize=crop_sz, mode="nearest", align_corners=False) > 0.5).float()
        ren_gs = gs_obj.render_batch(T_cur, K_crop, out_size=crop_sz, return_normals=False)
        ren_op = gs_obj.render_opaque_surface_depth(T_cur, K_crop, out_size=crop_sz, alpha_thresh=0.50)
        r_rgb = (ren_gs["rgb"] / 255.0).float()
        m_ren = ren_op["mask"].float()
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            beta_ray, d_xy_norm = plugin(q_rgb, r_rgb, m_ren, m_qry)
        T_cur = apply_ray_update(T_cur, beta_ray.float(), d_xy_norm.float())
    return T_cur[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/gso_spatial_ray_plugin/model_best.pth")
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--yolo_root", type=str, default="/tmp/lm_yolo_detection/yolo_detection/val")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    sam = BoxPromptMobileSAM(device=device)

    plugin = GSOSpatialRayPlugin(pretrained=False).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    plugin.load_state_dict(ck["model"], strict=True)
    plugin.eval()
    print(f"Loaded GSOSpatialRayPlugin from {args.ckpt} (step={ck.get('step')}, beta_mae={ck.get('beta_mae', 0)*100:.2f}%)", flush=True)

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_yolov5_mobilesam_ray_plugin_n{args.n_ref}_s{args.frame_stride}.json"
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "per_obj": {}}
    t_all = time.time()
    print(f"\n=== LINEMOD (N={args.n_ref}, stride={args.frame_stride}): YOLOv5+MobileSAMV2 + GSO Spatial Ray Plugin ===", flush=True)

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
        keys = ("base_sam", "ray1_sam", "ray2_sam", "ray2_gt")
        st = {k: {"add": [], "p2d": [], "5cm5": [], "rot": []} for k in keys}

        for idx in test_idxs:
            fid = int(fks[idx])
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{fid:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{fid:06d}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            m_sam = sam.segment_from_box(rgb, yolo_boxes[fid])

            if int(m_sam.sum()) >= 50:
                _, T_base = solve_route("route_a", dino, loftr, None, gs, ref_cache, [], ref_descs, ref_pfs, ref_fgs, rgb, m_sam, K, iou_w=0.25, fg_dil_px=12, device=device)
                T_r1 = apply_ray_plugin(plugin, gs, T_base, rgb, m_sam, Kt, d_gs_rob, n_iters=1, device=device)
                T_r2 = apply_ray_plugin(plugin, gs, T_base, rgb, m_sam, Kt, d_gs_rob, n_iters=2, device=device)
                T_gt2 = apply_ray_plugin(plugin, gs, T_base, rgb, msk_gt, Kt, d_gs_rob, n_iters=2, device=device)
                for k, T_c in (("base_sam", T_base), ("ray1_sam", T_r1), ("ray2_sam", T_r2), ("ray2_gt", T_gt2)):
                    ev = eval_pose_metrics(T_c.cpu().numpy(), R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st[k]["add"].append(ev["add01d"]); st[k]["p2d"].append(ev["proj2d"])
                    st[k]["5cm5"].append(ev["5cm5deg"]); st[k]["rot"].append(ev["rot_deg"])
            else:
                for k in keys:
                    st[k]["add"].append(0.0); st[k]["p2d"].append(0.0); st[k]["5cm5"].append(0.0); st[k]["rot"].append(180.0)

        r_o = {
            k: {
                "add01d": round(100.0 * float(np.mean(st[k]["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st[k]["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st[k]["5cm5"])), 2),
                "med_rot": round(float(np.median(st[k]["rot"])), 2),
            }
            for k in keys
        }
        summary["per_obj"][oname] = r_o
        print(
            f"  [{oid:02d} {oname:11s}] Base(SAM)={r_o['base_sam']['add01d']:5.2f}% | "
            f"+Ray1(SAM)={r_o['ray1_sam']['add01d']:5.2f}% | "
            f"+Ray2(SAM)={r_o['ray2_sam']['add01d']:5.2f}% (P2D={r_o['ray2_sam']['proj2d']:5.2f}%) | "
            f"+Ray2(GT)={r_o['ray2_gt']['add01d']:5.2f}%",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    vals = list(summary["per_obj"].values())
    summary["mean"] = {
        k: {
            "add01d": round(float(np.mean([v[k]["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v[k]["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v[k]["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v[k]["med_rot"] for v in vals])), 2),
        }
        for k in keys
    }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ALL-13 MEAN (N={args.n_ref}, YOLOv5+MobileSAMV2, {time.time()-t_all:.1f}s) ===")
    for k in keys:
        print(f"  {k:10s}:", summary["mean"][k])
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
