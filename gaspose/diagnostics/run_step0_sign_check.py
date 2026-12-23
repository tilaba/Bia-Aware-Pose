"""
Phase 0 - Step 0: Sign Self-Check (PDF Section 4.1).
Pick 10 unoccluded samples (visib_fract >= 0.90) from LM-O, keep image and depth fixed,
artificially shrink the input crop width to 0.7x (log(eta_syn) = -0.3567),
and check:
  1. Direct FoundationPose RefineNet (metric tracknet) at GT pose (decoupled vs coupled crop)
  2. Crop-frame gauge decoding (Visible gauge: t_z_init = t_z_gt / 0.7, crop = 0.7x bbox)
     refined for L=4 iterations across rgbd / rgbd_noisy / rgb_only.
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import (
    depth2xyzmap,
    iter_bop_instances,
    load_mesh_meters,
    load_models_info,
    load_rgb_depth_mask,
)
from gaspose.core.fp_refiner import (
    FoundationPoseRefiner,
    tf_from_bbox_xywh,
    tf_from_pose_box3d,
)


def shrink_bbox(bbox_xywh: np.ndarray, scale: float = 0.7) -> np.ndarray:
    x, y, w, h = bbox_xywh
    cx, cy = x + 0.5 * w, y + 0.5 * h
    nw, nh = w * scale, h * scale
    return np.array([cx - 0.5 * nw, cy - 0.5 * nh, nw, nh], dtype=np.float64)


def main():
    lmo_root = "/home/yluo/datasplace/lmo"
    models_info, models_dir = load_models_info(lmo_root)
    instances = iter_bop_instances(lmo_root, "lmo", split="test", min_visib_fract=0.90, min_px_visib=500)
    selected = instances[:10]
    eta_syn = 0.7
    log_eta_syn = math.log(eta_syn)
    print(f"Step 0 Sign Check on {len(selected)} unoccluded LM-O samples (eta_syn={eta_syn}, -log(eta)={-log_eta_syn:+.4f})")

    refiner = FoundationPoseRefiner()
    meshes_p3d = {}

    # Protocol 1: Crop-frame Visible-Gauge decoding (t_z_init = t_z_gt / eta_syn) + L=4 FoundationPose iterations
    # Compare Visible gauge (crop fixed to 0.7x bbox) vs Rendered gauge (crop from poseA)
    for gauge in ["visible_gauge_L4", "rendered_gauge_L4"]:
        print(f"\n=== {gauge} (from crop-scale init t_z = t_z_gt / 0.7) ===")
        for modality in ["rgbd", "rgbd_noisy", "rgb_only"]:
            dlog_list = []
            rng = np.random.default_rng(42)
            for inst in selected:
                if inst.obj_id not in meshes_p3d:
                    m = load_mesh_meters(models_dir, inst.obj_id)
                    meshes_p3d[inst.obj_id] = refiner.renderer.prepare_mesh(inst.obj_id, m)
                p3d_mesh = meshes_p3d[inst.obj_id]
                d_obj = models_info[inst.obj_id]["diameter_m"]
                rgb, depth_m, _ = load_rgb_depth_mask(inst)
                xyz_map = depth2xyzmap(depth_m, inst.K)

                # Visible-crop scale initialization: t_z_init = t_z_gt / eta_syn (preserving ray direction)
                pose = inst.T_gt.copy()
                pose[:3, 3] = inst.t_gt / eta_syn

                tf_vis = tf_from_bbox_xywh(shrink_bbox(inst.bbox_obj, eta_syn), refiner.input_resize, refiner.crop_ratio, refiner.device)

                for _ in range(4):
                    if gauge == "visible_gauge_L4":
                        tf_q, tf_r = tf_vis, tf_vis
                    else:
                        tf_q, tf_r = None, None  # Rendered gauge (box_3d around current pose)
                    res = refiner.refine_step(
                        p3d_mesh=p3d_mesh,
                        pose_init=pose,
                        rgb=rgb,
                        xyz_map=xyz_map,
                        K=inst.K,
                        mesh_diameter=d_obj,
                        tf_crop_query=tf_q,
                        tf_crop_render=tf_r,
                        modality=modality,
                        rng=rng,
                    )
                    pose = res["pose"]

                tz_hat = float(pose[2, 3])
                tz_gt = float(inst.t_gt[2])
                dlog_list.append(math.log(max(tz_hat, 1e-4) / tz_gt))

            arr = np.array(dlog_list)
            rho_est = arr.mean() / (-log_eta_syn)
            print(
                f"  [{modality:10s}] mean(dlog_tz)={arr.mean():+.4f} +/- {arr.std():.4f} | "
                f"pos_frac={(arr > 0).mean():.2f} | implied_rho={rho_est:+.3f}"
            )


if __name__ == "__main__":
    main()
