import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh


@dataclass
class BOPInstance:
    dataset: str
    scene_id: int
    im_id: int
    inst_idx: int
    obj_id: int
    R_gt: np.ndarray          # (3, 3) float64
    t_gt: np.ndarray          # (3,) float64 in meters
    T_gt: np.ndarray          # (4, 4) float64 in meters
    K: np.ndarray             # (3, 3) float64
    depth_scale: float        # raw depth * depth_scale -> mm; * 1e-3 -> meters
    bbox_obj: np.ndarray      # [x, y, w, h]
    bbox_visib: np.ndarray    # [x, y, w, h]
    visib_fract: float
    px_count_visib: int
    px_count_all: int
    rgb_path: str
    depth_path: str
    mask_path: str
    mask_visib_path: str


def compute_eta(bbox_visib, bbox_obj, eps: float = 1e-6) -> Tuple[float, float, float, float]:
    w_vis = max(float(bbox_visib[2]), eps)
    h_vis = max(float(bbox_visib[3]), eps)
    w_amo = max(float(bbox_obj[2]), eps)
    h_amo = max(float(bbox_obj[3]), eps)
    eta_w = float(np.clip(w_vis / w_amo, 1e-3, 1.0))
    eta_area = float(np.clip(math.sqrt((w_vis * h_vis) / (w_amo * h_amo)), 1e-3, 1.0))
    dcx = (float(bbox_visib[0]) + 0.5 * w_vis) - (float(bbox_obj[0]) + 0.5 * w_amo)
    dcy = (float(bbox_visib[1]) + 0.5 * h_vis) - (float(bbox_obj[1]) + 0.5 * h_amo)
    return eta_w, eta_area, dcx, dcy


def depth2xyzmap(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Convert depth map (H, W) in meters to camera-frame XYZ map (H, W, 3)."""
    H, W = depth.shape
    vs, us = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    z = depth.astype(np.float32)
    valid = z > 1e-4
    x = (us - K[0, 2]) * z / K[0, 0]
    y = (vs - K[1, 2]) * z / K[1, 1]
    xyz = np.stack([x, y, z], axis=-1)
    xyz[~valid] = 0.0
    return xyz


def load_models_info(dataset_root: str, models_subdir: Optional[str] = None) -> Tuple[Dict[int, dict], str]:
    if models_subdir is None:
        for cand in ["models", "models_cad", "models_eval"]:
            p = os.path.join(dataset_root, cand, "models_info.json")
            if os.path.exists(p):
                models_subdir = cand
                break
    assert models_subdir is not None, f"Could not find models_info.json under {dataset_root}"
    models_dir = os.path.join(dataset_root, models_subdir)
    with open(os.path.join(models_dir, "models_info.json"), "r") as f:
        raw = json.load(f)
    info = {}
    for k, v in raw.items():
        oid = int(k)
        entry = dict(v)
        entry["diameter_m"] = float(v["diameter"]) * 1e-3
        info[oid] = entry
    return info, models_dir


def load_mesh_meters(models_dir: str, obj_id: int) -> trimesh.Trimesh:
    ply_path = os.path.join(models_dir, f"obj_{obj_id:06d}.ply")
    mesh = trimesh.load(ply_path, force="mesh")
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * 1e-3
    return mesh


def _resolve_split_dir(dataset_root: str, split: str = "test") -> str:
    for cand in [split, "test_primesense", "test", "val"]:
        p = os.path.join(dataset_root, cand)
        if os.path.isdir(p):
            return p
    raise FileNotFoundError(f"No split directory found under {dataset_root}")


def _find_img_file(folder: str, stem: str) -> str:
    for ext in [".png", ".jpg", ".jpeg", ".tif"]:
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return os.path.join(folder, stem + ".png")


def iter_bop_instances(
    dataset_root: str,
    dataset_name: str,
    split: str = "test",
    max_instances: Optional[int] = None,
    min_visib_fract: float = 0.05,
    min_px_visib: int = 100,
    scene_ids: Optional[List[int]] = None,
    stride: int = 1,
) -> List[BOPInstance]:
    split_dir = _resolve_split_dir(dataset_root, split)
    scenes = sorted(
        d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d)) and d.isdigit()
    )
    if scene_ids is not None:
        scene_set = {int(s) for s in scene_ids}
        scenes = [s for s in scenes if int(s) in scene_set]

    instances: List[BOPInstance] = []
    for scene_str in scenes:
        scene_id = int(scene_str)
        scene_dir = os.path.join(split_dir, scene_str)
        gt_path = os.path.join(scene_dir, "scene_gt.json")
        gt_info_path = os.path.join(scene_dir, "scene_gt_info.json")
        cam_path = os.path.join(scene_dir, "scene_camera.json")
        if not (os.path.exists(gt_path) and os.path.exists(gt_info_path) and os.path.exists(cam_path)):
            continue
        with open(gt_path, "r") as f:
            scene_gt = json.load(f)
        with open(gt_info_path, "r") as f:
            scene_gt_info = json.load(f)
        with open(cam_path, "r") as f:
            scene_cam = json.load(f)

        im_ids = sorted(int(k) for k in scene_gt.keys())
        for idx_im, im_id in enumerate(im_ids):
            if stride > 1 and (idx_im % stride != 0):
                continue
            k_str = str(im_id)
            cam = scene_cam[k_str]
            K = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam.get("depth_scale", 1.0))
            rgb_path = _find_img_file(os.path.join(scene_dir, "rgb"), f"{im_id:06d}")
            depth_path = _find_img_file(os.path.join(scene_dir, "depth"), f"{im_id:06d}")

            gts = scene_gt[k_str]
            infos = scene_gt_info[k_str]
            for inst_idx, (gt, info) in enumerate(zip(gts, infos)):
                vf = float(info.get("visib_fract", 0.0))
                px_v = int(info.get("px_count_visib", 0))
                px_a = int(info.get("px_count_all", 0))
                if vf < min_visib_fract or px_v < min_px_visib:
                    continue
                bbox_obj = np.asarray(info["bbox_obj"], dtype=np.float64)
                bbox_visib = np.asarray(info["bbox_visib"], dtype=np.float64)
                if bbox_obj[2] < 4 or bbox_obj[3] < 4 or bbox_visib[2] < 2 or bbox_visib[3] < 2:
                    continue
                R = np.asarray(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t = np.asarray(gt["cam_t_m2c"], dtype=np.float64).reshape(3) * 1e-3
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = t
                mask_path = os.path.join(scene_dir, "mask", f"{im_id:06d}_{inst_idx:06d}.png")
                mask_visib_path = os.path.join(scene_dir, "mask_visib", f"{im_id:06d}_{inst_idx:06d}.png")
                instances.append(
                    BOPInstance(
                        dataset=dataset_name,
                        scene_id=scene_id,
                        im_id=im_id,
                        inst_idx=inst_idx,
                        obj_id=int(gt["obj_id"]),
                        R_gt=R,
                        t_gt=t,
                        T_gt=T,
                        K=K,
                        depth_scale=depth_scale,
                        bbox_obj=bbox_obj,
                        bbox_visib=bbox_visib,
                        visib_fract=vf,
                        px_count_visib=px_v,
                        px_count_all=px_a,
                        rgb_path=rgb_path,
                        depth_path=depth_path,
                        mask_path=mask_path,
                        mask_visib_path=mask_visib_path,
                    )
                )
                if max_instances is not None and len(instances) >= max_instances:
                    return instances
    return instances


def load_rgb_depth_mask(inst: BOPInstance) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb_bgr = cv2.imread(inst.rgb_path, cv2.IMREAD_COLOR)
    if rgb_bgr is None:
        raise FileNotFoundError(inst.rgb_path)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    depth_raw = cv2.imread(inst.depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(inst.depth_path)
    depth_m = depth_raw.astype(np.float32) * float(inst.depth_scale) * 1e-3
    if os.path.exists(inst.mask_visib_path):
        mask_v = cv2.imread(inst.mask_visib_path, cv2.IMREAD_GRAYSCALE) > 0
    else:
        mask_v = np.zeros(depth_m.shape, dtype=bool)
    return rgb, depth_m, mask_v


def visible_median_depth(depth_m: np.ndarray, mask_visib: np.ndarray) -> Optional[float]:
    valid = mask_visib & (depth_m > 0.05) & (depth_m < 10.0)
    if int(valid.sum()) < 10:
        return None
    return float(np.median(depth_m[valid]))
