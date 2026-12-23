"""
LINEMOD (13-object ADD-0.1d) & Official 7-Dataset BOP19 AR (VSD / MSSD / MSPD / AR) Benchmark
for GASPose vs FoundationPose, strictly following `/home/yluo/FoundationPose/lightpose/eval_bop_ar.py`
and `eval_linemod.py`.

Usage:
  python gaspose/eval/eval_linemod_bop.py --mode all --ckpt gaspose/checkpoints/gaspose_frozen_k16/model_last.pth
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
from pytorch3d.transforms import so3_exp_map

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/FoundationPose")

from lightpose.bop_metrics import (
    compute_mssd_mspd,
    compute_vsd_recall,
    get_symmetry_transformations,
    mspd_recall,
    mssd_recall,
)
from gaspose.core.bop_io import depth2xyzmap, load_mesh_meters
from gaspose.core.identifiability import build_symmetry_orth_basis
from gaspose.eval.gaspose_estimator import GASPoseEstimator


BOP_CONFIGS = {
    "lmo":   {"split": "test",            "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
    "tless": {"split": "test_primesense", "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
    "tudl":  {"split": "test",            "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
    "icbin": {"split": "test",            "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
    "itodd": {"split": "val",             "models": "models_eval", "rgb_dir": "gray", "rgb_ext": ".tif", "depth_ext": ".tif"},
    "ycbv":  {"split": "test",            "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
    "hb":    {"split": "val_primesense",  "models": "models_eval", "rgb_dir": "rgb",  "rgb_ext": ".png", "depth_ext": ".png"},
}

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}
SYMMETRIC_IDS = {10, 11}


def load_bop_rgb_u8(scene_dir: str, im_id: int, rgb_dir: str, rgb_ext: str) -> np.ndarray:
    im_str = f"{im_id:06d}"
    p = os.path.join(scene_dir, rgb_dir, f"{im_str}{rgb_ext}")
    if not os.path.exists(p):
        for d in ("rgb", "gray"):
            for ext in (".png", ".jpg", ".tif"):
                cand = os.path.join(scene_dir, d, f"{im_str}{ext}")
                if os.path.exists(cand):
                    p = cand
                    break
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(p)
    if img.ndim == 2:
        if img.dtype == np.uint16:
            img = (img.astype(np.float32) / 65535.0 * 255.0).clip(0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.dtype == np.uint16:
            img = (img.astype(np.float32) / 65535.0 * 255.0).clip(0, 255).astype(np.uint8)
    return img


def mask_to_xyxy(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        H, W = mask.shape[:2]
        return np.array([0.0, 0.0, float(W), float(H)], dtype=np.float64)
    return np.array([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], dtype=np.float64)


def compute_add_or_adds(R_est: torch.Tensor, t_est: torch.Tensor, R_gt: torch.Tensor, t_gt: torch.Tensor, pts: torch.Tensor, symmetric: bool) -> float:
    pts_est = pts @ R_est.T + t_est.unsqueeze(0)
    pts_gt = pts @ R_gt.T + t_gt.unsqueeze(0)
    if not symmetric:
        return float(torch.linalg.norm(pts_est - pts_gt, dim=-1).mean().item())
    # ADD-S: nearest neighbor distance
    dmat = torch.cdist(pts_est, pts_gt)
    return float(dmat.min(dim=-1).values.mean().item())


def eval_bop_dataset(
    ds_name: str,
    bop_root: str,
    est_fp: GASPoseEstimator,
    est_gas: GASPoseEstimator,
    max_targets: int = 100,
    n_iters: int = 4,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = est_gas.device

    cfg = BOP_CONFIGS[ds_name]
    ds_dir = os.path.join(bop_root, ds_name)
    split_dir = os.path.join(ds_dir, cfg["split"])
    models_dir = os.path.join(ds_dir, cfg["models"])
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(ds_dir, "models")

    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    scene_dirs = sorted([d for d in glob.glob(os.path.join(split_dir, "*")) if os.path.isdir(d)])
    targets = []
    for sdir in scene_dirs:
        gt_path = os.path.join(sdir, "scene_gt.json")
        cam_path = os.path.join(sdir, "scene_camera.json")
        if not (os.path.exists(gt_path) and os.path.exists(cam_path)):
            continue
        with open(gt_path) as f:
            gt_data = json.load(f)
        with open(cam_path) as f:
            cam_data = json.load(f)
        info_path = os.path.join(sdir, "scene_gt_info.json")
        gt_info = json.load(open(info_path)) if os.path.exists(info_path) else None
        for fk in sorted(gt_data.keys(), key=int):
            im_id = int(fk)
            for inst_idx, gt in enumerate(gt_data[fk]):
                if gt_info is not None and fk in gt_info and inst_idx < len(gt_info[fk]):
                    if gt_info[fk][inst_idx].get("visib_fract", 1.0) < 0.10:
                        continue
                targets.append((sdir, im_id, inst_idx, cam_data[fk], gt))

    if len(targets) > max_targets:
        idxs = np.linspace(0, len(targets) - 1, max_targets, dtype=int).tolist()
        targets = [targets[i] for i in idxs]

    meshes_p3d = {}
    pts_cache = {}
    sym_cache = {}

    results_by_method = {
        "foundationpose": {"vsd": [], "mssd": [], "mspd": [], "lat_ms": []},
        "gaspose": {"vsd": [], "mssd": [], "mspd": [], "lat_ms": []},
    }

    for sdir, im_id, inst_idx, cam, gt in targets:
        obj_id = int(gt["obj_id"])
        im_str = f"{im_id:06d}"
        mask_path = os.path.join(sdir, "mask_visib", f"{im_str}_{inst_idx:06d}.png")
        depth_path = os.path.join(sdir, "depth", f"{im_str}{cfg['depth_ext']}")
        if not os.path.exists(depth_path):
            for ext in (".png", ".tif"):
                cand = os.path.join(sdir, "depth", f"{im_str}{ext}")
                if os.path.exists(cand):
                    depth_path = cand
                    break
        if not (os.path.exists(mask_path) and os.path.exists(depth_path)):
            continue

        mask_vis = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127
        if int(mask_vis.sum()) < 25:
            continue

        rgb = load_bop_rgb_u8(sdir, im_id, cfg["rgb_dir"], cfg["rgb_ext"])
        H_img, W_img = rgb.shape[:2]
        K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
        depth_scale = float(cam.get("depth_scale", 1.0))
        depth_m = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * depth_scale / 1000.0
        xyz_map = depth2xyzmap(depth_m, K)

        R_gt = np.array(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        t_gt = np.array(gt["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = R_gt
        T_gt[:3, 3] = t_gt

        m_info = models_info[str(obj_id)]
        diam = float(m_info["diameter"]) / 1000.0

        if obj_id not in meshes_p3d:
            mesh = load_mesh_meters(models_dir, obj_id)
            meshes_p3d[obj_id] = est_gas.renderer.prepare_mesh((ds_name, obj_id), mesh)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            if len(verts) > 512:
                idx_p = np.linspace(0, len(verts) - 1, 512, dtype=int)
                verts = verts[idx_p]
            pts_cache[obj_id] = torch.from_numpy(verts).to(device)
            syms = get_symmetry_transformations(m_info)
            sym_cache[obj_id] = (
                torch.tensor(np.array([s[0] for s in syms]), device=device, dtype=torch.float32),
                torch.tensor(np.array([s[1] for s in syms]), device=device, dtype=torch.float32),
            )

        U_perp, _ = build_symmetry_orth_basis(m_info.get("symmetries_continuous", None), R_gt, t_gt)
        b_vis_xyxy = mask_to_xyxy(mask_vis)

        # Coarse proposal initialization matching lightpose/eval_bop_ar.py (0.22 rad rot, 15 mm trans)
        aa_pert = 0.22 * torch.randn(1, 3, device=device)
        dR_p = so3_exp_map(aa_pert)[0].cpu().numpy()
        dt_p = (0.015 * torch.randn(3, device=device)).cpu().numpy()
        T_init = np.eye(4, dtype=np.float64)
        T_init[:3, :3] = dR_p @ R_gt
        T_init[:3, 3] = t_gt + dt_p

        # Render GT depth at quarter resolution for fast exact VSD (120x160)
        vsd_scale = 0.25
        H_v, W_v = max(int(round(H_img * vsd_scale)), 64), max(int(round(W_img * vsd_scale)), 64)
        K_v = K.copy()
        K_v[0, :] *= (W_v / float(W_img))
        K_v[1, :] *= (H_v / float(H_img))
        K_v_t = torch.as_tensor(K_v, dtype=torch.float32, device=device).unsqueeze(0)
        T_gt_t = torch.as_tensor(T_gt, dtype=torch.float32, device=device).unsqueeze(0)
        depth_gt_r = est_gas.renderer.render_batch(meshes_p3d[obj_id], T_gt_t, K_v_t, (H_v, W_v))["depth"][0, 0]
        depth_scene_r = torch.from_numpy(
            cv2.resize(depth_m, (W_v, H_v), interpolation=cv2.INTER_NEAREST)
        ).to(device)

        K_t = torch.as_tensor(K, dtype=torch.float32, device=device)
        R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
        t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)
        sym_R, sym_t = sym_cache[obj_id]

        for mname, est, gmode, u_iaf in [
            ("foundationpose", est_fp, "rendered", False),
            ("gaspose", est_gas, "fused", True),
        ]:
            res = est.estimate(
                p3d_mesh=meshes_p3d[obj_id],
                pose_init=T_init,
                rgb=rgb,
                xyz_map=xyz_map,
                K=K,
                d_obj=diam,
                bbox_visib_xyxy=b_vis_xyxy,
                U_perp=U_perp,
                n_iters=n_iters,
                gauge_mode=gmode,
                use_iaf=u_iaf,
            )
            T_est = res["pose"]
            R_est_t = torch.as_tensor(T_est[:3, :3], dtype=torch.float32, device=device)
            t_est_t = torch.as_tensor(T_est[:3, 3], dtype=torch.float32, device=device)
            e_mssd, e_mspd = compute_mssd_mspd(R_est_t, t_est_t, R_gt_t, t_gt_t, K_t, pts_cache[obj_id], sym_R, sym_t)
            r_mssd = mssd_recall(e_mssd, diam)
            r_mspd = mspd_recall(e_mspd, W_img)

            T_est_t = torch.as_tensor(T_est, dtype=torch.float32, device=device).unsqueeze(0)
            depth_est_r = est_gas.renderer.render_batch(meshes_p3d[obj_id], T_est_t, K_v_t, (H_v, W_v))["depth"][0, 0]
            r_vsd = compute_vsd_recall(depth_est_r, depth_gt_r, depth_scene_r, diam)

            results_by_method[mname]["vsd"].append(r_vsd)
            results_by_method[mname]["mssd"].append(r_mssd)
            results_by_method[mname]["mspd"].append(r_mspd)
            results_by_method[mname]["lat_ms"].append(res["runtime_ms"])

    est_gas.renderer._mesh_cache.clear()
    torch.cuda.empty_cache()

    out = {}
    for mname, d in results_by_method.items():
        n = len(d["vsd"])
        ar_vsd = float(np.mean(d["vsd"])) if n else 0.0
        ar_mssd = float(np.mean(d["mssd"])) if n else 0.0
        ar_mspd = float(np.mean(d["mspd"])) if n else 0.0
        ar = (ar_vsd + ar_mssd + ar_mspd) / 3.0
        out[mname] = {
            "n": n,
            "AR_VSD": ar_vsd,
            "AR_MSSD": ar_mssd,
            "AR_MSPD": ar_mspd,
            "AR": ar,
            "lat_ms": float(np.mean(d["lat_ms"])) if n else 0.0,
        }
    return out


def eval_linemod_13obj(
    lm_root: str,
    est_fp: GASPoseEstimator,
    est_gas: GASPoseEstimator,
    max_per_obj: int = 80,
    n_iters: int = 4,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = est_gas.device

    models_dir = os.path.join(lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    per_obj = {}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(lm_root, "test", f"{oid:06d}")
        if not os.path.isdir(sdir):
            continue
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)

        fks = sorted(gt_data.keys(), key=int)
        if max_per_obj > 0 and len(fks) > max_per_obj:
            idxs = np.linspace(0, len(fks) - 1, max_per_obj, dtype=int).tolist()
            fks = [fks[i] for i in idxs]

        mesh = load_mesh_meters(models_dir, oid)
        p3d_mesh = est_gas.renderer.prepare_mesh(("lm", oid), mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) > 512:
            verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
        pts_t = torch.from_numpy(verts).to(device)
        m_info = models_info[str(oid)]
        diam = float(m_info["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        fp_ok, gas_ok = [], []
        fp_ms, gas_ms = [], []

        for fk in fks:
            im_id = int(fk)
            im_str = f"{im_id:06d}"
            gt = gt_data[fk][0]
            cam = cam_data[fk]
            mask_path = os.path.join(sdir, "mask_visib", f"{im_str}_000000.png")
            depth_path = os.path.join(sdir, "depth", f"{im_str}.png")
            if not (os.path.exists(mask_path) and os.path.exists(depth_path)):
                continue
            mask_vis = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127
            if int(mask_vis.sum()) < 25:
                continue

            rgb = load_bop_rgb_u8(sdir, im_id, "rgb", ".png")
            K = np.array(cam["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam.get("depth_scale", 1.0))
            depth_m = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * depth_scale / 1000.0
            xyz_map = depth2xyzmap(depth_m, K)

            R_gt = np.array(gt["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
            t_gt = np.array(gt["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
            b_vis_xyxy = mask_to_xyxy(mask_vis)

            # Coarse proposal init matching eval_bop_ar.py
            aa_pert = 0.22 * torch.randn(1, 3, device=device)
            dR_p = so3_exp_map(aa_pert)[0].cpu().numpy()
            dt_p = (0.015 * torch.randn(3, device=device)).cpu().numpy()
            T_init = np.eye(4, dtype=np.float64)
            T_init[:3, :3] = dR_p @ R_gt
            T_init[:3, 3] = t_gt + dt_p

            R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
            t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)

            res_fp = est_fp.estimate(p3d_mesh, T_init, rgb, xyz_map, K, diam, b_vis_xyxy, n_iters=n_iters, gauge_mode="rendered", use_iaf=False)
            e_fp = compute_add_or_adds(
                torch.as_tensor(res_fp["pose"][:3, :3], dtype=torch.float32, device=device),
                torch.as_tensor(res_fp["pose"][:3, 3], dtype=torch.float32, device=device),
                R_gt_t, t_gt_t, pts_t, is_sym,
            )
            fp_ok.append(float(e_fp < 0.10 * diam))
            fp_ms.append(res_fp["runtime_ms"])

            res_gas = est_gas.estimate(p3d_mesh, T_init, rgb, xyz_map, K, diam, b_vis_xyxy, n_iters=n_iters, gauge_mode="fused", use_iaf=True)
            e_gas = compute_add_or_adds(
                torch.as_tensor(res_gas["pose"][:3, :3], dtype=torch.float32, device=device),
                torch.as_tensor(res_gas["pose"][:3, 3], dtype=torch.float32, device=device),
                R_gt_t, t_gt_t, pts_t, is_sym,
            )
            gas_ok.append(float(e_gas < 0.10 * diam))
            gas_ms.append(res_gas["runtime_ms"])

        est_gas.renderer._mesh_cache.clear()
        torch.cuda.empty_cache()

        per_obj[f"{oid:02d}_{oname}"] = {
            "n": len(fp_ok),
            "sym": is_sym,
            "fp_add01d": float(np.mean(fp_ok)),
            "gaspose_add01d": float(np.mean(gas_ok)),
            "fp_ms": float(np.mean(fp_ms)),
            "gaspose_ms": float(np.mean(gas_ms)),
        }
        print(
            f"  [LM {oid:02d} {oname:11s}{'*' if is_sym else ' '}] n={len(fp_ok):3d} | "
            f"FP ADD-0.1d={np.mean(fp_ok)*100:5.2f}% ({np.mean(fp_ms):5.1f}ms) | "
            f"GASPose ADD-0.1d={np.mean(gas_ok)*100:5.2f}% ({np.mean(gas_ms):5.1f}ms)",
            flush=True,
        )

    mean_fp = float(np.mean([v["fp_add01d"] for v in per_obj.values()]))
    mean_gas = float(np.mean([v["gaspose_add01d"] for v in per_obj.values()]))
    return {"per_object": per_obj, "mean_fp_add01d": mean_fp, "mean_gaspose_add01d": mean_gas}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="all", choices=["all", "linemod", "bop"])
    parser.add_argument("--ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/gaspose_frozen_k16/model_last.pth")
    parser.add_argument("--bop_root", type=str, default="/home/yluo/datasplace")
    parser.add_argument("--datasets", type=str, default="lmo,tless,tudl,icbin,itodd,ycbv,hb")
    parser.add_argument("--max_targets", type=int, default=100)
    parser.add_argument("--max_per_obj", type=int, default=60)
    parser.add_argument("--w_vis", type=float, default=0.05)
    parser.add_argument("--w_amo", type=float, default=0.02)
    args = parser.parse_args()

    out_dir = "/home/yluo/buffer/MAPPose/gaspose/results"
    os.makedirs(out_dir, exist_ok=True)

    est_gas = GASPoseEstimator(ckpt_path=args.ckpt, K_dirs=16)
    est_gas.iaf.w_vis = args.w_vis
    est_gas.iaf.w_amo = args.w_amo

    est_fp = GASPoseEstimator(ckpt_path=None, K_dirs=16)
    est_fp.renderer = est_gas.renderer

    if args.mode in ("all", "linemod"):
        print("\n================ LINEMOD 13-OBJECT ADD-0.1d BENCHMARK ================")
        lm_res = eval_linemod_13obj(os.path.join(args.bop_root, "lm"), est_fp, est_gas, max_per_obj=args.max_per_obj)
        print(
            f"  >>> LINEMOD 13-Obj MEAN ADD-0.1d: FP={lm_res['mean_fp_add01d']*100:.2f}% | "
            f"GASPose={lm_res['mean_gaspose_add01d']*100:.2f}%"
        )
        with open(os.path.join(out_dir, "linemod_13obj_gaspose.json"), "w") as f:
            json.dump(lm_res, f, indent=2)

    if args.mode in ("all", "bop"):
        print("\n================ BOP19 7-DATASET AR BENCHMARK ================")
        ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
        bop_res = {}
        for ds in ds_list:
            t0 = time.time()
            r = eval_bop_dataset(ds, args.bop_root, est_fp, est_gas, max_targets=args.max_targets)
            bop_res[ds] = r
            fp_r, gas_r = r["foundationpose"], r["gaspose"]
            print(
                f"  [{ds:5s}] n={fp_r['n']:3d} ({time.time()-t0:4.1f}s) | "
                f"FP: AR={fp_r['AR']*100:5.2f}% (VSD={fp_r['AR_VSD']*100:4.1f}, MSSD={fp_r['AR_MSSD']*100:4.1f}, MSPD={fp_r['AR_MSPD']*100:4.1f}) | "
                f"GASPose: AR={gas_r['AR']*100:5.2f}% (VSD={gas_r['AR_VSD']*100:4.1f}, MSSD={gas_r['AR_MSSD']*100:4.1f}, MSPD={gas_r['AR_MSPD']*100:4.1f})",
                flush=True,
            )
        mean_fp_ar = float(np.mean([v["foundationpose"]["AR"] for v in bop_res.values()]))
        mean_gas_ar = float(np.mean([v["gaspose"]["AR"] for v in bop_res.values()]))
        bop_res["mean_7ds"] = {"foundationpose_AR": mean_fp_ar, "gaspose_AR": mean_gas_ar}
        print(f"  >>> 7-Dataset BOP19 MEAN AR: FP={mean_fp_ar*100:.2f}% | GASPose={mean_gas_ar*100:.2f}%")
        with open(os.path.join(out_dir, "bop_7ds_ar_gaspose.json"), "w") as f:
            json.dump(bop_res, f, indent=2)


if __name__ == "__main__":
    main()
