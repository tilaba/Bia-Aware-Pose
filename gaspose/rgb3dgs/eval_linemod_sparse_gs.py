"""
Evaluate trained UncertaintyGatedGSRefineNet (RelGate + ResAdapter) on LINEMOD 13 objects (1-in-10)
with N=4 (or N=8) RGB-only reference views, supporting both:
  - Full 80-pose Fibonacci mode (--prune none)
  - Fast Coarse-to-Fine Pruning (--prune 80,24,12,8,8)
Compares directly against the vanilla FoundationPose baseline (N=4: 82.12%, N=8: 90.04%).
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import depth2xyzmap, load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    select_uniform_ref_indices,
)
from gaspose.rgb3dgs.sparse_gs_refiner import SparseGSPosePipeline

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}
SYMMETRIC_IDS = {10, 11}


def compute_add_or_adds(R_est, t_est, R_gt, t_gt, pts_t, symmetric: bool) -> float:
    pts_est = pts_t @ R_est.T + t_est.unsqueeze(0)
    pts_gt = pts_t @ R_gt.T + t_gt.unsqueeze(0)
    if not symmetric:
        return float(torch.linalg.norm(pts_est - pts_gt, dim=-1).mean().item())
    return float(torch.cdist(pts_est, pts_gt).min(dim=-1).values.mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/sparse_gs_gated_joint_full/model_best.pth")
    parser.add_argument("--scorer_ckpt", type=str, default=None)
    parser.add_argument("--z_min_prune", type=float, default=0.35, help="OneViewAll vertical pose pruning threshold z >= z_min")
    parser.add_argument("--n_views", type=int, default=40)
    parser.add_argument("--inplane_step", type=int, default=180)
    parser.add_argument("--n_ref", type=int, default=4)
    parser.add_argument("--fit_iters", type=int, default=500)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--n_iters", type=int, default=5)
    parser.add_argument("--prune", type=str, default="none", help="Comma-separated schedule or 'none'")
    args = parser.parse_args()

    prune_sched = None if args.prune.lower() == "none" else tuple(int(x) for x in args.prune.split(","))
    device = torch.device("cuda")
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    scr_ckpt = args.scorer_ckpt if args.scorer_ckpt is not None else args.ckpt
    pipeline = SparseGSPosePipeline(
        gated_ckpt=args.ckpt,
        scorer_ckpt=scr_ckpt,
        z_min_prune=args.z_min_prune,
        n_views=args.n_views,
        inplane_step_deg=args.inplane_step,
        device="cuda",
    )
    tag = f"n{args.n_ref}_s{args.frame_stride}_z{int(args.z_min_prune*100)}_p{len(pipeline.rot_grid)}"
    print(f"\n================ SPARSE-GS GATED ({tag}, poses={len(pipeline.rot_grid)}, ckpt={os.path.basename(args.ckpt)}) ================")

    summary = {"n_ref": args.n_ref, "prune": prune_sched, "ckpt": args.ckpt, "per_object": {}}
    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        if not os.path.isdir(sdir):
            continue
        with open(os.path.join(sdir, "scene_gt.json")) as f:
            gt_data = json.load(f)
        with open(os.path.join(sdir, "scene_camera.json")) as f:
            cam_data = json.load(f)

        fks = sorted(gt_data.keys(), key=int)
        R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = []
        for idx in ref_idxs:
            fk = fks[idx]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
            K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all[idx], "K": K})

        t_fit0 = time.time()
        gs_obj = SparseRGB3DGSObject(device="cuda")
        gs_obj.fit_from_rgb_views(ref_views, iters=args.fit_iters)
        fit_sec = time.time() - t_fit0

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) > 512:
            verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
        pts_t = torch.from_numpy(verts).to(device)
        diam_gt = float(models_info[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        test_idxs = [i for i in range(len(fks)) if i not in ref_set]
        if args.frame_stride > 1:
            test_idxs = test_idxs[:: args.frame_stride]

        add_ok, rot_list, tr_list, ms_list = [], [], [], []
        for f_i, idx in enumerate(test_idxs):
            fk = fks[idx]
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
            depth_raw = cv2.imread(os.path.join(sdir, "depth", f"{im_str}.png"), cv2.IMREAD_UNCHANGED)
            K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(cam_data[fk].get("depth_scale", 1.0))
            depth_m = depth_raw.astype(np.float32) * depth_scale / 1000.0
            xyz_map = depth2xyzmap(depth_m, K)

            R_gt, t_gt = R_all[idx], t_all[idx]
            R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
            t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)

            t0 = time.perf_counter()
            out = pipeline.estimate_pose(gs_obj, rgb, msk, K, xyz_map, n_iters=args.n_iters, prune_schedule=prune_sched)
            ms = (time.perf_counter() - t0) * 1000.0

            T_est = out["pose"]
            e_add = compute_add_or_adds(
                torch.as_tensor(T_est[:3, :3], dtype=torch.float32, device=device),
                torch.as_tensor(T_est[:3, 3], dtype=torch.float32, device=device),
                R_gt_t, t_gt_t, pts_t, is_sym,
            )
            dR = T_est[:3, :3] @ R_gt.T
            rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
            tr_mm = float(np.linalg.norm(T_est[:3, 3] - t_gt) * 1000.0)

            add_ok.append(float(e_add < 0.10 * diam_gt))
            rot_list.append(rot_deg)
            tr_list.append(tr_mm)
            ms_list.append(ms)
            if len(test_idxs) > 200 and (f_i + 1) % 300 == 0:
                print(
                    f"    [{oid:02d} {oname}] {f_i+1}/{len(test_idxs)} | "
                    f"ADD-0.1d={np.mean(add_ok)*100:.2f}% ({np.mean(tr_list):.1f}mm, {np.mean(ms_list):.0f}ms)",
                    flush=True,
                )

        obj_res = {
            "n_test": len(test_idxs),
            "fit_sec": fit_sec,
            "add01d": float(np.mean(add_ok)),
            "tr_mm": float(np.mean(tr_list)),
            "rot_deg": float(np.mean(rot_list)),
            "ms": float(np.mean(ms_list)),
        }
        summary["per_object"][f"{oid:02d}_{oname}"] = obj_res
        print(
            f"  [{oid:02d} {oname:11s}{'*' if is_sym else ' '}] n={len(test_idxs):4d} fit={fit_sec:.1f}s | "
            f"ADD-0.1d={obj_res['add01d']*100:6.2f}% ({obj_res['tr_mm']:4.1f}mm, {obj_res['rot_deg']:4.1f}deg, {obj_res['ms']:5.0f}ms)",
            flush=True,
        )
        out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/linemod_sparse_gs_gated_{tag}.json"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    mean_add = float(np.mean([v["add01d"] for v in summary["per_object"].values()]))
    mean_tr = float(np.mean([v["tr_mm"] for v in summary["per_object"].values()]))
    mean_rot = float(np.mean([v["rot_deg"] for v in summary["per_object"].values()]))
    mean_ms = float(np.mean([v["ms"] for v in summary["per_object"].values()]))
    summary["mean"] = {"add01d": mean_add, "tr_mm": mean_tr, "rot_deg": mean_rot, "ms": mean_ms}
    print(f"\n  >>> MEAN ({tag}): ADD-0.1d={mean_add*100:.2f}% ({mean_tr:.1f}mm, {mean_rot:.1f}deg, {mean_ms:.0f}ms)")

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/linemod_sparse_gs_gated_{tag}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
