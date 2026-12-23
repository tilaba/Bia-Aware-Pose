"""
Strictly Fair Benchmark Evaluation on LINEMOD (13 objects) and LM-O (8 occluded objects):
  Compares under IDENTICAL sparse 3DGS objects, IDENTICAL test frames, and IDENTICAL candidate pose grids:
    1. baseline  : Vanilla pretrained FoundationPose RefineNet + ScoreNet (zero-init identity)
    2. v1_gated  : Prior UncertaintyGatedGSRefineNet ([0.5, 1.5] gate, 3-ch cue, no delta supervision)
    3. v2_theory : New TheoryGSRefineNet ((0, 1.5) gate, 6-ch geo+signed cue, delta+w* supervision, ray+N_ref adapter)
  Reports ADD(-S)-0.1d, ADD-S-0.1d, mean & median translation (mm), mean & median rotation (deg), and latency (ms).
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
from gaspose.rgb3dgs.theory_gs_refiner import TheoryGSPosePipeline

LINEMOD_OBJECTS = {
    1: "ape", 2: "benchvise", 4: "camera", 5: "can", 6: "cat",
    8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher",
    13: "iron", 14: "lamp", 15: "phone",
}
LMO_OBJECTS = {1: "ape", 5: "can", 6: "cat", 8: "driller", 9: "duck", 10: "eggbox", 11: "glue", 12: "holepuncher"}
SYMMETRIC_IDS = {10, 11}


def compute_add_and_adds(R_est, t_est, R_gt, t_gt, pts_t):
    pts_est = pts_t @ R_est.T + t_est.unsqueeze(0)
    pts_gt = pts_t @ R_gt.T + t_gt.unsqueeze(0)
    e_add = float(torch.linalg.norm(pts_est - pts_gt, dim=-1).mean().item())
    e_adds = float(torch.cdist(pts_est, pts_gt).min(dim=-1).values.mean().item())
    return e_add, e_adds


def build_pipeline(method: str, ckpt: str, z_min_prune: float, n_views: int, inplane_step: int):
    if method == "baseline":
        return TheoryGSPosePipeline(
            ckpt_path=None, z_min_prune=z_min_prune, n_views=n_views, inplane_step_deg=inplane_step, device="cuda"
        )
    elif method == "v1_gated":
        return SparseGSPosePipeline(
            gated_ckpt=ckpt, scorer_ckpt=ckpt, z_min_prune=z_min_prune, n_views=n_views, inplane_step_deg=inplane_step, device="cuda"
        )
    elif method == "v2_theory":
        return TheoryGSPosePipeline(
            ckpt_path=ckpt, z_min_prune=z_min_prune, n_views=n_views, inplane_step_deg=inplane_step, device="cuda"
        )
    else:
        raise ValueError(f"Unknown method: {method}")


def reconstruct_lm_3dgs(lm_root: str, oid: int, n_ref: int, fit_iters: int):
    sdir = os.path.join(lm_root, "test", f"{oid:06d}")
    with open(os.path.join(sdir, "scene_gt.json")) as f:
        gt_data = json.load(f)
    with open(os.path.join(sdir, "scene_camera.json")) as f:
        cam_data = json.load(f)
    fks = sorted(gt_data.keys(), key=int)
    R_all = [np.array(gt_data[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
    t_all = [np.array(gt_data[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

    ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=n_ref)
    ref_views = []
    for idx in ref_idxs:
        fk = fks[idx]
        im_str = f"{int(fk):06d}"
        rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
        msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_str}_000000.png"), cv2.IMREAD_GRAYSCALE) > 127
        K = np.array(cam_data[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
        ref_views.append({"rgb": rgb, "mask": msk, "R": R_all[idx], "t": t_all[idx], "K": K})

    t0 = time.time()
    gs_obj = SparseRGB3DGSObject(device="cuda")
    gs_obj.fit_from_rgb_views(ref_views, iters=fit_iters)
    fit_sec = time.time() - t0
    return gs_obj, fit_sec, set(ref_idxs), sdir, fks, gt_data, cam_data, R_all, t_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="lm", choices=["lm", "lmo"])
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--lmo_root", type=str, default="/home/yluo/datasplace/lmo")
    parser.add_argument("--methods", type=str, default="baseline,v1_gated,v2_theory")
    parser.add_argument("--v1_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/sparse_gs_gated_joint_full/model_best.pth")
    parser.add_argument("--v2_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/theory_gs_v1/model_best.pth")
    parser.add_argument("--n_ref", type=int, default=4)
    parser.add_argument("--fit_iters", type=int, default=400)
    parser.add_argument("--z_min_prune", type=float, default=0.25)
    parser.add_argument("--n_views", type=int, default=40)
    parser.add_argument("--inplane_step", type=int, default=180)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--n_iters", type=int, default=5)
    parser.add_argument("--prune", type=str, default="none")
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    prune_sched = None if args.prune.lower() == "none" else tuple(int(x) for x in args.prune.split(","))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    device = torch.device("cuda")

    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    pipelines = {}
    for m in methods:
        ck = args.v1_ckpt if m == "v1_gated" else (args.v2_ckpt if m == "v2_theory" else None)
        pipelines[m] = build_pipeline(m, ck, args.z_min_prune, args.n_views, args.inplane_step)

    n_poses = len(pipelines[methods[0]].rot_grid)
    print(
        f"\n================ FAIR EVAL [{args.dataset.upper()}] N_ref={args.n_ref}, "
        f"poses={n_poses}, prune={prune_sched}, stride={args.frame_stride} ================",
        flush=True,
    )

    summary = {
        "dataset": args.dataset, "n_ref": args.n_ref, "n_poses": n_poses,
        "z_min_prune": args.z_min_prune, "prune": prune_sched, "frame_stride": args.frame_stride,
        "methods": {m: {"per_object": {}} for m in methods},
    }

    if args.dataset == "lm":
        for oid, oname in LINEMOD_OBJECTS.items():
            gs_obj, fit_sec, ref_set, sdir, fks, gt_data, cam_data, R_all, t_all = reconstruct_lm_3dgs(
                args.lm_root, oid, args.n_ref, args.fit_iters
            )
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

            stats = {m: {"add": [], "adds": [], "rot": [], "tr": [], "ms": []} for m in methods}
            for idx in test_idxs:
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

                for m in methods:
                    t0 = time.perf_counter()
                    out = pipelines[m].estimate_pose(
                        gs_obj, rgb, msk, K, xyz_map, n_iters=args.n_iters, prune_schedule=prune_sched
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    T_est = out["pose"]
                    e_add, e_adds = compute_add_and_adds(
                        torch.as_tensor(T_est[:3, :3], dtype=torch.float32, device=device),
                        torch.as_tensor(T_est[:3, 3], dtype=torch.float32, device=device),
                        R_gt_t, t_gt_t, pts_t,
                    )
                    e_metric = e_adds if is_sym else e_add
                    dR = T_est[:3, :3] @ R_gt.T
                    rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
                    tr_mm = float(np.linalg.norm(T_est[:3, 3] - t_gt) * 1000.0)
                    stats[m]["add"].append(float(e_metric < 0.10 * diam_gt))
                    stats[m]["adds"].append(float(e_adds < 0.10 * diam_gt))
                    stats[m]["rot"].append(rot_deg)
                    stats[m]["tr"].append(tr_mm)
                    stats[m]["ms"].append(ms)

            line = f"  [{oid:02d} {oname:11s}{'*' if is_sym else ' '}] n={len(test_idxs):4d} |"
            for m in methods:
                s = stats[m]
                obj_res = {
                    "n_test": len(test_idxs), "fit_sec": fit_sec,
                    "add01d": float(np.mean(s["add"])), "adds01d": float(np.mean(s["adds"])),
                    "tr_mean_mm": float(np.mean(s["tr"])), "tr_med_mm": float(np.median(s["tr"])),
                    "rot_mean_deg": float(np.mean(s["rot"])), "rot_med_deg": float(np.median(s["rot"])),
                    "ms": float(np.mean(s["ms"])),
                }
                summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = obj_res
                line += f" {m}:{obj_res['add01d']*100:5.1f}%({obj_res['tr_med_mm']:4.1f}mm,{obj_res['rot_med_deg']:4.1f}°) |"
            print(line, flush=True)

    else:  # LM-O occluded benchmark!
        # Step 1: Reconstruct 8 LM-O objects from unoccluded LINEMOD N_ref RGB reference views
        gs_bank, pts_bank, diam_bank = {}, {}, {}
        for oid, oname in LMO_OBJECTS.items():
            gs_obj, fit_sec, *_ = reconstruct_lm_3dgs(args.lm_root, oid, args.n_ref, args.fit_iters)
            gs_bank[oid] = gs_obj
            mesh = load_mesh_meters(models_dir, oid)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            if len(verts) > 512:
                verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
            pts_bank[oid] = torch.from_numpy(verts).to(device)
            diam_bank[oid] = float(models_info[str(oid)]["diameter"]) / 1000.0
        print(f"  [LM-O] Reconstructed 8 sparse 3DGS objects from LINEMOD N_ref={args.n_ref} RGB views.", flush=True)

        lmo_sdir = os.path.join(args.lmo_root, "test", "000002")
        with open(os.path.join(lmo_sdir, "scene_gt.json")) as f:
            lmo_gt = json.load(f)
        with open(os.path.join(lmo_sdir, "scene_gt_info.json")) as f:
            lmo_info = json.load(f)
        with open(os.path.join(lmo_sdir, "scene_camera.json")) as f:
            lmo_cam = json.load(f)

        fks = sorted(lmo_gt.keys(), key=int)
        if args.frame_stride > 1:
            fks = fks[:: args.frame_stride]

        stats_obj = {oid: {m: {"add": [], "adds": [], "rot": [], "tr": [], "ms": []} for m in methods} for oid in LMO_OBJECTS}
        for fk in fks:
            im_str = f"{int(fk):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(lmo_sdir, "rgb", f"{im_str}.png")), cv2.COLOR_BGR2RGB)
            depth_raw = cv2.imread(os.path.join(lmo_sdir, "depth", f"{im_str}.png"), cv2.IMREAD_UNCHANGED)
            K = np.array(lmo_cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            depth_scale = float(lmo_cam[fk].get("depth_scale", 1.0))
            depth_m = depth_raw.astype(np.float32) * depth_scale / 1000.0
            xyz_map = depth2xyzmap(depth_m, K)

            for inst_i, ann in enumerate(lmo_gt[fk]):
                oid = int(ann["obj_id"])
                if oid not in LMO_OBJECTS:
                    continue
                visib_fract = float(lmo_info[fk][inst_i].get("visib_fract", 0.0))
                if visib_fract < 0.10:
                    continue
                msk_path = os.path.join(lmo_sdir, "mask_visib", f"{im_str}_{inst_i:06d}.png")
                if not os.path.exists(msk_path):
                    continue
                msk = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE) > 127
                if int(msk.sum()) < 50:
                    continue

                R_gt = np.array(ann["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
                t_gt = np.array(ann["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0
                R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
                t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)
                is_sym = oid in SYMMETRIC_IDS

                for m in methods:
                    t0 = time.perf_counter()
                    out = pipelines[m].estimate_pose(
                        gs_bank[oid], rgb, msk, K, xyz_map, n_iters=args.n_iters, prune_schedule=prune_sched
                    )
                    ms = (time.perf_counter() - t0) * 1000.0
                    T_est = out["pose"]
                    e_add, e_adds = compute_add_and_adds(
                        torch.as_tensor(T_est[:3, :3], dtype=torch.float32, device=device),
                        torch.as_tensor(T_est[:3, 3], dtype=torch.float32, device=device),
                        R_gt_t, t_gt_t, pts_bank[oid],
                    )
                    e_metric = e_adds if is_sym else e_add
                    dR = T_est[:3, :3] @ R_gt.T
                    rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
                    tr_mm = float(np.linalg.norm(T_est[:3, 3] - t_gt) * 1000.0)
                    stats_obj[oid][m]["add"].append(float(e_metric < 0.10 * diam_bank[oid]))
                    stats_obj[oid][m]["adds"].append(float(e_adds < 0.10 * diam_bank[oid]))
                    stats_obj[oid][m]["rot"].append(rot_deg)
                    stats_obj[oid][m]["tr"].append(tr_mm)
                    stats_obj[oid][m]["ms"].append(ms)

        for oid, oname in LMO_OBJECTS.items():
            line = f"  [{oid:02d} {oname:11s}{'*' if oid in SYMMETRIC_IDS else ' '}] n={len(stats_obj[oid][methods[0]]['add']):4d} |"
            for m in methods:
                s = stats_obj[oid][m]
                if len(s["add"]) == 0:
                    continue
                obj_res = {
                    "n_test": len(s["add"]),
                    "add01d": float(np.mean(s["add"])), "adds01d": float(np.mean(s["adds"])),
                    "tr_mean_mm": float(np.mean(s["tr"])), "tr_med_mm": float(np.median(s["tr"])),
                    "rot_mean_deg": float(np.mean(s["rot"])), "rot_med_deg": float(np.median(s["rot"])),
                    "ms": float(np.mean(s["ms"])),
                }
                summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = obj_res
                line += f" {m}:{obj_res['add01d']*100:5.1f}%({obj_res['tr_med_mm']:4.1f}mm,{obj_res['rot_med_deg']:4.1f}°) |"
            print(line, flush=True)

    print("\n================ OVERALL MEAN SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mean_res = {
            "add01d": float(np.mean([v["add01d"] for v in vals])),
            "adds01d": float(np.mean([v["adds01d"] for v in vals])),
            "tr_mean_mm": float(np.mean([v["tr_mean_mm"] for v in vals])),
            "tr_med_mm": float(np.mean([v["tr_med_mm"] for v in vals])),
            "rot_mean_deg": float(np.mean([v["rot_mean_deg"] for v in vals])),
            "rot_med_deg": float(np.mean([v["rot_med_deg"] for v in vals])),
            "ms": float(np.mean([v["ms"] for v in vals])),
        }
        summary["methods"][m]["mean"] = mean_res
        print(
            f"  {m:10s} | ADD(-S)-0.1d={mean_res['add01d']*100:6.2f}% | ADD-S={mean_res['adds01d']*100:6.2f}% | "
            f"tr={mean_res['tr_mean_mm']:5.2f}mm (med {mean_res['tr_med_mm']:4.2f}mm) | "
            f"rot={mean_res['rot_mean_deg']:5.2f}° (med {mean_res['rot_med_deg']:4.2f}°) | {mean_res['ms']:5.1f}ms",
            flush=True,
        )

    tag_str = f"_{args.tag}" if args.tag else ""
    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/fair_{args.dataset}_n{args.n_ref}_p{n_poses}_s{args.frame_stride}{tag_str}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved fair evaluation summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
