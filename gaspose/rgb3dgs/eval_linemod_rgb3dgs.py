"""
Evaluate Sparse-View (4 or 8 RGB views, NO CAD, NO ref depth) 3DGS + FoundationPose on LINEMOD.
Compares:
  - 3DGS-rendered depth accuracy (MAE vs sensor depth on held-out test frames)
  - 6D Pose ADD(-S)-0.1d & 5cm5deg under 3 query modes:
      1. rgb_only     (pure RGB query, xyzB=0)
      2. pseudo_depth (pure RGB query + 3DGS-rendered depth proxy!)
      3. rgbd_oracle  (3DGS model from RGB views + real sensor query depth)

Usage:
  python gaspose/rgb3dgs/eval_linemod_rgb3dgs.py --n_ref 8 --max_test 30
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
from gaspose.rgb3dgs.fp_rgb3dgs_pipeline import RGB3DGSFoundationPose
from gaspose.rgb3dgs.reconstructor_3dgs import (
    SparseRGB3DGSObject,
    select_uniform_ref_indices,
)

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
    parser.add_argument("--n_ref", type=int, default=8, help="Number of uniformly sampled RGB reference views (e.g. 4 or 8)")
    parser.add_argument("--fit_iters", type=int, default=250)
    parser.add_argument("--max_test", type=int, default=0)
    parser.add_argument("--frame_stride", type=int, default=1, help="Sample 1 every frame_stride test frames (e.g. 10)")
    parser.add_argument("--top_k", type=int, default=12)
    parser.add_argument("--n_iters", type=int, default=5)
    parser.add_argument("--modes", type=str, default="rgbd_oracle")
    parser.add_argument("--obj_ids", type=str, default="1,2,4,5,6,8,9,10,11,12,13,14,15")
    args = parser.parse_args()

    device = torch.device("cuda")
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        models_info = json.load(f)

    pipeline = RGB3DGSFoundationPose(device="cuda")
    obj_list = [int(x) for x in args.obj_ids.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    print(f"\n================ LINEMOD {args.n_ref}-VIEW RGB-ONLY 3DGS + FOUNDATIONPOSE ================")
    summary = {"n_ref": args.n_ref, "per_object": {}}

    for oid in obj_list:
        oname = LINEMOD_OBJECTS.get(oid, f"obj{oid}")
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

        # 1. Select N_ref uniformly distributed RGB-only reference views (NO depth!)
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

        # 2. Reconstruct 3DGS from the N_ref RGB views ONLY
        t_fit0 = time.time()
        gs_obj = SparseRGB3DGSObject(device="cuda")
        fit_info = gs_obj.fit_from_rgb_views(ref_views, iters=args.fit_iters)
        fit_sec = time.time() - t_fit0

        # Load CAD mesh ONLY for ground-truth ADD(-S)-0.1d evaluation!
        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        if len(verts) > 512:
            verts = verts[np.linspace(0, len(verts) - 1, 512, dtype=int)]
        pts_t = torch.from_numpy(verts).to(device)
        diam_gt = float(models_info[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        # 3. Evaluate on disjoint held-out test frames (frame_stride > 1 for 1-in-K sampling)
        test_idxs = [i for i in range(len(fks)) if i not in ref_set]
        if args.frame_stride > 1:
            test_idxs = test_idxs[:: args.frame_stride]
        if args.max_test > 0 and len(test_idxs) > args.max_test:
            sel = np.linspace(0, len(test_idxs) - 1, args.max_test, dtype=int).tolist()
            test_idxs = [test_idxs[i] for i in sel]

        depth_maes_mm = []
        res_m = {m: {"add_ok": [], "rot_deg": [], "tr_mm": [], "ms": []} for m in modes}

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
            T_gt = np.eye(4, dtype=np.float32)
            T_gt[:3, :3], T_gt[:3, 3] = R_gt, t_gt

            # Measure 3DGS-rendered depth accuracy on up to 50 evenly spaced frames per object
            d_stride = max(len(test_idxs) // 50, 1)
            if f_i % d_stride == 0:
                H_img, W_img = depth_m.shape
                K_half = K.copy()
                K_half[0, :] *= 0.25
                K_half[1, :] *= 0.25
                ren_gt = gs_obj.render_batch(
                    torch.from_numpy(T_gt).unsqueeze(0).to(device),
                    torch.from_numpy(K_half.astype(np.float32)).unsqueeze(0).to(device),
                    out_size=(H_img // 4, W_img // 4),
                )
                d_gs = ren_gt["depth"][0, 0].cpu().numpy()
                d_gt = cv2.resize(depth_m, (W_img // 4, H_img // 4), interpolation=cv2.INTER_NEAREST)
                m_gt = cv2.resize(msk.astype(np.uint8), (W_img // 4, H_img // 4), interpolation=cv2.INTER_NEAREST) > 0
                valid_d = m_gt & (d_gs > 0.05) & (d_gt > 0.05)
                if int(valid_d.sum()) > 10:
                    depth_maes_mm.append(float(np.abs(d_gs[valid_d] - d_gt[valid_d]).mean() * 1000.0))

            R_gt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
            t_gt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)

            for m in modes:
                t0 = time.perf_counter()
                out = pipeline.estimate_pose(
                    gs_obj, rgb, msk, K,
                    query_xyz=xyz_map if m == "rgbd_oracle" else None,
                    mode=m,
                    top_k=args.top_k,
                    n_iters=args.n_iters,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                T_est = out["pose"]
                R_est_t = torch.as_tensor(T_est[:3, :3], dtype=torch.float32, device=device)
                t_est_t = torch.as_tensor(T_est[:3, 3], dtype=torch.float32, device=device)
                e_add = compute_add_or_adds(R_est_t, t_est_t, R_gt_t, t_gt_t, pts_t, is_sym)
                dR = T_est[:3, :3] @ R_gt.T
                rot_deg = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
                tr_mm = float(np.linalg.norm(T_est[:3, 3] - t_gt) * 1000.0)

                res_m[m]["add_ok"].append(float(e_add < 0.10 * diam_gt))
                res_m[m]["rot_deg"].append(rot_deg)
                res_m[m]["tr_mm"].append(tr_mm)
                res_m[m]["ms"].append(ms)

            if len(test_idxs) > 100 and (f_i + 1) % 250 == 0:
                m0 = modes[0]
                print(
                    f"    [{oid:02d} {oname}] {f_i+1}/{len(test_idxs)} | "
                    f"{m0}={np.mean(res_m[m0]['add_ok'])*100:.2f}% ({np.mean(res_m[m0]['ms']):.0f}ms)",
                    flush=True,
                )

        obj_sum = {
            "fit_sec": fit_sec,
            "est_diam_mm": fit_info["est_diameter_m"] * 1000.0,
            "gt_diam_mm": diam_gt * 1000.0,
            "depth_mae_mm": float(np.mean(depth_maes_mm)) if depth_maes_mm else np.nan,
        }
        for m in modes:
            obj_sum[m] = {
                "add01d": float(np.mean(res_m[m]["add_ok"])),
                "rot_deg": float(np.mean(res_m[m]["rot_deg"])),
                "tr_mm": float(np.mean(res_m[m]["tr_mm"])),
                "ms": float(np.mean(res_m[m]["ms"])),
            }
        summary["per_object"][f"{oid:02d}_{oname}"] = obj_sum
        obj_sum["n_test"] = len(test_idxs)
        parts = [f"{m}={obj_sum[m]['add01d']*100:5.2f}% ({obj_sum[m]['tr_mm']:4.1f}mm, {obj_sum[m]['rot_deg']:4.1f}deg, {obj_sum[m]['ms']:.0f}ms)" for m in modes]
        print(
            f"  [{oid:02d} {oname:11s}{'*' if is_sym else ' '}] n={len(test_idxs):4d} fit={fit_sec:.1f}s d_mae={obj_sum['depth_mae_mm']:4.1f}mm | "
            + " | ".join(parts),
            flush=True,
        )
        # Save incremental checkpoint after every object
        tag = f"s{args.frame_stride}" if args.frame_stride > 1 else ("full" if args.max_test <= 0 else f"n{args.max_test}")
        out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/linemod_rgb3dgs_{args.n_ref}views_{tag}.json"
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)

    means = {}
    for m in modes:
        means[m] = {
            "add01d": float(np.mean([v[m]["add01d"] for v in summary["per_object"].values()])),
            "rot_deg": float(np.mean([v[m]["rot_deg"] for v in summary["per_object"].values()])),
            "tr_mm": float(np.mean([v[m]["tr_mm"] for v in summary["per_object"].values()])),
            "ms": float(np.mean([v[m]["ms"] for v in summary["per_object"].values()])),
        }
    means["depth_mae_mm"] = float(np.nanmean([v["depth_mae_mm"] for v in summary["per_object"].values()]))
    summary["mean"] = means
    mean_parts = [f"{m}={means[m]['add01d']*100:.2f}% ({means[m]['tr_mm']:.1f}mm, {means[m]['rot_deg']:.1f}deg)" for m in modes]
    print(f"\n  >>> MEAN ({args.n_ref} RGB views, d_mae={means['depth_mae_mm']:.1f}mm): " + " | ".join(mean_parts))

    tag = f"s{args.frame_stride}" if args.frame_stride > 1 else ("full" if args.max_test <= 0 else f"n{args.max_test}")
    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/linemod_rgb3dgs_{args.n_ref}views_{tag}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
