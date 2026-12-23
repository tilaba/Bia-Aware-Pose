"""
Evaluate V4 Refiner-Only MegaPose-RGB Setting B on LINEMOD (13 objects, ZERO query depth):
  All methods share the EXACT same frozen 2M-scene MegaPose CoarseNet top-K hypotheses on Low-Erosion 3DGS:
  1. baseline_low_eros : Official MegaPose Refiner on Low-Erosion Sparse 3DGS (bg_weight=0.30, opac_thresh=0.08)
  2. trivial_scale     : baseline_low_eros + 1-param global scale shift t_z <- t_z * exp(beta_glob)
  3. equal_info_v4     : Equal-capacity (0.299M), equal-info, 2-step unrolled control (NO (0,1) gate / NO mult beta)
  4. sil_bias_v4       : Ours V4 (0.299M): exact-identity (0,1) RelGate + Rotation-Protected multiplicative beta_ray
"""
import argparse
import json
import math
import os
import sys

import cv2
import kornia
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseRGBPipeline,
    MegaPoseRefinerNet,
    format_megapose_normals,
    init_poses_from_bbox_3dpts,
    make_front_3views,
    megapose_crop_tf,
    pose_update_megapose,
)
from gaspose.rgb_only.train_megapose_v4_joint import MegaPoseSilBiasRefinerV4
from gaspose.rgb_only.train_megapose_v4_refiner import MegaPoseEqualInfoRefinerV4


@torch.no_grad()
def refine_v4(
    refiner_v4,
    gs_obj: SparseRGB3DGSObject,
    poses_init: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_t: torch.Tensor,
    d_obj: float,
    n_iters: int = 5,
):
    device = poses_init.device
    render_size = (240, 320)
    poses = poses_init.clone()
    B = poses.shape[0]
    rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
    msk_qt = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=device)[None, None]
    betas = []

    for _ in range(n_iters):
        tf0, K_crop0 = megapose_crop_tf(poses, K_t, d_obj, out_size=render_size, lamb=1.4)
        q_crop = kornia.geometry.transform.warp_perspective(
            rgb_qt.expand(B, -1, -1, -1), tf0, dsize=render_size, mode="bilinear", align_corners=False
        )
        m_qry = (
            kornia.geometry.transform.warp_perspective(
                msk_qt.expand(B, -1, -1, -1), tf0, dsize=render_size, mode="nearest", align_corners=False
            )
            > 0.5
        ).float()

        TCV_O = make_front_3views(poses)
        TCV_flat = TCV_O.reshape(B * 4, 4, 4)
        _, KV_flat = megapose_crop_tf(TCV_flat, K_t, d_obj, out_size=render_size, lamb=1.4)
        KV_4 = KV_flat.reshape(B, 4, 3, 3)
        KV_4[:, 0] = K_crop0
        KV_flat = KV_4.reshape(B * 4, 3, 3)

        ren_gs = gs_obj.render_batch(TCV_flat, KV_flat, out_size=render_size, return_geo_meta=False, return_normals=True)
        ren_v0 = gs_obj.render_batch(poses, K_crop0, out_size=render_size, return_geo_meta=True, return_normals=False)
        r_rgb = (ren_gs["rgb"] / 255.0).reshape(B, 4, 3, render_size[0], render_size[1])
        r_nrm = format_megapose_normals(ren_gs["normal_map"], ren_gs["mask"]).reshape(B, 4, 3, render_size[0], render_size[1])
        renders_24 = torch.cat([r_rgb, r_nrm], dim=2).reshape(B, 24, render_size[0], render_size[1])

        x_27 = torch.cat([q_crop, renders_24], dim=1).float()
        with torch.amp.autocast("cuda", enabled=True):
            pose_raw, aux = refiner_v4(x_27, ren_v0["mask"].float(), m_qry, geo_meta=ren_v0["geo_meta"], return_aux=True)
        betas.append(aux["beta_ray"].float().squeeze(-1).cpu().numpy())
        poses = pose_update_megapose(poses, K_crop0, pose_raw)
    return poses, np.mean(betas, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--sil_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_sil_bias/model_best.pth")
    parser.add_argument("--eq_ckpt", type=str, default="/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_equal_info/model_best.pth")
    parser.add_argument("--n_ref", type=int, default=4)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--n_iters", type=int, default=5)
    parser.add_argument("--bg_weight", type=float, default=0.30)
    parser.add_argument("--opac_thresh", type=float, default=0.08)
    parser.add_argument("--beta_glob", type=float, default=0.035)
    parser.add_argument("--obj_ids", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda")
    pipe = MegaPoseRGBPipeline(device="cuda")
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=90, z_min=0.25)

    adapters = {}
    if args.eq_ckpt and os.path.exists(args.eq_ckpt):
        eq_m = MegaPoseEqualInfoRefinerV4(MegaPoseRefinerNet().to(device)).to(device)
        eq_m.load_state_dict(torch.load(args.eq_ckpt, map_location=device, weights_only=False)["refiner"], strict=True)
        eq_m.eval()
        adapters["equal_info_v4"] = eq_m

    if args.sil_ckpt and os.path.exists(args.sil_ckpt):
        sil_m = MegaPoseSilBiasRefinerV4(MegaPoseRefinerNet().to(device)).to(device)
        sil_m.load_state_dict(torch.load(args.sil_ckpt, map_location=device, weights_only=False)["refiner"], strict=True)
        sil_m.eval()
        adapters["sil_bias_v4"] = sil_m

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    method_order = ["baseline_low_eros", "trivial_scale"] + [m for m in ("equal_info_v4", "sil_bias_v4") if m in adapters]
    summary = {
        "n_ref": args.n_ref,
        "frame_stride": args.frame_stride,
        "bg_weight": args.bg_weight,
        "opac_thresh": args.opac_thresh,
        "sil_ckpt": args.sil_ckpt,
        "eq_ckpt": args.eq_ckpt,
        "methods": {m: {"per_object": {}} for m in method_order},
    }

    print(
        f"\n================ MEGAPOSE-RGB V4 REFINER-ONLY (N_ref={args.n_ref}, stride={args.frame_stride}, "
        f"bg_w={args.bg_weight}, opac={args.opac_thresh}) ================",
        flush=True,
    )

    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()] if args.obj_ids.strip() else list(LINEMOD_OBJECTS.keys())
    for oid, oname in LINEMOD_OBJECTS.items():
        if oid not in target_ids:
            continue
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [
            {
                "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
                "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
                "R": R_all[i],
                "t": t_all[i],
                "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
            }
            for i in ref_idxs
        ]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=300, bg_weight=args.bg_weight, opac_thresh=args.opac_thresh)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[:: max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        gs_fn = lambda p, K, sz, rn: gs.render_batch(p, K, out_size=sz, return_normals=rn)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in method_order}
        beta_log = []

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            poses_gs_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_gs, rot_grid, msk, K)).to(device)
            sc_orig = pipe.score_coarse_hypotheses(gs_fn, poses_gs_all, rgb, Kt, d_gs_rob)
            top_orig = poses_gs_all[torch.topk(sc_orig, k=args.top_k).indices]

            # 1. baseline_low_eros
            p_base = pipe.refine_poses(gs_fn, top_orig, rgb, Kt, d_gs_rob, n_iters=args.n_iters)
            sc_b = pipe.score_coarse_hypotheses(gs_fn, p_base, rgb, Kt, d_gs_rob)
            T_base = p_base[int(sc_b.argmax().item())].cpu().numpy()

            # 2. trivial_scale
            T_triv = T_base.copy()
            T_triv[:3, 3] = T_triv[:3, 3] * math.exp(args.beta_glob)

            preds = {"baseline_low_eros": T_base, "trivial_scale": T_triv}
            for m_name, ad_m in adapters.items():
                p_ad, b_ad = refine_v4(ad_m, gs, top_orig, rgb, msk, Kt, d_gs_rob, n_iters=args.n_iters)
                sc_ad = pipe.score_coarse_hypotheses(gs_fn, p_ad, rgb, Kt, d_gs_rob)
                best_i = int(sc_ad.argmax().item())
                preds[m_name] = p_ad[best_i].cpu().numpy()
                if m_name == "sil_bias_v4":
                    beta_log.append(float(b_ad[best_i]))

            for m in method_order:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}]"
        for m in method_order:
            s = st[m]
            ro = {
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_std_pct": float(np.std(s["rel_z"]) * 100.0),
                "rel_z_abs_pct": float(np.mean(np.abs(s["rel_z"])) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
            if m == "sil_bias_v4" and beta_log:
                ro["beta_ray_mean"] = float(np.mean(beta_log))
                ro["beta_ray_std"] = float(np.std(beta_log))
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = ro
            tag = {"baseline_low_eros": "base", "trivial_scale": "triv", "equal_info_v4": "eqv4", "sil_bias_v4": "sil4"}[m]
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}% |"
        extra = f" beta={np.mean(beta_log):+.4f}" if beta_log else ""
        print(line + extra, flush=True)

    print("\n================ MEGAPOSE-RGB V4 REFINER-ONLY OVERALL SUMMARY ================", flush=True)
    for m in method_order:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        extra = f" beta={mr['beta_ray_mean']:+.4f}" if "beta_ray_mean" in mr else ""
        print(
            f"  {m:18s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% (|.|={mr['rel_z_abs_pct']:4.2f}%) | "
            f"ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°{extra}",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/megapose_v4_refiner_lm_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved V4 Refiner-only results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
