"""
Fast 3-Object Prototype & Ceiling Verification for Pure-RGB >90% ADD-0.1d Route:
  Tests Soft-Vote 3DGS (N=16/32) + RAFT-Large Dense Optical Flow + Bias-Aware Weighted LM-PnP
  on LINEMOD (01 ape, 06 cat, 08 driller, stride=20, ZERO query depth!):
    1. oracle_cad_mp    : Official MegaPose-RGB on True CAD (current ~69.5% ADD ceiling)
    2. oracle_cad_raft  : MegaPose-RGB init -> RAFT Flow + LM-PnP on True CAD (tests >90% ceiling!)
    3. gs_mp            : Official MegaPose-RGB on Soft-Vote 3DGS
    4. gs_sil4          : Official MegaPose Coarse + V4 SilBias Refiner on Soft-Vote 3DGS
    5. gs_raft_unif     : gs_sil4 init -> RAFT Flow + uniform LM-PnP on Soft-Vote 3DGS
    6. gs_raft_prop2    : gs_sil4 init -> RAFT Flow + Proposition-2 boundary-weighted LM-PnP on Soft-Vote 3DGS
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_megapose_v4_linemod import refine_v4
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from gaspose.rgb_only.megapose_rgb import (
    MegaPoseRGBPipeline,
    MegaPoseRefinerNet,
    init_poses_from_bbox_3dpts,
)
from gaspose.rgb_only.raft_flow_pnp import RAFTFlowPnPRefiner
from gaspose.rgb_only.train_megapose_v4_joint import MegaPoseSilBiasRefinerV4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=16)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--obj_ids", type=str, default="1,6,8")
    parser.add_argument("--raft_iters", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda")
    pipe = MegaPoseRGBPipeline(device="cuda")
    p3d = PyTorch3DMeshRenderer(device="cuda")
    raft_pnp = RAFTFlowPnPRefiner(device="cuda", crop_size=256, num_flow_updates=8)
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=90, z_min=0.25)

    sil_m = MegaPoseSilBiasRefinerV4(MegaPoseRefinerNet().to(device)).to(device)
    sil_m.load_state_dict(
        torch.load("/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_v4_sil_bias/model_best.pth", map_location=device, weights_only=False)["refiner"],
        strict=True,
    )
    sil_m.eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    methods = ["oracle_cad_mp", "oracle_cad_raft", "gs_mp", "gs_sil4", "gs_raft_unif", "gs_raft_prop2"]
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in methods}}
    target_ids = [int(x) for x in args.obj_ids.split(",") if x.strip()]
    gs_iters = min(900, max(300, 25 * args.n_ref))

    print(
        f"\n================ PURE-RGB RAFT-FLOW-PNP PROTOTYPE (N_ref={args.n_ref}, gs_iters={gs_iters}, stride={args.frame_stride}) ================",
        flush=True,
    )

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
        gs.fit_from_rgb_views(ref_views, iters=gs_iters, bg_weight=0.30, opac_thresh=0.08)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        mesh = load_mesh_meters(models_dir, oid)
        pm = p3d.prepare_mesh(oid, mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[:: max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        gs_fn_mp = lambda p, K, sz, rn: gs.render_batch(p, K, out_size=sz, return_normals=rn)
        cad_fn_mp = lambda p, K, sz, rn: p3d.render_batch(pm, p, K, out_size=sz, return_normals=rn)
        gs_fn_raft = lambda p, K, sz: gs.render_batch(p, K, out_size=sz, return_normals=False)
        cad_fn_raft = lambda p, K, sz: p3d.render_batch(pm, p, K, out_size=sz, return_normals=False)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in methods}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            # 1 & 2: Oracle CAD (MegaPose vs RAFT-Flow-PnP)
            poses_cad_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_cad_np, rot_grid, msk, K)).to(device)
            sc_c = pipe.score_coarse_hypotheses(cad_fn_mp, poses_cad_all, rgb, Kt, diam_gt)
            p_cad = pipe.refine_poses(cad_fn_mp, poses_cad_all[torch.topk(sc_c, k=5).indices], rgb, Kt, diam_gt, n_iters=5)
            sc_cf = pipe.score_coarse_hypotheses(cad_fn_mp, p_cad, rgb, Kt, diam_gt)
            T_cad_mp_t = p_cad[int(sc_cf.argmax().item())]
            T_cad_raft_t = raft_pnp.refine(cad_fn_raft, T_cad_mp_t, rgb, msk, Kt, diam_gt, n_iters=args.raft_iters, use_boundary_weight=False)

            # 3-6: Soft-Vote 3DGS
            poses_gs_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_gs, rot_grid, msk, K)).to(device)
            sc_g = pipe.score_coarse_hypotheses(gs_fn_mp, poses_gs_all, rgb, Kt, d_gs_rob)
            top_g = poses_gs_all[torch.topk(sc_g, k=5).indices]

            p_gmp = pipe.refine_poses(gs_fn_mp, top_g, rgb, Kt, d_gs_rob, n_iters=5)
            sc_gb = pipe.score_coarse_hypotheses(gs_fn_mp, p_gmp, rgb, Kt, d_gs_rob)
            T_gmp_t = p_gmp[int(sc_gb.argmax().item())]

            p_gsil, _ = refine_v4(sil_m, gs, top_g, rgb, msk, Kt, d_gs_rob, n_iters=5)
            sc_gsil = pipe.score_coarse_hypotheses(gs_fn_mp, p_gsil, rgb, Kt, d_gs_rob)
            T_gsil_t = p_gsil[int(sc_gsil.argmax().item())]

            T_graft_u = raft_pnp.refine(gs_fn_raft, T_gsil_t, rgb, msk, Kt, d_gs_rob, n_iters=args.raft_iters, use_boundary_weight=False)
            T_graft_w = raft_pnp.refine(gs_fn_raft, T_gsil_t, rgb, msk, Kt, d_gs_rob, n_iters=args.raft_iters, use_boundary_weight=True, sigma_sil_px=4.0)

            preds = {
                "oracle_cad_mp": T_cad_mp_t.cpu().numpy(),
                "oracle_cad_raft": T_cad_raft_t.cpu().numpy(),
                "gs_mp": T_gmp_t.cpu().numpy(),
                "gs_sil4": T_gsil_t.cpu().numpy(),
                "gs_raft_unif": T_graft_u.cpu().numpy(),
                "gs_raft_prop2": T_graft_w.cpu().numpy(),
            }
            for m in methods:
                ev = eval_pose_metrics(preds[m], R_gt, t_gt, pts_t, Kt, diam_gt, is_sym, device)
                for k, v in ev.items():
                    st[m][k].append(v)

        line = f"  [{oid:02d} {oname:11s}]"
        for m in methods:
            s = st[m]
            ro = {
                "proj2d": float(np.mean(s["proj2d"])),
                "add01d": float(np.mean(s["add01d"])),
                "5cm5deg": float(np.mean(s["5cm5deg"])),
                "rel_z_signed_pct": float(np.mean(s["rel_z"]) * 100.0),
                "rel_z_std_pct": float(np.std(s["rel_z"]) * 100.0),
                "ray_mm": float(np.mean(s["ray_mm"])),
                "rot_med_deg": float(np.median(s["rot_deg"])),
            }
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = ro
            tag = {"oracle_cad_mp": "cMP", "oracle_cad_raft": "cRF", "gs_mp": "gMP", "gs_sil4": "gS4", "gs_raft_unif": "gRU", "gs_raft_prop2": "gRW"}[m]
            line += f" {tag}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}% |"
        print(line, flush=True)

    print("\n================ PURE-RGB RAFT-FLOW-PNP PROTOTYPE SUMMARY ================", flush=True)
    for m in methods:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:16s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% | ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/raft_pnp_proto_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved prototype results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
