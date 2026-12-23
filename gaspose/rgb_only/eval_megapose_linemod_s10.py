"""
Setting B (100% Pure-RGB, ZERO Query Depth!) with Official 2M-Scene Pretrained MegaPose-RGB
on LINEMOD 13 Objects comparing 5 strictly controlled methods:
  1. baseline       : Official frozen MegaPose-RGB (Coarse + Refiner) on sparse 3DGS
  2. trivial_scale  : Baseline + 1-param global multiplicative scale correction t_z <- t_z * exp(beta_glob)
  3. equal_info     : Frozen MegaPose-RGB + Equal-Information Equal-Capacity Control (0.28M, same cue & sup, NO (0,1) gate/mult)
  4. sil_bias       : Frozen MegaPose-RGB + Ours V3 SilBias (0.28M, exact-identity (0,1) RelGate + mult ResAdapter)
  5. oracle_cad     : Official frozen MegaPose-RGB using TRUE CAD mesh (literature-level upper bound!)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import kornia
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.core.bop_io import load_mesh_meters
from gaspose.core.renderer_p3d import PyTorch3DMeshRenderer
from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject, select_uniform_ref_indices
from gaspose.rgb3dgs.sparse_gs_refiner import generate_pruned_fibonacci_grid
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
from gaspose.rgb_only.train_megapose_silbias import MegaPoseSilBiasRefiner


@torch.no_grad()
def refine_with_adapter(
    adapter_model: MegaPoseSilBiasRefiner,
    gs_obj: SparseRGB3DGSObject,
    poses_init: torch.Tensor,
    rgb_q: np.ndarray,
    mask_q: np.ndarray,
    K_t: torch.Tensor,
    d_obj: float,
    n_iters: int = 5,
) -> torch.Tensor:
    device = poses_init.device
    render_size = (240, 320)
    poses = poses_init.clone()
    B = poses.shape[0]
    rgb_qt = torch.as_tensor(rgb_q, dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
    msk_qt = torch.as_tensor(mask_q.astype(np.float32), dtype=torch.float32, device=device)[None, None]

    for _ in range(n_iters):
        tf0, K_crop0 = megapose_crop_tf(poses, K_t, d_obj, out_size=render_size, lamb=1.4)
        q_crop = kornia.geometry.transform.warp_perspective(rgb_qt.expand(B, -1, -1, -1), tf0, dsize=render_size, mode="bilinear", align_corners=False)
        m_qry = (kornia.geometry.transform.warp_perspective(msk_qt.expand(B, -1, -1, -1), tf0, dsize=render_size, mode="nearest", align_corners=False) > 0.5).float()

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
            pose_raw = adapter_model(x_27, ren_v0["mask"].float(), m_qry, geo_meta=ren_v0["geo_meta"], return_aux=False)
        poses = pose_update_megapose(poses, K_crop0, pose_raw)
    return poses


def eval_pose_metrics(T_est, R_gt, t_gt, pts_t, K_t, diam_gt, is_sym, device):
    Re, te = T_est[:3, :3], T_est[:3, 3]
    Ret = torch.as_tensor(Re, dtype=torch.float32, device=device)
    tet = torch.as_tensor(te, dtype=torch.float32, device=device)
    Rgt_t = torch.as_tensor(R_gt, dtype=torch.float32, device=device)
    tgt_t = torch.as_tensor(t_gt, dtype=torch.float32, device=device)
    pe = pts_t @ Ret.T + tet.unsqueeze(0)
    pg = pts_t @ Rgt_t.T + tgt_t.unsqueeze(0)
    ea = float(torch.linalg.norm(pe - pg, dim=-1).mean().item()) if not is_sym else float(torch.cdist(pe, pg).min(dim=-1).values.mean().item())
    uve = pe @ K_t.T; uve = uve[:, :2] / uve[:, 2:3].clamp(min=1e-4)
    uvg = pg @ K_t.T; uvg = uvg[:, :2] / uvg[:, 2:3].clamp(min=1e-4)
    ep = float(torch.linalg.norm(uve - uvg, dim=-1).mean().item())
    ang = math.degrees(math.acos(np.clip((np.trace(Re @ R_gt.T) - 1.0) * 0.5, -1.0, 1.0)))
    dt = te - t_gt
    ray_u = t_gt / (np.linalg.norm(t_gt) + 1e-8)
    ray_mm = abs(float(np.dot(dt, ray_u))) * 1000.0
    rel_z = float((te[2] - t_gt[2]) / max(t_gt[2], 1e-4))
    return {
        "proj2d": float(ep < 5.0),
        "add01d": float(ea < 0.10 * diam_gt),
        "5cm5deg": float(np.linalg.norm(dt) < 0.05 and ang < 5.0),
        "rel_z": rel_z,
        "ray_mm": ray_mm,
        "rot_deg": ang,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=4)
    parser.add_argument("--frame_stride", type=int, default=20)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--n_iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda")
    pipe = MegaPoseRGBPipeline(device="cuda")
    p3d = PyTorch3DMeshRenderer(device="cuda")
    rot_grid = generate_pruned_fibonacci_grid(n_views=40, inplane_step_deg=90, z_min=0.25)  # 60 poses

    # Exact-identity init check on MegaPoseSilBiasRefiner
    with torch.no_grad():
        tmp = MegaPoseSilBiasRefiner(pipe.refiner, variant="sil_bias").to(device).eval()
        dx = torch.randn(2, 27, 240, 320, device=device)
        dm = torch.ones(2, 1, 240, 320, device=device)
        diff = float((pipe.refiner(dx) - tmp(dx, dm, dm)).abs().max().item())
        print(f"[MegaPose Exact-Identity Init Check] max |SilBias_init - MegaPose| = {diff:.2e}", flush=True)
        del tmp

    adapters = {}
    for v in ("equal_info", "sil_bias"):
        p = f"/home/yluo/buffer/MAPPose/gaspose/checkpoints/megapose_{v}/model_best.pth"
        if os.path.exists(p):
            m = MegaPoseSilBiasRefiner(MegaPoseRefinerNet().to(device), variant=v).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=False)["model"], strict=True)
            m.eval()
            adapters[v] = m

    models_dir = os.path.join(args.lm_root, "models_eval")
    with open(os.path.join(models_dir, "models_info.json")) as f:
        minfo = json.load(f)

    beta_glob = 0.035  # 1-param global scale shift for trivial_scale control
    method_order = ["baseline", "trivial_scale"] + [v for v in ("equal_info", "sil_bias") if v in adapters] + ["oracle_cad"]
    summary = {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "methods": {m: {"per_object": {}} for m in method_order}}

    print(f"\n================ MEGAPOSE-RGB SETTING B (N_ref={args.n_ref}, stride={args.frame_stride}, M={len(rot_grid)}) ================", flush=True)

    for oid, oname in LINEMOD_OBJECTS.items():
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        ref_idxs = select_uniform_ref_indices(R_all, t_all, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        ref_views = [{
            "rgb": cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{int(fks[i]):06d}.png")), cv2.COLOR_BGR2RGB),
            "mask": cv2.imread(os.path.join(sdir, "mask_visib", f"{int(fks[i]):06d}_000000.png"), 0) > 127,
            "R": R_all[i], "t": t_all[i], "K": np.array(cam[fks[i]]["cam_K"], dtype=np.float64).reshape(3, 3),
        } for i in ref_idxs]

        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(ref_views, iters=300)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs_rob = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))

        mesh = load_mesh_meters(models_dir, oid)
        pm = p3d.prepare_mesh(oid, mesh)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_cad_np = verts[::max(1, len(verts) // 512)]
        pts_t = torch.from_numpy(pts_cad_np).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS

        gs_fn = lambda p, K, sz, rn: gs.render_batch(p, K, out_size=sz, return_normals=rn)
        cad_fn = lambda p, K, sz, rn: p3d.render_batch(pm, p, K, out_size=sz, return_normals=rn)

        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        st = {m: {"proj2d": [], "add01d": [], "5cm5deg": [], "rel_z": [], "ray_mm": [], "rot_deg": []} for m in method_order}

        for idx in test_idxs:
            im = f"{int(fks[idx]):06d}"
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im}_000000.png"), 0) > 127
            K = np.array(cam[fks[idx]]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            R_gt, t_gt = R_all[idx], t_all[idx]

            # Shared MegaPose CoarseNet top-K initialization on 3DGS for baseline / equal_info / sil_bias!
            poses_gs_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_gs, rot_grid, msk, K)).to(device)
            sc_gs = pipe.score_coarse_hypotheses(gs_fn, poses_gs_all, rgb, Kt, d_gs_rob)
            top_gs = poses_gs_all[torch.topk(sc_gs, k=args.top_k).indices]

            # 1. Baseline (official MegaPose Refiner on 3DGS)
            p_base = pipe.refine_poses(gs_fn, top_gs, rgb, Kt, d_gs_rob, n_iters=args.n_iters)
            sc_b = pipe.score_coarse_hypotheses(gs_fn, p_base, rgb, Kt, d_gs_rob)
            T_base = p_base[int(sc_b.argmax().item())].cpu().numpy()

            # 2. Trivial global scale
            T_triv = T_base.copy()
            T_triv[:3, 3] = T_triv[:3, 3] * math.exp(beta_glob)

            preds = {"baseline": T_base, "trivial_scale": T_triv}
            # 3 & 4. Equal-info & SilBias adapters on exact same top_gs
            for v, ad_m in adapters.items():
                p_ad = refine_with_adapter(ad_m, gs, top_gs, rgb, msk, Kt, d_gs_rob, n_iters=args.n_iters)
                sc_ad = pipe.score_coarse_hypotheses(gs_fn, p_ad, rgb, Kt, d_gs_rob)
                preds[v] = p_ad[int(sc_ad.argmax().item())].cpu().numpy()

            # 5. Oracle CAD upper bound
            poses_cad_all = torch.from_numpy(init_poses_from_bbox_3dpts(pts_cad_np, rot_grid, msk, K)).to(device)
            sc_c = pipe.score_coarse_hypotheses(cad_fn, poses_cad_all, rgb, Kt, diam_gt)
            p_cad = pipe.refine_poses(cad_fn, poses_cad_all[torch.topk(sc_c, k=args.top_k).indices], rgb, Kt, diam_gt, n_iters=args.n_iters)
            sc_cf = pipe.score_coarse_hypotheses(cad_fn, p_cad, rgb, Kt, diam_gt)
            preds["oracle_cad"] = p_cad[int(sc_cf.argmax().item())].cpu().numpy()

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
            summary["methods"][m]["per_object"][f"{oid:02d}_{oname}"] = ro
            line += f" {m[:4]}:{ro['proj2d']*100:4.1f}%/{ro['add01d']*100:4.1f}% |"
        print(line, flush=True)

    print("\n================ MEGAPOSE-RGB SETTING B OVERALL SUMMARY ================", flush=True)
    for m in method_order:
        vals = list(summary["methods"][m]["per_object"].values())
        mr = {k: float(np.mean([v[k] for v in vals])) for k in vals[0].keys()}
        summary["methods"][m]["mean"] = mr
        print(
            f"  {m:14s} | P2D@5={mr['proj2d']*100:5.2f}% | ADD={mr['add01d']*100:5.2f}% | 5cm5°={mr['5cm5deg']*100:5.2f}% | "
            f"dz/z={mr['rel_z_signed_pct']:+5.2f}%±{mr['rel_z_std_pct']:4.2f}% (|.|={mr['rel_z_abs_pct']:4.2f}%) | "
            f"ray={mr['ray_mm']:5.1f}mm, rot_m={mr['rot_med_deg']:4.1f}°",
            flush=True,
        )

    out_path = f"/home/yluo/buffer/MAPPose/gaspose/results/megapose_setting_b_lm_n{args.n_ref}_s{args.frame_stride}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved MegaPose Setting B results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
