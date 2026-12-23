"""
Apples-to-apples evaluation of open-source GS-Pose (3DV'25, dingdingcai/GSPose)
on ALL 13 LINEMOD obj_ids under our EXACT same protocol:
  - N=64 FPS RGB reference views (no CAD during inference)
  - Ground-truth visible masks (mask_visib) for both onboarding & query
  - Official GS-Pose pretrained ModelNet + 3D Gaussian Object + GS-Refiner
"""
import argparse
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

# 1. PyTorch SDPA shim for xformers.ops.memory_efficient_attention
xf = types.ModuleType("xformers")
xf_ops = types.ModuleType("xformers.ops")


def _mea(q, k, v, attn_bias=None, p=0.0, scale=None):
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=attn_bias, dropout_p=p, scale=scale,
    )
    return out.transpose(1, 2)


xf_ops.memory_efficient_attention = _mea
xf_ops.unbind = lambda x, dim=0: torch.unbind(x, dim=dim)
xf.ops = xf_ops
sys.modules["xformers"] = xf
sys.modules["xformers.ops"] = xf_ops

# 1b. Compatibility shim for GraspSplats diff_gaussian_rasterization (returns 5-tuple, expects distill_feats)
import diff_gaussian_rasterization as _dgr

_orig_gr_fwd = _dgr.GaussianRasterizer.forward


def _compat_gr_fwd(self, means3D, means2D, opacities, shs=None, colors_precomp=None,
                   scales=None, rotations=None, cov3D_precomp=None, distill_feats=None):
    if distill_feats is None:
        distill_feats = torch.zeros((means3D.shape[0], 1), device=means3D.device, dtype=means3D.dtype)
    out = _orig_gr_fwd(self, means3D, means2D, opacities, shs=shs, colors_precomp=colors_precomp,
                       scales=scales, rotations=rotations, cov3D_precomp=cov3D_precomp, distill_feats=distill_feats)
    return out[0], out[-1]  # (color, radii)


_dgr.GaussianRasterizer.forward = _compat_gr_fwd

# Add both MAPPose and /tmp/GSPose to sys.path
sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/tmp/GSPose")

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import select_fps_ref_indices
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS

from config import inference_cfg as CFG
from misc_utils import gs_utils
from model.network import model_arch as ModelNet
from gaussian_object.arguments import ModelParams, PipelineParams, OptimizationParams
from gaussian_object.build_3DGaussianObject import create_3D_Gaussian_object
from gaussian_object.gaussian_model import GaussianModel
from gaussian_object.gaussian_render import render as GS_Renderer
from gaussian_object.cameras import Camera as GS_Camera
from gaussian_object.utils.graphics_utils import focal2fov
from misc_utils.warmup_lr import CosineAnnealingWarmupRestarts
from pytorch_msssim import SSIM, MS_SSIM
from pytorch3d import ops as py3d_ops

L1Loss = torch.nn.L1Loss(reduction="mean")
SSIM_METRIC = SSIM(data_range=1, size_average=True, channel=3)
MS_SSIM_METRIC = MS_SSIM(data_range=1, size_average=True, channel=3)


class LMGSPoseDataset:
    """Adapter exposing LINEMOD frames to GS-Pose's readCameras / create_3D_Gaussian_object."""

    def __init__(self, sdir, fks, idxs, R_all, t_all, cam, bbox3d, diam):
        self.sdir = sdir
        self.fks = fks
        self.idxs = idxs
        self.R_all = R_all
        self.t_all = t_all
        self.cam = cam
        self.obj_bbox3d = bbox3d.astype(np.float32)
        self.bbox3d_diameter = float(diam)
        self.use_binarized_mask = True
        self.poses = []
        self.allo_poses = []
        for i in idxs:
            P = np.eye(4, dtype=np.float32)
            P[:3, :3] = R_all[i]
            P[:3, 3] = t_all[i]
            self.poses.append(P)
            self.allo_poses.append(gs_utils.egocentric_to_allocentric(P))

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, k):
        i = self.idxs[k]
        fk = self.fks[i]
        im_id = int(fk)
        img_path = os.path.join(self.sdir, "rgb", f"{im_id:06d}.png")
        msk_path = os.path.join(self.sdir, "mask_visib", f"{im_id:06d}_000000.png")
        rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        K = np.array(self.cam[fk]["cam_K"], dtype=np.float32).reshape(3, 3)
        return {
            "image": torch.from_numpy(rgb),
            "image_path": img_path,
            "coseg_mask_path": msk_path,
            "camK": torch.from_numpy(K),
            "pose": torch.from_numpy(self.poses[k]),
            "allo_pose": torch.from_numpy(self.allo_poses[k]),
        }


@torch.no_grad()
def build_gspose_ref_db_gtmask(model_net, ref_ds, device):
    """Build GS-Pose reference rotation embedding database using exact GT visible masks."""
    refer_allo_Rs = []
    refer_Remb_vectors = []
    refer_coseg_mask_info = []
    for k in range(len(ref_ds)):
        d = ref_ds[k]
        camK = d["camK"]
        image = d["image"]
        pose = d["allo_pose"]
        refer_allo_Rs.append(pose[:3, :3])
        ref_tz = (1.0 + CFG.zoom_image_margin) * camK[:2, :2].max() * ref_ds.bbox3d_diameter / CFG.zoom_image_scale
        z_img = gs_utils.zoom_in_and_crop_with_offset(
            image=image, K=camK, t=pose[:3, 3], radius=ref_ds.bbox3d_diameter / 2.0,
            target_size=CFG.zoom_image_scale, margin=CFG.zoom_image_margin
        )["zoom_image"]
        msk_np = (cv2.imread(d["coseg_mask_path"], 0) > 127).astype(np.float32)
        z_msk = gs_utils.zoom_in_and_crop_with_offset(
            image=torch.from_numpy(msk_np), K=camK, t=pose[:3, 3], radius=ref_ds.bbox3d_diameter / 2.0,
            target_size=CFG.zoom_image_scale, margin=CFG.zoom_image_margin
        )["zoom_image"].squeeze()
        z_img_t = z_img.permute(2, 0, 1).unsqueeze(0).to(device)
        z_msk_t = (z_msk > 0.5).float().unsqueeze(0).unsqueeze(0).to(device)
        feat = model_net.extract_DINOv2_feature(z_img_t)
        remb = model_net.generate_rotation_aware_embedding(feat, z_msk_t)
        refer_Remb_vectors.append(remb.squeeze(0))
        yy, xx = torch.nonzero(z_msk_t.squeeze().cpu() > 0.5, as_tuple=True)
        if len(yy) > 0:
            cx, cy = (xx.max() + xx.min()) / 2.0, (yy.max() + yy.min()) / 2.0
        else:
            cx, cy = CFG.zoom_image_scale / 2.0, CFG.zoom_image_scale / 2.0
        area = z_msk_t.sum().cpu()
        refer_coseg_mask_info.append(torch.tensor([cx, cy, ref_tz, area, area], dtype=torch.float32))

    return {
        "refer_allo_Rs": torch.stack(refer_allo_Rs, dim=0).to(device),
        "refer_Remb_vectors": torch.stack(refer_Remb_vectors, dim=0).to(device),
        "refer_coseg_mask_info": torch.stack(refer_coseg_mask_info, dim=0).to(device),
    }


def gspose_init_and_refine(model_net, rgb_np, msk_gt_np, K_np, ref_db, gaussians, gs_pipe, device, max_steps=200):
    H, W = rgb_np.shape[:2]
    ys, xs = np.where(msk_gt_np)
    if len(ys) < 10:
        eye = np.eye(4, dtype=np.float32)
        return eye, eye
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    bbox_center = torch.tensor([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=torch.float32, device=device)
    bbox_scale = torch.tensor(max(x1 - x0, y1 - y0) * CFG.coarse_bbox_padding, dtype=torch.float32, device=device)
    box = torch.stack([
        bbox_center[0] - bbox_scale / 2.0, bbox_center[1] - bbox_scale / 2.0,
        bbox_center[0] + bbox_scale / 2.0, bbox_center[1] + bbox_scale / 2.0,
    ])
    img_t = torch.from_numpy(rgb_np.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    msk_t = torch.from_numpy(msk_gt_np.astype(np.float32))[None, None].to(device)
    roi_img = roi_align(img_t, boxes=[box[None]], output_size=(CFG.zoom_image_scale, CFG.zoom_image_scale), sampling_ratio=4)
    roi_msk = (roi_align(msk_t, boxes=[box[None]], output_size=(CFG.zoom_image_scale, CFG.zoom_image_scale), sampling_ratio=4) > 0.5).float()

    with torch.no_grad():
        feat = model_net.extract_DINOv2_feature(roi_img)
        obj_Remb = model_net.generate_rotation_aware_embedding(feat, roi_msk).squeeze(0)

        camK = torch.as_tensor(K_np, dtype=torch.float32, device=device)
        yy, xx = torch.nonzero(roi_msk.squeeze() > 0.5, as_tuple=True)
        qcx = (xx.max() + xx.min()) / 2.0 if len(xx) else CFG.zoom_image_scale / 2.0
        qcy = (yy.max() + yy.min()) / 2.0 if len(yy) else CFG.zoom_image_scale / 2.0
        q_area = roi_msk.sum().clamp(min=1.0)

        cosim = torch.einsum("c,mc->m", obj_Remb, ref_db["refer_Remb_vectors"])
        best_i = int(cosim.argmax().item())
        init_R = ref_db["refer_allo_Rs"][best_i]
        info = ref_db["refer_coseg_mask_info"][best_i]
        delta_S = (q_area / info[3].clamp(min=1.0)) ** 0.5
        dpx = (qcx - info[0]) / CFG.zoom_image_scale
        dpy = (qcy - info[1]) / CFG.zoom_image_scale
        q_tz = info[2] / delta_S * CFG.zoom_image_scale / bbox_scale
        obj_pxy = torch.stack([dpx, dpy]) * bbox_scale + bbox_center
        homo = torch.cat([obj_pxy, torch.ones(1, device=device)])
        init_T = (torch.inverse(camK) @ homo) * q_tz

        init_RT = np.eye(4, dtype=np.float32)
        init_RT[:3, :3] = init_R.cpu().numpy()
        init_RT[:3, 3] = init_T.cpu().numpy()
        init_RT[:3, :4] = gs_utils.allocentric_to_egocentric(init_RT[:3, :4])[:3, :4]

    # Exact official GS-Pose 3DGS render-and-compare refinement
    target_size = CFG.GS_RENDER_SIZE
    image = roi_img.squeeze(0)
    mask = roi_msk.squeeze(0)
    scale_f = target_size / bbox_scale
    fovx = focal2fov(float((camK[0, 0] * scale_f).item()), target_size)
    fovy = focal2fov(float((camK[1, 1] * scale_f).item()), target_size)
    cx_off = float((-2.0 * (bbox_center[0] - camK[0, 2]) / bbox_scale).item())
    cy_off = float((-2.0 * (bbox_center[1] - camK[1, 2]) / bbox_scale).item())

    init_camera = GS_Camera(
        T=init_RT[:3, 3], R=init_RT[:3, :3].T,
        FoVx=fovx, FoVy=fovy, cx_offset=cx_off, cy_offset=cy_off,
        image=image, colmap_id=0, uid=0, image_name="", gt_alpha_mask=None, data_device=device,
    )
    gaussians.initialize_pose()
    opt = torch.optim.AdamW([gaussians._delta_R, gaussians._delta_T], lr=CFG.START_LR)
    sched = CosineAnnealingWarmupRestarts(opt, max_steps, warmup_steps=CFG.WARMUP, max_lr=CFG.START_LR, min_lr=CFG.END_LR)
    trunc_mask = (image.sum(dim=0, keepdim=True) > 0).float()
    target_img = (image * mask).to(device)
    bg = torch.zeros(3, device=device)
    iter_losses = []
    for step in range(max_steps):
        ren = GS_Renderer(init_camera, gaussians, gs_pipe, bg)["render"] * trunc_mask
        loss = (1.0 - SSIM_METRIC(ren[None], target_img[None])) + (1.0 - MS_SSIM_METRIC(ren[None], target_img[None]))
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()
        iter_losses.append(loss.item())
        if step >= CFG.EARLY_STOP_MIN_STEPS:
            grads = (torch.as_tensor(iter_losses)[1:] - torch.as_tensor(iter_losses)[:-1]).abs()
            if grads[-CFG.EARLY_STOP_MIN_STEPS:].mean() < CFG.EARLY_STOP_LOSS_GRAD_NORM:
                break

    delta_RT = gaussians.get_delta_pose.squeeze(0).detach().cpu().numpy()
    refined_RT = init_RT @ delta_RT
    return init_RT, refined_RT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=64)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--gs_iters", type=int, default=5000)
    parser.add_argument("--refine_steps", type=int, default=150)
    args = parser.parse_args()

    device = torch.device("cuda")
    model_net = ModelNet().to(device)
    sd = torch.load("/tmp/GSPose/checkpoints/model_weights.pth", map_location=device, weights_only=False)
    model_net.load_state_dict(sd)
    model_net.eval()

    models_dir = os.path.join(args.lm_root, "models_eval")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))
    out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/gspose_gtmask_lm_n{args.n_ref}_s{args.frame_stride}.json"
    summary = json.load(open(out_json)) if os.path.exists(out_json) else {"n_ref": args.n_ref, "frame_stride": args.frame_stride, "init": {}, "refined": {}}

    print(f"\n=== GS-Pose (Official 3DV'25) with GT Mask on ALL 13 LINEMOD obj_ids (N={args.n_ref}, stride={args.frame_stride}) ===", flush=True)
    t_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
        if oname in summary["refined"]:
            print(f"  [{oid:02d} {oname:11s}] already saved -> skip", flush=True)
            continue
        t0 = time.time()
        sdir = os.path.join(args.lm_root, "test", f"{oid:06d}")
        gt = json.load(open(os.path.join(sdir, "scene_gt.json")))
        cam = json.load(open(os.path.join(sdir, "scene_camera.json")))
        fks = sorted(gt.keys(), key=int)
        R_all = [np.array(gt[fk][0]["cam_R_m2c"], dtype=np.float64).reshape(3, 3) for fk in fks]
        t_all_v = [np.array(gt[fk][0]["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0 for fk in fks]

        mesh = load_mesh_meters(models_dir, oid)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        pts_t = torch.from_numpy(verts[:: max(1, len(verts) // 512)]).to(device)
        diam_gt = float(minfo[str(oid)]["diameter"]) / 1000.0
        is_sym = oid in SYMMETRIC_IDS
        vmin, vmax = verts.min(axis=0), verts.max(axis=0)
        bbox3d = np.array([[x, y, z] for x in (vmin[0], vmax[0]) for y in (vmin[1], vmax[1]) for z in (vmin[2], vmax[2])], dtype=np.float32)

        ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]

        ref_ds = LMGSPoseDataset(sdir, fks, ref_idxs, R_all, t_all_v, cam, bbox3d, diam_gt)
        tst_ds = LMGSPoseDataset(sdir, fks, test_idxs[:9], R_all, t_all_v, cam, bbox3d, diam_gt)
        ref_db = build_gspose_ref_db_gtmask(model_net, ref_ds, device)

        # Build GS-Pose 3D Gaussian Object in /tmp
        m_dir = f"/tmp/GSPose/tmp_3dgo_{oid:02d}"
        os.makedirs(m_dir, exist_ok=True)
        p_dummy = argparse.ArgumentParser()
        mp = ModelParams(p_dummy); pp = PipelineParams(p_dummy); op = OptimizationParams(p_dummy)
        g_args = p_dummy.parse_args([])
        gs_m = mp.extract(g_args); gs_p = pp.extract(g_args); gs_o = op.extract(g_args)
        gs_m.source_path = sdir; gs_m.model_path = m_dir
        gs_m.referloader = ref_ds; gs_m.queryloader = tst_ds
        gs_o.iterations = args.gs_iters
        gaussians = create_3D_Gaussian_object(gs_m, gs_o, gs_p, testing_iterations=[], saving_iterations=[args.gs_iters], checkpoint_iterations=[], checkpoint=None, debug_from=-1, return_gaussian=True)

        st_i = {"add": [], "p2d": [], "5cm5": [], "rot": []}
        st_r = {"add": [], "p2d": [], "5cm5": [], "rot": []}
        for idx in test_idxs:
            fk = fks[idx]
            im_id = int(fk)
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
            msk = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)
            init_RT, ref_RT = gspose_init_and_refine(model_net, rgb, msk, K, ref_db, gaussians, gs_p, device, max_steps=args.refine_steps)
            for st_d, RT in ((st_i, init_RT), (st_r, ref_RT)):
                ev = eval_pose_metrics(RT, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                st_d["add"].append(ev["add01d"]); st_d["p2d"].append(ev["proj2d"])
                st_d["5cm5"].append(ev["5cm5deg"]); st_d["rot"].append(ev["rot_deg"])

        for key, st_d in (("init", st_i), ("refined", st_r)):
            summary[key][oname] = {
                "add01d": round(100.0 * float(np.mean(st_d["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st_d["p2d"])), 2),
                "5cm5deg": round(100.0 * float(np.mean(st_d["5cm5"])), 2),
                "med_rot": round(float(np.median(st_d["rot"])), 2),
            }
        ri, rr = summary["init"][oname], summary["refined"][oname]
        print(
            f"  [{oid:02d} {oname:11s}] ({len(test_idxs):3d} fr, {time.time()-t0:5.1f}s) "
            f"Init: ADD={ri['add01d']:5.1f}% | GS-Refined: ADD={rr['add01d']:5.1f}% P2D={rr['proj2d']:5.1f}% 5cm5={rr['5cm5deg']:5.1f}% Rot={rr['med_rot']:4.1f}°",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for key in ("init", "refined"):
        vals = list(summary[key].values())
        summary[f"{key}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in vals])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in vals])), 2),
            "5cm5deg": round(float(np.mean([v["5cm5deg"] for v in vals])), 2),
            "med_rot": round(float(np.mean([v["med_rot"] for v in vals])), 2),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== GS-Pose GT-Mask MEAN ALL-13 (N={args.n_ref}, stride={args.frame_stride}, {time.time()-t_all:.1f}s) ===")
    print("  Init   :", summary["init_mean"])
    print("  Refined:", summary["refined_mean"])


if __name__ == "__main__":
    main()
