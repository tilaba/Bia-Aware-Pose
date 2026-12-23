#!/usr/bin/env python3
"""
Evaluate open-source OnePose, OnePose++, and GS-Pose (~200 RGB reference views) on ALL 13 LINEMOD objects
under BOTH GT Mask and Official YOLOv5+MobileSAMV2, recording ADD(-S)-0.1d, Proj2D@5px, and Med. Rot.
"""
import argparse
import copy
import json
import os
import sys
import time
import types
from contextlib import nullcontext

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/FoundationPose/sparsegs_rgbd_paper/scripts")

from gaspose.core.bop_io import load_mesh_meters
from gaspose.rgb3dgs.reconstructor_3dgs import select_fps_ref_indices
from gaspose.rgb_only.eval_megapose_linemod_s10 import eval_pose_metrics
from gaspose.rgb_only.eval_setting_b_rgb import LINEMOD_OBJECTS, SYMMETRIC_IDS
from eval_linemod_yolov5_sam import BoxPromptMobileSAM, YOLO_VAL_DIR, load_yolo_box_xyxy


def run_onepose(args, device, sam, models_dir, minfo):
    sys.path.insert(0, "/home/yluo/OnePose")
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus")
    from src.models.extractors.SuperPoint.superpoint import SuperPoint
    from src.models.GATsSPG_architectures.GATs_SuperGlue import GATsSuperGlue
    from eval_onepose_lm_200 import build_onepose_3d_db, infer_onepose_frame

    sp_cfg = {
        "descriptor_dim": 256, "nms_radius": 4, "keypoint_threshold": 0.005,
        "max_keypoints": 1024, "remove_borders": 4,
        "weight_path": "/tmp/onepose_weights/sp/superpoint_v1.pth",
    }
    sp_model = SuperPoint(sp_cfg).to(device).eval()
    ckpt = torch.load("/tmp/onepose_weights/GATsSPG.ckpt", map_location="cpu", weights_only=False)
    ext_sd = {k[len("extractor."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("extractor.")}
    sp_model.load_state_dict(ext_sd, strict=True)
    matcher = GATsSuperGlue(ckpt["hyper_parameters"]).to(device)
    clean_sd = {}
    for k, v in ckpt["state_dict"].items():
        if k.startswith("matcher."):
            clean_sd[k[len("matcher."):]] = v
        elif k.startswith("model."):
            clean_sd[k[len("model."):]] = v
        else:
            clean_sd[k] = v
    matcher.load_state_dict(clean_sd, strict=False)
    matcher.eval()

    if args.ref_selection == "fps" and args.query_mask == "gt":
        out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_onepose_gtmask_fps_n{args.n_ref}_s{args.frame_stride}.json"
    else:
        out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_onepose_n200_proj2d.json"
    summary = {
        "method": "OnePose", "n_ref": args.n_ref, "frame_stride": args.frame_stride,
        "ref_selection": args.ref_selection, "query_mask": args.query_mask, "gt_mask": {},
    }
    if args.query_mask == "both":
        summary["yolov5_sam"] = {}
    print(f"\n=== OnePose Proj2D+ADD (N~{args.n_ref}, stride={args.frame_stride}, refs={args.ref_selection}) ===", flush=True)
    t_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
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

        if args.ref_selection == "fps":
            ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
            ref_set = set(ref_idxs)
            test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        else:
            val_dir = os.path.join(YOLO_VAL_DIR, f"08{oid:02d}-lm{oid}-others", "labels")
            val_im_set = set(int(os.path.splitext(fn)[0]) - 1 for fn in os.listdir(val_dir) if fn.endswith(".txt"))
            fk_to_idx = {int(fk): i for i, fk in enumerate(fks)}
            ref_idxs = [i for i, fk in enumerate(fks) if int(fk) not in val_im_set][: args.n_ref]
            ref_set = set(ref_idxs)
            test_idxs = sorted(fk_to_idx[im_id] for im_id in val_im_set if im_id in fk_to_idx and fk_to_idx[im_id] not in ref_set)[:: args.frame_stride]

        db = build_onepose_3d_db(sp_model, sdir, fks, ref_idxs, R_all, t_all_v, cam, diam_gt, device)
        st_gt = {"add": [], "p2d": [], "rot": []}
        st_ys = {"add": [], "p2d": [], "rot": []}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            H, W = gray.shape[:2]
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            T_gt = infer_onepose_frame(sp_model, matcher, db, gray, msk_gt, K, device)
            ev_gt = eval_pose_metrics(T_gt, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
            st_gt["add"].append(ev_gt["add01d"]); st_gt["p2d"].append(ev_gt["proj2d"]); st_gt["rot"].append(ev_gt["rot_deg"])

            if args.query_mask == "both":
                box = load_yolo_box_xyxy(oid, im_id, H, W)
                if box is not None:
                    msk_ys = sam.segment_box(rgb, box)
                    if int(msk_ys.sum()) >= 30:
                        T_ys = infer_onepose_frame(sp_model, matcher, db, gray, msk_ys, K, device)
                        ev_ys = eval_pose_metrics(T_ys, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                        st_ys["add"].append(ev_ys["add01d"]); st_ys["p2d"].append(ev_ys["proj2d"]); st_ys["rot"].append(ev_ys["rot_deg"])
                    else:
                        st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)
                else:
                    st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)

        summary["gt_mask"][oname] = {
            "add01d": round(100.0 * float(np.mean(st_gt["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st_gt["p2d"])), 2),
            "med_rot": round(float(np.median(st_gt["rot"])), 2),
        }
        if args.query_mask == "both":
            summary["yolov5_sam"][oname] = {
                "add01d": round(100.0 * float(np.mean(st_ys["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st_ys["p2d"])), 2),
                "med_rot": round(float(np.median(st_ys["rot"])), 2),
            }
            print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}% | YS: ADD={summary['yolov5_sam'][oname]['add01d']:5.1f}% P2D={summary['yolov5_sam'][oname]['proj2d']:5.1f}%", flush=True)
        else:
            print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}%", flush=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    splits = ("gt_mask", "yolov5_sam") if args.query_mask == "both" else ("gt_mask",)
    for split in splits:
        summary[f"{split}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in summary[split].values()])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in summary[split].values()])), 2),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    if args.query_mask == "both":
        print(f"==> OnePose MEAN ({time.time()-t_all:.1f}s): GT={summary['gt_mask_mean']} | YS={summary['yolov5_sam_mean']}", flush=True)
    else:
        print(f"==> OnePose MEAN ({time.time()-t_all:.1f}s): GT={summary['gt_mask_mean']}", flush=True)


def run_oneposepp(args, device, sam, models_dir, minfo):
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus")
    sys.path.insert(0, "/tmp/OnePose_Plus_Plus/submodules/LoFTR/src")
    _prof_mod = types.ModuleType("src.utils.profiler")
    class _PassThroughProfiler:
        def __init__(self, *a, **kw): pass
        def profile(self, *a, **kw): return nullcontext()
        def record_function(self, *a, **kw): return nullcontext()
    _prof_mod.PassThroughProfiler = _PassThroughProfiler
    sys.modules["src.utils.profiler"] = _prof_mod
    _pl = types.ModuleType("pytorch_lightning"); _pl.__path__ = []
    _pl_cb = types.ModuleType("pytorch_lightning.callbacks"); _pl_cb.__path__ = []
    _pl_mc = types.ModuleType("pytorch_lightning.callbacks.model_checkpoint")
    class _DummyMC: pass
    _pl_mc.ModelCheckpoint = _DummyMC
    sys.modules["pytorch_lightning"] = _pl
    sys.modules["pytorch_lightning.callbacks"] = _pl_cb
    sys.modules["pytorch_lightning.callbacks.model_checkpoint"] = _pl_mc

    from omegaconf import OmegaConf
    from loftr import LoFTR, default_cfg
    from src.models.OnePosePlus.OnePosePlusModel import OnePosePlus_model
    from eval_oneposepp_lm_200 import build_oneposepp_3d_db, infer_oneposepp_frame

    lcfg = copy.deepcopy(default_cfg)
    lcfg["fine_window_size"] = 9
    lcfg["fine_concat_coarse_feat"] = False
    loftr = LoFTR(config=lcfg).to(device).eval()
    ck_l = torch.load("/tmp/OnePose_Plus_Plus/weights/LoFTR_wsize9.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    loftr.load_state_dict({k.replace("matcher.", ""): v for k, v in ck_l.items()}, strict=True)

    cfg = OmegaConf.load("/tmp/OnePose_Plus_Plus/configs/experiment/inference_LINEMOD.yaml")
    m_cfg = OmegaConf.to_container(cfg.model.OnePosePlus, resolve=True)
    m_cfg["loftr_backbone"]["pretrained"] = None
    model = OnePosePlus_model(m_cfg).to(device).eval()
    ckpt = torch.load("/tmp/OnePose_Plus_Plus/weights/OnePosePlus_model.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[len("matcher."):] if k.startswith("matcher.") else k: v for k, v in ckpt.items()}, strict=False)

    if args.ref_selection == "fps" and args.query_mask == "gt":
        out_json = f"/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_oneposepp_gtmask_fps_n{args.n_ref}_s{args.frame_stride}.json"
    else:
        out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_oneposepp_n200_proj2d.json"
    summary = {
        "method": "OnePose++", "n_ref": args.n_ref, "frame_stride": args.frame_stride,
        "ref_selection": args.ref_selection, "query_mask": args.query_mask, "gt_mask": {},
    }
    if args.query_mask == "both":
        summary["yolov5_sam"] = {}
    print(f"\n=== OnePose++ Proj2D+ADD (N~{args.n_ref}, stride={args.frame_stride}, refs={args.ref_selection}) ===", flush=True)
    t_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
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

        if args.ref_selection == "fps":
            ref_idxs = select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
            ref_set = set(ref_idxs)
            test_idxs = [i for i in range(len(fks)) if i not in ref_set][:: args.frame_stride]
        else:
            val_dir = os.path.join(YOLO_VAL_DIR, f"08{oid:02d}-lm{oid}-others", "labels")
            val_im_set = set(int(os.path.splitext(fn)[0]) - 1 for fn in os.listdir(val_dir) if fn.endswith(".txt"))
            fk_to_idx = {int(fk): i for i, fk in enumerate(fks)}
            ref_idxs = [i for i, fk in enumerate(fks) if int(fk) not in val_im_set][: args.n_ref]
            ref_set = set(ref_idxs)
            test_idxs = sorted(fk_to_idx[im_id] for im_id in val_im_set if im_id in fk_to_idx and fk_to_idx[im_id] not in ref_set)[:: args.frame_stride]

        db = build_oneposepp_3d_db(loftr, sdir, fks, ref_idxs, R_all, t_all_v, cam, diam_gt, device)
        st_gt = {"add": [], "p2d": [], "rot": []}
        st_ys = {"add": [], "p2d": [], "rot": []}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            bgr = cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            H, W = gray.shape[:2]
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            T_gt = infer_oneposepp_frame(model, db, gray, msk_gt, K, device)
            ev_gt = eval_pose_metrics(T_gt, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
            st_gt["add"].append(ev_gt["add01d"]); st_gt["p2d"].append(ev_gt["proj2d"]); st_gt["rot"].append(ev_gt["rot_deg"])

            if args.query_mask == "both":
                box = load_yolo_box_xyxy(oid, im_id, H, W)
                if box is not None:
                    msk_ys = sam.segment_box(rgb, box)
                    if int(msk_ys.sum()) >= 30:
                        T_ys = infer_oneposepp_frame(model, db, gray, msk_ys, K, device)
                        ev_ys = eval_pose_metrics(T_ys, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                        st_ys["add"].append(ev_ys["add01d"]); st_ys["p2d"].append(ev_ys["proj2d"]); st_ys["rot"].append(ev_ys["rot_deg"])
                    else:
                        st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)
                else:
                    st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)

        summary["gt_mask"][oname] = {
            "add01d": round(100.0 * float(np.mean(st_gt["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st_gt["p2d"])), 2),
            "med_rot": round(float(np.median(st_gt["rot"])), 2),
        }
        if args.query_mask == "both":
            summary["yolov5_sam"][oname] = {
                "add01d": round(100.0 * float(np.mean(st_ys["add"])), 2),
                "proj2d": round(100.0 * float(np.mean(st_ys["p2d"])), 2),
                "med_rot": round(float(np.median(st_ys["rot"])), 2),
            }
            print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}% | YS: ADD={summary['yolov5_sam'][oname]['add01d']:5.1f}% P2D={summary['yolov5_sam'][oname]['proj2d']:5.1f}%", flush=True)
        else:
            print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}%", flush=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    splits = ("gt_mask", "yolov5_sam") if args.query_mask == "both" else ("gt_mask",)
    for split in splits:
        summary[f"{split}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in summary[split].values()])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in summary[split].values()])), 2),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    if args.query_mask == "both":
        print(f"==> OnePose++ MEAN ({time.time()-t_all:.1f}s): GT={summary['gt_mask_mean']} | YS={summary['yolov5_sam_mean']}", flush=True)
    else:
        print(f"==> OnePose++ MEAN ({time.time()-t_all:.1f}s): GT={summary['gt_mask_mean']}", flush=True)


def run_gspose(args, device, sam, models_dir, minfo):
    sys.path.insert(0, "/tmp/GSPose")
    from gaspose.rgb_only.eval_gspose_gtmask_lm import (
        LMGSPoseDataset, ModelNet, ModelParams, OptimizationParams, PipelineParams,
        build_gspose_ref_db_gtmask, create_3D_Gaussian_object, gspose_init_and_refine,
    )

    model_net = ModelNet().to(device)
    ckpt = "/tmp/GSPose/weights/model_wights.pth"
    model_net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
    model_net.eval()

    out_json = "/home/yluo/buffer/MAPPose/gaspose/rgb_only/lm_gspose_n200_proj2d.json"
    summary = {"method": "GS-Pose", "n_ref": args.n_ref, "frame_stride": args.frame_stride, "gt_mask": {}, "yolov5_sam": {}}
    print(f"\n=== GS-Pose Proj2D+ADD (N~{args.n_ref}, stride={args.frame_stride}) ===", flush=True)
    t_all = time.time()

    for oid, oname in LINEMOD_OBJECTS.items():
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

        val_dir = os.path.join(YOLO_VAL_DIR, f"08{oid:02d}-lm{oid}-others", "labels")
        val_im_set = set(int(os.path.splitext(fn)[0]) - 1 for fn in os.listdir(val_dir) if fn.endswith(".txt"))
        fk_to_idx = {int(fk): i for i, fk in enumerate(fks)}
        non_val_idxs = [i for i, fk in enumerate(fks) if int(fk) not in val_im_set]
        ref_idxs = non_val_idxs[: args.n_ref] if len(non_val_idxs) >= 100 else select_fps_ref_indices(R_all, t_all_v, n_ref=args.n_ref)
        ref_set = set(ref_idxs)
        test_idxs = sorted(fk_to_idx[im_id] for im_id in val_im_set if im_id in fk_to_idx and fk_to_idx[im_id] not in ref_set)[:: args.frame_stride]

        ref_ds = LMGSPoseDataset(sdir, fks, ref_idxs, R_all, t_all_v, cam, bbox3d, diam_gt)
        tst_ds = LMGSPoseDataset(sdir, fks, test_idxs[:9], R_all, t_all_v, cam, bbox3d, diam_gt)
        ref_db = build_gspose_ref_db_gtmask(model_net, ref_ds, device)

        m_dir = f"/tmp/GSPose/tmp_3dgo_{oid:02d}"
        os.makedirs(m_dir, exist_ok=True)
        p_dummy = argparse.ArgumentParser()
        mp = ModelParams(p_dummy); pp = PipelineParams(p_dummy); op = OptimizationParams(p_dummy)
        g_args = p_dummy.parse_args([])
        gs_m = mp.extract(g_args); gs_p = pp.extract(g_args); gs_o = op.extract(g_args)
        gs_m.source_path = sdir; gs_m.model_path = m_dir
        gs_m.referloader = ref_ds; gs_m.queryloader = tst_ds
        gs_o.iterations = args.gs_iters
        gaussians = create_3D_Gaussian_object(
            gs_m, gs_o, gs_p, testing_iterations=[], saving_iterations=[args.gs_iters],
            checkpoint_iterations=[], checkpoint=None, debug_from=-1, return_gaussian=True
        )

        st_gt = {"add": [], "p2d": [], "rot": []}
        st_ys = {"add": [], "p2d": [], "rot": []}
        for idx in test_idxs:
            fk = fks[idx]; im_id = int(fk)
            rgb = cv2.cvtColor(cv2.imread(os.path.join(sdir, "rgb", f"{im_id:06d}.png")), cv2.COLOR_BGR2RGB)
            msk_gt = cv2.imread(os.path.join(sdir, "mask_visib", f"{im_id:06d}_000000.png"), 0) > 127
            H, W = rgb.shape[:2]
            K = np.array(cam[fk]["cam_K"], dtype=np.float64).reshape(3, 3)
            Kt = torch.as_tensor(K, dtype=torch.float32, device=device)

            _, ref_gt = gspose_init_and_refine(model_net, rgb, msk_gt, K, ref_db, gaussians, gs_p, device, max_steps=args.refine_steps)
            ev_gt = eval_pose_metrics(ref_gt, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
            st_gt["add"].append(ev_gt["add01d"]); st_gt["p2d"].append(ev_gt["proj2d"]); st_gt["rot"].append(ev_gt["rot_deg"])

            box = load_yolo_box_xyxy(oid, im_id, H, W)
            if box is not None:
                msk_ys = sam.segment_box(rgb, box)
                if int(msk_ys.sum()) >= 30:
                    _, ref_ys = gspose_init_and_refine(model_net, rgb, msk_ys, K, ref_db, gaussians, gs_p, device, max_steps=args.refine_steps)
                    ev_ys = eval_pose_metrics(ref_ys, R_all[idx], t_all_v[idx], pts_t, Kt, diam_gt, is_sym, device)
                    st_ys["add"].append(ev_ys["add01d"]); st_ys["p2d"].append(ev_ys["proj2d"]); st_ys["rot"].append(ev_ys["rot_deg"])
                else:
                    st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)
            else:
                st_ys["add"].append(0.0); st_ys["p2d"].append(0.0); st_ys["rot"].append(180.0)

        summary["gt_mask"][oname] = {
            "add01d": round(100.0 * float(np.mean(st_gt["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st_gt["p2d"])), 2),
            "med_rot": round(float(np.median(st_gt["rot"])), 2),
        }
        summary["yolov5_sam"][oname] = {
            "add01d": round(100.0 * float(np.mean(st_ys["add"])), 2),
            "proj2d": round(100.0 * float(np.mean(st_ys["p2d"])), 2),
            "med_rot": round(float(np.median(st_ys["rot"])), 2),
        }
        print(f"  [{oid:02d} {oname:11s}] ({time.time()-t0:4.1f}s) | GT: ADD={summary['gt_mask'][oname]['add01d']:5.1f}% P2D={summary['gt_mask'][oname]['proj2d']:5.1f}% | YS: ADD={summary['yolov5_sam'][oname]['add01d']:5.1f}% P2D={summary['yolov5_sam'][oname]['proj2d']:5.1f}%", flush=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)

    for split in ("gt_mask", "yolov5_sam"):
        summary[f"{split}_mean"] = {
            "add01d": round(float(np.mean([v["add01d"] for v in summary[split].values()])), 2),
            "proj2d": round(float(np.mean([v["proj2d"] for v in summary[split].values()])), 2),
        }
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> GS-Pose MEAN ({time.time()-t_all:.1f}s): GT={summary['gt_mask_mean']} | YS={summary['yolov5_sam_mean']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True, choices=["onepose", "oneposepp", "gspose"])
    parser.add_argument("--lm_root", type=str, default="/home/yluo/datasplace/lm")
    parser.add_argument("--n_ref", type=int, default=200)
    parser.add_argument("--frame_stride", type=int, default=10)
    parser.add_argument("--ref_selection", type=str, default="native", choices=["native", "fps"])
    parser.add_argument("--query_mask", type=str, default="both", choices=["gt", "both"])
    parser.add_argument("--gs_iters", type=int, default=5000)
    parser.add_argument("--refine_steps", type=int, default=400)
    args = parser.parse_args()

    device = torch.device("cuda")
    sam = BoxPromptMobileSAM(device=device) if args.query_mask == "both" else None
    models_dir = os.path.join(args.lm_root, "models_eval")
    if not os.path.isdir(models_dir):
        models_dir = os.path.join(args.lm_root, "models")
    minfo = json.load(open(os.path.join(models_dir, "models_info.json")))

    if args.method == "onepose":
        run_onepose(args, device, sam, models_dir, minfo)
    elif args.method == "oneposepp":
        run_oneposepp(args, device, sam, models_dir, minfo)
    elif args.method == "gspose":
        run_gspose(args, device, sam, models_dir, minfo)


if __name__ == "__main__":
    main()
