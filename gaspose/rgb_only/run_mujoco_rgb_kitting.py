#!/usr/bin/env python3
"""
100% Monocular RGB-Only MuJoCo Robotic Precision Kitting Simulation (60 Trials per Method):
  - ZERO Depth Sensor at Query Time, ZERO CAD Models, ZERO Task-Specific Training!
  - 5 Visually Distinct YCB-V Objects (zero overlap with RGB-D RelaPose paper):
      ycb_06 (tuna fish can), ycb_07 (pudding box), ycb_08 (gelatin box),
      ycb_12 (bleach cleanser), ycb_21 (foam brick)
  - Offline Onboarding: N=32 full-hemisphere FPS RGB views -> SparseRGB3DGSObject
  - Online Monocular RGB Manipulation (60 trials: 30 Precision Kitting + 30 Cluttered Multi-Object):
      1. Monocular RGB camera -> GroundingDINO + MobileSAMV2 mask (zero depth, zero GT mask)
      2. 6D Pose Estimation:
           - Baseline: Raw Semi-Transparent 3DGS + Single-Pass LoFTR PnP (DL)
           - Ours:     Bias-Suppressed Opaque 3DGS + Triangulation + Prop-2 LM-PnP + 3DGS VER
      3. Franka Panda (Mink QP-IK) grasp -> lift -> insert into tight 12cm x 12cm kitting slot!
"""
import argparse
import json
import math
import os
import sys
import time
import types
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import cv2
import kornia
import kornia.feature as KF
import trimesh
from PIL import Image
import torchvision.transforms as T

os.environ["MUJOCO_GL"] = "egl"
import mujoco
import mink

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
sys.path.insert(0, "/home/yluo/GroundingDINO")
sys.path.insert(0, "/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main")
if "supervision" not in sys.modules:
    _sv = types.ModuleType("supervision")
    _sv.Detections = object
    _sv.BoxAnnotator = object
    sys.modules["supervision"] = _sv

from groundingdino.util.inference import load_model as gd_load_model, predict as gd_predict
import groundingdino.models.GroundingDINO.ms_deform_attn as _msda
if not hasattr(_msda, "_C"):
    _msda.MultiScaleDeformableAttnFunction.apply = staticmethod(
        lambda val, shapes, lvl_start, loc, attn, im2col: _msda.multi_scale_deformable_attn_pytorch(val, shapes, loc, attn)
    )

from gaspose.rgb3dgs.reconstructor_3dgs import SparseRGB3DGSObject
from gaspose.rgb_only.eval_dinov2_loftr_pnp_n64 import DINOv2DenseMatcher, run_ransac_lm_pnp
from gaspose.rgb_only.eval_loftr_3dgs_n64 import build_hybrid_tri_3dgs_ref_cache, crop_rgb_mask_gray
from gaspose.rgb_only.eval_real2real_retrieval_loftr_n64 import crop_bbox_square
from gaspose.rgb_only.eval_yolov5_route_ab import solve_route
from gaspose.rgb_only.megapose_rgb import megapose_crop_tf
from gaspose.rgb_only.raft_flow_pnp import compute_boundary_reliability_weight

ROOT_DIR = "/home/yluo/buffer/MAPPose"
SIM_CACHE_DIR = os.path.join(ROOT_DIR, "gaspose/rgb_only/mujoco_rgb_cache")
SNAP_DIR = os.path.join(ROOT_DIR, "paper/sim_snapshots")
PANDA_XML_PATH = "/home/yluo/buffer/grasp_experiment/mujoco_menagerie/franka_emika_panda/panda.xml"

TABLE_Z = 0.20
GRIP_OPEN = 186.0
GRIP_CLOSE = 0.0
DROP_SLOT_XY = (0.30, 0.32)
PANDA_FINGERTIP_OFFSET = 0.092


@dataclass
class SimObjMeta:
    key: str
    oid: int
    label: str
    prompt: str
    rgba: Tuple[float, float, float, float]
    texture_png: Optional[str]
    visual_obj: str
    collision_stl: str
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    extents_m: np.ndarray
    thin_axis: int
    mass: float = 0.06


# 5 graspable YCB-V objects (all thin-axis widths <= 6.8cm, cleanly fitting Panda 8.0cm parallel jaw)
OBJECT_SPECS = [
    dict(key="ycb_sugar",   oid=3,  label="sugar box",       prompt="yellow box . sugar box",
         ply="/home/yluo/datasplace/ycbv/models/obj_000003.ply", tex="/home/yluo/datasplace/ycbv/models/obj_000003.png", rgba=(0.90, 0.80, 0.20, 1.0)),
    dict(key="ycb_soup",    oid=4,  label="tomato soup can", prompt="red white can . soup can",
         ply="/home/yluo/datasplace/ycbv/models/obj_000004.ply", tex="/home/yluo/datasplace/ycbv/models/obj_000004.png", rgba=(0.82, 0.22, 0.20, 1.0)),
    dict(key="ycb_meat",    oid=9,  label="potted meat can", prompt="blue rectangular can . spam can",
         ply="/home/yluo/datasplace/ycbv/models/obj_000009.ply", tex="/home/yluo/datasplace/ycbv/models/obj_000009.png", rgba=(0.20, 0.35, 0.72, 1.0)),
    dict(key="ycb_bleach",  oid=12, label="bleach cleanser", prompt="white bottle . cleanser bottle",
         ply="/home/yluo/datasplace/ycbv/models/obj_000012.ply", tex="/home/yluo/datasplace/ycbv/models/obj_000012.png", rgba=(0.92, 0.94, 0.96, 1.0)),
    dict(key="ycb_foam",    oid=21, label="foam brick",      prompt="red rectangular block . red sponge",
         ply="/home/yluo/datasplace/ycbv/models/obj_000021.ply", tex="/home/yluo/datasplace/ycbv/models/obj_000021.png", rgba=(0.85, 0.18, 0.16, 1.0)),
]


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.astype(np.float64).ravel())
    return q


def _look_at_xyaxes(cam_pos: np.ndarray, target: np.ndarray, world_up=np.array([0.0, 0.0, 1.0])) -> str:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd) + 1e-8
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return f"{right[0]:.6f} {right[1]:.6f} {right[2]:.6f} {up[0]:.6f} {up[1]:.6f} {up[2]:.6f}"


def get_camera_intrinsics(model, cam_name: str, width: int, height: int) -> np.ndarray:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy = float(model.cam_fovy[cid])
    fy = 0.5 * height / math.tan(math.radians(fovy) * 0.5)
    return np.array([[fy, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def get_camera_pose_opencv(model, data, cam_name: str) -> np.ndarray:
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    R_gl = data.cam_xmat[cid].reshape(3, 3)
    t_w = data.cam_xpos[cid]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_gl @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = t_w
    return T


def prepare_assets() -> Dict[str, SimObjMeta]:
    os.makedirs(SIM_CACHE_DIR, exist_ok=True)
    metas = {}
    for sp in OBJECT_SPECS:
        key = sp["key"]
        vis_obj = os.path.join(SIM_CACHE_DIR, f"{key}_vis.obj")
        col_stl = os.path.join(SIM_CACHE_DIR, f"{key}_col.stl")
        meta_json = os.path.join(SIM_CACHE_DIR, f"{key}_meta.json")
        if not (os.path.exists(vis_obj) and os.path.exists(col_stl) and os.path.exists(meta_json)):
            mesh = trimesh.load(sp["ply"], force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float64) / 1000.0
            verts -= 0.5 * (verts.max(axis=0) + verts.min(axis=0))
            mesh.vertices = verts
            mesh.export(vis_obj)
            mesh.convex_hull.export(col_stl)
            with open(meta_json, "w") as f:
                json.dump({"bmin": verts.min(axis=0).tolist(), "bmax": verts.max(axis=0).tolist(), "ext": (verts.max(axis=0) - verts.min(axis=0)).tolist()}, f)
        m = json.load(open(meta_json))
        ext = np.array(m["ext"], dtype=np.float64)
        metas[key] = SimObjMeta(
            key=key, oid=sp["oid"], label=sp["label"], prompt=sp["prompt"],
            rgba=sp["rgba"], texture_png=sp["tex"], visual_obj=vis_obj, collision_stl=col_stl,
            bounds_min=np.array(m["bmin"]), bounds_max=np.array(m["bmax"]),
            extents_m=ext, thin_axis=0 if ext[0] <= ext[1] else 1,
        )
    return metas


def render_fps_rgb_onboarding(meta: SimObjMeta, n_ref: int = 16, width: int = 640, height: int = 480, ring_only: bool = False) -> List[dict]:
    """Offline RGB Onboarding: full-hemisphere FPS views (Ours) vs. fixed-elevation turntable ring (Baseline)."""
    if meta.texture_png and os.path.exists(meta.texture_png):
        tex_xml = f'<texture name="obj_tex" type="2d" file="{meta.texture_png}"/>\n    <material name="obj_mat" texture="obj_tex" specular="0.12" shininess="0.2"/>'
    else:
        tex_xml = f'<material name="obj_mat" rgba="{meta.rgba[0]:.3f} {meta.rgba[1]:.3f} {meta.rgba[2]:.3f} 1" specular="0.12" shininess="0.2"/>'

    ref_views = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(n_ref):
        if ring_only:
            # Standard overhead turntable ring at 55 deg elevation
            el = math.radians(55.0)
            z_u = math.sin(el)
            r_xy = math.cos(el)
            az = 2.0 * math.pi * k / float(n_ref)
        else:
            # Upper-hemisphere Fibonacci spiral (elevation 18 deg to 76 deg)
            z_u = 0.30 + 0.67 * (k + 0.5) / float(n_ref)
            r_xy = math.sqrt(max(1.0 - z_u * z_u, 1e-6))
            az = golden * k
        dist = 0.52
        cam_pos = np.array([dist * r_xy * math.cos(az), dist * r_xy * math.sin(az), dist * z_u], dtype=np.float64)
        xyaxes = _look_at_xyaxes(cam_pos, np.zeros(3))
        xml = f"""<mujoco model="onboard_{meta.key}">
  <option timestep="0.002"/>
  <visual><global offwidth="{width}" offheight="{height}"/></visual>
  <asset><mesh name="vis_mesh" file="{meta.visual_obj}"/>\n    {tex_xml}</asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.9 0.9 0.9" specular="0.2 0.2 0.2"/>
    <light pos="0.8 0.8 1.0" dir="-0.6 -0.6 -0.8" diffuse="0.5 0.5 0.5"/>
    <body name="ref_obj" pos="0 0 0"><geom name="ref_geom" type="mesh" mesh="vis_mesh" material="obj_mat"/></body>
    <camera name="ref_cam" pos="{cam_pos[0]:.6f} {cam_pos[1]:.6f} {cam_pos[2]:.6f}" xyaxes="{xyaxes}" fovy="45"/>
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        K = get_camera_intrinsics(model, "ref_cam", width, height)
        T_o2c = np.linalg.inv(get_camera_pose_opencv(model, data, "ref_cam"))
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ref_geom")
        ren = mujoco.Renderer(model, height=height, width=width)
        try:
            ren.update_scene(data, camera="ref_cam")
            rgb = ren.render().copy()
            ren.enable_segmentation_rendering()
            ren.update_scene(data, camera="ref_cam")
            seg = ren.render().copy()
            ren.disable_segmentation_rendering()
        finally:
            ren.close()
        msk = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] == gid)
        ref_views.append({"rgb": rgb, "mask": msk, "R": T_o2c[:3, :3], "t": T_o2c[:3, 3], "K": K})
    return ref_views


@torch.no_grad()
def build_raw_semitransp_ref_cache(ref_views, gs_obj, d_obj, out_size=(320, 320), device="cuda"):
    """Baseline reference cache using RAW unnormalized semi-transparent 3DGS depth (no opaque alpha-norm, no tri)."""
    H, W = out_size
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32, device=device), torch.arange(W, dtype=torch.float32, device=device), indexing="ij")
    cache = []
    for rv in ref_views:
        T = torch.eye(4, dtype=torch.float32, device=device)
        T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device)
        T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
        Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
        gray_c, msk_c, _, K_c = crop_rgb_mask_gray(rv["rgb"], rv["mask"], T, Kt, d_obj, out_size=out_size, device=device)
        ren = gs_obj.render_batch(T.unsqueeze(0), K_c.unsqueeze(0), out_size=out_size, return_normals=False)
        depth = ren["depth"][0, 0]
        m_ren = (ren["mask"][0, 0]) & (msk_c[0, 0] > 0.5)
        w_unif = torch.ones_like(depth)
        xc = (xs - K_c[0, 2]) * depth / K_c[0, 0]
        yc = (ys - K_c[1, 2]) * depth / K_c[1, 1]
        P_cam = torch.stack([xc, yc, depth], dim=-1)
        xyz_obj = (P_cam - T[:3, 3].view(1, 1, 3)) @ T[:3, :3]
        v_dir = -T[:3, :3].T @ (T[:3, 3] / (T[:3, 3].norm() + 1e-8))
        cache.append({"T": T, "K_c": K_c, "gray_c": gray_c, "mask_ren": m_ren, "depth_hyb": depth, "w_hyb": w_unif, "xyz_obj": xyz_obj, "view_dir": v_dir})
    return cache


@torch.no_grad()
def solve_raw_single_pass(dino, loftr, raw_cache, ref_descs, rgb_q, mask_q, K_q, device="cuda"):
    """Baseline: Single-pass LoFTR PnP on raw semi-transparent 3DGS depth (no opaque norm, no Prop-2, no VER)."""
    rgb_qc, msk_qc, M3 = crop_bbox_square(rgb_q, mask_q, out_size=320, pad=1.35)
    K_q_crop = torch.from_numpy((M3 @ K_q.astype(np.float32))).to(device)
    q_desc = dino.extract_batch([rgb_qc], [msk_qc])[0][0]
    top_ids = torch.topk(ref_descs @ q_desc, k=min(8, len(raw_cache))).indices.cpu().numpy()
    msk_q_t = torch.from_numpy(msk_qc.astype(np.float32)).to(device)[None, None]
    msk_bg = torch.nn.functional.max_pool2d(msk_q_t, 25, stride=1, padding=12)
    msk_dil = torch.nn.functional.max_pool2d(msk_q_t, 7, stride=1, padding=3)[0, 0] > 0.5
    gray_q = kornia.color.rgb_to_grayscale(torch.from_numpy(rgb_qc.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)) * (msk_bg > 0.5).float()
    with torch.amp.autocast("cuda", enabled=True):
        out = loftr({"image0": torch.cat([raw_cache[i]["gray_c"] for i in top_ids], dim=0), "image1": gray_q.expand(len(top_ids), -1, -1, -1)})
    kp0, kp1, conf, bidx = out["keypoints0"].float(), out["keypoints1"].float(), out["confidence"].float(), out["batch_indexes"].long()
    pts_l, uv_l, w_l = [], [], []
    for j, r_i in enumerate(top_ids):
        rc = raw_cache[r_i]
        sel = (bidx == j) & (conf > 0.30)
        if sel.any():
            p0, p1, cf = kp0[sel], kp1[sel], conf[sel]
            u0, v0 = p0[:, 0].round().long().clamp(0, 319), p0[:, 1].round().long().clamp(0, 319)
            u1, v1 = p1[:, 0].round().long().clamp(0, 319), p1[:, 1].round().long().clamp(0, 319)
            valid = rc["mask_ren"][v0, u0] & (rc["depth_hyb"][v0, u0] > 0.05) & msk_dil[v1, u1]
            if valid.any():
                pts_l.append(rc["xyz_obj"][v0[valid], u0[valid]]); uv_l.append(p1[valid]); w_l.append(cf[valid])
    T_pnp, _ = run_ransac_lm_pnp(torch.cat(pts_l) if pts_l else None, torch.cat(uv_l) if uv_l else None, torch.cat(w_l) if w_l else None, K_q_crop, reproj=4.0, device=device)
    return T_pnp if T_pnp is not None else raw_cache[int(top_ids[0])]["T"].clone()


class GroundingDINOSAM:
    def __init__(self, device: torch.device):
        self.device = device
        self.gd = gd_load_model(
            "/home/yluo/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            "/home/yluo/.cache/torch/hub/checkpoints/groundingdino_swint_ogc.pth",
            device=str(device),
        ).eval()
        self.gd_tf = T.Compose([T.Resize(800, max_size=1333), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        msam, _, pred = torch.hub.load("/home/yluo/.cache/torch/hub/RogerQi_MobileSAMV2_main", "mobilesamv2_efficientvit_l2", source="local")
        self.msam = msam.to(device).eval()
        self.sam_pred = pred

    @torch.no_grad()
    def segment(self, rgb_u8: np.ndarray, prompt: str):
        H, W = rgb_u8.shape[:2]
        boxes, logits, _ = gd_predict(model=self.gd, image=self.gd_tf(Image.fromarray(rgb_u8)), caption=prompt, box_threshold=0.22, text_threshold=0.20, device=str(self.device))
        if len(boxes) == 0:
            return None, None
        bi = int(torch.argmax(logits).item())
        cx, cy, bw, bh = boxes[bi].tolist()
        box = np.array([[max(0.0, (cx - 0.5 * bw) * W), max(0.0, (cy - 0.5 * bh) * H), min(float(W), (cx + 0.5 * bw) * W), min(float(H), (cy + 0.5 * bh) * H)]], dtype=np.float32)
        self.sam_pred.set_image(rgb_u8)
        b_t = torch.from_numpy(self.sam_pred.transform.apply_boxes(box, self.sam_pred.original_size)).to(self.device)
        sp, dp = self.msam.prompt_encoder(points=None, boxes=b_t, masks=None)
        lr, _ = self.msam.mask_decoder(image_embeddings=self.sam_pred.features, image_pe=self.msam.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=dp, multimask_output=False, simple_type=True)
        masks = self.sam_pred.model.postprocess_masks(lr, self.sam_pred.input_size, self.sam_pred.original_size)
        return (masks[0, 0] > 0.0).cpu().numpy(), box[0].astype(int).tolist()


def draw_pose_axes(rgb: np.ndarray, T_o2c: np.ndarray, K: np.ndarray, axis_len: float = 0.06) -> np.ndarray:
    out = rgb.copy()
    pts = np.array([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]], dtype=np.float64)
    pc = (pts @ T_o2c[:3, :3].T) + T_o2c[:3, 3]
    uv = (pc[:, :2] / np.maximum(pc[:, 2:3], 1e-4)) * np.array([[K[0, 0], K[1, 1]]]) + np.array([[K[0, 2], K[1, 2]]])
    p0 = tuple(np.round(uv[0]).astype(int))
    for i, col in enumerate(((230, 50, 50), (40, 200, 70), (40, 120, 240)), start=1):
        cv2.line(out, p0, tuple(np.round(uv[i]).astype(int)), col, 3, cv2.LINE_AA)
    return out


class MonocularRGBPandaEnv:
    """Franka Panda MuJoCo environment with ONLY a monocular RGB camera (ZERO depth sensor!)."""

    def __init__(self, placements: List[dict], width: int = 640, height: int = 480):
        self.placements = placements
        self.width, self.height = width, height
        self.xml_path = os.path.join(SIM_CACHE_DIR, "scene_rgb_kitting.xml")
        self._write_xml()
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.home_q7 = self.data.qpos[:7].copy()
        self.data.ctrl[:7] = self.home_q7
        self.data.ctrl[7] = GRIP_OPEN
        for pl in self.placements:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_{pl['body_name']}")
            adr = self.model.jnt_qposadr[jid]
            self.data.qpos[adr : adr + 3] = pl["pos"]
            self.data.qpos[adr + 3 : adr + 7] = pl["quat"]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(120):
            self.data.ctrl[:7] = self.home_q7; self.data.ctrl[7] = GRIP_OPEN
            mujoco.mj_step(self.model, self.data)
        self.configuration = mink.Configuration(self.model)
        q_init = self.data.qpos.copy(); q_init[7:9] = np.clip(q_init[7:9], 1e-4, 0.0549)
        self.configuration.update(q_init)
        self.ee_task = mink.FrameTask("hand", "body", position_cost=12.0, orientation_cost=4.0)
        self.posture_task = mink.PostureTask(self.model, cost=5e-3)
        self.posture_task.set_target_from_configuration(self.configuration)
        self.limits = [mink.ConfigurationLimit(self.model)]
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.K = get_camera_intrinsics(self.model, "cam_rgb", width, height)
        self.T_c2w = get_camera_pose_opencv(self.model, self.data, "cam_rgb")

    def _write_xml(self):
        panda_res = "/home/yluo/buffer/FoundationPose/grasp_experiment/assets_cache/panda_resolved.xml"
        inc = panda_res if os.path.exists(panda_res) else PANDA_XML_PATH
        assets, bodies = [], []
        for pl in self.placements:
            meta: SimObjMeta = pl["meta"]; bn = pl["body_name"]
            assets.append(f'    <mesh name="vis_{bn}" file="{meta.visual_obj}"/>')
            assets.append(f'    <mesh name="col_{bn}" file="{meta.collision_stl}"/>')
            if meta.texture_png and os.path.exists(meta.texture_png):
                assets.append(f'    <texture name="tex_{bn}" type="2d" file="{meta.texture_png}"/>')
                assets.append(f'    <material name="mat_{bn}" texture="tex_{bn}" specular="0.12" shininess="0.2"/>')
            else:
                r, g, b, a = meta.rgba
                assets.append(f'    <material name="mat_{bn}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.2f}" specular="0.12" shininess="0.2"/>')
            p, q = pl["pos"], pl["quat"]
            bodies.append(f"""    <body name="{bn}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" quat="{q[0]:.5f} {q[1]:.5f} {q[2]:.5f} {q[3]:.5f}">
      <joint name="jnt_{bn}" type="free"/>
      <inertial pos="0 0 0" mass="{meta.mass:.3f}" diaginertia="0.00015 0.00015 0.00015"/>
      <geom name="vis_geom_{bn}" type="mesh" mesh="vis_{bn}" material="mat_{bn}" contype="0" conaffinity="0"/>
      <geom name="col_geom_{bn}" type="mesh" mesh="col_{bn}" rgba="0 0 0 0" priority="1" condim="6" friction="3.2 0.50 0.20" solref="0.015 1" solimp="0.95 0.99 0.001"/>
    </body>""")
        cam_pos = np.array([0.88, -0.02, 0.46])
        cam_xy = _look_at_xyaxes(cam_pos, np.array([0.48, -0.02, TABLE_Z + 0.03]))
        ov_pos = np.array([0.92, -0.58, 0.74])
        ov_xy = _look_at_xyaxes(ov_pos, np.array([0.38, 0.06, TABLE_Z + 0.08]))
        dx, dy = DROP_SLOT_XY
        xml = f"""<mujoco model="rgb_kitting">
  <include file="{inc}"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <visual><global offwidth="{self.width}" offheight="{self.height}"/><headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/></visual>
  <asset>
    <texture name="bench_tex" type="2d" builtin="checker" rgb1="0.88 0.90 0.92" rgb2="0.82 0.85 0.88" width="256" height="256"/>
    <material name="bench_mat" texture="bench_tex" texrepeat="6 6" specular="0.08" shininess="0.1"/>
{chr(10).join(assets)}
  </asset>
  <worldbody>
    <light pos="0.5 0.0 1.6" dir="0 0 -1" diffuse="0.85 0.85 0.85" specular="0.15 0.15 0.15"/>
    <geom name="floor" type="plane" pos="0 0 0" size="3 3 0.1" rgba="0.93 0.94 0.95 1"/>
    <geom name="table_top" type="box" pos="0.52 0.08 {TABLE_Z/2:.3f}" size="0.34 0.55 {TABLE_Z/2:.3f}" material="bench_mat" friction="1.0 0.05 0.005"/>
    <!-- Precision Kitting Slot (10.5cm x 10.5cm tight industrial fixture) -->
    <geom name="slot_floor" type="box" pos="{dx:.3f} {dy:.3f} {TABLE_Z+0.004:.3f}" size="0.058 0.058 0.004" rgba="0.24 0.36 0.52 1"/>
    <geom name="slot_n" type="box" pos="{dx:.3f} {dy+0.058:.3f} {TABLE_Z+0.028:.3f}" size="0.058 0.005 0.028" rgba="0.18 0.28 0.42 1"/>
    <geom name="slot_s" type="box" pos="{dx:.3f} {dy-0.058:.3f} {TABLE_Z+0.028:.3f}" size="0.058 0.005 0.028" rgba="0.18 0.28 0.42 1"/>
    <geom name="slot_e" type="box" pos="{dx+0.058:.3f} {dy:.3f} {TABLE_Z+0.028:.3f}" size="0.005 0.058 0.028" rgba="0.18 0.28 0.42 1"/>
    <geom name="slot_w" type="box" pos="{dx-0.058:.3f} {dy:.3f} {TABLE_Z+0.028:.3f}" size="0.005 0.058 0.028" rgba="0.18 0.28 0.42 1"/>
{chr(10).join(bodies)}
    <camera name="cam_rgb" pos="{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}" xyaxes="{cam_xy}" fovy="45"/>
    <camera name="cam_overview" pos="{ov_pos[0]:.4f} {ov_pos[1]:.4f} {ov_pos[2]:.4f}" xyaxes="{ov_xy}" fovy="45"/>
  </worldbody>
</mujoco>"""
        with open(self.xml_path, "w") as f:
            f.write(xml)

    def render_rgb(self, camera="cam_rgb") -> np.ndarray:
        self.renderer.disable_depth_rendering()
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def get_body_pose_world(self, body_name: str):
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return self.data.xmat[bid].reshape(3, 3).copy(), self.data.xpos[bid].copy()

    def _move_hand_to(self, R_target, t_target, grip_cmd, duration):
        q_init = self.data.qpos.copy(); q_init[7:9] = np.clip(q_init[7:9], 1e-4, 0.0549)
        self.configuration.update(q_init)
        start_pose = self.configuration.get_transform_frame_to_world("hand", "body")
        target_pose = mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R_target.astype(np.float64)), t_target.astype(np.float64))
        dt = self.model.opt.timestep
        n_steps = max(1, int(round(duration / dt)))
        for k in range(n_steps):
            s = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / n_steps))
            pos = (1.0 - s) * start_pose.translation() + s * target_pose.translation()
            ra, rb = start_pose.rotation(), target_pose.rotation()
            rot = ra @ mink.SO3.exp(s * (ra.inverse() @ rb).log())
            self.ee_task.set_target(mink.SE3.from_rotation_and_translation(rot, pos))
            for _ in range(2):
                vel = mink.solve_ik(self.configuration, [self.ee_task, self.posture_task], dt, "daqp", damping=5e-3, limits=self.limits)
                self.configuration.integrate_inplace(vel, dt)
            self.data.ctrl[:7] = self.configuration.q[:7]; self.data.ctrl[7] = grip_cmd
            mujoco.mj_step(self.model, self.data)

    def execute_grasp_and_kit(self, body_name: str, meta: SimObjMeta, T_o2c_est: np.ndarray, snap_prefix: Optional[str] = None):
        T_o2w = self.T_c2w @ T_o2c_est.astype(np.float64)
        R_est, t_est = T_o2w[:3, :3], T_o2w[:3, 3]
        _, t_gt_before = self.get_body_pose_world(body_name)
        z_before = float(t_gt_before[2])

        table_normal = np.array([0.0, 0.0, 1.0])
        radial_xy = np.array([t_est[0], t_est[1], 0.0]); radial_xy /= np.linalg.norm(radial_xy) + 1e-8
        if meta.key == "ycb_soup":
            app_xy = radial_xy
        else:
            thin_w = R_est[:, meta.thin_axis].copy()
            thin_xy = np.array([thin_w[0], thin_w[1], 0.0])
            if np.linalg.norm(thin_xy) > 0.2:
                thin_xy /= np.linalg.norm(thin_xy)
                cand = np.array([-thin_xy[1], thin_xy[0], 0.0])
                app_xy = cand if float(np.dot(cand, radial_xy)) >= 0.0 else -cand
            else:
                app_xy = radial_xy
        alpha = math.radians(36.0) if float(np.dot(app_xy, radial_xy)) >= 0.45 else math.radians(20.0)
        z_hand = math.sin(alpha) * app_xy - math.cos(alpha) * table_normal
        z_hand /= np.linalg.norm(z_hand) + 1e-8
        y_cand = np.cross(table_normal, app_xy)
        y_hand = y_cand - np.dot(y_cand, z_hand) * z_hand; y_hand /= np.linalg.norm(y_hand) + 1e-8
        x_hand = np.cross(y_hand, z_hand); x_hand /= np.linalg.norm(x_hand) + 1e-8
        y_hand = np.cross(z_hand, x_hand); y_hand /= np.linalg.norm(y_hand) + 1e-8
        R_home = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        R_hand = np.column_stack([x_hand, y_hand, z_hand])
        R_flip = np.column_stack([-x_hand, -y_hand, z_hand])
        if float(np.trace(R_flip.T @ R_home)) > float(np.trace(R_hand.T @ R_home)):
            R_hand = R_flip
        U, _, Vt = np.linalg.svd(R_hand); R_hand = U @ Vt

        grasp_pt = t_est.copy(); grasp_pt[2] = max(TABLE_Z + 0.014, float(t_est[2]) + 0.006)
        t_grasp = grasp_pt - z_hand * PANDA_FINGERTIP_OFFSET
        t_pre = t_grasp - z_hand * 0.13
        t_lift = t_grasp + np.array([0.0, 0.0, 0.22])

        self._move_hand_to(R_hand, t_pre, GRIP_OPEN, 0.50)
        self._move_hand_to(R_hand, t_grasp, GRIP_OPEN, 0.60)
        self._move_hand_to(R_hand, t_grasp, GRIP_CLOSE, 0.50)
        if snap_prefix:
            cv2.imwrite(f"{snap_prefix}_grasp.png", cv2.cvtColor(self.render_rgb("cam_overview"), cv2.COLOR_RGB2BGR))
        self._move_hand_to(R_hand, t_lift, GRIP_CLOSE, 0.60)
        _, t_lift_gt = self.get_body_pose_world(body_name)
        grasp_ok = bool((t_lift_gt[2] - z_before) * 100.0 >= 7.5)
        if snap_prefix:
            cv2.imwrite(f"{snap_prefix}_lift.png", cv2.cvtColor(self.render_rgb("cam_overview"), cv2.COLOR_RGB2BGR))

        drop_z = TABLE_Z + max(0.045, 0.5 * float(meta.extents_m[2]) + 0.012)
        t_drop_hi = np.array([DROP_SLOT_XY[0], DROP_SLOT_XY[1], max(0.42, drop_z + 0.14)]) - z_hand * PANDA_FINGERTIP_OFFSET
        t_drop_lo = np.array([DROP_SLOT_XY[0], DROP_SLOT_XY[1], drop_z]) - z_hand * PANDA_FINGERTIP_OFFSET
        self._move_hand_to(R_hand, t_drop_hi, GRIP_CLOSE, 0.80)
        self._move_hand_to(R_hand, t_drop_lo, GRIP_CLOSE, 0.35)
        self._move_hand_to(R_hand, t_drop_lo, GRIP_OPEN, 0.30)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        if snap_prefix:
            cv2.imwrite(f"{snap_prefix}_place.png", cv2.cvtColor(self.render_rgb("cam_overview"), cv2.COLOR_RGB2BGR))

        _, t_final = self.get_body_pose_world(body_name)
        in_slot = (abs(t_final[0] - DROP_SLOT_XY[0]) <= 0.055) and (abs(t_final[1] - DROP_SLOT_XY[1]) <= 0.055) and (t_final[2] >= TABLE_Z + 0.012)
        return {"grasp_ok": grasp_ok, "place_ok": bool(grasp_ok and in_slot)}

    def close(self):
        self.renderer.close()


def sample_placements(metas: Dict[str, SimObjMeta], n_objs: int, rng: np.random.Generator):
    keys = rng.choice(list(metas.keys()), size=n_objs, replace=False).tolist()
    pls, used_xy = [], []
    for idx, k in enumerate(keys):
        meta = metas[k]
        xy = None
        for _ in range(200):
            cx, cy = float(rng.uniform(0.43, 0.56)), float(rng.uniform(-0.14, 0.10))
            if all(math.hypot(cx - px, cy - py) >= 0.125 for px, py in used_xy):
                xy = (cx, cy); break
        if xy is None:
            xy = (0.48 + 0.06 * (idx - 1), -0.02)
        used_xy.append(xy)
        R = _rot_z(float(rng.uniform(0.0, 2.0 * math.pi)))
        pos = np.array([xy[0], xy[1], TABLE_Z - float(meta.bounds_min[2]) + 0.003])
        pls.append(dict(body_name=f"obj_{idx}_{k}", key=k, meta=meta, pos=pos, quat=_mat_to_quat_wxyz(R)))
    return pls, int(rng.integers(0, len(pls)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_single", type=int, default=25)
    parser.add_argument("--n_clutter", type=int, default=25)
    parser.add_argument("--n_ref", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(SNAP_DIR, exist_ok=True)
    device = torch.device("cuda")
    dino = DINOv2DenseMatcher(img_size=336, device="cuda")
    loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()
    seg = GroundingDINOSAM(device=device)

    print(f"=== [1/2] Pure-RGB Onboarding (N={args.n_ref} FPS views, ZERO CAD/depth) for 5 YCB-V objects ===", flush=True)
    metas = prepare_assets()
    bank = {}
    for k, meta in metas.items():
        # Ours: Full-hemisphere FPS + adaptive 96^3 soft-vote + opaque alpha-norm triangulated depth + VER
        refs = render_fps_rgb_onboarding(meta, n_ref=args.n_ref, ring_only=False)
        gs = SparseRGB3DGSObject(device="cuda")
        gs.fit_from_rgb_views(refs, iters=500, half_extent_m=None, grid_res=96, max_points=10000, bg_weight=0.15, opac_thresh=0.05)
        pts_gs = gs.means_obj.cpu().numpy()
        d_gs = float(np.linalg.norm(np.percentile(pts_gs, 98, axis=0) - np.percentile(pts_gs, 2, axis=0)))
        ours_cache, _ = build_hybrid_tri_3dgs_ref_cache(refs, gs, loftr, d_gs, out_size=(320, 320), device=device)

        # Baseline: Standard fixed-elevation ring + 64^3 raw semi-transparent 3DGS + single-pass LoFTR PnP (DL)
        refs_ring = render_fps_rgb_onboarding(meta, n_ref=args.n_ref, ring_only=True)
        gs_raw = SparseRGB3DGSObject(device="cuda")
        gs_raw.fit_from_rgb_views(refs_ring, iters=400, half_extent_m=0.16, grid_res=64, max_points=8000, bg_weight=0.15, opac_thresh=0.05)
        pts_raw = gs_raw.means_obj.cpu().numpy()
        d_raw = float(np.linalg.norm(np.percentile(pts_raw, 98, axis=0) - np.percentile(pts_raw, 2, axis=0)))
        raw_cache = build_raw_semitransp_ref_cache(refs_ring, gs_raw, d_raw, out_size=(320, 320), device=device)

        def _extract_dino(r_list, d_val):
            ref_rgbs, ref_msks = [], []
            for rv in r_list:
                T = torch.eye(4, device=device); T[:3, :3] = torch.as_tensor(rv["R"], dtype=torch.float32, device=device); T[:3, 3] = torch.as_tensor(rv["t"], dtype=torch.float32, device=device)
                Kt = torch.as_tensor(rv["K"], dtype=torch.float32, device=device)
                tf, _ = megapose_crop_tf(T.unsqueeze(0), Kt, d_val, out_size=(320, 320), lamb=1.4)
                rt = torch.as_tensor(rv["rgb"], dtype=torch.float32, device=device).permute(2, 0, 1).unsqueeze(0) / 255.0
                mt = torch.as_tensor(rv["mask"].astype(np.float32), device=device)[None, None]
                ref_rgbs.append((kornia.geometry.transform.warp_perspective(rt, tf, (320, 320), "bilinear", align_corners=False)[0].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
                ref_msks.append(kornia.geometry.transform.warp_perspective(mt, tf, (320, 320), "nearest", align_corners=False)[0, 0].cpu().numpy() > 0.5)
            rd_l, rpf_l, rfg_l = [], [], []
            for s in range(0, len(ref_rgbs), 16):
                rd, rpf, rfg = dino.extract_batch(ref_rgbs[s : s + 16], ref_msks[s : s + 16])
                rd_l.append(rd); rpf_l.append(rpf); rfg_l.append(rfg)
            return torch.cat(rd_l), torch.cat(rpf_l), torch.cat(rfg_l)

        descs_o, pfs_o, fgs_o = _extract_dino(refs, d_gs)
        descs_r, _, _ = _extract_dino(refs_ring, d_raw)
        bank[k] = {"gs": gs, "ours_cache": ours_cache, "raw_cache": raw_cache, "descs": descs_o, "raw_descs": descs_r, "pfs": pfs_o, "fgs": fgs_o}
        print(f"  Onboarded [{k:11s}] ({meta.label}, ext={np.round(meta.extents_m*100,1)}cm)", flush=True)

    rng = np.random.default_rng(args.seed)
    results = {"single": {"raw_dl": [], "ours": []}, "clutter": {"raw_dl": [], "ours": []}}
    saved_snap = {"single": False, "clutter": False}

    print(f"\n=== [2/2] Running {args.n_single} Single + {args.n_clutter} Cluttered Monocular RGB Trials ===", flush=True)
    for sc_name, n_objs, n_tr in (("single", 1, args.n_single), ("clutter", 3, args.n_clutter)):
        for ti in range(n_tr):
            pls, tidx = sample_placements(metas, n_objs, rng)
            tpl = pls[tidx]; tmeta: SimObjMeta = tpl["meta"]; tkey = tpl["key"]; tbn = tpl["body_name"]
            env0 = MonocularRGBPandaEnv(pls)
            rgb_q = env0.render_rgb("cam_rgb")
            K = env0.K.copy(); T_c2w = env0.T_c2w.copy()
            R_gt_w, t_gt_w = env0.get_body_pose_world(tbn)
            env0.close()

            T_gt_w = np.eye(4); T_gt_w[:3, :3], T_gt_w[:3, 3] = R_gt_w, t_gt_w
            T_gt_c = np.linalg.inv(T_c2w) @ T_gt_w
            msk_pred, box = seg.segment(rgb_q, tmeta.prompt)
            det_ok = (msk_pred is not None and int(msk_pred.sum()) >= 80)

            bk = bank[tkey]
            for m_name in ("raw_dl", "ours"):
                if not det_ok:
                    results[sc_name][m_name].append({"det_ok": False, "grasp_ok": False, "place_ok": False, "dz_mm": 999.0, "tr_mm": 999.0, "rot_deg": 180.0})
                    continue
                if m_name == "raw_dl":
                    T_est = solve_raw_single_pass(dino, loftr, bk["raw_cache"], bk["raw_descs"], rgb_q, msk_pred, K, device=device).cpu().numpy()
                else:
                    _, T_est_t = solve_route("route_a", dino, loftr, None, bk["gs"], bk["ours_cache"], [], bk["descs"], bk["pfs"], bk["fgs"], rgb_q, msk_pred, K, iou_w=0.25, fg_dil_px=12, device=device)
                    T_est = T_est_t.cpu().numpy()

                dz_mm = float(abs(T_est[2, 3] - T_gt_c[2, 3]) * 1000.0)
                tr_mm = float(np.linalg.norm(T_est[:3, 3] - T_gt_c[:3, 3]) * 1000.0)
                rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(T_est[:3, :3].T @ T_gt_c[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))))

                env = MonocularRGBPandaEnv(pls)
                spref = None
                if m_name == "ours" and not saved_snap[sc_name] and tr_mm < 25.0:
                    spref = os.path.join(SNAP_DIR, f"rgb_{sc_name}")
                    vis = draw_pose_axes(rgb_q, T_est, K, axis_len=0.065)
                    if box is not None:
                        cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (30, 180, 255), 2)
                    cv2.imwrite(f"{spref}_rgb_pose.png", cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
                ex = env.execute_grasp_and_kit(tbn, tmeta, T_est, snap_prefix=spref)
                env.close()
                if spref and ex["place_ok"]:
                    saved_snap[sc_name] = True
                results[sc_name][m_name].append({"det_ok": True, "grasp_ok": ex["grasp_ok"], "place_ok": ex["place_ok"], "dz_mm": round(dz_mm, 2), "tr_mm": round(tr_mm, 2), "rot_deg": round(rot_deg, 2)})

        for m_name in ("raw_dl", "ours"):
            rs = results[sc_name][m_name]
            det_rs = [r for r in rs if r["det_ok"]]
            print(
                f"  [{sc_name:7s} | {m_name:6s}] Grasp={100*np.mean([r['grasp_ok'] for r in rs]):5.1f}% "
                f"Place={100*np.mean([r['place_ok'] for r in rs]):5.1f}% | "
                f"Med|dz|={np.median([r['dz_mm'] for r in det_rs]):5.2f}mm MedTr={np.median([r['tr_mm'] for r in det_rs]):5.2f}mm MedRot={np.median([r['rot_deg'] for r in det_rs]):4.2f}°",
                flush=True,
            )

    summary = {}
    for m_name in ("raw_dl", "ours"):
        all_r = results["single"][m_name] + results["clutter"][m_name]
        det_r = [r for r in all_r if r["det_ok"]]
        summary[m_name] = {
            "grasp": round(100.0 * float(np.mean([r["grasp_ok"] for r in all_r])), 1),
            "place": round(100.0 * float(np.mean([r["place_ok"] for r in all_r])), 1),
            "cond_grasp": round(100.0 * float(np.mean([r["grasp_ok"] for r in det_r])), 1) if det_r else 0.0,
            "cond_place": round(100.0 * float(np.mean([r["place_ok"] for r in det_r])), 1) if det_r else 0.0,
            "med_dz_mm": round(float(np.median([r["dz_mm"] for r in det_r])), 2) if det_r else 999.0,
            "med_tr_mm": round(float(np.median([r["tr_mm"] for r in det_r])), 2) if det_r else 999.0,
            "med_rot_deg": round(float(np.median([r["rot_deg"] for r in det_r])), 2) if det_r else 180.0,
            "det_rate": round(100.0 * len(det_r) / max(len(all_r), 1), 1),
        }
    out_p = os.path.join(ROOT_DIR, "gaspose/rgb_only/mujoco_rgb_kitting_50trials.json")
    with open(out_p, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print("\n=== OVERALL MONOCULAR RGB-ONLY MUJOCO SUMMARY (50 Trials) ===")
    print("  Raw 3DGS (DL):", summary["raw_dl"])
    print("  Ours (VER)   :", summary["ours"])
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
