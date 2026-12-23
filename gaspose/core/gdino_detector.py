"""
Offline GroundingDINO multi-box detector wrapper with GASPose Sigma_A uncertainty modeling
(design.txt: multi-instance detection-cropping joint gauge & ambiguity inflation).
"""
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

GDINO_REPO = "/home/yluo/GroundingDINO"
if GDINO_REPO not in sys.path:
    sys.path.insert(0, GDINO_REPO)

from groundingdino.util.slconfig import SLConfig
from groundingdino.models import build_model
from groundingdino.models.GroundingDINO import ms_deform_attn as _ms_da
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
import groundingdino.datasets.transforms as T

# If compiled C++ _C ops are missing, route CUDA calls to GroundingDINO's pure-PyTorch grid_sample op
if not hasattr(_ms_da, "_C"):
    class _PurePyTorchMSDA(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
            return _ms_da.multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights
            )
    _ms_da.MultiScaleDeformableAttnFunction = _PurePyTorchMSDA


LOCAL_BERT_PATH = "/home/yluo/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594"
DEFAULT_CONFIG = "/home/yluo/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
DEFAULT_CKPT = "/home/yluo/.cache/torch/hub/checkpoints/groundingdino_swint_ogc.pth"


def box_iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    a2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))
    return inter / max(a1 + a2 - inter, 1e-8)


class GroundingDINODetector:
    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG,
        ckpt_path: str = DEFAULT_CKPT,
        device: str = "cuda",
    ):
        self.device = device
        args = SLConfig.fromfile(config_path)
        args.device = device
        if os.path.isdir(LOCAL_BERT_PATH):
            args.text_encoder_type = LOCAL_BERT_PATH
        model = build_model(args)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(clean_state_dict(ckpt["model"]), strict=False)
        model.eval().to(device)
        self.model = model
        self.transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    @torch.inference_mode()
    def detect(
        self,
        rgb_np: np.ndarray,
        caption: str = "object . item . toy . bottle . can . box . tool .",
        box_threshold: float = 0.10,
        text_threshold: float = 0.10,
        dedup_iou: float = 0.50,
    ) -> List[Dict]:
        """
        Run GroundingDINO at low threshold, apply greedy IoU deduplication (> dedup_iou),
        and attach multi-instance overlap/ambiguity metadata for Sigma_A inflation.
        """
        H, W = rgb_np.shape[:2]
        pil_img = Image.fromarray(rgb_np.astype(np.uint8))
        img_t, _ = self.transform(pil_img, None)
        cap = caption.lower().strip()
        if not cap.endswith("."):
            cap = cap + "."
        outputs = self.model(img_t[None].to(self.device), captions=[cap])
        prediction_logits = outputs["pred_logits"].cpu().sigmoid()[0]  # (nq, 256)
        prediction_boxes = outputs["pred_boxes"].cpu()[0]              # (nq, 4)

        mask = prediction_logits.max(dim=1)[0] > box_threshold
        logits_filt = prediction_logits[mask]
        boxes_cxcywh = prediction_boxes[mask]
        logits = logits_filt.max(dim=1)[0]

        tokenizer = self.model.tokenizer
        tokenized = tokenizer(cap)
        phrases = [
            get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace(".", "")
            for logit in logits_filt
        ]
        if len(boxes_cxcywh) == 0:
            return []

        # Convert normalized cxcywh -> pixel xyxy
        boxes = boxes_cxcywh.cpu().numpy().astype(np.float64)
        scores = logits.cpu().numpy().astype(np.float64)
        cx, cy, bw, bh = boxes[:, 0] * W, boxes[:, 1] * H, boxes[:, 2] * W, boxes[:, 3] * H
        xyxy = np.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], axis=-1)
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0.0, float(W))
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0.0, float(H))

        # Sort descending by confidence, greedy dedup (IoU > dedup_iou skipped)
        order = np.argsort(-scores)
        kept = []
        for i in order:
            b = xyxy[i]
            # Skip full-image background boxes (> 70% of image area)
            area_frac = ((b[2] - b[0]) * (b[3] - b[1])) / max(float(H * W), 1.0)
            if area_frac > 0.70 or (b[2] - b[0]) < 8.0 or (b[3] - b[1]) < 8.0:
                continue
            dup = False
            for k in kept:
                if box_iou_xyxy(b, k["box_xyxy"]) > dedup_iou:
                    dup = True
                    break
            if not dup:
                kept.append(
                    {
                        "box_xyxy": b,
                        "score": float(scores[i]),
                        "phrase": str(phrases[i]),
                    }
                )

        # Compute multi-instance overlap / assignment ambiguity for each kept box
        for i, item in enumerate(kept):
            max_nb_iou = 0.0
            n_ov = 0
            for j, other in enumerate(kept):
                if i == j:
                    continue
                iou = box_iou_xyxy(item["box_xyxy"], other["box_xyxy"])
                if iou > max_nb_iou:
                    max_nb_iou = iou
                if iou > 0.10:
                    n_ov += 1
            item["max_neighbor_iou"] = max_nb_iou
            item["n_overlapping"] = n_ov
        return kept


def compute_sigma_A_models(
    box_xyxy: np.ndarray,
    det_score: float,
    max_neighbor_iou: float,
    emp_det_cov: np.ndarray,
    sigma_asf_px: float = 3.0,
    amb_scale: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compare two Sigma_A constructions for GFC BLUE fusion:
      1. Naive confidence-based Sigma_A_naive: trusts GroundingDINO score directly
      2. Calibrated + ambiguity-inflated Sigma_A_cal = emp_det_cov + Sigma_ASF + Sigma_amb
         where Sigma_amb inflates variance proportionally to max_neighbor_iou^2 * box_size^2.
    """
    w = max(float(box_xyxy[2] - box_xyxy[0]), 8.0)
    h = max(float(box_xyxy[3] - box_xyxy[1]), 8.0)

    # Naive: smaller variance when det_score is high (fails because GDINO score is occlusion-invariant!)
    sig_naive = max(2.5 / max(det_score, 0.15), 2.0)
    Sigma_A_naive = np.diag([sig_naive ** 2] * 4)

    # Calibrated: empirical detection residual covariance + ASF covariance + multi-instance ambiguity inflation
    Sigma_ASF = np.diag([sigma_asf_px ** 2] * 4)
    amb_w = (amb_scale * max_neighbor_iou * w) ** 2
    amb_h = (amb_scale * max_neighbor_iou * h) ** 2
    Sigma_amb = np.diag([amb_w, amb_h, amb_w, amb_h])
    Sigma_A_cal = emp_det_cov + Sigma_ASF + Sigma_amb
    return Sigma_A_naive, Sigma_A_cal
