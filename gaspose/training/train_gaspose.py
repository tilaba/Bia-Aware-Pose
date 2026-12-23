"""
Fine-tune GASPoseNet (FoundationPose backbone + ASF Head + Pose LogVar Head + Conf Head)
with L = L_pose + lambda_1 L_conf + lambda_2 L_ASF + lambda_3 L_gauge on GSO synthetic occluded pairs.
Supports:
  - Default GASPose (K=16, lambda_gauge=0.5)
  - E8 ablation (--lambda_gauge 0.0)
  - E5 ablation (--K_dirs 4 / 8 / 16 / 32)
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/home/yluo/buffer/MAPPose")
from gaspose.models.gaspose_net import GASPoseNet
from gaspose.models.losses import GASPoseLoss
from gaspose.training.gso_synth_generator import GSOSyntheticBatchGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, default="gaspose_k16_g05")
    parser.add_argument("--K_dirs", type=int, default=16)
    parser.add_argument("--lambda_conf", type=float, default=0.2)
    parser.add_argument("--lambda_asf", type=float, default=1.0)
    parser.add_argument("--lambda_gauge", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_gso_objects", type=int, default=60)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--head_lr", type=float, default=3e-4)
    parser.add_argument("--freeze_backbone_steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    save_dir = os.path.join("/home/yluo/buffer/MAPPose/gaspose/checkpoints", args.exp_name)
    os.makedirs(save_dir, exist_ok=True)

    model = GASPoseNet(K_dirs=args.K_dirs).to(device)
    missing, unexpected = model.load_foundationpose_weights()
    print(f"[Train:{args.exp_name}] Loaded FoundationPose weights (new head params: {len(missing)}, unexpected: {len(unexpected)})")

    backbone_prefixes = ("encodeA.", "encodeAB.", "pos_embed.", "trans_head.", "rot_head.")
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if name.startswith(backbone_prefixes):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 1e-4},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)
    criterion = GASPoseLoss(
        lambda_conf=args.lambda_conf,
        lambda_asf=args.lambda_asf,
        lambda_gauge=args.lambda_gauge,
    )

    gen = GSOSyntheticBatchGenerator(
        max_objects=args.max_gso_objects,
        device="cuda",
        seed=args.seed,
    )

    history = []
    best_loss = float("inf")
    t0 = time.time()
    model.train()

    for step in range(1, args.steps + 1):
        # Freeze pretrained backbone during initial head warmup so new heads don't corrupt pretrained features
        req_grad = step > args.freeze_backbone_steps
        for p in backbone_params:
            p.requires_grad = req_grad

        progress = float(step) / float(args.steps)
        batch = gen.sample_batch(args.batch_size, model.support_dirs)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out1 = model(batch["A1"], batch["B1"])
            use_gauge = criterion.gauge_weight(progress) > 0.0
            if use_gauge:
                out2 = model(batch["A2"], batch["B2"])
                pose_pred1 = model.decode_pose(batch["pose_init"], out1, batch["mesh_diameters"])
                pose_pred2 = model.decode_pose(batch["pose_init"], out2, batch["mesh_diameters"])
            else:
                out2, pose_pred1, pose_pred2 = None, None, None

            losses = criterion(
                out1=out1,
                pose_init=batch["pose_init"],
                pose_gt=batch["pose_gt"],
                h_gt_crop1=batch["h_gt_crop1"],
                mesh_diameters=batch["mesh_diameters"],
                out2=out2,
                pose_pred1=pose_pred1,
                pose_pred2=pose_pred2,
                progress=progress,
            )
            loss = losses["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        row = {
            "step": step,
            "loss": float(loss.item()),
            "loss_pose": float(losses["loss_pose"].item()),
            "loss_asf": float(losses["loss_asf"].item()),
            "loss_conf": float(losses["loss_conf"].item()),
            "loss_gauge": float(losses["loss_gauge"].item()),
            "w_gauge": float(losses["w_gauge"].item()),
        }
        history.append(row)

        if step % 50 == 0 or step == 1 or step == args.steps:
            avg_l = sum(r["loss"] for r in history[-20:]) / min(len(history), 20)
            avg_asf = sum(r["loss_asf"] for r in history[-20:]) / min(len(history), 20)
            avg_pose = sum(r["loss_pose"] for r in history[-20:]) / min(len(history), 20)
            avg_g = sum(r["loss_gauge"] for r in history[-20:]) / min(len(history), 20)
            print(
                f"[{args.exp_name}] step {step:4d}/{args.steps} ({time.time()-t0:5.1f}s) | "
                f"tot={avg_l:.3f} pose={avg_pose:.3f} asf={avg_asf:.3f} gauge={avg_g:.3f} (w_g={row['w_gauge']:.2f})",
                flush=True,
            )
            if avg_l < best_loss and step >= args.freeze_backbone_steps:
                best_loss = avg_l
                torch.save(
                    {
                        "model": model.state_dict(),
                        "args": vars(args),
                        "step": step,
                        "loss": best_loss,
                    },
                    os.path.join(save_dir, "model_best.pth"),
                )

    torch.save(
        {"model": model.state_dict(), "args": vars(args), "step": args.steps},
        os.path.join(save_dir, "model_last.pth"),
    )
    with open(os.path.join(save_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Train:{args.exp_name}] Done! Saved to {save_dir}")


if __name__ == "__main__":
    main()
