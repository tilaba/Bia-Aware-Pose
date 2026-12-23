# Bias-Aware Pose

This repository contains the Python implementation for **Bias-Aware 3D Gaussian Proxies for Few-View RGB 6D Object Pose Estimation**.

Repository: <https://github.com/tilaba/Bia-Aware-Pose>

## Contents

- `gaspose/` — pose-estimation, reconstruction, diagnostics, training, and evaluation code.
- `README.md` — repository overview and usage notes.

The repository intentionally excludes datasets, checkpoints, generated result files, third-party repositories, and manuscript files.

## Environment

The implementation was developed with Python 3.10, PyTorch with CUDA, OpenCV, PyTorch3D, and Gaussian-splatting CUDA extensions. Some baseline scripts also require external dependencies such as OnePose, OnePose++, GS-Pose, LoFTR, DINOv2, and the BOP toolkit. These dependencies are not vendored in this repository.

Install the dependencies appropriate for your CUDA environment before running the scripts. Dataset paths used in the scripts follow the BOP layout, for example:

```text
/path/to/lm/test/000001
/path/to/lm/models
```

## Usage

The main LINEMOD evaluation entry points are:

```bash
python gaspose/rgb_only/eval_dinov2_loftr_pnp_n64.py \
  --n_ref 64 --frame_stride 1 --use_fps

python gaspose/rgb_only/eval_final_alpha_inpaint_lm.py \
  --n_ref 64 --frame_stride 1
```

Refer to individual scripts for their command-line arguments. Relative imports expect the repository root to be on `PYTHONPATH`.

