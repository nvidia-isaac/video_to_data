---
name: ego-reconstruction-setup
description: Prepare this repository’s egocentric reconstruction pipeline. Use when a user asks to install host packages, build Docker images or uv environments, download model weights, verify Docker/uv/GPU prerequisites, or diagnose missing setup for `reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py`.
---

# Ego Reconstruction Setup

Work from `reconstruction/`. Choose either the Docker runtime or the isolated `uv` cluster runtime:

### Docker runtime
```bash
bash scripts/install_ego_reconstruction_packages.sh
bash scripts/build_ego_reconstruction_packages.sh --mode vidihand_sam3
bash scripts/download_ego_reconstruction_weights.sh --mode vidihand_sam3 --accept-nvidia-model-eula
```

### Isolated `uv` runtime (no Docker/sudo)
```bash
V2D_CLUSTER_ROOT=/data/shared/human2sim bash scripts/setup_cluster_uv.sh
V2D_RUNTIME=uv V2D_UV_ENV_ROOT=/data/shared/human2sim/envs \
  PYTHON=/data/shared/human2sim/envs/v2d_host/bin/python \
  bash scripts/download_ego_reconstruction_weights.sh --mode vidihand_sam3 --accept-nvidia-model-eula
```

Use `--mode vidihand_mesh` instead of `vidihand_sam3` when supplying an external `--object_mesh` (skips GenIA weights).

Before a long run, verify prerequisites:
```bash
python modules/v2d_pipelines/run_ego_reconstruction.py --help
nvidia-smi
```
Make sure MANO models (`MANO_LEFT.pkl`, `MANO_RIGHT.pkl`) are available for `--mano_weights` and `HF_TOKEN` is configured for gated SAM 3 / GenIA weights.
