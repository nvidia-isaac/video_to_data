---
name: ego-reconstruction-setup
description: Prepare the repository-local egocentric reconstruction pipeline for Codex-driven work. Use when a user asks to finish setup, install host orchestration packages, build Docker images or uv virtualenvs, download model weights, check GPU/Docker/uv prerequisites, or debug missing setup for `reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py`.
---

# Ego Reconstruction Setup

## Core Workflow

Work from the repo root unless a command explicitly says `cd reconstruction`.
Treat `reconstruction/` as the pipeline root.

### Docker runtime
```bash
bash reconstruction/scripts/install_ego_reconstruction_packages.sh
bash reconstruction/scripts/build_ego_reconstruction_packages.sh --mode vidihand_sam3
bash reconstruction/scripts/download_ego_reconstruction_weights.sh --mode vidihand_sam3 --accept-nvidia-model-eula
```

### Isolated `uv` runtime (cluster / no Docker)
```bash
V2D_CLUSTER_ROOT=/data/shared/human2sim bash reconstruction/scripts/setup_cluster_uv.sh
V2D_RUNTIME=uv V2D_UV_ENV_ROOT=/data/shared/human2sim/envs \
  PYTHON=/data/shared/human2sim/envs/v2d_host/bin/python \
  bash reconstruction/scripts/download_ego_reconstruction_weights.sh --mode vidihand_sam3 --accept-nvidia-model-eula
```

## Weight Modes

- `--mode vidihand_sam3`: full modernized stack (AnyCalib, Depth Pro 2-L, SAM 3, GenIA, FoundationPose, ViDiHand2, ViPE4D, GeoCalib, gsplat).
- `--mode vidihand_mesh`: same stack with a caller-provided `--object_mesh`; skips GenIA weights.

SAM 3 and GenIA (which reuses gated `facebook/sam-3d-objects` checkpoints) can require `HF_TOKEN` or prior `huggingface-cli login`. Confirm MANO models (`models/MANO_LEFT.pkl`, `models/MANO_RIGHT.pkl`) exist for `--mano_weights`.

## Validation

```bash
cd reconstruction
python modules/v2d_pipelines/run_ego_reconstruction.py --help
bash -n scripts/install_ego_reconstruction_packages.sh
bash -n scripts/build_ego_reconstruction_packages.sh
bash -n scripts/download_ego_reconstruction_weights.sh
bash -n scripts/setup_cluster_uv.sh
```

See `references/ego-reconstruction-setup.md` for the repo map and setup command selection details.
