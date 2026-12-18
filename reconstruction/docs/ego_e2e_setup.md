# Ego Reconstruction Setup Guide

Setup for the unified egocentric reconstruction entrypoint:

```bash
python modules/v2d_pipelines/run_ego_reconstruction.py
```

The pipeline runs the modernized monocular 4D reconstruction stack:
**AnyCalib** (undistortion) -> **Depth Pro 2-L** (temporally consistent depth + intrinsics) -> **SAM 3.1** (video segmentation, `facebook/sam3.1` from ModelScope)
-> **ViDiHand2** (video diffusion 3D hand tracking) -> **GenIA** (multi-view object 3D
reconstruction) -> **FoundationPose** (6-DoF tracking + EKF) -> **ViPE4D + Pi4** (dynamic SLAM)
-> **GeoCalib** (gravity alignment) -> optional **gsplat** (2DGS joint pose refinement) ->
**Three.js** export.

## Agent Skills

- **Codex:** `ego-reconstruction-setup` prepares the environment;
  `run-ego-reconstruction-video` runs and verifies a video reconstruction.
- **Claude:** `.claude/skills/ego-reconstruction-setup` prepares the environment;
  `run-ego-reconstruction-video` runs and verifies a video reconstruction.

All commands below run from `reconstruction/`.

## 1. Prerequisites

- Either:
  - **Docker runtime:** Docker with NVIDIA Container Toolkit (`nvidia-smi` accessible inside containers), OR
  - **uv runtime (no Docker / sudo required):** `uv` + CUDA 12.8 toolchain via `./scripts/setup_cluster_uv.sh`
- Python 3.10+
- `ffmpeg` on `PATH`
- MANO model files (`MANO_LEFT.pkl` and `MANO_RIGHT.pkl` under a `models/` directory)
- A Hugging Face token (`HF_TOKEN` or `huggingface-cli login`) for gated GenIA SAM3D checkpoints (SAM 3.1 downloads directly from [ModelScope `facebook/sam3.1`](https://www.modelscope.cn/models/facebook/sam3.1) by default)

## 2. Provision Environments

### Option A: Docker runtime

```bash
./scripts/install_ego_reconstruction_packages.sh
./scripts/build_ego_reconstruction_packages.sh --mode vidihand_sam3
```

### Option B: Isolated `uv` runtime (cluster / rootless)

```bash
V2D_CLUSTER_ROOT=/data/shared/human2sim bash ./scripts/setup_cluster_uv.sh
export V2D_RUNTIME=uv
export V2D_UV_ENV_ROOT=/data/shared/human2sim/envs
```

## 3. Download Model Weights

```bash
./scripts/download_ego_reconstruction_weights.sh \
    --mode vidihand_sam3 \
    --accept-nvidia-model-eula
```

When supplying an external metric mesh (`--object_mesh`), you can skip GenIA weights:

```bash
./scripts/download_ego_reconstruction_weights.sh \
    --mode vidihand_mesh \
    --accept-nvidia-model-eula
```

Under `V2D_RUNTIME=uv`, run the downloader with `PYTHON="$V2D_UV_ENV_ROOT/v2d_host/bin/python"`.

## 4. Get The Sample Video

A ready-to-run sample, `assets/airplane.mp4`, ships with the repo via Git LFS.
If it is still a small pointer file, install LFS and pull it:

```bash
git lfs install
git lfs pull --include reconstruction/assets/airplane.mp4
ls -lh assets/airplane.mp4
```

## 5. Run The Pipeline

Full prompt-based reconstruction with SAM 3.1, ViDiHand2, GenIA multi-view object
reconstruction, ViPE4D SLAM, GeoCalib gravity alignment, gsplat refinement, and
Three.js export:

```bash
python modules/v2d_pipelines/run_ego_reconstruction.py \
    --video assets/airplane.mp4 \
    --object_prompt "A toy airplane" \
    --output_dir data/outputs/airplane_vidihand \
    --mano_weights /absolute/path/to/mano \
    --reference_frame 0 \
    --undistort \
    --run_slam \
    --run_gravity_alignment \
    --run_gsplat_refinement \
    --export_threejs_result \
    --dev
```

With a provided object mesh override (the prompt is still used for SAM 3.1 masks and
FoundationPose tracking initialization; `--object_mesh` replaces GenIA mesh generation):

```bash
python modules/v2d_pipelines/run_ego_reconstruction.py \
    --video assets/airplane.mp4 \
    --object_prompt "A toy airplane" \
    --object_mesh assets/textured_mesh.obj \
    --skip_object_scale_estimation \
    --output_dir data/outputs/airplane_vidihand_mesh \
    --mano_weights /absolute/path/to/mano \
    --reference_frame 0 \
    --undistort \
    --run_slam \
    --run_gravity_alignment \
    --run_gsplat_refinement \
    --export_threejs_result \
    --dev
```

## 6. Outputs

The base portable result bundle is written to:

```text
<output_dir>/result/
```

Optional post-processing writes suffixed bundles so stages can be cached and
compared:

```text
<output_dir>/result_slam/
<output_dir>/result_gravity_aligned/
<output_dir>/result_slam_gravity_aligned/
```

When `--export_threejs_result` is enabled, the viewer is written under the final
selected bundle:

```text
<final_result_dir>/threejs_scene/index.html
```

The pipeline is cache-aware. Re-run the same command to resume from completed
stage outputs.
