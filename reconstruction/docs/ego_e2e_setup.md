# Ego Reconstruction Setup Guide

Setup for the unified egocentric reconstruction entrypoint:

```bash
python modules/v2d_pipelines/run_ego_reconstruction.py
```

AnyCalib undistorts the input. Depth Pro 2-L, SAM 3.1 and ViDiHand2 provide depth,
masks and hands. EgoMatrix calibrates scale before ViPE4D and GenIA. Point2Pose
tracks the mesh using BootsTAPIR, PnP-RANSAC and a hand-assisted temporal fit.
EgoMatrix refines hand-object contact before gravity alignment and Three.js export.
See the [module guide](../modules/v2d_egomatrix/README.md) for diagnostics.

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
    --mode vidihand_sam3
```

When supplying an external metric mesh (`--object_mesh`), you can skip GenIA weights:

```bash
./scripts/download_ego_reconstruction_weights.sh \
    --mode vidihand_mesh
```

Both modes download `data/weights/point2pose/causal_bootstapir_checkpoint.pt`
and verify its SHA-256. To refresh just this checkpoint, use
`python -m v2d.egomatrix.docker.download_point2pose`. Use `--point2pose_weights`
to set the checkpoint directory when invoking the pipeline directly.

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
reconstruction, ViPE4D SLAM, GeoCalib gravity alignment, EgoMatrix contact refinement, and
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
    --export_threejs_result \
    --dev
```

With an external OBJ, the prompt supplies the SAM 3.1 masks for Point2Pose.
Use `--skip_object_scale_estimation` only for an OBJ already in metres.
Pass `--run_gsplat_refinement` to select the optional 2DGS refinement path.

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
