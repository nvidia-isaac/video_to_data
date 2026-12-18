---
name: run-ego-reconstruction-video
description: Run the egocentric reconstruction pipeline on an input video. Use when a user asks Codex to process an MP4 or video with the modernized ego reconstruction pipeline (SAM 3 + ViDiHand2 + GenIA + ViPE4D), pass an object prompt or object mesh, enable undistortion, SLAM, gravity alignment, gsplat refinement, or export/check the final result bundle and Three.js scene.
---

# Run Ego Reconstruction Video

## Core Entrypoint

Use the unified entrypoint from `reconstruction/`:

```bash
cd reconstruction
python modules/v2d_pipelines/run_ego_reconstruction.py --help
```

It runs **AnyCalib** -> **Depth Pro 2-L** -> **SAM 3** -> **ViDiHand2** -> **GenIA** -> **FoundationPose** -> **ViPE4D SLAM** -> **GeoCalib** -> optional **2DGS gsplat refinement** -> **Three.js export**.

Before running, gather or infer:
- input video path, preferably absolute or relative to `reconstruction/`
- object prompt, such as `"a tissue box"`
- output directory
- MANO models directory (`--mano_weights`, containing `models/MANO_LEFT.pkl` and `models/MANO_RIGHT.pkl`)
- whether to enable `--undistort`, `--object_mesh` (+ `--skip_object_scale_estimation`), `--run_slam`, `--run_gravity_alignment`, `--run_gsplat_refinement`, or `--export_threejs_result`

If setup may be incomplete, use `$ego-reconstruction-setup` first.

## Standard Commands

Full prompt-based reconstruction with postprocessing:

```bash
cd reconstruction
python modules/v2d_pipelines/run_ego_reconstruction.py \
  --video data/path/to/video.mp4 \
  --output_dir data/outputs/my_run \
  --object_prompt "a handled object" \
  --mano_weights /absolute/path/to/mano \
  --reference_frame 0 \
  --undistort \
  --run_slam \
  --run_gravity_alignment \
  --run_gsplat_refinement \
  --export_threejs_result
```

With a provided object mesh override:

```bash
cd reconstruction
python modules/v2d_pipelines/run_ego_reconstruction.py \
  --video data/path/to/video.mp4 \
  --output_dir data/outputs/my_mesh_run \
  --object_prompt "a handled object" \
  --object_mesh /absolute/path/to/object.obj \
  --skip_object_scale_estimation \
  --mano_weights /absolute/path/to/mano \
  --undistort \
  --run_slam \
  --run_gravity_alignment \
  --export_threejs_result
```

## Verify Results

Expect the final portable bundle at:
- `<output_dir>/result/`
- `<output_dir>/result_slam/` when ViPE4D SLAM is enabled
- `<output_dir>/result_gravity_aligned/` or `<output_dir>/result_slam_gravity_aligned/` when gravity alignment is enabled

Quick checks:
```bash
test -s data/outputs/my_run/result_slam_gravity_aligned/result.npz
test -s data/outputs/my_run/result_slam_gravity_aligned/mesh.obj
test -s data/outputs/my_run/result_slam_gravity_aligned/threejs_scene/index.html
```

See `references/run-ego-reconstruction-video.md` for entrypoint details and output map.
