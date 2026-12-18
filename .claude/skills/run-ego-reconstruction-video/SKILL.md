---
name: run-ego-reconstruction-video
description: Run this repository’s egocentric reconstruction pipeline on a video. Use when a user asks to process an MP4 with SAM 3 + ViDiHand2 + GenIA + ViPE4D SLAM, an object prompt or mesh, undistortion, gravity alignment, gsplat refinement, or a Three.js result export.
---

# Run Ego Reconstruction Video

Run from `reconstruction/` using the unified entrypoint (`SAM 3` + `ViDiHand2` + `GenIA` + `ViPE4D` + `GeoCalib`):

```bash
python modules/v2d_pipelines/run_ego_reconstruction.py \
  --video <video.mp4> \
  --output_dir data/outputs/<run> \
  --object_prompt "<object>" \
  --mano_weights /absolute/path/to/mano \
  --reference_frame 0
```

Add `--object_mesh <mesh.obj> --skip_object_scale_estimation` for a supplied mesh.
Add `--undistort`, `--run_slam`, `--run_gravity_alignment`, `--run_gsplat_refinement`, and `--export_threejs_result` as needed.

Re-run the same command to resume cached stages. Confirm `result/result.npz` and `result/mesh.obj`; with post-processing, use the final suffixed result directory (`result_slam_gravity_aligned/`). Use the setup skill first when images/uv envs, weights, or GPU prerequisites are missing.
