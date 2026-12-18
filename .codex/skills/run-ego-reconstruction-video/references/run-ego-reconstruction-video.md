# Run Ego Reconstruction Video Reference

## Entrypoints

Use `reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py` for all user-facing runs. It defaults to `--hand_tracking vidihand` and `--segmentation_backend sam3`, and accepts:

- `--video` / `--video_path`
- `--object_prompt` / `--prompt`
- `--object_mesh` / `--object_mesh_path` with `--skip_object_scale_estimation`
- `--mano_weights` (MANO models directory)
- `--undistort`
- `--run_slam` (ViPE4D + Pi4; aliases `--run_vipe4d`, `--run_droid_slam`)
- `--run_gravity_alignment` (GeoCalib)
- `--run_gsplat_refinement` (2DGS gsplat)
- `--export_threejs_result`

## Common Output Map

```text
<output_dir>/frames/
<output_dir>/depth/
<output_dir>/intrinsics/
<output_dir>/intrinsics_stable.json
<output_dir>/masks/
<output_dir>/masks_overlay.mp4
<output_dir>/vidihand/
<output_dir>/vidihand_aligned_filled/
<output_dir>/vidihand_aligned_filled_overlay.mp4
<output_dir>/mesh/
<output_dir>/mesh_scaled.obj
<output_dir>/poses_smoothed/
<output_dir>/slam_poses/
<output_dir>/geocalib/
<output_dir>/result/
<output_dir>/result_slam/
<output_dir>/result_slam_gravity_aligned/
<final_result_dir>/threejs_scene/index.html
```

## Result Bundle Checks

A complete final result directory includes `result.npz`, `mesh.obj`, and `manifest.json`.
When `--export_threejs_result` is enabled, the browser viewer is written to
`<final_result_dir>/threejs_scene/index.html` unless `--threejs_output_dir` is set.
