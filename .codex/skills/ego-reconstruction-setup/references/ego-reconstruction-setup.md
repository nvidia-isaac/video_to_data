# Egocentric Reconstruction Setup Reference

## Important Files

- `reconstruction/scripts/install_ego_reconstruction_packages.sh`: installs host-side wrapper packages needed by `run_ego_reconstruction.py`.
- `reconstruction/scripts/build_ego_reconstruction_packages.sh`: builds Docker images for the `vidihand_sam3` stack (AnyCalib, Depth Pro 2-L, SAM 3, GenIA, FoundationPose, ViDiHand2, GeoCalib, ViPE4D, gsplat, plus shared MANO hand utility images).
- `reconstruction/scripts/setup_cluster_uv.sh`: provisions the 13 isolated `uv` virtualenvs (`v2d_host`, `v2d_anycalib`, `v2d_depth_pro2`, `v2d_geocalib`, `v2d_sam3`, `v2d_vidihand`, `v2d_hand_utils`, `v2d_gsplat_refinement`, `v2d_vipe4d`, `v2d_genia`, `v2d_foundation_pose`, `v2d_task_library_loader`, `v2d_retarget_emr`).
- `reconstruction/scripts/download_ego_reconstruction_weights.sh`: downloads model weights (`vidihand_sam3` or `vidihand_mesh`).
- `reconstruction/modules/v2d_pipelines/run_ego_reconstruction.py`: unified public entrypoint for egocentric hand-object reconstruction.

## Setup Command Selection

Docker runtime (from repo root):
```bash
bash reconstruction/scripts/install_ego_reconstruction_packages.sh
bash reconstruction/scripts/build_ego_reconstruction_packages.sh --mode vidihand_sam3
bash reconstruction/scripts/download_ego_reconstruction_weights.sh --mode vidihand_sam3 --accept-nvidia-model-eula
```

External-mesh weight download (skips GenIA weights):
```bash
bash reconstruction/scripts/download_ego_reconstruction_weights.sh --mode vidihand_mesh --accept-nvidia-model-eula
```

## Validation Commands

Run from `reconstruction/` after setup:
```bash
python modules/v2d_pipelines/run_ego_reconstruction.py --help
bash -n scripts/install_ego_reconstruction_packages.sh
bash -n scripts/build_ego_reconstruction_packages.sh
bash -n scripts/download_ego_reconstruction_weights.sh
bash -n scripts/setup_cluster_uv.sh
```
