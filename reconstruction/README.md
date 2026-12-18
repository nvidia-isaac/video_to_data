# Video-to-Data Reconstruction Modules

Docker-based modules for video reconstruction, depth estimation, object detection, segmentation, mesh generation, pose tracking, and human body modeling.

## Monocular hand-object reconstruction

The [EgoMatrix module](modules/v2d_egomatrix/README.md) is the default solver for
[raw videos](../docs/e2e_workflow.md#route-a-reconstruct-a-raw-video).
It calibrates depth with MANO and uses [Point2Pose](https://github.com/tzuyuan/point-to-pose)
to track a GenIA mesh or supplied OBJ. The EgoMatrix worker handles rigid pose recovery,
hand-object refinement and contact export. See the [setup guide](docs/ego_e2e_setup.md)
for weights and runtime installation.

## Quickstart (MOGE)

Minimal example using MOGE. From `reconstruction/`:

```bash
# One-time setup
pip install -e modules/v2d_moge/docker
python -m v2d.moge.docker.build

# 1. Download weights (~1.5GB)
python -m v2d.moge.docker.run_download_weights --output_dir data/weights/moge

# 2. Run video→depth (repo includes sample at modules/v2d_moge/assets/test_video.mp4)
python -m v2d.moge.docker.run_video_to_depth \
  --video_path modules/v2d_moge/assets/test_video.mp4 \
  --depth_folder data/outputs/moge/depth \
  --intrinsics_folder data/outputs/moge/intrinsics \
  --weights_path data/weights/moge
```

Equivalent pipeline using Python imports (run from `reconstruction/`):

```python
from v2d.moge.docker.run_download_weights import run_download
from v2d.moge.docker.run_video_to_depth import run_video_to_depth

run_download(output_dir="data/weights/moge")
run_video_to_depth(
    video_path="modules/v2d_moge/assets/test_video.mp4",
    depth_folder="data/outputs/moge/depth",
    intrinsics_folder="data/outputs/moge/intrinsics",
    weights_path="data/weights/moge",
)
```

**Output:** Per-frame depth maps in `data/outputs/moge/depth/`, intrinsics in `data/outputs/moge/intrinsics/`. The repo includes sample data at `modules/v2d_moge/assets/test_video.mp4`.

---

## Packages & Tools (Summary)

| Package | Tools | Description | Build | Execute |
|---------|-------|-------------|-------|---------|
| **v2d_unidepth** | `run_image_to_depth`, `run_video_to_depth`, `run_download_weights`, `run_shell` | Monocular depth estimation | `python -m v2d.unidepth.docker.build` | `python -m v2d.unidepth.docker.run_<tool> --args` |
| **v2d_moge** | `run_image_to_depth`, `run_video_to_depth`, `run_download_weights`, `run_shell` | Video-to-depth (Midas + MoG) | `python -m v2d.moge.docker.build` | `python -m v2d.moge.docker.run_<tool> --args` |
| **v2d_geocalib** | `run_video_to_calibration`, `run_download_weights` | GeoCalib camera intrinsics + gravity estimation | `python -m v2d.geocalib.docker.build` | `python -m v2d.geocalib.docker.run_<tool> --args` |
| **v2d_sam3** | `run_video_to_masks`, `run_mv_videos_to_masks`, `run_download_weights` | SAM 3.1 (`facebook/sam3.1` via ModelScope) video & image segmentation (single + multi-view) | `python -m v2d.sam3.docker.build` | `python -m v2d.sam3.docker.run_<tool> --args` |
| **v2d_sam2** | `run_video_to_masks`, `run_mv_videos_to_masks`, `run_annotate`, `run_download_weights`, `run_shell` | Compatibility shim backed by SAM 3.1 (`facebook/sam3.1` via ModelScope) | `python -m v2d.sam2.docker.build` | `python -m v2d.sam2.docker.run_<tool> --args` |
| **v2d_sam3d** | `run_image_to_mesh`, `run_render_debug_image`, `run_download_weights`, `run_shell` | 3D mesh from image+mask | `python -m v2d.sam3d.docker.build` | `python -m v2d.sam3d.docker.run_<tool> --args` |
| **v2d_grounding_dino** | `run_image_to_object_bboxes`, `run_image_list_to_object_bboxes`, `run_video_to_object_bboxes`, `run_mv_image_list_to_object_bboxes`, `run_download_weights`, `run_shell` | Text-guided object detection (single + multi-view) | `python -m v2d.grounding_dino.docker.build` | `python -m v2d.grounding_dino.docker.run_<tool> --args` |
| **v2d_foundation_stereo** | `run_image_to_depth`, `run_image_list_to_depth`, `run_mv_image_list_to_depth`, `run_export_engine`, `run_download_weights`, `run_shell` | Stereo depth (single + multi-view) | `python -m v2d.foundation_stereo.docker.build` | `python -m v2d.foundation_stereo.docker.run_<tool> --args` |
| **v2d_foundation_pose** | `run_video_to_poses`, `run_mv_videos_to_poses`, `run_render_overlay`, `run_estimate_scale`, `run_align_mesh_scale`, `run_transform_mesh`, `run_simplify_mesh`, `run_download_weights`, `run_export_engines`, `run_shell` | 6D pose tracking (single + multi-view), mesh ops | `python -m v2d.foundation_pose.docker.build` | `python -m v2d.foundation_pose.docker.run_<tool> --args` |
| **v2d_hoi_object_reconstruction** | `run_reconstruction`, `run_fp_tracking` | End-to-end textured mesh reconstruction from hand-object interaction video (two-stage scan) | `python v2d_hoi_object_reconstruction/docker/build.py` | `python v2d_hoi_object_reconstruction/docker/run_reconstruction.py --args` |
| **v2d_ego_hand_reconstruction** | `run_reconstruction` | 4D hand reconstruction from egocentric video (ViPE + Dyn-HaMR) | `python v2d_ego_hand_reconstruction/docker/build.py` | `python v2d_ego_hand_reconstruction/docker/run_reconstruction.py --args` |
| **v2d_cusfm** | `run_image_list_to_sfm` | Structure-from-motion: stereo image list → camera poses | `python v2d_cusfm/docker/build.py` | `python v2d_cusfm/docker/run_image_list_to_sfm.py --input_dir ... --output_dir ...` |
| **v2d_bundlesdf** | `run_reconstruct`, `run_download_weights` | SDF learning + texture baking from pre-computed poses, depth, and masks | `python v2d_bundlesdf/docker/build.py` | `python v2d_bundlesdf/docker/run_reconstruct.py --output_path ... --weights_dir ...` |
| **v2d_detectron2** | `run_track_bboxes`, `run_mv_track_bboxes`, `run_download_weights`, `run_shell` | Person detection + IoU tracking (ViTDet) | `python -m v2d.detectron2.docker.build` | `python -m v2d.detectron2.docker.run_<tool> --args` |
| **v2d_sam3d_body** | `run_estimate_mhr_params`, `run_mv_optimize_mhr_params`, `run_download_weights`, `run_shell` | Human body pose & shape (SAM3D-Body MHR) | `python -m v2d.sam3d_body.docker.build` | `python -m v2d.sam3d_body.docker.run_<tool> --args` |
| **v2d_rosbag** | `run_rosbag_to_edex` | Extract images + intrinsics from ROS bags to EDEX format | `python -m v2d.rosbag.docker.build` | `python -m v2d.rosbag.docker.run_rosbag_to_edex --args` |
| **v2d_mv_preprocess** | `run_mv_preprocess`, `run_preprocess_stereo` | Multi-view stereo rectification, rescaling, video encoding, HOI bbox remap | `python -m v2d.mv.preprocess.docker.build` | `python -m v2d.mv.preprocess.docker.run_mv_preprocess --args` |
| **v2d_mv_calibration** | `run_calibrate_extrinsics` | Chessboard extrinsic calibration (PnP + Ceres bundle adjustment) | `python -m v2d.mv.calibration.docker.build` | `python -m v2d.mv.calibration.docker.run_calibrate_extrinsics --args` |
| **v2d_mv_postprocess** | `run_mv_render_hoi_overlay`, `run_mv_visualize_wis3d`, `run_mv_eval_chamfer_object`, `run_mv_eval_chamfer_human` | HOI overlay rendering, Wis3D 3D visualization, chamfer distance evaluation | `python -m v2d.mv.postprocess.docker.build` | `python -m v2d.mv.postprocess.docker.run_<tool> --args` |

**Shared packages** (no Docker images — installed inside other modules' containers as dependencies):

| Package | Description |
|---------|-------------|
| **v2d_common** | Shared datatypes (`DepthImage`, `CameraIntrinsics`, `Transform3d`, `BoundingBox`, `Mask`, etc.) |
| **v2d_mv** | Multi-view utilities: rig config (`v2d.mv.rig`), video I/O (`v2d.mv.io`), math (`v2d.mv.math`). Optional deps: `[io]`, `[math]`, `[all]` |

---

## Setup

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with GPU support
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- Python 3.10+

For the v0.2 HOI object-reconstruction pipeline, RTX A6000 (SM 86) and L40S
(SM 89) are validated. Blackwell compute capability 12.0 (`sm_120`), including
RTX PRO 6000 Blackwell, is not supported by the TensorRT and cuVSLAM versions in
`v2d_cusfm`. `scripts/build_containers.sh` and the HOI pipeline launcher fail
before doing expensive work when this architecture is detected. See the
[module compatibility notes](modules/v2d_hoi_object_reconstruction/README.md#gpu-compatibility).

### 1. Install the Docker orchestration packages

Each module exposes a **docker** package (lightweight Python wrappers that build and run containers).

**Quick install (all packages):**

```bash
cd reconstruction
python3 -m venv .venv
source .venv/bin/activate
./scripts/install_packages.sh
```

If you already use an isolated Python 3.10+ environment, activate it and run
only `./scripts/install_packages.sh`.

Install only the modules you need:

```bash
# From the repo root
cd reconstruction

# Install docker packages for the modules you want to use
pip install -e modules/v2d_sam3d/docker
pip install -e modules/v2d_sam3d_body/docker
pip install -e modules/v2d_moge/docker
pip install -e modules/v2d_sam2/docker
pip install -e modules/v2d_foundation_pose/docker
pip install -e modules/v2d_detectron2/docker
# ... and/or: v2d_unidepth, v2d_grounding_dino, v2d_foundation_stereo
```

Or install all docker packages at once (including the example pipeline):

```bash
# From reconstruction/ - install all docker packages + v2d_pipelines in one command
pip install -e modules/v2d_sam2/docker -e modules/v2d_sam3d/docker -e modules/v2d_sam3d_body/docker \
  -e modules/v2d_unidepth/docker -e modules/v2d_moge/docker \
  -e modules/v2d_foundation_pose/docker -e modules/v2d_foundation_stereo/docker \
  -e modules/v2d_grounding_dino/docker -e modules/v2d_cusfm/docker -e modules/v2d_bundlesdf/docker \
  -e modules/v2d_hoi_object_reconstruction/docker -e modules/v2d_ego_hand_reconstruction/docker \
  -e modules/v2d_detectron2/docker \
  -e modules/v2d_pipelines
```

This installs `v2d-pipelines` and all docker packages (v2d_pipelines declares them as dependencies). Alternatively:

```bash
for d in modules/v2d_*/docker; do pip install -e "$d"; done
```

### 2. Build Docker images

Each module has its own image.

**Build all images:**

```bash
cd reconstruction
source .venv/bin/activate  # or activate your own Python 3.10+ environment
./scripts/build_containers.sh
```

Or build individually (run from any directory after install):

```bash
python -m v2d.sam3d.docker.build
python -m v2d.moge.docker.build
# ... repeat for each module you use
```

### 3. Download weights

Run `run_download_weights` for each module that requires model weights (e.g. via `python -m v2d.sam3d.docker.run_download_weights --output_dir data/weights/sam3d`).

For GeoCalib, pre-warm the torch hub cache before using `--run_geocalib` or `--gravity_align`:

```bash
python -m v2d.geocalib.docker.run_download_weights --output_dir data/weights/geocalib
```

### Design pattern: host orchestration, containerized inference

This project separates **orchestration** (run on the host) from **inference** (run inside Docker):

| Layer | Location | Role |
|-------|----------|------|
| **Docker package** | Host (`pip install -e modules/v2d_*/docker`) | Thin Python wrappers that construct `docker run` commands, mount volumes, and invoke the container. No heavy ML deps on the host. |
| **Lib package** | Container (installed in Dockerfile) | Actual inference code (PyTorch, ONNX, etc.) and model logic. Runs only inside the built image. |

**Why `pip install -e <module>/docker`?**

- The `docker/` folder is a **pip-installable package** (`v2d.<module>.docker`) that exposes callables like `run_image_to_mesh`, `run_video_to_depth`, etc.
- Installing it makes `from v2d.sam3d.docker.run_image_to_mesh import run_image_to_mesh` work, so you can compose pipelines in Python.
- The package is lightweight (subprocess, paths, argparse) and has no ML dependencies. It simply spawns containers.
- `build` is part of the same package; after install run `python -m v2d.<module>.docker.build` to build the image (from any directory).

**Flow:** Host Python → calls `run_*()` → spawns Docker container → container runs `lib/` code → results written to mounted volumes.

**Why this design?**

- **Isolation:** Each module has its own environment (CUDA, PyTorch) without host pollution.
- **Reproducibility:** Containers pin exact dependency versions.
- **Portability:** Run the same containers on different hosts; only Docker + GPU are required on the host.
- **Composable pipelines:** The host can import and chain multiple `run_*` functions (e.g. `v2d.pipelines.example_pipeline`) without installing heavy ML stacks locally.

---

## Modules & Tools

### v2d_unidepth

Monocular depth estimation using UniDepth.

| Tool | Function | Description |
|------|----------|-------------|
| `run_image_to_depth` | `run_image_to_depth(image_path, depth_path, intrinsics_path, weights_path, dev=False)` | Estimate depth and camera intrinsics from a single image |
| `run_video_to_depth` | `run_video_to_depth(video_path, depth_folder, intrinsics_folder, weights_path, dev=False)` | Estimate depth and intrinsics for each video frame |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download UniDepth model weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.unidepth.docker.build`
**Execute:** `python -m v2d.unidepth.docker.run_image_to_depth --image_path ... --depth_path ... --intrinsics_path ... --weights_path ...`

---

### v2d_moge

Video-to-depth using Midas with Grounded MoG prior.

| Tool | Function | Description |
|------|----------|-------------|
| `run_image_to_depth` | `run_image_to_depth(image_path, depth_path, intrinsics_path, weights_path, dev=False)` | Single image to depth map |
| `run_video_to_depth` | `run_video_to_depth(video_path, depth_folder, intrinsics_folder, weights_path, dev=False)` | Video to per-frame depth + intrinsics |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download MoGE model weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.moge.docker.build`
**Execute:** `python -m v2d.moge.docker.run_video_to_depth --video_path ... --depth_folder ... --intrinsics_folder ... --weights_path ...`

---

### v2d_sam2

Segment Anything Model 2 for video segmentation.

| Tool | Function | Description |
|------|----------|-------------|
| `run_video_to_masks` | `run_video_to_masks(video_path, prompts_path, masks_dir, weights_dir, dev=False)` | Generate masks from video using prompts JSON |
| `run_mv_videos_to_masks` | `run_mv_videos_to_masks(bbox_dir, output_dir, weights_dir, image_dir=None, video_dir=None, config_path=..., dev=False)` | Multi-view segmentation from bbox tracks (`.pt`) or grounding dino JSONs |
| `run_annotate` | `run_annotate(video_path, prompts_path, port=8080, dev=False)` | Web UI to annotate video and save prompts JSON |
| `run_download_weights` | `run_download(output_dir, repo_id="facebook/sam3.1", source="modelscope", dev=False)` | Download SAM 3.1 weights from [ModelScope `facebook/sam3.1`](https://www.modelscope.cn/models/facebook/sam3.1) |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.sam2.docker.build`
**Execute (single):** `python -m v2d.sam2.docker.run_video_to_masks --video_path ... --prompts_path ... --masks_dir ... --weights_dir ...`
**Execute (multi-view):** `python -m v2d.sam2.docker.run_mv_videos_to_masks --bbox_dir ... --image_dir ... --output_dir ... --weights_dir ...`

---

### v2d_sam3d

3D mesh reconstruction from single images with masks.

| Tool | Function | Description |
|------|----------|-------------|
| `run_image_to_mesh` | `run_image_to_mesh(image_path, mask_path, mesh_path, transform_path, intrinsics_path, weights_dir, ...)` | Generate 3D mesh (GLB), transform, and intrinsics from image+mask |
| `run_render_debug_image` | `run_render_debug_image(image_path, mesh_path, transform_path, intrinsics_path, output_image_path, ...)` | Render mesh overlay for debugging |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download SAM3D model weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.sam3d.docker.build` (includes EGL/Pyrender for headless overlay videos)
**Execute:** `python -m v2d.sam3d.docker.run_image_to_mesh --image_path ... --mask_path ... --mesh_path ... --transform_path ... --intrinsics_path ... --weights_dir ...`

---

### v2d_grounding_dino

Text-guided object detection using Grounding DINO.

| Tool | Function | Description |
|------|----------|-------------|
| `run_image_to_object_bboxes` | `run_image_to_object_bboxes(image_path, output_path, prompt, model_dir, ...)` | Detect objects in a single image by text prompt |
| `run_image_list_to_object_bboxes` | `run_image_list_to_object_bboxes(image_dir, output_path, prompt, model_dir, ...)` | Batch object detection on image directory |
| `run_video_to_object_bboxes` | `run_video_to_object_bboxes(video_path, output_path, prompt, model_dir, ...)` | Per-frame object detection on video |
| `run_mv_image_list_to_object_bboxes` | `run_mv_image_list_to_object_bboxes(image_dir, prompt_path, output_dir, model_dir, config_path=..., dev=False)` | Multi-view detection from a plain-text prompt file across rig cameras |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download Grounding DINO model weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.grounding_dino.docker.build`
**Execute (single):** `python -m v2d.grounding_dino.docker.run_image_to_object_bboxes --image_path ... --output_path ... --prompt "person" --model_dir ...`
**Execute (multi-view):** `python -m v2d.grounding_dino.docker.run_mv_image_list_to_object_bboxes --image_dir ... --prompt_path ... --output_dir ... --model_dir ...`

---

### v2d_foundation_stereo

Stereo depth estimation from left/right image pairs.

| Tool | Function | Description |
|------|----------|-------------|
| `run_image_to_depth` | `run_image_to_depth(left_image_path, right_image_path, depth_path, intrinsics_path, model_dir, calibration_file|fx,fy,cx,cy,baseline, ...)` | Single stereo pair → depth map |
| `run_image_list_to_depth` | `run_image_list_to_depth(left_dir, right_dir, depth_folder, intrinsics_folder, model_dir, ...)` | Batch stereo pairs → depth maps |
| `run_mv_image_list_to_depth` | `run_mv_image_list_to_depth(camera_params_path, image_dir, output_dir, model_dir, scale=None, config_path=..., dev=False)` | Multi-view stereo depth for all pairs in a rig |
| `run_export_engine` | `run_export_engine(model_dir, dev=False)` | Export ONNX model to TensorRT engine |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download Foundation Stereo model weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.foundation_stereo.docker.build`
**Execute (single):** `python -m v2d.foundation_stereo.docker.run_image_to_depth --left_image_path ... --right_image_path ... --depth_path ... --intrinsics_path ... --model_dir ... --calibration_file ...`
**Execute (multi-view):** `python -m v2d.foundation_stereo.docker.run_mv_image_list_to_depth --camera_params_path ... --image_dir ... --output_dir ... --model_dir ...`

---

### v2d_foundation_pose

This standalone module is used by multiview and legacy pipelines. The unified egocentric
pipeline installs and runs Point2Pose in `v2d_egomatrix`.

6D object pose estimation and mesh alignment from video.

| Tool | Function | Description |
|------|----------|-------------|
| `run_video_to_poses` | `run_video_to_poses(video_path, depth_folder, masks_folder, camera_intrinsics_path, mesh_path, poses_dir, weights_dir, backend="nvidia_tensorrt", ...)` | Track object pose per frame using mesh, depth, masks |
| `run_mv_videos_to_poses` | `run_mv_videos_to_poses(camera_params_path, depth_dir, mask_dir, mesh_path, weights_dir, output_dir, backend="nvidia_tensorrt", image_dir=None, video_dir=None, config_path=..., debug=-1, dev=False)` | Multi-view 6-DoF tracking with one shared scorer/refiner runtime and SE(3) pose fusion |
| `run_render_overlay` | `run_render_overlay(video_path, poses_dir, mesh_path, camera_intrinsics_path, output_dir, dev=False)` | Render mesh overlay on video given poses |
| `run_estimate_scale` | `run_estimate_scale(mesh_path, rgb_path, depth_path, mask_path, intrinsics_path, transform_path, output_transform_path, weights_dir, ...)` | Estimate mesh scale from RGBD alignment |
| `run_align_mesh_scale` | `run_align_mesh_scale(mesh_path, depth_path, mask_path, intrinsics_path, transform_path, output_transform_path, dev=False)` | Align mesh scale to depth map |
| `run_transform_mesh` | `run_transform_mesh(input_mesh, output_mesh, transform_path, dev=False)` | Apply transform matrix to mesh |
| `run_simplify_mesh` | `run_simplify_mesh(input_mesh, output_mesh, faces=None, factor=None, dev=False)` | Simplify mesh (reduce polygon count) |
| `run_download_weights` | `run_download(output_dir, backend="nvidia_tensorrt", accept_nvidia_model_eula=True, dev=False)` | Download the pinned NVIDIA NGC ONNX models or explicit NVLabs fallback checkpoints |
| `run_export_engines` | `run_export_engines(weights_dir, force=False, dev=False)` | Prebuild versioned scorer/refiner TensorRT engines on the current GPU |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.foundation_pose.docker.build`
**Execute (single):** `python -m v2d.foundation_pose.docker.run_video_to_poses --video_path ... --depth_folder ... --masks_folder ... --camera_intrinsics_path ... --mesh_path ... --poses_dir ... --weights_dir ...`
**Execute (multi-view):** `python -m v2d.foundation_pose.docker.run_mv_videos_to_poses --camera_params_path ... --image_dir ... --depth_dir ... --mask_dir ... --mesh_path ... --weights_dir ... --output_dir ...`

The production default is `nvidia_tensorrt`, using the commercial NVIDIA TAO
FoundationPose release `deployable_v1.0` in FP32. Provision and prebuild the
cache after reviewing the NVIDIA Open Model License on NGC:

```bash
python -m v2d.foundation_pose.docker.run_download_weights \
  --output_dir data/weights/foundation_pose \
  --backend nvidia_tensorrt \
  --accept_nvidia_model_eula

python -m v2d.foundation_pose.docker.run_export_engines \
  --weights_dir data/weights/foundation_pose
```

Engine names encode the ONNX hash, TensorRT version, GPU compute capability,
and FP32 precision. Matching prebuilt engines are reused. If none is present,
the runtime builds one atomically beside the models, or under the writable
directory selected by `FOUNDATIONPOSE_ENGINE_CACHE_DIR`. It never silently
falls back to the old checkpoint. Use `--backend nvlabs_pytorch` explicitly
for comparisons or debugging. Multi-view output includes
`foundation_pose_runtime.json` with the selected backend and model/runtime
identity; pose files and downstream schemas are unchanged.

---

### v2d_hoi_object_reconstruction

End-to-end textured 3D mesh reconstruction from hand-object interaction video using a two-stage scan (object stationary → rotated → stationary).

| Tool | Description |
|------|-------------|
| `run_reconstruction` | Full pipeline: CuSFM → depth → mask → Stage-1 NeRF → FoundationPose → Stage-2 NeRF → textured mesh |
| `run_fp_tracking` | FoundationPose tracking only: center mesh → depth → mask → FP tracking → render overlay |

**Setup and build (from `reconstruction/`):** Activate the source checkout's
Python environment and run `./scripts/install_packages.sh`, then run
`./scripts/build_containers.sh` to build the source release's images. Model
weights are downloaded separately.

**Example (from `reconstruction/`):**

The repo includes example data at `modules/v2d_hoi_object_reconstruction/assets/basketball_example/` (203 stereo frames, 960×600) for quick testing.

```bash
python modules/v2d_hoi_object_reconstruction/docker/run_reconstruction.py \
    --mapping_data_dir modules/v2d_hoi_object_reconstruction/assets/basketball_example \
    --job_dir          data/outputs/hoi_recon/basketball_example \
    --prompt           "basketball"
```

**Inputs:** `mapping_data_dir/` — stereo images (`front_stereo_camera_left/`, `front_stereo_camera_right/`), `frames_meta.json`, `frame_metadata.jsonl`
**Outputs:** `job_dir/merged_recon/textured_mesh.obj` and `job_dir/merged_recon/output.glb` — final textured mesh; `job_dir/stage1_recon/textured_mesh.obj` and `job_dir/stage1_recon/output.glb` — Stage-1 mesh

See
[`modules/v2d_hoi_object_reconstruction/README.md`](modules/v2d_hoi_object_reconstruction/README.md)
for full pipeline details and troubleshooting. For agent-assisted setup,
execution, monitoring, and verification, use the repository's focused
[`setup`](../.claude/skills/hoi-object-reconstruction-setup/SKILL.md),
[`run`](../.claude/skills/hoi-object-reconstruction-run/SKILL.md), and
[`doctor`](../.claude/skills/hoi-object-reconstruction-doctor/SKILL.md) skills
and follow the module README's [Agentic
Workflow](modules/v2d_hoi_object_reconstruction/README.md#agentic-workflow)
section.

---

### v2d_ego_hand_reconstruction

4D hand reconstruction from egocentric videos. Integrates ViPE and Dyn-HaMR in containerized environments. Vendored from [IsaacTeleop](https://github.com/NVIDIA/IsaacTeleop).

| Tool | Description |
|------|-------------|
| `run_reconstruction` | Full pipeline: video → ViPE camera estimation → Dyn-HaMR hand reconstruction |

**Setup:**

Follow the steps in [`modules/v2d_ego_hand_reconstruction/README.md`](modules/v2d_ego_hand_reconstruction/README.md).

**Build:**

`python v2d_ego_hand_reconstruction/docker/build.py` (builds both ViPE and Dyn-HaMR images).

**Example:**

```bash
python modules/v2d_ego_hand_reconstruction/docker/run_reconstruction.py \
    --video_input path/to/video.mp4 \
    --output_dir  path/to/outputs
```

Or programmatically:

```python
from v2d_ego_hand_reconstruction.docker.run_reconstruction import run_reconstruction

run_reconstruction(
    video_input="path/to/video.mp4",
    output_dir="path/to/outputs",
)
```

**Inputs:**

Egocentric video (local path or `s3://` URL).

**Outputs:**

`<output_dir>/logs/` — hand reconstruction results and visualization grids.

See [`modules/v2d_ego_hand_reconstruction/README.md`](modules/v2d_ego_hand_reconstruction/README.md) for full details.

---

### v2d_cusfm

Structure-from-motion using CuSFM. Produces camera poses for a stereo image sequence.

**Inputs:**
- `input_dir/` — stereo images (e.g. `front_stereo_camera_left/*.jpeg`) and `frames_meta.json` with camera calibration

**Outputs:**
- `output_dir/keyframes/frames_meta.json` — camera poses for each keyframe

**Build:** `python modules/v2d_cusfm/docker/build.py`

**Example (from `reconstruction/`):**

The repo includes example data at `modules/v2d_hoi_object_reconstruction/assets/basketball_example/` (shared with the HOI reconstruction pipeline).

```bash
python modules/v2d_cusfm/docker/run_image_list_to_sfm.py \
    --input_dir  modules/v2d_hoi_object_reconstruction/assets/basketball_example \
    --output_dir data/outputs/cusfm/basketball_example
```

---

### v2d_bundlesdf

SDF learning and texture baking from pre-computed camera poses. Takes keyframes with depth and masks, outputs a textured mesh.

> **Note:** This module only covers SDF learning and texture baking. Pose tracking (BundleTrack) is not supported — camera poses must be pre-computed externally (e.g. via `v2d_cusfm`).

**Inputs:**
- `recon_dir/keyframes.yml` — camera-to-object poses per keyframe
- `recon_dir/left/` — RGB images (one per keyframe)
- `recon_dir/depth/` — depth maps (uint16 PNG, one per keyframe)
- `recon_dir/masks/` — object masks (grayscale PNG, one per keyframe)
- `config.yaml` — NeRF/SDF config (e.g. `theseus_optimizer_hawk.yaml`)

**Outputs:**
- `recon_dir/textured_mesh.obj` — final textured mesh (+ `.mtl`, `_0.png` texture atlas)
- `recon_dir/output.glb` — self-contained GLB exported from the textured mesh
- `recon_dir/mesh_cleaned.obj` — untextured SDF mesh

**Build:** `python modules/v2d_bundlesdf/docker/build.py`

**Example (from `reconstruction/`):**

The repo includes example data at `modules/v2d_bundlesdf/assets/stage1_example/` (19 keyframes with RGB, depth, and masks) for quick testing. A per-dataset config with correct intrinsics is required (the default config has Hawk 1920×1200 intrinsics):

```bash
python modules/v2d_bundlesdf/docker/run_reconstruct.py \
    --output_path modules/v2d_bundlesdf/assets/stage1_example \
    --weights_dir data/weights \
    --config     modules/v2d_bundlesdf/assets/stage1_example/config.yaml
```

---

### v2d_detectron2

Person detection and IoU-based tracking using Detectron2 ViTDet models. Supports single-camera and multi-view operation. Outputs `.pt` files containing `{det_cat_id, scores, bbox_track}`.

| Tool | Function | Description |
|------|----------|-------------|
| `run_track_bboxes` | `run_track_bboxes(weights_dir, output_path, image_dir=None, video_path=None, model_size="b", bbox_thr=0.5, iou_threshold=0.3, max_lost=30, min_hits=3, batch_size=1, debug=0, dev=False)` | Detect + track person bboxes on a single camera (image dir or video) |
| `run_mv_track_bboxes` | `run_mv_track_bboxes(weights_dir, output_dir, image_dir=None, video_dir=None, config_path=..., debug=-1, dev=False)` | Multi-view detection + tracking across cameras defined by rig config |
| `run_download_weights` | `run_download_weights(output_dir, model_sizes=["b"], dev=False)` | Download ViTDet checkpoint(s) (b/l/h) |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.detectron2.docker.build`

**Execute (single-cam):** `python -m v2d.detectron2.docker.run_track_bboxes --video_path ... --weights_dir ... --output_path ... --model_size b`

**Execute (multi-view):** `python -m v2d.detectron2.docker.run_mv_track_bboxes --video_dir ... --weights_dir data/weights/detectron2 --output_dir data/outputs/detectron2`

**Example (single-cam):** From `reconstruction/`:

```bash
# 1. Download weights
python -m v2d.detectron2.docker.run_download_weights --output_dir data/weights/detectron2

# 2. Run person detection + tracking (sample video at modules/v2d_detectron2/assets/test_video.mp4)
python -m v2d.detectron2.docker.run_track_bboxes \
  --video_path modules/v2d_detectron2/assets/test_video.mp4 \
  --weights_dir data/weights/detectron2 \
  --output_path data/outputs/detectron2/bbox_track.pt \
  --debug 2
```

**Output:** `bbox_track.pt` — a dict with `{det_cat_id, scores, bbox_track}` (numpy arrays). `bbox_track` has shape `(N, 4)` in `[x1, y1, x2, y2]` format, one row per frame.

---

### v2d_sam3d_body

Human body pose and shape estimation using SAM3D-Body with multi-view MHR (Multi-Hypothesis Recovery) optimization.

| Tool | Function | Description |
|------|----------|-------------|
| `run_estimate_mhr_params` | `run_estimate_mhr_params(cam_intrinsics_path, weights_dir, bbox_path, output_params_path, image_dir=None, video_path=None, output_mesh_path=None, debug=-1, dev=False)` | Estimate MHR body parameters from a single camera (image dir or video) |
| `run_mv_optimize_mhr_params` | `run_mv_optimize_mhr_params(camera_params_path, weights_dir, bbox_dir, output_dir, image_dir=None, video_dir=None, config_path=..., debug=-1, dev=False)` | Multi-view MHR parameter optimization across cameras |
| `run_download_weights` | `run_download(output_dir, dev=False)` | Download SAM3D-Body and MoGe-2 weights |
| `run_shell` | `run_shell(dev=False)` | Interactive bash shell in container |

**Build:** `python -m v2d.sam3d_body.docker.build`

**Execute (single-cam):** `python -m v2d.sam3d_body.docker.run_estimate_mhr_params --image_dir ... --cam_intrinsics_path ... --weights_dir ... --bbox_path ... --output_params_path ...`

**Execute (multi-view):** `python -m v2d.sam3d_body.docker.run_mv_optimize_mhr_params --image_dir ... --camera_params_path ... --weights_dir ... --bbox_dir ... --output_dir ...`

**Example (single-cam):** From `reconstruction/`:

```bash
# 1. Download weights
python -m v2d.sam3d_body.docker.run_download_weights --output_dir data/weights/sam3d_body

# 2. Run MHR body estimation (uses bundled test assets)
python -m v2d.sam3d_body.docker.run_estimate_mhr_params \
  --video_path modules/v2d_sam3d_body/assets/test_video.mp4 \
  --cam_intrinsics_path modules/v2d_sam3d_body/assets/cam_intrinsics.json \
  --weights_dir data/weights/sam3d_body \
  --bbox_path modules/v2d_sam3d_body/assets/bbox_track.pt \
  --output_params_path data/outputs/sam3d_body/params \
  --output_mesh_path data/outputs/sam3d_body/meshes \
  --debug 2
```

---

### v2d_rosbag

Extract images and camera intrinsics from ROS bags into EDEX format (per-camera image directories + calibration files).

| Tool | Function | Description |
|------|----------|-------------|
| `run_rosbag_to_edex` | `run_rosbag_to_edex(rosbag_path, output_dir, config_path=..., no_extrinsics=False, dev=False)` | Extract ROS bag to EDEX images + intrinsics |

**Build:** `python -m v2d.rosbag.docker.build`
**Execute:** `python -m v2d.rosbag.docker.run_rosbag_to_edex --rosbag_path ... --output_dir ...`

---

### v2d_mv_preprocess

Multi-view stereo rectification, rescaling, video encoding, and HOI metadata processing. Processes all stereo pairs defined by a rig config: rectifies left/right images, applies scaling/cropping, optionally encodes output videos, remaps HOI bounding boxes through the preprocessing pipeline, and extracts the object prompt to `prompt.txt`.

| Tool | Function | Description |
|------|----------|-------------|
| `run_mv_preprocess` | `run_mv_preprocess(image_dir, output_dir, camera_params_path=None, calibration_camera_params_path=None, hoi_metadata_path=None, config_path=..., dev=False)` | Multi-view preprocessing for all stereo pairs in a rig; imports calibration `K`/`P` before rectification and `T` before saving |
| `run_preprocess_stereo` | `run_preprocess_stereo(left_image_dir, right_image_dir, left_output_image_dir, right_output_image_dir, camera_params_path, left_cam_id, right_cam_id, ...)` | Single stereo pair rectification |

**Build:** `python -m v2d.mv.preprocess.docker.build`
**Execute:** `python -m v2d.mv.preprocess.docker.run_mv_preprocess --image_dir ... --output_dir ... --camera_params_path ...`

`calibration_camera_params_path` should point to the calibrated EDEX. The
deprecated `extrinsics_camera_params_path` Python, YAML, CLI, and Docker name
remains accepted as an alias. For the current stereo-4 dataset,
preprocessing's `correction_focal` mapping applies the legacy focal correction
to cameras 6 and 7 and persists it in the processed camera parameters.

---

### v2d_mv_calibration

Chessboard-based extrinsic camera calibration. Detects chessboard corners across all cameras and frames, initializes camera extrinsics via PnP chain, then refines with Ceres bundle adjustment.

| Tool | Function | Description |
|------|----------|-------------|
| `run_calibrate_extrinsics` | `run_calibrate_extrinsics(camera_params_path, rgb_dir, output_dir, config_path=..., start=None, stop=None, step=None, num_workers=None, dev=False, use_marker_chessboard=False, calibration_setup=None)` | Calibrate multi-camera extrinsics from chessboard images; optionally select a packaged calibration setup or marker-aware SB detection for a contrasting three-dot asymmetric pattern |

Marker mode requires all three contrasting dots and the complete corner grid;
detections without the unique origin marker are rejected without a legacy
fallback. The library and Docker wrapper default to legacy detection, while the
checked-in MV calibration OSMO workflow enables marker mode.

Calibration supports an optional `correction_focal` mapping from camera ID to a
positive focal scale. When configured, corrections are applied before PnP and
bundle adjustment and persisted in the output camera parameters. The packaged
stereo-4 setups currently leave this mapping empty; focal correction remains a
preprocessing-stage operation until calibration conventions are standardized.

**Build:** `python -m v2d.mv.calibration.docker.build`
**Execute:** `python -m v2d.mv.calibration.docker.run_calibrate_extrinsics --camera_params_path ... --rgb_dir ... --output_dir ... [--calibration_setup stereo4_6x10_100mm_marker] [--use_marker_chessboard]`

---

### v2d_mv_postprocess

Post-processing visualization and evaluation for multi-view reconstruction results. Renders human-object interaction overlay videos, exports interactive 3D visualizations, and evaluates chamfer distance between reconstructed meshes and depth point clouds.

| Tool | Function | Description |
|------|----------|-------------|
| `run_mv_render_hoi_overlay` | `run_mv_render_hoi_overlay(camera_params_path, object_mesh_path, object_pose_dir, human_pose_dir, output_dir, image_dir=None, video_dir=None, config_path=..., dev=False)` | Render object + human mesh overlay videos per camera |
| `run_mv_visualize_wis3d` | `run_mv_visualize_wis3d(camera_params_path, object_mesh_path, object_pose_dir, human_pose_dir, output_dir, config_path=..., dev=False)` | Export Wis3D interactive 3D visualization |
| `run_mv_eval_chamfer_object` | `run_mv_eval_chamfer_object(camera_params_path, object_mesh_path, object_pose_dir, output_dir, depth_dir, mask_dir, config_path=..., dev=False)` | Evaluate chamfer distance: object mesh vs. depth point clouds |
| `run_mv_eval_chamfer_human` | `run_mv_eval_chamfer_human(camera_params_path, human_pose_dir, output_dir, depth_dir, mask_dir, config_path=..., dev=False)` | Evaluate chamfer distance: human mesh vs. depth point clouds |

**Build:** `python -m v2d.mv.postprocess.docker.build`
**Execute:** `python -m v2d.mv.postprocess.docker.run_mv_render_hoi_overlay --image_dir ... --camera_params_path ... --object_mesh_path ... --object_pose_dir ... --human_pose_dir ... --output_dir ...`

---

## Multi-View Pipelines

### run_mv_hoi_reconstruction.py

Local Docker-orchestrated multi-view reconstruction for one rosbag sequence.
The supported object path uses the prompt in `hoi_metadata.yaml` with Grounding
DINO, followed by SAM 3.1 and FoundationPose. The human path uses Detectron2, SAM 3.1,
and SAM3D Body. Post-processing produces SOMA-X parameters, ground-plane and
fused-point-cloud outputs, Chamfer and silhouette diagnostics, overlay videos,
and Wis3D data.

```
                                     ┌─ object detection → object masks → pose tracking ───┐
rosbag → preprocess → stereo depth ──┤                                                     ├─ eval + overlay + wis3d
                                     └─ human detection  → human masks  → body estimation ─┘
```

This local runner stops after reconstruction diagnostics. It does not execute
production accuracy gating, HITL/human QC, interaction trimming, or final
dataset export. See the combined
[local MV calibration and HOI reconstruction runbook](docs/mv_hoi_local_pipeline.md)
for data and capture guidance, camera and compute expectations, setup,
prerequisite calibration, the complete reconstruction input contract, output
validation, rerun behavior, and troubleshooting.

Basic invocation:

```bash
python -m v2d.pipelines.run_mv_hoi_reconstruction \
    --rosbag_path /data/rosbags/2026-03-28_session1 \
    --output_dir /data/datasets/2026-03-28_session1 \
    --calibration_camera_params_path /data/datasets/2026-03-28_calibration/extrinsics/edex \
    --obj_mesh_path /data/meshes/object.glb
```

### run_mv_calibration.py

Calibration pipeline for datasets containing chessboard images. It uses the
same marker-aware 100 mm calibration setup as the production workflow by
default and produces an EDEX file with calibrated camera extrinsics. Rosbag
extraction and calibration run in local Docker containers; neither stage
requires a GPU.

**Stages:**
1. **Rosbag extraction** — extract calibration images + intrinsics
2. **Extrinsic calibration** — chessboard detection → PnP → Ceres bundle adjustment

**Usage:**

```bash
python -m v2d.pipelines.run_mv_calibration \
    --rosbag_path /data/rosbags/2026-03-28_calibration \
    --output_dir /data/datasets/2026-03-28_calibration
```

Select another packaged board definition when needed, for example:

```bash
python -m v2d.pipelines.run_mv_calibration \
    --rosbag_path /data/rosbags/2026-03-28_calibration \
    --output_dir /data/datasets/2026-03-28_calibration \
    --calibration_setup stereo4_6x10_22p58mm_marker
```

The calibration output (`<output_dir>/extrinsics/edex`) is passed as
`--calibration_camera_params_path` to `run_mv_hoi_reconstruction.py`. The old
`--extrinsics_camera_params_path` spelling remains a deprecated alias outside
OSMO workflows.

---

## Build & Execute (Summary)

All modules share the same build pattern. Each Dockerfile uses `reconstruction/modules` as build context (parent of each `v2d_*` folder).

| Action | Command |
|--------|---------|
| **Build** | `python -m v2d.<module>.docker.build` |
| **Execute** | `python -m v2d.<module>.docker.run_<tool> --arg1 ... --arg2 ...` |
| **Dev mode** | Add `--dev` to mount local modules at `/workspace` |

Example pipeline usage (install `v2d-pipelines` and docker packages; see Setup above):

```bash
# From reconstruction/ - install all in one command
pip install -e modules/v2d_sam2/docker -e modules/v2d_sam3d/docker -e modules/v2d_sam3d_body/docker \
  -e modules/v2d_unidepth/docker -e modules/v2d_moge/docker \
  -e modules/v2d_foundation_pose/docker -e modules/v2d_foundation_stereo/docker \
  -e modules/v2d_grounding_dino/docker -e modules/v2d_cusfm/docker -e modules/v2d_bundlesdf/docker \
  -e modules/v2d_hoi_object_reconstruction/docker -e modules/v2d_ego_hand_reconstruction/docker \
  -e modules/v2d_detectron2/docker \
  -e modules/v2d_pipelines
```

Then run from `reconstruction/` or repo root:

```bash
python -m v2d.pipelines.example_pipeline
```

Or import in Python:

```python
from v2d.sam3d.docker.run_image_to_mesh import run_image_to_mesh
from v2d.moge.docker.run_video_to_depth import run_video_to_depth
# ... etc.
```

---

## Dependencies

- Docker with GPU support (`--gpus all`)
- NVIDIA Container Toolkit
- Weights must be downloaded per-module via `run_download_weights` before first use

---

## Contributing

Rough guidelines for adding new packages to the reconstruction pipeline:

### 1. Module layout

Create a new module under `reconstruction/modules/`:

```
v2d_<name>/
├── lib/                    # Core logic (Python package)
│   ├── __init__.py
│   ├── <tool>.py           # One module per tool/entry point
│   └── download_weights.py # If model weights are needed
└── docker/
    ├── Dockerfile
    ├── build.py
    ├── run_<tool>.py       # One wrapper per lib entry point
    ├── run_download_weights.py  # If applicable
    └── run_shell.py
```

### 2. Docker conventions

- **Build context:** Use `reconstruction/modules` (parent of `v2d_*`) as the Docker build context so `v2d_common` and sibling modules are available.
- **Image name:** `v2d_<name>` (matches folder).
- **Base image:** Use `pytorch/pytorch` variants for GPU workloads.
- **Install:** `pip install -e /workspace/v2d_common -e /workspace/v2d_<name>/lib` (or equivalent).

### 3. Run scripts

Each `run_*.py` should:

- Accept `dev: bool = False` to mount `reconstruction/modules` at `/workspace`.
- Use `--user $(id -u):$(id -g)` and `--gpus all` where appropriate.
- Use `os.path.abspath()` for all host paths before constructing volume mounts.
- Include an `if __name__ == "__main__"` block with `argparse` for CLI use.
- Expose a single callable (e.g. `run_<tool>`) for programmatic use.

### 4. Python package naming

- Folder: `v2d_snake_case` (e.g. `v2d_grounding_dino`).
- Python module: `v2d.snake_case` (e.g. `v2d.grounding_dino`).
- Ensure the lib is installable with `pip install -e .` (or via the Dockerfile).

### 5. Checklist

- [ ] Add `run_download_weights` if the module needs external model weights.
- [ ] Add `run_shell` for debugging (interactive `bash` in the container).
- [ ] Update this README: add the package to the summary table and create a detailed section.
- [ ] Add any shared types to `v2d_common` if other modules will consume them.
