# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GenIA test-time input-aligned single/multi-view 3D object reconstruction.

Bridges V2D inputs (single image or multi-view manifest with RGB, object mask,
optional metric depth, camera intrinsics, and camera-to-world extrinsics) into
``facebookresearch/GenIA`` (``python -m genia.core``) and exports the canonical
object mesh, OpenCV object-to-reference-camera ``Transform3d``, camera
intrinsics, and optional canonical 3D Gaussian Splatting ``.ply``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import tifffile
import trimesh

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d
from v2d.genia.lib.glb_export import export_mesh as _export_mesh

LOW_VRAM_BELOW_GIB = 44
VALID_DEPTH_BACKENDS = ("gt", "moge", "map_anything", "loopmap")


def resolve_sam3d_checkpoints_dir(weights_dir: str | Path) -> Path:
    """Resolve the SAM 3D Objects ``checkpoints/`` folder containing ``pipeline.yaml``.

    Supports ``GENIA_SAM3D_WEIGHTS`` override and all standard V2D layouts
    (``weights_dir/hf-download/checkpoints``, ``weights_dir/checkpoints``,
    ``weights_dir`` directly, or nested HF snapshot caches).
    """
    env_override = os.environ.get("GENIA_SAM3D_WEIGHTS")
    if env_override:
        cand = Path(env_override).expanduser().resolve()
        if (cand / "pipeline.yaml").is_file():
            return cand

    root = Path(weights_dir).expanduser().resolve()
    candidates = [
        root / "hf-download" / "checkpoints",
        root / "checkpoints",
        root,
    ]
    for cand in candidates:
        if (cand / "pipeline.yaml").is_file():
            return cand

    if root.is_dir():
        for match in sorted(root.rglob("pipeline.yaml")):
            return match.parent

    raise FileNotFoundError(
        f"SAM 3D Objects pipeline.yaml not found under {root}. "
        f"Tried: {[str(c) for c in candidates]}. "
        "Download weights with: python -m v2d.genia.docker.run_download_weights --output_dir <dir>"
    )


def genia_pose_to_opencv_transform(
    rotation_wxyz: list[float] | np.ndarray,
    translation: list[float] | np.ndarray,
    scale: list[float] | np.ndarray,
    c2w_ref: np.ndarray | None = None,
) -> Transform3d:
    """Convert a GenIA PyTorch3D-world object pose to an OpenCV camera-space Transform3d.

    In GenIA (see ``core/final.py`` and ``core/utils/io_utils.py``):
      - Canonical object mesh vertices ``v`` (from ``final/meshes/{obj:03d}.glb``)
        live in object-local PyTorch3D coordinates (no Y-up flip matrix applied).
      - Object-local -> PyTorch3D world: ``v_p3d = (v * s) @ R_q + t`` where
        ``R_q = quaternion_to_matrix(q_wxyz)`` uses right-multiplication.
      - PyTorch3D world -> R3/OpenCV world: ``v_world = v_p3d @ Nxy``,
        ``Nxy = diag(-1, -1, 1)``.
      - In column-vector form:
            p_world = (Nxy @ R_q.T) @ diag(s) @ p_local + Nxy @ t
      - Transforming into the reference camera (with OpenCV ``c2w_ref``):
            p_cam = R_w2c @ p_world + t_w2c
                  = (R_w2c @ Nxy @ R_q.T) @ diag(s) @ p_local
                    + (R_w2c @ (Nxy @ t) + t_w2c)
    """
    q = np.asarray(rotation_wxyz, dtype=np.float64).reshape(4)
    q_norm = np.linalg.norm(q)
    if q_norm < 1e-12:
        raise ValueError(f"Invalid zero-norm quaternion: {rotation_wxyz}")
    q = q / q_norm
    w, x, y, z = q
    R_q = Rotation.from_quat([x, y, z, w]).as_matrix()

    t_vec = np.asarray(translation, dtype=np.float64).reshape(3)
    s_arr = np.asarray(scale, dtype=np.float64).reshape(-1)
    if s_arr.size == 1:
        s_vec = np.repeat(float(s_arr[0]), 3)
    elif s_arr.size == 3:
        s_vec = s_arr
    else:
        raise ValueError(f"Expected 1 or 3 scale values, got {scale}")

    Nxy = np.diag([-1.0, -1.0, 1.0])
    R_world = Nxy @ R_q.T
    t_world = Nxy @ t_vec

    if c2w_ref is not None:
        c2w = np.asarray(c2w_ref, dtype=np.float64)
        if c2w.shape != (4, 4):
            raise ValueError(f"Expected 4x4 c2w_ref, got {c2w.shape}")
        w2c = np.linalg.inv(c2w)
        R_net = w2c[:3, :3] @ R_world
        t_net = w2c[:3, :3] @ t_world + w2c[:3, 3]
    else:
        R_net = R_world
        t_net = t_world

    q_xyzw = Rotation.from_matrix(R_net).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    return Transform3d(
        rotation=q_wxyz,
        translation=[float(v) for v in t_net],
        scale=[float(v) for v in s_vec],
    )


def _load_depth_array(depth_path: str | Path) -> np.ndarray:
    path = Path(depth_path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            # Pointmap (H, W, 3) in OpenCV camera coordinates: z is channel 2.
            return arr[..., 2].astype(np.float32)
        return arr.astype(np.float32)
    if path.suffix.lower() in {".tif", ".tiff"}:
        return tifffile.imread(str(path)).astype(np.float32)
    return DepthImage.load(str(path)).depth.astype(np.float32)


def _load_binary_mask(mask_path: str | Path) -> np.ndarray:
    arr = np.asarray(Image.open(mask_path))
    if arr.ndim == 3:
        arr = arr[..., -1] if arr.shape[-1] == 4 else arr.any(axis=-1)
    return arr != 0


def _resolve_manifest_path(raw: str | None, base_dir: Path | None) -> str | None:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_absolute() or base_dir is None:
        return str(p)
    return str((base_dir / p).resolve())


def normalize_views_to_ref_camera(views: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Express every view's ``c2w`` relative to view 0 so view 0 has ``c2w = I``."""
    if not views:
        raise ValueError("views list must be non-empty")
    has_c2w = [v.get("c2w") is not None for v in views]
    if not any(has_c2w):
        return [
            {**v, "c2w": np.eye(4, dtype=np.float32).tolist()}
            for v in views
        ]
    if not all(has_c2w):
        raise ValueError("Either all views or no views must provide c2w extrinsics")

    c2w_0 = np.asarray(views[0]["c2w"], dtype=np.float64)
    w2c_0 = np.linalg.inv(c2w_0)
    normalized: list[dict[str, Any]] = []
    for i, view in enumerate(views):
        c2w_i = np.asarray(view["c2w"], dtype=np.float64)
        c2w_rel = np.eye(4, dtype=np.float64) if i == 0 else (w2c_0 @ c2w_i)
        normalized.append({**view, "c2w": c2w_rel.astype(np.float32).tolist()})
    return normalized


def stage_genia_scene(
    views: list[dict[str, Any]],
    staging_root: str | Path,
    *,
    scene_name: str = "object",
    intrinsics: CameraIntrinsics | None = None,
    use_gt_geometry: bool = True,
    mask_depth_to_object: bool = True,
) -> tuple[str, Path, tuple[int, int]]:
    """Stage RGBs, instance masks, and optional GT depth/cameras in GenIA's layout.

    Returns ``(dataset_name, dataset_root, (width, height))`` where
    ``dataset_name`` is ``"mvsynth"`` (when ``use_gt_geometry=True``),
    ``"image"`` (single view without GT geometry), or ``"mvcustom"``
    (multi-view without GT geometry).
    """
    if not views:
        raise ValueError("At least one view is required to stage a GenIA scene")

    dataset_root = Path(staging_root).resolve()
    scene_dir = dataset_root / scene_name
    scene_dir.mkdir(parents=True, exist_ok=True)

    first_img = Image.open(views[0]["image_path"]).convert("RGB")
    width, height = first_img.size

    if use_gt_geometry:
        if intrinsics is None:
            raise ValueError("intrinsics are required when use_gt_geometry=True")
        norm_views = normalize_views_to_ref_camera(views)
        rgbs_dir = scene_dir / "rgbs"
        segs_dir = scene_dir / "segmentations"
        gt_dir = scene_dir / "gt"
        depth_dir = gt_dir / "depth"
        rgbs_dir.mkdir(parents=True, exist_ok=True)
        segs_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)

        cameras = []
        for idx, view in enumerate(norm_views):
            stem = f"{idx:05d}"
            img = Image.open(view["image_path"]).convert("RGB")
            if img.size != (width, height):
                img = img.resize((width, height), Image.BILINEAR)
            img.save(rgbs_dir / f"{stem}.png")

            mask_bool = _load_binary_mask(view["mask_path"])
            if mask_bool.shape != (height, width):
                mask_img = Image.fromarray(mask_bool.astype(np.uint8))
                mask_img = mask_img.resize((width, height), Image.NEAREST)
                mask_bool = np.asarray(mask_img) != 0
            # GenIA's load_masks reads raw uint8 values: 0 = background, 1 = object 1.
            Image.fromarray(mask_bool.astype(np.uint8), mode="L").save(segs_dir / f"{stem}.png")

            depth_path = view.get("depth_path")
            if depth_path is None:
                raise ValueError(f"View {idx} missing depth_path with use_gt_geometry=True")
            depth = _load_depth_array(depth_path)
            if depth.shape != (height, width):
                depth_img = Image.fromarray(depth)
                depth = np.asarray(depth_img.resize((width, height), Image.NEAREST), dtype=np.float32)

            invalid = ~np.isfinite(depth) | (depth <= 0.0)
            depth_mask_path = view.get("depth_mask_path")
            if depth_mask_path is not None:
                dmask = _load_binary_mask(depth_mask_path)
                if dmask.shape != (height, width):
                    dmask = (
                        np.asarray(
                            Image.fromarray(dmask.astype(np.uint8)).resize((width, height), Image.NEAREST)
                        )
                        != 0
                    )
                invalid |= ~dmask
            elif mask_depth_to_object:
                invalid |= ~mask_bool

            depth_clean = depth.copy()
            depth_clean[invalid] = 0.0
            tifffile.imwrite(str(depth_dir / f"{stem}.tiff"), depth_clean.astype(np.float32))

            cameras.append(
                {
                    "split": "train",
                    "c2w": view["c2w"],
                }
            )

        sx = float(width) / float(intrinsics.width) if intrinsics.width > 0 else 1.0
        sy = float(height) / float(intrinsics.height) if intrinsics.height > 0 else 1.0
        K = [
            [float(intrinsics.fx) * sx, 0.0, float(intrinsics.cx) * sx],
            [0.0, float(intrinsics.fy) * sy, float(intrinsics.cy) * sy],
            [0.0, 0.0, 1.0],
        ]
        cameras_payload = {
            "size": [int(width), int(height)],
            "K": K,
            "cameras": cameras,
        }
        with open(gt_dir / "cameras.json", "w") as f:
            json.dump(cameras_payload, f, indent=2)

        return "mvsynth", dataset_root, (width, height)

    if len(views) == 1:
        first_img.save(scene_dir / "0000.png")
        mask_bool = _load_binary_mask(views[0]["mask_path"])
        Image.fromarray(mask_bool.astype(np.uint8), mode="L").save(scene_dir / "0000_mask.png")
        return "image", dataset_root, (width, height)

    rgbs_dir = scene_dir / "rgbs"
    segs_dir = scene_dir / "segmentations"
    rgbs_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)
    for idx, view in enumerate(views):
        stem = f"{idx:05d}"
        img = Image.open(view["image_path"]).convert("RGB")
        if img.size != (width, height):
            img = img.resize((width, height), Image.BILINEAR)
        img.save(rgbs_dir / f"{stem}.png")
        mask_bool = _load_binary_mask(view["mask_path"])
        if mask_bool.shape != (height, width):
            mask_bool = (
                np.asarray(
                    Image.fromarray(mask_bool.astype(np.uint8)).resize((width, height), Image.NEAREST)
                )
                != 0
            )
        Image.fromarray(mask_bool.astype(np.uint8), mode="L").save(segs_dir / f"{stem}.png")
    return "mvcustom", dataset_root, (width, height)


def detect_low_vram() -> bool:
    """Return True if free CUDA memory is below GenIA's 44 GiB threshold."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        free_bytes, _ = torch.cuda.mem_get_info()
        return 0 <= free_bytes < LOW_VRAM_BELOW_GIB * (2**30)
    except Exception:
        return False


def build_genia_overrides(
    *,
    dataset_name: str,
    dataset_root: str | Path,
    scene_name: str,
    output_dir: str | Path,
    num_views: int,
    depth_backend: str = "gt",
    save_gaussian_ply: bool = False,
    low_vram: bool = False,
    icp: bool = False,
    seed: int | None = None,
    finetune_iterations: int | None = None,
    appearance_steps: int | None = None,
    stage1_inference_steps: int | None = None,
    downscale_factor: int = 1,
) -> list[str]:
    """Build Hydra CLI overrides for ``python -m genia.core``."""
    if depth_backend not in VALID_DEPTH_BACKENDS:
        raise ValueError(
            f"Unsupported depth_backend={depth_backend!r}; expected one of {VALID_DEPTH_BACKENDS}"
        )

    processing_name = "ground_truth" if depth_backend == "gt" else depth_backend
    experiment_name = "mv_static" if num_views > 1 else "mono_static"
    pipeline_name = "mv_ours" if num_views > 1 else "mono_ours"

    overrides = [
        f"+experiment={experiment_name}",
        f"dataset={dataset_name}",
        f"pipeline={pipeline_name}",
        f"processing={processing_name}",
        f"dataset.path={os.path.abspath(str(dataset_root))}",
        f"dataset.scene_name={scene_name}",
        f"dataset.downscale_factor={int(downscale_factor)}",
        "dataset.object_indices=[1]",
        f"output.output_dir={os.path.abspath(str(output_dir))}",
        "processing.resume_from_cache=false",
        "output.save_cache=false",
        "shape_init.shape_cache_dir=null",
        "global_pose_refine@global_pose_refine_2=none",
        "output.suppress_intermediate_renders=true",
        "output.suppress_intermediate_metrics=true",
        "output.save_output_mesh=true",
        f"output.save_output_ply={'true' if save_gaussian_ply else 'false'}",
        "output.save_compressed_ply=false",
        "output.save_poses=true",
        "output.save_renders=false",
        "output.save_metrics=false",
        "output.save_output_renders=false",
        "output.save_colmap=false",
        "output.save_world_assets=false",
        "output.save_final_state=false",
        "output.save_timing_plot=false",
        "output.save_tracks_2d=false",
        "output.save_tracks_3d=false",
        "output.save_viz_tracks_2d=false",
        "output.save_viz_tracks_3d=false",
        "output.save_synth_nvs=false",
        "output.save_viz_orbit=false",
        "output.save_viz_world_space=false",
        "output.save_viz_track_overlays=false",
    ]

    if not icp:
        overrides += [
            "appearance_init=perframe",
            "global_pose_refine@global_pose_refine_1=low_rgb",
        ]

    if low_vram:
        overrides.append("++finetuning.decoder_checkpoint_min_voxels=0")
    if seed is not None:
        overrides.append(f"processing.seed={int(seed)}")
    if stage1_inference_steps is not None:
        overrides.append(f"shape_init.inference_steps={int(stage1_inference_steps)}")
        overrides.append(f"pose_init.inference_steps={int(stage1_inference_steps)}")
    if appearance_steps is not None:
        overrides.append(f"appearance_init_2.inference_steps={int(appearance_steps)}")
    if finetune_iterations is not None:
        if int(finetune_iterations) <= 0:
            overrides.append("finetuning=none")
        else:
            overrides.append(f"finetuning.num_iterations={int(finetune_iterations)}")

    return overrides


def parse_genia_final_outputs(
    run_dir: str | Path,
    *,
    obj_idx: int = 1,
    image_size: tuple[int, int] | None = None,
) -> tuple[Path, Transform3d, CameraIntrinsics | None, Path | None]:
    """Parse GenIA's ``final/`` directory into mesh path, OpenCV Transform3d, K, and PLY."""
    final_dir = Path(run_dir) / "final"
    poses_path = final_dir / "poses.json"
    if not poses_path.is_file():
        raise FileNotFoundError(f"GenIA final poses.json not found at {poses_path}")

    with open(poses_path) as f:
        poses_data = json.load(f)

    objects = poses_data.get("objects", [])
    if not objects:
        raise RuntimeError(f"No reconstructed objects recorded in {poses_path}")

    obj_entry = next(
        (o for o in objects if int(o.get("obj_idx", -1)) == int(obj_idx)),
        objects[0],
    )
    resolved_obj_idx = int(obj_entry["obj_idx"])

    transforms = obj_entry.get("transforms", [])
    if not transforms:
        raise RuntimeError(f"No pose transforms for object {resolved_obj_idx} in {poses_path}")
    # View 0 is always the reference frame.
    ref_xform = next(
        (t for t in transforms if int(t.get("view", 0)) == 0 and int(t.get("frame", 0)) == 0),
        transforms[0],
    )

    cameras = poses_data.get("cameras", [])
    ref_cam = next(
        (c for c in cameras if int(c.get("view", 0)) == 0 and int(c.get("frame", 0)) == 0),
        cameras[0] if cameras else None,
    )
    c2w_ref = (
        np.asarray(ref_cam["c2w"], dtype=np.float64)
        if (ref_cam is not None and ref_cam.get("c2w") is not None)
        else None
    )

    transform = genia_pose_to_opencv_transform(
        rotation_wxyz=ref_xform["rotation"],
        translation=ref_xform["translation"],
        scale=ref_xform["scale"],
        c2w_ref=c2w_ref,
    )

    intrinsics: CameraIntrinsics | None = None
    if ref_cam is not None and ref_cam.get("K") is not None and image_size is not None:
        K = np.asarray(ref_cam["K"], dtype=np.float64)
        w, h = image_size
        intrinsics = CameraIntrinsics(
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            width=int(w),
            height=int(h),
        )

    mesh_rel = obj_entry.get("mesh") or f"meshes/{resolved_obj_idx:03d}.glb"
    mesh_file = final_dir / mesh_rel
    if not mesh_file.is_file():
        mesh_file = final_dir / "meshes" / f"{resolved_obj_idx:03d}.glb"
    if not mesh_file.is_file():
        raise FileNotFoundError(f"GenIA canonical mesh not found at {mesh_file}")

    ply_file: Path | None = None
    ply_rel = obj_entry.get("ply")
    if ply_rel:
        candidate = final_dir / ply_rel
        if candidate.is_file():
            ply_file = candidate

    return mesh_file, transform, intrinsics, ply_file


def _resolve_genia_root() -> Path | None:
    env_root = os.environ.get("GENIA_ROOT")
    if env_root:
        p = Path(env_root).expanduser().resolve()
        if p.is_dir():
            return p
    return None


def _run_genia_subprocess(
    overrides: list[str],
    *,
    weights_dir: str | Path,
    low_vram: bool = False,
) -> None:
    sam3d_ckpt_dir = resolve_sam3d_checkpoints_dir(weights_dir)
    weights_root = Path(weights_dir).expanduser().resolve()

    env = os.environ.copy()
    env["GENIA_SAM3D_WEIGHTS"] = str(sam3d_ckpt_dir)
    env.setdefault("HF_HOME", str(weights_root / "hf_home"))
    env.setdefault("TORCH_HOME", str(weights_root / "torch_home"))
    env.setdefault("LIDRA_SKIP_INIT", "1")
    env.setdefault("HYDRA_FULL_ERROR", "1")
    if low_vram:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    genia_root = _resolve_genia_root()
    if genia_root is not None:
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{genia_root}:{existing_pp}" if existing_pp else str(genia_root)

    cmd = [sys.executable, "-m", "genia.core", *overrides]
    print(f"[v2d_genia] running: {' '.join(cmd)}", flush=True)
    subprocess.run(
        cmd,
        check=True,
        env=env,
        cwd=str(genia_root) if genia_root is not None else None,
    )


def reconstruct_object(
    *,
    mesh_path: str,
    transform_path: str,
    intrinsics_path: str,
    weights_dir: str,
    views_manifest_path: str | None = None,
    image_path: str | None = None,
    mask_path: str | None = None,
    depth_path: str | None = None,
    depth_intrinsics_path: str | None = None,
    depth_mask_path: str | None = None,
    pointmap_path: str | None = None,
    pointmap_intrinsics_path: str | None = None,
    gaussian_ply_path: str | None = None,
    depth_backend: str = "auto",
    low_vram: bool | None = None,
    icp: bool = False,
    seed: int | None = None,
    stage1_inference_steps: int | None = None,
    appearance_steps: int | None = None,
    finetune_iterations: int | None = None,
    downscale_factor: int = 1,
    mask_depth_to_object: bool = True,
    keep_workdir: str | None = None,
) -> None:
    """Reconstruct a canonical 3D object asset using GenIA from 1 or N views."""
    intrinsics_in: CameraIntrinsics | None = None
    views: list[dict[str, Any]] = []

    if views_manifest_path is not None:
        manifest_file = Path(views_manifest_path).expanduser().resolve()
        with open(manifest_file) as f:
            manifest = json.load(f)
        base_dir = manifest_file.parent
        if manifest.get("intrinsics_path"):
            intrinsics_in = CameraIntrinsics.load(
                _resolve_manifest_path(manifest["intrinsics_path"], base_dir)
            )
        elif manifest.get("intrinsics"):
            intrinsics_in = CameraIntrinsics.from_dict(manifest["intrinsics"])
        for entry in manifest.get("views", []):
            views.append(
                {
                    "frame_index": entry.get("frame_index"),
                    "image_path": _resolve_manifest_path(entry["image_path"], base_dir),
                    "mask_path": _resolve_manifest_path(entry["mask_path"], base_dir),
                    "depth_path": _resolve_manifest_path(entry.get("depth_path"), base_dir),
                    "depth_mask_path": _resolve_manifest_path(entry.get("depth_mask_path"), base_dir),
                    "c2w": entry.get("c2w"),
                }
            )
    else:
        if image_path is None or mask_path is None:
            raise ValueError("Provide either views_manifest_path or (image_path, mask_path)")
        eff_depth_path = pointmap_path if pointmap_path is not None else depth_path
        eff_intr_path = (
            pointmap_intrinsics_path
            if (pointmap_path is not None and pointmap_intrinsics_path is not None)
            else depth_intrinsics_path
        )
        if eff_intr_path is not None:
            intrinsics_in = CameraIntrinsics.load(eff_intr_path)
        views.append(
            {
                "frame_index": 0,
                "image_path": os.path.abspath(image_path),
                "mask_path": os.path.abspath(mask_path),
                "depth_path": os.path.abspath(eff_depth_path) if eff_depth_path else None,
                "depth_mask_path": os.path.abspath(depth_mask_path) if depth_mask_path else None,
                "c2w": np.eye(4, dtype=np.float32).tolist(),
            }
        )

    if not views:
        raise ValueError("No views found for GenIA reconstruction")

    all_have_depth = all(v.get("depth_path") is not None for v in views)
    if depth_backend == "auto":
        if all_have_depth and intrinsics_in is not None:
            eff_depth_backend = "gt"
        elif len(views) == 1:
            eff_depth_backend = "moge"
        else:
            eff_depth_backend = "map_anything"
    else:
        eff_depth_backend = depth_backend

    use_gt_geometry = eff_depth_backend == "gt"
    eff_low_vram = detect_low_vram() if low_vram is None else bool(low_vram)

    if keep_workdir is not None:
        workdir_path = Path(keep_workdir).expanduser().resolve()
        workdir_path.mkdir(parents=True, exist_ok=True)
        cleanup_ctx = None
    else:
        cleanup_ctx = tempfile.TemporaryDirectory(prefix="v2d_genia_")
        workdir_path = Path(cleanup_ctx.name)

    try:
        staging_root = workdir_path / "staging"
        run_dir = workdir_path / "run"
        dataset_name, dataset_root, image_size = stage_genia_scene(
            views=views,
            staging_root=staging_root,
            scene_name="object",
            intrinsics=intrinsics_in,
            use_gt_geometry=use_gt_geometry,
            mask_depth_to_object=mask_depth_to_object,
        )
        overrides = build_genia_overrides(
            dataset_name=dataset_name,
            dataset_root=dataset_root,
            scene_name="object",
            output_dir=run_dir,
            num_views=len(views),
            depth_backend=eff_depth_backend,
            save_gaussian_ply=gaussian_ply_path is not None,
            low_vram=eff_low_vram,
            icp=icp,
            seed=seed,
            stage1_inference_steps=stage1_inference_steps,
            appearance_steps=appearance_steps,
            finetune_iterations=finetune_iterations,
            downscale_factor=downscale_factor,
        )
        _run_genia_subprocess(
            overrides=overrides,
            weights_dir=weights_dir,
            low_vram=eff_low_vram,
        )

        raw_mesh_path, transform, parsed_intrinsics, raw_ply_path = parse_genia_final_outputs(
            run_dir,
            obj_idx=1,
            image_size=image_size,
        )

        loaded_mesh = trimesh.load(str(raw_mesh_path))
        _export_mesh(loaded_mesh, mesh_path)
        # Preserve native PBR GLB alongside OBJ so metallic/roughness/normal maps are never lost.
        if Path(mesh_path).suffix.lower() != ".glb":
            sidecar_glb = Path(mesh_path).with_suffix(".glb")
            _export_mesh(loaded_mesh, sidecar_glb)

        Path(transform_path).parent.mkdir(parents=True, exist_ok=True)
        transform.save(transform_path)

        out_intrinsics = intrinsics_in or parsed_intrinsics
        if out_intrinsics is None:
            w, h = image_size
            f_est = float(max(w, h))
            out_intrinsics = CameraIntrinsics(
                fx=f_est, fy=f_est, cx=w / 2.0, cy=h / 2.0, width=w, height=h
            )
        Path(intrinsics_path).parent.mkdir(parents=True, exist_ok=True)
        out_intrinsics.save(intrinsics_path)

        if gaussian_ply_path is not None and raw_ply_path is not None:
            Path(gaussian_ply_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(raw_ply_path, gaussian_ply_path)
    finally:
        if cleanup_ctx is not None:
            cleanup_ctx.cleanup()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct a 3D object asset (mesh + optional 3DGS) using GenIA"
    )
    parser.add_argument("--views_manifest_path", type=str, default=None)
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--mask_path", type=str, default=None)
    parser.add_argument("--depth_path", type=str, default=None)
    parser.add_argument("--depth_intrinsics_path", type=str, default=None)
    parser.add_argument("--depth_mask_path", type=str, default=None)
    parser.add_argument("--pointmap_path", type=str, default=None)
    parser.add_argument("--pointmap_intrinsics_path", type=str, default=None)
    parser.add_argument("--mesh_path", type=str, required=True)
    parser.add_argument("--transform_path", type=str, required=True)
    parser.add_argument("--intrinsics_path", type=str, required=True)
    parser.add_argument("--gaussian_ply_path", type=str, default=None)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument(
        "--depth_backend",
        choices=("auto", *VALID_DEPTH_BACKENDS),
        default="auto",
    )
    parser.add_argument("--low_vram", action="store_true", default=False)
    parser.add_argument("--no_low_vram", action="store_true", default=False)
    parser.add_argument("--icp", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage1_inference_steps", type=int, default=None)
    parser.add_argument("--appearance_steps", type=int, default=None)
    parser.add_argument("--finetune_iterations", type=int, default=None)
    parser.add_argument("--downscale_factor", type=int, default=1)
    parser.add_argument("--no_mask_depth_to_object", action="store_true", default=False)
    parser.add_argument("--keep_workdir", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    low_vram_val: bool | None = None
    if args.low_vram:
        low_vram_val = True
    elif args.no_low_vram:
        low_vram_val = False
    reconstruct_object(
        mesh_path=args.mesh_path,
        transform_path=args.transform_path,
        intrinsics_path=args.intrinsics_path,
        weights_dir=args.weights_dir,
        views_manifest_path=args.views_manifest_path,
        image_path=args.image_path,
        mask_path=args.mask_path,
        depth_path=args.depth_path,
        depth_intrinsics_path=args.depth_intrinsics_path,
        depth_mask_path=args.depth_mask_path,
        pointmap_path=args.pointmap_path,
        pointmap_intrinsics_path=args.pointmap_intrinsics_path,
        gaussian_ply_path=args.gaussian_ply_path,
        depth_backend=args.depth_backend,
        low_vram=low_vram_val,
        icp=args.icp,
        seed=args.seed,
        stage1_inference_steps=args.stage1_inference_steps,
        appearance_steps=args.appearance_steps,
        finetune_iterations=args.finetune_iterations,
        downscale_factor=args.downscale_factor,
        mask_depth_to_object=not args.no_mask_depth_to_object,
        keep_workdir=args.keep_workdir,
    )
