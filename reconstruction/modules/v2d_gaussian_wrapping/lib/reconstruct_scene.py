# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gaussian Wrapping static scene reconstruction runner.

Wraps ``diego1401/GaussianWrapping`` ("From Blobs to Spokes: High-Fidelity Surface
Reconstruction via Oriented Gaussians", ECCV 2026):
  1. Builds a metric COLMAP binary dataset from V2D frames, intrinsics, SLAM/refined
     camera poses, Depth Pro 2-L static depth, and SAM 3.1 dynamic foreground masks.
  2. Runs ``gaussian_wrapping/train.py`` (``ours`` median-depth or ``radegs`` rasterizer).
  3. Runs ``gaussian_wrapping/pivot_based_mesh_extraction.py`` to extract a watertight
     oriented-Gaussian surface mesh.
  4. Optionally runs ``gaussian_wrapping/primal_adaptive_meshing_extraction.py`` (PAM).
  5. Optionally runs ``gaussian_wrapping/texture_mesh.py`` for vertex-color refinement.
  6. Exports canonical ``scene_mesh.ply``, optional ``scene_mesh.obj``, optional
     ``scene_gaussians.ply``, optional decimated ``scene_collision_mesh.obj``, and
     ``scene_manifest.json``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import trimesh

from v2d.gaussian_wrapping.lib.apply_static_mask_patch import is_patched
from v2d.gaussian_wrapping.lib.colmap_dataset import build_colmap_dataset

DEFAULT_GAUSSIAN_WRAPPING_ROOT = "/opt/gaussian_wrapping"


@dataclass(frozen=True)
class SceneReconstructionResult:
    """Typed output contract for static scene reconstruction."""

    output_dir: str
    scene_mesh_path: str
    scene_obj_path: str | None
    scene_gaussians_path: str | None
    collision_mesh_path: str | None
    manifest_path: str
    num_vertices: int
    num_faces: int
    collision_faces: int | None
    rasterizer: str
    iterations: int


def resolve_gaussian_wrapping_root(explicit_root: str | None = None) -> Path:
    """Locate the cloned ``diego1401/GaussianWrapping`` checkout."""
    candidates = [
        explicit_root,
        os.environ.get("GAUSSIAN_WRAPPING_ROOT"),
        DEFAULT_GAUSSIAN_WRAPPING_ROOT,
    ]
    for raw in candidates:
        if not raw:
            continue
        root = Path(raw).expanduser().resolve()
        if (root / "gaussian_wrapping" / "train.py").is_file():
            return root
    raise FileNotFoundError(
        "Could not locate GaussianWrapping repository (expected gaussian_wrapping/train.py). "
        "Set GAUSSIAN_WRAPPING_ROOT or pass --gaussian_wrapping_root."
    )


def _scaled_iteration_schedule(
    iterations: int,
    rasterizer: str,
) -> dict[str, int]:
    """Scale Gaussian Wrapping's 30k-iter schedule proportionally when ``iterations != 30000``."""
    iters = max(500, int(iterations))
    if iters == 30000:
        return {
            "iterations": 30000,
            "densify_until_iter": 15000,
            "regularization_from_iter": 15000 if rasterizer == "radegs" else 7000,
            "position_lr_max_steps": 30000,
        }
    scale = iters / 30000.0
    densify_until = max(200, int(round(15000 * scale)))
    reg_base = 15000 if rasterizer == "radegs" else 7000
    reg_from = max(100, min(iters - 1, int(round(reg_base * scale))))
    return {
        "iterations": iters,
        "densify_until_iter": densify_until,
        "regularization_from_iter": reg_from,
        "position_lr_max_steps": iters,
    }


def build_train_command(
    gw_root: Path,
    *,
    colmap_dir: Path,
    model_dir: Path,
    rasterizer: str,
    iterations: int,
    resolution: int,
    max_gaussians: int,
    exposure_compensation: bool,
    white_background: bool,
    data_device: str,
    static_masks_dir: Path | None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the ``gaussian_wrapping/train.py`` CLI command."""
    if rasterizer not in {"ours", "radegs"}:
        raise ValueError(f"Unsupported rasterizer {rasterizer!r}; expected 'ours' or 'radegs'")

    train_script = gw_root / "gaussian_wrapping" / "train.py"
    sched = _scaled_iteration_schedule(iterations, rasterizer)
    cmd = [
        python_exe,
        str(train_script),
        "-s",
        str(colmap_dir),
        "-m",
        str(model_dir),
        "--rasterizer",
        rasterizer,
        "--iterations",
        str(sched["iterations"]),
        "--densify_until_iter",
        str(sched["densify_until_iter"]),
        "--regularization_from_iter",
        str(sched["regularization_from_iter"]),
        "--position_lr_max_steps",
        str(sched["position_lr_max_steps"]),
        "--data_device",
        data_device,
        "--N_max_gaussians",
        str(int(max_gaussians)),
        "--port",
        "-1",
    ]
    if resolution > 0:
        cmd.extend(["-r", str(int(resolution))])
    if white_background:
        cmd.append("--white_background")

    if rasterizer == "ours":
        cmd.extend(
            [
                "--feature_dc_lr",
                "0.0013",
                "--feature_rest_lr",
                "0.00011",
            ]
        )
        if exposure_compensation:
            cmd.append("--exposure_compensation")
        else:
            cmd.append("--no-exposure_compensation")
    else:
        cmd.extend(
            [
                "--multiview_config",
                "fast_late",
                "--multiview_factor",
                "0.05",
                "--use_max_size_threshold",
            ]
        )
        if not exposure_compensation:
            cmd.append("--no-exposure_compensation")

    if static_masks_dir is not None:
        if not static_masks_dir.is_dir():
            raise FileNotFoundError(static_masks_dir)
        if not is_patched(train_script):
            raise RuntimeError(
                "GW needs the current static mask patch. Run python -m "
                f"v2d.gaussian_wrapping.lib.apply_static_mask_patch --root {gw_root}"
            )
        cmd.extend(["--static_masks_dir", str(static_masks_dir)])

    return cmd


def expected_extracted_mesh_name(
    *,
    rasterizer: str,
    isosurface_value: float,
    postprocess: bool,
) -> str:
    """Return the exact PLY filename written by ``pivot_based_mesh_extraction.py``."""
    if rasterizer == "ours":
        iso_suffix = f"_iso_{isosurface_value}" if isosurface_value != 0.0 else ""
        name = f"mesh_ours_2pivots{iso_suffix}.ply"
    elif rasterizer == "radegs":
        transmittance_threshold = 0.5 + float(isosurface_value)
        iso_suffix = (
            f"_transmittance_threshold_{transmittance_threshold}"
            if transmittance_threshold != 0.5
            else ""
        )
        name = f"mesh_exact_computation_2pivots{iso_suffix}_searched.ply"
    else:
        raise ValueError(f"Unsupported rasterizer {rasterizer!r}")
    if postprocess:
        name = name.replace(".ply", "_post.ply")
    return name


def build_extract_command(
    gw_root: Path,
    *,
    colmap_dir: Path,
    model_dir: Path,
    rasterizer: str,
    iterations: int,
    resolution: int,
    isosurface_value: float,
    postprocess: bool,
    data_device: str,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the ``gaussian_wrapping/pivot_based_mesh_extraction.py`` CLI command."""
    extract_script = gw_root / "gaussian_wrapping" / "pivot_based_mesh_extraction.py"
    cmd = [
        python_exe,
        str(extract_script),
        "-s",
        str(colmap_dir),
        "-m",
        str(model_dir),
        "--rasterizer",
        rasterizer,
        "--dtype",
        "int32",
        "--isosurface_value",
        str(float(isosurface_value)),
        "--n_binary_steps",
        "10",
        "--iteration",
        str(int(iterations)),
        "--use_valid_mask",
        "--data_device",
        data_device,
    ]
    if resolution > 0:
        cmd.extend(["-r", str(int(resolution))])
    if postprocess:
        cmd.append("--postprocess")
    if rasterizer == "ours":
        cmd.extend(["--sdf_mode", "ours", "--filter_large_edges"])
    else:
        cmd.extend(
            [
                "--sdf_mode",
                "exact_computation",
                "--std_factor",
                "3.33",
                "--use_searched_pivots",
                "--search_iter",
                "5",
                "--search_step_size",
                "0.33",
            ]
        )
    return cmd


def build_pam_command(
    gw_root: Path,
    *,
    colmap_dir: Path,
    model_dir: Path,
    input_mesh: Path,
    output_mesh: Path,
    iterations: int,
    resolution: int,
    pam_max_points: int,
    pam_bounding_box_scaling: float,
    pam_bounding_box_file: Path | None,
    postprocess: bool,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the optional ``primal_adaptive_meshing_extraction.py`` CLI command."""
    pam_script = gw_root / "gaussian_wrapping" / "primal_adaptive_meshing_extraction.py"
    cmd = [
        python_exe,
        str(pam_script),
        "-s",
        str(colmap_dir),
        "-m",
        str(model_dir),
        "--iteration",
        str(int(iterations)),
        "--input_mesh",
        str(input_mesh),
        "--output_mesh",
        str(output_mesh),
        "--max_points",
        str(int(pam_max_points)),
        "--bounding_box_scaling",
        str(float(pam_bounding_box_scaling)),
    ]
    if resolution > 0:
        cmd.extend(["-r", str(int(resolution))])
    if pam_bounding_box_file is not None:
        cmd.extend(
            [
                "--bounding_box_method",
                "blender",
                "--bounding_box_file",
                str(pam_bounding_box_file),
            ]
        )
    else:
        cmd.extend(["--bounding_box_method", "scene"])
    if postprocess:
        cmd.append("--post_process")
    return cmd


def build_texture_command(
    gw_root: Path,
    *,
    colmap_dir: Path,
    model_dir: Path,
    mesh_path: Path,
    rasterizer: str,
    iterations: int,
    resolution: int,
    texture_iterations: int,
    static_masks_dir: Path | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the ``gaussian_wrapping/texture_mesh.py`` CLI command."""
    texture_script = gw_root / "gaussian_wrapping" / "texture_mesh.py"
    cmd = [
        python_exe,
        str(texture_script),
        "-s",
        str(colmap_dir),
        "-m",
        str(model_dir),
        "--rasterizer",
        rasterizer,
        "--iteration",
        str(int(iterations)),
        "--mesh",
        str(mesh_path),
        "--n_iter",
        str(int(texture_iterations)),
    ]
    if resolution > 0:
        cmd.extend(["-r", str(int(resolution))])
    if static_masks_dir is not None:
        cmd.extend(["--static_masks_dir", str(static_masks_dir)])
    return cmd


def _resolve_extracted_mesh(
    model_dir: Path,
    *,
    rasterizer: str,
    isosurface_value: float,
    postprocess: bool,
) -> Path:
    expected = model_dir / expected_extracted_mesh_name(
        rasterizer=rasterizer,
        isosurface_value=isosurface_value,
        postprocess=postprocess,
    )
    if expected.is_file():
        return expected
    # Fallback: pick newest mesh_*.ply in model_dir (excluding texture_refined).
    candidates = sorted(
        (
            p
            for p in model_dir.glob("mesh_*.ply")
            if "_texture_refined" not in p.name
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Expected extracted mesh {expected} (or mesh_*.ply) was not produced in {model_dir}"
    )


def _resolve_textured_mesh(model_dir: Path, input_mesh: Path, texture_iterations: int) -> Path:
    stem = input_mesh.stem
    ext = input_mesh.suffix
    expected = model_dir / f"{stem}_texture_refined_{max(0, int(texture_iterations) - 1)}{ext}"
    if expected.is_file():
        return expected
    candidates = sorted(
        model_dir.glob(f"{stem}_texture_refined_*{ext}"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Expected texture-refined mesh {expected} was not produced in {model_dir}"
    )


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = list(loaded.geometry.values())
        if not meshes:
            raise ValueError(f"Mesh scene at {path} contains no geometry")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Loaded geometry at {path} is not a triangle mesh: {type(loaded)}")
    return loaded


def _filter_floating_collision_components(
    mesh: trimesh.Trimesh,
    min_component_ratio: float = 0.01,
) -> trimesh.Trimesh:
    """Drop tiny disconnected floater debris before exporting a static collision mesh."""
    if len(mesh.faces) < 64:
        return mesh
    try:
        parts = mesh.split(only_watertight=False)
        if len(parts) <= 1:
            return mesh
        max_faces = max(len(p.faces) for p in parts)
        min_faces = max(12, int(max_faces * float(min_component_ratio)))
        kept = [p for p in parts if len(p.faces) >= min_faces]
        if kept and len(kept) < len(parts):
            return trimesh.util.concatenate(kept)
    except Exception:
        pass
    return mesh


def _decimate_mesh_for_collision(
    mesh: trimesh.Trimesh,
    target_faces: int,
) -> trimesh.Trimesh:
    """Produce a lightweight static collision mesh via component filtering + quadric decimation."""
    cleaned = _filter_floating_collision_components(mesh)
    n_faces = int(len(cleaned.faces))
    if target_faces <= 0 or n_faces <= target_faces:
        return cleaned.copy()

    # Prefer Open3D quadric decimation (always installed alongside Gaussian Wrapping),
    # with fallback to trimesh fast-simplification / vertex clustering.
    try:
        import open3d as o3d  # noqa: PLC0415

        o3d_mesh = o3d.geometry.TriangleMesh()
        o3d_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(cleaned.vertices, dtype=np.float64))
        o3d_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(cleaned.faces, dtype=np.int32))
        simplified = o3d_mesh.simplify_quadric_decimation(int(target_faces))
        simplified.remove_degenerate_triangles()
        simplified.remove_unreferenced_vertices()
        return trimesh.Trimesh(
            vertices=np.asarray(simplified.vertices, dtype=np.float32),
            faces=np.asarray(simplified.triangles, dtype=np.int32),
            process=False,
        )
    except Exception:
        pass

    try:
        simplified_tm = cleaned.simplify_quadric_decimation(face_count=int(target_faces))
        if len(simplified_tm.faces) > 0:
            return simplified_tm
    except Exception:
        pass

    return cleaned.copy()


def _export_mesh_as_obj(mesh: trimesh.Trimesh, obj_path: Path) -> None:
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(obj_path))


def _run_subprocess(cmd: list[str], cwd: Path) -> None:
    print(f"[v2d_gaussian_wrapping] $ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    gw_dir = str(cwd)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{gw_dir}:{existing_pp}" if existing_pp else gw_dir
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _training_key(dataset: Path, masks: Path | None, settings: list) -> str:
    """Exclude stale training checkpoints, including those from the uncentred pipeline."""
    digest = hashlib.sha256(json.dumps(["gw-static-v2", settings]).encode())
    for directory in (dataset / "sparse" / "0", dataset / "images", masks):
        if directory is None:
            continue
        for source in sorted(directory.glob("*")):
            if not source.is_file() or (source.name == "points3D.ply" and source.with_suffix(".bin").exists()):
                continue
            digest.update(source.name.encode())
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()[:20]


def reconstruct_static_scene(
    output_dir: str,
    *,
    frames_dir: str | None = None,
    intrinsics_path: str | None = None,
    camera_poses_dir: str | None = None,
    camera_pose_convention: str = "camera_to_world",
    depth_dir: str | None = None,
    masks_dir: str | None = None,
    dynamic_track_ids: Sequence[int | str] | str | None = "all",
    colmap_dir: str | None = None,
    scene_mesh_path: str | None = None,
    scene_obj_path: str | None = None,
    scene_gaussians_path: str | None = None,
    collision_mesh_path: str | None = None,
    rasterizer: str = "ours",
    iterations: int = 30000,
    resolution: int = -1,
    max_gaussians: int = 6000000,
    isosurface_value: float = 0.0,
    postprocess: bool = True,
    refine_texture: bool = True,
    texture_iterations: int = 1000,
    use_pam: bool = False,
    pam_max_points: int = 1000000,
    pam_bounding_box_scaling: float = 1.0,
    pam_bounding_box_file: str | None = None,
    frame_stride: int = 1,
    max_frames: int = 200,
    depth_stride: int = 5,
    voxel_size: float = 0.01,
    max_init_points: int = 200000,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    mask_dilation_px: int = 15,
    use_static_masks: bool = True,
    exposure_compensation: bool = True,
    target_collision_faces: int = 50000,
    white_background: bool = False,
    data_device: str = "cpu",
    difix_enhance: bool = False,
    difix_model_id: str = "nvidia/difix_ref",
    difix_num_views: int = 12,
    gaussian_wrapping_root: str | None = None,
    keep_workdir: bool = True,
) -> SceneReconstructionResult:
    """Run end-to-end Gaussian Wrapping static scene reconstruction."""
    t0 = time.monotonic()
    gw_root = resolve_gaussian_wrapping_root(gaussian_wrapping_root)
    gw_pkg_dir = gw_root / "gaussian_wrapping"

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    static_masks_dir: Path | None = None
    colmap_summary = None
    if colmap_dir is not None:
        active_colmap_dir = Path(colmap_dir).resolve()
        if not active_colmap_dir.is_dir():
            raise FileNotFoundError(f"COLMAP directory not found: {active_colmap_dir}")
        candidate_masks = active_colmap_dir / "static_masks"
        if use_static_masks and candidate_masks.is_dir():
            static_masks_dir = candidate_masks
    else:
        if not frames_dir or not intrinsics_path or not camera_poses_dir:
            raise ValueError(
                "Either colmap_dir OR all of (frames_dir, intrinsics_path, camera_poses_dir) "
                "must be provided."
            )
        active_colmap_dir = out_root / "colmap_dataset"
        colmap_summary = build_colmap_dataset(
            frames_dir=frames_dir,
            intrinsics_path=intrinsics_path,
            camera_poses_dir=camera_poses_dir,
            colmap_dir=str(active_colmap_dir),
            camera_pose_convention=camera_pose_convention,
            depth_dir=depth_dir,
            masks_dir=masks_dir if use_static_masks else None,
            dynamic_track_ids=dynamic_track_ids,
            frame_stride=frame_stride,
            max_frames=max_frames,
            depth_stride=depth_stride,
            voxel_size=voxel_size,
            max_init_points=max_init_points,
            min_depth=min_depth,
            max_depth=max_depth,
            mask_dilation_px=mask_dilation_px,
            write_static_masks=use_static_masks,
            center_for_gw=True,
            fuse_depth=True,
        )
        if colmap_summary.static_masks_dir:
            static_masks_dir = Path(colmap_summary.static_masks_dir)

    if use_pam and rasterizer != "ours":
        raise ValueError(
            "Primal Adaptive Meshing (--use_pam) requires --rasterizer ours in Gaussian Wrapping."
        )

    # Step 1: Train oriented Gaussians (resume cleanly if target checkpoint exists).
    training_key = _training_key(
        active_colmap_dir, static_masks_dir,
        [rasterizer, iterations, resolution, max_gaussians, exposure_compensation, white_background],
    )
    model_dir = out_root / "gw_model" / training_key
    model_dir.mkdir(parents=True, exist_ok=True)
    t_train_start = time.monotonic()
    trained_gaussians = model_dir / "point_cloud" / f"iteration_{int(iterations)}" / "point_cloud.ply"
    if trained_gaussians.is_file() and trained_gaussians.stat().st_size > 0:
        print(f"[v2d_gaussian_wrapping] Reusing existing checkpoint: {trained_gaussians}", flush=True)
    else:
        train_cmd = build_train_command(
            gw_root,
            colmap_dir=active_colmap_dir,
            model_dir=model_dir,
            rasterizer=rasterizer,
            iterations=iterations,
            resolution=resolution,
            max_gaussians=max_gaussians,
            exposure_compensation=exposure_compensation,
            white_background=white_background,
            data_device=data_device,
            static_masks_dir=static_masks_dir,
        )
        _run_subprocess(train_cmd, cwd=gw_pkg_dir)
    t_train = time.monotonic() - t_train_start

    # Step 2: Pivot-based marching tetrahedra mesh extraction.
    t_extract_start = time.monotonic()
    extract_cmd = build_extract_command(
        gw_root,
        colmap_dir=active_colmap_dir,
        model_dir=model_dir,
        rasterizer=rasterizer,
        iterations=iterations,
        resolution=resolution,
        isosurface_value=isosurface_value,
        postprocess=postprocess,
        data_device=data_device,
    )
    _run_subprocess(extract_cmd, cwd=gw_pkg_dir)
    active_mesh_path = _resolve_extracted_mesh(
        model_dir,
        rasterizer=rasterizer,
        isosurface_value=isosurface_value,
        postprocess=postprocess,
    )
    t_extract = time.monotonic() - t_extract_start

    # Step 2.5 (optional): Primal Adaptive Meshing (PAM) refinement.
    t_pam = 0.0
    if use_pam:
        t_pam_start = time.monotonic()
        pam_out_mesh = model_dir / f"{active_mesh_path.stem}_pam.ply"
        pam_cmd = build_pam_command(
            gw_root,
            colmap_dir=active_colmap_dir,
            model_dir=model_dir,
            input_mesh=active_mesh_path,
            output_mesh=pam_out_mesh,
            iterations=iterations,
            resolution=resolution,
            pam_max_points=pam_max_points,
            pam_bounding_box_scaling=pam_bounding_box_scaling,
            pam_bounding_box_file=(
                Path(pam_bounding_box_file).resolve() if pam_bounding_box_file else None
            ),
            postprocess=postprocess,
        )
        _run_subprocess(pam_cmd, cwd=gw_pkg_dir)
        if not pam_out_mesh.is_file():
            raise FileNotFoundError(f"PAM output mesh was not created: {pam_out_mesh}")
        active_mesh_path = pam_out_mesh
        t_pam = time.monotonic() - t_pam_start

    # Step 3 (optional): Texture / vertex-color refinement (with static masks so
    # dynamic hands/objects are never baked back onto the static scene mesh).
    t_texture = 0.0
    if refine_texture and texture_iterations > 0:
        t_tex_start = time.monotonic()
        tex_cmd = build_texture_command(
            gw_root,
            colmap_dir=active_colmap_dir,
            model_dir=model_dir,
            mesh_path=active_mesh_path,
            rasterizer=rasterizer,
            iterations=iterations,
            resolution=resolution,
            texture_iterations=texture_iterations,
            static_masks_dir=static_masks_dir,
        )
        _run_subprocess(tex_cmd, cwd=gw_pkg_dir)
        active_mesh_path = _resolve_textured_mesh(model_dir, active_mesh_path, texture_iterations)
        t_texture = time.monotonic() - t_tex_start

    # Step 4: Export canonical V2D static scene artifacts.
    final_ply_path = Path(scene_mesh_path).resolve() if scene_mesh_path else (out_root / "scene_mesh.ply")
    final_ply_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = _load_trimesh(active_mesh_path)
    if final_ply_path.suffix.lower() == ".ply":
        if active_mesh_path.resolve() != final_ply_path:
            shutil.copy2(active_mesh_path, final_ply_path)
    else:
        mesh.export(str(final_ply_path))

    final_obj_path: Path | None = None
    if scene_obj_path is not None:
        final_obj_path = Path(scene_obj_path).resolve()
        _export_mesh_as_obj(mesh, final_obj_path)

    trained_gaussians = model_dir / "point_cloud" / f"iteration_{int(iterations)}" / "point_cloud.ply"
    final_gaussians_path: Path | None = None
    if scene_gaussians_path is not None and trained_gaussians.is_file():
        final_gaussians_path = Path(scene_gaussians_path).resolve()
        final_gaussians_path.parent.mkdir(parents=True, exist_ok=True)
        if trained_gaussians.resolve() != final_gaussians_path:
            shutil.copy2(trained_gaussians, final_gaussians_path)

    final_collision_path: Path | None = None
    collision_faces: int | None = None
    if collision_mesh_path is not None:
        final_collision_path = Path(collision_mesh_path).resolve()
        final_collision_path.parent.mkdir(parents=True, exist_ok=True)
        coll_mesh = _decimate_mesh_for_collision(mesh, target_collision_faces)
        coll_mesh.export(str(final_collision_path))
        collision_faces = int(len(coll_mesh.faces))

    bounds = (
        mesh.bounds.tolist()
        if len(mesh.vertices) > 0
        else [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    if difix_enhance and colmap_summary is not None:
        from v2d.gaussian_wrapping.lib.difix_refiner import (  # noqa: PLC0415
            generate_novel_view_cameras,
        )
        # Emit planned novel-view cameras for Difix3D+ single-step diffusion distillation.
        difix_dir = out_root / "difix_novel_views"
        difix_dir.mkdir(parents=True, exist_ok=True)
        if camera_poses_dir and os.path.isdir(camera_poses_dir):
            from v2d.gaussian_wrapping.lib.colmap_dataset import (  # noqa: PLC0415
                _index_files_by_frame,
                _load_pose_c2w,
            )
            pose_map = {
                idx: _load_pose_c2w(p, camera_pose_convention)
                for idx, p in _index_files_by_frame(camera_poses_dir, (".json",)).items()
            }
            novel_views = generate_novel_view_cameras(pose_map, num_views=int(difix_num_views))
            (difix_dir / "novel_cameras.json").write_text(
                json.dumps(
                    {
                        "model_id": difix_model_id,
                        "num_views": len(novel_views),
                        "views": [
                            {
                                "view_index": v.view_index,
                                "ref_frame_index": v.ref_frame_index,
                                "c2w": v.c2w.tolist(),
                                "offset_m": list(v.offset_m),
                                "yaw_deg": v.yaw_deg,
                                "pitch_deg": v.pitch_deg,
                            }
                            for v in novel_views
                        ],
                    },
                    indent=2,
                )
            )

    manifest_path = out_root / "scene_manifest.json"
    manifest = {
        "method": "gaussian_wrapping",
        "training_key": training_key,
        "model_dir": str(model_dir),
        "upstream_repo": "https://github.com/diego1401/GaussianWrapping",
        "rasterizer": rasterizer,
        "iterations": int(iterations),
        "resolution": int(resolution),
        "isosurface_value": float(isosurface_value),
        "postprocess": bool(postprocess),
        "use_pam": bool(use_pam),
        "refine_texture": bool(refine_texture and texture_iterations > 0),
        "texture_iterations": int(texture_iterations),
        "static_masks_used": bool(
            static_masks_dir is not None and is_patched(gw_pkg_dir / "train.py")
        ),
        "scene_mesh_path": str(final_ply_path),
        "scene_obj_path": str(final_obj_path) if final_obj_path is not None else None,
        "scene_gaussians_path": (
            str(final_gaussians_path) if final_gaussians_path is not None else None
        ),
        "collision_mesh_path": (
            str(final_collision_path) if final_collision_path is not None else None
        ),
        "num_vertices": int(len(mesh.vertices)),
        "num_faces": int(len(mesh.faces)),
        "collision_faces": collision_faces,
        "bounds_world": bounds,
        "colmap_summary": (
            {
                "num_cameras": colmap_summary.num_cameras,
                "num_images": colmap_summary.num_images,
                "num_points3d": colmap_summary.num_points3d,
                "point_source": colmap_summary.point_source,
                "dynamic_track_ids": list(colmap_summary.dynamic_track_ids),
            }
            if colmap_summary is not None
            else None
        ),
        "timings_sec": {
            "train": round(t_train, 2),
            "extract": round(t_extract, 2),
            "pam": round(t_pam, 2),
            "texture": round(t_texture, 2),
            "total": round(time.monotonic() - t0, 2),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    if not keep_workdir:
        if colmap_dir is None and active_colmap_dir.is_dir():
            shutil.rmtree(active_colmap_dir, ignore_errors=True)
        shutil.rmtree(model_dir, ignore_errors=True)

    return SceneReconstructionResult(
        output_dir=str(out_root),
        scene_mesh_path=str(final_ply_path),
        scene_obj_path=str(final_obj_path) if final_obj_path is not None else None,
        scene_gaussians_path=(
            str(final_gaussians_path) if final_gaussians_path is not None else None
        ),
        collision_mesh_path=(
            str(final_collision_path) if final_collision_path is not None else None
        ),
        manifest_path=str(manifest_path),
        num_vertices=int(len(mesh.vertices)),
        num_faces=int(len(mesh.faces)),
        collision_faces=collision_faces,
        rasterizer=rasterizer,
        iterations=int(iterations),
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--frames_dir", type=str, default=None)
    p.add_argument("--intrinsics_path", type=str, default=None)
    p.add_argument("--camera_poses_dir", type=str, default=None)
    p.add_argument(
        "--camera_pose_convention",
        type=str,
        default="camera_to_world",
        choices=("camera_to_world", "world_to_camera"),
    )
    p.add_argument("--depth_dir", type=str, default=None)
    p.add_argument("--masks_dir", type=str, default=None)
    p.add_argument("--dynamic_track_ids", type=str, default="all")
    p.add_argument("--colmap_dir", type=str, default=None)
    p.add_argument("--scene_mesh_path", type=str, default=None)
    p.add_argument("--scene_obj_path", type=str, default=None)
    p.add_argument("--scene_gaussians_path", type=str, default=None)
    p.add_argument("--collision_mesh_path", type=str, default=None)
    p.add_argument("--rasterizer", type=str, default="ours", choices=("ours", "radegs"))
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--resolution", type=int, default=-1)
    p.add_argument("--max_gaussians", type=int, default=6000000)
    p.add_argument("--isosurface_value", type=float, default=0.0)
    p.add_argument("--no_postprocess", action="store_true", default=False)
    p.add_argument("--no_refine_texture", action="store_true", default=False)
    p.add_argument("--texture_iterations", type=int, default=1000)
    p.add_argument("--use_pam", action="store_true", default=False)
    p.add_argument("--pam_max_points", type=int, default=1000000)
    p.add_argument("--pam_bounding_box_scaling", type=float, default=1.0)
    p.add_argument("--pam_bounding_box_file", type=str, default=None)
    p.add_argument("--frame_stride", type=int, default=1)
    p.add_argument("--max_frames", type=int, default=200)
    p.add_argument("--depth_stride", type=int, default=5)
    p.add_argument("--voxel_size", type=float, default=0.01)
    p.add_argument("--max_init_points", type=int, default=200000)
    p.add_argument("--min_depth", type=float, default=0.1)
    p.add_argument("--max_depth", type=float, default=10.0)
    p.add_argument("--mask_dilation_px", type=int, default=15)
    p.add_argument("--no_static_masks", action="store_true", default=False)
    p.add_argument("--no_exposure_compensation", action="store_true", default=False)
    p.add_argument("--target_collision_faces", type=int, default=50000)
    p.add_argument("--white_background", action="store_true", default=False)
    p.add_argument("--data_device", type=str, default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--difix_enhance", action="store_true", default=False)
    p.add_argument("--difix_model_id", type=str, default="nvidia/difix_ref")
    p.add_argument("--difix_num_views", type=int, default=12)
    p.add_argument("--gaussian_wrapping_root", type=str, default=None)
    p.add_argument("--no_keep_workdir", action="store_true", default=False)
    return p


def main() -> None:
    args = _build_parser().parse_args()
    res = reconstruct_static_scene(
        output_dir=args.output_dir,
        frames_dir=args.frames_dir,
        intrinsics_path=args.intrinsics_path,
        camera_poses_dir=args.camera_poses_dir,
        camera_pose_convention=args.camera_pose_convention,
        depth_dir=args.depth_dir,
        masks_dir=args.masks_dir,
        dynamic_track_ids=args.dynamic_track_ids,
        colmap_dir=args.colmap_dir,
        scene_mesh_path=args.scene_mesh_path,
        scene_obj_path=args.scene_obj_path,
        scene_gaussians_path=args.scene_gaussians_path,
        collision_mesh_path=args.collision_mesh_path,
        rasterizer=args.rasterizer,
        iterations=args.iterations,
        resolution=args.resolution,
        max_gaussians=args.max_gaussians,
        isosurface_value=args.isosurface_value,
        postprocess=not args.no_postprocess,
        refine_texture=not args.no_refine_texture,
        texture_iterations=args.texture_iterations,
        use_pam=args.use_pam,
        pam_max_points=args.pam_max_points,
        pam_bounding_box_scaling=args.pam_bounding_box_scaling,
        pam_bounding_box_file=args.pam_bounding_box_file,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
        depth_stride=args.depth_stride,
        voxel_size=args.voxel_size,
        max_init_points=args.max_init_points,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        mask_dilation_px=args.mask_dilation_px,
        use_static_masks=not args.no_static_masks,
        exposure_compensation=not args.no_exposure_compensation,
        target_collision_faces=args.target_collision_faces,
        white_background=args.white_background,
        data_device=args.data_device,
        difix_enhance=args.difix_enhance,
        difix_model_id=args.difix_model_id,
        difix_num_views=args.difix_num_views,
        gaussian_wrapping_root=args.gaussian_wrapping_root,
        keep_workdir=not args.no_keep_workdir,
    )
    print(
        f"[v2d_gaussian_wrapping] Done: {res.scene_mesh_path} "
        f"(verts={res.num_vertices}, faces={res.num_faces})"
    )


if __name__ == "__main__":
    main()
