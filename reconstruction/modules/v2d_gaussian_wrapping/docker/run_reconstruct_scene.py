# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host wrapper to invoke Gaussian Wrapping static scene reconstruction."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from v2d.docker.container import run_in_container
from v2d.gaussian_wrapping.docker._config import IMAGE_NAME, MODULES_DIR


def _format_dynamic_track_ids(
    dynamic_track_ids: Sequence[int | str] | str | None,
) -> str | None:
    if dynamic_track_ids is None:
        return None
    if isinstance(dynamic_track_ids, str):
        return dynamic_track_ids
    return ",".join(str(item) for item in dynamic_track_ids)


def run_reconstruct_scene(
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
    dev: bool = False,
) -> None:
    """Run Gaussian Wrapping static scene reconstruction in container or uv env."""
    inputs: dict[str, str] = {}
    if colmap_dir is not None:
        inputs["colmap_dir"] = colmap_dir
    if frames_dir is not None:
        inputs["frames_dir"] = frames_dir
    if intrinsics_path is not None:
        inputs["intrinsics_path"] = intrinsics_path
    if camera_poses_dir is not None:
        inputs["camera_poses_dir"] = camera_poses_dir
    if depth_dir is not None:
        inputs["depth_dir"] = depth_dir
    if masks_dir is not None:
        inputs["masks_dir"] = masks_dir
    if pam_bounding_box_file is not None:
        inputs["pam_bounding_box_file"] = pam_bounding_box_file

    outputs: dict[str, str] = {"output_dir": output_dir}
    if scene_mesh_path is not None:
        outputs["scene_mesh_path"] = scene_mesh_path
    if scene_obj_path is not None:
        outputs["scene_obj_path"] = scene_obj_path
    if scene_gaussians_path is not None:
        outputs["scene_gaussians_path"] = scene_gaussians_path
    if collision_mesh_path is not None:
        outputs["collision_mesh_path"] = collision_mesh_path

    extra_args: dict[str, object] = {
        "camera_pose_convention": camera_pose_convention,
        "dynamic_track_ids": _format_dynamic_track_ids(dynamic_track_ids),
        "rasterizer": rasterizer,
        "iterations": iterations,
        "resolution": resolution,
        "max_gaussians": max_gaussians,
        "isosurface_value": isosurface_value,
        "no_postprocess": not postprocess,
        "no_refine_texture": not refine_texture,
        "texture_iterations": texture_iterations,
        "use_pam": use_pam,
        "pam_max_points": pam_max_points,
        "pam_bounding_box_scaling": pam_bounding_box_scaling,
        "frame_stride": frame_stride,
        "max_frames": max_frames,
        "depth_stride": depth_stride,
        "voxel_size": voxel_size,
        "max_init_points": max_init_points,
        "min_depth": min_depth,
        "max_depth": max_depth,
        "mask_dilation_px": mask_dilation_px,
        "no_static_masks": not use_static_masks,
        "no_exposure_compensation": not exposure_compensation,
        "target_collision_faces": target_collision_faces,
        "white_background": white_background,
        "data_device": data_device,
        "difix_enhance": difix_enhance,
        "difix_model_id": difix_model_id,
        "difix_num_views": difix_num_views,
        "no_keep_workdir": not keep_workdir,
    }
    env: dict[str, str] | None = None
    if gaussian_wrapping_root is not None:
        env = {"GAUSSIAN_WRAPPING_ROOT": gaussian_wrapping_root}

    run_in_container(
        image=IMAGE_NAME,
        module="v2d.gaussian_wrapping.lib.reconstruct_scene",
        inputs=inputs,
        outputs=outputs,
        extra_args=extra_args,
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
        env=env,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reconstruct static scene mesh and Gaussians using Gaussian Wrapping."
    )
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
    p.add_argument("--dev", action="store_true", default=False)
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    run_reconstruct_scene(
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
        dev=args.dev,
    )
