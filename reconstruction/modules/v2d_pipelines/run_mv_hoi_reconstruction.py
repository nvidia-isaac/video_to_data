# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline: rosbag -> preprocessing -> depth -> detection -> segmentation -> body reconstruction.

Usage:
    python -m v2d.pipelines.run_mv_hoi_reconstruction \
        --rosbag_path /data/rosbags/2026-03-28_session1 \
        --output_dir /data/datasets/2026-03-28_session1 \
        --calibration_camera_params_path /data/datasets/2026-03-28_calibration/extrinsics/edex
"""

import argparse
import os

from v2d.rosbag.docker.run_rosbag_to_edex import run_rosbag_to_edex
from v2d.mv.preprocess.docker.run_mv_preprocess import (
    resolve_calibration_camera_params_path,
    run_mv_preprocess,
)
from v2d.face_detector.docker.run_mv_detect_and_blur_faces import (
    run_mv_detect_and_blur_faces,
)
from v2d.foundation_stereo.docker.run_mv_image_list_to_depth import run_mv_image_list_to_depth
from v2d.grounding_dino.docker.run_mv_image_list_to_object_bboxes import run_mv_image_list_to_object_bboxes
from v2d.detectron2.docker.run_mv_track_bboxes import run_mv_track_bboxes
from v2d.sam3.docker.run_mv_videos_to_masks import run_mv_videos_to_masks
from v2d.foundation_pose.docker.run_mv_videos_to_poses import run_mv_videos_to_poses
from v2d.sam3d_body.docker.run_mv_optimize_mhr_params import run_mv_optimize_mhr_params
from v2d.sam3d_body.docker.run_export_soma import run_export_soma
from v2d.mv.postprocess.docker.run_mv_estimate_ground_plane import run_mv_estimate_ground_plane
from v2d.mv.postprocess.docker.run_mv_export_fused_pointcloud import run_mv_export_fused_pointcloud
from v2d.mv.postprocess.docker.run_mv_eval_chamfer_human import run_mv_eval_chamfer_human
from v2d.mv.postprocess.docker.run_mv_eval_chamfer_object import run_mv_eval_chamfer_object
from v2d.mv.postprocess.docker.run_mv_eval_silhouette_mask_human import run_mv_eval_silhouette_mask_human
from v2d.mv.postprocess.docker.run_mv_eval_silhouette_mask_object import run_mv_eval_silhouette_mask_object
from v2d.mv.postprocess.docker.run_mv_render_hoi_overlay import run_mv_render_hoi_overlay
from v2d.mv.postprocess.docker.run_mv_visualize_wis3d import run_mv_visualize_wis3d

RECON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
MV_CONFIGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mv_configs")
OBJECT_BBOX_SOURCE_MARKER = "object_bbox_source.txt"
OBJECT_BBOX_SOURCE_GROUNDING_DINO = "grounding_dino"
OBJECT_BBOX_SOURCE_MANUAL = "manual_labeled_bboxes"


def _find_pinned_mesh(mesh_dir: str) -> str:
    """Locate the symmetry-aligned object mesh in a preprocess object_mesh dir."""
    path = os.path.join(mesh_dir, "output_aligned.glb")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"output_aligned.glb not found in {mesh_dir}")
    return path


def _read_object_bbox_source(preprocess_dir: str) -> str:
    marker_path = os.path.join(preprocess_dir, OBJECT_BBOX_SOURCE_MARKER)
    if not os.path.exists(marker_path):
        return OBJECT_BBOX_SOURCE_GROUNDING_DINO
    with open(marker_path) as f:
        source = f.read().strip()
    if source not in {OBJECT_BBOX_SOURCE_GROUNDING_DINO, OBJECT_BBOX_SOURCE_MANUAL}:
        raise ValueError(f"Unknown object bbox source marker in {marker_path}: {source!r}")
    return source


def main(
    rosbag_path: str,
    output_dir: str,
    calibration_camera_params_path: str | None = None,
    obj_mesh_path: str | None = None,
    dev: bool = False,
    extrinsics_camera_params_path: str | None = None,
):
    calibration_camera_params_path = resolve_calibration_camera_params_path(
        calibration_camera_params_path,
        extrinsics_camera_params_path,
    )
    if calibration_camera_params_path is None:
        raise ValueError("calibration_camera_params_path is required")
    if obj_mesh_path is None:
        raise ValueError("obj_mesh_path is required")

    raw_dir = os.path.join(output_dir, "raw")
    preprocess_dir = os.path.join(output_dir, "preprocess")
    preprocess_images_dir = os.path.join(preprocess_dir, "images")
    preprocess_mesh_dir = os.path.join(preprocess_dir, "object_mesh")
    face_detector_dir = os.path.join(output_dir, "face_detector")
    foundation_stereo_dir = os.path.join(output_dir, "foundation_stereo")
    grounding_dino_dir = os.path.join(output_dir, "grounding_dino")
    sam2_object_dir = os.path.join(output_dir, "sam2", "object")
    foundation_pose_dir = os.path.join(output_dir, "foundation_pose")
    detectron2_dir = os.path.join(output_dir, "detectron2")
    sam2_human_dir = os.path.join(output_dir, "sam2", "human")
    sam3d_body_dir = os.path.join(output_dir, "sam3d_body")
    export_soma_dir = os.path.join(output_dir, "sam3d_body", "export_soma")
    ground_plane_dir = os.path.join(output_dir, "postprocess", "ground_plane")
    fused_pointcloud_dir = os.path.join(output_dir, "postprocess", "fused_pointcloud")
    chamfer_human_dir = os.path.join(output_dir, "postprocess", "chamfer_human")
    chamfer_object_dir = os.path.join(output_dir, "postprocess", "chamfer_object")
    silhouette_mask_human_dir = os.path.join(output_dir, "postprocess", "silhouette_mask_human")
    silhouette_mask_object_dir = os.path.join(output_dir, "postprocess", "silhouette_mask_object")
    hoi_overlay_dir = os.path.join(output_dir, "postprocess", "hoi_overlay")
    wis3d_dir = os.path.join(output_dir, "postprocess", "wis3d")

    # Extract images + intrinsics from rosbag
    run_rosbag_to_edex(
        rosbag_path=rosbag_path,
        output_dir=raw_dir,
        no_extrinsics=True,
        dev=dev,
    )

    # Preprocessing (rectification, rescaling, video encoding, HOI bbox remap)
    run_mv_preprocess(
        rgb_dir=os.path.join(raw_dir, "images"),
        output_dir=preprocess_dir,
        camera_params_path=os.path.join(raw_dir, "edex"),
        calibration_camera_params_path=calibration_camera_params_path,
        hoi_metadata_path=os.path.join(rosbag_path, "hoi_metadata.yaml"),
        mesh_path=obj_mesh_path,
        dev=dev,
    )

    # Detect, temporally stabilize, and blur faces without changing the RGB
    # streams consumed by reconstruction tasks.
    run_mv_detect_and_blur_faces(
        rgb_dir=preprocess_images_dir,
        model_dir=os.path.join(RECON_DIR, "data/weights/face_detector"),
        output_dir=face_detector_dir,
        dev=dev,
    )

    # Stereo depth estimation
    run_mv_image_list_to_depth(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        rgb_dir=preprocess_images_dir,
        output_dir=foundation_stereo_dir,
        model_dir=os.path.join(RECON_DIR, "data/weights/foundation_stereo"),
        dev=dev,
    )

    object_bbox_source = _read_object_bbox_source(preprocess_dir)
    if object_bbox_source == OBJECT_BBOX_SOURCE_MANUAL:
        object_bbox_dir = os.path.join(preprocess_dir, "labeled_bboxes")
        print(f"Using manual object bbox prompts from {object_bbox_dir}")
    else:
        object_bbox_dir = grounding_dino_dir
        prompt_path = os.path.join(preprocess_dir, "prompt.txt")
        if not os.path.isfile(prompt_path) or os.path.getsize(prompt_path) == 0:
            raise FileNotFoundError(
                "No manual bbox marker found and no nonempty prompt.txt is available "
                f"at {prompt_path}"
            )
        # Detect object bounding boxes with Grounding DINO
        run_mv_image_list_to_object_bboxes(
            rgb_dir=preprocess_images_dir,
            prompt_path=prompt_path,
            output_dir=grounding_dino_dir,
            model_dir=os.path.join(RECON_DIR, "data/weights/grounding_dino"),
            dev=dev,
        )

    # Segment object masks with SAM 3.1
    run_mv_videos_to_masks(
        weights_dir=os.path.join(RECON_DIR, "data/weights/sam3"),
        bbox_dir=object_bbox_dir,
        output_dir=sam2_object_dir,
        rgb_dir=preprocess_images_dir,
        config_path=os.path.join(MV_CONFIGS_DIR, "mv_videos_to_object_masks.yaml"),
        dev=dev,
    )

    # Track object pose with FoundationPose (requires depth + object masks)
    sym_json = os.path.join(preprocess_mesh_dir, "output_symmetry.json")
    run_mv_videos_to_poses(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        rgb_dir=preprocess_images_dir,
        depth_dir=foundation_stereo_dir,
        mask_dir=sam2_object_dir,
        mesh_path=_find_pinned_mesh(preprocess_mesh_dir),
        symmetry_path=sym_json if os.path.exists(sym_json) else None,
        weights_dir=os.path.join(RECON_DIR, "data/weights/foundation_pose"),
        output_dir=foundation_pose_dir,
        dev=dev,
    )

    # Detect + track human bounding boxes
    run_mv_track_bboxes(
        weights_dir=os.path.join(RECON_DIR, "data/weights/detectron2"),
        output_dir=detectron2_dir,
        rgb_dir=preprocess_images_dir,
        dev=dev,
    )

    # Segment human masks with SAM 3.1
    run_mv_videos_to_masks(
        weights_dir=os.path.join(RECON_DIR, "data/weights/sam3"),
        bbox_dir=detectron2_dir,
        output_dir=sam2_human_dir,
        rgb_dir=preprocess_images_dir,
        dev=dev,
    )

    # Optimize MHR body parameters from multiple views
    run_mv_optimize_mhr_params(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        weights_dir=os.path.join(RECON_DIR, "data/weights/sam3d_body"),
        bbox_dir=detectron2_dir,
        output_dir=sam3d_body_dir,
        rgb_dir=preprocess_images_dir,
        mask_dir=sam2_human_dir,
        dev=dev,
    )

    # Export MHR parameters to SOMA format
    run_export_soma(
        params_path=os.path.join(sam3d_body_dir, "mhr_params_mv.pt"),
        output_path=os.path.join(export_soma_dir, "soma_params.npz"),
        mesh_path=os.path.join(sam3d_body_dir, "mhr_mesh_mv.pt"),
        weights_dir=os.path.join(RECON_DIR, "data/weights/sam3d_body"),
        autograd_iters=100,
        foot_weight=50.0,
        debug=1,
        dev=dev,
    )

    # Export fused multiview point clouds
    run_mv_export_fused_pointcloud(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        depth_dir=foundation_stereo_dir,
        rgb_dir=preprocess_images_dir,
        output_dir=fused_pointcloud_dir,
        dev=dev,
    )

    # Estimate ground plane from depth + MHR foot keypoints
    run_mv_estimate_ground_plane(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        depth_dir=foundation_stereo_dir,
        human_pose_dir=sam3d_body_dir,
        output_dir=ground_plane_dir,
        rgb_dir=preprocess_images_dir,
        dev=dev,
    )

    # Evaluate chamfer distance for human mesh
    run_mv_eval_chamfer_human(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        human_pose_dir=sam3d_body_dir,
        output_dir=chamfer_human_dir,
        depth_dir=foundation_stereo_dir,
        mask_dir=sam2_human_dir,
        dev=dev,
    )

    # Evaluate chamfer distance for object mesh
    run_mv_eval_chamfer_object(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        object_mesh_path=_find_pinned_mesh(preprocess_mesh_dir),
        object_pose_dir=foundation_pose_dir,
        output_dir=chamfer_object_dir,
        depth_dir=foundation_stereo_dir,
        mask_dir=sam2_object_dir,
        dev=dev,
    )

    # Evaluate 2D silhouette-vs-SAM2 residual for human mesh
    run_mv_eval_silhouette_mask_human(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        human_pose_dir=sam3d_body_dir,
        output_dir=silhouette_mask_human_dir,
        mask_dir=sam2_human_dir,
        dev=dev,
    )

    # Evaluate 2D silhouette-vs-SAM2 residual for object mesh
    run_mv_eval_silhouette_mask_object(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        object_mesh_path=_find_pinned_mesh(preprocess_mesh_dir),
        object_pose_dir=foundation_pose_dir,
        output_dir=silhouette_mask_object_dir,
        mask_dir=sam2_object_dir,
        dev=dev,
    )

    # Render HOI overlay videos (object + human mesh on camera frames)
    run_mv_render_hoi_overlay(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        object_mesh_path=_find_pinned_mesh(preprocess_mesh_dir),
        object_pose_dir=foundation_pose_dir,
        human_pose_dir=sam3d_body_dir,
        output_dir=hoi_overlay_dir,
        rgb_dir=os.path.join(face_detector_dir, "videos"),
        dev=dev,
    )

    # Generate Wis3D interactive 3D visualization
    run_mv_visualize_wis3d(
        camera_params_path=os.path.join(preprocess_dir, "edex"),
        object_mesh_path=_find_pinned_mesh(preprocess_mesh_dir),
        object_pose_dir=foundation_pose_dir,
        human_pose_dir=sam3d_body_dir,
        output_dir=wis3d_dir,
        ground_plane_dir=ground_plane_dir,
        dev=dev,
    )

    print("\n=== Multi-View Reconstruction Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-view reconstruction pipeline")
    parser.add_argument("--rosbag_path", type=str, required=True,
                        help="Path to the ROS bag")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Root output directory for all pipeline outputs")
    parser.add_argument("--calibration_camera_params_path", type=str, default=None,
                        help="Path to calibration EDEX with intrinsics and extrinsics")
    parser.add_argument("--extrinsics_camera_params_path", type=str, default=None,
                        help="Deprecated alias for --calibration_camera_params_path")
    parser.add_argument("--obj_mesh_path", type=str, required=True,
                        help="Path to object mesh file (for FoundationPose tracking)")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if (
        args.calibration_camera_params_path is None
        and args.extrinsics_camera_params_path is None
    ):
        parser.error(
            "one of --calibration_camera_params_path or "
            "--extrinsics_camera_params_path is required"
        )

    main(
        rosbag_path=args.rosbag_path,
        output_dir=args.output_dir,
        calibration_camera_params_path=args.calibration_camera_params_path,
        extrinsics_camera_params_path=args.extrinsics_camera_params_path,
        obj_mesh_path=args.obj_mesh_path,
        dev=args.dev,
    )
