# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from v2d.docker.container import run_in_container
from v2d.vipe4d.docker._config import IMAGE_NAME, MODULES_DIR


def run_video_to_slam(
    video_path: str,
    poses_folder: str,
    weights_path: str | None = None,
    input_intrinsics_path: str | None = None,
    input_intrinsics_folder: str | None = None,
    output_intrinsics_path: str | None = None,
    align_to_depth_folder: str | None = None,
    static_masks_dir: str | None = None,
    depth_folder: str | None = None,
    trajectory_path: str | None = None,
    artifacts_dir: str | None = None,
    stride: int = 1,
    prior_model: str = "pi4",
    image_size: int = 512,
    query_stride: int = 16,
    buffer_size: int = 1536,
    fallback: bool = True,
    save_tracks: bool = False,
    dev: bool = False,
) -> None:
    inputs: dict[str, str] = {"video_path": video_path}
    if weights_path is not None:
        inputs["weights_path"] = weights_path
    if input_intrinsics_path is not None:
        inputs["input_intrinsics_path"] = input_intrinsics_path
    if input_intrinsics_folder is not None:
        inputs["input_intrinsics_folder"] = input_intrinsics_folder
    if align_to_depth_folder is not None:
        inputs["align_to_depth_folder"] = align_to_depth_folder
    if static_masks_dir is not None:
        inputs["static_masks_dir"] = static_masks_dir

    outputs: dict[str, str] = {"poses_folder": poses_folder}
    if output_intrinsics_path is not None:
        outputs["output_intrinsics_path"] = output_intrinsics_path
    if depth_folder is not None:
        outputs["depth_folder"] = depth_folder
    if trajectory_path is not None:
        outputs["trajectory_path"] = trajectory_path
    if artifacts_dir is not None:
        outputs["artifacts_dir"] = artifacts_dir

    extra_args: dict[str, object] = {
        "stride": stride,
        "prior_model": prior_model,
        "image_size": image_size,
        "query_stride": query_stride,
        "buffer_size": buffer_size,
        "no_fallback": not fallback,
        "save_tracks": save_tracks,
    }

    run_in_container(
        image=IMAGE_NAME,
        module="v2d.vipe4d.lib.video_to_slam",
        inputs=inputs,
        outputs=outputs,
        extra_args=extra_args,
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ViPE4D SLAM on a video")
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--poses_folder", required=True)
    parser.add_argument("--weights_path", default=None)
    parser.add_argument("--input_intrinsics_path", default=None)
    parser.add_argument("--input_intrinsics_folder", default=None)
    parser.add_argument("--output_intrinsics_path", default=None)
    parser.add_argument(
        "--align_to_depth_folder",
        default=None,
        help="Per-frame metric depth used post-hoc for static-masked scale alignment.",
    )
    parser.add_argument("--static_masks_dir", default=None)
    parser.add_argument("--depth_folder", default=None)
    parser.add_argument("--trajectory_path", default=None)
    parser.add_argument("--artifacts_dir", default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--prior_model", default="pi4")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--query_stride", type=int, default=16)
    parser.add_argument("--buffer_size", type=int, default=1536)
    parser.add_argument("--no_fallback", action="store_true")
    parser.add_argument("--save_tracks", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()

    run_video_to_slam(
        video_path=args.video_path,
        poses_folder=args.poses_folder,
        weights_path=args.weights_path,
        input_intrinsics_path=args.input_intrinsics_path,
        input_intrinsics_folder=args.input_intrinsics_folder,
        output_intrinsics_path=args.output_intrinsics_path,
        align_to_depth_folder=args.align_to_depth_folder,
        static_masks_dir=args.static_masks_dir,
        depth_folder=args.depth_folder,
        trajectory_path=args.trajectory_path,
        artifacts_dir=args.artifacts_dir,
        stride=args.stride,
        prior_model=args.prior_model,
        image_size=args.image_size,
        query_stride=args.query_stride,
        buffer_size=args.buffer_size,
        fallback=not args.no_fallback,
        save_tracks=args.save_tracks,
        dev=args.dev,
    )
