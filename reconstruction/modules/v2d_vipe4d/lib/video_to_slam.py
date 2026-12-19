# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run ViPE4D on a video file -> per-frame camera poses (+ optional depth, artifacts).

ViPE4D combines a feed-forward 4D prior (Pi4 by default: depth, dynamic mask,
initial cameras and 2D/3D point tracks) with dense bundle adjustment.

If ``--align_to_depth_folder`` is provided, the resulting camera translations
(and optional exported depth maps) are scale-aligned to that metric reference
(e.g. MoGe) using static pixels only (where ViPE4D's dynamic mask is False) so
that camera motion matches the metric scale of downstream hand/object tracking.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from v2d.vipe4d.lib._vipe4d import run_vipe4d_stream


def video_to_slam(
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
) -> None:
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    from vipe.streams.raw_mp4_stream import RawMp4Stream

    vcap = cv2.VideoCapture(video_path)
    src_w = int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(vcap.get(cv2.CAP_PROP_FRAME_COUNT))
    vcap.release()

    seek_range = None
    if stride > 1:
        end = n_frames if n_frames > 0 else 10**9
        seek_range = range(0, end, int(stride))

    stream = RawMp4Stream(Path(video_path), seek_range=seek_range)
    run_vipe4d_stream(
        video_stream=stream,
        frame_idx_resolver=lambda raw_idx: raw_idx,
        poses_folder=poses_folder,
        weights_path=weights_path,
        input_intrinsics_path=input_intrinsics_path,
        input_intrinsics_folder=input_intrinsics_folder,
        output_intrinsics_path=output_intrinsics_path,
        align_to_depth_folder=align_to_depth_folder,
        static_masks_dir=static_masks_dir,
        depth_folder=depth_folder,
        trajectory_path=trajectory_path,
        artifacts_dir=artifacts_dir,
        source_hw=(src_h, src_w) if src_h > 0 and src_w > 0 else None,
        prior_model=prior_model,
        image_size=image_size,
        query_stride=query_stride,
        buffer_size=buffer_size,
        fallback=fallback,
        save_tracks=save_tracks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ViPE4D SLAM on a video")
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--poses_folder", required=True)
    parser.add_argument("--weights_path", default=None)
    parser.add_argument("--input_intrinsics_path", default=None)
    parser.add_argument("--input_intrinsics_folder", default=None)
    parser.add_argument(
        "--output_intrinsics_path",
        default=None,
        help="Optional output: estimated/used pinhole CameraIntrinsics JSON.",
    )
    parser.add_argument(
        "--align_to_depth_folder",
        default=None,
        help="Per-frame metric depth used post-hoc for static-masked scale alignment.",
    )
    parser.add_argument(
        "--static_masks_dir",
        default=None,
        help="Optional per-frame external static mask PNGs (>0 = static) for scale alignment.",
    )
    parser.add_argument(
        "--depth_folder",
        default=None,
        help="Optional output: per-frame ViPE4D depth PNGs (scale-aligned).",
    )
    parser.add_argument(
        "--trajectory_path",
        default=None,
        help="Optional output: TUM-format trajectory .txt",
    )
    parser.add_argument(
        "--artifacts_dir",
        default=None,
        help="Optional output: directory to persist raw ViPE4D artifacts (pose/depth/mask/track).",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--prior_model", default="pi4")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--query_stride", type=int, default=16)
    parser.add_argument("--buffer_size", type=int, default=1536)
    parser.add_argument("--no_fallback", action="store_true")
    parser.add_argument("--save_tracks", action="store_true")
    args = parser.parse_args()

    video_to_slam(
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
    )


if __name__ == "__main__":
    main()
