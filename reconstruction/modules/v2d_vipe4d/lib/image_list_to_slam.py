# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run ViPE4D on a folder of frame images -> per-frame camera poses (+ optional depth, artifacts).

Image folder may contain ``.png``, ``.jpg``, or ``.jpeg`` files. Frame index is
parsed from the filename stem as an integer when numeric (e.g. ``000123.png``
-> ``123``), falling back to sequential indices otherwise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from v2d.vipe4d.lib._vipe4d import run_vipe4d_stream


_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _frame_idx_from_path(path: Path, fallback_idx: int) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return fallback_idx


def _list_frame_files(image_folder: Path) -> list[Path]:
    if not image_folder.is_dir():
        return []
    return sorted(
        p for p in image_folder.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


class _ImageListFrameIdxResolver:
    """Resolve ViPE ``raw_frame_idx`` values back to canonical frame indices.

    Handles both FrameDirStream conventions when ``stride > 1``:
    - ``raw_frame_idx`` in original folder coordinates ``0, stride, 2*stride, ...``
    - ``raw_frame_idx`` in sliced stream coordinates ``0, 1, 2, ...``
    """

    def __init__(self, all_frame_files: list[Path], stride: int = 1) -> None:
        self._all_files = list(all_frame_files)
        self._stride = max(1, int(stride))
        self._selected_files = (
            self._all_files[:: self._stride] if self._stride > 1 else self._all_files
        )

    def __call__(self, raw_idx: int) -> int:
        if 0 <= raw_idx < len(self._all_files):
            return _frame_idx_from_path(self._all_files[raw_idx], raw_idx)
        return raw_idx

    def resolve_all(self, raw_indices: list[int]) -> list[int]:
        if not raw_indices:
            return []
        if self._stride <= 1:
            return [self(idx) for idx in raw_indices]
        is_sequential = (
            max(raw_indices) < len(self._selected_files)
            and any(idx % self._stride != 0 for idx in raw_indices)
        )
        if is_sequential:
            return [
                _frame_idx_from_path(self._selected_files[idx], idx * self._stride)
                if 0 <= idx < len(self._selected_files)
                else idx * self._stride
                for idx in raw_indices
            ]
        return [self(idx) for idx in raw_indices]


def image_list_to_slam(
    image_folder: str,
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
    from vipe.streams.frame_dir_stream import FrameDirStream

    folder = Path(image_folder)
    all_frame_files = _list_frame_files(folder)
    stop = len(all_frame_files) if all_frame_files else 10**9
    seek_range = range(0, stop, int(stride)) if stride > 1 else None
    stream = FrameDirStream(folder, seek_range=seek_range)
    if not all_frame_files:
        all_frame_files = list(stream.frame_files)
    src_hw = stream.frame_size()
    resolver = _ImageListFrameIdxResolver(all_frame_files, stride=stride)

    run_vipe4d_stream(
        video_stream=stream,
        frame_idx_resolver=resolver,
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
        source_hw=src_hw,
        prior_model=prior_model,
        image_size=image_size,
        query_stride=query_stride,
        buffer_size=buffer_size,
        fallback=fallback,
        save_tracks=save_tracks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ViPE4D SLAM on a folder of frames")
    parser.add_argument("--image_folder", required=True)
    parser.add_argument("--poses_folder", required=True)
    parser.add_argument("--weights_path", default=None)
    parser.add_argument("--input_intrinsics_path", default=None)
    parser.add_argument("--input_intrinsics_folder", default=None)
    parser.add_argument("--output_intrinsics_path", default=None)
    parser.add_argument("--align_to_depth_folder", default=None)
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
    args = parser.parse_args()

    image_list_to_slam(
        image_folder=args.image_folder,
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
