# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depth Pro 2-L video-to-depth and camera intrinsics estimation.

Uses ``DepthPro2.infer_video`` so frames are processed jointly with cross-frame
attention (overlapping sliding windows in ``buffered`` mode) and a single
temporally consistent focal length across the whole video.
"""
from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from v2d.common.datatypes import DepthImage
from v2d.depth_pro2.lib._depth_pro2 import (
    DEFAULT_MODE,
    DEFAULT_MODEL_PRESET,
    DEFAULT_OVERLAP,
    DEFAULT_WINDOW,
    build_intrinsics,
    load_depth_pro2,
    resolve_input_intrinsics,
    sanitize_depth,
    unproject_depth,
    validity_mask,
)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def _iter_video_frames(video_path: str) -> Iterator[np.ndarray]:
    """Decode RGB uint8 ``(H, W, 3)`` upright frames from an MP4 or canonical frames dir."""
    if os.path.isdir(video_path):
        frame_files = sorted(
            p for p in Path(video_path).iterdir()
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
        )
        if not frame_files:
            raise FileNotFoundError(f"No frame images found in {video_path}")
        expected_hw: tuple[int, int] | None = None
        for path in frame_files:
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            hw = (rgb.shape[0], rgb.shape[1])
            if expected_hw is None:
                expected_hw = hw
            elif hw != expected_hw:
                raise ValueError(
                    f"Mismatched frame size in {video_path}: {path.name} is "
                    f"{hw[1]}x{hw[0]}, expected {expected_hw[1]}x{expected_hw[0]}"
                )
            yield rgb
        return

    import av
    from depth_pro_2 import upright

    with av.open(video_path) as container:
        for frame in container.decode(video=0):
            yield upright(frame)


def video_to_depth(
    video_path: str,
    depth_folder: str,
    intrinsics_folder: str,
    weights_path: str,
    model_preset: str = DEFAULT_MODEL_PRESET,
    window: int = DEFAULT_WINDOW,
    overlap: int = DEFAULT_OVERLAP,
    mode: str = DEFAULT_MODE,
    precision: str = "auto",
    input_intrinsics_path: str | None = None,
    points_folder: str | None = None,
    mask_folder: str | None = None,
) -> int:
    """Process a video into temporally consistent metric depth PNGs and intrinsics JSONs.

    Args:
        video_path:            Path to input video file.
        depth_folder:          Output directory for uint16 inverse-depth PNGs (``000000.png``...).
        intrinsics_folder:     Output directory for per-frame ``CameraIntrinsics`` JSONs.
        weights_path:          Local directory (or checkpoint) containing Depth Pro 2 weights.
        model_preset:          Model preset (default ``depthpro2-l``).
        window:                Number of frames attended together (default 16).
        overlap:               Overlap frames between consecutive windows in ``buffered`` mode.
        mode:                  ``buffered`` (overlapping clips, best consistency) or ``unbuffered``.
        precision:             Autocast precision: ``auto`` (bf16 on Ampere+/fp16/fp32), ``bf16``, ``fp16``, ``fp32``.
        input_intrinsics_path: Optional calibrated ``CameraIntrinsics`` JSON; ``fx`` is passed as
                               ``f_px`` so the FOV estimator is skipped and metric depth aligns to
                               the calibrated camera.
        points_folder:         Optional output directory for ``(H, W, 3)`` float32 camera pointmaps.
        mask_folder:           Optional output directory for uint8 depth-validity mask PNGs.

    Returns:
        Number of frames processed.
    """
    import torch

    os.makedirs(depth_folder, exist_ok=True)
    os.makedirs(intrinsics_folder, exist_ok=True)
    if points_folder is not None:
        os.makedirs(points_folder, exist_ok=True)
    if mask_folder is not None:
        os.makedirs(mask_folder, exist_ok=True)

    frame_gen = _iter_video_frames(video_path)
    first_rgb = next(frame_gen, None)
    if first_rgb is None:
        raise RuntimeError(f"No video frames decoded from {video_path}")

    height, width = first_rgb.shape[:2]
    f_px_in, fy_px_in, principal_point = resolve_input_intrinsics(
        input_intrinsics_path, width, height
    )
    if f_px_in is not None:
        print(
            f"  Using known intrinsics fx={f_px_in:.2f}, fy={fy_px_in:.2f} px "
            f"from {input_intrinsics_path}"
        )

    model, transform = load_depth_pro2(
        weights_path=weights_path,
        model_preset=model_preset,
        precision=precision,
        require_fov=f_px_in is None,
    )

    def _transformed_frames() -> Iterator[Any]:
        yield transform(first_rgb)
        for rgb in frame_gen:
            yield transform(rgb)

    frame_count = 0
    with torch.no_grad():
        for frame_idx, prediction in enumerate(
            model.infer_video(
                _transformed_frames(),
                window=int(window),
                overlap=int(overlap),
                f_px=f_px_in,
                mode=mode,
            )
        ):
            depth_t = prediction["depth"]
            f_px_t = prediction["focallength_px"]
            if depth_t is None or f_px_t is None:
                raise RuntimeError(
                    "Depth Pro 2 returned empty depth or focal length; ensure focal weights "
                    "are downloaded or provide --input_intrinsics_path."
                )

            depth_np = sanitize_depth(depth_t.float().cpu().numpy())
            f_px_val = float(f_px_t.item()) if hasattr(f_px_t, "item") else float(f_px_t)
            if f_px_in is not None and fy_px_in is not None and f_px_in > 0.0:
                fy_out = (
                    fy_px_in
                    if abs(f_px_val - f_px_in) <= 1e-3 * max(1.0, abs(f_px_in))
                    else f_px_val * (fy_px_in / f_px_in)
                )
            else:
                fy_out = None
            intrinsics = build_intrinsics(
                f_px=f_px_val,
                width=width,
                height=height,
                principal_point=principal_point,
                fy_px=fy_out,
            )

            DepthImage(depth=depth_np).to_pil_image().save(
                os.path.join(depth_folder, f"{frame_idx:06d}.png")
            )
            intrinsics.save(os.path.join(intrinsics_folder, f"{frame_idx:06d}.json"))

            if points_folder is not None:
                np.save(
                    os.path.join(points_folder, f"{frame_idx:06d}.npy"),
                    unproject_depth(depth_np, intrinsics),
                )
            if mask_folder is not None:
                Image.fromarray(validity_mask(depth_np)).save(
                    os.path.join(mask_folder, f"{frame_idx:06d}.png")
                )
            frame_count += 1

    print(
        f"Depth Pro 2 ({model_preset}) wrote {frame_count} frames to {depth_folder} "
        f"and {intrinsics_folder}"
    )
    return frame_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Process video to metric depth with Depth Pro 2")
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--depth_folder", type=str, required=True, help="Output folder for depth PNGs")
    parser.add_argument(
        "--intrinsics_folder", type=str, required=True, help="Output folder for intrinsics JSONs"
    )
    parser.add_argument("--weights_path", type=str, required=True, help="Path to Depth Pro 2 weights")
    parser.add_argument("--model_preset", type=str, default=DEFAULT_MODEL_PRESET)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--mode", choices=("buffered", "unbuffered"), default=DEFAULT_MODE)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument(
        "--input_intrinsics_path",
        type=str,
        default=None,
        help="Optional known camera intrinsics JSON (fx passed as f_px)",
    )
    parser.add_argument(
        "--points_folder", type=str, default=None, help="Optional output folder for pointmap .npy files"
    )
    parser.add_argument(
        "--mask_folder", type=str, default=None, help="Optional output folder for validity mask PNGs"
    )
    args = parser.parse_args()
    video_to_depth(
        video_path=args.video_path,
        depth_folder=args.depth_folder,
        intrinsics_folder=args.intrinsics_folder,
        weights_path=args.weights_path,
        model_preset=args.model_preset,
        window=args.window,
        overlap=args.overlap,
        mode=args.mode,
        precision=args.precision,
        input_intrinsics_path=args.input_intrinsics_path,
        points_folder=args.points_folder,
        mask_folder=args.mask_folder,
    )


if __name__ == "__main__":
    main()
