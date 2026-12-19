# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GeoCalib: estimate intrinsics + camera-frame gravity from a video.

The video path is sampled uniformly, GeoCalib is run on each sampled RGB frame,
and the aggregate intrinsics/distortion/gravity are written as JSON files. The
full per-sample records are also written so downstream bundle alignment can
combine frame-specific gravity estimates with a camera trajectory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from v2d.geocalib.lib._geocalib import aggregate_calibrations, predict_calibration

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def _sample_frame_indices(total: int, num_samples: int) -> list[int]:
    if total <= 0:
        raise ValueError("Empty video")
    if num_samples >= total:
        return list(range(total))
    return np.linspace(0, total - 1, num_samples, dtype=int).tolist()


def _frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return t


def _frame_index_from_path(path: Path, fallback_idx: int) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return int(fallback_idx)


def _count_frames_sequential(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count


def _sample_frames_from_dir(
    frames_dir: str,
    num_samples: int,
) -> list[tuple[int, np.ndarray]]:
    files = sorted(
        p for p in Path(frames_dir).iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No frame images found in {frames_dir}")
    sample_positions = _sample_frame_indices(len(files), num_samples)
    sampled: list[tuple[int, np.ndarray]] = []
    for pos in sample_positions:
        path = files[pos]
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        frame_idx = _frame_index_from_path(path, pos)
        sampled.append((frame_idx, frame))
    return sampled


def _sample_frames_from_video(
    video_path: str,
    num_samples: int,
) -> list[tuple[int, np.ndarray]]:
    sampled: list[tuple[int, np.ndarray]] = []
    cap = cv2.VideoCapture(video_path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 0:
            sample_indices = _sample_frame_indices(total, num_samples)
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    sampled.append((int(idx), frame))
    finally:
        cap.release()

    if sampled:
        return sampled

    # Fallback for videos with CAP_PROP_FRAME_COUNT <= 0 or broken seeking.
    seq_total = _count_frames_sequential(video_path)
    if seq_total <= 0:
        return []
    sample_indices = _sample_frame_indices(seq_total, num_samples)
    target_set = set(sample_indices)
    max_idx = max(sample_indices)
    cap = cv2.VideoCapture(video_path)
    try:
        idx = 0
        while idx <= max_idx:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in target_set:
                sampled.append((int(idx), frame))
            idx += 1
    finally:
        cap.release()
    return sampled


def video_to_calibration(
    video_path: str,
    intrinsics_path: str,
    distortion_path: str,
    gravity_path: str,
    calibration_path: str,
    weights_path: str | None = None,
    weights: str = "pinhole",
    camera_model: str = "pinhole",
    num_samples: int = 8,
    device: str | None = None,
) -> None:
    if os.path.isdir(video_path):
        sampled_frames = _sample_frames_from_dir(video_path, num_samples)
    else:
        sampled_frames = _sample_frames_from_video(video_path, num_samples)

    records: list[dict] = []
    for idx, frame in sampled_frames:
        intr, dist, extra = predict_calibration(
            _frame_to_tensor(frame),
            weights_path=weights_path,
            weights=weights,
            camera_model=camera_model,
            device=device,
        )
        records.append({
            "frame_index": int(idx),
            "intrinsics": intr.to_dict(),
            "distortion": dist.to_dict(),
            **extra,
        })
        print(f"  sampled frame {idx} ({len(records)}/{len(sampled_frames)})")

    if not records:
        raise RuntimeError(f"Could not read any frames from {video_path}")

    intrinsics, distortion, aggregate = aggregate_calibrations(records)
    os.makedirs(os.path.dirname(os.path.abspath(intrinsics_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(distortion_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(gravity_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(calibration_path)), exist_ok=True)

    intrinsics.save(intrinsics_path)
    distortion.save(distortion_path)

    gravity_record = {
        "model": "GeoCalib",
        "weights": weights,
        "camera_model": camera_model,
        "vector_camera": aggregate["gravity"]["vector_camera"],
        "num_samples": aggregate["num_samples"],
    }
    with open(gravity_path, "w") as f:
        json.dump(gravity_record, f, indent=2)

    with open(calibration_path, "w") as f:
        json.dump({
            "model": "GeoCalib",
            "weights": weights,
            "camera_model": camera_model,
            "intrinsics": intrinsics.to_dict(),
            "distortion": distortion.to_dict(),
            "gravity": gravity_record,
            "samples": records,
        }, f, indent=2)

    print(f"Saved GeoCalib intrinsics → {intrinsics_path}")
    print(f"Saved GeoCalib distortion → {distortion_path}")
    print(f"Saved GeoCalib gravity    → {gravity_path}")
    print(f"Saved GeoCalib samples    → {calibration_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Estimate GeoCalib calibration from a video")
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--intrinsics_path", required=True)
    parser.add_argument("--distortion_path", required=True)
    parser.add_argument("--gravity_path", required=True)
    parser.add_argument("--calibration_path", required=True)
    parser.add_argument("--weights_path", default=None)
    parser.add_argument("--weights", choices=("pinhole", "distorted"), default="pinhole")
    parser.add_argument("--camera_model", default="pinhole",
                        choices=("pinhole", "simple_radial", "radial", "simple_divisional"))
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    video_to_calibration(
        video_path=args.video_path,
        intrinsics_path=args.intrinsics_path,
        distortion_path=args.distortion_path,
        gravity_path=args.gravity_path,
        calibration_path=args.calibration_path,
        weights_path=args.weights_path,
        weights=args.weights,
        camera_model=args.camera_model,
        num_samples=args.num_samples,
        device=args.device,
    )

