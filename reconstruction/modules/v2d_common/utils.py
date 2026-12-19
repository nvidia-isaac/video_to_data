# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video utility functions: frame extraction, video encoding, and stitching."""
from __future__ import annotations

from fractions import Fraction
import glob
import json
import os
import subprocess
from typing import Any


def _parse_rate(rate_str: str | None) -> float | None:
    if not rate_str:
        return None
    rate_str = rate_str.strip()
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return None
    try:
        val = float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return None
    return val if val > 0.0 else None


def _probe_video_timestamps(video_path: str) -> dict[str, Any]:
    """Probe stream metadata and per-frame presentation timestamps via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate",
            "-show_entries",
            "frame=best_effort_timestamp_time,pts_time,pkt_pts_time,pkt_dts_time,duration_time,pkt_duration_time,width,height",
            "-of",
            "json",
            video_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout or "{}")


def extract_images(
    video_path: str,
    output_folder: str,
    *,
    fps_mode: str = "passthrough",
) -> int:
    """Extract all frames from a video to a folder as numbered PNGs.

    Output files are named 000000.png, 000001.png, ...

    Args:
        video_path:    Input video file path.
        output_folder: Destination folder for PNG frames.
        fps_mode:      ffmpeg ``-fps_mode`` value (default ``"passthrough"`` so
                       VFR frames are neither duplicated nor dropped).

    Returns:
        Number of frames extracted.
    """
    os.makedirs(output_folder, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-fps_mode", fps_mode,
        "-start_number", "0",
        os.path.join(os.path.abspath(output_folder), "%06d.png"),
    ]
    subprocess.run(cmd, check=True)
    return len(glob.glob(os.path.join(output_folder, "*.png")))


def extract_canonical_frames(
    video_path: str,
    output_folder: str,
    *,
    fps_mode: str = "passthrough",
    target_fps: float | None = None,
    timestamps_path: str | None = None,
) -> dict[str, Any]:
    """Extract canonical PNG frames and write exact per-frame timing metadata.

    By default uses ffmpeg ``-fps_mode passthrough`` so every decoded source
    frame maps 1:1 to ``000000.png, 000001.png, ...`` with no silent frame
    duplication or drops on VFR clips. When ``target_fps`` is provided, frames
    are explicitly resampled to constant frame rate (``-vf fps=<target_fps>
    -fps_mode cfr``).

    Args:
        video_path:      Input video file path.
        output_folder:   Destination folder for numbered PNG frames.
        fps_mode:        ffmpeg ``-fps_mode`` when ``target_fps`` is ``None``
                         (default ``"passthrough"``).
        target_fps:      Optional positive target constant frame rate.
        timestamps_path: Destination JSON path. Defaults to
                         ``<output_folder>/timestamps.json``.

    Returns:
        Metadata dictionary written to ``timestamps_path`` with keys:
        ``fps``, ``num_frames``, ``width``, ``height``, ``frames``
        (each entry ``{frame_idx, pts_sec, duration_sec}``).
    """
    if target_fps is not None and float(target_fps) <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")

    os.makedirs(output_folder, exist_ok=True)
    out_pattern = os.path.join(os.path.abspath(output_folder), "%06d.png")

    cmd = ["ffmpeg", "-y", "-i", video_path]
    if target_fps is not None:
        cmd += ["-vf", f"fps={float(target_fps)}", "-fps_mode", "cfr"]
    else:
        cmd += ["-fps_mode", fps_mode]
    cmd += ["-start_number", "0", out_pattern]
    subprocess.run(cmd, check=True)

    png_files = sorted(glob.glob(os.path.join(output_folder, "*.png")))
    num_frames = len(png_files)

    probe = _probe_video_timestamps(video_path)
    streams = probe.get("streams") or []
    stream_info = streams[0] if streams else {}
    probed_frames = probe.get("frames") or []

    width = int(stream_info.get("width") or 0)
    height = int(stream_info.get("height") or 0)
    if (width <= 0 or height <= 0) and probed_frames:
        width = int(probed_frames[0].get("width") or width)
        height = int(probed_frames[0].get("height") or height)

    nominal_fps = (
        float(target_fps)
        if target_fps is not None
        else (
            _parse_rate(stream_info.get("avg_frame_rate"))
            or _parse_rate(stream_info.get("r_frame_rate"))
        )
    )

    frames_meta: list[dict[str, Any]] = []
    if target_fps is not None:
        fps_val = float(target_fps)
        dt = 1.0 / fps_val
        for idx in range(num_frames):
            frames_meta.append({
                "frame_idx": idx,
                "pts_sec": float(idx * dt),
                "duration_sec": float(dt),
            })
    else:
        raw_pts: list[float | None] = []
        raw_dur: list[float | None] = []
        for entry in probed_frames[:num_frames]:
            pts_val: float | None = None
            for key in (
                "best_effort_timestamp_time",
                "pts_time",
                "pkt_pts_time",
                "pkt_dts_time",
            ):
                if entry.get(key) not in (None, "", "N/A"):
                    try:
                        pts_val = float(entry[key])
                        break
                    except (TypeError, ValueError):
                        pass
            dur_val: float | None = None
            for key in ("duration_time", "pkt_duration_time"):
                if entry.get(key) not in (None, "", "N/A"):
                    try:
                        cand = float(entry[key])
                        if cand > 0.0:
                            dur_val = cand
                            break
                    except (TypeError, ValueError):
                        pass
            raw_pts.append(pts_val)
            raw_dur.append(dur_val)

        valid_pts = [p for p in raw_pts if p is not None]
        if nominal_fps is None:
            if len(valid_pts) >= 2 and valid_pts[-1] > valid_pts[0]:
                nominal_fps = float(len(valid_pts) - 1) / float(valid_pts[-1] - valid_pts[0])
            else:
                nominal_fps = 30.0
        fps_val = float(nominal_fps)
        default_dt = 1.0 / fps_val

        for idx in range(num_frames):
            if idx < len(raw_pts) and raw_pts[idx] is not None:
                pts_sec = float(raw_pts[idx])
            elif frames_meta:
                pts_sec = float(frames_meta[-1]["pts_sec"] + frames_meta[-1]["duration_sec"])
            else:
                pts_sec = float(idx * default_dt)

            if idx < len(raw_dur) and raw_dur[idx] is not None:
                dur_sec = float(raw_dur[idx])
            elif (
                idx + 1 < len(raw_pts)
                and raw_pts[idx + 1] is not None
                and raw_pts[idx + 1] > pts_sec
            ):
                dur_sec = float(raw_pts[idx + 1] - pts_sec)
            else:
                dur_sec = float(default_dt)

            frames_meta.append({
                "frame_idx": idx,
                "pts_sec": pts_sec,
                "duration_sec": dur_sec,
            })

    metadata: dict[str, Any] = {
        "fps": fps_val,
        "num_frames": num_frames,
        "width": width,
        "height": height,
        "fps_mode": "cfr" if target_fps is not None else fps_mode,
        "target_fps": float(target_fps) if target_fps is not None else None,
        "frames": frames_meta,
    }

    ts_path = timestamps_path or os.path.join(output_folder, "timestamps.json")
    os.makedirs(os.path.dirname(os.path.abspath(ts_path)) or ".", exist_ok=True)
    with open(ts_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def frames_to_video(frames_dir: str, output_path: str, fps: float = 30.0) -> int:
    """Encode numbered PNG frames from a folder into a video file using ffmpeg.

    Expects files named 000000.png, 000001.png, ... (as written by extract_images).

    Returns:
        Number of frames encoded.
    """
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if not paths:
        raise FileNotFoundError(f"No PNG frames found in {frames_dir}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    subprocess.run([
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", os.path.join(os.path.abspath(frames_dir), "%06d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        output_path,
    ], check=True)

    return len(paths)


def stitch_videos(video_paths: list[str], output_path: str) -> None:
    """Stitch videos horizontally side-by-side into a single video using ffmpeg.

    All input videos are scaled to the same height before stitching.
    Audio is dropped. Output is H.264 with yuv420p for broad compatibility.

    Args:
        video_paths: List of input video file paths (2 or more).
        output_path: Path for the output stitched video.
    """
    if len(video_paths) < 2:
        raise ValueError("Need at least 2 videos to stitch")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    n = len(video_paths)
    inputs = []
    for p in video_paths:
        inputs += ["-i", p]

    # Scale all streams to the height of the first video, then hstack.
    # [i:v]scale=-2:H[vi] normalizes each stream to the reference height H.
    filter_parts = [f"[0:v]scale=iw:ih[v0]"]
    for i in range(1, n):
        filter_parts.append(f"[{i}:v]scale=-2:ih[v{i}]")
    stack_inputs = "".join(f"[v{i}]" for i in range(n))
    filter_parts.append(f"{stack_inputs}hstack=inputs={n}[out]")
    filter_complex = ";".join(filter_parts)

    subprocess.run([
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        output_path,
    ], check=True)
