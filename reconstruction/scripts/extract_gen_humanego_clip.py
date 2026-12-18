#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract an egocentric clip from a Gen-HumanEgo MCAP recording.

Decodes `/robot0/sensor/camera2/compressed` (H.264) and optionally applies
exact Double-Sphere (`ds`) fisheye undistortion from `/robot0/sensor/camera2/camera_info`
to produce a clean pinhole MP4 ready for the V2D reconstruction pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from google.protobuf.json_format import MessageToDict
from mcap_protobuf.reader import read_protobuf_messages


def build_double_sphere_remap(
    D: list[float],
    out_w: int,
    out_h: int,
    hfov_deg: float = 95.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build OpenCV remap tables from a Double-Sphere fisheye camera to pinhole.

    Double Sphere model (Usenko et al., 3DV 2018):
      D = [fx, fy, cx, cy, xi, alpha]
      d1 = sqrt(x^2 + y^2 + z^2)
      d2 = sqrt(x^2 + y^2 + (xi*d1 + z)^2)
      denom = alpha * d2 + (1 - alpha) * (xi * d1 + z)
      u = fx * x / denom + cx
      v = fy * y / denom + cy
    """
    fx_ds, fy_ds, cx_ds, cy_ds, xi, alpha = [float(v) for v in D[:6]]
    f_pin = (out_w * 0.5) / math.tan(math.radians(hfov_deg) * 0.5)
    cx_pin = (out_w - 1) * 0.5
    cy_pin = (out_h - 1) * 0.5

    u_grid, v_grid = np.meshgrid(
        np.arange(out_w, dtype=np.float64),
        np.arange(out_h, dtype=np.float64),
    )
    x = (u_grid - cx_pin) / f_pin
    y = (v_grid - cy_pin) / f_pin
    z = np.ones_like(x)

    r2 = x * x + y * y
    d1 = np.sqrt(r2 + z * z)
    mz = xi * d1 + z
    d2 = np.sqrt(r2 + mz * mz)
    denom = alpha * d2 + (1.0 - alpha) * mz

    map_x = (fx_ds * (x / denom) + cx_ds).astype(np.float32)
    map_y = (fy_ds * (y / denom) + cy_ds).astype(np.float32)
    intrinsics = {
        "fx": float(f_pin),
        "fy": float(f_pin),
        "cx": float(cx_pin),
        "cy": float(cy_pin),
        "width": int(out_w),
        "height": int(out_h),
    }
    return map_x, map_y, intrinsics


def extract_clip(
    mcap_path: str,
    output_mp4: str,
    start_frame: int,
    end_frame: int,
    camera_topic: str = "/robot0/sensor/camera2/compressed",
    info_topic: str = "/robot0/sensor/camera2/camera_info",
    out_w: int = 1280,
    out_h: int = 960,
    hfov_deg: float = 95.0,
    fps: float = 30.0,
    undistort_ds: bool = True,
    preview_png: str | None = None,
) -> dict:
    mcap_p = Path(mcap_path)
    out_p = Path(output_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cam_info: dict | None = None
    annotation: dict | None = None

    with tempfile.TemporaryDirectory(prefix="mcap_extract_") as tmpdir:
        h264_path = Path(tmpdir) / "stream.h264"
        n_packets = 0
        with h264_path.open("wb") as h264_f:
            for msg in read_protobuf_messages(
                str(mcap_p),
                topics=[camera_topic, info_topic, "/robot0/annotation_v2"],
            ):
                if msg.topic == info_topic and cam_info is None:
                    cam_info = MessageToDict(msg.proto_msg)
                elif msg.topic == "/robot0/annotation_v2" and annotation is None:
                    annotation = MessageToDict(msg.proto_msg)
                elif msg.topic == camera_topic:
                    # We write packets from frame 0 through end_frame+5 so H.264
                    # decoding always starts from an IDR keyframe and hits exact
                    # frame indices without keyframe drift.
                    if n_packets <= end_frame + 10:
                        h264_f.write(msg.proto_msg.data)
                    n_packets += 1
                    if n_packets > end_frame + 10 and cam_info is not None and annotation is not None:
                        break

        if cam_info is None:
            raise RuntimeError(f"Missing {info_topic} in {mcap_p}")

        # Decode H.264 into a temporary raw MP4 or directly iterate via OpenCV/ffmpeg
        raw_mp4 = Path(tmpdir) / "raw.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(h264_path),
                "-c",
                "copy",
                str(raw_mp4),
            ],
            check=True,
        )

        map_x = map_y = None
        pinhole_intrinsics = None
        if undistort_ds and cam_info.get("distortionModel") == "ds":
            map_x, map_y, pinhole_intrinsics = build_double_sphere_remap(
                cam_info["D"], out_w=out_w, out_h=out_h, hfov_deg=hfov_deg
            )
        else:
            out_w = int(cam_info["width"])
            out_h = int(cam_info["height"])

        cap = cv2.VideoCapture(str(raw_mp4))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open decoded video {raw_mp4}")

        # Pipe BGR frames directly into ffmpeg libx264 for clean yuv420p MP4
        ffmpeg_proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_p),
            ],
            stdin=subprocess.PIPE,
        )

        frame_idx = 0
        written = 0
        preview_frames: list[np.ndarray] = []
        target_len = max(1, end_frame - start_frame)
        sample_offsets = {
            0,
            target_len // 3,
            (2 * target_len) // 3,
            target_len - 1,
        }

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx >= end_frame:
                    break
                if frame_idx >= start_frame:
                    if map_x is not None and map_y is not None:
                        out_frame = cv2.remap(
                            frame,
                            map_x,
                            map_y,
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                        )
                    else:
                        out_frame = frame
                    assert ffmpeg_proc.stdin is not None
                    ffmpeg_proc.stdin.write(out_frame.tobytes())
                    if preview_png and written in sample_offsets:
                        # Annotate frame index in corner for quick visual inspection
                        vis = out_frame.copy()
                        cv2.putText(
                            vis,
                            f"clip_f={written} (src={frame_idx})",
                            (20, 48),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 255, 0),
                            3,
                        )
                        preview_frames.append(cv2.resize(vis, (640, int(640 * out_h / out_w))))
                    written += 1
                frame_idx += 1
        finally:
            cap.release()
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.close()
            rc = ffmpeg_proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg encoding failed with exit code {rc}")

        if preview_png and preview_frames:
            while len(preview_frames) < 4:
                preview_frames.append(preview_frames[-1])
            top = np.hstack(preview_frames[:2])
            bot = np.hstack(preview_frames[2:4])
            grid = np.vstack([top, bot])
            Path(preview_png).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(preview_png, grid)

    meta = {
        "source_mcap": str(mcap_p),
        "output_mp4": str(out_p),
        "camera_topic": camera_topic,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "written_frames": written,
        "fps": fps,
        "undistort_ds": undistort_ds,
        "pinhole_intrinsics": pinhole_intrinsics,
        "camera_info": cam_info,
    }
    meta_path = out_p.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Extracted {written} frames ({start_frame}..{end_frame}) -> {out_p}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mcap", required=True)
    p.add_argument("--output_mp4", required=True)
    p.add_argument("--start_frame", type=int, required=True)
    p.add_argument("--end_frame", type=int, required=True)
    p.add_argument("--out_w", type=int, default=1280)
    p.add_argument("--out_h", type=int, default=960)
    p.add_argument("--hfov_deg", type=float, default=95.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--no_undistort", action="store_true")
    p.add_argument("--preview_png", default=None)
    args = p.parse_args()
    extract_clip(
        mcap_path=args.mcap,
        output_mp4=args.output_mp4,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        out_w=args.out_w,
        out_h=args.out_h,
        hfov_deg=args.hfov_deg,
        fps=args.fps,
        undistort_ds=not args.no_undistort,
        preview_png=args.preview_png,
    )


if __name__ == "__main__":
    main()
