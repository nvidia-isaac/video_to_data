# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Internal ViPE4D driver shared by ``video_to_slam`` and ``image_list_to_slam``.

Runs NVIDIA's ViPE4D pipeline (feed-forward 4D prior such as Pi4 + dense bundle
adjustment with dynamic-mask handling), optionally aligns global translation
scale to an external metric depth folder (e.g. MoGe) on static pixels only, and
writes outputs in the standard ``v2d`` formats:

  - ``poses_folder/<frame_idx:06d>.json`` — ``Transform3d`` (camera-to-world, OpenCV frame)
  - ``trajectory_path``                    — optional TUM trajectory ``idx tx ty tz qx qy qz qw``
  - ``depth_folder/<frame_idx:06d>.png``   — optional scaled dense depth PNGs
  - ``artifacts_dir/``                     — optional native ViPE4D artifacts (pose/depth/mask/track)
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from v2d.common.datatypes import DepthImage, Transform3d


def resolve_weights(weights_path: str | None) -> tuple[str | None, str | None]:
    """Resolve ``(pi4_weights, torch_hub_dir)`` from a local ``weights_path``.

    Supports the standard layout written by ``download_weights.py``:
        <weights_path>/pi4/model.safetensors
        <weights_path>/droid_slam/droid.pth
    as well as pointing directly at a ``.safetensors`` file or a directory
    containing ``model.safetensors`` / ``torch/hub/droid_slam/droid.pth``.
    """
    pi4_weights: str | None = os.environ.get("PI4_CHECKPOINT") or None
    torch_hub_dir: str | None = None

    if not weights_path:
        return pi4_weights, torch_hub_dir

    root = Path(weights_path).expanduser().resolve()
    if root.is_file():
        return str(root), None

    for candidate in (root / "pi4" / "model.safetensors", root / "model.safetensors"):
        if candidate.is_file():
            pi4_weights = str(candidate)
            break

    if (root / "droid_slam" / "droid.pth").is_file():
        torch_hub_dir = str(root)
    elif (root / "torch" / "hub" / "droid_slam" / "droid.pth").is_file():
        torch_hub_dir = str(root / "torch" / "hub")
    elif root.is_dir():
        # Point torch.hub at weights_path so DroidNet caches droid.pth locally
        # instead of writing into a read-only $HOME inside containers.
        torch_hub_dir = str(root)

    return pi4_weights, torch_hub_dir


def solve_global_scale(
    frame_indices: list[int],
    vipe_depths: list[np.ndarray],
    static_masks: list[np.ndarray | None],
    ref_depth_loader: Callable[[int], np.ndarray | None],
    *,
    min_pixels: int = 64,
) -> float:
    """Compute a robust global scale mapping ViPE4D depth -> reference metric depth.

    Prefers static pixels (where ViPE4D's dynamic probability < 0.5) so fast-moving
    egocentric hands and manipulated objects do not bias the scale estimate. Falls
    back to all valid pixels on a frame if fewer than ``min_pixels`` static pixels
    overlap with valid reference depth.
    """
    per_frame_scales: list[float] = []
    for frame_idx, v_depth, s_mask in zip(frame_indices, vipe_depths, static_masks):
        ref = ref_depth_loader(frame_idx)
        if ref is None:
            continue
        ref_h, ref_w = ref.shape[:2]
        depth_resized = (
            cv2.resize(v_depth, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
            if v_depth.shape[:2] != (ref_h, ref_w)
            else v_depth
        )
        base_valid = (
            np.isfinite(depth_resized)
            & (depth_resized > 1e-3)
            & np.isfinite(ref)
            & (ref > 1e-3)
        )
        valid = base_valid
        if s_mask is not None:
            mask_u8 = s_mask.astype(np.uint8)
            if mask_u8.shape[:2] != (ref_h, ref_w):
                mask_u8 = cv2.resize(mask_u8, (ref_w, ref_h), interpolation=cv2.INTER_NEAREST)
            static_valid = base_valid & (mask_u8 > 0)
            if int(static_valid.sum()) >= min_pixels:
                valid = static_valid
        if int(valid.sum()) < min_pixels:
            continue
        ratios = ref[valid] / depth_resized[valid]
        ratio = float(np.median(ratios))
        if np.isfinite(ratio) and ratio > 0:
            per_frame_scales.append(ratio)

    if not per_frame_scales:
        return 1.0
    return float(np.median(per_frame_scales))


def apply_translation_scale(c2w: np.ndarray, scale: float) -> np.ndarray:
    """Scale camera-to-world translations about the first frame."""
    scaled = np.asarray(c2w, dtype=np.float64).copy()
    if len(scaled) == 0 or scale == 1.0:
        return scaled
    origin = scaled[0, :3, 3].copy()
    scaled[:, :3, 3] = origin + (scaled[:, :3, 3] - origin) * float(scale)
    return scaled


def write_slam_outputs(
    frame_indices: list[int],
    c2w_poses: np.ndarray,
    poses_folder: str,
    *,
    trajectory_path: str | None = None,
    depth_folder: str | None = None,
    vipe_depths: list[np.ndarray] | None = None,
    source_hw: tuple[int, int] | None = None,
    scale: float = 1.0,
) -> None:
    """Write ``Transform3d`` JSONs, optional TUM trajectory, and optional depth PNGs."""
    os.makedirs(poses_folder, exist_ok=True)

    for row_i, frame_idx in enumerate(frame_indices):
        M = np.asarray(c2w_poses[row_i], dtype=np.float64)
        Transform3d.from_matrix(M).save(
            os.path.join(poses_folder, f"{frame_idx:06d}.json")
        )

    if trajectory_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(trajectory_path)) or ".", exist_ok=True)
        with open(trajectory_path, "w") as f:
            for row_i, frame_idx in enumerate(frame_indices):
                M = np.asarray(c2w_poses[row_i], dtype=np.float64)
                tx, ty, tz = M[:3, 3].tolist()
                qx, qy, qz, qw = Rotation.from_matrix(M[:3, :3]).as_quat().tolist()
                f.write(f"{frame_idx} {tx} {ty} {tz} {qx} {qy} {qz} {qw}\n")

    if depth_folder is not None and vipe_depths is not None:
        os.makedirs(depth_folder, exist_ok=True)
        for frame_idx, depth in zip(frame_indices, vipe_depths):
            out_depth = np.asarray(depth, dtype=np.float32) * float(scale)
            if source_hw is not None and out_depth.shape[:2] != source_hw:
                tgt_h, tgt_w = source_hw
                out_depth = cv2.resize(out_depth, (tgt_w, tgt_h), interpolation=cv2.INTER_LINEAR)
            out_depth = np.where(np.isfinite(out_depth) & (out_depth > 0), out_depth, 0.0).astype(
                np.float32
            )
            DepthImage(depth=out_depth).to_pil_image().save(
                os.path.join(depth_folder, f"{frame_idx:06d}.png")
            )


def _depth_loader(folder: str | None) -> Callable[[int], np.ndarray | None]:
    def _load(frame_idx: int) -> np.ndarray | None:
        if folder is None:
            return None
        path = os.path.join(folder, f"{frame_idx:06d}.png")
        if not os.path.exists(path):
            return None
        return DepthImage.load(path).depth.astype(np.float32)

    return _load


def run_vipe4d_stream(
    video_stream,
    frame_idx_resolver: Callable[[int], int],
    poses_folder: str,
    *,
    weights_path: str | None = None,
    align_to_depth_folder: str | None = None,
    depth_folder: str | None = None,
    trajectory_path: str | None = None,
    artifacts_dir: str | None = None,
    source_hw: tuple[int, int] | None = None,
    prior_model: str = "pi4",
    image_size: int = 512,
    query_stride: int = 16,
    buffer_size: int = 1536,
    fallback: bool = True,
    save_tracks: bool = False,
) -> None:
    """Run NVIDIA ViPE4D on a ``vipe.streams.base.VideoStream`` and export outputs."""
    import torch
    from vipe.config import parse_typed_config
    from vipe.pipeline import make_pipeline
    from vipe.streams.base import ProcessedVideoStream

    pi4_weights, torch_hub_dir = resolve_weights(weights_path)
    if torch_hub_dir is not None:
        os.makedirs(torch_hub_dir, exist_ok=True)
        torch.hub.set_dir(torch_hub_dir)

    cached_stream = ProcessedVideoStream(video_stream, []).cache(desc="Reading input stream")
    if len(cached_stream) < 2:
        raise RuntimeError(f"ViPE4D requires at least 2 frames, got {len(cached_stream)}")

    persist_artifacts = artifacts_dir is not None
    tmp_ctx = tempfile.TemporaryDirectory(prefix="v2d_vipe4d_") if not persist_artifacts else None
    try:
        out_root = Path(artifacts_dir).resolve() if persist_artifacts else Path(tmp_ctx.name)
        out_root.mkdir(parents=True, exist_ok=True)

        overrides = [
            "pipeline=vipe4d",
            f"pipeline.prior.model={prior_model}",
            f"pipeline.prior.image_size={int(image_size)}",
            f"pipeline.prior.query_stride={int(query_stride)}",
            f"pipeline.slam.buffer={int(buffer_size)}",
            f"pipeline.fallback={'true' if fallback else 'false'}",
            f"pipeline.tracks={'true' if (save_tracks and persist_artifacts) else 'false'}",
            f"pipeline.output.path={out_root}",
            f"pipeline.output.save_artifacts={'true' if persist_artifacts else 'false'}",
            "pipeline.output.save_viz=false",
        ]
        if pi4_weights is not None:
            overrides.append(f"pipeline.prior.pi4.weights={pi4_weights}")
        if os.environ.get("PI4_PYTHON"):
            overrides.append(f"pipeline.prior.pi4.python={os.environ['PI4_PYTHON']}")
        if os.environ.get("PI4_ROOT"):
            overrides.append(f"pipeline.prior.pi4.root={os.environ['PI4_ROOT']}")

        cfg = parse_typed_config("default", hydra_args=overrides)
        pipeline = make_pipeline(cfg.pipeline)
        pipeline.return_output_streams = True

        result = pipeline.run(cached_stream)
        if not result.output_streams:
            raise RuntimeError("ViPE4D pipeline produced no output stream")
        output_stream = result.output_streams[0]

        frame_indices: list[int] = []
        poses_list: list[np.ndarray] = []
        vipe_depths: list[np.ndarray] = []
        static_masks: list[np.ndarray | None] = []

        for frame in output_stream:
            if frame.pose is None:
                raise RuntimeError(f"ViPE4D produced no pose for frame {frame.raw_frame_idx}")
            frame_indices.append(int(frame_idx_resolver(int(frame.raw_frame_idx))))
            poses_list.append(frame.pose.matrix().detach().cpu().numpy().astype(np.float64))
            if frame.metric_depth is not None:
                vipe_depths.append(frame.metric_depth.detach().cpu().numpy().astype(np.float32))
            else:
                vipe_depths.append(np.zeros(frame.size(), dtype=np.float32))
            if frame.mask is not None:
                static_masks.append(frame.mask.detach().cpu().numpy().astype(bool))
            else:
                static_masks.append(None)

        c2w = np.stack(poses_list, axis=0)
        scale = 1.0
        if align_to_depth_folder is not None:
            scale = solve_global_scale(
                frame_indices=frame_indices,
                vipe_depths=vipe_depths,
                static_masks=static_masks,
                ref_depth_loader=_depth_loader(align_to_depth_folder),
            )
            if scale != 1.0:
                print(
                    f"[vipe4d] applying global scale {scale:.6f} from reference depth "
                    f"(static-masked)"
                )
            c2w = apply_translation_scale(c2w, scale)

        write_slam_outputs(
            frame_indices=frame_indices,
            c2w_poses=c2w,
            poses_folder=poses_folder,
            trajectory_path=trajectory_path,
            depth_folder=depth_folder,
            vipe_depths=vipe_depths if depth_folder is not None else None,
            source_hw=source_hw,
            scale=scale,
        )
        print(f"[vipe4d] wrote {len(frame_indices)} poses to {poses_folder}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
