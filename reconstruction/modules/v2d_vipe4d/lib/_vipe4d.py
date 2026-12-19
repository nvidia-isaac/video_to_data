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

import json
import logging
import os
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d

logger = logging.getLogger(__name__)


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


def _static_mask_loader(folder: str | None) -> Callable[[int], np.ndarray | None] | None:
    if folder is None:
        return None

    def _load(frame_idx: int) -> np.ndarray | None:
        for ext in (".png", ".jpg", ".jpeg", ".npy"):
            path = os.path.join(folder, f"{frame_idx:06d}{ext}")
            if not os.path.exists(path):
                continue
            if ext == ".npy":
                return np.asarray(np.load(path)) > 0
            return np.asarray(Image.open(path).convert("L")) > 0
        return None

    return _load


def solve_global_scale_detailed(
    frame_indices: list[int],
    vipe_depths: list[np.ndarray],
    static_masks: list[np.ndarray | None],
    ref_depth_loader: Callable[[int], np.ndarray | None],
    *,
    external_static_mask_loader: Callable[[int], np.ndarray | None] | None = None,
    min_pixels: int = 64,
) -> tuple[float, dict[str, Any]]:
    """Compute a robust global scale mapping ViPE4D depth -> reference metric depth.

    Combines ViPE4D's internal static mask with an optional external static mask
    loader (e.g. from SAM person/arm/hand exclusion) via logical AND so dynamic
    foreground does not bias the scale estimate. When external exclusion is
    specified, never fall back to a foreground-only scale.

    Returns ``(scale, details)`` where ``details["scale_aligned"]`` is ``False``
    whenever no frame had at least ``min_pixels`` valid depth overlap.
    """
    per_frame_scales: list[float] = []
    missing_vipe_frames = 0
    missing_ref_frames = 0
    insufficient_overlap_frames = 0

    for frame_idx, v_depth, s_mask in zip(frame_indices, vipe_depths, static_masks):
        ref = ref_depth_loader(frame_idx)
        if ref is None:
            missing_ref_frames += 1
            continue
        if v_depth is None or not np.any(np.isfinite(v_depth) & (v_depth > 1e-3)):
            missing_vipe_frames += 1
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

        combined_static: np.ndarray | None = None
        if s_mask is not None:
            mask_u8 = s_mask.astype(np.uint8)
            if mask_u8.shape[:2] != (ref_h, ref_w):
                mask_u8 = cv2.resize(mask_u8, (ref_w, ref_h), interpolation=cv2.INTER_NEAREST)
            combined_static = mask_u8 > 0

        if external_static_mask_loader is not None:
            ext_mask = external_static_mask_loader(frame_idx)
            if ext_mask is not None:
                ext_u8 = np.asarray(ext_mask).astype(np.uint8)
                if ext_u8.shape[:2] != (ref_h, ref_w):
                    ext_u8 = cv2.resize(ext_u8, (ref_w, ref_h), interpolation=cv2.INTER_NEAREST)
                ext_bool = ext_u8 > 0
                combined_static = ext_bool if combined_static is None else (combined_static & ext_bool)

        if combined_static is not None:
            static_valid = base_valid & combined_static
            if external_static_mask_loader is not None or int(static_valid.sum()) >= min_pixels:
                valid = static_valid

        if int(valid.sum()) < min_pixels:
            insufficient_overlap_frames += 1
            continue
        ratios = ref[valid] / depth_resized[valid]
        ratio = float(np.median(ratios))
        if np.isfinite(ratio) and ratio > 0:
            per_frame_scales.append(ratio)

    if not per_frame_scales:
        if missing_vipe_frames == len(frame_indices) and frame_indices:
            reason = "missing_vipe_metric_depth"
        elif missing_ref_frames == len(frame_indices) and frame_indices:
            reason = "missing_reference_depth"
        else:
            reason = "insufficient_valid_overlap"
        return 1.0, {
            "scale_aligned": False,
            "scale": 1.0,
            "valid_frames": 0,
            "total_frames": len(frame_indices),
            "missing_vipe_frames": missing_vipe_frames,
            "missing_ref_frames": missing_ref_frames,
            "insufficient_overlap_frames": insufficient_overlap_frames,
            "min_pixels": int(min_pixels),
            "reason": reason,
        }

    scale = float(np.median(per_frame_scales))
    return scale, {
        "scale_aligned": True,
        "scale": scale,
        "valid_frames": len(per_frame_scales),
        "total_frames": len(frame_indices),
        "missing_vipe_frames": missing_vipe_frames,
        "missing_ref_frames": missing_ref_frames,
        "insufficient_overlap_frames": insufficient_overlap_frames,
        "min_pixels": int(min_pixels),
        "reason": None,
    }


def solve_global_scale(
    frame_indices: list[int],
    vipe_depths: list[np.ndarray],
    static_masks: list[np.ndarray | None],
    ref_depth_loader: Callable[[int], np.ndarray | None],
    *,
    external_static_mask_loader: Callable[[int], np.ndarray | None] | None = None,
    min_pixels: int = 64,
    strict: bool = False,
) -> float:
    """Compute a robust global scale mapping ViPE4D depth -> reference metric depth.

    Prefers static pixels (where ViPE4D's dynamic probability < 0.5, optionally
    intersected with ``external_static_mask_loader``) so fast-moving egocentric
    hands and manipulated objects do not bias the scale estimate. External
    exclusion masks are strict even if fewer than ``min_pixels`` static pixels remain.
    """
    scale, info = solve_global_scale_detailed(
        frame_indices=frame_indices,
        vipe_depths=vipe_depths,
        static_masks=static_masks,
        ref_depth_loader=ref_depth_loader,
        external_static_mask_loader=external_static_mask_loader,
        min_pixels=min_pixels,
    )
    if not info["scale_aligned"]:
        msg = (
            f"ViPE4D global scale alignment failed ({info['reason']}): "
            f"0/{info['total_frames']} frames met min_pixels={min_pixels}."
        )
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return scale


def apply_translation_scale(c2w: np.ndarray, scale: float) -> np.ndarray:
    """Scale camera-to-world translations about the first frame."""
    scaled = np.asarray(c2w, dtype=np.float64).copy()
    if len(scaled) == 0 or scale == 1.0:
        return scaled
    origin = scaled[0, :3, 3].copy()
    scaled[:, :3, 3] = origin + (scaled[:, :3, 3] - origin) * float(scale)
    return scaled


def _scale_intrinsics_to_hw(
    intrinsics: CameraIntrinsics, target_hw: tuple[int, int]
) -> CameraIntrinsics:
    tgt_h, tgt_w = int(target_hw[0]), int(target_hw[1])
    if tgt_h <= 0 or tgt_w <= 0:
        return intrinsics
    if intrinsics.width == tgt_w and intrinsics.height == tgt_h:
        return intrinsics
    return intrinsics.resized(tgt_w, tgt_h)


def _prepare_prior(prior, calibration, frame_ids, load_static):
    """Called after Pi4, immediately before ViPE's +0.5 conversion and dense BA."""
    n, h, w = prior.depth.shape
    if load_static is not None:
        if len(frame_ids) != n:
            raise ValueError("Static mask frame IDs and ViPE prior length disagree")
        # Keep Pi4's predictions for pixels outside the explicit exclusions.
        prior.dynamic = prior.dynamic.copy()
        # ViPE's camera fallback checks the cached track probabilities separately.
        prior.tracks_dynamic = prior.tracks_dynamic.copy()
        for i, frame_id in enumerate(frame_ids):
            static = load_static(frame_id)
            if static is not None:
                dynamic = cv2.resize((~static).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
                prior.dynamic[i][dynamic > 0] = 1.
                u, v = prior.tracks_2d[i].T
                inside = (u >= 0) & (v >= 0) & (u <= w-1) & (v <= h-1)
                x, y = np.rint(prior.tracks_2d[i, inside]).astype(int).T
                excluded = np.flatnonzero(inside)[dynamic[y, x] > 0]
                prior.tracks_dynamic[i, excluded] = 1.
    if calibration is None:
        return prior.shared_intrinsics()
    k = calibration.resized(w, h)
    return np.array([k.fx, k.fy, k.cx, k.cy], dtype=np.float32)


def _static_observations(prior, calibration):
    """Re-index the first-frame grid in original image pixels after SAM exclusion."""
    _, h, w = prior.depth.shape
    pixels = prior.tracks_2d.astype(np.float64)
    u, v = pixels.transpose(2, 0, 1)
    visible = ((prior.tracks_visibility >= .5) & np.isfinite(pixels).all(-1)
               & (u >= 0) & (v >= 0) & (u <= w-1) & (v <= h-1))
    x, y = np.rint(np.where(visible[..., None], pixels, 0)).astype(int).transpose(2, 0, 1)
    dynamic = prior.dynamic[np.arange(len(x))[:, None], y, x]
    # A moved object must not become a static landmark when it comes to rest.
    static = (dynamic < .5) & (prior.tracks_dynamic < .5)
    keep = (visible.sum(axis=0) >= 4) & (~visible | static).all(axis=0)
    ratio = np.array([calibration.width / w, calibration.height / h])
    return (pixels[:, keep] + .5) * ratio - .5, visible[:, keep]


def _transfer_report(poses, k, observations):
    """Triangulate on even frames and measure transfer to odd frames at source resolution.

    This tests the exported poses against Pi4 tracks; it is not ground truth.
    Exclude ill-conditioned rays, e.g. a stationary camera or pure rotation.
    """
    xy, visible = observations
    report = {"tracks": 0, "samples": 0, "p50_px": None, "p95_px": None}
    if not xy.shape[1] or len(poses) < 4:
        return report
    fit = visible & (np.arange(len(poses))[:, None] % 2 == 0)
    uv = np.where(fit[..., None], xy, 0.)
    rays = np.concatenate([(uv - [k.cx, k.cy]) / [k.fx, k.fy], np.ones_like(uv[..., :1])], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = np.einsum("tij,tnj->tni", poses[:, :3, :3], rays)
    centers = poses[:, :3, 3]
    # Sum perpendicular distances to unit world rays without forming T*N*3*3 matrices.
    lhs = fit.sum(0)[:, None, None] * np.eye(3) - np.einsum("tn,tni,tnj->nij", fit, rays, rays)
    rhs = fit.T @ centers - np.einsum("tn,tni->ni", fit * np.einsum("tni,ti->tn", rays, centers), rays)
    eig = np.linalg.eigvalsh(lhs)
    good = (fit.sum(0) >= 2) & (eig[:, 0] > 1e-5 * eig[:, 2])
    if not good.any():
        return report
    world = np.linalg.solve(lhs[good], rhs[good, :, None])[..., 0]
    ti, point = np.nonzero((visible & ~fit)[:, good])
    if len(ti):
        local = np.einsum("tji,tj->ti", poses[ti, :3, :3], world[point] - centers[ti])
        proj = local[:, :2] / local[:, 2:].clip(1e-8) * [k.fx, k.fy] + [k.cx, k.cy]
        errors = np.linalg.norm(proj - xy[:, good][ti, point], axis=-1)
        errors = np.where(local[:, 2] > 0, errors, np.hypot(k.width, k.height))
        report.update(tracks=int(np.unique(point).size), samples=len(ti),
                      p50_px=float(np.median(errors)), p95_px=float(np.percentile(errors, 95)))
    return report


def _validate_calibration(calibration, estimates, n):
    """Reject mismatched Pi4 fallback cameras before publishing any poses."""
    if len(estimates) != n or not n:
        raise ValueError("ViPE4D did not return one calibrated camera per frame")
    for i, actual in enumerate(estimates):
        expected = calibration.resized(actual.width, actual.height)
        if not np.allclose(actual.to_matrix(), expected.to_matrix(), atol=0.01, rtol=1e-5):
            raise ValueError(
                f"ViPE4D returned incompatible intrinsics at frame {i}. "
                "Check fixed-K BA and the Pi4 fallback before exporting metric poses."
            )


def _extract_frame_intrinsics(
    frame: Any,
    source_hw: tuple[int, int] | None = None,
) -> CameraIntrinsics | None:
    raw = getattr(frame, "intrinsics", None)
    if raw is None:
        return None
    if hasattr(raw, "detach"):
        arr = raw.detach().cpu().numpy().astype(np.float64).reshape(-1)
    else:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return None

    frame_hw: tuple[int, int] | None = None
    if hasattr(frame, "size") and callable(frame.size):
        sz = frame.size()
        if sz is not None and len(sz) == 2:
            frame_hw = (int(sz[0]), int(sz[1]))
    if frame_hw is None:
        frame_hw = source_hw
    if frame_hw is None:
        return None

    intr = CameraIntrinsics(
        fx=float(arr[0]),
        fy=float(arr[1]),
        cx=float(arr[2]),
        cy=float(arr[3]),
        width=int(frame_hw[1]),
        height=int(frame_hw[0]),
    )
    if source_hw is not None:
        intr = _scale_intrinsics_to_hw(intr, source_hw)
    return intr


def build_intrinsics_report(
    input_intrinsics: CameraIntrinsics | None,
    estimated_intrinsics: CameraIntrinsics | None,
    *,
    output_intrinsics_path: str | None = None,
    scale_alignment: dict[str, Any] | None = None,
    drift_warn_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare known input intrinsics against ViPE4D-estimated intrinsics."""
    fx_drift_rel: float | None = None
    fy_drift_rel: float | None = None
    max_drift_rel: float | None = None
    drift_warning = False

    if input_intrinsics is not None and estimated_intrinsics is not None:
        ref = _scale_intrinsics_to_hw(
            input_intrinsics,
            (estimated_intrinsics.height, estimated_intrinsics.width),
        )
        if ref.fx > 0:
            fx_drift_rel = abs(float(estimated_intrinsics.fx) - float(ref.fx)) / float(ref.fx)
        if ref.fy > 0:
            fy_drift_rel = abs(float(estimated_intrinsics.fy) - float(ref.fy)) / float(ref.fy)
        drifts = [d for d in (fx_drift_rel, fy_drift_rel) if d is not None]
        if drifts:
            max_drift_rel = max(drifts)
            drift_warning = max_drift_rel > drift_warn_threshold

    return {
        "input_intrinsics": input_intrinsics.to_dict() if input_intrinsics is not None else None,
        "estimated_intrinsics": (
            estimated_intrinsics.to_dict() if estimated_intrinsics is not None else None
        ),
        "output_intrinsics_path": output_intrinsics_path,
        "focal_drift_fx_rel": fx_drift_rel,
        "focal_drift_fy_rel": fy_drift_rel,
        "focal_drift_max_rel": max_drift_rel,
        "focal_drift_warn_threshold": float(drift_warn_threshold),
        "focal_drift_warning": drift_warning,
        "scale_alignment": scale_alignment,
    }


def _load_known_intrinsics(
    input_intrinsics_path: str | None = None,
    input_intrinsics_folder: str | None = None,
) -> CameraIntrinsics | None:
    if input_intrinsics_path is not None:
        return CameraIntrinsics.load(input_intrinsics_path)
    if input_intrinsics_folder is not None and os.path.isdir(input_intrinsics_folder):
        json_files = sorted(Path(input_intrinsics_folder).glob("*.json"))
        if json_files:
            loaded = [CameraIntrinsics.load(str(p)) for p in json_files]
            return CameraIntrinsics(
                fx=float(np.median([k.fx for k in loaded])),
                fy=float(np.median([k.fy for k in loaded])),
                cx=float(np.median([k.cx for k in loaded])),
                cy=float(np.median([k.cy for k in loaded])),
                width=int(loaded[0].width),
                height=int(loaded[0].height),
            )
    return None


def _make_known_intrinsics_processor(known_intrinsics: CameraIntrinsics):
    """Build a ViPE StreamProcessor injecting known pinhole intrinsics onto each frame."""
    import torch

    try:
        from vipe.streams.base import StreamProcessor
    except Exception:
        StreamProcessor = object  # type: ignore[misc,assignment]

    try:
        from vipe.utils.cameras import CameraType

        pinhole_type = CameraType.PINHOLE
    except Exception:
        pinhole_type = None

    class _KnownIntrinsicsProcessor(StreamProcessor):  # type: ignore[misc]
        def __init__(self, intr: CameraIntrinsics) -> None:
            self._intr = intr

        def update_attributes(self, attributes):
            return attributes

        def __call__(self, frame_idx: int, frame):
            del frame_idx
            frame_hw = frame.size() if hasattr(frame, "size") and callable(frame.size) else (
                self._intr.height,
                self._intr.width,
            )
            scaled = _scale_intrinsics_to_hw(self._intr, (int(frame_hw[0]), int(frame_hw[1])))
            frame.intrinsics = torch.tensor(
                [scaled.fx, scaled.fy, scaled.cx, scaled.cy],
                dtype=torch.float32,
            )
            if pinhole_type is not None:
                frame.camera_type = pinhole_type
            return frame

    return _KnownIntrinsicsProcessor(known_intrinsics)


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
            raw_depth = np.asarray(depth, dtype=np.float32) * float(scale)
            valid = np.isfinite(raw_depth) & (raw_depth > 0.0)
            safe_depth = np.where(valid, raw_depth, 0.0).astype(np.float32)
            if source_hw is not None and safe_depth.shape[:2] != source_hw:
                tgt_h, tgt_w = source_hw
                safe_depth = cv2.resize(
                    safe_depth, (tgt_w, tgt_h), interpolation=cv2.INTER_LINEAR
                )
                valid = (
                    cv2.resize(
                        valid.astype(np.uint8),
                        (tgt_w, tgt_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            # DepthImage encodes +inf as uint16 0 (invalid) and 0.0 as 65535 (0 m).
            out_depth = np.where(
                valid & np.isfinite(safe_depth) & (safe_depth > 0.0),
                safe_depth,
                np.inf,
            ).astype(np.float32)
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
    input_intrinsics_path: str | None = None,
    input_intrinsics_folder: str | None = None,
    output_intrinsics_path: str | None = None,
    align_to_depth_folder: str | None = None,
    static_masks_dir: str | None = None,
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
) -> dict[str, Any]:
    """Run NVIDIA ViPE4D on a ``vipe.streams.base.VideoStream`` and export outputs."""
    import torch
    from vipe.config import parse_typed_config
    from vipe.pipeline import make_pipeline
    from vipe.streams.base import ProcessedVideoStream

    pi4_weights, torch_hub_dir = resolve_weights(weights_path)
    if torch_hub_dir is not None:
        os.makedirs(torch_hub_dir, exist_ok=True)
        torch.hub.set_dir(torch_hub_dir)

    known_intrinsics = _load_known_intrinsics(
        input_intrinsics_path=input_intrinsics_path,
        input_intrinsics_folder=input_intrinsics_folder,
    )
    processors = (
        [_make_known_intrinsics_processor(known_intrinsics)]
        if known_intrinsics is not None
        else []
    )
    if known_intrinsics is not None:
        print(
            f"[vipe4d] injecting known pinhole intrinsics "
            f"(fx={known_intrinsics.fx:.2f}, fy={known_intrinsics.fy:.2f}, "
            f"cx={known_intrinsics.cx:.2f}, cy={known_intrinsics.cy:.2f})"
        )

    cached_stream = ProcessedVideoStream(video_stream, processors).cache(
        desc="Reading input stream"
    )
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
        # The fixed camera is shared by the hand/depth anchor and every downstream
        # stage. A fallback to Pi4's independently estimated K breaks this contract.
        if known_intrinsics is not None:
            overrides.append("pipeline.slam.optimize_intrinsics=false")
        if pi4_weights is not None:
            overrides.append(f"pipeline.prior.pi4.weights={pi4_weights}")
        if os.environ.get("PI4_PYTHON"):
            overrides.append(f"pipeline.prior.pi4.python={os.environ['PI4_PYTHON']}")
        if os.environ.get("PI4_ROOT"):
            overrides.append(f"pipeline.prior.pi4.root={os.environ['PI4_ROOT']}")

        cfg = parse_typed_config("default", hydra_args=overrides)
        pipeline = make_pipeline(cfg.pipeline)
        pipeline.return_output_streams = True
        observations = None
        if known_intrinsics is not None or static_masks_dir is not None:
            if not hasattr(pipeline, "v2d_prepare_prior"):
                raise RuntimeError(
                    "ViPE4D is missing the calibration hook. Rebuild v2d_vipe4d or run "
                    "python -m v2d.vipe4d.lib.apply_calibration_patch /path/to/vipe"
                )
            frame_ids = []
            if static_masks_dir is not None:
                raw_ids = [int(f.raw_frame_idx) for f in cached_stream]
                frame_ids = (frame_idx_resolver.resolve_all(raw_ids)
                             if hasattr(frame_idx_resolver, "resolve_all")
                             else [frame_idx_resolver(i) for i in raw_ids])

            def prepare_prior(prior):
                nonlocal observations
                params = _prepare_prior(prior, known_intrinsics, frame_ids, _static_mask_loader(static_masks_dir))
                if known_intrinsics is not None:
                    observations = _static_observations(prior, known_intrinsics)
                return params

            pipeline.v2d_prepare_prior = prepare_prior

        result = pipeline.run(cached_stream)
        if not result.output_streams:
            raise RuntimeError("ViPE4D pipeline produced no output stream")
        output_stream = result.output_streams[0]

        raw_frame_indices: list[int] = []
        poses_list: list[np.ndarray] = []
        vipe_depths: list[np.ndarray] = []
        static_masks: list[np.ndarray | None] = []
        est_intrinsics_list: list[CameraIntrinsics] = []

        for frame in output_stream:
            if frame.pose is None:
                raise RuntimeError(f"ViPE4D produced no pose for frame {frame.raw_frame_idx}")
            raw_frame_indices.append(int(frame.raw_frame_idx))
            poses_list.append(frame.pose.matrix().detach().cpu().numpy().astype(np.float64))
            if frame.metric_depth is not None:
                vipe_depths.append(frame.metric_depth.detach().cpu().numpy().astype(np.float32))
            else:
                vipe_depths.append(np.full(frame.size(), np.inf, dtype=np.float32))
            if frame.mask is not None:
                static_masks.append(frame.mask.detach().cpu().numpy().astype(bool))
            else:
                static_masks.append(None)
            frame_intr = _extract_frame_intrinsics(frame, source_hw=source_hw)
            if frame_intr is not None:
                est_intrinsics_list.append(frame_intr)

        if hasattr(frame_idx_resolver, "resolve_all"):
            frame_indices = [int(i) for i in frame_idx_resolver.resolve_all(raw_frame_indices)]
        else:
            frame_indices = [int(frame_idx_resolver(raw_idx)) for raw_idx in raw_frame_indices]

        if known_intrinsics is not None:
            _validate_calibration(known_intrinsics, est_intrinsics_list, len(frame_indices))
        estimated_intrinsics: CameraIntrinsics | None = None
        if est_intrinsics_list:
            estimated_intrinsics = CameraIntrinsics(
                fx=float(np.median([k.fx for k in est_intrinsics_list])),
                fy=float(np.median([k.fy for k in est_intrinsics_list])),
                cx=float(np.median([k.cx for k in est_intrinsics_list])),
                cy=float(np.median([k.cy for k in est_intrinsics_list])),
                width=int(est_intrinsics_list[0].width),
                height=int(est_intrinsics_list[0].height),
            )

        c2w = np.stack(poses_list, axis=0)
        scale = 1.0
        scale_info: dict[str, Any] = {
            "requested": align_to_depth_folder is not None,
            "scale_aligned": False,
            "scale": 1.0,
            "valid_frames": 0,
            "total_frames": len(frame_indices),
            "used_external_static_masks": static_masks_dir is not None,
            "reason": None if align_to_depth_folder is None else "not_run",
        }
        if align_to_depth_folder is not None:
            scale, detailed = solve_global_scale_detailed(
                frame_indices=frame_indices,
                vipe_depths=vipe_depths,
                static_masks=static_masks,
                ref_depth_loader=_depth_loader(align_to_depth_folder),
                external_static_mask_loader=_static_mask_loader(static_masks_dir),
            )
            scale_info.update(detailed)
            if not detailed["scale_aligned"]:
                msg = (
                    f"[vipe4d] WARNING: global scale alignment requested against "
                    f"{align_to_depth_folder} but failed ({detailed['reason']}); "
                    f"leaving scale=1.0 (scale_aligned=False)."
                )
                logger.warning(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                print(msg)
            else:
                if scale != 1.0:
                    print(
                        f"[vipe4d] applying global scale {scale:.6f} from reference depth "
                        f"({detailed['valid_frames']}/{detailed['total_frames']} frames, static-masked)"
                    )
                c2w = apply_translation_scale(c2w, scale)

        if not np.all(np.isfinite(c2w)):
            raise ValueError("Non-finite ViPE4D camera poses")
        transfer = (_transfer_report(c2w, known_intrinsics, observations)
                    if observations is not None else None)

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

        export_intrinsics = estimated_intrinsics or known_intrinsics
        if output_intrinsics_path is not None and export_intrinsics is not None:
            os.makedirs(
                os.path.dirname(os.path.abspath(output_intrinsics_path)) or ".",
                exist_ok=True,
            )
            export_intrinsics.save(output_intrinsics_path)
            print(f"[vipe4d] wrote intrinsics to {output_intrinsics_path}")

        report = build_intrinsics_report(
            known_intrinsics,
            estimated_intrinsics,
            output_intrinsics_path=output_intrinsics_path,
            scale_alignment=scale_info,
        )
        report["static_track_transfer"] = transfer
        report["fixed_intrinsics"] = known_intrinsics is not None
        if report["focal_drift_warning"]:
            msg = (
                f"[vipe4d] WARNING: estimated focal length drifted by "
                f"{report['focal_drift_max_rel'] * 100.0:.2f}% from input intrinsics "
                f"(fx_rel={report['focal_drift_fx_rel']}, fy_rel={report['focal_drift_fy_rel']})."
            )
            logger.warning(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(msg)

        report_path = os.path.join(poses_folder, "slam_intrinsics_report.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"[vipe4d] wrote {len(frame_indices)} poses to {poses_folder}")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
