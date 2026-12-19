# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-view keyframe selection and object-frame camera conversion for GenIA.

Supports two complementary sources of multi-view observations in monocular HOI
videos:

1. **Pass 1 (static-object views)** — uses ViPE4D camera-to-world poses and
   MoGe-2 depth to verify frames where the target object has not moved yet
   (while the head/camera moves), filters out hand-occluded/clipped frames, and
   selects up to ``max_views`` well-separated views via farthest-point angular
   sampling.
2. **Pass 2 (Two-Pass tracked-object views)** — after Pass 1 + FoundationPose
   gives per-frame 6-DoF object-to-camera poses ``T_cam_obj(t)``, converts
   every tracked frame into an equivalent static-object camera pose anchored at
   ``reference_frame``:
       T_equiv_c2w(t) = T_ref_obj @ inv(T_t_obj)
   so frames where the hand picks up and rotates the object expose its sides
   and back to GenIA's multi-view reconstruction.
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d


def _transform3d_to_se3(tf: Transform3d) -> np.ndarray:
    """Convert a ``Transform3d`` to a rigid 4x4 SE(3) matrix (unit scale)."""
    q = np.asarray(tf.rotation, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    M[:3, 3] = np.asarray(tf.translation, dtype=np.float64).reshape(3)
    return M


def _load_pose_json(path: str | Path) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    try:
        return _transform3d_to_se3(Transform3d.load(str(path)))
    except Exception:
        return None


def _load_mask_bool(path: str | Path) -> np.ndarray | None:
    if not os.path.isfile(path):
        return None
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., -1] if arr.shape[-1] == 4 else arr.any(axis=-1)
    return arr != 0


def _iter_frame_paths(directory: str | Path, exts: tuple[str, ...]) -> dict[int, str]:
    out: dict[int, str] = {}
    if not directory or not os.path.isdir(directory):
        return out
    for ext in exts:
        for path in glob.glob(os.path.join(str(directory), f"*{ext}")):
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem.isdigit():
                out[int(stem)] = os.path.abspath(path)
    return out


def compute_mask_quality(
    obj_mask: np.ndarray,
    hand_masks: list[np.ndarray] | None = None,
    *,
    hand_dilate_px: int = 7,
    border_px: int = 2,
) -> dict[str, float]:
    """Compute area, image-border truncation ratio, and hand-occlusion ratio."""
    mask = obj_mask.astype(bool)
    area = int(mask.sum())
    if area == 0:
        return {"area": 0.0, "border_ratio": 1.0, "hand_occlusion_ratio": 1.0}

    h, w = mask.shape[:2]
    b = max(1, min(border_px, h // 2, w // 2))
    border = np.zeros_like(mask)
    border[:b, :] = True
    border[-b:, :] = True
    border[:, :b] = True
    border[:, -b:] = True
    border_ratio = float((mask & border).sum()) / float(area)

    hand_occ = 0.0
    if hand_masks:
        hand_union = np.zeros_like(mask)
        for hm in hand_masks:
            if hm is not None and hm.shape == mask.shape:
                hand_union |= hm.astype(bool)
        if hand_union.any():
            if hand_dilate_px > 0:
                struct = np.ones((2 * hand_dilate_px + 1, 2 * hand_dilate_px + 1), dtype=bool)
                hand_zone = binary_dilation(hand_union, structure=struct)
            else:
                hand_zone = hand_union
            hand_occ = float((mask & hand_zone).sum()) / float(area)

    return {
        "area": float(area),
        "border_ratio": border_ratio,
        "hand_occlusion_ratio": hand_occ,
    }


def estimate_object_center_world(
    obj_mask: np.ndarray,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    c2w: np.ndarray,
) -> np.ndarray | None:
    """Estimate robust 3D object center in world coordinates from mask + depth + c2w."""
    valid = obj_mask.astype(bool) & np.isfinite(depth) & (depth > 0.05) & (depth < 10.0)
    if int(valid.sum()) < 16:
        return None
    ys, xs = np.nonzero(valid)
    zs = depth[ys, xs].astype(np.float64)
    x_cam = (xs.astype(np.float64) - float(intrinsics.cx)) * zs / float(intrinsics.fx)
    y_cam = (ys.astype(np.float64) - float(intrinsics.cy)) * zs / float(intrinsics.fy)
    pts_cam = np.stack([x_cam, y_cam, zs], axis=-1)
    center_cam = np.median(pts_cam, axis=0)
    c2w_f = np.asarray(c2w, dtype=np.float64)
    return c2w_f[:3, :3] @ center_cam + c2w_f[:3, 3]


def object_pose_to_equiv_c2w(
    T_ref_obj: np.ndarray,
    T_t_obj: np.ndarray,
) -> np.ndarray:
    """Map frame ``t``'s object-to-camera pose into an equivalent camera-to-world pose.

    Anchored at ``reference_frame`` (world == reference camera):
        p_ref = T_ref_obj @ inv(T_t_obj) @ p_t = T_equiv_c2w(t) @ p_t

    For ``t == reference_frame``, returns the exact 4x4 identity matrix.
    """
    T_ref = np.asarray(T_ref_obj, dtype=np.float64)
    T_t = np.asarray(T_t_obj, dtype=np.float64)
    return T_ref @ np.linalg.inv(T_t)


def _unit_direction(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8 or not np.isfinite(norm):
        return None
    return vec / norm


def _angular_distance_deg(dir_a: np.ndarray, dir_b: np.ndarray) -> float:
    dot = float(np.clip(np.dot(dir_a, dir_b), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def _rotation_distance_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    trace = float(np.trace(R_a.T @ R_b))
    cos_val = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.degrees(math.acos(cos_val))


def _farthest_point_select(
    anchor_idx: int,
    candidates: list[dict[str, Any]],
    *,
    max_views: int,
    min_angle_deg: float,
    use_rotation_distance: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Greedy farthest-point view selection starting from ``anchor_idx``.

    Each candidate dict carries ``view_dir`` (unit 3-vector) and optionally
    ``rot_obj_cam`` (3x3 rotation) plus a tie-break ``quality`` score.
    Returns ``(selected_candidates, max_angle_from_anchor_deg)``.
    """
    anchor = next((c for c in candidates if c["frame_index"] == anchor_idx), None)
    if anchor is None:
        raise ValueError(f"Anchor frame {anchor_idx} missing from candidates")

    selected = [anchor]
    remaining = [c for c in candidates if c["frame_index"] != anchor_idx]

    def _dist(a: dict[str, Any], b: dict[str, Any]) -> float:
        d_dir = _angular_distance_deg(a["view_dir"], b["view_dir"])
        if use_rotation_distance and "rot_obj_cam" in a and "rot_obj_cam" in b:
            d_rot = _rotation_distance_deg(a["rot_obj_cam"], b["rot_obj_cam"])
            return max(d_dir, 0.5 * d_rot)
        return d_dir

    while len(selected) < max(1, int(max_views)) and remaining:
        best_cand = None
        best_score = -1.0
        best_min_dist = 0.0
        for cand in remaining:
            min_d = min(_dist(cand, s) for s in selected)
            if min_d < min_angle_deg:
                continue
            # Prefer angular diversity while mildly breaking ties by mask quality.
            score = min_d * (0.8 + 0.2 * float(cand.get("quality", 1.0)))
            if score > best_score:
                best_score = score
                best_cand = cand
                best_min_dist = min_d
        if best_cand is None or best_min_dist < min_angle_deg:
            break
        selected.append(best_cand)
        remaining = [c for c in remaining if c["frame_index"] != best_cand["frame_index"]]

    max_from_anchor = 0.0
    for s in selected[1:]:
        max_from_anchor = max(max_from_anchor, _dist(anchor, s))
    return selected, max_from_anchor


def _load_hand_masks_for_frame(
    hand_masks_dirs: list[str] | None,
    frame_idx: int,
) -> list[np.ndarray]:
    if not hand_masks_dirs:
        return []
    out: list[np.ndarray] = []
    fname = f"{frame_idx:06d}.png"
    for d in hand_masks_dirs:
        m = _load_mask_bool(os.path.join(d, fname))
        if m is not None:
            out.append(m)
    return out


def _load_depth_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            return arr[..., 2].astype(np.float32)
        return arr.astype(np.float32)
    if ext in {".tif", ".tiff"}:
        try:
            import tifffile  # noqa: PLC0415
            return tifffile.imread(path).astype(np.float32)
        except ImportError:
            return np.asarray(Image.open(path), dtype=np.float32)
    return DepthImage.load(path).depth.astype(np.float32)


def select_static_views(
    *,
    frames_dir: str,
    object_masks_dir: str,
    depth_dir: str,
    intrinsics_path: str,
    reference_frame: int,
    slam_poses_dir: str | None = None,
    hand_masks_dirs: list[str] | None = None,
    max_views: int = 6,
    min_angle_deg: float = 8.0,
    static_pos_thresh_m: float = 0.04,
    min_mask_pixels: int = 400,
    max_hand_occlusion_ratio: float = 0.12,
    max_border_ratio: float = 0.08,
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Select verified static-object views using ViPE4D SLAM poses + MoGe depth.

    Always includes ``reference_frame`` as View 0. Falls back cleanly to a
    1-view manifest when ``slam_poses_dir`` is absent or the camera has not
    moved enough while the object is stationary.
    """
    frame_paths = _iter_frame_paths(frames_dir, (".png", ".jpg", ".jpeg"))
    mask_paths = _iter_frame_paths(object_masks_dir, (".png",))
    depth_paths = _iter_frame_paths(depth_dir, (".png", ".npy", ".tiff", ".tif"))

    if reference_frame not in frame_paths or reference_frame not in mask_paths:
        raise FileNotFoundError(
            f"Reference frame {reference_frame} missing from frames_dir or object_masks_dir"
        )

    intrinsics = CameraIntrinsics.load(intrinsics_path)
    ref_entry = {
        "frame_index": int(reference_frame),
        "image_path": frame_paths[reference_frame],
        "mask_path": mask_paths[reference_frame],
        "depth_path": depth_paths.get(reference_frame),
        "c2w": np.eye(4, dtype=np.float32).tolist(),
    }

    if max_views <= 1 or not slam_poses_dir or not os.path.isdir(slam_poses_dir):
        return {
            "mode": "static_single",
            "reference_frame": int(reference_frame),
            "intrinsics_path": os.path.abspath(intrinsics_path),
            "views": [ref_entry],
            "metadata": {"max_angle_from_ref_deg": 0.0, "num_candidates": 1},
        }

    ref_c2w = _load_pose_json(os.path.join(slam_poses_dir, f"{reference_frame:06d}.json"))
    ref_mask = _load_mask_bool(mask_paths[reference_frame])
    ref_depth_path = depth_paths.get(reference_frame)
    if ref_c2w is None or ref_mask is None or ref_depth_path is None:
        return {
            "mode": "static_single",
            "reference_frame": int(reference_frame),
            "intrinsics_path": os.path.abspath(intrinsics_path),
            "views": [ref_entry],
            "metadata": {"max_angle_from_ref_deg": 0.0, "num_candidates": 1},
        }

    ref_depth = _load_depth_any(ref_depth_path)
    ref_obj_center = estimate_object_center_world(ref_mask, ref_depth, intrinsics, ref_c2w)
    # Estimate approximate visible object radius so front-surface median shift
    # during wide-baseline camera motion does not falsely reject static views.
    ref_valid = ref_mask & np.isfinite(ref_depth) & (ref_depth > 0.0)
    est_obj_radius = 0.0
    if np.any(ref_valid):
        ys_r, xs_r = np.nonzero(ref_valid)
        z_med = float(np.median(ref_depth[ys_r, xs_r]))
        span_px = max(float(xs_r.max() - xs_r.min()), float(ys_r.max() - ys_r.min()))
        f_mean = 0.5 * (float(intrinsics.fx) + float(intrinsics.fy))
        if f_mean > 1e-6:
            est_obj_radius = 0.5 * span_px * z_med / f_mean
    eff_static_thresh = max(float(static_pos_thresh_m), 0.75 * est_obj_radius)
    if ref_obj_center is None:
        return {
            "mode": "static_single",
            "reference_frame": int(reference_frame),
            "intrinsics_path": os.path.abspath(intrinsics_path),
            "views": [ref_entry],
            "metadata": {"max_angle_from_ref_deg": 0.0, "num_candidates": 1},
        }

    ref_dir = _unit_direction(ref_c2w[:3, 3] - ref_obj_center)
    if ref_dir is None:
        ref_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    w2c_ref = np.linalg.inv(ref_c2w)
    candidates: list[dict[str, Any]] = [
        {
            "frame_index": int(reference_frame),
            "c2w_rel": np.eye(4, dtype=np.float64),
            "view_dir": ref_dir,
            "quality": 1.0,
        }
    ]

    all_frames = sorted(set(frame_paths) & set(mask_paths) & set(depth_paths))
    stride = max(1, int(sample_stride))
    for fidx in all_frames[::stride]:
        if fidx == reference_frame:
            continue
        c2w_t = _load_pose_json(os.path.join(slam_poses_dir, f"{fidx:06d}.json"))
        if c2w_t is None:
            continue
        mask_t = _load_mask_bool(mask_paths[fidx])
        if mask_t is None:
            continue
        hand_masks = _load_hand_masks_for_frame(hand_masks_dirs, fidx)
        qual = compute_mask_quality(mask_t, hand_masks)
        if (
            qual["area"] < min_mask_pixels
            or qual["hand_occlusion_ratio"] > max_hand_occlusion_ratio
            or qual["border_ratio"] > max_border_ratio
        ):
            continue

        depth_t = _load_depth_any(depth_paths[fidx])
        center_t = estimate_object_center_world(mask_t, depth_t, intrinsics, c2w_t)
        if center_t is None:
            continue
        if float(np.linalg.norm(center_t - ref_obj_center)) > eff_static_thresh:
            continue

        vdir = _unit_direction(c2w_t[:3, 3] - ref_obj_center)
        if vdir is None:
            continue
        quality_score = max(0.0, 1.0 - qual["hand_occlusion_ratio"] - qual["border_ratio"])
        candidates.append(
            {
                "frame_index": int(fidx),
                "c2w_rel": w2c_ref @ c2w_t,
                "view_dir": vdir,
                "quality": quality_score,
            }
        )

    selected, max_angle = _farthest_point_select(
        reference_frame,
        candidates,
        max_views=max_views,
        min_angle_deg=min_angle_deg,
        use_rotation_distance=False,
    )

    views = [
        {
            "frame_index": int(s["frame_index"]),
            "image_path": frame_paths[s["frame_index"]],
            "mask_path": mask_paths[s["frame_index"]],
            "depth_path": depth_paths[s["frame_index"]],
            "c2w": s["c2w_rel"].astype(np.float32).tolist(),
        }
        for s in selected
    ]
    return {
        "mode": "static_multiview" if len(views) > 1 else "static_single",
        "reference_frame": int(reference_frame),
        "intrinsics_path": os.path.abspath(intrinsics_path),
        "views": views,
        "metadata": {
            "max_angle_from_ref_deg": float(max_angle),
            "num_candidates": len(candidates),
            "selected_frames": [v["frame_index"] for v in views],
        },
    }


def select_tracked_object_views(
    *,
    frames_dir: str,
    object_masks_dir: str,
    depth_dir: str,
    object_poses_dir: str,
    intrinsics_path: str,
    reference_frame: int,
    hand_masks_dirs: list[str] | None = None,
    max_views: int = 6,
    min_angle_deg: float = 15.0,
    min_mask_pixels: int = 400,
    max_hand_occlusion_ratio: float = 0.25,
    max_border_ratio: float = 0.08,
    sample_stride: int = 1,
) -> dict[str, Any]:
    """Select multi-view keyframes across a moving-object video using 6-DoF object poses.

    Each frame ``t``'s tracked object-to-camera pose ``T_cam_obj(t)`` is converted
    into an equivalent camera-to-world pose ``T_ref_obj @ inv(T_t_obj)`` anchored
    at ``reference_frame`` so that hand-induced object rotations expose new views
    of the rigid object to GenIA.
    """
    frame_paths = _iter_frame_paths(frames_dir, (".png", ".jpg", ".jpeg"))
    mask_paths = _iter_frame_paths(object_masks_dir, (".png",))
    depth_paths = _iter_frame_paths(depth_dir, (".png", ".npy", ".tiff", ".tif"))

    T_ref_obj = _load_pose_json(os.path.join(object_poses_dir, f"{reference_frame:06d}.json"))
    if T_ref_obj is None:
        raise FileNotFoundError(
            f"Reference object pose missing at {os.path.join(object_poses_dir, f'{reference_frame:06d}.json')}"
        )

    def _obj_frame_view_dir(T_cam_obj: np.ndarray) -> np.ndarray | None:
        # Camera center expressed in object-local coordinates: -R^T t
        R = T_cam_obj[:3, :3]
        t = T_cam_obj[:3, 3]
        cam_in_obj = -(R.T @ t)
        return _unit_direction(cam_in_obj)

    ref_dir = _obj_frame_view_dir(T_ref_obj)
    if ref_dir is None:
        ref_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    candidates: list[dict[str, Any]] = [
        {
            "frame_index": int(reference_frame),
            "c2w_equiv": np.eye(4, dtype=np.float64),
            "view_dir": ref_dir,
            "rot_obj_cam": T_ref_obj[:3, :3].T,
            "quality": 1.0,
        }
    ]

    all_frames = sorted(set(frame_paths) & set(mask_paths) & set(depth_paths))
    stride = max(1, int(sample_stride))
    for fidx in all_frames[::stride]:
        if fidx == reference_frame:
            continue
        T_t_obj = _load_pose_json(os.path.join(object_poses_dir, f"{fidx:06d}.json"))
        if T_t_obj is None:
            continue
        mask_t = _load_mask_bool(mask_paths[fidx])
        if mask_t is None:
            continue
        hand_masks = _load_hand_masks_for_frame(hand_masks_dirs, fidx)
        qual = compute_mask_quality(mask_t, hand_masks)
        if (
            qual["area"] < min_mask_pixels
            or qual["hand_occlusion_ratio"] > max_hand_occlusion_ratio
            or qual["border_ratio"] > max_border_ratio
        ):
            continue

        vdir = _obj_frame_view_dir(T_t_obj)
        if vdir is None:
            continue
        c2w_equiv = object_pose_to_equiv_c2w(T_ref_obj, T_t_obj)
        quality_score = max(0.0, 1.0 - qual["hand_occlusion_ratio"] - qual["border_ratio"])
        candidates.append(
            {
                "frame_index": int(fidx),
                "c2w_equiv": c2w_equiv,
                "view_dir": vdir,
                "rot_obj_cam": T_t_obj[:3, :3].T,
                "quality": quality_score,
            }
        )

    selected, max_angle = _farthest_point_select(
        reference_frame,
        candidates,
        max_views=max_views,
        min_angle_deg=min_angle_deg,
        use_rotation_distance=True,
    )

    views = [
        {
            "frame_index": int(s["frame_index"]),
            "image_path": frame_paths[s["frame_index"]],
            "mask_path": mask_paths[s["frame_index"]],
            "depth_path": depth_paths[s["frame_index"]],
            "c2w": s["c2w_equiv"].astype(np.float32).tolist(),
        }
        for s in selected
    ]
    return {
        "mode": "tracked_multiview" if len(views) > 1 else "tracked_single",
        "reference_frame": int(reference_frame),
        "intrinsics_path": os.path.abspath(intrinsics_path),
        "views": views,
        "metadata": {
            "max_angle_from_ref_deg": float(max_angle),
            "num_candidates": len(candidates),
            "selected_frames": [v["frame_index"] for v in views],
        },
    }


def should_run_second_pass(
    pass1_manifest: dict[str, Any],
    pass2_manifest: dict[str, Any],
    *,
    min_gain_deg: float = 15.0,
) -> bool:
    """Return True if Pass 2 discovers genuinely new viewpoints over Pass 1."""
    if len(pass2_manifest.get("views", [])) <= 1:
        return False
    pass1_frames = {int(v["frame_index"]) for v in pass1_manifest.get("views", [])}
    pass2_frames = {int(v["frame_index"]) for v in pass2_manifest.get("views", [])}
    if pass2_frames <= pass1_frames:
        return False
    pass1_span = float(pass1_manifest.get("metadata", {}).get("max_angle_from_ref_deg", 0.0))
    pass2_span = float(pass2_manifest.get("metadata", {}).get("max_angle_from_ref_deg", 0.0))
    return (pass2_span - pass1_span) >= float(min_gain_deg) or (
        len(pass1_frames) == 1 and pass2_span >= float(min_gain_deg)
    )


def save_views_manifest(manifest: dict[str, Any], path: str | Path) -> str:
    out_path = Path(path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return str(out_path)
