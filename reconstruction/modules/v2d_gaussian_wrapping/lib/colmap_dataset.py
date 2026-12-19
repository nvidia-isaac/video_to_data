# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build a COLMAP binary dataset for Gaussian Wrapping from V2D reconstruction outputs.

Converts V2D's file-based reconstruction artifacts:
  - ``frames_dir``: undistorted RGB frames (``000000.png`` / ``.jpg``)
  - ``intrinsics_path``: ``CameraIntrinsics`` JSON (or directory of per-frame JSONs)
  - ``camera_poses_dir``: per-frame ``Transform3d`` JSONs (``camera_to_world`` or ``world_to_camera``)
  - ``depth_dir`` (optional): inverse-depth uint16 PNGs (``DepthImage``)
  - ``masks_dir`` (optional): dynamic foreground masks (hands + target object)

into a standard COLMAP binary scene directory::

    colmap_dir/
      images/
        000000.png ...
      static_masks/          # optional; 255 = static scene, 0 = dynamic occluder
        000000.png ...
      sparse/0/
        cameras.bin          # PINHOLE model
        images.bin           # world-to-camera OpenCV extrinsics
        points3D.bin         # static-only depth-unprojected metric seed cloud
      colmap_manifest.json
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d

from v2d.common.static_masks import (
    _IMAGE_EXTENSIONS, _index_files_by_frame, _load_dynamic_mask_for_frame, _resolve_dynamic_mask_dirs,
)

_COLMAP_PINHOLE_MODEL_ID = 1


@dataclass(frozen=True)
class ColmapDatasetSummary:
    """Typed summary returned after building a COLMAP dataset."""

    colmap_dir: str
    images_dir: str
    sparse_dir: str
    static_masks_dir: str | None
    manifest_path: str
    num_cameras: int
    num_images: int
    num_points3d: int
    selected_frame_indices: tuple[int, ...]
    dynamic_track_ids: tuple[str, ...]
    point_source: str


def rotmat_to_colmap_qvec(rotmat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 SO(3) rotation matrix to a unit COLMAP quaternion ``[qw, qx, qy, qz]``.

    Matches ``colmap_loader.rotmat2qvec`` / ``qvec2rotmat`` in upstream Gaussian Wrapping.
    """
    R = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0.0, 0.0, 0.0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0.0, 0.0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0.0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], int(np.argmax(eigvals))]
    if qvec[0] < 0.0:
        qvec = -qvec
    norm = float(np.linalg.norm(qvec))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return qvec / norm


def colmap_qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a COLMAP quaternion ``[qw, qx, qy, qz]`` to a 3x3 rotation matrix."""
    q = np.asarray(qvec, dtype=np.float64).reshape(4)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array(
        [
            [
                1.0 - 2.0 * q[2] ** 2 - 2.0 * q[3] ** 2,
                2.0 * q[1] * q[2] - 2.0 * q[0] * q[3],
                2.0 * q[3] * q[1] + 2.0 * q[0] * q[2],
            ],
            [
                2.0 * q[1] * q[2] + 2.0 * q[0] * q[3],
                1.0 - 2.0 * q[1] ** 2 - 2.0 * q[3] ** 2,
                2.0 * q[2] * q[3] - 2.0 * q[0] * q[1],
            ],
            [
                2.0 * q[3] * q[1] - 2.0 * q[0] * q[2],
                2.0 * q[2] * q[3] + 2.0 * q[0] * q[1],
                1.0 - 2.0 * q[1] ** 2 - 2.0 * q[2] ** 2,
            ],
        ],
        dtype=np.float64,
    )


def _load_intrinsics_for_frames(
    intrinsics_path: str,
    frame_indices: Sequence[int],
) -> tuple[CameraIntrinsics, dict[int, CameraIntrinsics]]:
    """Load either a single shared ``CameraIntrinsics`` JSON or per-frame JSONs."""
    if os.path.isfile(intrinsics_path):
        shared = CameraIntrinsics.load(intrinsics_path)
        return shared, {idx: shared for idx in frame_indices}
    if os.path.isdir(intrinsics_path):
        by_frame = _index_files_by_frame(intrinsics_path, (".json",))
        per_frame: dict[int, CameraIntrinsics] = {}
        first: CameraIntrinsics | None = None
        for idx in frame_indices:
            if idx in by_frame:
                intr = CameraIntrinsics.load(by_frame[idx])
                per_frame[idx] = intr
                if first is None:
                    first = intr
        if first is None:
            raise FileNotFoundError(
                f"No per-frame intrinsics JSONs matched selected frames in {intrinsics_path}"
            )
        for idx in frame_indices:
            per_frame.setdefault(idx, first)
        return first, per_frame
    raise FileNotFoundError(f"Intrinsics path not found: {intrinsics_path}")


def _select_frame_indices(
    available: Sequence[int],
    *,
    frame_stride: int = 1,
    max_frames: int = 200,
) -> list[int]:
    if not available:
        return []
    stride = max(1, int(frame_stride))
    strided = list(available)[::stride]
    if max_frames > 0 and len(strided) > max_frames:
        picks = np.linspace(0, len(strided) - 1, num=max_frames, dtype=int)
        # Preserve strictly unique ascending order.
        unique_picks = sorted(set(int(i) for i in picks))
        return [strided[i] for i in unique_picks]
    return strided


def _load_pose_c2w(pose_path: str, pose_convention: str) -> np.ndarray:
    """Return a rigid 4x4 ``camera_to_world`` matrix (OpenCV camera axes)."""
    M = Transform3d.load(pose_path).to_matrix().astype(np.float64)
    # Strip any residual non-unit scaling from the rotation block via SVD.
    U, _, Vt = np.linalg.svd(M[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    rigid = np.eye(4, dtype=np.float64)
    rigid[:3, :3] = R
    rigid[:3, 3] = M[:3, 3]
    if pose_convention == "camera_to_world":
        return rigid
    if pose_convention == "world_to_camera":
        return np.linalg.inv(rigid)
    raise ValueError(f"Unsupported camera_pose_convention: {pose_convention!r}")


def _voxel_dedup_and_subsample(
    xyz: np.ndarray,
    rgb: np.ndarray,
    *,
    voxel_size: float,
    max_points: int,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if xyz.shape[0] == 0:
        return xyz.reshape(0, 3), rgb.reshape(0, 3)

    if voxel_size > 0.0:
        keys = np.floor(xyz / float(voxel_size)).astype(np.int64)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        unique_idx = np.sort(unique_idx)
        xyz = xyz[unique_idx]
        rgb = rgb[unique_idx]

    if max_points > 0 and xyz.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        choice = rng.choice(xyz.shape[0], size=max_points, replace=False)
        choice.sort()
        xyz = xyz[choice]
        rgb = rgb[choice]

    return xyz, rgb


def _fuse_static_rays(points, src_c2w, neighbours, min_depth, max_depth):
    """Check metric depth against nearby static views. Never treat occlusion as free space.

    Fuse only supported measurements, along the original ray so RGB alignment
    cannot shift. A single contradiction cannot erase a surface.
    """
    samples = [points[:, 2]]
    conflicts = np.zeros(len(points), np.int32)
    for pose, k, depth, static in neighbours:
        src_to_dst = np.linalg.inv(pose) @ src_c2w
        xyz = points @ src_to_dst[:3, :3].T + src_to_dst[:3, 3]
        z = xyz[:, 2]
        u = np.rint(xyz[:, 0] * k.fx / z.clip(min_depth) + k.cx).astype(int)
        v = np.rint(xyz[:, 1] * k.fy / z.clip(min_depth) + k.cy).astype(int)
        in_view = (z >= min_depth) & (u >= 0) & (u < k.width) & (v >= 0) & (v < k.height)
        u, v = u.clip(0, k.width-1), v.clip(0, k.height-1)
        seen = depth[v, u]
        valid = in_view & np.isfinite(seen) & (seen >= min_depth) & (seen <= max_depth)
        if static is not None:
            valid &= static[v, u]
        # A substantially nearer neighbour measurement can be an occluder.
        tolerance = np.maximum(0.015, 0.05 * z)
        conflicts += valid & (seen > z + 2 * tolerance)
        # Solve z_dst = (R * ray)_z * z_src + t_z for the new z_src.
        factor = (z - src_to_dst[2, 3]) / points[:, 2]
        consistent = valid & (np.abs(seen - z) <= tolerance) & (factor > 0.5)
        candidate = (seen - src_to_dst[2, 3]) / factor.clip(0.5)
        samples.append(np.where(consistent, candidate, np.nan))

    support = np.isfinite(samples).sum(axis=0) - 1
    keep = (conflicts < 2) | (support > 0)
    fused = np.where(support >= 2, np.nanmedian(samples, axis=0), points[:, 2])
    return points * (fused / points[:, 2])[:, None], keep, support


def _build_static_depth_pointcloud(
    selected_frames: Sequence[int],
    frame_paths: dict[int, str],
    c2w_by_frame: dict[int, np.ndarray],
    intrinsics_by_frame: dict[int, CameraIntrinsics],
    depth_by_frame: dict[int, str],
    static_masks_by_frame: dict[int, np.ndarray],
    *,
    depth_stride: int = 5,
    voxel_size: float = 0.01,
    max_init_points: int = 200000,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    fusion_stats: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject static pixels from metric depth maps into a world-frame point cloud."""
    pixel_step = max(1, int(depth_stride))
    xyz_chunks: list[np.ndarray] = []
    rgb_chunks: list[np.ndarray] = []

    @lru_cache(maxsize=5)
    def load_depth(idx):
        z = DepthImage.load(depth_by_frame[idx]).depth.astype(np.float32)
        k = intrinsics_by_frame[idx]
        if z.shape != (k.height, k.width):
            z = np.asarray(Image.fromarray(z).resize((k.width, k.height), Image.NEAREST))
        return z

    for pos, fidx in enumerate(selected_frames):
        if fidx not in depth_by_frame:
            continue
        depth = load_depth(fidx)
        with Image.open(frame_paths[fidx]) as im:
            rgb_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb_img.shape[:2]
        static_mask = static_masks_by_frame.get(fidx)
        if static_mask is None:
            static_mask = np.ones((h, w), dtype=bool)

        ys = np.arange(0, h, pixel_step, dtype=np.int32)
        xs = np.arange(0, w, pixel_step, dtype=np.int32)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

        d_sub = depth[grid_y, grid_x]
        m_sub = static_mask[grid_y, grid_x]
        # Reject depth-discontinuity flying pixels (relative depth jump > 8% across neighbors).
        grad_ok = np.ones_like(m_sub, dtype=bool)
        if h >= 3 and w >= 3:
            d_safe = np.where(np.isfinite(depth) & (depth > 1e-3), depth, np.nan)
            gy = np.abs(d_safe[np.minimum(grid_y + 1, h - 1), grid_x] - d_safe[np.maximum(grid_y - 1, 0), grid_x])
            gx = np.abs(d_safe[grid_y, np.minimum(grid_x + 1, w - 1)] - d_safe[grid_y, np.maximum(grid_x - 1, 0)])
            rel_grad = np.maximum(np.nan_to_num(gx, nan=0.0), np.nan_to_num(gy, nan=0.0)) / np.maximum(d_sub, 1e-3)
            grad_ok = rel_grad < 0.08

        valid = (
            m_sub
            & grad_ok
            & np.isfinite(d_sub)
            & (d_sub >= float(min_depth))
            & (d_sub <= float(max_depth))
        )
        if not np.any(valid):
            continue

        u = grid_x[valid].astype(np.float64)
        v = grid_y[valid].astype(np.float64)
        z = d_sub[valid].astype(np.float64)
        intr = intrinsics_by_frame[fidx]
        x_cam = (u - intr.cx) * z / intr.fx
        y_cam = (v - intr.cy) * z / intr.fy
        pts_cam = np.stack([x_cam, y_cam, z], axis=-1)

        c2w = c2w_by_frame[fidx]
        colors = rgb_img[grid_y[valid], grid_x[valid]]
        if fusion_stats is not None:
            nearby = selected_frames[max(0, pos-2):pos+3]
            neighbours = (
                (c2w_by_frame[j], intrinsics_by_frame[j], load_depth(j), static_masks_by_frame.get(j))
                for j in nearby if j != fidx and j in depth_by_frame
            )
            pts_cam, keep, support = _fuse_static_rays(pts_cam, c2w, neighbours, min_depth, max_depth)
            fusion_stats["tested"] += len(keep)
            fusion_stats["fused"] += int((support >= 2).sum())
            fusion_stats["rejected"] += int((~keep).sum())
            pts_cam, colors = pts_cam[keep], colors[keep]
        pts_world = (pts_cam @ c2w[:3, :3].T) + c2w[:3, 3]

        xyz_chunks.append(pts_world)
        rgb_chunks.append(colors)

    if not xyz_chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.uint8)

    all_xyz = np.concatenate(xyz_chunks, axis=0)
    all_rgb = np.concatenate(rgb_chunks, axis=0)
    return _voxel_dedup_and_subsample(
        all_xyz,
        all_rgb,
        voxel_size=voxel_size,
        max_points=max_init_points,
    )


def _build_fallback_frustum_pointcloud(
    c2w_by_frame: dict[int, np.ndarray],
    *,
    num_points: int = 10000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic bounded point cloud when metric depth is absent."""
    rng = np.random.default_rng(seed)
    centers = np.stack([T[:3, 3] for T in c2w_by_frame.values()], axis=0)
    forwards = np.stack([T[:3, 2] for T in c2w_by_frame.values()], axis=0)
    mean_center = centers.mean(axis=0)
    mean_forward = forwards.mean(axis=0)
    fwd_norm = float(np.linalg.norm(mean_forward))
    if fwd_norm > 1e-6:
        mean_forward = mean_forward / fwd_norm
    else:
        mean_forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    spread = max(float(np.linalg.norm(centers - mean_center, axis=1).max()), 1.0)
    anchor = mean_center + mean_forward * (1.5 * spread)
    xyz = anchor[None, :] + rng.uniform(-spread, spread, size=(num_points, 3))
    rgb = np.full((num_points, 3), 128, dtype=np.uint8)
    return xyz, rgb


def write_cameras_binary(
    path: str,
    cameras: Sequence[tuple[int, CameraIntrinsics]],
) -> None:
    """Write COLMAP ``cameras.bin`` using the ``PINHOLE`` model (id=1)."""
    with open(path, "wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for cam_id, intr in cameras:
            fid.write(
                struct.pack(
                    "<iiQQ",
                    int(cam_id),
                    _COLMAP_PINHOLE_MODEL_ID,
                    int(intr.width),
                    int(intr.height),
                )
            )
            fid.write(
                struct.pack(
                    "<4d",
                    float(intr.fx),
                    float(intr.fy),
                    float(intr.cx),
                    float(intr.cy),
                )
            )


def write_images_binary(
    path: str,
    images: Sequence[tuple[int, np.ndarray, np.ndarray, int, str]],
) -> None:
    """Write COLMAP ``images.bin`` from ``(image_id, qvec_wxyz, tvec, camera_id, name)``."""
    with open(path, "wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for image_id, qvec, tvec, camera_id, image_name in images:
            q = np.asarray(qvec, dtype=np.float64).reshape(4)
            t = np.asarray(tvec, dtype=np.float64).reshape(3)
            fid.write(
                struct.pack(
                    "<idddddddi",
                    int(image_id),
                    float(q[0]),
                    float(q[1]),
                    float(q[2]),
                    float(q[3]),
                    float(t[0]),
                    float(t[1]),
                    float(t[2]),
                    int(camera_id),
                )
            )
            fid.write(image_name.encode("utf-8") + b"\x00")
            # Zero 2D keypoints (Gaussian Wrapping only reads extrinsics + image_name).
            fid.write(struct.pack("<Q", 0))


def write_points3d_binary(
    path: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> None:
    """Write COLMAP ``points3D.bin`` matching ``colmap_loader.read_points3D_binary``."""
    xyz_arr = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    rgb_arr = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8).reshape(-1, 3)
    if xyz_arr.shape[0] != rgb_arr.shape[0]:
        raise ValueError(
            f"Point count mismatch: xyz={xyz_arr.shape[0]} vs rgb={rgb_arr.shape[0]}"
        )
    with open(path, "wb") as fid:
        fid.write(struct.pack("<Q", xyz_arr.shape[0]))
        for idx in range(xyz_arr.shape[0]):
            x, y, z = xyz_arr[idx]
            r, g, b = rgb_arr[idx]
            fid.write(
                struct.pack(
                    "<QdddBBBd",
                    idx + 1,
                    float(x),
                    float(y),
                    float(z),
                    int(r),
                    int(g),
                    int(b),
                    0.0,
                )
            )
            fid.write(struct.pack("<Q", 0))


def build_colmap_dataset(
    *,
    frames_dir: str,
    intrinsics_path: str,
    camera_poses_dir: str,
    colmap_dir: str,
    camera_pose_convention: str = "camera_to_world",
    depth_dir: str | None = None,
    masks_dir: str | None = None,
    dynamic_track_ids: Sequence[int | str] | str | None = "all",
    frame_stride: int = 1,
    max_frames: int = 200,
    depth_stride: int = 5,
    voxel_size: float = 0.01,
    max_init_points: int = 200000,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    mask_dilation_px: int = 15,
    write_static_masks: bool = True,
    center_for_gw: bool = False,
    fuse_depth: bool = False,
) -> ColmapDatasetSummary:
    """Construct a COLMAP binary dataset ready for Gaussian Wrapping."""
    frame_paths = _index_files_by_frame(frames_dir, _IMAGE_EXTENSIONS)
    pose_paths = _index_files_by_frame(camera_poses_dir, (".json",))
    common_frames = sorted(set(frame_paths.keys()) & set(pose_paths.keys()))
    if len(common_frames) < 2:
        raise ValueError(
            f"Need at least 2 overlapping frames and camera poses to build a COLMAP "
            f"dataset (found {len(common_frames)} in frames_dir={frames_dir!r}, "
            f"camera_poses_dir={camera_poses_dir!r})."
        )

    selected_frames = _select_frame_indices(
        common_frames,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )
    _, intrinsics_by_frame = _load_intrinsics_for_frames(intrinsics_path, selected_frames)

    colmap_root = Path(colmap_dir).resolve()
    images_out = colmap_root / "images"
    sparse_out = colmap_root / "sparse" / "0"
    images_out.mkdir(parents=True, exist_ok=True)
    sparse_out.mkdir(parents=True, exist_ok=True)

    mask_dirs, resolved_track_ids = _resolve_dynamic_mask_dirs(masks_dir, dynamic_track_ids)
    mask_indices_per_dir = [_index_files_by_frame(d, _IMAGE_EXTENSIONS) for d in mask_dirs]
    # Keep source pixels and intrinsics untouched when lifting depth. GW's CUDA
    # renderer and its geometry utilities assume a centred principal point.
    # Translate the *training raster* by the same amount as its principal point.
    # One common padded canvas preserves all rays and matches PatchMatch's H/W.
    canvas_w = canvas_h = 0
    for fidx in selected_frames:
        with Image.open(frame_paths[fidx]) as im:
            k = intrinsics_by_frame[fidx].resized(*im.size)
        if not np.isfinite(k.to_matrix()).all() or min(k.fx, k.fy) <= 0:
            raise ValueError(f"Invalid camera intrinsics for frame {fidx}")
        intrinsics_by_frame[fidx] = k
        if center_for_gw:
            if not (-0.5 <= k.cx <= k.width - 0.5 and -0.5 <= k.cy <= k.height - 0.5):
                raise ValueError(f"Principal point outside source raster on frame {fidx}")
            canvas_w = max(canvas_w, int(np.ceil(k.width + abs(2*k.cx - k.width + 1))))
            canvas_h = max(canvas_h, int(np.ceil(k.height + abs(2*k.cy - k.height + 1))))
    padded = center_for_gw and any(
        (k.width, k.height) != (canvas_w, canvas_h) for k in intrinsics_by_frame.values()
    )
    emit_static_masks = bool((write_static_masks and mask_dirs) or padded)
    image_offsets = {}
    static_masks_out = (colmap_root / "static_masks") if emit_static_masks else None
    if static_masks_out is not None:
        static_masks_out.mkdir(parents=True, exist_ok=True)

    c2w_by_frame: dict[int, np.ndarray] = {}
    static_masks_by_frame: dict[int, np.ndarray] = {}

    # Deduplicate identical camera intrinsics into shared COLMAP camera entries.
    camera_key_to_id: dict[tuple[float, float, float, float, int, int], int] = {}
    colmap_cameras: list[tuple[int, CameraIntrinsics]] = []
    colmap_images: list[tuple[int, np.ndarray, np.ndarray, int, str]] = []

    for img_id, fidx in enumerate(selected_frames, start=1):
        src_img = Path(frame_paths[fidx])
        source_k = intrinsics_by_frame[fidx]
        img_w, img_h = source_k.width, source_k.height
        intr = source_k
        if center_for_gw:
            intr = CameraIntrinsics(source_k.fx, source_k.fy, (canvas_w-1)/2,
                                    (canvas_h-1)/2, canvas_w, canvas_h)
        dx, dy = intr.cx - source_k.cx, intr.cy - source_k.cy
        image_offsets[fidx] = [dx, dy]
        # PIL's inverse affine samples the original raster at (u-dx, v-dy).
        affine = (1., 0., -dx, 0., 1., -dy)
        canvas = (intr.width, intr.height)
        cam_key = (
            round(float(intr.fx), 6),
            round(float(intr.fy), 6),
            round(float(intr.cx), 6),
            round(float(intr.cy), 6),
            int(intr.width),
            int(intr.height),
        )
        if cam_key not in camera_key_to_id:
            cam_id = len(colmap_cameras) + 1
            camera_key_to_id[cam_key] = cam_id
            colmap_cameras.append((cam_id, intr))
        else:
            cam_id = camera_key_to_id[cam_key]

        dst_name = f"{fidx:06d}" + (".png" if padded else src_img.suffix.lower())
        dst_img = images_out / dst_name
        # Older cached datasets may contain a hardlink to the input frame.
        # Never write through it when rebuilding for a different calibration.
        if dst_img == src_img.resolve():
            raise ValueError("COLMAP output must be separate from source frames")
        dst_img.unlink(missing_ok=True)
        if padded:
            with Image.open(src_img) as im:
                im.convert("RGB").transform(
                    canvas, Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR
                ).save(dst_img)
        else:
            try:
                os.link(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)

        c2w = _load_pose_c2w(pose_paths[fidx], camera_pose_convention)
        c2w_by_frame[fidx] = c2w
        w2c = np.linalg.inv(c2w)
        qvec = rotmat_to_colmap_qvec(w2c[:3, :3])
        tvec = w2c[:3, 3]
        colmap_images.append((img_id, qvec, tvec, cam_id, dst_name))

        if mask_dirs:
            dynamic_mask = _load_dynamic_mask_for_frame(
                fidx,
                mask_indices_per_dir,
                height=img_h,
                width=img_w,
                dilation_px=mask_dilation_px,
            )
            static_mask = ~dynamic_mask
            static_masks_by_frame[fidx] = static_mask
        if static_masks_out is not None:
            mask_png = (Image.fromarray(static_mask.astype(np.uint8) * 255)
                        if write_static_masks and mask_dirs else Image.new("L", (img_w, img_h), 255))
            if padded:
                warped = mask_png.transform(canvas, Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR)
                # Do not supervise padding or pixels interpolated across a moving boundary.
                mask_png = warped.point([0] * 255 + [255])
            mask_png.save(static_masks_out / f"{fidx:06d}.png")

    depth_by_frame = _index_files_by_frame(depth_dir, (".png",)) if depth_dir else {}
    fusion_stats = {"tested": 0, "fused": 0, "rejected": 0} if fuse_depth else None
    point_source = "depth_unprojection"
    if depth_by_frame:
        xyz, rgb = _build_static_depth_pointcloud(
            selected_frames=selected_frames,
            frame_paths=frame_paths,
            c2w_by_frame=c2w_by_frame,
            intrinsics_by_frame=intrinsics_by_frame,
            depth_by_frame=depth_by_frame,
            static_masks_by_frame=static_masks_by_frame,
            fusion_stats=fusion_stats,
            depth_stride=depth_stride,
            voxel_size=voxel_size,
            max_init_points=max_init_points,
            min_depth=min_depth,
            max_depth=max_depth,
        )
    else:
        xyz = np.zeros((0, 3), dtype=np.float64)
        rgb = np.zeros((0, 3), dtype=np.uint8)

    if xyz.shape[0] < 100:
        point_source = "frustum_fallback"
        xyz, rgb = _build_fallback_frustum_pointcloud(c2w_by_frame)

    write_cameras_binary(str(sparse_out / "cameras.bin"), colmap_cameras)
    write_images_binary(str(sparse_out / "images.bin"), colmap_images)
    write_points3d_binary(str(sparse_out / "points3D.bin"), xyz, rgb)

    manifest_path = colmap_root / "colmap_manifest.json"
    manifest = {
        "colmap_dir": str(colmap_root),
        "images_dir": str(images_out),
        "sparse_dir": str(sparse_out),
        "static_masks_dir": str(static_masks_out) if static_masks_out is not None else None,
        "camera_pose_convention": camera_pose_convention,
        "num_cameras": len(colmap_cameras),
        "num_images": len(colmap_images),
        "num_points3d": int(xyz.shape[0]),
        "point_source": point_source,
        "training_offsets_xy": image_offsets,
        "depth_consistency": fusion_stats,
        "dynamic_track_ids": list(resolved_track_ids),
        "mask_dilation_px": int(mask_dilation_px),
        "selected_frame_indices": list(selected_frames),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    return ColmapDatasetSummary(
        colmap_dir=str(colmap_root),
        images_dir=str(images_out),
        sparse_dir=str(sparse_out),
        static_masks_dir=str(static_masks_out) if static_masks_out is not None else None,
        manifest_path=str(manifest_path),
        num_cameras=len(colmap_cameras),
        num_images=len(colmap_images),
        num_points3d=int(xyz.shape[0]),
        selected_frame_indices=tuple(selected_frames),
        dynamic_track_ids=resolved_track_ids,
        point_source=point_source,
    )
