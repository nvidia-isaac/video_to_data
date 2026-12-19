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
import glob
import json
import os
from pathlib import Path
import shutil
import struct

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d

_COLMAP_PINHOLE_MODEL_ID = 1
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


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


def _index_files_by_frame(directory: str, extensions: tuple[str, ...]) -> dict[int, str]:
    indexed: dict[int, str] = {}
    if not os.path.isdir(directory):
        return indexed
    for ext in extensions:
        for path in sorted(glob.glob(os.path.join(directory, f"*{ext}"))):
            stem = Path(path).stem
            if stem.isdigit():
                indexed.setdefault(int(stem), path)
    return indexed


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


def _resolve_dynamic_mask_dirs(
    masks_dir: str | None,
    dynamic_track_ids: Sequence[int | str] | str | None,
) -> tuple[list[str], tuple[str, ...]]:
    """Resolve mask track directories whose union defines dynamic foreground pixels."""
    if not masks_dir or not os.path.isdir(masks_dir):
        return [], ()

    if dynamic_track_ids is None:
        return [], ()

    if isinstance(dynamic_track_ids, str):
        raw = dynamic_track_ids.strip()
        if not raw or raw.lower() == "none":
            return [], ()
        if raw.lower() == "all":
            track_dirs: list[tuple[str, str]] = []
            for entry in sorted(os.listdir(masks_dir)):
                full = os.path.join(masks_dir, entry)
                if os.path.isdir(full):
                    track_dirs.append((entry, full))
            if track_dirs:
                return [p for _, p in track_dirs], tuple(k for k, _ in track_dirs)
            # Single flat mask directory fallback (e.g. masks/000000.png)
            if _index_files_by_frame(masks_dir, _IMAGE_EXTENSIONS):
                return [masks_dir], ("flat",)
            return [], ()
        requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        requested = [str(item).strip() for item in dynamic_track_ids if str(item).strip()]

    resolved_dirs: list[str] = []
    resolved_ids: list[str] = []
    for track_id in requested:
        candidate = os.path.join(masks_dir, track_id)
        if os.path.isdir(candidate):
            resolved_dirs.append(candidate)
            resolved_ids.append(track_id)
    return resolved_dirs, tuple(resolved_ids)


def _load_dynamic_mask_for_frame(
    frame_idx: int,
    mask_indices_per_dir: Sequence[dict[int, str]],
    height: int,
    width: int,
    dilation_px: int,
) -> np.ndarray:
    """Return boolean ``(H, W)`` mask where ``True`` indicates a dynamic pixel."""
    dynamic = np.zeros((height, width), dtype=bool)
    for per_frame in mask_indices_per_dir:
        mask_path = per_frame.get(frame_idx)
        if not mask_path:
            continue
        with Image.open(mask_path) as im:
            gray = im.convert("L")
            if gray.size != (width, height):
                gray = gray.resize((width, height), resample=Image.NEAREST)
            arr = np.asarray(gray, dtype=np.uint8)
        dynamic |= arr > 127

    if dilation_px > 0 and np.any(dynamic):
        radius = int(dilation_px)
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        disk = (xx * xx + yy * yy) <= (radius * radius)
        dynamic = binary_dilation(dynamic, structure=disk)
    return dynamic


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
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject static pixels from metric depth maps into a world-frame point cloud."""
    pixel_step = max(1, int(depth_stride))
    xyz_chunks: list[np.ndarray] = []
    rgb_chunks: list[np.ndarray] = []

    for fidx in selected_frames:
        depth_path = depth_by_frame.get(fidx)
        if not depth_path:
            continue
        depth = DepthImage.load(depth_path).depth.astype(np.float32)
        with Image.open(frame_paths[fidx]) as im:
            rgb_img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb_img.shape[:2]
        if depth.shape != (h, w):
            depth = np.asarray(
                Image.fromarray(depth).resize((w, h), resample=Image.NEAREST),
                dtype=np.float32,
            )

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
        pts_world = (pts_cam @ c2w[:3, :3].T) + c2w[:3, 3]
        colors = rgb_img[grid_y[valid], grid_x[valid]]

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
    emit_static_masks = bool(write_static_masks and mask_dirs)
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
        with Image.open(src_img) as im:
            img_w, img_h = im.size
        intr = intrinsics_by_frame[fidx]
        # Rescale intrinsics if image resolution differs from intrinsics metadata.
        if (intr.width, intr.height) != (img_w, img_h):
            sx = img_w / float(intr.width)
            sy = img_h / float(intr.height)
            intr = CameraIntrinsics(
                fx=intr.fx * sx,
                fy=intr.fy * sy,
                cx=intr.cx * sx,
                cy=intr.cy * sy,
                width=img_w,
                height=img_h,
            )
            intrinsics_by_frame[fidx] = intr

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

        dst_name = f"{fidx:06d}{src_img.suffix.lower()}"
        dst_img = images_out / dst_name
        if not dst_img.exists():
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
                mask_png = Image.fromarray((static_mask.astype(np.uint8) * 255), mode="L")
                mask_png.save(static_masks_out / f"{fidx:06d}.png")

    depth_by_frame = _index_files_by_frame(depth_dir, (".png",)) if depth_dir else {}
    point_source = "depth_unprojection"
    if depth_by_frame:
        xyz, rgb = _build_static_depth_pointcloud(
            selected_frames=selected_frames,
            frame_paths=frame_paths,
            c2w_by_frame=c2w_by_frame,
            intrinsics_by_frame=intrinsics_by_frame,
            depth_by_frame=depth_by_frame,
            static_masks_by_frame=static_masks_by_frame,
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
