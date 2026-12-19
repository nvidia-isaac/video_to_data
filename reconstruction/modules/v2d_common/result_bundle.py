# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the portable ``result/`` bundle for hand-object recon pipelines.

The bundle intentionally mirrors the ego-e2e gsplat branch's stable surface:

    result/
      result.npz
      mesh.obj
      material.mtl
      <textures>
      manifest.json

Transforms in the NPZ are time-aligned on the frame index axis. Missing data is
represented by safe defaults plus explicit validity masks.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from v2d.common.datatypes import CameraIntrinsics, Transform3d


_TEXTURE_KEYS = {
    "map_Ka", "map_Kd", "map_Ks", "map_Ke", "map_Ns", "map_d",
    "map_Bump", "map_bump", "bump", "disp", "decal", "norm",
}

_PLY_SCALAR_DTYPES: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _quat_wxyz_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for ``[w, x, y, z]`` quaternions (``q1`` broadcast over ``q2``)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _rotate_sh_f_rest_fallback(f_rest: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Exact Wigner-D real SH rotation for channel-major 3DGS ``f_rest`` (degrees 1-3)."""
    try:
        from v2d_dataset.sh_rotation import rotate_sh_f_rest as _ext_rot  # noqa: PLC0415
        return _ext_rot(f_rest, R)
    except Exception:
        pass

    arr = np.asarray(f_rest)
    orig_dtype = arr.dtype
    squeeze = arr.ndim == 1
    arr2d = arr[None, :] if squeeze else arr
    n, total = arr2d.shape
    if total == 0 or total % 3 != 0:
        return arr.copy()
    k = total // 3
    deg_map = {3: 1, 8: 2, 15: 3}
    if k not in deg_map:
        return arr.copy()
    max_deg = deg_map[k]
    R_arr = np.asarray(R, dtype=np.float64).reshape(3, 3)

    # Quasi-uniform probe directions on S^2 for exact projection D^(l)(R) = P_l(R) @ P_l^+.
    idx = np.arange(24, dtype=np.float64) + 0.5
    zz = 1.0 - 2.0 * idx / 24.0
    rr = np.sqrt(np.maximum(0.0, 1.0 - zz * zz))
    th = np.pi * (3.0 - np.sqrt(5.0)) * idx
    dirs = np.stack([rr * np.cos(th), rr * np.sin(th), zz], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rot_dirs = dirs @ R_arr.T

    def _band(l: int, d: np.ndarray) -> np.ndarray:
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        if l == 1:
            c1 = 0.4886025119029199
            return np.stack([-c1 * y, c1 * z, -c1 * x], axis=-1)
        xx, yy, z2 = x * x, y * y, z * z
        if l == 2:
            return np.stack([
                1.0925484305920792 * x * y,
                -1.0925484305920792 * y * z,
                0.31539156525252005 * (2.0 * z2 - xx - yy),
                -1.0925484305920792 * x * z,
                0.5462742152960396 * (xx - yy),
            ], axis=-1)
        return np.stack([
            -0.5900435899266435 * y * (3.0 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4.0 * z2 - xx - yy),
            0.3731763325901154 * z * (2.0 * z2 - 3.0 * xx - 3.0 * yy),
            -0.4570457994644658 * x * (4.0 * z2 - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3.0 * yy),
        ], axis=-1)

    D = np.zeros((k, k), dtype=np.float64)
    off = 0
    for l in range(1, max_deg + 1):
        sz = 2 * l + 1
        P = _band(l, dirs).T
        P_rot = _band(l, rot_dirs).T
        D[off : off + sz, off : off + sz] = P_rot @ np.linalg.pinv(P)
        off += sz

    reshaped = arr2d.astype(np.float64, copy=False).reshape(n, 3, k)
    out = (reshaped @ D.T).reshape(n, total)
    if np.issubdtype(orig_dtype, np.floating):
        out = out.astype(orig_dtype)
    return out[0] if squeeze else out


def _f_rest_property_names(prop_names: set[str]) -> list[str]:
    """Return ordered ``f_rest_0..f_rest_{M-1}`` names if a valid SH band set is present."""
    indexed: list[tuple[int, str]] = []
    for name in prop_names:
        if name.startswith("f_rest_"):
            suffix = name[len("f_rest_") :]
            if suffix.isdigit():
                indexed.append((int(suffix), name))
    if not indexed:
        return []
    indexed.sort(key=lambda pair: pair[0])
    count = len(indexed)
    if [i for i, _ in indexed] != list(range(count)):
        return []
    if count not in (9, 24, 45):
        return []
    return [name for _, name in indexed]


def _transform_obj_to_path(obj_path: str, dst_path: str, transform: np.ndarray) -> None:
    """Apply a rigid 4x4 transform to OBJ ``v`` and ``vn`` records into ``dst_path``."""
    R = np.asarray(transform[:3, :3], dtype=np.float64)
    t = np.asarray(transform[:3, 3], dtype=np.float64)
    out_lines: list[str] = []
    with open(obj_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    xyz = R @ np.asarray(parts[1:4], dtype=np.float64) + t
                    rest = parts[4:]
                    out_lines.append(
                        "v "
                        + " ".join(_format_obj_float(v) for v in xyz)
                        + ((" " + " ".join(rest)) if rest else "")
                        + "\n"
                    )
                    continue
            elif line.startswith("vn "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    n = R @ np.asarray(parts[1:4], dtype=np.float64)
                    n_norm = float(np.linalg.norm(n))
                    if n_norm > 1e-12:
                        n = n / n_norm
                    out_lines.append(
                        "vn " + " ".join(_format_obj_float(v) for v in n) + "\n"
                    )
                    continue
            out_lines.append(line)

    with open(dst_path, "w", encoding="utf-8") as f:
        f.writelines(out_lines)


def _transform_obj_in_place(obj_path: str, transform: np.ndarray) -> None:
    """Apply a rigid 4x4 transform to OBJ ``v`` and ``vn`` records in place."""
    tmp_path = obj_path + ".gravity_tmp"
    _transform_obj_to_path(obj_path, tmp_path, transform)
    os.replace(tmp_path, obj_path)


def _transform_ply_to_path(ply_path: str, dst_path: str, transform: np.ndarray) -> None:
    """Apply a rigid 4x4 transform to a PLY mesh or 3DGS point cloud into ``dst_path``.

    Supports ``ascii``, ``binary_little_endian``, and ``binary_big_endian`` PLY
    files (including PLYs with elements declared before ``element vertex``).
    Transforms vertex positions ``(x, y, z)``, normals ``(nx, ny, nz)``,
    Gaussian orientation quaternions ``(rot_0..rot_3)`` (wxyz), AND higher-order
    3DGS spherical harmonics ``f_rest_0..f_rest_{M-1}`` via exact real Wigner-D
    matrices (degrees 1-3).
    """
    R = np.asarray(transform[:3, :3], dtype=np.float64)
    t = np.asarray(transform[:3, 3], dtype=np.float64)
    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

    with open(ply_path, "rb") as f:
        header_lines: list[bytes] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Malformed PLY header (missing end_header): {ply_path}")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        body = f.read()

    fmt = None
    elements: list[dict] = []
    cur_elem: dict | None = None
    for raw_line in header_lines:
        text = raw_line.decode("ascii", errors="strict").strip()
        parts = text.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            cur_elem = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(cur_elem)
        elif parts[0] == "property" and cur_elem is not None:
            if parts[1] == "list":
                cur_elem["props"].append(("list", parts[2], parts[3], parts[4]))
            else:
                cur_elem["props"].append(("scalar", parts[1], parts[2]))

    vertex_elem_idx = next((i for i, e in enumerate(elements) if e["name"] == "vertex"), None)
    if vertex_elem_idx is None:
        shutil.copy2(ply_path, dst_path)
        return
    vertex_elem = elements[vertex_elem_idx]
    vertex_count = int(vertex_elem["count"])
    vertex_props: list[tuple[str, str]] = []
    for prop in vertex_elem["props"]:
        if prop[0] == "list":
            raise ValueError(f"Unsupported list property on PLY vertex element: {prop}")
        vertex_props.append((prop[2], prop[1]))

    prop_names = {name for name, _ in vertex_props}
    if vertex_count == 0 or not {"x", "y", "z"}.issubset(prop_names):
        shutil.copy2(ply_path, dst_path)
        return

    sh_rest_names = _f_rest_property_names(prop_names)
    header_bytes = b"".join(header_lines)

    if fmt in {"binary_little_endian", "binary_big_endian"}:
        endian = "<" if fmt == "binary_little_endian" else ">"
        # Skip any elements declared before `element vertex`.
        prefix_bytes_len = 0
        for elem in elements[:vertex_elem_idx]:
            elem_count = int(elem["count"])
            if all(p[0] == "scalar" for p in elem["props"]):
                row_size = sum(np.dtype(endian + _PLY_SCALAR_DTYPES[p[1]]).itemsize for p in elem["props"])
                prefix_bytes_len += elem_count * row_size
            else:
                cursor = prefix_bytes_len
                for _ in range(elem_count):
                    for prop in elem["props"]:
                        if prop[0] == "scalar":
                            cursor += np.dtype(endian + _PLY_SCALAR_DTYPES[prop[1]]).itemsize
                        else:
                            cnt_dt = np.dtype(endian + _PLY_SCALAR_DTYPES[prop[1]])
                            val_dt = np.dtype(endian + _PLY_SCALAR_DTYPES[prop[2]])
                            n_items = int(np.frombuffer(body[cursor : cursor + cnt_dt.itemsize], dtype=cnt_dt)[0])
                            cursor += cnt_dt.itemsize + n_items * val_dt.itemsize
                prefix_bytes_len = cursor

        fields = [(name, endian + _PLY_SCALAR_DTYPES[ptype]) for name, ptype in vertex_props]
        dtype = np.dtype(fields)
        vertex_bytes_len = vertex_count * dtype.itemsize
        if len(body) < prefix_bytes_len + vertex_bytes_len:
            raise ValueError(
                f"Truncated binary PLY {ply_path}: expected {prefix_bytes_len + vertex_bytes_len} bytes, got {len(body)}"
            )
        prefix = body[:prefix_bytes_len]
        verts = np.frombuffer(body[prefix_bytes_len : prefix_bytes_len + vertex_bytes_len], dtype=dtype).copy()
        remainder = body[prefix_bytes_len + vertex_bytes_len :]

        xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float64)
        xyz_t = (xyz @ R.T) + t
        verts["x"] = xyz_t[:, 0].astype(verts["x"].dtype)
        verts["y"] = xyz_t[:, 1].astype(verts["y"].dtype)
        verts["z"] = xyz_t[:, 2].astype(verts["z"].dtype)

        if {"nx", "ny", "nz"}.issubset(prop_names):
            normals = np.stack([verts["nx"], verts["ny"], verts["nz"]], axis=-1).astype(np.float64)
            norms = np.linalg.norm(normals, axis=-1, keepdims=True)
            nonzero = norms[:, 0] > 1e-12
            if np.any(nonzero):
                normals_t = normals.copy()
                normals_t[nonzero] = (normals[nonzero] @ R.T) / norms[nonzero]
                verts["nx"] = normals_t[:, 0].astype(verts["nx"].dtype)
                verts["ny"] = normals_t[:, 1].astype(verts["ny"].dtype)
                verts["nz"] = normals_t[:, 2].astype(verts["nz"].dtype)

        if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(prop_names):
            quats = np.stack(
                [verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"]], axis=-1
            ).astype(np.float64)
            q_norms = np.linalg.norm(quats, axis=-1, keepdims=True)
            valid_q = q_norms[:, 0] > 1e-12
            if np.any(valid_q):
                quats_unit = quats[valid_q] / q_norms[valid_q]
                quats_rot = _quat_wxyz_mul(q_wxyz[None, :], quats_unit)
                quats_rot /= np.maximum(np.linalg.norm(quats_rot, axis=-1, keepdims=True), 1e-12)
                quats_out = quats.copy()
                quats_out[valid_q] = quats_rot
                for i, key in enumerate(("rot_0", "rot_1", "rot_2", "rot_3")):
                    verts[key] = quats_out[:, i].astype(verts[key].dtype)

        if sh_rest_names:
            f_rest = np.stack([verts[name] for name in sh_rest_names], axis=-1).astype(np.float64)
            f_rest_rot = _rotate_sh_f_rest_fallback(f_rest, R)
            for i, name in enumerate(sh_rest_names):
                verts[name] = f_rest_rot[:, i].astype(verts[name].dtype)

        with open(dst_path, "wb") as f:
            f.write(header_bytes)
            f.write(prefix)
            f.write(verts.tobytes())
            f.write(remainder)
        return

    if fmt == "ascii":
        text_lines = body.decode("ascii").splitlines(keepends=True)
        idx_map = {name: i for i, (name, _) in enumerate(vertex_props)}
        ix, iy, iz = idx_map["x"], idx_map["y"], idx_map["z"]
        has_normals = {"nx", "ny", "nz"}.issubset(idx_map)
        has_rot = {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(idx_map)
        sh_indices = [idx_map[name] for name in sh_rest_names] if sh_rest_names else []
        row_offset = sum(int(e["count"]) for e in elements[:vertex_elem_idx])

        out_lines = list(text_lines)
        for row_idx in range(row_offset, min(row_offset + vertex_count, len(text_lines))):
            tokens = text_lines[row_idx].strip().split()
            if len(tokens) < len(vertex_props):
                continue
            xyz = R @ np.array([float(tokens[ix]), float(tokens[iy]), float(tokens[iz])]) + t
            tokens[ix], tokens[iy], tokens[iz] = (
                _format_obj_float(xyz[0]),
                _format_obj_float(xyz[1]),
                _format_obj_float(xyz[2]),
            )
            if has_normals:
                inx, iny, inz = idx_map["nx"], idx_map["ny"], idx_map["nz"]
                n = np.array([float(tokens[inx]), float(tokens[iny]), float(tokens[inz])])
                n_norm = float(np.linalg.norm(n))
                if n_norm > 1e-12:
                    n = (R @ n) / n_norm
                    tokens[inx], tokens[iny], tokens[inz] = (
                        _format_obj_float(n[0]),
                        _format_obj_float(n[1]),
                        _format_obj_float(n[2]),
                    )
            if has_rot:
                ir = [idx_map[k] for k in ("rot_0", "rot_1", "rot_2", "rot_3")]
                q = np.array([float(tokens[i]) for i in ir], dtype=np.float64)
                qn = float(np.linalg.norm(q))
                if qn > 1e-12:
                    qr = _quat_wxyz_mul(q_wxyz, q / qn)
                    qr /= max(float(np.linalg.norm(qr)), 1e-12)
                    for i_tok, val in zip(ir, qr):
                        tokens[i_tok] = _format_obj_float(val)
            if sh_indices:
                sh_vec = np.array([float(tokens[i]) for i in sh_indices], dtype=np.float64)
                sh_rot = _rotate_sh_f_rest_fallback(sh_vec, R)
                for i_tok, val in zip(sh_indices, sh_rot):
                    tokens[i_tok] = _format_obj_float(val)
            out_lines[row_idx] = " ".join(tokens) + "\n"

        with open(dst_path, "wb") as f:
            f.write(header_bytes)
            f.write("".join(out_lines).encode("ascii"))
        return

    raise ValueError(f"Unsupported PLY format {fmt!r} in {ply_path}")


def _transform_ply_in_place(ply_path: str | os.PathLike[str], transform: np.ndarray) -> None:
    """Apply a rigid 4x4 transform (including Wigner-D SH rotation) to a PLY file in place."""
    ply_str = os.fspath(ply_path)
    tmp_path = ply_str + ".gravity_tmp"
    _transform_ply_to_path(ply_str, tmp_path, transform)
    os.replace(tmp_path, ply_str)


def _stage_static_scene_asset_transforms(
    result_dir: str,
    manifest: dict,
    transform_delta: np.ndarray,
) -> list[tuple[str, str, str]]:
    """Transform world-space static scene assets into temporary staged files before commit."""
    static_scene = manifest.get("static_scene")
    if not isinstance(static_scene, dict):
        return []
    staged: list[tuple[str, str, str]] = []
    seen_paths: set[str] = set()
    try:
        for key in ("mesh_ply", "mesh_obj", "gaussians_ply", "collision_mesh"):
            rel = static_scene.get(key)
            if not rel or not isinstance(rel, str):
                continue
            full = os.path.abspath(os.path.join(result_dir, rel))
            if full in seen_paths or not os.path.isfile(full):
                continue
            seen_paths.add(full)
            ext = os.path.splitext(full)[1].lower()
            tmp_path = full + ".gravity_tmp"
            if ext == ".obj":
                _transform_obj_to_path(full, tmp_path, transform_delta)
                staged.append((rel, tmp_path, full))
            elif ext == ".ply":
                _transform_ply_to_path(full, tmp_path, transform_delta)
                staged.append((rel, tmp_path, full))
    except Exception:
        for _, tmp_path, _ in staged:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        raise
    return staged


def _transform_static_scene_assets(
    result_dir: str,
    manifest: dict,
    transform_delta: np.ndarray,
) -> list[str]:
    """Rigidly transform any world-space static scene assets inside ``result_dir``."""
    staged = _stage_static_scene_asset_transforms(result_dir, manifest, transform_delta)
    transformed: list[str] = []
    for rel, tmp_path, full in staged:
        os.replace(tmp_path, full)
        transformed.append(rel)
    return transformed


def _rotation_matrix_from_wxyz(quat_wxyz: list[float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("Cannot build rotation from near-zero quaternion")
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _transform3d_pose_matrix(transform: Transform3d) -> np.ndarray:
    """Convert ``Transform3d`` to a rigid 4x4 pose, ignoring scale."""
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = _rotation_matrix_from_wxyz(transform.rotation)
    M[:3, 3] = np.asarray(transform.translation, dtype=np.float64).reshape(3)
    return M


def _coerce_scale_vector(scale: float | np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(scale, dtype=np.float64)
    if arr.ndim == 0:
        vec = np.full((3,), float(arr), dtype=np.float64)
    else:
        vec = arr.reshape(3)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Object scale must be finite, got {vec.tolist()}")
    if np.any(vec <= 0.0):
        raise ValueError(f"Object scale must be positive, got {vec.tolist()}")
    return vec


def _constant_object_pose_scale(
    pose_scales: list[np.ndarray],
    poses_dir: str | None,
) -> np.ndarray:
    if not pose_scales:
        return np.ones((3,), dtype=np.float64)

    scales = np.stack([_coerce_scale_vector(s) for s in pose_scales], axis=0)
    ref = scales[0]
    if not np.allclose(scales, ref[None, :], rtol=1e-4, atol=1e-6):
        raise ValueError(
            "Object pose JSONs contain varying per-frame scale. A result bundle "
            "stores a single mesh, so dynamic object scale cannot be baked into "
            f"mesh.obj safely. poses_dir={poses_dir!r}, "
            f"min={scales.min(axis=0).tolist()}, max={scales.max(axis=0).tolist()}"
        )
    return ref


def _iter_frame_jsons(directory: str | None) -> list[tuple[int, str]]:
    if not directory or not os.path.isdir(directory):
        return []
    out: list[tuple[int, str]] = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        if not stem.isdigit():
            continue
        out.append((int(stem), path))
    return out


def _infer_n_frames(frames_dir: str | None, *pose_dirs: str | None) -> int:
    frame_indices: list[int] = []
    if frames_dir and os.path.isdir(frames_dir):
        for path in (
            glob.glob(os.path.join(frames_dir, "*.png")) +
            glob.glob(os.path.join(frames_dir, "*.jpg")) +
            glob.glob(os.path.join(frames_dir, "*.jpeg"))
        ):
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem.isdigit():
                frame_indices.append(int(stem))
    for directory in pose_dirs:
        frame_indices.extend(fidx for fidx, _ in _iter_frame_jsons(directory))
    if not frame_indices:
        raise FileNotFoundError(
            "Could not infer frame count from frames_dir or pose directories."
        )
    return max(frame_indices) + 1


def _load_transform_matrices(
    poses_dir: str | None,
    n_frames: int,
    *,
    pose_convention: str = "camera_to_world",
) -> tuple[np.ndarray, np.ndarray]:
    """Load per-frame ``Transform3d`` JSONs into ``(N, 4, 4)`` matrices.

    ``pose_convention`` describes the JSON files. The returned matrices follow
    the same convention unless ``pose_convention="world_to_camera"``, in which
    case they are inverted so callers receive camera-to-world matrices.
    """
    if pose_convention not in {"camera_to_world", "world_to_camera", "as_is"}:
        raise ValueError(f"Unsupported pose convention: {pose_convention!r}")
    matrices = np.tile(np.eye(4, dtype=np.float32), (n_frames, 1, 1))
    valid = np.zeros((n_frames,), dtype=bool)
    for fidx, path in _iter_frame_jsons(poses_dir):
        if not (0 <= fidx < n_frames):
            continue
        M = Transform3d.load(path).to_matrix().astype(np.float32)
        if pose_convention == "world_to_camera":
            M = np.linalg.inv(M).astype(np.float32)
        matrices[fidx] = M
        valid[fidx] = True
    return matrices, valid


def _load_object_to_camera(
    poses_dir: str | None,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load object-to-camera poses as rigid transforms plus mesh-baked scale.

    Some upstream refinement stages use ``Transform3d.scale`` as a convenient
    carrier for learned global object scale. The portable result bundle keeps
    poses as poses: this loader strips that scale from the matrix and returns
    the constant scale vector so it can be baked into ``mesh.obj`` instead.
    """
    matrices = np.tile(np.eye(4, dtype=np.float32), (n_frames, 1, 1))
    valid = np.zeros((n_frames,), dtype=bool)
    pose_scales: list[np.ndarray] = []
    for fidx, path in _iter_frame_jsons(poses_dir):
        if not (0 <= fidx < n_frames):
            continue
        transform = Transform3d.load(path)
        matrices[fidx] = _transform3d_pose_matrix(transform).astype(np.float32)
        valid[fidx] = True
        pose_scales.append(np.asarray(transform.scale, dtype=np.float64))
    return matrices, valid, _constant_object_pose_scale(pose_scales, poses_dir)


def _axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(axis_angle.astype(np.float64)).as_matrix()


def _load_hand_track(track_dir: str | None, n_frames: int) -> dict[str, np.ndarray]:
    """Load one aligned/refined hand-track directory into stacked arrays."""
    betas = np.zeros((10,), dtype=np.float32)
    wrist_orient = np.zeros((n_frames, 3), dtype=np.float32)
    wrist_trans = np.zeros((n_frames, 3), dtype=np.float32)
    finger_pose = np.zeros((n_frames, 15, 3), dtype=np.float32)
    scale = np.ones((n_frames,), dtype=np.float32)
    is_valid = np.zeros((n_frames,), dtype=bool)
    wrist_to_camera = np.tile(np.eye(4, dtype=np.float32), (n_frames, 1, 1))
    got_betas = False

    for fidx, path in _iter_frame_jsons(track_dir):
        if not (0 <= fidx < n_frames):
            continue
        with open(path) as f:
            rec = json.load(f)
        mano = rec.get("mano", {})
        if not got_betas and "betas" in mano:
            betas = np.asarray(mano["betas"], dtype=np.float32).reshape(10)
            got_betas = True
        orient = np.asarray(mano.get("global_orient", [0.0, 0.0, 0.0]),
                            dtype=np.float32).reshape(3)
        hand_pose = np.asarray(mano.get("hand_pose", np.zeros((15, 3))),
                               dtype=np.float32).reshape(15, 3)
        cam_t = np.asarray(rec.get("camera", {}).get("cam_t", [0.0, 0.0, 0.0]),
                           dtype=np.float32).reshape(3)

        wrist_orient[fidx] = orient
        finger_pose[fidx] = hand_pose
        wrist_trans[fidx] = cam_t
        scale[fidx] = float(rec.get("hand_scale", 1.0))
        is_valid[fidx] = True

        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = _axis_angle_to_matrix(orient).astype(np.float32)
        T[:3, 3] = cam_t
        wrist_to_camera[fidx] = T

    return {
        "betas": betas,
        "wrist_orient": wrist_orient,
        "wrist_trans": wrist_trans,
        "finger_pose": finger_pose,
        "scale": scale,
        "is_valid": is_valid,
        "wrist_to_camera": wrist_to_camera,
    }


def _compose_batched(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.einsum("nij,njk->nik", A, B).astype(np.float32)


_GRAVITY_TARGETS = {
    # Name means "this world axis points up"; gravity points opposite it.
    "z_up":   np.array([0.0, 0.0, -1.0], dtype=np.float64),
    "z_down": np.array([0.0, 0.0,  1.0], dtype=np.float64),
    "y_up":   np.array([0.0, -1.0, 0.0], dtype=np.float64),
    "y_down": np.array([0.0,  1.0, 0.0], dtype=np.float64),
    "x_up":   np.array([-1.0, 0.0, 0.0], dtype=np.float64),
    "x_down": np.array([ 1.0, 0.0, 0.0], dtype=np.float64),
}

_GRAVITY_ALIGNMENT_METHOD_Z_UP = "geocalib_opencv_up_to_down_zup_frame"
_GRAVITY_ALIGNMENT_METHOD_VECTOR = "geocalib_opencv_up_to_down_vector_align"


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / n


def _proper_rotation(R: np.ndarray) -> np.ndarray:
    """Project a noisy 3x3 block onto SO(3)."""
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    out = U @ Vt
    if np.linalg.det(out) < 0:
        U[:, -1] *= -1.0
        out = U @ Vt
    return out


def _rotation_between_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return R such that ``R @ source ~= target`` for unit 3-vectors."""
    a = _normalize(source.astype(np.float64))
    b = _normalize(target.astype(np.float64))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-8:
        basis = np.eye(3, dtype=np.float64)
        axis = basis[int(np.argmin(np.abs(a)))]
        axis = _normalize(np.cross(a, axis))
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)

    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + K @ K * ((1.0 - c) / (s * s))


def _target_gravity_vector(target: str) -> np.ndarray:
    if target not in _GRAVITY_TARGETS:
        raise ValueError(
            f"Unsupported gravity target {target!r}. "
            f"Choices: {sorted(_GRAVITY_TARGETS)}"
        )
    return _GRAVITY_TARGETS[target].copy()


def _iter_geocalib_gravity_samples(calibration_path: str) -> list[tuple[int, np.ndarray, float | None]]:
    with open(calibration_path) as f:
        calibration = json.load(f)

    samples: list[tuple[int, np.ndarray, float | None]] = []
    for sample in calibration.get("samples", []):
        gravity = sample.get("gravity", {})
        vec = gravity.get("vector_camera")
        if vec is None:
            continue
        unc = gravity.get("uncertainty")
        unc_val = float(unc) if (unc is not None and np.isfinite(float(unc)) and float(unc) >= 0.0) else None
        samples.append((int(sample.get("frame_index", 0)), _normalize(np.asarray(vec)), unc_val))

    if not samples:
        gravity = calibration.get("gravity", {})
        vec = gravity.get("vector_camera")
        if vec is None:
            raise ValueError(f"No GeoCalib gravity vector in {calibration_path}")
        unc = gravity.get("uncertainty")
        unc_val = float(unc) if (unc is not None and np.isfinite(float(unc)) and float(unc) >= 0.0) else None
        samples.append((0, _normalize(np.asarray(vec)), unc_val))
    return samples


def _geocalib_gravity_to_opencv_camera(gravity_camera: np.ndarray) -> np.ndarray:
    """Convert GeoCalib's vertical vector to result-bundle gravity/down.

    GeoCalib's zero roll/pitch vector is image-up ``[0, -1, 0]`` in the same
    OpenCV camera axes used by this bundle (+Y down, +Z forward). The result
    bundle stores physical gravity/down, so the whole vector is negated. A
    Y-only flip gets level cameras right but leaves pitched-camera Z inverted.
    """
    return _normalize(-np.asarray(gravity_camera, dtype=np.float64))


def _robust_unit_mean(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Uncertainty-weighted Huber/IRLS spherical mean of unit 3-vectors."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0)
    mean = _normalize(np.sum(vectors * w[:, None], axis=0))
    if len(vectors) >= 3:
        delta = np.deg2rad(5.0)
        for _ in range(5):
            dots = np.clip(vectors @ mean, -1.0, 1.0)
            angles = np.arccos(dots)
            huber = np.where(angles <= delta, 1.0, delta / np.maximum(angles, 1e-8))
            mean = _normalize(np.sum(vectors * (w * huber)[:, None], axis=0))
    return mean


def _estimate_world_gravity_and_forward_from_result(
    result_arrays: dict[str, np.ndarray],
    geocalib_calibration_path: str,
) -> tuple[np.ndarray, np.ndarray, list[int], list[list[float]], list[list[float]]]:
    c2w = result_arrays["camera_to_world_transform"]
    camera_valid = result_arrays.get(
        "camera_is_valid",
        np.ones((c2w.shape[0],), dtype=bool),
    ).astype(bool)

    frame_indices: list[int] = []
    gravity_world_samples: list[np.ndarray] = []
    forward_world_samples: list[np.ndarray] = []
    sample_weights: list[float] = []
    for frame_idx, gravity_camera_raw, unc in _iter_geocalib_gravity_samples(geocalib_calibration_path):
        if not (0 <= frame_idx < c2w.shape[0]) or not bool(camera_valid[frame_idx]):
            continue
        R_c2w = _proper_rotation(c2w[frame_idx, :3, :3])
        gravity_camera = _geocalib_gravity_to_opencv_camera(gravity_camera_raw)
        gravity_world_samples.append(_normalize(R_c2w @ gravity_camera))
        forward_world_samples.append(_normalize(R_c2w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)))
        sample_weights.append(1.0 / (unc * unc + 1e-4) if unc is not None else 1.0)
        frame_indices.append(frame_idx)

    if not gravity_world_samples:
        raise RuntimeError(
            "No GeoCalib gravity samples overlapped valid camera poses in result.npz"
        )

    g_stack = np.stack(gravity_world_samples, axis=0)
    w_arr = np.asarray(sample_weights, dtype=np.float64)
    gravity_world = _robust_unit_mean(g_stack, w_arr)
    forward_world = _normalize(np.mean(np.stack(forward_world_samples, axis=0), axis=0))
    return (
        gravity_world,
        forward_world,
        frame_indices,
        [g.tolist() for g in gravity_world_samples],
        [f.tolist() for f in forward_world_samples],
    )


def _gravity_alignment_method(target: str) -> str:
    return _GRAVITY_ALIGNMENT_METHOD_Z_UP if target == "z_up" else _GRAVITY_ALIGNMENT_METHOD_VECTOR


def _z_up_alignment_from_gravity_and_forward(
    gravity_world: np.ndarray,
    forward_world: np.ndarray,
) -> tuple[np.ndarray, dict]:
    z_up = _normalize(-gravity_world)
    y_forward = np.asarray(forward_world, dtype=np.float64)
    y_forward = y_forward - float(np.dot(y_forward, z_up)) * z_up
    if np.linalg.norm(y_forward) < 1e-8:
        # Pick the canonical basis axis least aligned with z_up (avoids pole crash when z_up // [0,1,0]).
        basis_axes = np.eye(3, dtype=np.float64)
        fallback = basis_axes[int(np.argmin(np.abs(z_up)))]
        y_forward = fallback - float(np.dot(fallback, z_up)) * z_up
    y_forward = _normalize(y_forward)
    x_right = _normalize(np.cross(y_forward, z_up))
    y_forward = _normalize(np.cross(z_up, x_right))

    basis = np.stack([x_right, y_forward, z_up], axis=1)
    R_align = basis.T
    return R_align, {
        "x_right_axis_in_pre_alignment_world": x_right.tolist(),
        "y_forward_axis_in_pre_alignment_world": y_forward.tolist(),
        "z_up_axis_in_pre_alignment_world": z_up.tolist(),
        "basis_pre_alignment_world_columns": basis.tolist(),
    }


def _existing_gravity_alignment_transform(arrays: dict[str, np.ndarray]) -> np.ndarray | None:
    applied = arrays.get("gravity_alignment_applied")
    if applied is None or not bool(np.asarray(applied).reshape(-1)[0]):
        return None
    A = arrays.get("gravity_alignment_transform")
    if A is None:
        return None
    return np.asarray(A, dtype=np.float64).reshape(4, 4)


def _undo_existing_gravity_alignment(arrays: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    old_A = _existing_gravity_alignment_transform(arrays)
    if old_A is None:
        return dict(arrays), None

    old_A_inv = np.linalg.inv(old_A)
    out = dict(arrays)
    for key in (
        "camera_to_world_transform",
        "object_to_world_transform",
        "hand_left_wrist_to_world_transform",
        "hand_right_wrist_to_world_transform",
    ):
        if key in out:
            out[key] = _left_multiply_transforms(out[key], old_A_inv.astype(np.float32))
    return out, old_A

def _left_multiply_transforms(T: np.ndarray, A: np.ndarray) -> np.ndarray:
    return np.einsum("ij,njk->nik", A, T).astype(np.float32)


def result_bundle_has_gravity_alignment(result_dir: str, target: str | None = None) -> bool:
    manifest_path = os.path.join(result_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return False
    try:
        with open(manifest_path) as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    alignment = manifest.get("gravity_alignment", {})
    if not bool(alignment.get("enabled", False)):
        return False

    if target is not None and alignment.get("target") != target:
        return False

    method = alignment.get("method")
    if target is not None:
        return method == _gravity_alignment_method(target)
    return method in {_GRAVITY_ALIGNMENT_METHOD_Z_UP, _GRAVITY_ALIGNMENT_METHOD_VECTOR}


def gravity_align_result_bundle(
    result_dir: str,
    geocalib_calibration_path: str,
    *,
    target: str = "z_up",
) -> str:
    """Rotate world-space arrays in ``result.npz`` so gravity matches target.

    GeoCalib stores the image vertical/up direction in camera coordinates. The
    result bundle uses physical gravity/down in OpenCV camera axes (+X right,
    +Y image-down, +Z forward), so the full GeoCalib vector is negated before
    combining it with camera-to-world poses.

    For ``target="z_up"`` the remaining yaw is fixed by projecting the average
    camera-forward direction onto the horizontal plane, yielding a right-handed
    world frame: +Z up, +Y horizontal camera-forward, +X right. Camera-space
    transforms and mesh assets are unchanged.
    """
    expected_method = _gravity_alignment_method(target)
    if result_bundle_has_gravity_alignment(result_dir, target=target):
        print(f"  [skip] result/ already has current gravity_alignment metadata: {result_dir}")
        return os.path.join(result_dir, "result.npz")

    result_npz = os.path.join(result_dir, "result.npz")
    manifest_path = os.path.join(result_dir, "manifest.json")
    if not os.path.exists(result_npz):
        raise FileNotFoundError(f"Missing result bundle NPZ: {result_npz}")
    if not os.path.exists(geocalib_calibration_path):
        raise FileNotFoundError(
            f"Missing GeoCalib calibration JSON: {geocalib_calibration_path}"
        )

    with np.load(result_npz) as npz:
        arrays = {k: npz[k] for k in npz.files}

    pre_arrays, old_alignment = _undo_existing_gravity_alignment(arrays)
    (
        gravity_world,
        forward_world,
        frame_indices,
        gravity_world_samples,
        forward_world_samples,
    ) = _estimate_world_gravity_and_forward_from_result(
        pre_arrays,
        geocalib_calibration_path,
    )
    target_gravity = _target_gravity_vector(target)

    alignment_details: dict = {}
    if target == "z_up":
        R_align, alignment_details = _z_up_alignment_from_gravity_and_forward(
            gravity_world,
            forward_world,
        )
    else:
        R_align = _rotation_between_vectors(gravity_world, target_gravity)

    A = np.eye(4, dtype=np.float32)
    A[:3, :3] = R_align.astype(np.float32)

    arrays_out = dict(pre_arrays)
    for key in (
        "camera_to_world_transform",
        "object_to_world_transform",
        "hand_left_wrist_to_world_transform",
        "hand_right_wrist_to_world_transform",
    ):
        if key in arrays_out:
            arrays_out[key] = _left_multiply_transforms(arrays_out[key], A)

    arrays_out["gravity_alignment_transform"] = A
    arrays_out["gravity_in_world_before_alignment"] = gravity_world.astype(np.float32)
    arrays_out["gravity_target_world"] = target_gravity.astype(np.float32)
    arrays_out["gravity_alignment_applied"] = np.array(True)

    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)

    # Atomic gravity alignment: stage all static-scene asset transforms AND the
    # updated result.npz to temporary files BEFORE committing any replacement so
    # an I/O or OOM error on a large PLY never leaves result.npz ahead of assets.
    A_delta = A.astype(np.float64)
    if old_alignment is not None:
        A_delta = A_delta @ np.linalg.inv(old_alignment.astype(np.float64))
    staged_static_assets = _stage_static_scene_asset_transforms(result_dir, manifest, A_delta)

    tmp_npz = os.path.join(result_dir, "result.gravity_tmp.npz")
    try:
        np.savez(tmp_npz, **arrays_out)
    except Exception:
        for _, tmp_asset, _ in staged_static_assets:
            if os.path.exists(tmp_asset):
                os.remove(tmp_asset)
        if os.path.exists(tmp_npz):
            os.remove(tmp_npz)
        raise

    transformed_static_assets: list[str] = []
    for rel, tmp_asset, full_asset in staged_static_assets:
        os.replace(tmp_asset, full_asset)
        transformed_static_assets.append(rel)
    os.replace(tmp_npz, result_npz)

    if isinstance(manifest.get("static_scene"), dict):
        manifest["static_scene"]["gravity_aligned"] = True
        manifest["static_scene"]["sh_rotated_with_wigner_d"] = True
        manifest["static_scene"]["alignment_transform"] = A.tolist()
        manifest["static_scene"]["transformed_assets"] = transformed_static_assets

    keys = sorted(arrays_out.keys())
    manifest["keys"] = keys
    manifest["gravity_alignment"] = {
        "enabled": True,
        "target": target,
        "target_gravity_world": target_gravity.tolist(),
        "gravity_in_world_before_alignment": gravity_world.tolist(),
        "alignment_transform": A.tolist(),
        "source_calibration_path": geocalib_calibration_path,
        "sample_frame_indices": frame_indices,
        "sample_gravity_vectors_world": gravity_world_samples,
        "sample_camera_forward_vectors_world": forward_world_samples,
        "method": expected_method,
        "geocalib_up_vector_negated_to_gravity": True,
        "sh_rotated_with_wigner_d": True,
        "old_alignment_transform": old_alignment.tolist() if old_alignment is not None else None,
        **alignment_details,
    }
    if target == "z_up":
        manifest["world_coordinate_convention"] = {
            "handedness": "right_handed",
            "x_axis": "right",
            "y_axis": "average_horizontal_camera_forward",
            "z_axis": "up",
            "gravity_axis": "negative_z",
        }
    tmp_manifest = manifest_path + ".gravity_tmp"
    with open(tmp_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_manifest, manifest_path)

    print(
        "  Gravity-aligned result bundle "
        f"({target}; method={expected_method}; "
        f"gravity {gravity_world.tolist()} -> {target_gravity.tolist()})"
    )
    return result_npz

def _resolve_source_path(base_dir: str, raw_path: str) -> str:
    path = Path(raw_path)
    if path.is_absolute():
        return str(path)
    return str(Path(base_dir) / path)


def _rewrite_mtl_to_result(mtl_src: str, result_dir: str) -> list[str]:
    copied_textures: list[str] = []
    mtl_src_dir = os.path.dirname(os.path.abspath(mtl_src))
    mtl_dst = os.path.join(result_dir, os.path.basename(mtl_src))
    lines: list[str] = []

    with open(mtl_src) as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                lines.append(line)
                continue
            parts = stripped.split()
            if parts and parts[0] in _TEXTURE_KEYS and len(parts) >= 2:
                tex_token = parts[-1]
                tex_src = _resolve_source_path(mtl_src_dir, tex_token)
                tex_name = os.path.basename(tex_token)
                if os.path.exists(tex_src):
                    tex_dst = os.path.join(result_dir, tex_name)
                    if os.path.abspath(tex_src) != os.path.abspath(tex_dst):
                        shutil.copy2(tex_src, tex_dst)
                    copied_textures.append(tex_name)
                parts[-1] = tex_name
                lines.append(" ".join(parts) + "\n")
            else:
                lines.append(line)

    with open(mtl_dst, "w") as f:
        f.writelines(lines)
    return copied_textures


def _format_obj_float(x: float) -> str:
    return f"{float(x):.9g}"


def _copy_mesh_assets(
    mesh_path: str,
    result_dir: str,
    dest_name: str = "mesh.obj",
    *,
    vertex_scale: float | np.ndarray | list[float] = 1.0,
) -> dict:
    """Copy OBJ, MTL, and texture files into ``result_dir``.

    OBJ ``mtllib`` entries and MTL texture entries are rewritten to local
    basenames so the bundle is portable even when source assets lived in a
    nested directory. Any object scale is applied directly to vertex positions
    here so exported object transforms remain rigid poses.
    """
    os.makedirs(result_dir, exist_ok=True)
    mesh_src_dir = os.path.dirname(os.path.abspath(mesh_path))
    mesh_dst = os.path.join(result_dir, dest_name)
    mesh_scale = _coerce_scale_vector(vertex_scale)
    apply_vertex_scale = not np.allclose(mesh_scale, np.ones(3), rtol=0.0, atol=1e-12)
    mtl_files: list[str] = []
    obj_lines: list[str] = []

    with open(mesh_path) as f:
        for line in f:
            if line.startswith("mtllib "):
                raw_names = line.strip().split()[1:]
                for raw in raw_names:
                    mtl_src = _resolve_source_path(mesh_src_dir, raw)
                    if os.path.exists(mtl_src):
                        mtl_files.append(mtl_src)
                obj_lines.append(
                    "mtllib " + " ".join(os.path.basename(p) for p in raw_names) + "\n"
                )
            elif apply_vertex_scale and line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    xyz = np.asarray(parts[1:4], dtype=np.float64) * mesh_scale
                    rest = parts[4:]
                    obj_lines.append(
                        "v "
                        + " ".join(_format_obj_float(v) for v in xyz)
                        + ((" " + " ".join(rest)) if rest else "")
                        + "\n"
                    )
                else:
                    obj_lines.append(line)
            elif apply_vertex_scale and line.startswith("vn "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    # Inverse-transpose transform for vertex normals under anisotropic scale.
                    n = np.asarray(parts[1:4], dtype=np.float64) / mesh_scale
                    n_norm = float(np.linalg.norm(n))
                    if n_norm > 1e-12:
                        n = n / n_norm
                    obj_lines.append(
                        "vn " + " ".join(_format_obj_float(v) for v in n) + "\n"
                    )
                else:
                    obj_lines.append(line)
            else:
                obj_lines.append(line)

    with open(mesh_dst, "w") as f:
        f.writelines(obj_lines)

    copied_mtls: list[str] = []
    copied_textures: list[str] = []
    for mtl_src in mtl_files:
        copied_mtls.append(os.path.basename(mtl_src))
        copied_textures.extend(_rewrite_mtl_to_result(mtl_src, result_dir))

    return {
        "mesh": dest_name,
        "materials": sorted(set(copied_mtls)),
        "textures": sorted(set(copied_textures)),
        "vertex_scale_applied": mesh_scale.tolist(),
    }


def _copy_static_scene_assets(
    result_dir: str,
    *,
    scene_mesh_path: str | None = None,
    scene_obj_path: str | None = None,
    scene_gaussians_path: str | None = None,
    scene_collision_mesh_path: str | None = None,
    scene_method: str = "gaussian_wrapping",
) -> dict | None:
    """Copy world-space static scene reconstruction assets into ``result_dir``."""
    info: dict[str, object] = {}

    def _copy_file(src: str | None, dest_name: str) -> str | None:
        if not src or not os.path.isfile(src):
            return None
        dst = os.path.join(result_dir, dest_name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)
        return dest_name

    if scene_mesh_path and os.path.isfile(scene_mesh_path):
        ext = os.path.splitext(scene_mesh_path)[1].lower()
        if ext == ".obj":
            info["mesh_obj"] = _copy_file(scene_mesh_path, "scene_mesh.obj")
        else:
            info["mesh_ply"] = _copy_file(scene_mesh_path, f"scene_mesh{ext or '.ply'}")

    if scene_obj_path and os.path.isfile(scene_obj_path):
        info["mesh_obj"] = _copy_file(scene_obj_path, "scene_mesh.obj")

    if scene_gaussians_path and os.path.isfile(scene_gaussians_path):
        info["gaussians_ply"] = _copy_file(scene_gaussians_path, "scene_gaussians.ply")

    if scene_collision_mesh_path and os.path.isfile(scene_collision_mesh_path):
        coll_ext = os.path.splitext(scene_collision_mesh_path)[1].lower() or ".obj"
        info["collision_mesh"] = _copy_file(
            scene_collision_mesh_path,
            f"scene_collision_mesh{coll_ext}",
        )

    if not info:
        return None
    info["method"] = scene_method
    info["coordinate_frame"] = "world"
    info["gravity_aligned"] = False
    return info


def write_result_bundle(
    result_dir: str,
    frames_dir: str,
    intrinsics_path: str,
    mesh_path: str,
    *,
    object_poses_dir: str | None = None,
    object_scale: float = 1.0,
    camera_to_world_dir: str | None = None,
    camera_pose_convention: str = "camera_to_world",
    left_hand_dir: str | None = None,
    right_hand_dir: str | None = None,
    scene_mesh_path: str | None = None,
    scene_obj_path: str | None = None,
    scene_gaussians_path: str | None = None,
    scene_collision_mesh_path: str | None = None,
    object_gaussians_path: str | None = None,
    object_glb_path: str | None = None,
    fps: float | None = None,
    timestamps_path: str | None = None,
    tracking_mode: list[str] | None = None,
    source_manifest: dict | None = None,
) -> str:
    """Write ``result.npz`` + mesh assets and return the NPZ path."""
    n_frames = _infer_n_frames(
        frames_dir,
        camera_to_world_dir,
        object_poses_dir,
        left_hand_dir,
        right_hand_dir,
    )
    intr = CameraIntrinsics.load(intrinsics_path)
    camera_intrinsics = np.array([intr.fx, intr.fy, intr.cx, intr.cy], dtype=np.float32)

    if camera_to_world_dir and os.path.isdir(camera_to_world_dir):
        camera_to_world_transform, camera_is_valid = _load_transform_matrices(
            camera_to_world_dir,
            n_frames,
            pose_convention=camera_pose_convention,
        )
    else:
        camera_to_world_transform = np.tile(
            np.eye(4, dtype=np.float32), (n_frames, 1, 1)
        )
        camera_is_valid = np.ones((n_frames,), dtype=bool)

    object_to_camera_transform, object_is_valid, object_pose_mesh_scale = _load_object_to_camera(
        object_poses_dir, n_frames,
    )
    object_to_world_transform = _compose_batched(
        camera_to_world_transform, object_to_camera_transform,
    )
    object_scale_vec = _coerce_scale_vector(object_scale)
    object_mesh_vertex_scale = object_pose_mesh_scale * object_scale_vec

    left = _load_hand_track(left_hand_dir, n_frames)
    right = _load_hand_track(right_hand_dir, n_frames)
    left_wrist_to_world = _compose_batched(
        camera_to_world_transform, left["wrist_to_camera"],
    )
    right_wrist_to_world = _compose_batched(
        camera_to_world_transform, right["wrist_to_camera"],
    )

    os.makedirs(result_dir, exist_ok=True)
    # Remove any stale optional scene/object assets from prior runs in this directory.
    for stale_name in (
        "scene_mesh.ply",
        "scene_mesh.obj",
        "scene_gaussians.ply",
        "scene_collision_mesh.obj",
        "scene_collision_mesh.ply",
        "object_gaussians.ply",
        "mesh.glb",
    ):
        stale_path = os.path.join(result_dir, stale_name)
        if os.path.isfile(stale_path):
            os.remove(stale_path)

    mesh_manifest = _copy_mesh_assets(
        mesh_path,
        result_dir,
        dest_name="mesh.obj",
        vertex_scale=object_mesh_vertex_scale,
    )
    if object_glb_path and os.path.isfile(object_glb_path):
        glb_dst = os.path.join(result_dir, "mesh.glb")
        if os.path.abspath(object_glb_path) != os.path.abspath(glb_dst):
            shutil.copy2(object_glb_path, glb_dst)
        mesh_manifest["glb"] = "mesh.glb"
    if object_gaussians_path and os.path.isfile(object_gaussians_path):
        ply_dst = os.path.join(result_dir, "object_gaussians.ply")
        if os.path.abspath(object_gaussians_path) != os.path.abspath(ply_dst):
            shutil.copy2(object_gaussians_path, ply_dst)
        mesh_manifest["gaussians_ply"] = "object_gaussians.ply"

    static_scene_manifest = _copy_static_scene_assets(
        result_dir,
        scene_mesh_path=scene_mesh_path,
        scene_obj_path=scene_obj_path,
        scene_gaussians_path=scene_gaussians_path,
        scene_collision_mesh_path=scene_collision_mesh_path,
    )
    extra_npz: dict[str, np.ndarray] = {}
    if fps is not None and np.isfinite(float(fps)) and float(fps) > 0:
        extra_npz["fps"] = np.float32(fps)
    if tracking_mode is not None and len(tracking_mode) == n_frames:
        mode_map = {"visual": 0, "observed": 0, "reacquired": 1, "hand": 2, "hold": 3, "interpolated": 4, "missing": 5}
        extra_npz["object_tracking_status"] = np.asarray(
            [mode_map.get(str(m), 5) for m in tracking_mode], dtype=np.uint8
        )
    if timestamps_path and os.path.isfile(timestamps_path):
        try:
            with open(timestamps_path) as tf:
                ts_meta = json.load(tf)
            ts_frames = ts_meta.get("frames", [])
            if len(ts_frames) >= n_frames:
                extra_npz["frame_timestamps_sec"] = np.asarray(
                    [float(ts_frames[i].get("pts_sec", i / float(fps or 30.0))) for i in range(n_frames)],
                    dtype=np.float64,
                )
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    result_npz = os.path.join(result_dir, "result.npz")
    tmp_npz = os.path.join(result_dir, "result.write_tmp.npz")
    np.savez(
        tmp_npz,
        camera_to_world_transform=camera_to_world_transform,
        camera_is_valid=camera_is_valid,
        camera_intrinsics=camera_intrinsics,
        camera_image_size=np.array([intr.width, intr.height], dtype=np.int32),
        object_to_camera_transform=object_to_camera_transform,
        object_to_world_transform=object_to_world_transform,
        object_scale=np.float32(1.0),
        object_is_valid=object_is_valid,
        hand_left_betas=left["betas"],
        hand_left_wrist_orient_in_camera=left["wrist_orient"],
        hand_left_wrist_trans_in_camera=left["wrist_trans"],
        hand_left_wrist_to_camera_transform=left["wrist_to_camera"],
        hand_left_wrist_to_world_transform=left_wrist_to_world,
        hand_left_finger_pose=left["finger_pose"],
        hand_left_scale=left["scale"],
        hand_left_is_valid=left["is_valid"],
        hand_right_betas=right["betas"],
        hand_right_wrist_orient_in_camera=right["wrist_orient"],
        hand_right_wrist_trans_in_camera=right["wrist_trans"],
        hand_right_wrist_to_camera_transform=right["wrist_to_camera"],
        hand_right_wrist_to_world_transform=right_wrist_to_world,
        hand_right_finger_pose=right["finger_pose"],
        hand_right_scale=right["scale"],
        hand_right_is_valid=right["is_valid"],
        **extra_npz,
    )
    os.replace(tmp_npz, result_npz)

    with np.load(result_npz) as npz:
        result_keys = sorted(npz.files)

    manifest = {
        "schema_version": 1,
        "n_frames": n_frames,
        **({"fps": float(fps)} if (fps is not None and np.isfinite(float(fps)) and float(fps) > 0) else {}),
        "result_npz": "result.npz",
        "camera_pose_convention": "camera_to_world",
        "mesh": mesh_manifest,
        **({"static_scene": static_scene_manifest} if static_scene_manifest is not None else {}),
        "sources": {
            "frames_dir": frames_dir,
            "intrinsics_path": intrinsics_path,
            "mesh_path": mesh_path,
            "object_poses_dir": object_poses_dir,
            "object_scale": 1.0,
            "input_object_scale_baked_into_mesh": object_scale,
            "object_pose_scale_baked_into_mesh": object_pose_mesh_scale.tolist(),
            "object_mesh_vertex_scale_applied": object_mesh_vertex_scale.tolist(),
            "object_transform_convention": "rigid_pose_no_scale",
            "camera_to_world_dir": camera_to_world_dir,
            "input_camera_pose_convention": camera_pose_convention,
            "left_hand_dir": left_hand_dir,
            "right_hand_dir": right_hand_dir,
            "scene_mesh_path": scene_mesh_path,
            "scene_obj_path": scene_obj_path,
            "scene_gaussians_path": scene_gaussians_path,
            "scene_collision_mesh_path": scene_collision_mesh_path,
            "object_gaussians_path": object_gaussians_path,
            "object_glb_path": object_glb_path,
            "timestamps_path": timestamps_path,
            **(source_manifest or {}),
        },
        "keys": result_keys,
    }
    tmp_manifest = os.path.join(result_dir, "manifest.write_tmp.json")
    with open(tmp_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_manifest, os.path.join(result_dir, "manifest.json"))

    return result_npz


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result_dir", required=True)
    p.add_argument("--frames_dir", required=True)
    p.add_argument("--intrinsics_path", required=True)
    p.add_argument("--mesh_path", required=True)
    p.add_argument("--object_poses_dir", default=None)
    p.add_argument("--object_scale", type=float, default=1.0)
    p.add_argument("--camera_to_world_dir", default=None)
    p.add_argument("--camera_pose_convention", default="camera_to_world",
                   choices=("camera_to_world", "world_to_camera", "as_is"))
    p.add_argument("--left_hand_dir", default=None)
    p.add_argument("--right_hand_dir", default=None)
    p.add_argument("--scene_mesh_path", default=None)
    p.add_argument("--scene_obj_path", default=None)
    p.add_argument("--scene_gaussians_path", default=None)
    p.add_argument("--scene_collision_mesh_path", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out = write_result_bundle(
        result_dir=args.result_dir,
        frames_dir=args.frames_dir,
        intrinsics_path=args.intrinsics_path,
        mesh_path=args.mesh_path,
        object_poses_dir=args.object_poses_dir,
        object_scale=args.object_scale,
        camera_to_world_dir=args.camera_to_world_dir,
        camera_pose_convention=args.camera_pose_convention,
        left_hand_dir=args.left_hand_dir,
        right_hand_dir=args.right_hand_dir,
        scene_mesh_path=args.scene_mesh_path,
        scene_obj_path=args.scene_obj_path,
        scene_gaussians_path=args.scene_gaussians_path,
        scene_collision_mesh_path=args.scene_collision_mesh_path,
    )
    print(f"Wrote result bundle -> {out}")


if __name__ == "__main__":
    main()
