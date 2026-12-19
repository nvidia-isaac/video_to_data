# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Niantic SPZ v2 compliant binary encoder/decoder and 3DGS PLY converter.

Implements the official Niantic SPZ v2 wire format:
- Gzip-compressed binary stream
- 16-byte little-endian header:
    ``magic``          uint32 = ``0x5053474e`` ("NGSP")
    ``version``        uint32 = ``2``
    ``numPoints``      uint32
    ``shDegree``       uint8  (0..3)
    ``fractionalBits`` uint8  (default 12 -> 0.244 mm precision, +-2048 m range)
    ``flags``          uint8  (bit 0 = antialiased)
    ``reserved``       uint8  = 0
- Packed SoA payload:
    1. ``positions``: ``N * 3`` signed 24-bit fixed-point little-endian integers
    2. ``alphas``:    ``N`` uint8 sigmoid opacities
    3. ``colors``:    ``N * 3`` uint8 DC SH (``colorScale = 0.15``)
    4. ``scales``:    ``N * 3`` uint8 log-scales (``(s + 10.0) * 16.0``)
    5. ``rotations``: ``N * 3`` uint8 quantized unit quaternion ``(x, y, z)`` with ``w >= 0``
    6. ``sh``:        ``N * 3 * K`` uint8 quantized higher-order SH (interleaved RGB per coeff)
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_dataset.sh_rotation import (
    REST_COEFFS_TO_SH_DEGREE,
    SH_DEGREE_TO_REST_COEFFS,
    rotate_sh_f_rest,
)

SPZ_MAGIC = 0x5053474E
SPZ_VERSION = 2
SPZ_FLAG_ANTIALIASED = 0x1
SPZ_COLOR_SCALE = 0.15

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


@dataclass
class GaussianCloud:
    """In-memory 3D Gaussian Splatting cloud in standard 3DGS PLY conventions.

    Attributes
    ----------
    positions:
        ``(N, 3)`` float32 world-space Gaussian centers.
    scales:
        ``(N, 3)`` float32 log-scales (``scale_0, scale_1, scale_2``).
    rotations:
        ``(N, 4)`` float32 unit quaternions in ``[w, x, y, z]`` order
        (``rot_0, rot_1, rot_2, rot_3``).
    opacities:
        ``(N,)`` float32 opacity logits (``alpha = sigmoid(opacities)``).
    f_dc:
        ``(N, 3)`` float32 degree-0 SH coefficients (``f_dc_0..2``).
    f_rest:
        ``(N, 3 * K)`` float32 higher-order SH coefficients in 3DGS PLY
        channel-major layout ``[R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}]``,
        where ``K in {0, 3, 8, 15}``.
    sh_degree:
        Maximum SH degree ``0, 1, 2, or 3``.
    antialiased:
        Whether Gaussians were trained with Mip-Splatting / antialiasing filter.
    """

    positions: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    f_dc: np.ndarray
    f_rest: np.ndarray
    sh_degree: int = 0
    antialiased: bool = False

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float32).reshape(-1, 3)
        n = self.positions.shape[0]
        self.scales = np.asarray(self.scales, dtype=np.float32).reshape(n, 3)
        self.rotations = np.asarray(self.rotations, dtype=np.float32).reshape(n, 4)
        self.opacities = np.asarray(self.opacities, dtype=np.float32).reshape(n)
        self.f_dc = np.asarray(self.f_dc, dtype=np.float32).reshape(n, 3)
        if self.f_rest is None or np.asarray(self.f_rest).size == 0:
            self.f_rest = np.zeros((n, 0), dtype=np.float32)
            self.sh_degree = 0
        else:
            self.f_rest = np.asarray(self.f_rest, dtype=np.float32).reshape(n, -1)
            if self.f_rest.shape[1] % 3 != 0:
                raise ValueError(f"f_rest columns must be divisible by 3, got {self.f_rest.shape}")
            k = self.f_rest.shape[1] // 3
            if k not in REST_COEFFS_TO_SH_DEGREE:
                raise ValueError(f"Unsupported f_rest per-channel count K={k}")
            self.sh_degree = REST_COEFFS_TO_SH_DEGREE[k]

    @property
    def num_points(self) -> int:
        return int(self.positions.shape[0])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p_clip = np.clip(p.astype(np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), 0.0, 255.0).astype(np.uint8)


def _quantize_sh_u8(values: np.ndarray, bits: int) -> np.ndarray:
    """Quantize SH values in ``[-1, 1]`` to Niantic SPZ bucketed uint8."""
    bucket_size = 1 << (8 - bits)
    scaled = np.rint(values.astype(np.float64) * 128.0 + 128.0)
    quantized = np.floor((scaled + (bucket_size / 2.0)) / float(bucket_size)) * float(bucket_size)
    return np.clip(quantized, 0.0, 255.0).astype(np.uint8)


def encode_spz(
    cloud: GaussianCloud,
    *,
    fractional_bits: int = 12,
    sh1_bits: int = 5,
    sh_rest_bits: int = 4,
    compresslevel: int = 6,
) -> bytes:
    """Encode a ``GaussianCloud`` into Niantic SPZ v2 gzip-compressed bytes."""
    n = cloud.num_points
    sh_degree = int(cloud.sh_degree)
    if sh_degree not in SH_DEGREE_TO_REST_COEFFS:
        raise ValueError(f"Unsupported sh_degree={sh_degree}; expected 0..3")
    if not (0 <= fractional_bits <= 23):
        raise ValueError(f"fractional_bits must be in [0, 23], got {fractional_bits}")

    flags = SPZ_FLAG_ANTIALIASED if cloud.antialiased else 0
    header = struct.pack(
        "<IIIBBBB",
        SPZ_MAGIC,
        SPZ_VERSION,
        n,
        sh_degree,
        int(fractional_bits),
        flags,
        0,
    )

    # 1. Positions: signed 24-bit fixed-point little-endian (N * 3 * 3 bytes)
    scale_pos = float(1 << int(fractional_bits))
    pos_fixed = np.rint(cloud.positions.astype(np.float64) * scale_pos)
    pos_fixed = np.clip(pos_fixed, -(1 << 23), (1 << 23) - 1).astype(np.int32)
    pos_u32 = pos_fixed.astype(np.uint32)
    pos_bytes = np.empty((n, 3, 3), dtype=np.uint8)
    pos_bytes[:, :, 0] = (pos_u32 & 0xFF).astype(np.uint8)
    pos_bytes[:, :, 1] = ((pos_u32 >> 8) & 0xFF).astype(np.uint8)
    pos_bytes[:, :, 2] = ((pos_u32 >> 16) & 0xFF).astype(np.uint8)

    # 2. Alphas: uint8 sigmoid opacity (N bytes)
    alphas_u8 = _to_uint8(_sigmoid(cloud.opacities) * 255.0)

    # 3. Colors: uint8 DC SH with SPZ_COLOR_SCALE = 0.15 (N * 3 bytes)
    colors_u8 = _to_uint8(cloud.f_dc.astype(np.float64) * (SPZ_COLOR_SCALE * 255.0) + 127.5)

    # 4. Scales: uint8 log-scales (N * 3 bytes)
    scales_u8 = _to_uint8((cloud.scales.astype(np.float64) + 10.0) * 16.0)

    # 5. Rotations: normalize wxyz, canonicalize w >= 0, pack xyz into uint8 (N * 3 bytes)
    q = cloud.rotations.astype(np.float64)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    valid_q = q_norm[:, 0] > 1e-12
    q_unit = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1))
    if np.any(valid_q):
        q_unit[valid_q] = q[valid_q] / q_norm[valid_q]
    flip = q_unit[:, 0] < 0.0
    q_unit[flip] *= -1.0
    rot_u8 = _to_uint8(q_unit[:, 1:4] * 127.5 + 127.5)

    # 6. Higher-order SH: PLY (N, 3, K) -> SPZ interleaved (N, K, 3) uint8
    k = SH_DEGREE_TO_REST_COEFFS[sh_degree]
    if k > 0:
        # Reshape PLY channel-major (N, 3, K) -> (N, K, 3)
        sh_interleaved = np.transpose(cloud.f_rest.reshape(n, 3, k), (0, 2, 1))
        sh_u8 = np.empty((n, k, 3), dtype=np.uint8)
        n_deg1 = min(3, k)
        sh_u8[:, :n_deg1, :] = _quantize_sh_u8(sh_interleaved[:, :n_deg1, :], sh1_bits)
        if k > n_deg1:
            sh_u8[:, n_deg1:, :] = _quantize_sh_u8(sh_interleaved[:, n_deg1:, :], sh_rest_bits)
        sh_bytes = sh_u8.tobytes()
    else:
        sh_bytes = b""

    payload = b"".join(
        [
            header,
            pos_bytes.tobytes(),
            alphas_u8.tobytes(),
            colors_u8.tobytes(),
            scales_u8.tobytes(),
            rot_u8.tobytes(),
            sh_bytes,
        ]
    )
    return gzip.compress(payload, compresslevel=compresslevel)


def decode_spz(data: bytes) -> GaussianCloud:
    """Decode Niantic SPZ v2 bytes (gzipped or raw uncompressed) into a ``GaussianCloud``."""
    raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
    if len(raw) < 16:
        raise ValueError(f"Truncated SPZ header: got {len(raw)} bytes")

    magic, version, num_points, sh_degree, frac_bits, flags, _reserved = struct.unpack(
        "<IIIBBBB", raw[:16]
    )
    if magic != SPZ_MAGIC:
        raise ValueError(f"Invalid SPZ magic 0x{magic:08x}; expected 0x{SPZ_MAGIC:08x}")
    if version != SPZ_VERSION:
        raise ValueError(f"Unsupported SPZ version {version}; expected {SPZ_VERSION}")
    if sh_degree not in SH_DEGREE_TO_REST_COEFFS:
        raise ValueError(f"Unsupported SPZ sh_degree {sh_degree}")

    n = int(num_points)
    k = SH_DEGREE_TO_REST_COEFFS[sh_degree]
    expected_len = 16 + n * (9 + 1 + 3 + 3 + 3 + 3 * k)
    if len(raw) < expected_len:
        raise ValueError(
            f"Truncated SPZ payload: expected {expected_len} bytes for N={n}, sh={sh_degree}, got {len(raw)}"
        )

    off = 16

    # 1. Positions (24-bit signed fixed point)
    pos_len = n * 9
    pos_b = np.frombuffer(raw, dtype=np.uint8, count=pos_len, offset=off).reshape(n, 3, 3)
    off += pos_len
    pos_u = (
        pos_b[:, :, 0].astype(np.int32)
        | (pos_b[:, :, 1].astype(np.int32) << 8)
        | (pos_b[:, :, 2].astype(np.int32) << 16)
    )
    pos_s = np.where((pos_u & 0x800000) != 0, pos_u - 0x1000000, pos_u)
    positions = (pos_s.astype(np.float64) / float(1 << int(frac_bits))).astype(np.float32)

    # 2. Alphas
    alphas_u8 = np.frombuffer(raw, dtype=np.uint8, count=n, offset=off)
    off += n
    opacities = _logit(alphas_u8.astype(np.float64) / 255.0).astype(np.float32)

    # 3. Colors (DC SH)
    colors_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=off).reshape(n, 3)
    off += n * 3
    f_dc = (((colors_u8.astype(np.float64) / 255.0) - 0.5) / SPZ_COLOR_SCALE).astype(np.float32)

    # 4. Scales (log-scale)
    scales_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=off).reshape(n, 3)
    off += n * 3
    scales = (scales_u8.astype(np.float64) / 16.0 - 10.0).astype(np.float32)

    # 5. Rotations (xyz -> wxyz with w >= 0)
    rot_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3, offset=off).reshape(n, 3)
    off += n * 3
    q_xyz = rot_u8.astype(np.float64) / 127.5 - 1.0
    q_w = np.sqrt(np.maximum(0.0, 1.0 - np.sum(q_xyz * q_xyz, axis=-1, keepdims=True)))
    rotations = np.concatenate([q_w, q_xyz], axis=-1)
    q_norms = np.linalg.norm(rotations, axis=-1, keepdims=True)
    rotations = (rotations / np.maximum(q_norms, 1e-12)).astype(np.float32)

    # 6. Higher-order SH (SPZ interleaved (N, K, 3) -> PLY channel-major (N, 3 * K))
    if k > 0:
        sh_u8 = np.frombuffer(raw, dtype=np.uint8, count=n * 3 * k, offset=off).reshape(n, k, 3)
        sh_f = (sh_u8.astype(np.float64) - 128.0) / 128.0
        f_rest = np.transpose(sh_f, (0, 2, 1)).reshape(n, 3 * k).astype(np.float32)
    else:
        f_rest = np.zeros((n, 0), dtype=np.float32)

    return GaussianCloud(
        positions=positions,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        f_dc=f_dc,
        f_rest=f_rest,
        sh_degree=sh_degree,
        antialiased=bool(flags & SPZ_FLAG_ANTIALIASED),
    )


def write_spz(
    path: str | Path,
    cloud: GaussianCloud,
    *,
    fractional_bits: int = 12,
    sh1_bits: int = 5,
    sh_rest_bits: int = 4,
    compresslevel: int = 6,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = encode_spz(
        cloud,
        fractional_bits=fractional_bits,
        sh1_bits=sh1_bits,
        sh_rest_bits=sh_rest_bits,
        compresslevel=compresslevel,
    )
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def read_spz(path: str | Path) -> GaussianCloud:
    return decode_spz(Path(path).read_bytes())


def _parse_ply_header(header_lines: list[bytes]) -> tuple[str, list[tuple[str, int, list[tuple[str, ...]]]]]:
    fmt = None
    elements: list[tuple[str, int, list[tuple[str, ...]]]] = []
    for raw_line in header_lines:
        text = raw_line.decode("ascii", errors="strict").strip()
        parts = text.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property" and elements:
            if parts[1] == "list" and len(parts) >= 5:
                elements[-1][2].append(("list", parts[2], parts[3], parts[4]))
            elif len(parts) >= 3:
                elements[-1][2].append(("scalar", parts[1], parts[2]))
    if fmt is None:
        raise ValueError("PLY header missing format specification")
    return fmt, elements


def _skip_binary_element(
    body: bytes,
    offset: int,
    count: int,
    props: list[tuple[str, ...]],
    endian: str,
) -> int:
    has_list = any(p[0] == "list" for p in props)
    if not has_list:
        row_size = sum(np.dtype(endian + _PLY_SCALAR_DTYPES[p[1]]).itemsize for p in props)
        return offset + count * row_size
    pos = offset
    for _ in range(count):
        for prop in props:
            if prop[0] == "scalar":
                pos += np.dtype(endian + _PLY_SCALAR_DTYPES[prop[1]]).itemsize
            else:
                cnt_dt = np.dtype(endian + _PLY_SCALAR_DTYPES[prop[1]])
                item_dt = np.dtype(endian + _PLY_SCALAR_DTYPES[prop[2]])
                n_items = int(np.frombuffer(body, dtype=cnt_dt, count=1, offset=pos)[0])
                pos += cnt_dt.itemsize + n_items * item_dt.itemsize
    return pos


def _bake_mip_filter(
    log_scales: np.ndarray, logits: np.ndarray, radius: np.ndarray,
) -> None:
    """Convert GW's bounded-opacity checkpoint to renderer-independent splats.

    GW stores raw parameters plus a world-space standard deviation per point.
    Preserve integrated opacity when broadening the covariance. This is separate
    from the screen-space antialiasing flag. Work in log space in small chunks
    so very thin splats and multi-million-point scenes are safe.
    """
    if not np.isfinite(radius).all() or np.any(radius < 0):
        raise ValueError("filter_3D must contain finite, non-negative radii")
    for offset in range(0, len(radius), 262144):
        sl = slice(offset, offset + 262144)
        positive = radius[sl] > 0
        if not np.any(positive):
            continue
        s = log_scales[sl][positive].astype(np.float64)
        f = np.log(radius[sl][positive].astype(np.float64))[:, None]
        filtered = 0.5 * np.logaddexp(2 * s, 2 * f)
        # log(sigmoid(a) * prod(sigma / filtered_sigma))
        a = logits[sl][positive].astype(np.float64)
        log_alpha = -np.logaddexp(0.0, -a) + (s - filtered).sum(axis=1)
        log_scales[sl][positive] = filtered
        logits[sl][positive] = log_alpha - np.log(np.maximum(-np.expm1(log_alpha), 1e-30))


def read_gaussian_ply(path: str | Path) -> GaussianCloud:
    """Read a standard 3DGS PLY file (binary or ASCII) into a ``GaussianCloud``."""
    ply_path = Path(path)
    with ply_path.open("rb") as f:
        header_lines: list[bytes] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Malformed PLY header (missing end_header): {ply_path}")
            header_lines.append(line)
            if line.strip() == b"end_header":
                break
        body = f.read()

    fmt, elements = _parse_ply_header(header_lines)
    vertex_idx = next((i for i, e in enumerate(elements) if e[0] == "vertex"), None)
    if vertex_idx is None:
        raise ValueError(f"PLY file has no vertex element: {ply_path}")

    _, vertex_count, vertex_props = elements[vertex_idx]
    if any(p[0] == "list" for p in vertex_props):
        raise ValueError(f"Unsupported list property on vertex element in {ply_path}")

    prop_names = [p[2] for p in vertex_props]
    prop_set = set(prop_names)
    if not {"x", "y", "z"}.issubset(prop_set):
        raise ValueError(f"PLY vertex element missing x/y/z in {ply_path}")

    if fmt in {"binary_little_endian", "binary_big_endian"}:
        endian = "<" if fmt == "binary_little_endian" else ">"
        offset = 0
        for elem_name, elem_count, elem_props in elements[:vertex_idx]:
            offset = _skip_binary_element(body, offset, elem_count, elem_props, endian)
        fields = [(p[2], endian + _PLY_SCALAR_DTYPES[p[1]]) for p in vertex_props]
        dtype = np.dtype(fields)
        n_bytes = vertex_count * dtype.itemsize
        if len(body) < offset + n_bytes:
            raise ValueError(f"Truncated binary PLY {ply_path}")
        verts = np.frombuffer(body, dtype=dtype, count=vertex_count, offset=offset)

        def _get(name: str, default: float) -> np.ndarray:
            if name in prop_set:
                return verts[name].astype(np.float32)
            return np.full((vertex_count,), default, dtype=np.float32)

    elif fmt == "ascii":
        lines = body.decode("ascii").splitlines()
        line_offset = sum(e[1] for e in elements[:vertex_idx])
        rows = lines[line_offset : line_offset + vertex_count]
        data = np.zeros((vertex_count, len(prop_names)), dtype=np.float32)
        for r_idx, row in enumerate(rows):
            toks = row.strip().split()
            for c_idx in range(min(len(toks), len(prop_names))):
                data[r_idx, c_idx] = float(toks[c_idx])
        idx_map = {name: i for i, name in enumerate(prop_names)}

        def _get(name: str, default: float) -> np.ndarray:
            if name in idx_map:
                return data[:, idx_map[name]]
            return np.full((vertex_count,), default, dtype=np.float32)

    else:
        raise ValueError(f"Unsupported PLY format {fmt!r}")

    positions = np.stack([_get("x", 0.0), _get("y", 0.0), _get("z", 0.0)], axis=-1)
    scales = np.stack(
        [_get("scale_0", -4.0), _get("scale_1", -4.0), _get("scale_2", -4.0)], axis=-1
    )
    rotations = np.stack(
        [_get("rot_0", 1.0), _get("rot_1", 0.0), _get("rot_2", 0.0), _get("rot_3", 0.0)],
        axis=-1,
    )
    opacities = _get("opacity", 2.0)
    if "filter_3D" in prop_set:
        if not {"scale_0", "scale_1", "scale_2", "opacity"} <= prop_set:
            raise ValueError("filter_3D requires log scales and opacity logits")
        _bake_mip_filter(scales, opacities, _get("filter_3D", 0.0))

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(prop_set):
        f_dc = np.stack([_get("f_dc_0", 0.0), _get("f_dc_1", 0.0), _get("f_dc_2", 0.0)], axis=-1)
    elif {"red", "green", "blue"}.issubset(prop_set):
        rgb = np.stack([_get("red", 128.0), _get("green", 128.0), _get("blue", 128.0)], axis=-1)
        f_dc = ((rgb / 255.0) - 0.5) / 0.28209479177387814
    else:
        f_dc = np.zeros((vertex_count, 3), dtype=np.float32)

    f_rest_names = sorted(
        (name for name in prop_set if name.startswith("f_rest_") and name[7:].isdigit()),
        key=lambda s: int(s[7:]),
    )
    if f_rest_names:
        f_rest = np.stack([_get(name, 0.0) for name in f_rest_names], axis=-1)
        sh_degree = REST_COEFFS_TO_SH_DEGREE.get(len(f_rest_names) // 3, 0)
    else:
        f_rest = np.zeros((vertex_count, 0), dtype=np.float32)
        sh_degree = 0

    return GaussianCloud(
        positions=positions,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        f_dc=f_dc,
        f_rest=f_rest,
        sh_degree=sh_degree,
    )


def write_gaussian_ply(path: str | Path, cloud: GaussianCloud, *, binary: bool = True) -> Path:
    """Write a ``GaussianCloud`` to standard 3DGS PLY format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.num_points
    n_rest = cloud.f_rest.shape[1]

    prop_names = [
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *[f"f_rest_{i}" for i in range(n_rest)],
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    fmt_line = "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    header_lines = [
        "ply",
        fmt_line,
        f"element vertex {n}",
        *[f"property float {name}" for name in prop_names],
        "end_header",
    ]
    header = ("\n".join(header_lines) + "\n").encode("ascii")

    dtype = np.dtype([(name, "<f4") for name in prop_names])
    arr = np.zeros(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = cloud.positions[:, 0], cloud.positions[:, 1], cloud.positions[:, 2]
    arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = cloud.f_dc[:, 0], cloud.f_dc[:, 1], cloud.f_dc[:, 2]
    for i in range(n_rest):
        arr[f"f_rest_{i}"] = cloud.f_rest[:, i]
    arr["opacity"] = cloud.opacities
    arr["scale_0"], arr["scale_1"], arr["scale_2"] = (
        cloud.scales[:, 0],
        cloud.scales[:, 1],
        cloud.scales[:, 2],
    )
    arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
        cloud.rotations[:, 0],
        cloud.rotations[:, 1],
        cloud.rotations[:, 2],
        cloud.rotations[:, 3],
    )

    tmp = out.with_suffix(out.suffix + ".tmp")
    if binary:
        tmp.write_bytes(header + arr.tobytes())
    else:
        rows = []
        for idx in range(n):
            vals = [f"{float(arr[name][idx]):.7g}" for name in prop_names]
            rows.append(" ".join(vals) + "\n")
        tmp.write_bytes(header + "".join(rows).encode("ascii"))
    tmp.replace(out)
    return out


def ply_to_spz(
    ply_path: str | Path,
    spz_path: str | Path,
    *,
    fractional_bits: int = 12,
    sh1_bits: int = 5,
    sh_rest_bits: int = 4,
) -> Path:
    """Convert a 3DGS ``.ply`` file to compressed Niantic SPZ v2 ``.spz``."""
    cloud = read_gaussian_ply(ply_path)
    return write_spz(
        spz_path,
        cloud,
        fractional_bits=fractional_bits,
        sh1_bits=sh1_bits,
        sh_rest_bits=sh_rest_bits,
    )


def spz_to_ply(spz_path: str | Path, ply_path: str | Path, *, binary: bool = True) -> Path:
    """Convert a Niantic SPZ v2 ``.spz`` file back to a 3DGS ``.ply``."""
    cloud = read_spz(spz_path)
    return write_gaussian_ply(ply_path, cloud, binary=binary)


def transform_gaussian_cloud(cloud: GaussianCloud, transform: np.ndarray) -> GaussianCloud:
    """Apply a rigid 4x4 transform (position, quaternion, and exact Wigner-D SH rotation)."""
    T = np.asarray(transform, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3]

    pos_t = (cloud.positions.astype(np.float64) @ R.T + t).astype(np.float32)

    q_xyzw = Rotation.from_matrix(R).as_quat()
    q_r = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    q = cloud.rotations.astype(np.float64)
    qn = np.linalg.norm(q, axis=-1, keepdims=True)
    q_unit = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
    w1, x1, y1, z1 = q_r
    w2, x2, y2, z2 = q_unit[:, 0], q_unit[:, 1], q_unit[:, 2], q_unit[:, 3]
    q_rot = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )
    q_rot /= np.maximum(np.linalg.norm(q_rot, axis=-1, keepdims=True), 1e-12)

    f_rest_rot = (
        rotate_sh_f_rest(cloud.f_rest, R).astype(np.float32)
        if cloud.f_rest.shape[1] > 0
        else cloud.f_rest.copy()
    )

    return GaussianCloud(
        positions=pos_t,
        scales=cloud.scales.copy(),
        rotations=q_rot.astype(np.float32),
        opacities=cloud.opacities.copy(),
        f_dc=cloud.f_dc.copy(),
        f_rest=f_rest_rot,
        sh_degree=cloud.sh_degree,
        antialiased=cloud.antialiased,
    )
