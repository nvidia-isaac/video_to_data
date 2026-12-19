# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact Real Spherical Harmonics Wigner-D rotation matrices (degrees 1-3).

Matches the exact real SH basis and sign conventions of standard 3D Gaussian
Splatting (``graphdeco-inria/gaussian-splatting``, ``utils/sh_utils.py``):

- Degree 0 (1 coeff, ``f_dc``):
    ``Y_0^0 = SH_C0``
- Degree 1 (3 coeffs, ``f_rest[0:3]`` per channel):
    ``[-SH_C1 * y, +SH_C1 * z, -SH_C1 * x]``
- Degree 2 (5 coeffs, ``f_rest[3:8]`` per channel):
    ``[C2_0*x*y, C2_1*y*z, C2_2*(2*z^2 - x^2 - y^2), C2_3*x*z, C2_4*(x^2 - y^2)]``
- Degree 3 (7 coeffs, ``f_rest[8:15]`` per channel):
    ``[C3_0*y*(3x^2-y^2), C3_1*x*y*z, C3_2*y*(4z^2-x^2-y^2),``
    `` C3_3*z*(2z^2-3x^2-3y^2), C3_4*x*(4z^2-x^2-y^2),``
    `` C3_5*z*(x^2-y^2), C3_6*x*(x^2-3y^2)]``

For a rigid rotation ``R in SO(3)`` mapping world vectors ``v -> R @ v``,
the rotated SH coefficients ``c' = D^(l)(R) @ c`` satisfy:
    ``sum_m c'_m Y_l^m(R @ v) == sum_m c_m Y_l^m(v)``
for all unit viewing directions ``v in S^2``.
"""

from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# Number of higher-order (f_rest) coefficients per RGB channel for each SH degree.
SH_DEGREE_TO_REST_COEFFS: dict[int, int] = {0: 0, 1: 3, 2: 8, 3: 15}
REST_COEFFS_TO_SH_DEGREE: dict[int, int] = {0: 0, 3: 1, 8: 2, 15: 3}


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Return ``(n, 3)`` deterministic quasi-uniform unit vectors on ``S^2``."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / float(n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden_angle * idx
    pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    return pts


def sh_basis_band(degree: int, directions: np.ndarray) -> np.ndarray:
    """Evaluate real SH basis functions for a single band ``l in {0, 1, 2, 3}``.

    Parameters
    ----------
    degree:
        Band index ``0, 1, 2, or 3``.
    directions:
        Unit 3D direction vectors of shape ``(..., 3)``.

    Returns
    -------
    np.ndarray
        Basis evaluations of shape ``(..., 2*degree + 1)``.
    """
    d = np.asarray(directions, dtype=np.float64)
    if d.shape[-1] != 3:
        raise ValueError(f"Expected directions with last dim 3, got {d.shape}")
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    d = d / np.maximum(norm, 1e-12)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]

    if degree == 0:
        return np.full(d.shape[:-1] + (1,), SH_C0, dtype=np.float64)
    if degree == 1:
        return np.stack([-SH_C1 * y, SH_C1 * z, -SH_C1 * x], axis=-1)
    if degree == 2:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            [
                SH_C2[0] * (x * y),
                SH_C2[1] * (y * z),
                SH_C2[2] * (2.0 * zz - xx - yy),
                SH_C2[3] * (x * z),
                SH_C2[4] * (xx - yy),
            ],
            axis=-1,
        )
    if degree == 3:
        xx, yy, zz = x * x, y * y, z * z
        return np.stack(
            [
                SH_C3[0] * y * (3.0 * xx - yy),
                SH_C3[1] * (x * y * z),
                SH_C3[2] * y * (4.0 * zz - xx - yy),
                SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                SH_C3[4] * x * (4.0 * zz - xx - yy),
                SH_C3[5] * z * (xx - yy),
                SH_C3[6] * x * (xx - 3.0 * yy),
            ],
            axis=-1,
        )
    raise ValueError(f"Unsupported SH degree {degree}; expected 0, 1, 2, or 3")


def sh_basis_real(max_degree: int, directions: np.ndarray) -> np.ndarray:
    """Evaluate all real SH basis functions up to ``max_degree`` (shape ``(..., (L+1)^2)``)."""
    if max_degree not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported max_degree={max_degree}; expected 0..3")
    bands = [sh_basis_band(l, directions) for l in range(max_degree + 1)]
    return np.concatenate(bands, axis=-1)


def eval_sh(
    max_degree: int,
    sh_coeffs: np.ndarray,
    directions: np.ndarray,
    *,
    add_half_bias: bool = False,
) -> np.ndarray:
    """Evaluate 3DGS SH color for coefficients of shape ``(..., 3, (L+1)^2)`` or ``(..., (L+1)^2)``.

    Parameters
    ----------
    max_degree:
        Maximum SH degree ``0, 1, 2, or 3``.
    sh_coeffs:
        Coefficients aligned with ``sh_basis_real(max_degree, directions)``.
        Last axis has length ``(max_degree + 1)**2``.
    directions:
        Viewing direction vectors of shape ``(..., 3)`` (broadcastable with ``sh_coeffs``).
    add_half_bias:
        If True, add ``0.5`` (standard 3DGS RGB offset ``rgb = sh_eval + 0.5``).
    """
    basis = sh_basis_real(max_degree, directions)
    coeffs = np.asarray(sh_coeffs, dtype=np.float64)
    n_basis = (max_degree + 1) ** 2
    if coeffs.shape[-1] != n_basis:
        raise ValueError(
            f"Expected last dim {n_basis} for SH degree {max_degree}, got {coeffs.shape}"
        )
    if coeffs.ndim >= 2 and coeffs.shape[-2] == 3 and basis.ndim == coeffs.ndim - 1:
        # coeffs: (..., 3, K), basis: (..., K) -> (..., 3)
        out = np.einsum("...ck,...k->...c", coeffs, basis)
    else:
        out = np.sum(coeffs * basis, axis=-1)
    if add_half_bias:
        out = out + 0.5
    return out


# Precomputed well-conditioned projection probes on S^2 (cond ~ 1.0 - 1.2)
# so D^(l)(R) = P_l(R) @ P_l^+ is exact to machine precision (~1e-15).
_PROBE_DIRS: np.ndarray = _fibonacci_sphere(24)
_PROBE_BASIS_PINV: dict[int, np.ndarray] = {}
for _deg in (1, 2, 3):
    _P = sh_basis_band(_deg, _PROBE_DIRS).T  # (2*l + 1, M)
    _PROBE_BASIS_PINV[_deg] = np.linalg.pinv(_P)  # (M, 2*l + 1)

# Exact permutation/sign matrix S mapping [x, y, z] -> [-y, z, -x] for l = 1.
_L1_PERM = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def _validate_rotation(R: np.ndarray) -> np.ndarray:
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got {R_arr.shape}")
    return R_arr


def wigner_d_l1(R: np.ndarray) -> np.ndarray:
    """Exact 3x3 real Wigner-D matrix ``D^(1)(R)`` for 3DGS degree-1 SH basis."""
    R_arr = _validate_rotation(R)
    return _L1_PERM @ R_arr @ _L1_PERM.T


def wigner_d_l2(R: np.ndarray) -> np.ndarray:
    """Exact 5x5 real Wigner-D matrix ``D^(2)(R)`` for 3DGS degree-2 SH basis."""
    R_arr = _validate_rotation(R)
    rot_dirs = _PROBE_DIRS @ R_arr.T
    P_rot = sh_basis_band(2, rot_dirs).T  # (5, M)
    return P_rot @ _PROBE_BASIS_PINV[2]


def wigner_d_l3(R: np.ndarray) -> np.ndarray:
    """Exact 7x7 real Wigner-D matrix ``D^(3)(R)`` for 3DGS degree-3 SH basis."""
    R_arr = _validate_rotation(R)
    rot_dirs = _PROBE_DIRS @ R_arr.T
    P_rot = sh_basis_band(3, rot_dirs).T  # (7, M)
    return P_rot @ _PROBE_BASIS_PINV[3]


def wigner_d_matrix(degree: int, R: np.ndarray) -> np.ndarray:
    """Return exact ``(2*degree+1) x (2*degree+1)`` real Wigner-D matrix ``D^(degree)(R)``."""
    if degree == 0:
        _validate_rotation(R)
        return np.ones((1, 1), dtype=np.float64)
    if degree == 1:
        return wigner_d_l1(R)
    if degree == 2:
        return wigner_d_l2(R)
    if degree == 3:
        return wigner_d_l3(R)
    raise ValueError(f"Unsupported SH degree {degree}; expected 0, 1, 2, or 3")


def wigner_d_block(max_degree: int, R: np.ndarray, *, include_dc: bool = False) -> np.ndarray:
    """Build block-diagonal Wigner-D matrix across SH bands ``1..max_degree`` (or ``0..max_degree``)."""
    if max_degree not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported max_degree={max_degree}; expected 0..3")
    start = 0 if include_dc else 1
    blocks = [wigner_d_matrix(l, R) for l in range(start, max_degree + 1)]
    if not blocks:
        return np.zeros((0, 0), dtype=np.float64)
    total = sum(b.shape[0] for b in blocks)
    out = np.zeros((total, total), dtype=np.float64)
    offset = 0
    for b in blocks:
        k = b.shape[0]
        out[offset : offset + k, offset : offset + k] = b
        offset += k
    return out


def rotate_sh_coefficients(
    sh_coeffs: np.ndarray,
    R: np.ndarray,
    *,
    includes_dc: bool = False,
) -> np.ndarray:
    """Rotate SH coefficients of shape ``(..., K)`` where ``K`` is per-channel band count.

    - If ``includes_dc=False``: ``K in {0, 3, 8, 15}`` (higher-order SH bands 1..L).
    - If ``includes_dc=True``:  ``K in {1, 4, 9, 16}`` (all SH bands 0..L).
    """
    coeffs = np.asarray(sh_coeffs, dtype=np.float64)
    k = coeffs.shape[-1]
    if includes_dc:
        deg_map = {1: 0, 4: 1, 9: 2, 16: 3}
        if k not in deg_map:
            raise ValueError(f"Expected K in {{1, 4, 9, 16}} with includes_dc=True, got {k}")
        max_degree = deg_map[k]
        if max_degree == 0:
            return coeffs.copy()
        D = wigner_d_block(max_degree, R, include_dc=True)
        return coeffs @ D.T

    if k not in REST_COEFFS_TO_SH_DEGREE:
        raise ValueError(f"Expected K in {{0, 3, 8, 15}} with includes_dc=False, got {k}")
    max_degree = REST_COEFFS_TO_SH_DEGREE[k]
    if max_degree == 0:
        return coeffs.copy()
    D = wigner_d_block(max_degree, R, include_dc=False)
    return coeffs @ D.T


def rotate_sh_f_rest(f_rest: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate 3DGS PLY channel-major ``f_rest`` array by rotation ``R in SO(3)``.

    Parameters
    ----------
    f_rest:
        Array of shape ``(N, 3 * K)`` or ``(3 * K,)`` stored in standard 3DGS PLY
        channel-major layout ``[R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}]``,
        where ``K in {0, 3, 8, 15}`` (corresponding to SH degrees 0, 1, 2, 3,
        i.e., ``3 * K in {0, 9, 24, 45}``).
    R:
        3x3 proper rotation matrix ``R in SO(3)``.

    Returns
    -------
    np.ndarray
        Rotated ``f_rest`` with the same shape and dtype as input.
    """
    arr = np.asarray(f_rest)
    orig_dtype = arr.dtype
    squeeze = arr.ndim == 1
    if squeeze:
        arr2d = arr[None, :]
    elif arr.ndim == 2:
        arr2d = arr
    else:
        raise ValueError(f"Expected 1D or 2D f_rest array, got shape {arr.shape}")

    n, total = arr2d.shape
    if total == 0:
        return arr.copy()
    if total % 3 != 0:
        raise ValueError(f"f_rest width must be divisible by 3, got {total}")
    k = total // 3
    if k not in REST_COEFFS_TO_SH_DEGREE:
        raise ValueError(
            f"Unsupported f_rest per-channel coefficient count K={k} (total={total}); "
            "expected K in {0, 3, 8, 15} (total in {0, 9, 24, 45})."
        )

    reshaped = arr2d.astype(np.float64, copy=False).reshape(n, 3, k)
    rotated = rotate_sh_coefficients(reshaped, R, includes_dc=False)
    out = rotated.reshape(n, total)
    if np.issubdtype(orig_dtype, np.floating):
        out = out.astype(orig_dtype)
    return out[0] if squeeze else out
