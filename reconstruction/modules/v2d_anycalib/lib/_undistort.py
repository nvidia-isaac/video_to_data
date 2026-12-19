# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Undistortion maps for all camera models AnyCalib emits.

Supported distortion models:
- ``pinhole``:        Identity pass-through (no distortion)
- ``opencv``:         Brown-Conrady (radial+tangential) → ``cv2.undistort`` family
- ``radial4``:        Pure 4-term radial polynomial ``1 + k1*r^2 + k2*r^4 + k3*r^6 + k4*r^8``
- ``opencv_fisheye``: Kannala-Brandt (4 params)         → ``cv2.fisheye`` family
"""
from __future__ import annotations

import numpy as np
try:
    import cv2
except ImportError:  # pragma: no cover - allows pure-numpy radial4/pinhole tests without cv2
    cv2 = None  # type: ignore[assignment]

from v2d.common.datatypes import CameraDistortion, CameraIntrinsics


def _opencv_dist_coeffs(distortion: CameraDistortion) -> np.ndarray:
    """OpenCV ``cv2.undistort`` accepts (4|5|8|12|14)-element coefficient
    vectors. Pad shorter param lists out to length 4 with zeros."""
    p = list(distortion.params)
    if len(p) < 4:
        p = p + [0.0] * (4 - len(p))
    return np.asarray(p, dtype=np.float64).reshape(-1, 1)


def _identity_maps(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    map_x, map_y = np.meshgrid(xs, ys)
    return np.ascontiguousarray(map_x), np.ascontiguousarray(map_y)


def _build_radial4_maps(
    intrinsics: CameraIntrinsics,
    params: list[float],
) -> tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
    """Exact undistortion remap for pure radial-4 distortion.

    Forward distortion model on normalized pinhole coordinates ``(x, y)`` with
    ``r^2 = x^2 + y^2``:
        ``x_d = x * (1 + k1*r^2 + k2*r^4 + k3*r^6 + k4*r^8)``
        ``y_d = y * (1 + k1*r^2 + k2*r^4 + k3*r^6 + k4*r^8)``

    Returns ``(map_x, map_y, new_intrinsics)`` where ``map_x`` and ``map_y`` are
    ``float32`` arrays of shape ``(H, W)`` suitable for ``cv2.remap``.
    """
    if len(params) != 4:
        raise ValueError(f"radial4 expects 4 params [k1, k2, k3, k4], got {len(params)}")
    k1, k2, k3, k4 = (float(v) for v in params)

    w, h = int(intrinsics.width), int(intrinsics.height)
    u = np.arange(w, dtype=np.float64)
    v = np.arange(h, dtype=np.float64)
    uu, vv = np.meshgrid(u, v)

    x = (uu - float(intrinsics.cx)) / float(intrinsics.fx)
    y = (vv - float(intrinsics.cy)) / float(intrinsics.fy)
    r2 = x * x + y * y

    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
    # Derivative d(r * radial(r)) / dr guards against radial fold-over at extreme radii.
    dr_dr = 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * (7.0 * k3 + r2 * 9.0 * k4)))
    valid = np.isfinite(radial) & (radial > 0.0) & (dr_dr > 0.0)

    map_x = np.where(valid, float(intrinsics.fx) * (x * radial) + float(intrinsics.cx), -1.0)
    map_y = np.where(valid, float(intrinsics.fy) * (y * radial) + float(intrinsics.cy), -1.0)

    new_intrinsics = CameraIntrinsics(
        fx=float(intrinsics.fx),
        fy=float(intrinsics.fy),
        cx=float(intrinsics.cx),
        cy=float(intrinsics.cy),
        width=w,
        height=h,
    )
    return (
        np.ascontiguousarray(map_x, dtype=np.float32),
        np.ascontiguousarray(map_y, dtype=np.float32),
        new_intrinsics,
    )


def build_undistort_maps(
    intrinsics: CameraIntrinsics,
    distortion: CameraDistortion,
    balance: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
    """Compute (map1, map2) for ``cv2.remap`` plus the new pinhole intrinsics
    matching the rectified output.

    Args:
        intrinsics: Original (distorted) camera intrinsics.
        distortion: Distortion description (model + params).
        balance:    Fisheye/OpenCV FoV crop balance. 0 → crop tightly,
                    1 → keep full FoV (visible black corners).
    """
    if distortion.model == "pinhole":
        map_x, map_y = _identity_maps(intrinsics.width, intrinsics.height)
        return map_x, map_y, CameraIntrinsics.from_dict(intrinsics.to_dict())

    if distortion.model == "radial4":
        return _build_radial4_maps(intrinsics, distortion.params)

    if cv2 is None:
        raise ImportError(f"OpenCV (cv2) is required to build undistort maps for '{distortion.model}'")

    K = intrinsics.to_matrix().astype(np.float64)
    size = (intrinsics.width, intrinsics.height)

    if distortion.model == "opencv_fisheye":
        D = np.asarray(distortion.params, dtype=np.float64).reshape(-1, 1)
        if D.shape[0] != 4:
            raise ValueError(f"opencv_fisheye expects 4 params, got {D.shape[0]}")
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, size, np.eye(3), balance=balance,
        )
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, size, cv2.CV_16SC2,
        )
    elif distortion.model == "opencv":
        D = _opencv_dist_coeffs(distortion)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, size, alpha=balance, newImgSize=size)
        map1, map2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), new_K, size, cv2.CV_16SC2)
    else:
        raise NotImplementedError(
            f"Undistortion not implemented for model '{distortion.model}'. "
            "Supported: 'pinhole', 'opencv', 'radial4', 'opencv_fisheye'."
        )

    new_intrinsics = CameraIntrinsics(
        fx=float(new_K[0, 0]), fy=float(new_K[1, 1]),
        cx=float(new_K[0, 2]), cy=float(new_K[1, 2]),
        width=intrinsics.width, height=intrinsics.height,
    )
    return map1, map2, new_intrinsics


def undistort_image(
    image: np.ndarray,
    intrinsics: CameraIntrinsics,
    distortion: CameraDistortion,
    balance: float = 0.0,
) -> tuple[np.ndarray, CameraIntrinsics]:
    """Undistort a single HWC image. Returns (rectified_image, new_intrinsics)."""
    if distortion.model == "pinhole":
        return np.array(image, copy=True), CameraIntrinsics.from_dict(intrinsics.to_dict())
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required to undistort images")
    map1, map2, new_intrinsics = build_undistort_maps(intrinsics, distortion, balance)
    rectified = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
    return rectified, new_intrinsics
