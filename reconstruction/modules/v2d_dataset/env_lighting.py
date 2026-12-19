# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extract dominant directional light, ambient SH, and environment metadata from 3DGS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from v2d_dataset.sh_rotation import SH_C0, sh_basis_band
from v2d_dataset.spz_codec import GaussianCloud, read_gaussian_ply, read_spz


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def extract_env_lighting(
    cloud: GaussianCloud,
    *,
    num_azimuth: int = 16,
    num_elevation: int = 8,
) -> dict[str, Any]:
    """Estimate scene environment lighting from a 3DGS ``GaussianCloud``.

    Combines opacity- and scale-weighted Gaussian brightness distribution with
    degree-1 SH directional energy (when present) to recover:
      - ``dominant_light_dir``: unit 3-vector pointing TOWARD the primary light source
      - ``dominant_light_color``: linear RGB color of the dominant light
      - ``dominant_light_intensity``: scalar intensity estimate
      - ``ambient_color``: diffuse hemisphere average RGB color
      - ``ambient_sh_l0_l1``: 4x3 real SH irradiance coefficients (bands l=0 and l=1)
      - ``panorama_grid``: compact ``(num_elevation, num_azimuth, 3)`` equirectangular map
    """
    n = cloud.num_points
    if n == 0:
        return {
            "version": 1,
            "dominant_light_dir": [0.3, -0.4, 0.866],
            "dominant_light_color": [1.0, 0.96, 0.9],
            "dominant_light_intensity": 1.2,
            "ambient_color": [0.45, 0.44, 0.42],
            "ambient_sh_l0_l1": [[0.45, 0.44, 0.42], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "panorama_grid": {
                "elevation_bins": int(num_elevation),
                "azimuth_bins": int(num_azimuth),
                "rgb": np.full((num_elevation, num_azimuth, 3), 0.45).tolist(),
            },
        }

    pos = cloud.positions.astype(np.float64)
    center = np.median(pos, axis=0)
    rel = pos - center[None, :]
    dist = np.linalg.norm(rel, axis=-1, keepdims=True)
    dirs = rel / np.maximum(dist, 1e-6)

    alpha = _sigmoid(cloud.opacities)
    rgb = np.clip(cloud.f_dc.astype(np.float64) * SH_C0 + 0.5, 0.0, 4.0)
    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]

    # Weight by opacity and clamped area proxy.
    log_scale = np.clip(cloud.scales.astype(np.float64), -8.0, 2.0)
    area_w = np.exp(np.mean(log_scale, axis=-1))
    weights = alpha * area_w
    w_sum = float(np.sum(weights))
    if w_sum < 1e-12:
        weights = np.ones((n,), dtype=np.float64)
        w_sum = float(n)

    # Ambient color = weighted scene average RGB
    ambient_rgb = np.sum(rgb * weights[:, None], axis=0) / w_sum

    # Dominant light direction from upper-percentile bright emitters (top 5% luminance)
    lum_thresh = float(np.percentile(lum, 95.0))
    bright_mask = (lum >= lum_thresh) & (dist[:, 0] > 1e-4)
    if not np.any(bright_mask):
        bright_mask = dist[:, 0] > 1e-4

    if np.any(bright_mask):
        bright_w = weights[bright_mask] * np.maximum(lum[bright_mask], 1e-4) ** 2
        light_vec = np.sum(dirs[bright_mask] * bright_w[:, None], axis=0)
        light_rgb = np.sum(rgb[bright_mask] * bright_w[:, None], axis=0) / max(
            float(np.sum(bright_w)), 1e-12
        )
    else:
        light_vec = np.array([0.3, -0.4, 0.866], dtype=np.float64)
        light_rgb = np.array([1.0, 0.96, 0.9], dtype=np.float64)

    # Blend in degree-1 SH gradient direction if available (strong directional highlight cue)
    if cloud.sh_degree >= 1 and cloud.f_rest.shape[1] >= 9:
        k = cloud.f_rest.shape[1] // 3
        sh1 = cloud.f_rest.reshape(n, 3, k)[:, :, :3].astype(np.float64)  # [-y, +z, -x]
        # Average weighted SH1 coefficients across channels -> luminance dipole
        sh1_lum = 0.2126 * sh1[:, 0, :] + 0.7152 * sh1[:, 1, :] + 0.0722 * sh1[:, 2, :]
        dipole_sh = np.sum(sh1_lum * weights[:, None], axis=0) / w_sum
        # Map [-y, +z, -x] back to [x, y, z]
        dipole_xyz = np.array([-dipole_sh[2], -dipole_sh[0], dipole_sh[1]], dtype=np.float64)
        if np.linalg.norm(dipole_xyz) > 1e-4:
            light_vec = light_vec + 0.35 * (dipole_xyz / np.linalg.norm(dipole_xyz))

    lv_norm = float(np.linalg.norm(light_vec))
    if lv_norm < 1e-6:
        light_dir = np.array([0.25, -0.35, 0.90], dtype=np.float64)
        light_dir /= np.linalg.norm(light_dir)
    else:
        light_dir = light_vec / lv_norm

    # Project scene radiance onto l=0 and l=1 real SH basis (4x3)
    y0 = np.full((n, 1), SH_C0, dtype=np.float64)
    y1 = sh_basis_band(1, dirs)  # (N, 3)
    y01 = np.concatenate([y0, y1], axis=-1)  # (N, 4)
    # 4 * pi * weighted average of f(d) * Y(d)
    sh_l0_l1 = (4.0 * np.pi / w_sum) * (y01.T @ (rgb * weights[:, None]))  # (4, 3)

    # Compact equirectangular panorama grid (elevation in [-pi/2, pi/2], azimuth in [-pi, pi])
    az = np.arctan2(dirs[:, 1], dirs[:, 0])
    el = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))
    az_bin = np.clip(((az + np.pi) / (2.0 * np.pi) * num_azimuth).astype(int), 0, num_azimuth - 1)
    el_bin = np.clip(
        ((el + 0.5 * np.pi) / np.pi * num_elevation).astype(int), 0, num_elevation - 1
    )
    pano_sum = np.zeros((num_elevation, num_azimuth, 3), dtype=np.float64)
    pano_w = np.zeros((num_elevation, num_azimuth), dtype=np.float64)
    np.add.at(pano_sum, (el_bin, az_bin), rgb * weights[:, None])
    np.add.at(pano_w, (el_bin, az_bin), weights)
    pano = np.where(
        pano_w[:, :, None] > 1e-12,
        pano_sum / np.maximum(pano_w[:, :, None], 1e-12),
        ambient_rgb[None, None, :],
    )

    peak_lum = float(np.percentile(lum, 99.0))
    mean_lum = max(float(np.mean(lum)), 1e-3)
    intensity = float(np.clip(peak_lum / mean_lum, 0.5, 4.0))

    light_color_norm = light_rgb / max(float(np.max(light_rgb)), 1e-4)
    return {
        "version": 1,
        "dominant_light_dir": [round(float(x), 6) for x in light_dir],
        "dominant_light_color": [round(float(x), 6) for x in np.clip(light_color_norm, 0.0, 1.0)],
        "dominant_light_intensity": round(intensity, 4),
        "ambient_color": [round(float(x), 6) for x in np.clip(ambient_rgb, 0.0, 1.0)],
        "ambient_sh_l0_l1": [[round(float(v), 6) for v in row] for row in sh_l0_l1],
        "panorama_grid": {
            "elevation_bins": int(num_elevation),
            "azimuth_bins": int(num_azimuth),
            "rgb": np.round(np.clip(pano, 0.0, 2.0), 4).tolist(),
        },
    }


def extract_env_lighting_from_file(gaussian_path: str | Path) -> dict[str, Any]:
    path = Path(gaussian_path)
    cloud = read_spz(path) if path.suffix.lower() == ".spz" else read_gaussian_ply(path)
    return extract_env_lighting(cloud)


def save_env_lighting(lighting: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lighting, indent=2) + "\n", encoding="utf-8")
    return out
