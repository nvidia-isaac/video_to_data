# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Scene Dataset v2 (``.h2s``) package for Human2Sim."""

from __future__ import annotations

from v2d_dataset.env_lighting import extract_env_lighting, save_env_lighting
from v2d_dataset.legacy_adapter import h2s_to_legacy_bundle, legacy_bundle_to_h2s
from v2d_dataset.reader import SceneDatasetReader, load_scene_dataset
from v2d_dataset.schema import (
    DATASET_SCHEMA_VERSION,
    SceneDatasetManifest,
    ScenePlacement,
    TrackingStatus,
    validate_dataset_manifest,
)
from v2d_dataset.sh_rotation import (
    eval_sh,
    rotate_sh_coefficients,
    rotate_sh_f_rest,
    sh_basis_real,
    wigner_d_block,
    wigner_d_l1,
    wigner_d_l2,
    wigner_d_l3,
    wigner_d_matrix,
)
from v2d_dataset.spz_codec import (
    GaussianCloud,
    decode_spz,
    encode_spz,
    ply_to_spz,
    read_gaussian_ply,
    read_spz,
    spz_to_ply,
    write_gaussian_ply,
    write_spz,
)
from v2d_dataset.usd_export import export_isaac_usd
from v2d_dataset.writer import SceneDatasetWriter

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "GaussianCloud",
    "SceneDatasetManifest",
    "SceneDatasetReader",
    "SceneDatasetWriter",
    "ScenePlacement",
    "TrackingStatus",
    "decode_spz",
    "encode_spz",
    "eval_sh",
    "export_isaac_usd",
    "extract_env_lighting",
    "h2s_to_legacy_bundle",
    "legacy_bundle_to_h2s",
    "load_scene_dataset",
    "ply_to_spz",
    "read_gaussian_ply",
    "read_spz",
    "rotate_sh_coefficients",
    "rotate_sh_f_rest",
    "save_env_lighting",
    "sh_basis_real",
    "spz_to_ply",
    "validate_dataset_manifest",
    "wigner_d_block",
    "wigner_d_l1",
    "wigner_d_l2",
    "wigner_d_l3",
    "wigner_d_matrix",
    "write_gaussian_ply",
    "write_spz",
]
