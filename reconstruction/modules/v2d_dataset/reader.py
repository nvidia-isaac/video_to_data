# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reader for Human2Sim Scene Dataset v2 (``.h2s``) directories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_dataset.schema import (
    SceneDatasetManifest,
    ScenePlacement,
    validate_dataset_manifest,
)
from v2d_dataset.spz_codec import GaussianCloud, read_gaussian_ply, read_spz

try:
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:  # pragma: no cover
    pq = None
    HAS_PYARROW = False


def _read_table(path: Path) -> dict[str, np.ndarray | list[Any]]:
    if path.suffix.lower() == ".parquet":
        if not HAS_PYARROW:
            raise ImportError(f"pyarrow is required to read Parquet file {path}")
        table = pq.read_table(str(path))
        raw = table.to_pydict()
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    out: dict[str, np.ndarray | list[Any]] = {}
    for k, v in raw.items():
        if not v:
            out[k] = np.asarray(v)
        elif isinstance(v[0], (bool, int, float, list)):
            try:
                out[k] = np.asarray(v)
            except ValueError:
                out[k] = v
        else:
            out[k] = v
    return out


def _txyz_qwxyz_to_matrices(table: dict[str, Any]) -> np.ndarray:
    tx = np.asarray(table["tx"], dtype=np.float64)
    ty = np.asarray(table["ty"], dtype=np.float64)
    tz = np.asarray(table["tz"], dtype=np.float64)
    qw = np.asarray(table["qw"], dtype=np.float64)
    qx = np.asarray(table["qx"], dtype=np.float64)
    qy = np.asarray(table["qy"], dtype=np.float64)
    qz = np.asarray(table["qz"], dtype=np.float64)
    n = len(tx)
    mats = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    for i in range(n):
        q = np.array([qx[i], qy[i], qz[i], qw[i]], dtype=np.float64)
        qn = float(np.linalg.norm(q))
        if qn > 1e-12:
            mats[i, :3, :3] = Rotation.from_quat(q / qn).as_matrix()
        mats[i, :3, 3] = [tx[i], ty[i], tz[i]]
    return mats


class SceneDatasetReader:
    """Typed reader for a Scene Dataset v2 (``.h2s``) directory."""

    def __init__(self, dataset_dir: str | Path, *, validate: bool = True) -> None:
        self.root = Path(dataset_dir).expanduser().resolve()
        manifest_path = self.root / "dataset.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing dataset.json in {self.root}")
        self.manifest = SceneDatasetManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if validate:
            errors = validate_dataset_manifest(self.manifest, dataset_root=self.root)
            if errors:
                raise ValueError(f"Invalid Scene Dataset v2 at {self.root}: {errors}")

    def resolve(self, rel_path: str | None) -> Path | None:
        if rel_path is None:
            return None
        return self.root / rel_path

    def load_static_gaussians(self) -> GaussianCloud | None:
        if self.manifest.static_scene.gaussians_spz:
            return read_spz(self.root / self.manifest.static_scene.gaussians_spz)
        if self.manifest.static_scene.gaussians_ply:
            return read_gaussian_ply(self.root / self.manifest.static_scene.gaussians_ply)
        return None

    def load_env_lighting(self) -> dict[str, Any] | None:
        if not self.manifest.static_scene.env_lighting:
            return None
        return json.loads(
            (self.root / self.manifest.static_scene.env_lighting).read_text(encoding="utf-8")
        )

    def load_placement(self) -> ScenePlacement | None:
        if not self.manifest.placement_path:
            return None
        return ScenePlacement.load(self.root / self.manifest.placement_path)

    def load_timestamps(self) -> np.ndarray:
        rel = self.manifest.tracks.get("timestamps")
        if rel is None:
            return np.arange(self.manifest.num_frames, dtype=np.float64) / float(self.manifest.fps)
        tbl = _read_table(self.root / rel)
        return np.asarray(tbl["timestamp_sec"], dtype=np.float64)

    def load_camera_track(self) -> tuple[np.ndarray, np.ndarray]:
        rel = self.manifest.tracks.get("camera")
        if rel is None:
            n = self.manifest.num_frames
            return np.tile(np.eye(4, dtype=np.float64), (n, 1, 1)), np.ones((n,), dtype=bool)
        tbl = _read_table(self.root / rel)
        return _txyz_qwxyz_to_matrices(tbl), np.asarray(tbl["valid"], dtype=bool)

    def load_object_track(self, object_id: str | None = None) -> dict[str, np.ndarray]:
        if object_id is None:
            if not self.manifest.objects:
                raise KeyError("No objects defined in dataset manifest")
            object_id = self.manifest.objects[0].object_id
        rel = self.manifest.tracks[f"object_{object_id}"]
        tbl = _read_table(self.root / rel)
        return {
            "poses_world": _txyz_qwxyz_to_matrices(tbl),
            "valid": np.asarray(tbl["valid"], dtype=bool),
            "status_enum": np.asarray(tbl["status_enum"], dtype=np.int8),
        }

    def load_hand_track(self, side: str) -> dict[str, np.ndarray]:
        rel = self.manifest.tracks[f"hand_{side}"]
        tbl = _read_table(self.root / rel)
        betas_map = self.manifest.metadata.get("hand_betas", {})
        betas = np.asarray(betas_map.get(side, [0.0] * 10), dtype=np.float32).reshape(10)
        return {
            "wrist_to_world": _txyz_qwxyz_to_matrices(tbl),
            "valid": np.asarray(tbl["valid"], dtype=bool),
            "status_enum": np.asarray(tbl["status_enum"], dtype=np.int8),
            "scale": np.asarray(tbl["scale"], dtype=np.float32),
            "wrist_orient_cam": np.asarray(tbl["wrist_orient_cam"], dtype=np.float32),
            "wrist_trans_cam": np.asarray(tbl["wrist_trans_cam"], dtype=np.float32),
            "finger_pose": np.asarray(tbl["finger_pose"], dtype=np.float32).reshape(-1, 15, 3),
            "betas": betas,
        }

    def load_contacts(self) -> dict[str, Any] | None:
        rel = self.manifest.tracks.get("contacts")
        if rel is None:
            return None
        return _read_table(self.root / rel)

    def load_rollout(self, name: str) -> dict[str, Any]:
        rel = self.manifest.rollouts[name]
        return _read_table(self.root / rel)


def load_scene_dataset(dataset_dir: str | Path, *, validate: bool = True) -> SceneDatasetReader:
    return SceneDatasetReader(dataset_dir, validate=validate)
