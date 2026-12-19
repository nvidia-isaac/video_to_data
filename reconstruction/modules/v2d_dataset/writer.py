# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atomic Scene Dataset v2 (``.h2s``) writer with Parquet (pyarrow) + JSON fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from v2d_dataset.env_lighting import extract_env_lighting, save_env_lighting
from v2d_dataset.schema import (
    DATASET_SCHEMA_VERSION,
    CameraModel,
    ObjectAsset,
    SceneDatasetManifest,
    ScenePlacement,
    StaticSceneAssets,
    TrackingStatus,
    validate_dataset_manifest,
)
from v2d_dataset.spz_codec import GaussianCloud, ply_to_spz, write_spz

try:
    import pyarrow as pa
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:  # pragma: no cover
    pa = None
    pq = None
    HAS_PYARROW = False


def _write_table(
    columns: dict[str, list[Any] | np.ndarray],
    target_path: Path,
    *,
    prefer_parquet: bool = True,
) -> Path:
    """Write a columnar table to Parquet (if pyarrow available) or JSON fallback."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if prefer_parquet and HAS_PYARROW and target_path.suffix.lower() == ".parquet":
        pa_cols: dict[str, Any] = {}
        for key, val in columns.items():
            if isinstance(val, np.ndarray):
                if val.ndim == 1:
                    pa_cols[key] = pa.array(val)
                else:
                    pa_cols[key] = pa.array(val.tolist())
            else:
                pa_cols[key] = pa.array(val)
        table = pa.table(pa_cols)
        # hyparquet in the bundled viewer supports Snappy without extra codecs.
        pq.write_table(table, str(target_path), compression="snappy")
        return target_path

    # Fallback: write JSON sidecar (either requested .json or fallback when pyarrow absent)
    out_path = target_path if target_path.suffix.lower() == ".json" else target_path.with_suffix(".json")
    serializable: dict[str, Any] = {}
    for key, val in columns.items():
        if isinstance(val, np.ndarray):
            serializable[key] = val.tolist()
        else:
            serializable[key] = [
                v.tolist() if isinstance(v, np.ndarray) else v for v in val
            ]
    out_path.write_text(json.dumps(serializable), encoding="utf-8")
    return out_path


def _matrices_to_txyz_qwxyz(matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(N, 4, 4)`` SE(3) matrices into ``(N, 3)`` translations & ``(N, 4)`` wxyz quats."""
    mats = np.asarray(matrices, dtype=np.float64).reshape(-1, 4, 4)
    n = mats.shape[0]
    trans = mats[:, :3, 3]
    quats = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        U, _, Vt = np.linalg.svd(mats[i, :3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        q_xyzw = Rotation.from_matrix(R).as_quat()
        quats[i] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    return trans, quats


class SceneDatasetWriter:
    """Atomic builder for Human2Sim Scene Dataset v2 (``.h2s``) directories."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        dataset_id: str = "scene",
        num_frames: int = 0,
        fps: float = 30.0,
        world_up: str = "z_up",
        camera: CameraModel | None = None,
        prefer_parquet: bool = True,
        atomic: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.prefer_parquet = bool(prefer_parquet and HAS_PYARROW)
        self.atomic = bool(atomic)

        if self.atomic:
            self.output_dir.parent.mkdir(parents=True, exist_ok=True)
            self._staging_root = Path(
                tempfile.mkdtemp(prefix=f".{self.output_dir.name}.staging_", dir=str(self.output_dir.parent))
            )
            self.root = self._staging_root
        else:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._staging_root = None
            self.root = self.output_dir

        self.manifest = SceneDatasetManifest(
            schema_version=DATASET_SCHEMA_VERSION,
            dataset_id=dataset_id,
            num_frames=int(num_frames),
            fps=float(fps),
            world_up=world_up,
            camera=camera
            or CameraModel(fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480),
        )
        self._committed = False

    def _table_ext(self) -> str:
        return ".parquet" if self.prefer_parquet else ".json"

    def _rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def set_static_scene(
        self,
        *,
        gaussians: GaussianCloud | None = None,
        gaussians_ply_path: str | Path | None = None,
        gaussians_spz_path: str | Path | None = None,
        visual_mesh_path: str | Path | None = None,
        collision_mesh_path: str | Path | None = None,
        env_lighting: dict[str, Any] | None = None,
        method: str = "gaussian_wrapping",
        gravity_aligned: bool = True,
        keep_ply: bool = False,
    ) -> StaticSceneAssets:
        static_dir = self.root / "static_scene"
        static_dir.mkdir(parents=True, exist_ok=True)
        assets = StaticSceneAssets(method=method, gravity_aligned=gravity_aligned)

        if gaussians is not None:
            spz_out = write_spz(static_dir / "gaussians.spz", gaussians)
            assets.gaussians_spz = self._rel(spz_out)
            if env_lighting is None:
                env_lighting = extract_env_lighting(gaussians)
        elif gaussians_spz_path is not None and Path(gaussians_spz_path).is_file():
            dst = static_dir / "gaussians.spz"
            shutil.copy2(gaussians_spz_path, dst)
            assets.gaussians_spz = self._rel(dst)
        elif gaussians_ply_path is not None and Path(gaussians_ply_path).is_file():
            spz_out = ply_to_spz(gaussians_ply_path, static_dir / "gaussians.spz")
            assets.gaussians_spz = self._rel(spz_out)
            if keep_ply:
                ply_dst = static_dir / "gaussians.ply"
                shutil.copy2(gaussians_ply_path, ply_dst)
                assets.gaussians_ply = self._rel(ply_dst)

        if visual_mesh_path is not None and Path(visual_mesh_path).is_file():
            ext = Path(visual_mesh_path).suffix.lower() or ".glb"
            dst = static_dir / f"visual_mesh{ext}"
            shutil.copy2(visual_mesh_path, dst)
            assets.visual_mesh = self._rel(dst)

        if collision_mesh_path is not None and Path(collision_mesh_path).is_file():
            ext = Path(collision_mesh_path).suffix.lower() or ".glb"
            dst = static_dir / f"collision_mesh{ext}"
            shutil.copy2(collision_mesh_path, dst)
            assets.collision_mesh = self._rel(dst)

        if env_lighting is not None:
            lighting_path = save_env_lighting(env_lighting, static_dir / "env_lighting.json")
            assets.env_lighting = self._rel(lighting_path)

        self.manifest.static_scene = assets
        return assets

    def add_object(
        self,
        object_id: str,
        *,
        name: str | None = None,
        visual_glb_path: str | Path | None = None,
        visual_obj_path: str | Path | None = None,
        collision_hulls_path: str | Path | None = None,
        gaussians: GaussianCloud | None = None,
        gaussians_ply_path: str | Path | None = None,
        gaussians_spz_path: str | Path | None = None,
        scale_baked: list[float] | None = None,
    ) -> ObjectAsset:
        obj_dir = self.root / "objects" / object_id
        obj_dir.mkdir(parents=True, exist_ok=True)
        asset = ObjectAsset(
            object_id=object_id,
            name=name or object_id,
            scale_baked=list(scale_baked) if scale_baked is not None else [1.0, 1.0, 1.0],
        )

        if visual_glb_path is not None and Path(visual_glb_path).is_file():
            dst = obj_dir / "visual.glb"
            shutil.copy2(visual_glb_path, dst)
            asset.visual_glb = self._rel(dst)

        if visual_obj_path is not None and Path(visual_obj_path).is_file():
            src_obj = Path(visual_obj_path)
            dst = obj_dir / "visual.obj"
            shutil.copy2(src_obj, dst)
            # Copy adjacent MTL/textures if referenced in OBJ
            for line in src_obj.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("mtllib "):
                    for tok in line.split()[1:]:
                        mtl_src = src_obj.parent / tok
                        if mtl_src.is_file():
                            shutil.copy2(mtl_src, obj_dir / mtl_src.name)
                            for mline in mtl_src.read_text(encoding="utf-8", errors="ignore").splitlines():
                                parts = mline.strip().split()
                                if len(parts) >= 2 and parts[0].lower().startswith("map_"):
                                    tex_src = mtl_src.parent / parts[-1]
                                    if tex_src.is_file():
                                        shutil.copy2(tex_src, obj_dir / tex_src.name)
            asset.visual_obj = self._rel(dst)

        if collision_hulls_path is not None and Path(collision_hulls_path).is_file():
            ext = Path(collision_hulls_path).suffix.lower() or ".glb"
            dst = obj_dir / f"collision_hulls{ext}"
            shutil.copy2(collision_hulls_path, dst)
            asset.collision_hulls = self._rel(dst)

        if gaussians is not None:
            spz_out = write_spz(obj_dir / "gaussians.spz", gaussians)
            asset.gaussians_spz = self._rel(spz_out)
        elif gaussians_spz_path is not None and Path(gaussians_spz_path).is_file():
            dst = obj_dir / "gaussians.spz"
            shutil.copy2(gaussians_spz_path, dst)
            asset.gaussians_spz = self._rel(dst)
        elif gaussians_ply_path is not None and Path(gaussians_ply_path).is_file():
            spz_out = ply_to_spz(gaussians_ply_path, obj_dir / "gaussians.spz")
            asset.gaussians_spz = self._rel(spz_out)

        self.manifest.objects = [o for o in self.manifest.objects if o.object_id != object_id]
        self.manifest.objects.append(asset)
        return asset

    def write_timestamps(self, timestamps_sec: np.ndarray) -> str:
        ts = np.asarray(timestamps_sec, dtype=np.float64).reshape(-1)
        self.manifest.num_frames = max(self.manifest.num_frames, int(len(ts)))
        out = _write_table(
            {
                "frame_index": np.arange(len(ts), dtype=np.int32),
                "timestamp_sec": ts,
            },
            self.root / "tracks" / f"timestamps{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.tracks["timestamps"] = rel
        return rel

    def write_camera_track(
        self,
        camera_to_world: np.ndarray,
        valid: np.ndarray | None = None,
    ) -> str:
        mats = np.asarray(camera_to_world, dtype=np.float64).reshape(-1, 4, 4)
        n = len(mats)
        self.manifest.num_frames = max(self.manifest.num_frames, n)
        valid_arr = np.ones((n,), dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(n)
        trans, quats = _matrices_to_txyz_qwxyz(mats)
        out = _write_table(
            {
                "frame_index": np.arange(n, dtype=np.int32),
                "valid": valid_arr,
                "tx": trans[:, 0],
                "ty": trans[:, 1],
                "tz": trans[:, 2],
                "qw": quats[:, 0],
                "qx": quats[:, 1],
                "qy": quats[:, 2],
                "qz": quats[:, 3],
            },
            self.root / "tracks" / f"camera{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.tracks["camera"] = rel
        return rel

    def write_object_track(
        self,
        object_id: str,
        object_to_world: np.ndarray,
        *,
        valid: np.ndarray | None = None,
        status_enum: np.ndarray | None = None,
    ) -> str:
        mats = np.asarray(object_to_world, dtype=np.float64).reshape(-1, 4, 4)
        n = len(mats)
        self.manifest.num_frames = max(self.manifest.num_frames, n)
        valid_arr = np.ones((n,), dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(n)
        if status_enum is None:
            status_arr = np.where(valid_arr, int(TrackingStatus.OBSERVED), int(TrackingStatus.MISSING)).astype(np.int8)
        else:
            status_arr = np.asarray(status_enum, dtype=np.int8).reshape(n)
        trans, quats = _matrices_to_txyz_qwxyz(mats)
        out = _write_table(
            {
                "frame_index": np.arange(n, dtype=np.int32),
                "valid": valid_arr,
                "status_enum": status_arr,
                "tx": trans[:, 0],
                "ty": trans[:, 1],
                "tz": trans[:, 2],
                "qw": quats[:, 0],
                "qx": quats[:, 1],
                "qy": quats[:, 2],
                "qz": quats[:, 3],
            },
            self.root / "tracks" / f"object_{object_id}{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.tracks[f"object_{object_id}"] = rel
        return rel

    def write_hand_track(
        self,
        side: str,
        wrist_to_world: np.ndarray,
        *,
        valid: np.ndarray | None = None,
        status_enum: np.ndarray | None = None,
        betas: np.ndarray | None = None,
        wrist_orient_cam: np.ndarray | None = None,
        wrist_trans_cam: np.ndarray | None = None,
        finger_pose: np.ndarray | None = None,
        scale: np.ndarray | None = None,
    ) -> str:
        if side not in {"left", "right"}:
            raise ValueError(f"Expected side in {{'left', 'right'}}, got {side!r}")
        mats = np.asarray(wrist_to_world, dtype=np.float64).reshape(-1, 4, 4)
        n = len(mats)
        self.manifest.num_frames = max(self.manifest.num_frames, n)
        valid_arr = np.ones((n,), dtype=bool) if valid is None else np.asarray(valid, dtype=bool).reshape(n)
        if status_enum is None:
            status_arr = np.where(valid_arr, int(TrackingStatus.OBSERVED), int(TrackingStatus.MISSING)).astype(np.int8)
        else:
            status_arr = np.asarray(status_enum, dtype=np.int8).reshape(n)
        trans, quats = _matrices_to_txyz_qwxyz(mats)
        scale_arr = np.ones((n,), dtype=np.float32) if scale is None else np.asarray(scale, dtype=np.float32).reshape(n)
        orient_arr = (
            np.zeros((n, 3), dtype=np.float32)
            if wrist_orient_cam is None
            else np.asarray(wrist_orient_cam, dtype=np.float32).reshape(n, 3)
        )
        wtrans_arr = (
            np.zeros((n, 3), dtype=np.float32)
            if wrist_trans_cam is None
            else np.asarray(wrist_trans_cam, dtype=np.float32).reshape(n, 3)
        )
        fpose_arr = (
            np.zeros((n, 45), dtype=np.float32)
            if finger_pose is None
            else np.asarray(finger_pose, dtype=np.float32).reshape(n, 45)
        )
        out = _write_table(
            {
                "frame_index": np.arange(n, dtype=np.int32),
                "valid": valid_arr,
                "status_enum": status_arr,
                "tx": trans[:, 0],
                "ty": trans[:, 1],
                "tz": trans[:, 2],
                "qw": quats[:, 0],
                "qx": quats[:, 1],
                "qy": quats[:, 2],
                "qz": quats[:, 3],
                "scale": scale_arr,
                "wrist_orient_cam": orient_arr,
                "wrist_trans_cam": wtrans_arr,
                "finger_pose": fpose_arr,
            },
            self.root / "tracks" / f"hand_{side}{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.tracks[f"hand_{side}"] = rel
        if side not in self.manifest.hands:
            self.manifest.hands.append(side)
        if betas is not None:
            betas_map = self.manifest.metadata.setdefault("hand_betas", {})
            betas_map[side] = np.asarray(betas, dtype=np.float32).reshape(10).tolist()
        return rel

    def write_contacts(self, columns: dict[str, list[Any] | np.ndarray]) -> str:
        out = _write_table(
            columns,
            self.root / "tracks" / f"contacts{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.tracks["contacts"] = rel
        return rel

    def write_rollout(self, name: str, columns: dict[str, list[Any] | np.ndarray]) -> str:
        out = _write_table(
            columns,
            self.root / "rollouts" / f"{name}{self._table_ext()}",
            prefer_parquet=self.prefer_parquet,
        )
        rel = self._rel(out)
        self.manifest.rollouts[name] = rel
        return rel

    def set_placement(self, placement: ScenePlacement) -> str:
        dst = placement.save(self.root / "placement.json")
        rel = self._rel(dst)
        self.manifest.placement_path = rel
        return rel

    def add_raw_asset(self, key: str, source_path: str | Path, *, dest_name: str | None = None) -> str:
        src = Path(source_path)
        raw_dir = self.root / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        dst = raw_dir / (dest_name or src.name)
        shutil.copy2(src, dst)
        rel = self._rel(dst)
        self.manifest.raw[key] = rel
        return rel

    def commit(self) -> Path:
        """Validate manifest, write ``dataset.json``, and atomically publish ``output_dir``."""
        manifest_path = self.root / "dataset.json"
        manifest_path.write_text(
            json.dumps(self.manifest.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        errors = validate_dataset_manifest(self.manifest, dataset_root=self.root)
        if errors:
            raise ValueError(f"Scene Dataset v2 validation failed: {errors}")

        if self.atomic and self._staging_root is not None:
            backup: Path | None = None
            if self.output_dir.exists():
                backup = Path(
                    tempfile.mkdtemp(prefix=f".{self.output_dir.name}.old_", dir=str(self.output_dir.parent))
                )
                # Remove the empty temp dir so os.replace can move output_dir into its place
                backup.rmdir()
                os.replace(self.output_dir, backup)
            try:
                os.replace(self._staging_root, self.output_dir)
            except Exception:
                if backup is not None and backup.exists() and not self.output_dir.exists():
                    os.replace(backup, self.output_dir)
                raise
            finally:
                if backup is not None and backup.exists():
                    shutil.rmtree(backup, ignore_errors=True)
            self.root = self.output_dir
            self._staging_root = None

        self._committed = True
        return self.output_dir

    def abort(self) -> None:
        if self._staging_root is not None and self._staging_root.exists():
            shutil.rmtree(self._staging_root, ignore_errors=True)
            self._staging_root = None

    def __enter__(self) -> "SceneDatasetWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None and not self._committed:
            self.commit()
        elif exc_type is not None:
            self.abort()
