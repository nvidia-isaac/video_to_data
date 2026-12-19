# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed dataclasses, enums, and validator for Human2Sim Scene Dataset v2 (``.h2s``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
import json
from pathlib import Path
from typing import Any

import numpy as np

DATASET_SCHEMA_VERSION = "2.0.0"


class TrackingStatus(IntEnum):
    """Canonical per-frame tracking provenance / observability status."""

    OBSERVED = 0
    PROPAGATED_HAND = 1
    PROPAGATED_HOLD = 2
    REACQUIRED = 3
    INTERPOLATED = 4
    MISSING = 5


TRACKING_MODE_TO_STATUS: dict[str, TrackingStatus] = {
    "visual": TrackingStatus.OBSERVED,
    "observed": TrackingStatus.OBSERVED,
    "hand": TrackingStatus.PROPAGATED_HAND,
    "propagated_hand": TrackingStatus.PROPAGATED_HAND,
    "hold": TrackingStatus.PROPAGATED_HOLD,
    "propagated_hold": TrackingStatus.PROPAGATED_HOLD,
    "reacquired": TrackingStatus.REACQUIRED,
    "interpolated": TrackingStatus.INTERPOLATED,
    "missing": TrackingStatus.MISSING,
}

STATUS_TO_TRACKING_MODE: dict[TrackingStatus, str] = {
    TrackingStatus.OBSERVED: "visual",
    TrackingStatus.PROPAGATED_HAND: "hand",
    TrackingStatus.PROPAGATED_HOLD: "hold",
    TrackingStatus.REACQUIRED: "reacquired",
    TrackingStatus.INTERPOLATED: "interpolated",
    TrackingStatus.MISSING: "missing",
}


@dataclass
class ScenePlacement:
    """Unified rigid placement + uniform scale mapping world frame -> robot/sim frame.

    Matches SimFoundry / Virtuoso ``placement.json`` conventions:
        ``p_robot = (scene_scale * (R_place @ p_world)) + t_place``
    or equivalently ``T_world_to_robot`` (4x4 rigid SE(3) matrix applied after
    or with ``scene_scale``; ``world_to_robot`` stores the 4x4 SE(3) matrix).
    """

    world_to_robot: list[list[float]] = field(
        default_factory=lambda: np.eye(4, dtype=np.float64).tolist()
    )
    scene_scale: float = 1.0
    table_height_m: float | None = None
    robot_name: str | None = None
    notes: str | None = None

    def to_matrix(self) -> np.ndarray:
        """Return 4x4 SE(3) ``world_to_robot`` matrix."""
        M = np.asarray(self.world_to_robot, dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError(f"Expected 4x4 world_to_robot matrix, got {M.shape}")
        return M

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        """Transform ``(..., 3)`` world points into robot/sim coordinates."""
        M = self.to_matrix()
        pts = np.asarray(points, dtype=np.float64) * float(self.scene_scale)
        return pts @ M[:3, :3].T + M[:3, 3]

    def apply_pose(self, pose_4x4: np.ndarray) -> np.ndarray:
        """Transform a rigid 4x4 world pose into robot/sim coordinates."""
        M = self.to_matrix()
        T = np.asarray(pose_4x4, dtype=np.float64).copy()
        T[:3, 3] = T[:3, 3] * float(self.scene_scale)
        return M @ T

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_to_robot": self.world_to_robot,
            "scene_scale": float(self.scene_scale),
            "table_height_m": self.table_height_m,
            "robot_name": self.robot_name,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScenePlacement":
        # Support both ScenePlacement native keys and SimFoundry T_place / matrix keys.
        mat = (
            data.get("world_to_robot")
            or data.get("T_place")
            or data.get("transform")
            or np.eye(4, dtype=np.float64).tolist()
        )
        return cls(
            world_to_robot=np.asarray(mat, dtype=np.float64).reshape(4, 4).tolist(),
            scene_scale=float(data.get("scene_scale", data.get("scale", 1.0))),
            table_height_m=(
                float(data["table_height_m"])
                if data.get("table_height_m") is not None
                else None
            ),
            robot_name=data.get("robot_name"),
            notes=data.get("notes"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ScenePlacement":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


@dataclass
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion_model: str = "pinhole"
    distortion_params: list[float] = field(default_factory=list)


@dataclass
class StaticSceneAssets:
    gaussians_spz: str | None = None
    gaussians_ply: str | None = None
    visual_mesh: str | None = None
    collision_mesh: str | None = None
    env_lighting: str | None = None
    method: str = "gaussian_wrapping"
    gravity_aligned: bool = True


@dataclass
class ObjectAsset:
    object_id: str
    name: str = "object"
    visual_glb: str | None = None
    visual_obj: str | None = None
    collision_hulls: str | None = None
    gaussians_spz: str | None = None
    gaussians_ply: str | None = None
    scale_baked: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


@dataclass
class SceneDatasetManifest:
    """Top-level ``dataset.json`` manifest for Scene Dataset v2 (``.h2s``)."""

    schema_version: str = DATASET_SCHEMA_VERSION
    dataset_id: str = "scene"
    num_frames: int = 0
    fps: float = 30.0
    world_up: str = "z_up"
    camera: CameraModel = field(
        default_factory=lambda: CameraModel(
            fx=500.0, fy=500.0, cx=320.0, cy=240.0, width=640, height=480
        )
    )
    static_scene: StaticSceneAssets = field(default_factory=StaticSceneAssets)
    objects: list[ObjectAsset] = field(default_factory=list)
    hands: list[str] = field(default_factory=list)
    tracks: dict[str, str] = field(default_factory=dict)
    rollouts: dict[str, str] = field(default_factory=dict)
    raw: dict[str, str] = field(default_factory=dict)
    placement_path: str | None = None
    gravity_alignment: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneDatasetManifest":
        cam = CameraModel(**data["camera"])
        static = StaticSceneAssets(**data.get("static_scene", {}))
        objs = [ObjectAsset(**o) for o in data.get("objects", [])]
        return cls(
            schema_version=str(data.get("schema_version", DATASET_SCHEMA_VERSION)),
            dataset_id=str(data.get("dataset_id", "scene")),
            num_frames=int(data.get("num_frames", 0)),
            fps=float(data.get("fps", 30.0)),
            world_up=str(data.get("world_up", "z_up")),
            camera=cam,
            static_scene=static,
            objects=objs,
            hands=list(data.get("hands", [])),
            tracks=dict(data.get("tracks", {})),
            rollouts=dict(data.get("rollouts", {})),
            raw=dict(data.get("raw", {})),
            placement_path=data.get("placement_path"),
            gravity_alignment=data.get("gravity_alignment"),
            metadata=dict(data.get("metadata", {})),
        )


def validate_dataset_manifest(
    manifest: SceneDatasetManifest | dict[str, Any],
    dataset_root: str | Path | None = None,
) -> list[str]:
    """Validate a Scene Dataset v2 manifest and return a list of errors (empty = valid)."""
    errors: list[str] = []
    if isinstance(manifest, dict):
        try:
            m = SceneDatasetManifest.from_dict(manifest)
        except Exception as exc:
            return [f"Malformed dataset manifest structure: {exc}"]
    else:
        m = manifest

    if m.schema_version != DATASET_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version={m.schema_version!r}; expected {DATASET_SCHEMA_VERSION!r}"
        )
    if m.num_frames < 0:
        errors.append(f"num_frames must be non-negative, got {m.num_frames}")
    if not np.isfinite(m.fps) or m.fps <= 0:
        errors.append(f"fps must be positive finite, got {m.fps}")
    if m.world_up not in {"z_up", "y_up", "z_down", "y_down", "x_up", "x_down"}:
        errors.append(f"Invalid world_up={m.world_up!r}")
    if m.camera.fx <= 0 or m.camera.fy <= 0 or m.camera.width <= 0 or m.camera.height <= 0:
        errors.append(f"Invalid camera intrinsics: {m.camera}")

    for side in m.hands:
        if side not in {"left", "right"}:
            errors.append(f"Invalid hand side {side!r}; expected 'left' or 'right'")

    if dataset_root is not None:
        root = Path(dataset_root)
        rel_paths: list[tuple[str, str | None]] = [
            ("static_scene.gaussians_spz", m.static_scene.gaussians_spz),
            ("static_scene.gaussians_ply", m.static_scene.gaussians_ply),
            ("static_scene.visual_mesh", m.static_scene.visual_mesh),
            ("static_scene.collision_mesh", m.static_scene.collision_mesh),
            ("static_scene.env_lighting", m.static_scene.env_lighting),
            ("placement_path", m.placement_path),
        ]
        for obj in m.objects:
            rel_paths.extend(
                [
                    (f"objects.{obj.object_id}.visual_glb", obj.visual_glb),
                    (f"objects.{obj.object_id}.visual_obj", obj.visual_obj),
                    (f"objects.{obj.object_id}.collision_hulls", obj.collision_hulls),
                    (f"objects.{obj.object_id}.gaussians_spz", obj.gaussians_spz),
                    (f"objects.{obj.object_id}.gaussians_ply", obj.gaussians_ply),
                ]
            )
        for group_name, mapping in (("tracks", m.tracks), ("rollouts", m.rollouts), ("raw", m.raw)):
            for k, v in mapping.items():
                rel_paths.append((f"{group_name}.{k}", v))

        for label, rel in rel_paths:
            if rel is None:
                continue
            target = root / rel
            if not target.exists():
                errors.append(f"Missing referenced asset {label}: {rel}")

    return errors
