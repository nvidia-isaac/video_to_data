# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Standalone Stage 2 motion_v1 Parquet and Stage 1 static-scene task loader."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp

from .schema import ObjectSpec, SceneSpec, TaskSpec

_REQUIRED_COLUMNS = (
    "schema_version",
    "motion_kind",
    "source_dataset",
    "fps",
    "coord_frame",
    "robot_joint_names",
    "robot_joint_positions",
    "object_name",
    "object_body_names",
    "object_mesh_paths",
    "object_urdf_paths",
    "object_body_position",
    "object_body_wxyz",
    "object_articulation",
    "sequence_id",
    "robot_name",
)

# Default Vega Sharpa 58-DoF joint order matching groot_finetune/contracts.py (VEGA_SHARPA_JOINT).
DEFAULT_VEGA_JOINT_NAMES: tuple[str, ...] = (
    "R_arm_j1",
    "R_arm_j2",
    "R_arm_j3",
    "R_arm_j4",
    "R_arm_j5",
    "R_arm_j6",
    "R_arm_j7",
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
    "L_arm_j1",
    "L_arm_j2",
    "L_arm_j3",
    "L_arm_j4",
    "L_arm_j5",
    "L_arm_j6",
    "L_arm_j7",
    "left_thumb_CMC_FE",
    "left_thumb_CMC_AA",
    "left_thumb_MCP_FE",
    "left_thumb_MCP_AA",
    "left_thumb_IP",
    "left_index_MCP_FE",
    "left_index_MCP_AA",
    "left_index_PIP",
    "left_index_DIP",
    "left_middle_MCP_FE",
    "left_middle_MCP_AA",
    "left_middle_PIP",
    "left_middle_DIP",
    "left_ring_MCP_FE",
    "left_ring_MCP_AA",
    "left_ring_PIP",
    "left_ring_DIP",
    "left_pinky_CMC",
    "left_pinky_MCP_FE",
    "left_pinky_MCP_AA",
    "left_pinky_PIP",
    "left_pinky_DIP",
)

_ROBOTIC_ROOT = Path(__file__).resolve().parents[3]
_REPO_ASSETS_DIR = _ROBOTIC_ROOT / "source" / "robotic_grounding" / "robotic_grounding" / "assets"
_FLASH_CHORD_ASSETS_DIR = _ROBOTIC_ROOT / "flash_chord" / "src" / "flash_chord" / "assets"


_OPTIONAL_CONTACT_COLUMNS = (
    "hand_contact_active",
    "hand_object_contact_positions",
    "hand_object_contact_normals",
    "hand_object_contact_part_ids",
)


@dataclass(frozen=True)
class LoadedMotionTask:
    """Resampled host-side motion arrays paired with its declarative TaskSpec."""

    spec: TaskSpec
    source_fps: float
    joint_pos: np.ndarray  # [T, J] ordered according to spec.joint_names
    object_pos: np.ndarray  # [T, O, 3]
    object_quat_wxyz: np.ndarray  # [T, O, 4]
    hand_contact_active: np.ndarray | None = None  # [T, 2] float32 (left, right)
    hand_object_contact_positions: np.ndarray | None = None  # [T, 2, P, 3] float32
    hand_object_contact_normals: np.ndarray | None = None  # [T, 2, P, 3] float32
    hand_object_contact_part_ids: np.ndarray | None = None  # [T, 2, P] int32


def resolve_parquet(path: str | Path) -> Path:
    """Resolve a Parquet file or a directory containing exactly one Parquet file."""
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return resolved
    if not resolved.exists():
        raise FileNotFoundError(f"motion parquet path does not exist: {resolved}")
    if not resolved.is_dir():
        raise ValueError(f"motion parquet path must be a file or directory: {resolved}")
    files = sorted(p for p in resolved.rglob("*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no .parquet file found under: {resolved}")
    if len(files) != 1:
        raise ValueError(f"expected exactly one .parquet file under {resolved}, found {len(files)}")
    return files[0]


def _partition_values(parquet_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for parent in parquet_path.parents:
        if "=" not in parent.name:
            continue
        key, encoded = parent.name.split("=", 1)
        if key:
            values.setdefault(key, unquote(encoded))
    return values


def _candidate_asset_roots(reference_path: Path) -> list[Path]:
    roots: list[Path] = []
    env_assets = os.environ.get("VIRTUOSO_ASSETS_DIR") or os.environ.get("V2D_ASSETS_DIR")
    if env_assets:
        roots.append(Path(env_assets).expanduser().resolve())

    # Sibling human_motion_data / assets roots around the parquet file (e.g. an E2E run root).
    parts = reference_path.resolve().parts
    for marker in ("assets", "human_motion_data"):
        indices = [i for i, part in enumerate(parts) if part == marker]
        if indices:
            root = Path(*parts[: indices[-1] + 1])
            roots.append(root)
            if marker == "human_motion_data":
                roots.append(root.parent)

    for default_root in (_REPO_ASSETS_DIR, _FLASH_CHORD_ASSETS_DIR):
        if default_root.is_dir():
            roots.append(default_root)
    return roots


def resolve_asset_path(raw_path: str, *, reference_path: Path) -> Path:
    """Resolve a Parquet-stored URDF or mesh path across container/host/repo prefixes."""
    direct = Path(raw_path)
    if direct.is_file():
        return direct.resolve()

    roots = _candidate_asset_roots(reference_path)
    for marker in ("/assets/", "/human_motion_data/", "/data/object_assets/"):
        idx = raw_path.rfind(marker)
        if idx == -1:
            continue
        suffix = raw_path[idx + len(marker) :]
        for root in roots:
            candidates = [root / suffix]
            if marker == "/assets/" and suffix.startswith("human_motion_data/"):
                candidates.append(root / suffix[len("human_motion_data/") :])
            if marker == "/human_motion_data/":
                candidates.append(root / "human_motion_data" / suffix)
            for candidate in candidates:
                if candidate.is_file():
                    return candidate.resolve()

    raise FileNotFoundError(
        f"unable to resolve object asset path {raw_path!r} relative to {reference_path}"
    )


def _lerp(values: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    flat = values.reshape(len(src_t), -1)
    idx = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, len(src_t) - 2)
    t0 = src_t[idx]
    t1 = src_t[idx + 1]
    alpha = np.clip((dst_t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)[:, None]
    out = (1.0 - alpha) * flat[idx] + alpha * flat[idx + 1]
    return out.reshape((len(dst_t), *values.shape[1:])).astype(np.float32)


def _slerp_wxyz(quats: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    # quats: [T, ..., 4] in wxyz
    orig_shape = quats.shape[1:-1]
    flat = quats.reshape(len(src_t), -1, 4)
    dst_t_clamped = np.clip(dst_t, src_t[0], src_t[-1])
    result = np.empty((len(dst_t), flat.shape[1], 4), dtype=np.float32)
    for k in range(flat.shape[1]):
        q_wxyz = flat[:, k, :]
        norms = np.linalg.norm(q_wxyz, axis=-1, keepdims=True)
        q_wxyz = q_wxyz / np.maximum(norms, 1e-12)
        q_xyzw = q_wxyz[:, [1, 2, 3, 0]]
        rot = Rotation.from_quat(q_xyzw)
        interp = Slerp(src_t, rot)(dst_t_clamped).as_quat()
        result[:, k, :] = interp[:, [3, 0, 1, 2]].astype(np.float32)
    return result.reshape((len(dst_t), *orig_shape, 4))


def _playback_times(
    num_frames: int,
    source_fps: float,
    target_fps: float,
    motion_speed: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(motion_speed) or motion_speed <= 0.0:
        raise ValueError(f"motion_speed must be finite and positive, got {motion_speed}")
    if num_frames < 2:
        t = np.zeros(num_frames, dtype=np.float64)
        return t, t
    duration = (num_frames - 1) / float(source_fps)
    src_t = np.arange(num_frames, dtype=np.float64) / float(source_fps)
    if motion_speed == 1.0:
        num_dst = int(round(duration * float(target_fps))) + 1
        dst_t = np.clip(np.arange(num_dst, dtype=np.float64) / float(target_fps), 0.0, duration)
        return src_t, dst_t
    sample_count = int(duration * float(target_fps) / float(motion_speed))
    if sample_count < 2:
        raise ValueError(f"motion_speed={motion_speed} produces fewer than 2 samples")
    dst_t = np.linspace(0.0, duration, sample_count, dtype=np.float64)
    return src_t, dst_t


def _parse_side_time_array(
    raw: Any,
    num_frames: int,
    dtype: np.dtype[Any] | type,
) -> np.ndarray | None:
    """Parse a per-side [S, T, ...] or time-first [T, S, ...] contact column into [T, S, ...]."""
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=dtype)
    if arr.ndim >= 2 and arr.shape[0] == 2 and arr.shape[1] == num_frames:
        return np.ascontiguousarray(np.swapaxes(arr, 0, 1))
    if arr.ndim >= 2 and arr.shape[0] == num_frames:
        return np.ascontiguousarray(arr)
    return None


def _nearest_sample(values: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Nearest-neighbor resample along axis 0 to preserve discrete/masked contact labels."""
    idx = np.searchsorted(src_t, dst_t, side="left")
    idx = np.clip(idx, 0, len(src_t) - 1)
    prev = np.maximum(idx - 1, 0)
    choose_prev = np.abs(dst_t - src_t[prev]) <= np.abs(src_t[idx] - dst_t)
    nearest = np.where(choose_prev, prev, idx)
    return np.ascontiguousarray(values[nearest])


def load_contract_info(contract_path: str | Path | None) -> tuple[str, str | None, tuple[str, ...]]:
    """Read joint order and contract digest from an EmbodimentContract JSON if provided."""
    if contract_path is None:
        return "vega_sharpa_joint", None, DEFAULT_VEGA_JOINT_NAMES
    path = Path(contract_path).expanduser().resolve()
    payload = json.loads(path.read_text(encoding="utf-8"))
    joint_names = tuple(str(name) for name in payload["joint_names"])
    import hashlib

    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return str(payload["contract_id"]), digest, joint_names


def load_motion_v1_task(
    parquet_path: str | Path,
    *,
    fps: int = 20,
    motion_speed: float = 0.5,
    contract_path: str | Path | None = None,
    static_collision_mesh: str | Path | None = None,
    static_collision_placement: str | Path | None = None,
    simfoundry_scene: str | Path | None = None,
    ground_plane: bool = True,
    ground_at_object_start: bool = True,
    contact_friction: float = 1.0,
    convex_decompose: bool = False,
    frame_window: tuple[int, int] = (0, -1),
) -> LoadedMotionTask:
    """Load one Stage 2 ``motion_v1/single_robot`` Parquet into a Virtuoso task."""
    resolved = resolve_parquet(parquet_path)
    pf = pq.ParquetFile(resolved)
    if pf.metadata.num_rows != 1:
        raise ValueError(f"expected single-row motion_v1 parquet, got {pf.metadata.num_rows} rows: {resolved}")

    available = set(pf.schema_arrow.names)
    projected = [
        col for col in (*_REQUIRED_COLUMNS, *_OPTIONAL_CONTACT_COLUMNS) if col in available
    ]
    table = pf.read(columns=projected)
    cells: dict[str, Any] = {col: table[col][0].as_py() for col in projected}
    for key, val in _partition_values(resolved).items():
        cells.setdefault(key, val)

    if cells.get("schema_version") != "motion_v1":
        raise ValueError(f"unsupported schema_version={cells.get('schema_version')!r}: {resolved}")
    if cells.get("motion_kind") != "single_robot":
        raise ValueError(f"unsupported motion_kind={cells.get('motion_kind')!r}: {resolved}")
    coord_frame = cells.get("coord_frame")
    if coord_frame not in ("world", "robot_base_z_up"):
        raise ValueError(f"unsupported coord_frame={coord_frame!r}: {resolved}")

    source_fps = float(cells["fps"])
    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError(f"invalid source fps={source_fps}")

    src_joint_names = tuple(str(n) for n in cells["robot_joint_names"])
    joint_pos = np.asarray(cells["robot_joint_positions"], dtype=np.float32)
    if joint_pos.ndim != 2 or joint_pos.shape[1] != len(src_joint_names):
        raise ValueError(
            f"robot_joint_positions shape {joint_pos.shape} disagrees with {len(src_joint_names)} names"
        )
    num_frames = joint_pos.shape[0]

    contract_id, contract_sha, target_joint_names = load_contract_info(contract_path)
    missing_joints = [name for name in target_joint_names if name not in src_joint_names]
    if missing_joints:
        raise ValueError(f"parquet missing required contract joints: {missing_joints[:8]}")
    reorder = [src_joint_names.index(name) for name in target_joint_names]
    joint_pos = np.ascontiguousarray(joint_pos[:, reorder], dtype=np.float32)

    obj_names = tuple(str(n) for n in cells["object_body_names"])
    obj_pos = np.asarray(cells["object_body_position"], dtype=np.float32)
    obj_quat = np.asarray(cells["object_body_wxyz"], dtype=np.float32)
    if obj_pos.shape != (num_frames, len(obj_names), 3):
        raise ValueError(f"object_body_position shape {obj_pos.shape} != {(num_frames, len(obj_names), 3)}")
    if obj_quat.shape != (num_frames, len(obj_names), 4):
        raise ValueError(f"object_body_wxyz shape {obj_quat.shape} != {(num_frames, len(obj_names), 4)}")
    obj_quat = obj_quat / np.maximum(np.linalg.norm(obj_quat, axis=-1, keepdims=True), 1e-12)

    articulation = cells.get("object_articulation")
    if articulation is not None:
        art = np.asarray(articulation, dtype=np.float32)
        if art.ndim == 2 and art.shape[1] > 0 and not np.allclose(art, 0.0):
            raise ValueError("Virtuoso v1 currently supports rigid free objects only (non-zero object articulation)")

    raw_urdfs = [str(p) for p in (cells.get("object_urdf_paths") or ())]
    raw_meshes = [str(p) for p in (cells.get("object_mesh_paths") or ())]
    if len(raw_urdfs) != len(obj_names):
        raise ValueError(
            f"expected one rigid URDF per object body ({len(obj_names)}), got {len(raw_urdfs)}"
        )

    objects = tuple(
        ObjectSpec(
            name=name,
            urdf_path=resolve_asset_path(urdf, reference_path=resolved),
            mesh_path=resolve_asset_path(raw_meshes[i], reference_path=resolved)
            if i < len(raw_meshes) and raw_meshes[i]
            else None,
            convex_decompose=convex_decompose,
        )
        for i, (name, urdf) in enumerate(zip(obj_names, raw_urdfs, strict=True))
    )

    hand_contact_active = _parse_side_time_array(
        cells.get("hand_contact_active"), num_frames, np.float32
    )
    hand_object_contact_positions = _parse_side_time_array(
        cells.get("hand_object_contact_positions"), num_frames, np.float32
    )
    hand_object_contact_normals = _parse_side_time_array(
        cells.get("hand_object_contact_normals"), num_frames, np.float32
    )
    hand_object_contact_part_ids = _parse_side_time_array(
        cells.get("hand_object_contact_part_ids"), num_frames, np.int32
    )

    if abs(float(fps) - source_fps) > 1e-6 or abs(float(motion_speed) - 1.0) > 1e-6:
        src_t, dst_t = _playback_times(num_frames, source_fps, float(fps), float(motion_speed))
        joint_pos = _lerp(joint_pos, src_t, dst_t)
        obj_pos = _lerp(obj_pos, src_t, dst_t)
        obj_quat = _slerp_wxyz(obj_quat, src_t, dst_t)
        if hand_contact_active is not None:
            hand_contact_active = _nearest_sample(hand_contact_active, src_t, dst_t)
        if hand_object_contact_positions is not None:
            hand_object_contact_positions = _nearest_sample(
                hand_object_contact_positions, src_t, dst_t
            )
        if hand_object_contact_normals is not None:
            hand_object_contact_normals = _nearest_sample(
                hand_object_contact_normals, src_t, dst_t
            )
        if hand_object_contact_part_ids is not None:
            hand_object_contact_part_ids = _nearest_sample(
                hand_object_contact_part_ids, src_t, dst_t
            )

    start, end = frame_window
    stop = None if end < 0 else end
    joint_pos = np.ascontiguousarray(joint_pos[start:stop], dtype=np.float32)
    obj_pos = np.ascontiguousarray(obj_pos[start:stop], dtype=np.float32)
    obj_quat = np.ascontiguousarray(obj_quat[start:stop], dtype=np.float32)
    if hand_contact_active is not None:
        hand_contact_active = np.ascontiguousarray(
            hand_contact_active[start:stop], dtype=np.float32
        )
    if hand_object_contact_positions is not None:
        hand_object_contact_positions = np.ascontiguousarray(
            hand_object_contact_positions[start:stop], dtype=np.float32
        )
    if hand_object_contact_normals is not None:
        hand_object_contact_normals = np.ascontiguousarray(
            hand_object_contact_normals[start:stop], dtype=np.float32
        )
    if hand_object_contact_part_ids is not None:
        hand_object_contact_part_ids = np.ascontiguousarray(
            hand_object_contact_part_ids[start:stop], dtype=np.int32
        )
    if joint_pos.shape[0] < 2:
        raise ValueError(f"motion task requires at least 2 frames after slicing, got {joint_pos.shape[0]}")

    static_mesh_path = (
        Path(static_collision_mesh).expanduser().resolve()
        if static_collision_mesh is not None
        else None
    )
    if static_mesh_path is not None and not static_mesh_path.is_file():
        raise FileNotFoundError(f"static collision mesh not found: {static_mesh_path}")

    static_placement_path = (
        Path(static_collision_placement).expanduser().resolve()
        if static_collision_placement is not None
        else None
    )
    if static_placement_path is not None:
        if not static_placement_path.is_file():
            raise FileNotFoundError(
                f"static collision placement not found: {static_placement_path}"
            )
        if static_mesh_path is None:
            raise ValueError(
                "static_collision_placement requires static_collision_mesh"
            )

    sf_path = Path(simfoundry_scene).expanduser().resolve() if simfoundry_scene is not None else None
    if sf_path is not None:
        if static_mesh_path is not None:
            raise ValueError("SimFoundry and raw static mesh collisions are mutually exclusive")
        if not sf_path.is_file():
            raise FileNotFoundError(f"SimFoundry scene not found: {sf_path}")
    use_default_ground = static_mesh_path is None and sf_path is None
    scene = SceneSpec(
        static_collision_mesh=static_mesh_path,
        static_collision_placement=static_placement_path,
        simfoundry_scene=sf_path,
        ground_plane=ground_plane and use_default_ground,
        ground_at_object_start=ground_at_object_start and use_default_ground,
        contact_friction=contact_friction,
    )
    task_id = str(cells.get("sequence_id") or cells.get("object_name") or resolved.stem)
    robot_name = str(cells.get("robot_name") or "vega_sharpa")
    spec = TaskSpec(
        task_id=task_id,
        parquet_path=resolved,
        robot_name=robot_name,
        joint_names=target_joint_names,
        objects=objects,
        scene=scene,
        fps=int(fps),
        motion_speed=float(motion_speed),
        frame_window=frame_window,
        embodiment_contract_id=contract_id,
        embodiment_contract_sha256=contract_sha,
    )
    return LoadedMotionTask(
        spec=spec,
        source_fps=source_fps,
        joint_pos=joint_pos,
        object_pos=obj_pos,
        object_quat_wxyz=obj_quat,
        hand_contact_active=hand_contact_active,
        hand_object_contact_positions=hand_object_contact_positions,
        hand_object_contact_normals=hand_object_contact_normals,
        hand_object_contact_part_ids=hand_object_contact_part_ids,
    )
