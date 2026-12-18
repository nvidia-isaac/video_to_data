# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parquet export and SPIDER-style physics-based augmentation specs for refined retargets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from flash_chord.sampling.config import AugmentationConfig
from flash_chord.sampling.mppi import RefinementResult


@dataclass(frozen=True)
class AugmentationVariant:
    """One physical-variation configuration for SPIDER-style data augmentation."""

    variant_id: int
    object_scale: float
    contact_friction: float
    mass_scale: float
    root_xy_offset_m: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["root_xy_offset_m"] = list(self.root_xy_offset_m)
        return d


def generate_augmentation_variants(config: AugmentationConfig) -> list[AugmentationVariant]:
    """Generate deterministic stratified physical variations for physics-based augmentation.

    Uses stratified uniform draws across each physical dimension (object scale, contact
    friction, mass scale, and planar root jitter) so small variant counts cover the
    parameter hypercube evenly.
    """
    n = int(config.num_variants)
    if n <= 0:
        return []
    rng = np.random.default_rng(config.seed)

    def _stratified(lo: float, hi: float) -> np.ndarray:
        if hi == lo:
            return np.full(n, lo, dtype=np.float64)
        bins = (np.arange(n, dtype=np.float64) + rng.random(n)) / float(n)
        rng.shuffle(bins)
        return lo + bins * (hi - lo)

    scales = _stratified(*config.object_scale_range)
    frictions = _stratified(*config.contact_friction_range)
    masses = _stratified(*config.mass_scale_range)
    jx = _stratified(-config.root_xy_jitter_m, config.root_xy_jitter_m)
    jy = _stratified(-config.root_xy_jitter_m, config.root_xy_jitter_m)

    return [
        AugmentationVariant(
            variant_id=i,
            object_scale=float(scales[i]),
            contact_friction=float(frictions[i]),
            mass_scale=float(masses[i]),
            root_xy_offset_m=(float(jx[i]), float(jy[i])),
        )
        for i in range(n)
    ]


def _extract_hand_fields_from_joint_q(
    achieved_robot_joint_q: np.ndarray,
    *,
    sides: tuple[str, ...] = ("right", "left"),
    wrist_pos_q_ids: dict[str, tuple[int, ...]] | None = None,
    wrist_orient_q_id: dict[str, int] | None = None,
    finger_q_ids: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Extract ManoSharpa wrist (pos + wxyz) and finger columns using exact ``HandLayout`` q IDs."""
    out: dict[str, Any] = {}
    q = np.asarray(achieved_robot_joint_q, dtype=np.float32)
    for side in sides:
        if wrist_pos_q_ids and side in wrist_pos_q_ids and len(wrist_pos_q_ids[side]) == 3:
            out[f"robot_{side}_wrist_position"] = q[:, list(wrist_pos_q_ids[side])].tolist()
        if wrist_orient_q_id and side in wrist_orient_q_id and wrist_orient_q_id[side] >= 0:
            s = int(wrist_orient_q_id[side])
            # Newton/Warp ball-joint quaternion is xyzw -> Parquet uses wxyz.
            out[f"robot_{side}_wrist_wxyz"] = q[:, [s + 3, s, s + 1, s + 2]].tolist()
        if finger_q_ids and side in finger_q_ids and len(finger_q_ids[side]) > 0:
            out[f"robot_{side}_finger_joints"] = q[:, list(finger_q_ids[side])].tolist()
    return out


def export_refined_parquet(
    source_parquet: str | Path,
    output_dir: str | Path,
    result: RefinementResult,
    *,
    control_fps: float,
    variant: AugmentationVariant | None = None,
    wrist_pos_q_ids: dict[str, tuple[int, ...]] | None = None,
    wrist_orient_q_id: dict[str, int] | None = None,
    finger_q_ids: dict[str, tuple[int, ...]] | None = None,
    robot_joint_q_ids: tuple[int, ...] | None = None,
) -> dict[str, Path]:
    """Export refined physics trajectory to Parquet + ``physics_gate.json`` + ``refined_actions.npz``.

    Preserves the source Parquet's schema and metadata (works for both ``motion_v1``
    and ``ManoSharpaData`` single-row Parquets), replacing the achieved robot and
    object tracks with the verified zero-VOC rollout.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from flash_chord.assets.registry import resolve_asset_path
    from flash_chord.data.parquet import resolve_parquet

    src_path = resolve_parquet(source_parquet)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(src_path)
    if table.num_rows != 1:
        raise ValueError(f"expected single-row source parquet, got {table.num_rows} rows: {src_path}")

    row = {name: table[name][0].as_py() for name in table.column_names}
    for asset_col in ("object_mesh_paths", "object_urdf_paths"):
        if asset_col in row and isinstance(row[asset_col], list):
            row[asset_col] = [
                resolve_asset_path(p, reference_path=src_path) if isinstance(p, str) and p else p
                for p in row[asset_col]
            ]
    num_frames = int(result.achieved_object_pos_w.shape[0])

    if "fps" in row:
        row["fps"] = float(control_fps)
    if "object_body_position" in row:
        row["object_body_position"] = result.achieved_object_pos_w.astype(np.float32).tolist()
    if "object_body_wxyz" in row:
        row["object_body_wxyz"] = result.achieved_object_quat_w.astype(np.float32).tolist()
    if "object_root_position" in row and result.achieved_object_pos_w.shape[1] > 0:
        row["object_root_position"] = result.achieved_object_pos_w[:, 0, :].astype(np.float32).tolist()

    # Whole-body motion_v1 schema
    if "robot_joint_positions" in row:
        if robot_joint_q_ids is not None:
            q_slice = result.achieved_robot_joint_q[:, list(robot_joint_q_ids)]
        else:
            q_slice = result.achieved_robot_joint_q
        row["robot_joint_positions"] = q_slice.astype(np.float32).tolist()

    # Floating-hand ManoSharpa schema
    hand_updates = _extract_hand_fields_from_joint_q(
        result.achieved_robot_joint_q,
        wrist_pos_q_ids=wrist_pos_q_ids,
        wrist_orient_q_id=wrist_orient_q_id,
        finger_q_ids=finger_q_ids,
    )
    for key, val in hand_updates.items():
        if key in row:
            row[key] = val

    # Resize remaining time-series columns if control_fps resampled frame count.
    orig_len = None
    for name in table.column_names:
        val = table[name][0].as_py()
        if isinstance(val, list) and len(val) > 1 and name not in (
            "object_body_names",
            "safe_object_body_names",
            "object_mesh_paths",
            "object_urdf_paths",
            "object_mesh_radius",
            "robot_joint_names",
            "ee_link_names",
            "hand_sides",
            "hand_frame_names",
            "hand_finger_joint_names",
            "mano_link_names",
            "mano_right_betas",
            "mano_left_betas",
            "right_robot_finger_joint_names",
            "right_robot_frame_names",
            "right_robot_frame_task_names",
            "left_robot_finger_joint_names",
            "left_robot_frame_names",
            "left_robot_frame_task_names",
        ):
            orig_len = len(val)
            break

    if orig_len is not None and orig_len != num_frames and orig_len > 1:
        idx = np.linspace(0, orig_len - 1, num_frames).round().astype(int)
        updated_keys = {
            "object_body_position",
            "object_body_wxyz",
            "object_root_position",
            "robot_joint_positions",
            *hand_updates.keys(),
        }
        for name, val in list(row.items()):
            if name in updated_keys:
                continue
            if isinstance(val, list) and len(val) == orig_len:
                row[name] = [val[int(i)] for i in idx]

    arrays = [pa.array([row[name]], type=table.schema.field(name).type) for name in table.column_names]
    out_table = pa.Table.from_arrays(arrays, schema=table.schema)
    parquet_path = out_dir / "data.parquet"
    pq.write_table(out_table, parquet_path)

    actions_path = out_dir / "refined_actions.npz"
    np.savez_compressed(
        actions_path,
        refined_actions=result.refined_actions,
        achieved_robot_joint_q=result.achieved_robot_joint_q,
        achieved_object_pos_w=result.achieved_object_pos_w,
        achieved_object_quat_w=result.achieved_object_quat_w,
        per_step_scores=result.per_step_scores,
        control_fps=np.float32(control_fps),
    )

    gate_payload: dict[str, Any] = {
        "source_parquet": str(src_path),
        "control_fps": float(control_fps),
        "num_frames": num_frames,
        "gate": result.gate.to_dict(),
    }
    if variant is not None:
        gate_payload["augmentation_variant"] = variant.to_dict()
    gate_path = out_dir / "physics_gate.json"
    gate_path.write_text(json.dumps(gate_payload, indent=2, sort_keys=True))

    return {
        "parquet": parquet_path,
        "actions": actions_path,
        "gate": gate_path,
    }
