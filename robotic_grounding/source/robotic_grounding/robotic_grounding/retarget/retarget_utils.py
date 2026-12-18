# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared utilities for converting hand-object datasets to ManoSharpaData schema.

Uses Beat-in-our-hearts/EMR for Sharpa Wave retargeting (both sequence-level
object-aware ``InteractionMeshRetargeter`` and object-free ``DexterousTeleopRetargeter``)
and ``frax`` + ``ElastiQP`` for Dex3 retargeting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from robotic_grounding.retarget import G1_URDF_DIR, MESHES_DIR, SHARPA_WAVE_XMLS_DIR
from robotic_grounding.retarget.emr_backend import (
    EMRMode,
    retarget_mano_sequence_to_sharpa,
)
from robotic_grounding.retarget.hand_kinematics import (
    Dex3HandKinematics,
    HandKinematics,
    SharpaHandKinematics,
)

# Default partition columns when saving to Parquet (shared across datasets)
DEFAULT_PARTITION_COLS = ["sequence_id", "robot_name"]


def setup_sharpa_kinematics(
    side: Literal["right", "left"],
    frequency: float = 200.0,
    max_iter: int = 100,
    frame_tasks_converged_threshold: float = 1e-6,
) -> HandKinematics:
    """Create EMR-backed :class:`SharpaHandKinematics` for the Sharpa Wave hand."""
    robot_asset_path = str(SHARPA_WAVE_XMLS_DIR / f"{side}_sharpawave.xml")
    return SharpaHandKinematics(
        side=side,
        robot_asset_path=robot_asset_path,
        source_model="mano",
        use_relative_frames=False,
        max_iter=max_iter,
        frequency=frequency,
        frame_tasks_converged_threshold=frame_tasks_converged_threshold,
    )


def setup_dex3_kinematics(
    side: Literal["right", "left"],
    frequency: float = 100.0,
    max_iter: int = 100,
    frame_tasks_converged_threshold: float = 1e-6,
) -> HandKinematics:
    """Create frax-backed :class:`Dex3HandKinematics` for the Dex3 hand."""
    robot_asset_path = str(G1_URDF_DIR / f"dex3_{side}.urdf")
    package_dirs = [str(MESHES_DIR)]
    return Dex3HandKinematics(
        side=side,
        robot_asset_path=robot_asset_path,
        package_dirs=package_dirs,
        source_model="mano",
        use_relative_frames=False,
        max_iter=max_iter,
        frequency=frequency,
        frame_tasks_converged_threshold=frame_tasks_converged_threshold,
    )


def populate_sharpa_dict_with_emr(
    data: Any,
    *,
    right_mano_joints: np.ndarray | None = None,
    left_mano_joints: np.ndarray | None = None,
    object_mesh_paths: list[str | Path] | None = None,
    vertex_scale: float = 1.0,
    emr_mode: EMRMode = "auto",
    bimanual_separate_mm: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run EMR sequence retargeting on a loaded ``ManoSharpaData`` record.

    Returns:
        ``(populated_data_dict, emr_output)`` where ``populated_data_dict`` is
        ready for ``ManoSharpaData(**populated_data_dict)`` and ``emr_output``
        additionally exposes ``right_qpos`` / ``left_qpos`` ``(T, 29)`` arrays
        for visualization and ``emr_method_used``.
    """
    kp_r = (
        np.asarray(data.mano_right_joints, dtype=np.float64)
        if right_mano_joints is None
        else np.asarray(right_mano_joints, dtype=np.float64)
    )
    kp_l = (
        np.asarray(data.mano_left_joints, dtype=np.float64)
        if left_mano_joints is None
        else np.asarray(left_mano_joints, dtype=np.float64)
    )
    mesh_paths = (
        object_mesh_paths
        if object_mesh_paths is not None
        else list(getattr(data, "object_mesh_paths", None) or [])
    )
    body_names = list(getattr(data, "object_body_names", None) or [])
    body_pos = getattr(data, "object_body_position", None)
    body_wxyz = getattr(data, "object_body_wxyz", None)
    fps = float(getattr(data, "fps", 30.0) or 30.0)

    emr_out = retarget_mano_sequence_to_sharpa(
        kp_r,
        kp_l,
        fps=fps,
        object_mesh_paths=mesh_paths,
        object_body_names=body_names,
        object_body_position=(
            np.asarray(body_pos, dtype=np.float64) if body_pos else None
        ),
        object_body_wxyz=(
            np.asarray(body_wxyz, dtype=np.float64) if body_wxyz else None
        ),
        vertex_scale=vertex_scale,
        emr_mode=emr_mode,
        bimanual_separate_mm=bimanual_separate_mm,
    )

    d = data.to_dict()
    for key in (
        "right_robot_finger_joint_names",
        "right_robot_frame_names",
        "right_robot_frame_task_names",
        "left_robot_finger_joint_names",
        "left_robot_frame_names",
        "left_robot_frame_task_names",
        "robot_right_wrist_position",
        "robot_right_wrist_wxyz",
        "robot_right_finger_joints",
        "robot_right_frames",
        "robot_right_frame_task_errors",
        "robot_right_num_optimization_iterations",
        "robot_left_wrist_position",
        "robot_left_wrist_wxyz",
        "robot_left_finger_joints",
        "robot_left_frames",
        "robot_left_frame_task_errors",
        "robot_left_num_optimization_iterations",
    ):
        d[key] = emr_out[key]
    return d, emr_out


def run_frame_ik(  # noqa: PLR0917
    right_kinematics: HandKinematics,
    left_kinematics: HandKinematics,
    right_mano_joints: Any,
    right_mano_joints_wxyz: Any,
    left_mano_joints: Any,
    left_mano_joints_wxyz: Any,
    mano_to_robot_scale: float,
    right_qpos_prev: Optional[np.ndarray] = None,
    left_qpos_prev: Optional[np.ndarray] = None,
    right_wrist_position: Optional[np.ndarray] = None,
    right_wrist_quat_xyzw: Optional[np.ndarray] = None,
    left_wrist_position: Optional[np.ndarray] = None,
    left_wrist_quat_xyzw: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Run single-frame hand retargeting for both hands."""
    if right_qpos_prev is None:
        right_qpos = right_kinematics.robot.q0.copy()
        if right_wrist_position is not None:
            right_qpos[:3] = right_wrist_position
        if right_wrist_quat_xyzw is not None:
            right_qpos[3:7] = right_wrist_quat_xyzw
        right_arg = None if isinstance(right_kinematics, SharpaHandKinematics) else right_qpos
    else:
        right_arg = right_qpos_prev.copy()

    if left_qpos_prev is None:
        left_qpos = left_kinematics.robot.q0.copy()
        if left_wrist_position is not None:
            left_qpos[:3] = left_wrist_position
        if left_wrist_quat_xyzw is not None:
            left_qpos[3:7] = left_wrist_quat_xyzw
        left_arg = None if isinstance(left_kinematics, SharpaHandKinematics) else left_qpos
    else:
        left_arg = left_qpos_prev.copy()

    right_results = right_kinematics.compute(
        right_mano_joints,
        right_mano_joints_wxyz,
        source_to_robot_scale=mano_to_robot_scale,
        qpos=right_arg,
    )
    right_qpos = right_results["q"]

    left_results = left_kinematics.compute(
        left_mano_joints,
        left_mano_joints_wxyz,
        source_to_robot_scale=mano_to_robot_scale,
        qpos=left_arg,
    )
    left_qpos = left_results["q"]

    return right_qpos, left_qpos, right_results, left_results


def wrist_pose_from_mano_joint0(
    joint0_position: np.ndarray,
    joint0_wxyz: np.ndarray,
    link_to_site_quat_xyzw: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute robot wrist position and quat (xyzw) from MANO wrist (joint 0)."""
    pos = np.asarray(joint0_position, dtype=np.float64)
    q_mano = R.from_quat(
        np.asarray(joint0_wxyz, dtype=np.float64).reshape(4),
        scalar_first=True,
    )
    if link_to_site_quat_xyzw is not None:
        q_offset = R.from_quat(
            np.asarray(link_to_site_quat_xyzw, dtype=np.float64).reshape(4),
            scalar_first=False,
        )
        q_mano = q_mano * q_offset.inv()
    quat_xyzw = q_mano.as_quat(scalar_first=False)
    return pos, quat_xyzw


__all__ = [
    "DEFAULT_PARTITION_COLS",
    "populate_sharpa_dict_with_emr",
    "retarget_mano_sequence_to_sharpa",
    "run_frame_ik",
    "setup_dex3_kinematics",
    "setup_sharpa_kinematics",
    "wrist_pose_from_mano_joint0",
]
