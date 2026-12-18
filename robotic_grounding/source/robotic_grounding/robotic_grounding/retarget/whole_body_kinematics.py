# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EMR-backed whole-body kinematics for SOMA -> Unitree G1 retargeting.

Replaces the legacy Pink + Pinocchio per-frame IK solver (and its eigenpy
attribute-cache flake workarounds) with Beat-in-our-hearts/EMR's
``LocomotionRetargeter`` (frax CPU float64 DiffIK + ElastiQP + capsule
self-collision CBF + foot/body floor constraints + no-slip stance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from robotic_grounding.retarget.emr_backend import (
    get_urdf_fk,
    retarget_soma_sequence_to_g1,
)
from robotic_grounding.retarget.params import SOMA_JOINTS_ORDER
from robotic_grounding.retarget.robot_config import RobotRetargetConfig


@dataclass
class _FallbackModelStub:
    """Lightweight model metadata shim exposed when Pinocchio is not installed."""

    nq: int
    njoints: int
    names: list[str]
    idx_qs: list[int]
    nqs: list[int]
    lowerPositionLimit: np.ndarray  # noqa: N815
    upperPositionLimit: np.ndarray  # noqa: N815


@dataclass
class _FallbackRobotStub:
    """Lightweight robot wrapper shim exposed when Pinocchio is not installed."""

    q0: np.ndarray
    model: _FallbackModelStub


@dataclass
class _TargetTransform:
    """Mutable world transform holder matching Pink's ``transform_target_to_world``."""

    translation: np.ndarray
    rotation: np.ndarray


@dataclass
class _FrameTaskView:
    """Lightweight target holder exposed via ``WholeBodyKinematics.frame_tasks``."""

    frame_name: str
    position_cost: float
    orientation_cost: float
    transform_target_to_world: _TargetTransform


class WholeBodyKinematics:
    """Whole-body retargeting driven by EMR ``LocomotionRetargeter`` and :class:`RobotRetargetConfig`."""

    def __init__(
        self,
        config: RobotRetargetConfig,
        *,
        solver: str = "emr",
        max_iter: int = 200,
        frequency: float = 200.0,
        frame_tasks_converged_threshold: float = 1e-6,
        self_collision: bool = True,
        floor: bool = True,
        window_repair: bool = False,
        smooth_output: bool = False,
    ) -> None:
        """Initialize from a materialized :class:`RobotRetargetConfig`."""
        if config.source_model != "soma":
            raise ValueError(
                f"WholeBodyKinematics: source_model={config.source_model!r} "
                f"is not supported (only 'soma' is implemented). Update the "
                f"robot config before instantiating."
            )

        self._config = config
        self._R_source_to_robot = np.asarray(config.r_world, dtype=np.float64)
        self._frame_corrections = {
            frame_name: np.asarray(matrix, dtype=np.float64)
            for frame_name, matrix in config.r_per_link.items()
        }
        self._frame_translations = {
            frame_name: np.asarray(vec, dtype=np.float64)
            for frame_name, vec in config.t_per_link.items()
        }

        self.robot_asset_path = str(config.urdf_path)
        self.package_dirs = [str(p) for p in config.package_dirs]
        self.source_model = config.source_model
        self.solver = solver
        self.max_iter = max_iter
        self.frequency = frequency
        self.dt = 1.0 / max(float(frequency), 1.0)
        self.frame_tasks_converged_threshold = frame_tasks_converged_threshold
        self.self_collision = bool(self_collision)
        self.floor = bool(floor)
        self.window_repair = bool(window_repair)
        self.smooth_output = bool(smooth_output)

        self._fk = get_urdf_fk(self.robot_asset_path, floating_base=True)
        self._pin_robot: Any | None = None

        n_act = len(self._fk.joint_names)
        self._q0 = np.zeros(7 + n_act, dtype=np.float64)
        self._q0[6] = 1.0  # xyzw identity quaternion

        # Match Pinocchio's joint indexing: 0=universe, 1=root_joint (7 q), 2..=actuated (1 q each)
        names = ["universe", "root_joint", *self._fk.joint_names]
        idx_qs = [0, 0, *[7 + i for i in range(n_act)]]
        nqs = [0, 7, *([1] * n_act)]
        lower = np.concatenate([np.full(7, -np.inf), self._fk.q_lower])
        upper = np.concatenate([np.full(7, np.inf), self._fk.q_upper])
        self._fallback_robot = _FallbackRobotStub(
            q0=self._q0.copy(),
            model=_FallbackModelStub(
                nq=7 + n_act,
                njoints=len(names),
                names=names,
                idx_qs=idx_qs,
                nqs=nqs,
                lowerPositionLimit=lower,
                upperPositionLimit=upper,
            ),
        )

        self.robot_joint_names = {
            i: str(names[i]) for i in range(1, len(names))
        }
        self.robot_frame_names = {
            i: name for i, name in enumerate(self._fk.frame_names)
        }

        self.source_joint_order = self.get_source_joint_order()
        self.target_to_source = self.get_target_to_source_mapping()
        self.frame_tasks = self.setup_frame_tasks()

    @property
    def config(self) -> RobotRetargetConfig:
        """Return the underlying config bundle."""
        return self._config

    @property
    def robot(self) -> Any:
        """Return a Pinocchio ``RobotWrapper`` when installed, else a pure-NumPy metadata stub."""
        if self._pin_robot is None:
            try:
                self._pin_robot = self.load_robot_model()
            except ImportError:
                return self._fallback_robot
        return self._pin_robot

    def load_robot_model(self) -> Any:
        """Load the robot URDF with a free-flyer root joint (visualization only)."""
        import pinocchio as pin  # noqa: PLC0415

        return pin.RobotWrapper.BuildFromURDF(
            filename=self.robot_asset_path,
            package_dirs=self.package_dirs,
            root_joint=pin.JointModelFreeFlyer(),
        )

    def get_source_joint_order(self) -> list[str]:
        """Return the SOMA source joint order."""
        return SOMA_JOINTS_ORDER

    def get_target_to_source_mapping(self) -> dict[str, tuple[str, float, float]]:
        """Build the IK frame->source mapping from the config."""
        return {
            frame_name: (entry.soma_joint, entry.position_cost, entry.orientation_cost)
            for frame_name, entry in self._config.ik_map.items()
        }

    def get_base_source_joint(self) -> str:
        """Return the SOMA joint used as the scaling anchor."""
        return self._config.base_source_joint

    def transform_source_position(self, position: np.ndarray) -> np.ndarray:
        """Transform a SOMA-world position into robot world."""
        return np.asarray(position, dtype=np.float64) @ self._R_source_to_robot.T

    def transform_source_rotation(self, rotation: np.ndarray) -> np.ndarray:
        """Similarity transform for body-local source rotations."""
        R_src = self._R_source_to_robot
        return R_src @ rotation @ R_src.T

    def transform_world_rotation(self, rotation: np.ndarray) -> np.ndarray:
        """Transform a SOMA-world rotation into robot world."""
        return self._R_source_to_robot @ rotation

    def get_frame_rotation_correction(self, frame_name: str) -> np.ndarray:
        """Return the per-link right-multiply correction for *frame_name*."""
        correction = self._frame_corrections.get(frame_name)
        return np.eye(3) if correction is None else correction

    def get_frame_translation_offset(self, frame_name: str) -> np.ndarray:
        """Return the per-link translation offset for *frame_name*."""
        offset = self._frame_translations.get(frame_name)
        return np.zeros(3, dtype=np.float64) if offset is None else offset

    def setup_frame_tasks(self) -> dict[str, _FrameTaskView]:
        """Initialize lightweight frame target holders for error reporting & diagnostics."""
        return {
            frame_name: _FrameTaskView(
                frame_name=frame_name,
                position_cost=float(pc),
                orientation_cost=float(oc),
                transform_target_to_world=_TargetTransform(
                    translation=np.zeros(3, dtype=np.float64),
                    rotation=np.eye(3, dtype=np.float64),
                ),
            )
            for frame_name, (_src, pc, oc) in self.target_to_source.items()
        }

    def visualize(self, viser_server: Any, qpos: np.ndarray) -> None:
        """Visualize the robot in viser (requires Pinocchio)."""
        from robotic_grounding.retarget.pinocchio_viser_visualizer import (  # noqa: PLC0415
            ViserVisualizer,
        )

        if not hasattr(self, "robot_viser_model"):
            self.robot_viser_model = ViserVisualizer(
                viser_server=viser_server,
                model=self.robot.model,
                visual_model=self.robot.visual_model,
                collision_model=self.robot.collision_model,
            )
        self.robot_viser_model.display(qpos)

    def get_scale_anchor_position(self, source_joints: np.ndarray) -> np.ndarray:
        """Get the ground-anchored scaling origin for *source_joints*."""
        all_positions = self.transform_source_position(source_joints)
        lowest_idx = int(np.argmin(all_positions[:, 2]))
        anchor = all_positions[lowest_idx].copy()
        base_idx = self.source_joint_order.index(self.get_base_source_joint())
        anchor[:2] = all_positions[base_idx, :2]
        return anchor

    def set_frame_tasks_target(
        self,
        source_joints: np.ndarray,
        source_joints_wxyz: np.ndarray,
        source_to_robot_scale: float = 1.0,
    ) -> None:
        """Populate per-frame target transforms in ``self.frame_tasks``."""
        anchor_pos = self.get_scale_anchor_position(source_joints)
        for robot_frame_name, (source_joint_name, _pc, _oc) in self.target_to_source.items():
            s_idx = self.source_joint_order.index(source_joint_name)
            target_pos = self.transform_source_position(source_joints[s_idx])
            target_pos = anchor_pos + (target_pos - anchor_pos) * float(source_to_robot_scale)
            target_rot = R.from_quat(source_joints_wxyz[s_idx], scalar_first=True).as_matrix()
            target_rot = self.transform_world_rotation(target_rot)
            target_rot = target_rot @ self.get_frame_rotation_correction(robot_frame_name)
            t_offset = self.get_frame_translation_offset(robot_frame_name)
            if np.any(t_offset):
                target_pos = target_pos + target_rot @ t_offset
            self.frame_tasks[robot_frame_name].transform_target_to_world.translation = (
                target_pos.copy()
            )
            self.frame_tasks[robot_frame_name].transform_target_to_world.rotation = (
                target_rot.copy()
            )

    def align_foot_task_targets_to_ground(self, ground_z: float = 0.0) -> float:
        """Translate configured foot targets vertically so the lowest sole lies on *ground_z*."""
        foot_tasks = []
        for frame_name in self._config.foot_frames:
            task = self.frame_tasks.get(frame_name)
            if task is None:
                raise ValueError(
                    f"Configured foot frame {frame_name!r} has no IK frame task."
                )
            foot_tasks.append(task)
        if not foot_tasks:
            return 0.0
        lowest_target_sole_z = min(
            float(task.transform_target_to_world.translation[2])
            - float(self._config.ankle_roll_offset)
            for task in foot_tasks
        )
        offset_z = float(ground_z) - lowest_target_sole_z
        for task in foot_tasks:
            task.transform_target_to_world.translation[2] += offset_z
        return offset_z

    def compute_sequence(
        self,
        source_joints: Any,
        source_joints_wxyz: Any,
        *,
        fps: float = 30.0,
        source_to_robot_scale: float = 1.0,
        foot_target_ground_z: float | None = 0.0,
        soma_t_pose_orient: np.ndarray | None = None,
        soma_rest_positions: np.ndarray | None = None,
        soma_rest_ground: float = 0.0,
    ) -> dict[str, Any]:
        """Retarget an entire SOMA sequence via EMR ``LocomotionRetargeter``.

        Returns:
            Dict containing ``q`` ``(T, 7 + n_act)``, ``frame_pose`` ``(T, F, 7)``,
            ``frame_task_errors`` ``(T, K)``, ``num_optimization_iterations`` ``(T,)``,
            ``foot_target_grounding_offset_z`` ``(T,)``, and EMR ``timing``.
        """
        if hasattr(source_joints, "detach"):
            source_joints = source_joints.detach().cpu().numpy()
        if hasattr(source_joints_wxyz, "detach"):
            source_joints_wxyz = source_joints_wxyz.detach().cpu().numpy()
        pos_seq = np.asarray(source_joints, dtype=np.float64)
        wxyz_seq = np.asarray(source_joints_wxyz, dtype=np.float64)
        T = pos_seq.shape[0]

        emr_out = retarget_soma_sequence_to_g1(
            pos_seq,
            wxyz_seq,
            r_world=self._R_source_to_robot,
            fps=fps,
            source_to_robot_scale=source_to_robot_scale,
            soma_t_pose_orient=soma_t_pose_orient,
            soma_rest_positions=soma_rest_positions,
            soma_rest_ground=soma_rest_ground,
            r_per_bone=self._config.r_per_bone if soma_t_pose_orient is None else None,
            self_collision=self.self_collision,
            floor=self.floor,
            window_repair=self.window_repair,
            smooth_output=self.smooth_output,
            urdf_path=self.robot_asset_path,
        )

        q_seq = emr_out["q"]
        frame_pose_seq = emr_out["frame_pose"]

        frame_task_errors = np.zeros((T, len(self.frame_tasks)), dtype=np.float64)
        ground_offsets = np.zeros(T, dtype=np.float64)
        task_names = list(self.frame_tasks.keys())
        task_frame_ids = [self._fk.frame_index[n] for n in task_names]

        for t in range(T):
            self.set_frame_tasks_target(
                pos_seq[t], wxyz_seq[t], source_to_robot_scale=source_to_robot_scale
            )
            if foot_target_ground_z is not None:
                ground_offsets[t] = self.align_foot_task_targets_to_ground(
                    foot_target_ground_z
                )
            for k, (fname, fid) in enumerate(zip(task_names, task_frame_ids, strict=True)):
                target_p = self.frame_tasks[fname].transform_target_to_world.translation
                frame_task_errors[t, k] = float(
                    np.linalg.norm(frame_pose_seq[t, fid, :3] - target_p)
                )

        return {
            "q": q_seq,
            "frame_pose": frame_pose_seq,
            "frame_task_errors": frame_task_errors,
            "num_optimization_iterations": np.ones(T, dtype=np.int32),
            "foot_target_grounding_offset_z": ground_offsets,
            "timing": emr_out["timing"],
        }

    def compute(
        self,
        source_joints: Any,
        source_joints_wxyz: Any,
        source_to_robot_scale: float = 1.0,
        qpos: Optional[np.ndarray] = None,
        foot_target_ground_z: float | None = None,
    ) -> dict[str, Any]:
        """Compute single-frame whole-body retargeting via EMR."""
        _ = qpos
        if hasattr(source_joints, "detach"):
            source_joints = source_joints.detach().cpu().numpy()
        if hasattr(source_joints_wxyz, "detach"):
            source_joints_wxyz = source_joints_wxyz.detach().cpu().numpy()
        seq = self.compute_sequence(
            np.asarray(source_joints, dtype=np.float64)[None, :, :],
            np.asarray(source_joints_wxyz, dtype=np.float64)[None, :, :],
            fps=30.0,
            source_to_robot_scale=source_to_robot_scale,
            foot_target_ground_z=foot_target_ground_z,
        )
        return {
            "q": seq["q"][0].copy(),
            "frame_pose": seq["frame_pose"][0].copy(),
            "frame_task_errors": seq["frame_task_errors"][0].tolist(),
            "num_optimization_iterations": int(seq["num_optimization_iterations"][0]),
            "foot_target_grounding_offset_z": float(
                seq["foot_target_grounding_offset_z"][0]
            ),
        }
