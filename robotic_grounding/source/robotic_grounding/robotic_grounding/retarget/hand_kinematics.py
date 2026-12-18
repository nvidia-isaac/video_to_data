# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EMR / frax-powered hand kinematics for MANO -> Sharpa Wave and Dex3 retargeting.

Replaces the legacy Pink + Pinocchio per-frame IK solvers:

- :class:`SharpaHandKinematics` runs Beat-in-our-hearts/EMR
  (``DexterousTeleopRetargeter`` for per-frame ``compute()`` and
  ``InteractionMeshRetargeter`` for sequence-level object-aware
  ``compute_sequence()``) with pure-NumPy 67-frame Sharpa MJCF FK.
- :class:`Dex3HandKinematics` runs ``frax`` + ``ElastiQP`` differential IK
  (EMR's CPU float64 solver engine) with pure-NumPy 23-frame URDF FK.

Neither class imports ``pink`` or requires ``pinocchio`` to solve retargeting.
A lazy ``.robot`` property constructs a Pinocchio ``RobotWrapper`` only when
requested by visualizers (``vis_retargeted.py``, ``_offline_video.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from robotic_grounding.retarget.emr_backend import (
    EMRMode,
    ensure_emr_environment,
    get_emr_teleop_hand_retargeter,
    get_sharpa_mjcf_fk,
    get_urdf_fk,
    retarget_mano_sequence_to_sharpa,
)
from robotic_grounding.retarget.joint_limits import clamp_position_limits
from robotic_grounding.retarget.params import (
    DEX3_TO_MANO_MAPPING,
    MANO_JOINTS_ORDER,
    SHARPA_RELATIVE_FRAMES,
    SHARPA_TO_MANO_MAPPING,
    SHARPA_TO_MANO_ROTATION_OFFSET,
)


@dataclass
class _FallbackRobotStub:
    """Minimal robot metadata shim exposed when Pinocchio is not installed."""

    q0: np.ndarray


class HandKinematics:
    """Base class for EMR/frax hand kinematics."""

    def __init__(  # noqa: PLR0917
        self,
        side: Literal["right", "left"],
        robot_asset_path: str,
        source_model: Literal["mano"],
        use_relative_frames: bool = False,
        solver: str = "emr",
        max_iter: int = 200,
        frequency: float = 200.0,
        frame_tasks_converged_threshold: float = 1e-6,
    ) -> None:
        """Initialize shared hand kinematics metadata."""
        self.side = side
        self.robot_asset_path = robot_asset_path
        self.source_model = source_model
        self.use_relative_frames = use_relative_frames
        self.solver = solver
        self.max_iter = max_iter
        self.frequency = frequency
        self.dt = 1.0 / max(float(frequency), 1.0)
        self.frame_tasks_converged_threshold = frame_tasks_converged_threshold

        self.source_joint_order = self.get_source_joint_order()
        self.target_to_source = self.get_target_to_source_mapping()
        self.target_to_source_rel = self.get_target_to_source_rel()
        self.frame_tasks: dict[str, Any] = {
            name: None for name in self.target_to_source
        }
        self.robot_finger_joint_names: dict[int, str] = {}
        self.robot_frame_names: dict[int, str] = {}
        self._pin_robot: Any | None = None
        self._q0: np.ndarray = np.zeros(7, dtype=np.float64)
        self._q0[6] = 1.0  # xyzw identity quaternion

    @property
    def robot(self) -> Any:
        """Lazily load a Pinocchio ``RobotWrapper`` (used by visualizers only)."""
        if self._pin_robot is None:
            try:
                self._pin_robot = self.load_robot_model()
            except ImportError:
                return _FallbackRobotStub(q0=self._q0.copy())
        return self._pin_robot

    def load_robot_model(self) -> Any:
        """Load the Pinocchio robot model for visualization."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement this method."
        )

    def get_source_joint_order(self) -> list[str]:
        """Get the source joint order. ``source_model`` is MANO-only."""
        return MANO_JOINTS_ORDER

    def get_target_to_source_mapping(self) -> dict[str, tuple[str, float, float]]:
        """Get the source to target mapping."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement this method."
        )

    def get_target_to_source_rel(self) -> list[tuple[str, str, float, float]]:
        """Get the source to target relative mapping."""
        return []

    def get_base_source_joint(self) -> str:
        """Base source joint name for scaling."""
        return "wrist"

    def transform_source_position(self, position: np.ndarray) -> np.ndarray:
        """Transform source position to robot convention."""
        return position

    def transform_source_rotation(self, rotation: np.ndarray) -> np.ndarray:
        """Transform source rotation matrix to robot convention."""
        return rotation

    def get_frame_rotation_correction(self, frame_name: str) -> np.ndarray:
        """Get per-frame rotation correction (defaults to identity)."""
        return np.eye(3)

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

    def compute(
        self,
        source_joints: Any,
        source_joints_wxyz: Any,
        source_to_robot_scale: float = 1.0,
        qpos: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Compute single-frame hand kinematics."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement this method."
        )


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert a torch Tensor or array-like to a float64 NumPy array."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


class SharpaHandKinematics(HandKinematics):
    """EMR-backed Sharpa Wave hand kinematics (22 DoF + 6-DoF floating wrist)."""

    def __init__(  # noqa: PLR0917
        self,
        side: Literal["right", "left"],
        robot_asset_path: str,
        source_model: Literal["mano"] = "mano",
        use_relative_frames: bool = False,
        solver: str = "emr",
        max_iter: int = 200,
        frequency: float = 200.0,
        frame_tasks_converged_threshold: float = 1e-6,
    ) -> None:
        """Initialize Sharpa Wave kinematics with pure-NumPy 67-frame MJCF FK."""
        super().__init__(
            side=side,
            robot_asset_path=robot_asset_path,
            source_model=source_model,
            use_relative_frames=use_relative_frames,
            solver=solver,
            max_iter=max_iter,
            frequency=frequency,
            frame_tasks_converged_threshold=frame_tasks_converged_threshold,
        )
        self._fk = get_sharpa_mjcf_fk(side)
        self.robot_finger_joint_names = {
            i: name for i, name in enumerate(self._fk.joint_names)
        }
        self.robot_frame_names = {
            i: name for i, name in enumerate(self._fk.frame_names)
        }
        self._q0 = np.zeros(7 + len(self._fk.joint_names), dtype=np.float64)
        self._q0[6] = 1.0  # xyzw identity quaternion

        self._sharpa_rotation_corrections: dict[str, np.ndarray] = {}
        for frame_pattern, offset_wxyz in SHARPA_TO_MANO_ROTATION_OFFSET.items():
            frame_name = frame_pattern.replace(".*", self.side)
            self._sharpa_rotation_corrections[frame_name] = (
                R.from_quat(offset_wxyz, scalar_first=True).inv().as_matrix()
            )
        self._teleop_retargeter: Any | None = None
        self._step_idx: int = 0

    def load_robot_model(self) -> Any:
        """Load the Pinocchio MJCF model lazily (visualization only)."""
        import pinocchio as pin  # noqa: PLC0415

        return pin.RobotWrapper.BuildFromMJCF(
            filename=self.robot_asset_path,
            root_joint=pin.JointModelFreeFlyer(),
        )

    def get_target_to_source_mapping(self) -> dict[str, tuple[str, float, float]]:
        """Source-to-target mapping. ``source_model`` is MANO-only."""
        return {
            k.replace(".*", self.side): v for k, v in SHARPA_TO_MANO_MAPPING.items()
        }

    def get_target_to_source_rel(self) -> list[tuple[str, str, float, float]]:
        """Source-to-target relative mapping."""
        return [
            (
                entry[0].replace(".*", self.side),
                entry[1].replace(".*", self.side),
                entry[2],
                entry[3],
            )
            for entry in SHARPA_RELATIVE_FRAMES
        ]

    def get_frame_rotation_correction(self, frame_name: str) -> np.ndarray:
        """Apply SHARPA_TO_MANO_ROTATION_OFFSET for wrist frame alignment."""
        if frame_name in self._sharpa_rotation_corrections:
            return self._sharpa_rotation_corrections[frame_name]
        return np.eye(3)

    def reset_stream(self) -> None:
        """Reset streaming EMR state before starting a new sequence."""
        self._step_idx = 0
        if self._teleop_retargeter is not None:
            self._teleop_retargeter.reset()

    def _get_teleop(self) -> Any:
        if self._teleop_retargeter is None:
            self._teleop_retargeter = get_emr_teleop_hand_retargeter(bimanual=True)
            self._teleop_retargeter.reset()
        return self._teleop_retargeter

    def compute(
        self,
        source_joints: Any,
        source_joints_wxyz: Any,
        source_to_robot_scale: float = 1.0,
        qpos: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Solve one frame via EMR ``DexterousTeleopRetargeter`` (21 keypoints)."""
        from emr.tasks.teleop.types import HandTeleopFrame  # noqa: PLC0415

        _ = source_joints_wxyz, source_to_robot_scale
        kp = _to_numpy(source_joints).reshape(21, 3)
        retargeter = self._get_teleop()
        if qpos is None:
            self._step_idx = 0
            retargeter.reset()

        ts = self._step_idx * (1.0 / 30.0)
        self._step_idx += 1
        step = retargeter.step(
            HandTeleopFrame(side=self.side, keypoints=kp, timestamp=ts)
        )
        wrist_pos = np.asarray(step.wrist_pose.pos, dtype=np.float64)
        wrist_wxyz = np.asarray(step.wrist_pose.quat_wxyz, dtype=np.float64)
        joints = clamp_position_limits(
            np.asarray(step.joint_pos, dtype=np.float64)[None, :],
            self._fk.q_lower,
            self._fk.q_upper,
            1e-4,
        )[0]
        frame_pose = self._fk.forward(
            wrist_pos[None, :], wrist_wxyz[None, :], joints[None, :]
        )[0]
        task_errors = [
            float(
                np.linalg.norm(
                    frame_pose[self._fk.frame_index[fname], :3]
                    - kp[self.source_joint_order.index(mano_name)]
                )
            )
            for fname, (mano_name, _pc, _oc) in self.target_to_source.items()
        ]
        wrist_xyzw = wrist_wxyz[[1, 2, 3, 0]]
        q_pin = np.concatenate([wrist_pos, wrist_xyzw, joints], axis=0)
        return {
            "q": q_pin,
            "frame_pose": frame_pose,
            "frame_task_errors": task_errors,
            "num_optimization_iterations": 1,
        }

    @staticmethod
    def compute_sequence(
        right_mano_joints: np.ndarray,
        left_mano_joints: np.ndarray,
        *,
        fps: float = 30.0,
        object_mesh_paths: list[str] | None = None,
        object_body_names: list[str] | None = None,
        object_body_position: np.ndarray | None = None,
        object_body_wxyz: np.ndarray | None = None,
        vertex_scale: float = 1.0,
        emr_mode: EMRMode = "auto",
    ) -> dict[str, Any]:
        """Retarget an entire bimanual MANO sequence via EMR."""
        return retarget_mano_sequence_to_sharpa(
            right_mano_joints,
            left_mano_joints,
            fps=fps,
            object_mesh_paths=object_mesh_paths,
            object_body_names=object_body_names,
            object_body_position=object_body_position,
            object_body_wxyz=object_body_wxyz,
            vertex_scale=vertex_scale,
            emr_mode=emr_mode,
        )


class Dex3HandKinematics(HandKinematics):
    """frax + ElastiQP hand kinematics for MANO -> Unitree Dex3 (7 DoF) retargeting."""

    _R_MANO_PALM_RIGHT = np.array(
        [[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float64
    )
    _R_MANO_PALM_LEFT = np.array(
        [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64
    )

    def __init__(  # noqa: PLR0917
        self,
        side: Literal["right", "left"],
        robot_asset_path: str,
        package_dirs: Optional[list[str]] = None,
        source_model: Literal["mano"] = "mano",
        use_relative_frames: bool = False,
        solver: str = "frax",
        max_iter: int = 100,
        frequency: float = 100.0,
        frame_tasks_converged_threshold: float = 1e-6,
    ) -> None:
        """Initialize Dex3 hand kinematics backed by frax + ElastiQP."""
        self.package_dirs = package_dirs or []
        super().__init__(
            side=side,
            robot_asset_path=robot_asset_path,
            source_model=source_model,
            use_relative_frames=use_relative_frames,
            solver=solver,
            max_iter=max_iter,
            frequency=frequency,
            frame_tasks_converged_threshold=frame_tasks_converged_threshold,
        )
        self._fk = get_urdf_fk(self.robot_asset_path, floating_base=True)
        self.robot_finger_joint_names = {
            i: name for i, name in enumerate(self._fk.joint_names)
        }
        self.robot_frame_names = {
            i: name for i, name in enumerate(self._fk.frame_names)
        }
        self._q0 = np.zeros(7 + len(self._fk.joint_names), dtype=np.float64)
        self._q0[6] = 1.0  # xyzw identity quaternion

        self._frax_robot: Any | None = None
        self._frax_step_jit: Any | None = None
        self._frax_init_state: Any | None = None
        self._frax_joint_order: list[str] = []

    def load_robot_model(self) -> Any:
        """Load the Pinocchio URDF model lazily (visualization only)."""
        import pinocchio as pin  # noqa: PLC0415

        return pin.RobotWrapper.BuildFromURDF(
            filename=self.robot_asset_path,
            package_dirs=self.package_dirs,
            root_joint=pin.JointModelFreeFlyer(),
        )

    def get_target_to_source_mapping(self) -> dict[str, tuple[str, float, float]]:
        """Dex3 source-to-target mapping."""
        return {k.replace(".*", self.side): v for k, v in DEX3_TO_MANO_MAPPING.items()}

    def get_frame_rotation_correction(self, frame_name: str) -> np.ndarray:
        """Get rotation correction for palm frames to align with human hand."""
        if "palm" in frame_name:
            if self.side == "right":
                return self._R_MANO_PALM_RIGHT
            return self._R_MANO_PALM_LEFT
        return np.eye(3)

    def _ensure_frax_solver(self) -> None:
        if self._frax_step_jit is not None:
            return
        ensure_emr_environment("any")
        import frax  # noqa: PLC0415
        import frax.ik as fik  # noqa: PLC0415
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        robot = frax.Robot(
            str(self.robot_asset_path),
            floating_base="quaternion",
            joint_ordering=list(self._fk.joint_names),
        )
        root_jidx = robot.joint_name_to_index["yaw_joint"]

        joint_idxs: list[int] = []
        offsets: list[np.ndarray] = []
        w_pos: list[float] = []
        w_rot: list[float] = []
        for frame_name, (_src_name, pc, oc) in self.target_to_source.items():
            parent_joint, offset_tf = self._fk.parent_movable_joint_and_offset(frame_name)
            jidx = (
                root_jidx
                if parent_joint is None
                else robot.joint_name_to_index[parent_joint]
            )
            joint_idxs.append(jidx)
            offsets.append(offset_tf)
            w_pos.append(float(pc))
            w_rot.append(float(oc))

        task = fik.FrameTask(
            robot,
            joints=joint_idxs,
            gain_pos=1.0,
            gain_rot=1.0,
            weight_pos=np.asarray(w_pos, dtype=np.float64),
            weight_rot=np.asarray(w_rot, dtype=np.float64),
            offsets=np.stack(offsets, axis=0),
        )
        limits = fik.JointLimits(robot, gain=10.0)
        solver = fik.DiffIKSolver(
            robot,
            tasks=[task],
            constraints=[limits],
            regularization=1e-4,
            damping=1e-4,
        )
        dt = float(self.dt)

        @jax.jit
        def _solve_loop(
            q_init: jax.Array,
            frame_pos: jax.Array,
            frame_rmat: jax.Array,
            n_iters: int,
        ) -> jax.Array:
            ref = {"frame_pos": frame_pos, "frame_rmat": frame_rmat}
            state = solver.init(q_init)

            def _body(_i: int, st: Any) -> Any:
                st_next, _v, _info = solver.step(st, ref, dt)
                return st_next

            final_state = jax.lax.fori_loop(0, n_iters, _body, state)
            return final_state.q

        self._frax_robot = robot
        self._frax_step_jit = _solve_loop
        self._frax_joint_order = list(self._fk.joint_names)
        _ = jnp

    def compute(
        self,
        source_joints: Any,
        source_joints_wxyz: Any,
        source_to_robot_scale: float = 1.0,
        qpos: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Solve one Dex3 frame via frax + ElastiQP differential IK."""
        self._ensure_frax_solver()
        import jax.numpy as jnp  # noqa: PLC0415

        src_pos = _to_numpy(source_joints).reshape(-1, 3)
        src_wxyz = _to_numpy(source_joints_wxyz).reshape(-1, 4)
        base_idx = self.source_joint_order.index(self.get_base_source_joint())
        base_pos = self.transform_source_position(src_pos[base_idx])

        target_pos_list: list[np.ndarray] = []
        target_rot_list: list[np.ndarray] = []
        for frame_name, (src_name, _pc, _oc) in self.target_to_source.items():
            s_idx = self.source_joint_order.index(src_name)
            t_pos = self.transform_source_position(src_pos[s_idx])
            t_pos = base_pos + (t_pos - base_pos) * float(source_to_robot_scale)
            t_rot = R.from_quat(src_wxyz[s_idx], scalar_first=True).as_matrix()
            t_rot = self.transform_source_rotation(t_rot)
            t_rot = t_rot @ self.get_frame_rotation_correction(frame_name)
            target_pos_list.append(t_pos)
            target_rot_list.append(t_rot)

        # Convert Pinocchio qpos [xyz, xyzw, joints] -> frax q [xyz, wxyz, joints].
        q_start = self._q0.copy() if qpos is None else _to_numpy(qpos).copy()
        q_frax_init = np.concatenate(
            [q_start[:3], q_start[3:7][[3, 0, 1, 2]], q_start[7:]], axis=0
        )
        n_iters = min(int(self.max_iter), 60)
        q_frax_sol = np.asarray(
            self._frax_step_jit(
                jnp.asarray(q_frax_init, dtype=jnp.float64),
                jnp.asarray(np.stack(target_pos_list, axis=0), dtype=jnp.float64),
                jnp.asarray(np.stack(target_rot_list, axis=0), dtype=jnp.float64),
                n_iters,
            ),
            dtype=np.float64,
        )

        wrist_pos = q_frax_sol[:3]
        wrist_wxyz = q_frax_sol[3:7]
        wrist_wxyz = wrist_wxyz / max(float(np.linalg.norm(wrist_wxyz)), 1e-12)
        joints = clamp_position_limits(
            q_frax_sol[7:][None, :], self._fk.q_lower, self._fk.q_upper, 1e-4
        )[0]
        frame_pose = self._fk.forward_frames(
            joints[None, :], base_pos=wrist_pos[None, :], base_wxyz=wrist_wxyz[None, :]
        )[0]
        task_errors = [
            float(
                np.linalg.norm(frame_pose[self._fk.frame_index[fname], :3] - t_pos)
            )
            for fname, t_pos in zip(
                self.target_to_source.keys(), target_pos_list, strict=True
            )
        ]
        q_pin = np.concatenate([wrist_pos, wrist_wxyz[[1, 2, 3, 0]], joints], axis=0)
        return {
            "q": q_pin,
            "frame_pose": frame_pose,
            "frame_task_errors": task_errors,
            "num_optimization_iterations": n_iters,
        }
