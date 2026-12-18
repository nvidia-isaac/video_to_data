# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-base inverse kinematics for named Dexmate-Sharpa frame targets via EMR/frax.

Replaces the legacy Pink + Pinocchio fixed-base IK solver with EMR's underlying
``frax.ik.DiffIKSolver`` (CPU float64 JAX + ElastiQP + CBF collision barriers +
joint limits) and pure-NumPy ``URDFFK``, plus a fast ``solve_arms_for_wrists``
entry point for EMR hand-first dual-arm retargeting.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from robotic_grounding.retarget import ASSETS_DIR
from robotic_grounding.retarget.emr_backend import (
    ensure_emr_environment,
    get_urdf_fk,
)
from robotic_grounding.retarget.joint_limits import clamp_position_limits
from scipy.spatial.transform import Rotation as R

VEGA_SHARPA_URDF = ASSETS_DIR / "urdfs" / "vega_sharpa" / "vega_sharpa_reduced.urdf"
IK_JOINT_LIMIT_MARGIN_RAD = 1e-6


@dataclass(frozen=True)
class FrameTarget:
    """A Cartesian frame target expressed as position and wxyz orientation."""

    position: np.ndarray
    wxyz: np.ndarray

    def __post_init__(self) -> None:
        """Copy, validate, and normalize the target pose values."""
        position = np.asarray(self.position, dtype=np.float64).copy()
        wxyz = np.asarray(self.wxyz, dtype=np.float64).copy()

        if position.shape != (3,):
            raise ValueError(f"position must have shape (3,), got {position.shape}")
        if not np.all(np.isfinite(position)):
            raise ValueError("position must be finite")
        if wxyz.shape != (4,):
            raise ValueError(f"wxyz must have shape (4,), got {wxyz.shape}")
        if not np.all(np.isfinite(wxyz)):
            raise ValueError("wxyz must be finite")

        quaternion_scale = np.max(np.abs(wxyz))
        if quaternion_scale == 0.0:
            raise ValueError("wxyz norm must be positive")
        scaled_wxyz = wxyz / quaternion_scale
        scaled_norm = np.linalg.norm(scaled_wxyz)
        if quaternion_scale <= np.finfo(np.float64).eps / scaled_norm:
            raise ValueError("wxyz norm must be positive")

        normalized_wxyz = scaled_wxyz / scaled_norm
        position.setflags(write=False)
        normalized_wxyz.setflags(write=False)

        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", normalized_wxyz)


@dataclass(frozen=True)
class FrameTaskSpec:
    """Costs used to construct a Cartesian frame task."""

    position_cost: float
    orientation_cost: float


HAND_TASK_SUFFIX_SPECS = (
    ("hand_C_MC", FrameTaskSpec(0.2, 0.2)),
    ("thumb_MCP_VL", FrameTaskSpec(0.1, 0.0)),
    ("thumb_fingertip", FrameTaskSpec(1.0, 0.05)),
    ("index_MP", FrameTaskSpec(0.1, 0.0)),
    ("index_fingertip", FrameTaskSpec(1.0, 0.1)),
    ("middle_MP", FrameTaskSpec(0.1, 0.0)),
    ("middle_fingertip", FrameTaskSpec(1.0, 0.1)),
    ("ring_MP", FrameTaskSpec(0.1, 0.0)),
    ("ring_fingertip", FrameTaskSpec(1.0, 0.1)),
    ("pinky_MP", FrameTaskSpec(0.1, 0.0)),
    ("pinky_fingertip", FrameTaskSpec(0.5, 0.1)),
)
DEFAULT_FRAME_TASK_SPECS = {
    f"{side}_{suffix}": spec
    for side in ("left", "right")
    for suffix, spec in HAND_TASK_SUFFIX_SPECS
}
HAND_FRAMES_BY_WRIST = {
    f"{side}_hand_C_MC": tuple(
        f"{side}_{suffix}" for suffix, _spec in HAND_TASK_SUFFIX_SPECS
    )
    for side in ("left", "right")
}
DEFAULT_REFERENCE_Q = {
    "L_arm_j1": np.pi / 2.0,
    "L_arm_j2": np.pi / 6.0,
    "L_arm_j4": -np.pi / 2.0,
    "R_arm_j1": -np.pi / 2.0,
    "R_arm_j2": -np.pi / 6.0,
    "R_arm_j4": -np.pi / 2.0,
}


@dataclass(frozen=True)
class IKResult:
    """Result of an inverse-kinematics solve and its per-frame errors."""

    q: np.ndarray
    converged: bool
    iterations: int
    frame_errors: dict[str, np.ndarray]


def _validated_runtime_float(value: Any, name: str, *, allow_zero: bool) -> float:
    """Validate and normalize one finite real-valued runtime control."""
    requirement = "finite and nonnegative" if allow_zero else "finite and positive"
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be {requirement}, got {value!r}")
    normalized = float(value)
    if not np.isfinite(normalized) or (
        normalized < 0.0 if allow_zero else normalized <= 0.0
    ):
        raise ValueError(f"{name} must be {requirement}, got {value!r}")
    return normalized


def _validated_max_iters(value: Any) -> int:
    """Validate and normalize the positive integer iteration budget."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value <= 0
    ):
        raise ValueError(f"max_iters must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class CollisionBarrierSpec:
    """Configuration for one frame-origin spherical collision barrier."""

    frames: tuple[str, str]
    d_min: float
    gain: float = 1.0
    safe_displacement_gain: float = 0.0

    def __post_init__(self) -> None:
        """Validate the frame pair and normalize the barrier controls."""
        if not isinstance(self.frames, tuple):
            raise ValueError("frames must be a tuple")
        if len(self.frames) != 2:
            raise ValueError("frames must contain exactly two names")
        if any(not isinstance(frame, str) or not frame for frame in self.frames):
            raise ValueError("frames must be nonempty strings")
        if self.frames[0] == self.frames[1]:
            raise ValueError("frames must be distinct")

        object.__setattr__(
            self,
            "d_min",
            _validated_runtime_float(self.d_min, "d_min", allow_zero=False),
        )
        object.__setattr__(
            self,
            "gain",
            _validated_runtime_float(self.gain, "gain", allow_zero=False),
        )
        object.__setattr__(
            self,
            "safe_displacement_gain",
            _validated_runtime_float(
                self.safe_displacement_gain,
                "safe_displacement_gain",
                allow_zero=True,
            ),
        )


DEFAULT_ARM_TORSO_COLLISION_SPECS = tuple(
    CollisionBarrierSpec(
        frames=("torso_l3", f"{side}_arm_l{link_index}"),
        d_min=0.3,
    )
    for side in ("L", "R")
    for link_index in range(2, 8)
)


def _target_to_matrix(target: FrameTarget) -> np.ndarray:
    """Convert a frame target to a homogeneous transform."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = R.from_quat(target.wxyz, scalar_first=True).as_matrix()
    transform[:3, 3] = target.position
    return transform


def _target_from_matrix(transform: np.ndarray) -> FrameTarget:
    """Convert a homogeneous transform to a frame target."""
    return FrameTarget(
        position=transform[:3, 3],
        wxyz=R.from_matrix(transform[:3, :3]).as_quat(scalar_first=True),
    )


def build_neutral_hand_targets(
    reference_targets: Mapping[str, FrameTarget],
    desired_wrist_targets: Mapping[str, FrameTarget],
    wrist_to_hand_frames: Mapping[str, Sequence[str]],
) -> dict[str, FrameTarget]:
    """Rigidly carry reference hand frames with desired wrist poses."""
    expected = set(wrist_to_hand_frames)
    provided = set(desired_wrist_targets)
    if provided != expected:
        raise ValueError(
            f"wrist targets mismatch: missing={sorted(expected - provided)}, "
            f"extra={sorted(provided - expected)}"
        )

    result: dict[str, FrameTarget] = {}
    for wrist_name, frame_names in wrist_to_hand_frames.items():
        if wrist_name not in reference_targets:
            raise ValueError(f"reference targets missing wrist frame {wrist_name!r}")
        reference_wrist = _target_to_matrix(reference_targets[wrist_name])
        desired_wrist = _target_to_matrix(desired_wrist_targets[wrist_name])
        reference_to_desired = desired_wrist @ np.linalg.inv(reference_wrist)
        for frame_name in frame_names:
            if frame_name not in reference_targets:
                raise ValueError(f"reference targets missing hand frame {frame_name!r}")
            result[frame_name] = _target_from_matrix(
                reference_to_desired @ _target_to_matrix(reference_targets[frame_name])
            )
    return result


@dataclass
class _StubFrame:
    """Minimal frame name entry for Pinocchio-free metadata compatibility."""

    name: str


@dataclass
class _FallbackFixedModelStub:
    """Lightweight model metadata shim when Pinocchio is not installed."""

    nq: int
    nv: int
    names: list[str]
    idx_qs: list[int]
    nqs: list[int]
    lowerPositionLimit: np.ndarray  # noqa: N815
    upperPositionLimit: np.ndarray  # noqa: N815
    frames: list[_StubFrame]

    def getJointId(self, name: str) -> int:  # noqa: N802
        """Return 1-based joint index matching Pinocchio's ``names``."""
        return self.names.index(name)


@dataclass
class _FallbackFixedRobotStub:
    """Lightweight fixed-base robot wrapper shim when Pinocchio is not installed."""

    q0: np.ndarray
    model: _FallbackFixedModelStub


class DexmateSharpaIK:
    """Source-agnostic fixed-base IK for named Dexmate-Sharpa frames using EMR/frax."""

    def __init__(
        self,
        urdf_path: Path = VEGA_SHARPA_URDF,
        frame_task_specs: Mapping[str, FrameTaskSpec] | None = None,
        *,
        collision_barrier_specs: Sequence[CollisionBarrierSpec] | None = None,
        posture_cost: float = 1e-2,
        lm_damping: float = 1e-3,
        position_tolerance: float = 5e-4,
        orientation_tolerance: float = 2e-3,
        dt: float = 1e-2,
        max_iters: int = 100,
        solver: str = "elastiqp",
    ) -> None:
        """Build the fixed-base EMR/frax model, natural posture, and DiffIK solvers."""
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"Dexmate-Sharpa URDF not found: {self.urdf_path}")
        self.position_tolerance = _validated_runtime_float(
            position_tolerance, "position_tolerance", allow_zero=True
        )
        self.orientation_tolerance = _validated_runtime_float(
            orientation_tolerance, "orientation_tolerance", allow_zero=True
        )
        self.dt = _validated_runtime_float(dt, "dt", allow_zero=False)
        self.max_iters = _validated_max_iters(max_iters)
        self.solver = solver
        self._posture_cost = float(posture_cost)
        self._lm_damping = float(lm_damping)
        self._frame_task_specs = dict(
            DEFAULT_FRAME_TASK_SPECS if frame_task_specs is None else frame_task_specs
        )

        self._fk = get_urdf_fk(self.urdf_path, floating_base=False)
        self._robot_joint_names = tuple(self._fk.joint_names)
        self._nq = len(self._robot_joint_names)
        self._q_lower = self._fk.q_lower.copy()
        self._q_upper = self._fk.q_upper.copy()
        self._pin_robot: Any | None = None

        model_frames = set(self._fk.frame_names)
        missing_frames = sorted(set(self._frame_task_specs) - model_frames)
        if missing_frames:
            raise ValueError(f"IK task frames not found in URDF: {missing_frames}")

        selected_collision_specs = tuple(
            DEFAULT_ARM_TORSO_COLLISION_SPECS
            if collision_barrier_specs is None
            else collision_barrier_specs
        )
        if any(
            not isinstance(spec, CollisionBarrierSpec)
            for spec in selected_collision_specs
        ):
            raise ValueError(
                "collision_barrier_specs must contain CollisionBarrierSpec values"
            )
        missing_collision_frames = sorted(
            {
                frame
                for spec in selected_collision_specs
                for frame in spec.frames
                if frame not in model_frames
            }
        )
        if missing_collision_frames:
            raise ValueError(
                "Collision barrier frames not found in URDF: "
                f"{missing_collision_frames}"
            )
        seen_collision_pairs: set[frozenset[str]] = set()
        for spec in selected_collision_specs:
            pair_key = frozenset(spec.frames)
            if pair_key in seen_collision_pairs:
                raise ValueError(f"Duplicate collision barrier pair: {spec.frames}")
            seen_collision_pairs.add(pair_key)
        self._collision_barrier_specs = selected_collision_specs

        self._q_reference = np.zeros(self._nq, dtype=np.float64)
        missing_joints = sorted(set(DEFAULT_REFERENCE_Q) - set(self._robot_joint_names))
        if missing_joints:
            raise ValueError(f"Reference joints not found in URDF: {missing_joints}")
        for joint_name, value in DEFAULT_REFERENCE_Q.items():
            self._q_reference[self._fk.joint_index[joint_name]] = value

        # Pinocchio-free metadata fallback stub.
        names = ["universe", *self._robot_joint_names]
        idx_qs = [0, *range(self._nq)]
        nqs = [0, *([1] * self._nq)]
        self._fallback_robot = _FallbackFixedRobotStub(
            q0=np.zeros(self._nq, dtype=np.float64),
            model=_FallbackFixedModelStub(
                nq=self._nq,
                nv=self._nq,
                names=names,
                idx_qs=idx_qs,
                nqs=nqs,
                lowerPositionLimit=self._q_lower.copy(),
                upperPositionLimit=self._q_upper.copy(),
                frames=[_StubFrame(name=n) for n in self._fk.frame_names],
            ),
        )

        # Lazily constructed frax solvers (built on first solve call so FK-only
        # placement/inspection incurs zero JAX compile overhead).
        self._frax_robot: Any | None = None
        self._full_solver_step: Any | None = None
        self._full_solver_init: Any | None = None
        self._arm_solver_step: Any | None = None
        self._arm_solver_init: Any | None = None
        self._arm_wrist_names: tuple[str, ...] = ("left_hand_C_MC", "right_hand_C_MC")

    @property
    def robot(self) -> Any:
        """Return a Pinocchio ``RobotWrapper`` when installed, else a metadata stub."""
        if self._pin_robot is None:
            try:
                import pinocchio as pin  # noqa: PLC0415

                self._pin_robot = pin.RobotWrapper.BuildFromURDF(
                    str(self.urdf_path),
                    package_dirs=[str(self.urdf_path.parent)],
                    root_joint=None,
                )
            except ImportError:
                return self._fallback_robot
        return self._pin_robot

    @property
    def q_reference(self) -> np.ndarray:
        """Return a defensive copy of the natural reference configuration."""
        return self._q_reference.copy()

    @property
    def robot_joint_names(self) -> tuple[str, ...]:
        """Return movable joint names in q order."""
        return self._robot_joint_names

    @property
    def task_frame_names(self) -> tuple[str, ...]:
        """Return configured frame-task names in deterministic solve order."""
        return tuple(self._frame_task_specs)

    @property
    def collision_barrier_specs(self) -> tuple[CollisionBarrierSpec, ...]:
        """Return the immutable collision-barrier configuration."""
        return self._collision_barrier_specs

    def _validate_q(self, q: np.ndarray, name: str) -> np.ndarray:
        value = np.asarray(q, dtype=np.float64).copy()
        expected = (self._nq,)
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
        return value

    def _clamp_q_to_limits(self, q: np.ndarray) -> np.ndarray:
        """Project one solver configuration strictly inside the URDF limits."""
        return clamp_position_limits(
            q,
            self._q_lower,
            self._q_upper,
            IK_JOINT_LIMIT_MARGIN_RAD,
        )

    def _ensure_frax_robot(self) -> Any:
        if self._frax_robot is not None:
            return self._frax_robot
        ensure_emr_environment("any")
        import frax  # noqa: PLC0415

        self._frax_robot = frax.Robot(
            str(self.urdf_path),
            floating_base=None,
            joint_ordering=list(self._robot_joint_names),
        )
        return self._frax_robot

    def _build_collision_constraints(self, frax_robot: Any) -> list[Any]:
        if not self._collision_barrier_specs:
            return []
        import frax.ik as fik  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        # Group specs by (gain,) or use per-row distance threshold with uniform gain.
        pair_meta: list[tuple[int, np.ndarray, int, np.ndarray, float]] = []
        gains: list[float] = []
        for spec in self._collision_barrier_specs:
            pj0, off0 = self._fk.parent_movable_joint_and_offset(spec.frames[0])
            pj1, off1 = self._fk.parent_movable_joint_and_offset(spec.frames[1])
            j0 = -1 if pj0 is None else int(frax_robot.joint_name_to_index[pj0])
            j1 = -1 if pj1 is None else int(frax_robot.joint_name_to_index[pj1])
            pair_meta.append(
                (j0, off0[:3, 3].copy(), j1, off1[:3, 3].copy(), float(spec.d_min))
            )
            gains.append(float(spec.gain))

        d_min_sq = jnp.asarray([m[4] ** 2 for m in pair_meta], dtype=jnp.float64)
        mean_gain = float(np.mean(gains))

        def _h_fn(q: Any, _ref: Any) -> Any:
            X = frax_robot.joint_to_world_transforms(q)
            hs = []
            for j0, p0_loc, j1, p1_loc, _d in pair_meta:
                p0 = (
                    jnp.asarray(p0_loc, dtype=jnp.float64)
                    if j0 < 0
                    else X[j0, :3, :3] @ jnp.asarray(p0_loc, dtype=jnp.float64) + X[j0, :3, 3]
                )
                p1 = (
                    jnp.asarray(p1_loc, dtype=jnp.float64)
                    if j1 < 0
                    else X[j1, :3, :3] @ jnp.asarray(p1_loc, dtype=jnp.float64) + X[j1, :3, 3]
                )
                hs.append(jnp.sum((p0 - p1) ** 2))
            return jnp.stack(hs) - d_min_sq

        return [
            fik.BarrierConstraint(
                frax_robot,
                h_fn=_h_fn,
                num_rows=len(pair_meta),
                gain=mean_gain,
            )
        ]

    def _build_frame_task(
        self, frax_robot: Any, frame_names: Sequence[str], specs: Mapping[str, FrameTaskSpec]
    ) -> Any:
        import frax.ik as fik  # noqa: PLC0415

        joint_idxs: list[int] = []
        offsets: list[np.ndarray] = []
        w_pos: list[float] = []
        w_rot: list[float] = []
        for name in frame_names:
            pj, off = self._fk.parent_movable_joint_and_offset(name)
            if pj is None:
                raise ValueError(f"Task frame {name!r} has no movable ancestor joint.")
            joint_idxs.append(int(frax_robot.joint_name_to_index[pj]))
            offsets.append(off)
            spec = specs[name]
            w_pos.append(float(spec.position_cost))
            w_rot.append(float(spec.orientation_cost))

        return fik.FrameTask(
            frax_robot,
            joints=np.asarray(joint_idxs, dtype=np.int32),
            gain_pos=1.0 / self.dt,
            gain_rot=1.0 / self.dt,
            weight_pos=np.asarray(w_pos, dtype=np.float64),
            weight_rot=np.asarray(w_rot, dtype=np.float64),
            pos_key="frame_pos",
            rot_key="frame_rmat",
            offsets=np.stack(offsets, axis=0),
        )

    def _ensure_full_solver(self) -> tuple[Any, Any]:
        if self._full_solver_step is not None and self._full_solver_init is not None:
            return self._full_solver_init, self._full_solver_step

        import frax.ik as fik  # noqa: PLC0415
        import jax  # noqa: PLC0415

        frax_robot = self._ensure_frax_robot()
        frame_task = self._build_frame_task(
            frax_robot, self.task_frame_names, self._frame_task_specs
        )
        posture_task = fik.JointTask(
            frax_robot,
            idxs=np.arange(self._nq, dtype=np.int32),
            ref_key="q_ref",
            gain=1.0 / self.dt,
            weight=np.full(self._nq, self._posture_cost, dtype=np.float64),
        )
        constraints: list[Any] = [
            fik.JointLimits(
                frax_robot,
                q_min=self._q_lower,
                q_max=self._q_upper,
                v_min=None,
                v_max=None,
                gain=1.0 / self.dt,
            ),
            *self._build_collision_constraints(frax_robot),
        ]
        solver = fik.DiffIKSolver(
            frax_robot,
            tasks=[frame_task, posture_task],
            constraints=constraints,
            regularization=max(self._lm_damping, 1e-6),
            damping=max(self._lm_damping, 1e-6),
        )
        dt = float(self.dt)

        @jax.jit
        def _step(state: Any, ref: Any) -> Any:
            return solver.step(state, ref, dt)

        self._full_solver_init = solver.init
        self._full_solver_step = _step
        return self._full_solver_init, self._full_solver_step

    def _ensure_arm_solver(self) -> tuple[Any, Any]:
        if self._arm_solver_step is not None and self._arm_solver_init is not None:
            return self._arm_solver_init, self._arm_solver_step

        import frax.ik as fik  # noqa: PLC0415
        import jax  # noqa: PLC0415

        frax_robot = self._ensure_frax_robot()
        wrist_specs = {
            name: FrameTaskSpec(position_cost=2.0, orientation_cost=1.0)
            for name in self._arm_wrist_names
        }
        wrist_task = self._build_frame_task(
            frax_robot, self._arm_wrist_names, wrist_specs
        )
        # Pin finger joints strongly to EMR's collision-free solution while lightly
        # regularizing arm joints toward the natural posture.
        joint_weights = np.array(
            [
                self._posture_cost if "_arm_j" in name else 1e3
                for name in self._robot_joint_names
            ],
            dtype=np.float64,
        )
        posture_task = fik.JointTask(
            frax_robot,
            idxs=np.arange(self._nq, dtype=np.int32),
            ref_key="q_ref",
            gain=1.0 / self.dt,
            weight=joint_weights,
        )
        constraints: list[Any] = [
            fik.JointLimits(
                frax_robot,
                q_min=self._q_lower,
                q_max=self._q_upper,
                v_min=None,
                v_max=None,
                gain=1.0 / self.dt,
            ),
            *self._build_collision_constraints(frax_robot),
        ]
        solver = fik.DiffIKSolver(
            frax_robot,
            tasks=[wrist_task, posture_task],
            constraints=constraints,
            regularization=max(self._lm_damping, 1e-6),
            damping=max(self._lm_damping, 1e-6),
        )
        dt = float(self.dt)

        @jax.jit
        def _step(state: Any, ref: Any) -> Any:
            return solver.step(state, ref, dt)

        self._arm_solver_init = solver.init
        self._arm_solver_step = _step
        return self._arm_solver_init, self._arm_solver_step

    def fk(
        self, q: np.ndarray, frame_names: Iterable[str] | None = None
    ) -> dict[str, FrameTarget]:
        """Compute normalized world targets for selected robot frames."""
        value = self._validate_q(q, "q")
        names = self.task_frame_names if frame_names is None else tuple(frame_names)
        known = set(self._fk.frame_names)
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(f"FK frames not found in URDF: {unknown}")
        fd = self._fk.forward_dict(value)
        return {
            name: FrameTarget(
                fd[name][0][0],
                R.from_matrix(fd[name][1][0]).as_quat(scalar_first=True),
            )
            for name in names
        }

    def _validated_targets(
        self, frame_targets: Mapping[str, FrameTarget]
    ) -> dict[str, FrameTarget]:
        """Validate and copy a complete configured-frame target mapping."""
        expected = set(self.task_frame_names)
        provided = set(frame_targets)
        missing = sorted(expected - provided)
        extra = sorted(provided - expected)
        if missing or extra:
            raise ValueError(
                f"frame targets mismatch: missing={missing}, extra={extra}"
            )
        return {
            name: FrameTarget(
                frame_targets[name].position,
                frame_targets[name].wxyz,
            )
            for name in self.task_frame_names
        }

    def compute_frame_errors(
        self, q: np.ndarray, targets: Mapping[str, FrameTarget]
    ) -> dict[str, np.ndarray]:
        """Compute 6D ``[pos_err, rotvec_err]`` errors for each target frame at *q*."""
        fd = self._fk.forward_dict(q)
        errors: dict[str, np.ndarray] = {}
        for name, target in targets.items():
            pos_cur, rot_cur = fd[name][0][0], fd[name][1][0]
            rot_tgt = R.from_quat(target.wxyz, scalar_first=True).as_matrix()
            pos_err = target.position - pos_cur
            rot_err = R.from_matrix(rot_cur.T @ rot_tgt).as_rotvec()
            err = np.concatenate([pos_err, rot_err]).astype(np.float64)
            if not np.all(np.isfinite(err)):
                raise FloatingPointError(f"frame error must be finite for {name!r}")
            errors[name] = err
        return errors

    def _collision_barriers_satisfied(self, q: np.ndarray) -> bool:
        if not self._collision_barrier_specs:
            return True
        fd = self._fk.forward_dict(q)
        for spec in self._collision_barrier_specs:
            p0 = fd[spec.frames[0]][0][0]
            p1 = fd[spec.frames[1]][0][0]
            if float(np.linalg.norm(p0 - p1)) < spec.d_min - 1e-4:
                return False
        return True

    def _converged(
        self,
        q: np.ndarray,
        errors: Mapping[str, np.ndarray],
        specs: Mapping[str, FrameTaskSpec] | None = None,
    ) -> bool:
        """Check active task components and all collision barriers."""
        active_specs = self._frame_task_specs if specs is None else specs
        for name, error in errors.items():
            if not np.all(np.isfinite(error)):
                return False
            spec = active_specs[name]
            if (
                spec.position_cost > 0.0
                and np.linalg.norm(error[:3]) > self.position_tolerance
            ):
                return False
            if (
                spec.orientation_cost > 0.0
                and np.linalg.norm(error[3:]) > self.orientation_tolerance
            ):
                return False
        return self._collision_barriers_satisfied(q)

    def solve(
        self,
        frame_targets: Mapping[str, FrameTarget],
        q_init: np.ndarray | None = None,
    ) -> IKResult:
        """Solve all configured robot frame targets from one warm start via EMR/frax."""
        import jax.numpy as jnp  # noqa: PLC0415

        targets = self._validated_targets(frame_targets)
        initial_q = (
            self._q_reference.copy()
            if q_init is None
            else self._validate_q(q_init, "q_init")
        )
        initial_q = self._clamp_q_to_limits(initial_q)

        init_fn, step_fn = self._ensure_full_solver()
        frame_pos = jnp.asarray(
            np.stack([targets[n].position for n in self.task_frame_names], axis=0),
            dtype=jnp.float64,
        )
        frame_rmat = jnp.asarray(
            np.stack(
                [
                    R.from_quat(targets[n].wxyz, scalar_first=True).as_matrix()
                    for n in self.task_frame_names
                ],
                axis=0,
            ),
            dtype=jnp.float64,
        )
        ref = {
            "frame_pos": frame_pos,
            "frame_rmat": frame_rmat,
            "q_ref": jnp.asarray(self._q_reference, dtype=jnp.float64),
        }

        state = init_fn(jnp.asarray(initial_q, dtype=jnp.float64))
        q_cur = initial_q.copy()
        errors: dict[str, np.ndarray] = {}
        converged = False
        iterations = 0
        for _ in range(self.max_iters):
            iterations += 1
            state, _v, _info = step_fn(state, ref)
            q_cur = self._clamp_q_to_limits(np.asarray(state.q, dtype=np.float64))
            errors = self.compute_frame_errors(q_cur, targets)
            converged = self._converged(q_cur, errors)
            if converged:
                break

        return IKResult(
            q=q_cur.copy(),
            converged=converged,
            iterations=iterations,
            frame_errors=errors,
        )

    def solve_arms_for_wrists(
        self,
        wrist_targets: Mapping[str, FrameTarget],
        finger_q_by_name: Mapping[str, float],
        q_init: np.ndarray | None = None,
        *,
        eval_targets: Mapping[str, FrameTarget] | None = None,
    ) -> IKResult:
        """Solve the dual 7-DoF arms to reach EMR wrist poses while holding EMR fingers.

        Used by the EMR hand-first pipeline: EMR retargets both Sharpa Wave hands
        jointly with object-contact interaction-mesh constraints, and this solver
        tracks the resulting ``left_hand_C_MC`` and ``right_hand_C_MC`` wrist poses
        with the 14 Vega arm DoFs while pinning all 44 finger joints to EMR's angles.
        """
        import jax.numpy as jnp  # noqa: PLC0415

        missing = sorted(set(self._arm_wrist_names) - set(wrist_targets))
        if missing:
            raise ValueError(f"wrist_targets missing {missing}")

        q_ref = self._q_reference.copy()
        finger_indices: list[int] = []
        finger_values: list[float] = []
        for jname, val in finger_q_by_name.items():
            if jname in self._fk.joint_index:
                idx = self._fk.joint_index[jname]
                q_ref[idx] = float(val)
                finger_indices.append(idx)
                finger_values.append(float(val))
        q_ref = self._clamp_q_to_limits(q_ref)

        initial_q = (
            q_ref.copy() if q_init is None else self._validate_q(q_init, "q_init")
        )
        if finger_indices:
            initial_q[finger_indices] = finger_values
        initial_q = self._clamp_q_to_limits(initial_q)

        init_fn, step_fn = self._ensure_arm_solver()
        frame_pos = jnp.asarray(
            np.stack([wrist_targets[n].position for n in self._arm_wrist_names], axis=0),
            dtype=jnp.float64,
        )
        frame_rmat = jnp.asarray(
            np.stack(
                [
                    R.from_quat(wrist_targets[n].wxyz, scalar_first=True).as_matrix()
                    for n in self._arm_wrist_names
                ],
                axis=0,
            ),
            dtype=jnp.float64,
        )
        ref = {
            "frame_pos": frame_pos,
            "frame_rmat": frame_rmat,
            "q_ref": jnp.asarray(q_ref, dtype=jnp.float64),
        }

        wrist_specs = {
            n: FrameTaskSpec(position_cost=1.0, orientation_cost=1.0)
            for n in self._arm_wrist_names
        }
        state = init_fn(jnp.asarray(initial_q, dtype=jnp.float64))
        q_cur = initial_q.copy()
        converged = False
        iterations = 0
        for _ in range(self.max_iters):
            iterations += 1
            state, _v, _info = step_fn(state, ref)
            q_cur = np.asarray(state.q, dtype=np.float64).copy()
            if finger_indices:
                q_cur[finger_indices] = finger_values
            q_cur = self._clamp_q_to_limits(q_cur)
            wrist_errs = self.compute_frame_errors(q_cur, wrist_targets)
            converged = self._converged(q_cur, wrist_errs, specs=wrist_specs)
            if converged:
                break

        report_targets = eval_targets if eval_targets is not None else wrist_targets
        errors = self.compute_frame_errors(q_cur, report_targets)
        return IKResult(
            q=q_cur.copy(),
            converged=converged,
            iterations=iterations,
            frame_errors=errors,
        )
