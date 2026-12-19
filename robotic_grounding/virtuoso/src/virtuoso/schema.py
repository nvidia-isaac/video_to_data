# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure data schemas and contracts for Virtuoso (zero physics-engine imports)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple


class SimState(NamedTuple):
    """Unified robot + rigid-object + controller state.

    All quaternion fields use ``wxyz`` convention.
    Shapes for ``N`` parallel environments, ``J`` scalar joints, ``K`` keypoints
    (flattened ``3 * K``), and ``O`` objects (currently ``O = 1`` for the v1
    world model; ``pos`` is ``[N, 3]`` and ``quat`` is ``[N, 4]``).
    """

    q: Any  # [N, J] joint positions [rad]
    v: Any  # [N, J] joint velocities [rad/s]
    tips: Any  # [N, 3*K] semantic fingertip world positions [m]
    pos: Any  # [N, 3] object world position [m]
    quat: Any  # [N, 4] object world quaternion (wxyz)
    twist: Any  # [N, 6] object spatial velocity [lin(3), ang(3)]
    filtered: Any  # [N, J] filtered residual action state [rad]
    target: Any  # [N, J] last processed absolute joint target [rad]


class ReferenceData(NamedTuple):
    """Per-frame reference trajectory consumed by the controller, world model, and actor."""

    q: Any  # [T, J]
    drive: Any  # [T, J]
    tips: Any  # [T, 3*K]
    pos: Any  # [T, 3]
    quat: Any  # [T, 4] (wxyz)


class ControlParams(NamedTuple):
    """Vectorized control parameters shared identically by SimBackend and WorldModel."""

    input_scale: Any  # [J]
    scale: Any  # [J]
    clip: Any  # [J]
    ema: float
    final_ema: Any  # [J]
    lower: Any  # [J]
    upper: Any  # [J]


class SimStep(NamedTuple):
    """Result of advancing a SimBackend by one control step."""

    state: SimState
    applied_target: Any  # [N, J] absolute joint position target at final physics substep
    terminated: Any  # [N] bool
    truncated: Any  # [N] bool


class Batch(NamedTuple):
    """K-step episode-safe replay window for world-model supervision."""

    state: SimState  # leading dims [K, B, ...]
    frame: Any  # [K, B] int32
    action: Any  # [K, B, J] float32
    next_state: SimState  # [K, B, ...]
    valid: Any  # [K, B] bool


@dataclass(frozen=True)
class ObjectSpec:
    """Declarative specification for one rigid object imported into a scene."""

    name: str
    urdf_path: Path
    mesh_path: Path | None = None
    convex_decompose: bool = False


@dataclass(frozen=True)
class SceneSpec:
    """Static scene geometry and ground-support configuration."""

    static_collision_mesh: Path | None = None
    static_collision_placement: Path | None = None
    ground_plane: bool = True
    ground_at_object_start: bool = True
    contact_friction: float = 1.0
    simfoundry_scene: Path | None = None


@dataclass(frozen=True)
class TaskSpec:
    """Self-contained Stage 2 -> Virtuoso task contract."""

    task_id: str
    parquet_path: Path
    robot_name: str
    joint_names: tuple[str, ...]
    objects: tuple[ObjectSpec, ...]
    scene: SceneSpec = field(default_factory=SceneSpec)
    fps: int = 20
    motion_speed: float = 0.5
    frame_window: tuple[int, int] = (0, -1)
    embodiment_contract_id: str = "vega_sharpa_joint"
    embodiment_contract_sha256: str | None = None


@dataclass(frozen=True)
class ResetNoiseSpec:
    """Initial-state perturbation for Stage 4 diverse rollout export."""

    arm_noise_rad: float = 0.0
    finger_noise_rad: float = 0.0
    object_xy_noise_m: float = 0.0
    object_yaw_noise_rad: float = 0.0

    @property
    def enabled(self) -> bool:
        return any(
            value > 0.0
            for value in (
                self.arm_noise_rad,
                self.finger_noise_rad,
                self.object_xy_noise_m,
                self.object_yaw_noise_rad,
            )
        )


@dataclass(frozen=True)
class ControlConfig:
    """Residual joint-position controller parameters shared by simulator and world model."""

    input_mode: str = "normalized"
    normalized_mapping: str = "rational"
    arm_scale: float = 0.075
    finger_scale: float = 0.15
    arm_clip: float = 1.0
    finger_clip: float = 1.0
    ema: float = 0.3
    final_target_mode: str = "ema"
    arm_final_ema: float = 0.75
    finger_final_ema: float = 0.75
    clip_to_joint_limits: bool = True
    delay_substeps: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_mode": self.input_mode,
            "normalized_mapping": self.normalized_mapping,
            "arm_scale": self.arm_scale,
            "finger_scale": self.finger_scale,
            "arm_clip": self.arm_clip,
            "finger_clip": self.finger_clip,
            "ema": self.ema,
            "final_target_mode": self.final_target_mode,
            "arm_final_ema": self.arm_final_ema,
            "finger_final_ema": self.finger_final_ema,
            "clip_to_joint_limits": self.clip_to_joint_limits,
            "delay_substeps": self.delay_substeps,
        }


@dataclass(frozen=True)
class SimConfig:
    """Physics timing, MuJoCo-Warp solver, and Vega actuator configuration."""

    device: str = "cuda:0"
    num_envs: int = 32
    fps: int = 20
    substeps: int = 10
    solver: str = "newton"
    integrator: str = "implicitfast"
    cone: str = "pyramidal"
    njmax: int = 1024
    nconmax: int = 4096
    impratio: float = 20.0
    iterations: int = 100
    ls_iterations: int = 50
    use_mujoco_contacts: bool = True
    arm_feedback_scale: float = 20.0
    gravity_compensation: bool = True
    arm_integral_gain_s_inv2: float = 0.02
    arm_integral_max_effort_fraction: float = 0.15
    urdf_path: Path | None = None
    seed: int = 42

    @property
    def frame_dt(self) -> float:
        return 1.0 / float(self.fps)

    @property
    def sim_dt(self) -> float:
        return self.frame_dt / float(self.substeps)

    def dynamics_dict(self) -> dict[str, Any]:
        """Deterministic dynamics fingerprint excluding runtime-only knobs like num_envs/device."""
        return {
            "fps": self.fps,
            "substeps": self.substeps,
            "solver": self.solver,
            "integrator": self.integrator,
            "cone": self.cone,
            "njmax": self.njmax,
            "nconmax": self.nconmax,
            "impratio": self.impratio,
            "iterations": self.iterations,
            "ls_iterations": self.ls_iterations,
            "use_mujoco_contacts": self.use_mujoco_contacts,
            "arm_feedback_scale": self.arm_feedback_scale,
            "gravity_compensation": self.gravity_compensation,
            "arm_integral_gain_s_inv2": self.arm_integral_gain_s_inv2,
            "arm_integral_max_effort_fraction": self.arm_integral_max_effort_fraction,
        }


@dataclass(frozen=True)
class TerminationConfig:
    """Tracking failure thresholds used during training and evaluation."""

    object_pos_threshold: float = 0.10
    object_rot_threshold: float = 0.50
    wrist_pos_threshold: float = 0.15
    check_object_pos: bool = True
    check_object_rot: bool = True
    check_wrist_pos: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_pos_threshold": self.object_pos_threshold,
            "object_rot_threshold": self.object_rot_threshold,
            "wrist_pos_threshold": self.wrist_pos_threshold,
            "check_object_pos": self.check_object_pos,
            "check_object_rot": self.check_object_rot,
            "check_wrist_pos": self.check_wrist_pos,
        }


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for Virtuoso differentiable world-model training."""

    seed: int = 42
    iterations: int = 256
    capacity: int = 256
    batch: int = 128
    width: int = 256
    warmup: int = 32
    updates: int = 2
    k: int = 4
    h: int = 8
    gamma: float = 0.98
    lam: float = 0.95
    noise: float = 0.08
    wm_lr: float = 5e-4
    actor_lr: float = 5e-7
    critic_lr: float = 3e-4
    log_interval: int = 25
    gpu_replay: bool = True


def compute_control_hash(
    control: ControlParams,
    control_cfg: ControlConfig,
    sim_cfg: SimConfig,
    joint_names: tuple[str, ...],
) -> str:
    """Hash embodiment + control dynamics independent of any single reference trajectory."""
    digest = hashlib.sha256()
    for arr in (
        control.input_scale,
        control.scale,
        control.clip,
        control.final_ema,
        control.lower,
        control.upper,
    ):
        digest.update(bytes(memoryview(arr)))
    payload = {
        "ema": float(control.ema),
        "control": control_cfg.to_dict(),
        "sim": sim_cfg.dynamics_dict(),
        "joints": list(joint_names),
    }
    digest.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def compute_reference_control_hash(
    reference: ReferenceData,
    control: ControlParams,
    control_cfg: ControlConfig,
    sim_cfg: SimConfig,
    scene: SceneSpec,
    joint_names: tuple[str, ...],
    object_names: tuple[str, ...],
) -> str:
    """Hash both reference trajectory and control/physics configuration for strict replay validation."""
    digest = hashlib.sha256()
    for arr in (
        reference.q,
        reference.drive,
        reference.tips,
        reference.pos,
        reference.quat,
        control.input_scale,
        control.scale,
        control.clip,
        control.final_ema,
        control.lower,
        control.upper,
    ):
        digest.update(bytes(memoryview(arr)))
    payload = {
        "ema": float(control.ema),
        "control": control_cfg.to_dict(),
        "sim": sim_cfg.dynamics_dict(),
        "scene": {
            "static_collision_mesh": str(scene.static_collision_mesh) if scene.static_collision_mesh else None,
            "static_collision_placement": (
                str(scene.static_collision_placement) if scene.static_collision_placement else None
            ),
            "ground_plane": scene.ground_plane,
            "ground_at_object_start": scene.ground_at_object_start,
            "contact_friction": scene.contact_friction,
        },
        "joints": list(joint_names),
        "objects": list(object_names),
    }
    digest.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    if scene.static_collision_mesh is not None:
        digest.update(b"static-collision-mesh-v1")
        digest.update(scene.static_collision_mesh.read_bytes())
    if scene.static_collision_placement is not None:
        digest.update(b"static-collision-placement-v1")
        digest.update(scene.static_collision_placement.read_bytes())
    if scene.simfoundry_scene is not None:
        # Preserve old hashes for legacy tasks. Bind new policies to scene
        # contents, even when an archive gets replaced at the same path.
        digest.update(b"simfoundry-v1")
        digest.update(scene.simfoundry_scene.read_bytes())
    return digest.hexdigest()
