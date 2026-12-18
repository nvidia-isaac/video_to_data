# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Annealed Sampling-MPC (MPPI) physics refiner and Tier A/B/C physics gate for FlashCHORD.

Combines three complementary ideas on top of FlashCHORD's existing ``BaseEnv``:
- **SPIDER**: annealed sampling covariance + curriculum virtual-object assistance (VOC)
  + risk-sensitive (CVaR / min-max) return aggregation.
- **Do as I Do**: random external force perturbations in late optimization and
  verification rollouts to eliminate fragile fingertip-balancing local minima.
- **CHORD**: object-centric contact-wrench tracking objective via ``BaseEnv.objective``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from flash_chord.sampling.config import MPPIConfig, PerturbationConfig, PhysicsGateConfig
from flash_chord.sampling.perturbation import sample_object_wrenches

GateTier = Literal["A", "B", "C"]
_MPPE_KEYPOINT_RADIUS_M = 0.05


@dataclass(frozen=True)
class PhysicsGateReport:
    """Structured Tier A/B/C outcome from zero-VOC physical verification."""

    tier: GateTier
    mean_mppe_cm: float
    completion_ratio: float
    perturbed_survival_ratio: float
    nominal_return: float
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "mean_mppe_cm": float(self.mean_mppe_cm),
            "completion_ratio": float(self.completion_ratio),
            "perturbed_survival_ratio": float(self.perturbed_survival_ratio),
            "nominal_return": float(self.nominal_return),
            "reasons": list(self.reasons),
        }


def classify_physics_gate(
    *,
    mean_mppe_cm: float,
    completion_ratio: float,
    perturbed_survival_ratio: float,
    nominal_return: float,
    config: PhysicsGateConfig | None = None,
) -> PhysicsGateReport:
    """Classify an unassisted (VOC=0) physical rollout into Tier A, B, or C."""
    cfg = config or PhysicsGateConfig()
    reasons: list[str] = []

    if not np.isfinite(mean_mppe_cm) or not np.isfinite(completion_ratio):
        return PhysicsGateReport(
            tier="C",
            mean_mppe_cm=float("inf"),
            completion_ratio=0.0,
            perturbed_survival_ratio=0.0,
            nominal_return=float(nominal_return) if np.isfinite(nominal_return) else float("-inf"),
            reasons=("non-finite rollout metrics",),
        )

    tier_a_ok = (
        mean_mppe_cm <= cfg.tier_a_max_mppe_cm
        and completion_ratio >= cfg.tier_a_min_completion
        and perturbed_survival_ratio >= cfg.tier_a_min_perturbed_survival
    )
    if tier_a_ok:
        return PhysicsGateReport(
            tier="A",
            mean_mppe_cm=float(mean_mppe_cm),
            completion_ratio=float(completion_ratio),
            perturbed_survival_ratio=float(perturbed_survival_ratio),
            nominal_return=float(nominal_return),
            reasons=("passed unassisted tracking and force-perturbation verification",),
        )

    if mean_mppe_cm > cfg.tier_a_max_mppe_cm:
        reasons.append(f"mppe {mean_mppe_cm:.2f} cm > Tier-A limit {cfg.tier_a_max_mppe_cm:.2f} cm")
    if completion_ratio < cfg.tier_a_min_completion:
        reasons.append(
            f"completion {completion_ratio:.2%} < Tier-A limit {cfg.tier_a_min_completion:.2%}"
        )
    if perturbed_survival_ratio < cfg.tier_a_min_perturbed_survival:
        reasons.append(
            f"perturbed survival {perturbed_survival_ratio:.2%} "
            f"< Tier-A limit {cfg.tier_a_min_perturbed_survival:.2%}"
        )

    tier_b_ok = (
        mean_mppe_cm <= cfg.tier_b_max_mppe_cm and completion_ratio >= cfg.tier_b_min_completion
    )
    tier: GateTier = "B" if tier_b_ok else "C"
    if tier == "C":
        if mean_mppe_cm > cfg.tier_b_max_mppe_cm:
            reasons.append(
                f"mppe {mean_mppe_cm:.2f} cm > Tier-B limit {cfg.tier_b_max_mppe_cm:.2f} cm"
            )
        if completion_ratio < cfg.tier_b_min_completion:
            reasons.append(
                f"completion {completion_ratio:.2%} < Tier-B limit {cfg.tier_b_min_completion:.2%}"
            )
    return PhysicsGateReport(
        tier=tier,
        mean_mppe_cm=float(mean_mppe_cm),
        completion_ratio=float(completion_ratio),
        perturbed_survival_ratio=float(perturbed_survival_ratio),
        nominal_return=float(nominal_return),
        reasons=tuple(reasons),
    )


class AnnealedMPPIOptimizer:
    """Pure-NumPy annealed Sampling-MPC optimizer (SPIDER annealing + CEM-MPPI elitism)."""

    def __init__(self, config: MPPIConfig) -> None:
        self.config = config

    def sigma_for_iteration(self, iteration: int) -> float:
        """Geometric covariance annealing from ``sigma_init`` to ``sigma_final``."""
        c = self.config
        if c.num_iterations <= 1:
            return float(c.sigma_final)
        frac = float(np.clip(iteration / (c.num_iterations - 1), 0.0, 1.0))
        return float(c.sigma_init * (c.sigma_final / c.sigma_init) ** frac)

    def voc_for_iteration(self, iteration: int) -> float:
        """Interpolate curriculum VOC assistance scale for outer iteration ``iteration``."""
        schedule = np.asarray(self.config.voc_schedule, dtype=np.float64)
        if len(schedule) == 1 or self.config.num_iterations <= 1:
            return float(schedule[-1])
        pos = float(np.clip(iteration / (self.config.num_iterations - 1), 0.0, 1.0)) * (
            len(schedule) - 1
        )
        lo = int(np.floor(pos))
        hi = min(lo + 1, len(schedule) - 1)
        alpha = pos - lo
        return float((1.0 - alpha) * schedule[lo] + alpha * schedule[hi])

    def perturbation_active(self, iteration: int) -> bool:
        """Whether Do as I Do external force perturbations are enabled on this iteration."""
        p = self.config.perturbation
        if not p.enabled:
            return False
        if self.config.num_iterations <= 1:
            return True
        frac = iteration / (self.config.num_iterations - 1)
        return frac >= p.start_iteration_fraction

    def sample_action_sequences(
        self,
        mean: np.ndarray,
        sigma: float,
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw ``(num_samples, H, A)`` temporally correlated trajectories around ``mean``.

        Sample 0 is preserved as the noiseless current mean (strict elitism). Remaining
        samples use a stationary AR(1) filter across the horizon so marginal variance
        remains ``sigma^2`` while avoiding high-frequency finger jitter.
        """
        mean_arr = np.asarray(mean, dtype=np.float32)
        if mean_arr.ndim != 2:
            raise ValueError(f"mean must have shape (H, A), got {mean_arr.shape}")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        horizon, action_dim = mean_arr.shape
        clip = float(self.config.action_clip)

        samples = np.empty((num_samples, horizon, action_dim), dtype=np.float32)
        samples[0] = np.clip(mean_arr, -clip, clip)
        if num_samples == 1:
            return samples

        rho = float(self.config.temporal_smoothing)
        white = rng.normal(0.0, float(sigma), size=(num_samples - 1, horizon, action_dim)).astype(
            np.float32
        )
        if rho > 0.0 and horizon > 1:
            scale = float(np.sqrt(1.0 - rho * rho))
            noise = np.empty_like(white)
            noise[:, 0, :] = white[:, 0, :]
            for h in range(1, horizon):
                noise[:, h, :] = rho * noise[:, h - 1, :] + scale * white[:, h, :]
        else:
            noise = white

        samples[1:] = np.clip(mean_arr[None, :, :] + noise, -clip, clip)
        return samples

    def aggregate_cohort_returns(self, returns: np.ndarray, group_size: int = 1) -> np.ndarray:
        """Aggregate per-world returns across physics-parameter cohorts via CVaR (min-max).

        When each candidate action trajectory is rolled out on ``group_size`` worlds with
        different physical parameters (mass/friction/perturbation), ``cvar_alpha < 1``
        averages the worst ``cvar_alpha`` fraction of each candidate's outcomes.
        """
        arr = np.asarray(returns, dtype=np.float64).reshape(-1)
        if group_size <= 1:
            return arr
        if len(arr) % group_size != 0:
            raise ValueError(
                f"returns length {len(arr)} is not divisible by group_size {group_size}"
            )
        grouped = arr.reshape(-1, group_size)
        alpha = float(self.config.cvar_alpha)
        if alpha >= 1.0:
            return grouped.mean(axis=1)
        k = max(1, int(np.ceil(alpha * group_size)))
        sorted_g = np.sort(grouped, axis=1)  # ascending: worst (lowest) returns first
        return sorted_g[:, :k].mean(axis=1)

    def update_mean(
        self,
        mean: np.ndarray,
        samples: np.ndarray,
        returns: np.ndarray,
    ) -> np.ndarray:
        """MPPI importance-weighted update with optional elite truncation."""
        samples_arr = np.asarray(samples, dtype=np.float64)
        ret = np.asarray(returns, dtype=np.float64).reshape(-1)
        if samples_arr.shape[0] != ret.shape[0]:
            raise ValueError(
                f"samples batch {samples_arr.shape[0]} != returns length {ret.shape[0]}"
            )
        valid = np.isfinite(ret)
        if not valid.any():
            return np.asarray(mean, dtype=np.float32).copy()

        valid_idx = np.nonzero(valid)[0]
        valid_ret = ret[valid_idx]
        num_elites = max(1, int(np.ceil(self.config.elite_fraction * len(valid_idx))))
        if num_elites < len(valid_idx):
            top_local = np.argpartition(valid_ret, -num_elites)[-num_elites:]
            elite_idx = valid_idx[top_local]
            elite_ret = ret[elite_idx]
        else:
            elite_idx = valid_idx
            elite_ret = valid_ret

        shifted = (elite_ret - elite_ret.max()) / float(self.config.temperature)
        weights = np.exp(np.clip(shifted, -60.0, 0.0))
        w_sum = float(weights.sum())
        if w_sum <= 0.0 or not np.isfinite(w_sum):
            best = int(elite_idx[int(np.argmax(elite_ret))])
            return samples_arr[best].astype(np.float32)

        weights /= w_sum
        updated = np.tensordot(weights, samples_arr[elite_idx], axes=(0, 0))
        clip = float(self.config.action_clip)
        return np.clip(updated, -clip, clip).astype(np.float32)

    @staticmethod
    def shift_warm_start(mean: np.ndarray, tail_decay: float = 0.5) -> np.ndarray:
        """Advance receding-horizon mean by one control frame, damping the new tail."""
        arr = np.asarray(mean, dtype=np.float32)
        if arr.shape[0] <= 1:
            return (arr * float(tail_decay)).astype(np.float32)
        shifted = np.empty_like(arr)
        shifted[:-1] = arr[1:]
        shifted[-1] = arr[-1] * float(tail_decay)
        return shifted


@dataclass
class RefinementResult:
    """Full output of a physics-based MPPI refinement and verification pass."""

    refined_actions: np.ndarray  # (T, A)
    achieved_robot_joint_q: np.ndarray  # (T, Q_robot)
    achieved_object_pos_w: np.ndarray  # (T, B, 3)
    achieved_object_quat_w: np.ndarray  # (T, B, 4) wxyz
    per_step_scores: np.ndarray  # (T,)
    gate: PhysicsGateReport


@runtime_checkable
class RolloutBackend(Protocol):
    """Minimal parallel-rollout contract consumed by :class:`FlashChordMPPIRefiner`.

    Allows the same receding-horizon MPPI refiner to run on GPU ``BaseEnv`` (Warp /
    MuJoCo-Warp) in production and on lightweight analytical dynamics in unit tests.
    """

    world_count: int
    action_dim: int
    num_frames: int
    num_objects: int

    def reset_all(self, frame_id: int = 0) -> None: ...

    def snapshot_world0(self) -> Any: ...

    def restore_all_from_snapshot(self, snapshot: Any) -> None: ...

    def step_batch(
        self,
        actions: np.ndarray,
        *,
        voc_scale: float,
        ext_forces: np.ndarray | None = None,
        ext_torques: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Step all ``W`` worlds by one frame; return ``(scores (W,), terminated (W,))``."""
        ...

    def read_world0_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(robot_joint_q, object_pos_w (B,3), object_quat_wxyz (B,4))``."""
        ...

    def reference_object_poses_w(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(ref_pos_w (T,B,3), ref_quat_wxyz (T,B,4))``."""
        ...


def _wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    qn = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - z * w)
    out[..., 0, 2] = 2.0 * (x * z + y * w)
    out[..., 1, 0] = 2.0 * (x * y + z * w)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - x * w)
    out[..., 2, 0] = 2.0 * (x * z - y * w)
    out[..., 2, 1] = 2.0 * (y * z + x * w)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def compute_mppe_cm(
    achieved_pos_w: np.ndarray,
    achieved_quat_wxyz: np.ndarray,
    reference_pos_w: np.ndarray,
    reference_quat_wxyz: np.ndarray,
    radius_m: float = _MPPE_KEYPOINT_RADIUS_M,
) -> float:
    """Compute CHORD's MPPE [cm]: max-over-bodies mean over ±radius X/Y/Z keypoints, averaged over frames."""
    ach_p = np.asarray(achieved_pos_w, dtype=np.float64)
    ref_p = np.asarray(reference_pos_w, dtype=np.float64)
    ach_r = _wxyz_to_rotmat(np.asarray(achieved_quat_wxyz, dtype=np.float64))
    ref_r = _wxyz_to_rotmat(np.asarray(reference_quat_wxyz, dtype=np.float64))

    # 6 local keypoints: (+r,0,0), (-r,0,0), (0,+r,0), (0,-r,0), (0,0,+r), (0,0,-r)
    kpts_local = np.array(
        [
            [radius_m, 0.0, 0.0],
            [-radius_m, 0.0, 0.0],
            [0.0, radius_m, 0.0],
            [0.0, -radius_m, 0.0],
            [0.0, 0.0, radius_m],
            [0.0, 0.0, -radius_m],
        ],
        dtype=np.float64,
    )  # (6, 3)
    ach_k = np.einsum("tbij,kj->tbki", ach_r, kpts_local) + ach_p[:, :, None, :]
    ref_k = np.einsum("tbij,kj->tbki", ref_r, kpts_local) + ref_p[:, :, None, :]
    dist_m = np.linalg.norm(ach_k - ref_k, axis=-1)  # (T, B, 6)
    per_body_m = dist_m.mean(axis=-1)  # (T, B)
    per_frame_m = per_body_m.max(axis=-1)  # (T,)
    return float(per_frame_m.mean() * 100.0)


@dataclass
class _BaseEnvSnapshot:
    joint_q_w0: Any  # GPU wp.array (q_per_world,)
    joint_qd_w0: Any  # GPU wp.array (dof_per_world,)
    body_q_w0: Any  # GPU wp.array (bodies_per_world,)
    body_qd_w0: Any  # GPU wp.array (bodies_per_world,)
    timestep_w0: int
    episode_step_w0: int
    episode_start_w0: int


_BROADCAST_KERNELS = None


def _get_broadcast_kernels():
    """Lazily compile and cache device-native world-0 broadcast kernels."""
    global _BROADCAST_KERNELS
    if _BROADCAST_KERNELS is None:
        import warp as wp

        @wp.kernel
        def _broadcast_float(
            src: wp.array(dtype=wp.float32),
            stride: int,
            dst: wp.array(dtype=wp.float32),
        ) -> None:
            w, i = wp.tid()
            dst[w * stride + i] = src[i]

        @wp.kernel
        def _broadcast_transform(
            src: wp.array(dtype=wp.transform),
            stride: int,
            dst: wp.array(dtype=wp.transform),
        ) -> None:
            w, i = wp.tid()
            dst[w * stride + i] = src[i]

        @wp.kernel
        def _broadcast_spatial(
            src: wp.array(dtype=wp.spatial_vector),
            stride: int,
            dst: wp.array(dtype=wp.spatial_vector),
        ) -> None:
            w, i = wp.tid()
            dst[w * stride + i] = src[i]

        @wp.kernel
        def _fill_int32(dst: wp.array(dtype=wp.int32), val: int) -> None:
            dst[wp.tid()] = val

        _BROADCAST_KERNELS = (_broadcast_float, _broadcast_transform, _broadcast_spatial, _fill_int32)
    return _BROADCAST_KERNELS


class BaseEnvRolloutBackend:
    """CUDA-Graphed GPU rollout adapter for FlashCHORD's :class:`~flash_chord.envs.base.BaseEnv`.

    Uses a single captured CUDA Graph that includes persistent external-wrench buffers
    (zeroed when nominal, populated on perturbed steps) plus device-native world-0 state
    broadcasting so high-DoF MuJoCo-Warp MPPI runs with minimal Python/PCIe overhead.
    """

    def __init__(self, env, *, use_cuda_graph: bool = True) -> None:
        import warp as wp

        if env.objective is None:
            raise ValueError("BaseEnvRolloutBackend requires env.objective to be configured")
        self.env = env
        self.world_count = int(env.world_count)
        self.action_dim = int(env.action.action_dim)
        self.num_frames = int(env.reference.num_frames)
        self.num_objects = int(env.command.layout.num_objects)
        self._q_per_world = int(env.model.joint_coord_count // self.world_count)
        self._dof_per_world = int(env.model.joint_dof_count // self.world_count)
        self._bodies_per_world = int(env.model.body_count // self.world_count)
        self._robot_q_count = int(env.scene.layout.num_joint_q)
        self._object_body_ids = tuple(int(bid) for bid in env.command.layout.body_ids)

        # Persistent device buffers for external wrenches (graph-safe).
        total_obj = self.world_count * self.num_objects
        self._ext_forces_wp = wp.zeros(max(total_obj, 1), dtype=wp.vec3, device=env.device)
        self._ext_torques_wp = wp.zeros(max(total_obj, 1), dtype=wp.vec3, device=env.device)
        self._graph = None

        if use_cuda_graph and wp.get_device(env.device).is_cuda:
            # Warm up once eagerly before CUDA graph capture.
            env.reset(frame_id=0)
            self._step_transition_with_wrenches()
            env.reset(frame_id=0)
            with wp.ScopedCapture(env.device) as cap:
                self._step_transition_with_wrenches()
            self._graph = cap.graph
            env.reset(frame_id=0)

    def _step_transition_with_wrenches(self) -> None:
        """One graph-capturable BaseEnv transition with persistent external wrench injection."""
        import warp as wp

        from flash_chord.runtime.object_control import apply_object_control
        from flash_chord.sampling.perturbation import _get_add_wrenches_kernel

        env = self.env
        env.command.gather(env.timestep)
        env.action.prepare_control(env.control)
        if env.object_joint_drive is not None:
            env.object_joint_drive.apply(env.object_control_scale)
        wrench_kernel = _get_add_wrenches_kernel() if self.num_objects > 0 else None
        total_obj = self.world_count * self.num_objects
        for substep in range(env.config.sim.substeps):
            env.state_0.clear_forces()
            env.action.apply_control(env.state_0, env.control)
            if env.arm_position_integral is not None:
                env.arm_position_integral.apply(env.state_0, env.control)
            apply_object_control(
                env.model,
                env.state_0,
                env.control,
                env.command,
                scale=env.object_control_scale,
                params=env.config.voc,
            )
            if wrench_kernel is not None and total_obj > 0:
                wp.launch(
                    wrench_kernel,
                    dim=total_obj,
                    inputs=[env.command.voc_body_ids_w, self._ext_forces_wp, self._ext_torques_wp],
                    outputs=[env.state_0.body_f],
                    device=env.device,
                )
            env.solver.step(env.state_0, env.state_1, env.control, env.contacts, env.sim_dt)
            if env.config.sim.substeps % 2 != 0 and substep == env.config.sim.substeps - 1:
                env.state_0.assign(env.state_1)
            else:
                env.state_0, env.state_1 = env.state_1, env.state_0
        env.solver.update_contacts(env.contacts, env.state_0)
        if env.contact is not None:
            env.contact.update(env.model, env.state_0, env.contacts)
        env.termination.evaluate(env.state_0.body_q, env.timestep)
        env.objective.evaluate(env.state_0, env.timestep, env.terminated)
        env._advance_lifecycle()

    def reset_all(self, frame_id: int = 0) -> None:
        self.env.reset(frame_id=frame_id)

    def snapshot_world0(self) -> _BaseEnvSnapshot:
        import warp as wp

        env = self.env
        jq = wp.empty(self._q_per_world, dtype=wp.float32, device=env.device)
        jqd = wp.empty(self._dof_per_world, dtype=wp.float32, device=env.device)
        bq = wp.empty(self._bodies_per_world, dtype=wp.transform, device=env.device)
        bqd = wp.empty(self._bodies_per_world, dtype=wp.spatial_vector, device=env.device)
        wp.copy(jq, env.state_0.joint_q, count=self._q_per_world)
        wp.copy(jqd, env.state_0.joint_qd, count=self._dof_per_world)
        wp.copy(bq, env.state_0.body_q, count=self._bodies_per_world)
        wp.copy(bqd, env.state_0.body_qd, count=self._bodies_per_world)
        return _BaseEnvSnapshot(
            joint_q_w0=jq,
            joint_qd_w0=jqd,
            body_q_w0=bq,
            body_qd_w0=bqd,
            timestep_w0=int(env.timestep.numpy()[0]),
            episode_step_w0=int(env.episode_step.numpy()[0]),
            episode_start_w0=int(env.episode_start_frame.numpy()[0]),
        )

    def restore_all_from_snapshot(self, snapshot: _BaseEnvSnapshot) -> None:
        import warp as wp

        env = self.env
        w = self.world_count
        b_float, b_xf, b_sp, fill_i32 = _get_broadcast_kernels()
        wp.launch(b_float, dim=(w, self._q_per_world), inputs=[snapshot.joint_q_w0, self._q_per_world], outputs=[env.state_0.joint_q], device=env.device)
        wp.launch(b_float, dim=(w, self._dof_per_world), inputs=[snapshot.joint_qd_w0, self._dof_per_world], outputs=[env.state_0.joint_qd], device=env.device)
        wp.launch(b_xf, dim=(w, self._bodies_per_world), inputs=[snapshot.body_q_w0, self._bodies_per_world], outputs=[env.state_0.body_q], device=env.device)
        wp.launch(b_sp, dim=(w, self._bodies_per_world), inputs=[snapshot.body_qd_w0, self._bodies_per_world], outputs=[env.state_0.body_qd], device=env.device)
        wp.launch(fill_i32, dim=w, inputs=[env.timestep, snapshot.timestep_w0], device=env.device)
        wp.launch(fill_i32, dim=w, inputs=[env.episode_step, snapshot.episode_step_w0], device=env.device)
        wp.launch(fill_i32, dim=w, inputs=[env.episode_start_frame, snapshot.episode_start_w0], device=env.device)
        env.terminated.zero_()
        env.truncated.zero_()
        env.action.reset(env.reset_table.all_reset_mask)
        if env.arm_position_integral is not None:
            env.arm_position_integral.reset(env.reset_table.all_reset_mask)
        if env.objective is not None:
            env.objective.reset(env.reset_table.all_reset_mask)

    def step_batch(
        self,
        actions: np.ndarray,
        *,
        voc_scale: float,
        ext_forces: np.ndarray | None = None,
        ext_torques: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        import warp as wp

        env = self.env
        env.set_voc_scale(float(voc_scale))
        act_flat = np.ascontiguousarray(actions, dtype=np.float32).reshape(-1)
        env.action_input.assign(act_flat)

        if self.num_objects > 0:
            if ext_forces is not None and ext_torques is not None:
                self._ext_forces_wp.assign(np.ascontiguousarray(ext_forces, dtype=np.float32))
                self._ext_torques_wp.assign(np.ascontiguousarray(ext_torques, dtype=np.float32))
            else:
                self._ext_forces_wp.zero_()
                self._ext_torques_wp.zero_()

        env.action.process(env.action_input, env.timestep, env.state_0)
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._step_transition_with_wrenches()

        scores = env.objective.score.numpy().astype(np.float64)
        terminated = env.terminated.numpy().astype(bool)
        return scores, terminated

    def read_world0_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        env = self.env
        robot_q = env.state_0.joint_q.numpy()[: self._robot_q_count].astype(np.float32).copy()
        body_q = env.state_0.body_q.numpy()[: self._bodies_per_world]  # (B_all, 7) [px,py,pz,qx,qy,qz,qw]
        pos_list = []
        wxyz_list = []
        for bid in self._object_body_ids:
            xf = body_q[bid]
            pos_list.append(xf[:3])
            # Newton/Warp body_q stores xyzw; convert to Reference wxyz convention.
            wxyz_list.append([xf[6], xf[3], xf[4], xf[5]])
        obj_pos = np.asarray(pos_list, dtype=np.float32).reshape(-1, 3)
        obj_wxyz = np.asarray(wxyz_list, dtype=np.float32).reshape(-1, 4)
        return robot_q, obj_pos, obj_wxyz

    def reference_object_poses_w(self) -> tuple[np.ndarray, np.ndarray]:
        ref = self.env.reference
        return np.asarray(ref.object_body_pos_w(), dtype=np.float32), np.asarray(
            ref.object_body_quat_w(), dtype=np.float32
        )


class FlashChordMPPIRefiner:
    """Receding-horizon Annealed MPPI trajectory refiner + zero-VOC Physics Gate."""

    def __init__(self, backend: RolloutBackend, config: MPPIConfig | None = None) -> None:
        self.backend = backend
        self.config = config or MPPIConfig()
        self.optimizer = AnnealedMPPIOptimizer(self.config)

    def refine(self, *, initial_actions: np.ndarray | None = None) -> RefinementResult:
        """Optimize residual actions over the full reference trajectory and run Physics Gate."""
        cfg = self.config
        backend = self.backend
        rng = np.random.default_rng(cfg.seed)

        num_frames = backend.num_frames
        action_dim = backend.action_dim
        world_count = backend.world_count
        horizon = min(cfg.horizon, num_frames)

        if initial_actions is not None:
            init = np.asarray(initial_actions, dtype=np.float32)
            if init.shape != (num_frames, action_dim):
                raise ValueError(
                    f"initial_actions must have shape {(num_frames, action_dim)}, got {init.shape}"
                )
            plan = init[:horizon].copy()
        else:
            plan = np.zeros((horizon, action_dim), dtype=np.float32)

        refined_actions = np.zeros((num_frames, action_dim), dtype=np.float32)
        per_step_scores = np.zeros((num_frames,), dtype=np.float64)

        backend.reset_all(frame_id=0)
        committed_snapshot = backend.snapshot_world0()

        for t in range(num_frames):
            rem = min(horizon, num_frames - t)
            window_mean = plan[:rem].copy()

            for it in range(cfg.num_iterations):
                sigma = self.optimizer.sigma_for_iteration(it)
                voc_scale = self.optimizer.voc_for_iteration(it)
                use_perturb = self.optimizer.perturbation_active(it)

                samples = self.optimizer.sample_action_sequences(
                    window_mean, sigma, world_count, rng
                )
                backend.restore_all_from_snapshot(committed_snapshot)

                total_returns = np.zeros(world_count, dtype=np.float64)
                alive = np.ones(world_count, dtype=bool)
                for h in range(rem):
                    ext_f = ext_t = None
                    if use_perturb and backend.num_objects > 0:
                        ext_f, ext_t = sample_object_wrenches(
                            world_count, backend.num_objects, cfg.perturbation, rng
                        )
                        # Keep elite sample 0 unperturbed for a clean nominal baseline.
                        ext_f[: backend.num_objects] = 0.0
                        ext_t[: backend.num_objects] = 0.0
                    scores, terminated = backend.step_batch(
                        samples[:, h, :],
                        voc_scale=voc_scale,
                        ext_forces=ext_f,
                        ext_torques=ext_t,
                    )
                    total_returns += np.where(alive, scores, 0.0)
                    alive &= ~terminated

                window_mean = self.optimizer.update_mean(window_mean, samples, total_returns)

            # Commit optimal first action on world 0 under zero VOC for realistic state propagation.
            best_action = window_mean[0].copy()
            refined_actions[t] = best_action
            backend.restore_all_from_snapshot(committed_snapshot)
            commit_batch = np.broadcast_to(best_action[None, :], (world_count, action_dim)).copy()
            commit_scores, _ = backend.step_batch(commit_batch, voc_scale=0.0)
            per_step_scores[t] = float(commit_scores[0])
            committed_snapshot = backend.snapshot_world0()

            # Warm-start next receding horizon window.
            plan[:rem] = window_mean
            plan = self.optimizer.shift_warm_start(plan)
            if initial_actions is not None and t + horizon < num_frames:
                plan[-1] = initial_actions[t + horizon]

        return self.verify_and_package(refined_actions)

    def verify_and_package(self, actions: np.ndarray) -> RefinementResult:
        """Run zero-VOC nominal + force-perturbed verification rollouts and classify Tier A/B/C."""
        cfg = self.config
        backend = self.backend
        rng = np.random.default_rng(cfg.seed + 10_000)

        num_frames = backend.num_frames
        world_count = backend.world_count
        action_dim = backend.action_dim
        ref_pos, ref_wxyz = backend.reference_object_poses_w()

        backend.reset_all(frame_id=0)
        achieved_robot_q: list[np.ndarray] = []
        achieved_obj_pos = np.zeros((num_frames, ref_pos.shape[1], 3), dtype=np.float32)
        achieved_obj_wxyz = np.zeros((num_frames, ref_wxyz.shape[1], 4), dtype=np.float32)
        per_step_scores = np.zeros((num_frames,), dtype=np.float64)

        alive = np.ones(world_count, dtype=bool)
        completion_steps = np.full(world_count, num_frames, dtype=np.int32)
        verify_perturb = cfg.perturbation if cfg.perturbation.enabled else PerturbationConfig(
            force_std_n=0.0, torque_std_nm=0.0, apply_probability=0.0
        )

        for t in range(num_frames):
            batch_act = np.broadcast_to(actions[t : t + 1, :], (world_count, action_dim)).copy()
            ext_f = ext_t = None
            if verify_perturb.enabled and backend.num_objects > 0 and world_count > 1:
                ext_f, ext_t = sample_object_wrenches(
                    world_count, backend.num_objects, verify_perturb, rng
                )
                # World 0 is always the clean nominal rollout; worlds 1..W-1 test perturbation survival.
                ext_f[: backend.num_objects] = 0.0
                ext_t[: backend.num_objects] = 0.0

            scores, terminated = backend.step_batch(
                batch_act,
                voc_scale=0.0,
                ext_forces=ext_f,
                ext_torques=ext_t,
            )
            newly_dead = alive & terminated
            completion_steps[newly_dead] = t
            alive &= ~terminated

            per_step_scores[t] = float(scores[0])
            rq, op, oq = backend.read_world0_state()
            achieved_robot_q.append(rq)
            achieved_obj_pos[t] = op
            achieved_obj_wxyz[t] = oq

        nominal_completion = float(completion_steps[0]) / float(max(num_frames, 1))
        if world_count > 1:
            perturbed_survival = float(alive[1:].mean())
        else:
            perturbed_survival = 1.0 if alive[0] else 0.0

        mean_mppe_cm = compute_mppe_cm(
            achieved_obj_pos, achieved_obj_wxyz, ref_pos, ref_wxyz
        )
        gate = classify_physics_gate(
            mean_mppe_cm=mean_mppe_cm,
            completion_ratio=nominal_completion,
            perturbed_survival_ratio=perturbed_survival,
            nominal_return=float(per_step_scores.sum()),
            config=cfg.gate,
        )
        return RefinementResult(
            refined_actions=np.asarray(actions, dtype=np.float32),
            achieved_robot_joint_q=np.asarray(achieved_robot_q, dtype=np.float32),
            achieved_object_pos_w=achieved_obj_pos,
            achieved_object_quat_w=achieved_obj_wxyz,
            per_step_scores=per_step_scores,
            gate=gate,
        )
