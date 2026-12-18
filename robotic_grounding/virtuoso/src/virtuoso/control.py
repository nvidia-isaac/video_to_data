# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Unified residual control chain shared by SimBackend and the differentiable world model."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .schema import ControlConfig, ControlParams


def build_control_params(
    joint_names: tuple[str, ...],
    lower: np.ndarray,
    upper: np.ndarray,
    cfg: ControlConfig,
) -> ControlParams:
    """Construct per-joint control parameters matching the configured arm/finger groups."""
    if cfg.input_mode not in ("raw", "normalized"):
        raise ValueError(f"unsupported input_mode={cfg.input_mode!r}")
    if cfg.normalized_mapping not in ("linear", "rational"):
        raise ValueError(f"unsupported normalized_mapping={cfg.normalized_mapping!r}")
    if cfg.final_target_mode not in ("none", "ema"):
        raise ValueError(f"unsupported final_target_mode={cfg.final_target_mode!r}")
    if not (0.0 <= cfg.ema < 1.0) and cfg.normalized_mapping == "rational":
        raise ValueError(f"rational mapping requires ema in [0, 1), got {cfg.ema}")
    if cfg.delay_substeps < 0:
        raise ValueError(f"delay_substeps must be non-negative, got {cfg.delay_substeps}")

    is_arm = np.asarray(["_arm_j" in name for name in joint_names], dtype=bool)
    scale = np.where(is_arm, cfg.arm_scale, cfg.finger_scale).astype(np.float32)
    clip = np.where(is_arm, cfg.arm_clip, cfg.finger_clip).astype(np.float32)
    if cfg.input_mode == "raw":
        input_scale = np.ones_like(scale, dtype=np.float32)
    elif cfg.normalized_mapping == "linear":
        input_scale = (clip / scale).astype(np.float32)
    else:
        input_scale = (clip / ((1.0 - float(cfg.ema)) * scale)).astype(np.float32)

    if cfg.final_target_mode == "ema":
        final_ema = np.where(is_arm, cfg.arm_final_ema, cfg.finger_final_ema).astype(np.float32)
    else:
        final_ema = np.zeros_like(scale, dtype=np.float32)

    return ControlParams(
        input_scale=np.ascontiguousarray(input_scale, dtype=np.float32),
        scale=np.ascontiguousarray(scale, dtype=np.float32),
        clip=np.ascontiguousarray(clip, dtype=np.float32),
        ema=float(cfg.ema),
        final_ema=np.ascontiguousarray(final_ema, dtype=np.float32),
        lower=np.ascontiguousarray(lower, dtype=np.float32),
        upper=np.ascontiguousarray(upper, dtype=np.float32),
    )


def command_jax(
    filtered_prev: jnp.ndarray,
    target_prev: jnp.ndarray,
    action: jnp.ndarray,
    drive: jnp.ndarray,
    ctrl: ControlParams,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Differentiable JAX control law: normalized rational -> residual EMA -> clip -> target EMA."""
    a = jnp.clip(action, -1.0, 1.0)
    mapped = a / (1.0 - jnp.abs(a) + jnp.abs(a) / ctrl.input_scale)
    filtered = jnp.clip(ctrl.ema * filtered_prev + (1.0 - ctrl.ema) * mapped * ctrl.scale, -ctrl.clip, ctrl.clip)
    absolute = jnp.clip(drive + filtered, ctrl.lower, ctrl.upper)
    target = ctrl.final_ema * target_prev + (1.0 - ctrl.final_ema) * absolute
    return filtered, target


def command_np(
    filtered_prev: np.ndarray,
    target_prev: np.ndarray,
    action: np.ndarray,
    drive: np.ndarray,
    ctrl: ControlParams,
    *,
    input_mode: str = "normalized",
    normalized_mapping: str = "rational",
    clip_to_joint_limits: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror of ``command_jax`` for simulator step parity."""
    a = np.asarray(action, dtype=np.float32)
    if input_mode == "normalized":
        a = np.clip(a, -1.0, 1.0)
        if normalized_mapping == "linear":
            mapped = ctrl.input_scale * a
        else:
            mag = np.abs(a)
            mapped = a / ((1.0 - mag) + mag / ctrl.input_scale)
    else:
        mapped = a
    filtered = np.clip(
        ctrl.ema * filtered_prev + (1.0 - ctrl.ema) * mapped * ctrl.scale,
        -ctrl.clip,
        ctrl.clip,
    ).astype(np.float32)
    absolute = drive + filtered
    if clip_to_joint_limits:
        absolute = np.clip(absolute, ctrl.lower, ctrl.upper)
    target = (ctrl.final_ema * target_prev + (1.0 - ctrl.final_ema) * absolute).astype(np.float32)
    return filtered, target


class TargetDelayQueue:
    """Per-world FIFO delay queue operating at physics-substep resolution."""

    def __init__(self, num_envs: int, num_joints: int, delay_substeps: int) -> None:
        self.num_envs = num_envs
        self.num_joints = num_joints
        self.delay_substeps = int(delay_substeps)
        if self.delay_substeps > 0:
            self._buffer = np.zeros((num_envs, self.delay_substeps, num_joints), dtype=np.float32)
            self._head = np.zeros(num_envs, dtype=np.int32)
        else:
            self._buffer = None
            self._head = None

    def reset(self, mask: np.ndarray, initial_target: np.ndarray) -> None:
        if self.delay_substeps == 0:
            return
        assert self._buffer is not None and self._head is not None
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            return
        self._buffer[idx] = initial_target[idx, None, :]
        self._head[idx] = 0

    def push_and_pop(self, new_target: np.ndarray) -> np.ndarray:
        """Push one substep target per world and return the delayed target to apply now."""
        if self.delay_substeps == 0:
            return new_target
        assert self._buffer is not None and self._head is not None
        worlds = np.arange(self.num_envs)
        delayed = self._buffer[worlds, self._head].copy()
        self._buffer[worlds, self._head] = new_target
        self._head = (self._head + 1) % self.delay_substeps
        return delayed
