# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration dataclasses for FlashCHORD Annealed Sampling-MPC (MPPI), physics gating, and augmentation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PerturbationConfig:
    """Random external object-wrench perturbations (Do as I Do style robustness)."""

    force_std_n: float = 0.5
    torque_std_nm: float = 0.02
    apply_probability: float = 0.5
    max_force_n: float = 5.0
    max_torque_nm: float = 0.2
    start_iteration_fraction: float = 0.5

    def __post_init__(self) -> None:
        nonneg = {
            "force_std_n": self.force_std_n,
            "torque_std_nm": self.torque_std_nm,
            "max_force_n": self.max_force_n,
            "max_torque_nm": self.max_torque_nm,
        }
        for name, val in nonneg.items():
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val}")
        if not (0.0 <= self.apply_probability <= 1.0):
            raise ValueError(f"apply_probability must be in [0, 1], got {self.apply_probability}")
        if not (0.0 <= self.start_iteration_fraction <= 1.0):
            raise ValueError(
                f"start_iteration_fraction must be in [0, 1], got {self.start_iteration_fraction}"
            )

    @property
    def enabled(self) -> bool:
        return self.apply_probability > 0.0 and (self.force_std_n > 0.0 or self.torque_std_nm > 0.0)


@dataclass(frozen=True)
class PhysicsGateConfig:
    """Thresholds classifying unassisted (VOC=0) physical rollouts into Tier A / B / C.

    - Tier A: Cleanly passes physics + force-perturbation verification; directly usable
      for open-loop deployment, dataset export, or physics-based augmentation.
    - Tier B: Partially tracks or drifts on long-horizon / articulated segments, but
      maintains plausible contact; worth refining with downstream CHORD RL.
    - Tier C: Fails physical feasibility (reconstruction collapse / severe drop);
      rejected before spending RL GPU budget.
    """

    tier_a_max_mppe_cm: float = 8.0
    tier_a_min_completion: float = 0.95
    tier_a_min_perturbed_survival: float = 0.85
    tier_b_max_mppe_cm: float = 20.0
    tier_b_min_completion: float = 0.50

    def __post_init__(self) -> None:
        if self.tier_a_max_mppe_cm <= 0.0 or self.tier_b_max_mppe_cm < self.tier_a_max_mppe_cm:
            raise ValueError(
                f"expected 0 < tier_a_max_mppe_cm ({self.tier_a_max_mppe_cm}) "
                f"<= tier_b_max_mppe_cm ({self.tier_b_max_mppe_cm})"
            )
        for name in ("tier_a_min_completion", "tier_a_min_perturbed_survival", "tier_b_min_completion"):
            val = getattr(self, name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")


@dataclass(frozen=True)
class MPPIConfig:
    """Annealed Sampling-MPC settings combining SPIDER annealing, CHORD wrench objectives, and Do as I Do robustness."""

    horizon: int = 16
    num_iterations: int = 6
    sigma_init: float = 0.35
    sigma_final: float = 0.05
    temperature: float = 0.2
    action_clip: float = 1.0
    temporal_smoothing: float = 0.25
    voc_schedule: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)
    cvar_alpha: float = 1.0
    elite_fraction: float = 0.25
    verification_worlds: int = 16
    seed: int = 0
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    gate: PhysicsGateConfig = field(default_factory=PhysicsGateConfig)

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError(f"horizon must be positive, got {self.horizon}")
        if self.num_iterations <= 0:
            raise ValueError(f"num_iterations must be positive, got {self.num_iterations}")
        if self.sigma_init <= 0.0 or self.sigma_final <= 0.0:
            raise ValueError("sigma_init and sigma_final must be positive")
        if self.sigma_final > self.sigma_init:
            raise ValueError(
                f"sigma_final ({self.sigma_final}) must be <= sigma_init ({self.sigma_init})"
            )
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.action_clip <= 0.0:
            raise ValueError(f"action_clip must be positive, got {self.action_clip}")
        if not (0.0 <= self.temporal_smoothing < 1.0):
            raise ValueError(f"temporal_smoothing must be in [0, 1), got {self.temporal_smoothing}")
        if not self.voc_schedule or any(v < 0.0 or not np.isfinite(v) for v in self.voc_schedule):
            raise ValueError("voc_schedule must be a non-empty tuple of finite non-negative floats")
        if not (0.0 < self.cvar_alpha <= 1.0):
            raise ValueError(f"cvar_alpha must be in (0, 1], got {self.cvar_alpha}")
        if not (0.0 < self.elite_fraction <= 1.0):
            raise ValueError(f"elite_fraction must be in (0, 1], got {self.elite_fraction}")
        if self.verification_worlds <= 0:
            raise ValueError(f"verification_worlds must be positive, got {self.verification_worlds}")


@dataclass(frozen=True)
class AugmentationConfig:
    """SPIDER-style physics-based data augmentation across physical variations."""

    num_variants: int = 4
    object_scale_range: tuple[float, float] = (0.9, 1.1)
    contact_friction_range: tuple[float, float] = (0.6, 1.4)
    mass_scale_range: tuple[float, float] = (0.7, 1.4)
    root_xy_jitter_m: float = 0.03
    seed: int = 0
    keep_tiers: tuple[str, ...] = ("A",)

    def __post_init__(self) -> None:
        if self.num_variants < 0:
            raise ValueError(f"num_variants must be non-negative, got {self.num_variants}")
        for name in ("object_scale_range", "contact_friction_range", "mass_scale_range"):
            lo, hi = getattr(self, name)
            if lo <= 0.0 or hi < lo:
                raise ValueError(f"{name} must satisfy 0 < lo <= hi, got {(lo, hi)}")
        if self.root_xy_jitter_m < 0.0:
            raise ValueError(f"root_xy_jitter_m must be non-negative, got {self.root_xy_jitter_m}")
        valid_tiers = {"A", "B", "C"}
        if not set(self.keep_tiers).issubset(valid_tiers):
            raise ValueError(f"keep_tiers must be a subset of {valid_tiers}, got {self.keep_tiers}")
