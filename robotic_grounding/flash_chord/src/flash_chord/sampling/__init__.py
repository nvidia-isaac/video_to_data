# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sampling-based physics retargeting (Annealed MPPI), physics gating, and augmentation."""

from flash_chord.sampling.config import (
    AugmentationConfig,
    MPPIConfig,
    PerturbationConfig,
    PhysicsGateConfig,
)
from flash_chord.sampling.export import (
    AugmentationVariant,
    export_refined_parquet,
    generate_augmentation_variants,
)
from flash_chord.sampling.mppi import (
    AnnealedMPPIOptimizer,
    BaseEnvRolloutBackend,
    FlashChordMPPIRefiner,
    PhysicsGateReport,
    RefinementResult,
    RolloutBackend,
    classify_physics_gate,
    compute_mppe_cm,
)
from flash_chord.sampling.perturbation import add_wrenches_to_body_f, sample_object_wrenches

__all__ = [
    "AnnealedMPPIOptimizer",
    "AugmentationConfig",
    "AugmentationVariant",
    "BaseEnvRolloutBackend",
    "FlashChordMPPIRefiner",
    "MPPIConfig",
    "PerturbationConfig",
    "PhysicsGateConfig",
    "PhysicsGateReport",
    "RefinementResult",
    "RolloutBackend",
    "add_wrenches_to_body_f",
    "classify_physics_gate",
    "compute_mppe_cm",
    "export_refined_parquet",
    "generate_augmentation_variants",
    "sample_object_wrenches",
]
