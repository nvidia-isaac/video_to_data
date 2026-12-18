# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Minimal SimBackend protocol decoupling Virtuoso from any specific simulator."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..schema import ControlParams, ReferenceData, ResetNoiseSpec, SimState, SimStep


@runtime_checkable
class SimBackend(Protocol):
    """Pluggable physics environment contract consumed by Virtuoso training and export."""

    num_envs: int
    dt: float
    joint_names: tuple[str, ...]
    object_names: tuple[str, ...]
    reference: ReferenceData
    control: ControlParams
    metadata: dict[str, Any]

    def reset(
        self,
        env_mask: np.ndarray | None = None,
        *,
        first: bool = False,
        frame_ids: np.ndarray | None = None,
        init_noise: ResetNoiseSpec | None = None,
    ) -> tuple[SimState, np.ndarray]:
        """Reset all or selected worlds and return ``(state, frame_indices)``."""
        ...

    def step(self, action: Any) -> SimStep:
        """Advance one control step and return next state, applied targets, and termination flags."""
        ...

    def close(self) -> None:
        """Release any backend resources."""
        ...
