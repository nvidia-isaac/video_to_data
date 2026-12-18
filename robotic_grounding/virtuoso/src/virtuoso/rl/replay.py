# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Episode-safe ring replay buffers (host NumPy and on-device JAX)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..schema import Batch, SimState


class EpisodeSafeReplay:
    """Circular replay buffer that masks K-step windows at episode termination/truncation."""

    def __init__(self, capacity: int, *, on_device: bool = False) -> None:
        if capacity < 1:
            raise ValueError(f"replay capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self.on_device = bool(on_device)
        self.rows = None
        self.count = 0

    def append(
        self,
        state: SimState,
        frame: np.ndarray | jnp.ndarray,
        action: np.ndarray | jnp.ndarray,
        next_state: SimState,
        finished: np.ndarray | jnp.ndarray,
    ) -> None:
        row = (state, frame, action, next_state, finished)
        index = self.count % self.capacity
        if self.on_device:
            row_jax = jax.tree.map(jnp.asarray, row)
            if self.rows is None:
                self.rows = jax.tree.map(
                    lambda x: jnp.empty((self.capacity, *x.shape), dtype=x.dtype),
                    row_jax,
                )
            self.rows = jax.tree.map(lambda dst, src: dst.at[index].set(src), self.rows, row_jax)
        else:
            row_np = jax.tree.map(np.asarray, row)
            if self.rows is None:
                self.rows = jax.tree.map(
                    lambda x: np.empty((self.capacity, *x.shape), dtype=x.dtype),
                    row_np,
                )
            jax.tree.map(lambda dst, src: np.copyto(dst[index], src), self.rows, row_np)
        self.count += 1

    def sample(self, rng: np.random.Generator, batch_size: int, k: int) -> Batch:
        length = min(self.count, self.capacity)
        if not 1 <= k <= length:
            raise ValueError(f"replay has {length} steps; need at least k={k}")
        assert self.rows is not None
        num_worlds = int(self.rows[1].shape[1])
        worlds = rng.integers(num_worlds, size=batch_size)
        starts = self.count - length + rng.integers(length - k + 1, size=batch_size)
        offsets = np.arange(k)[:, None]

        if self.on_device:
            w_j = jnp.asarray(worlds, dtype=jnp.int32)
            s_j = jnp.asarray(starts, dtype=jnp.int32)
            off_j = jnp.asarray(offsets, dtype=jnp.int32)
            ends = self.rows[-1][(s_j + off_j) % self.capacity, w_j].astype(jnp.bool_)
            has_end = jnp.any(ends, axis=0)
            first_end = jnp.argmax(ends, axis=0) + 1
            usable = jnp.where(has_end, first_end, k)
            valid = off_j < usable[None, :]
            indices = (s_j[None, :] + jnp.minimum(off_j, usable[None, :] - 1)) % self.capacity
            state, frame, action, next_state, _ = jax.tree.map(
                lambda x: x[indices, w_j[None, :]],
                self.rows,
            )
            return Batch(state=state, frame=frame, action=action, next_state=next_state, valid=valid)

        ends = self.rows[-1][(starts + offsets) % self.capacity, worlds].astype(bool)
        usable = np.where(ends.any(axis=0), ends.argmax(axis=0) + 1, k)
        valid = offsets < usable
        # Pad post-terminal slots with the true terminal transition so post-reset data never leaks in.
        indices = (starts + np.minimum(offsets, usable - 1)) % self.capacity
        state, frame, action, next_state, _ = jax.tree.map(lambda x: x[indices, worlds], self.rows)
        return Batch(state=state, frame=frame, action=action, next_state=next_state, valid=valid)
