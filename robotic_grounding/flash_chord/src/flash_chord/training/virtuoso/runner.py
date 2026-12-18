# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Host replay for inspectability. Keep each example on one world and one episode."""

from pathlib import Path

import jax
import numpy as np

from flash_chord.training.checkpoint import save_checkpoint

from .model import Batch, act, initialize, make_updates


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.rows = None
        self.count = 0

    def append(self, state, frame, action, nxt, end):
        row = (state, frame, action, nxt, end)
        if self.rows is None:
            self.rows = jax.tree.map(lambda x: np.empty((self.capacity, *x.shape), dtype=x.dtype), row)
        index = self.count % self.capacity
        jax.tree.map(lambda dst, src: np.copyto(dst[index], src), self.rows, row)
        self.count += 1

    def sample(self, rng, size, k):
        length = min(self.count, self.capacity)
        if not 1 <= k <= length:
            raise ValueError("replay has fewer than k transitions")
        worlds = rng.integers(self.rows[1].shape[1], size=size)
        starts = self.count - length + rng.integers(length - k + 1, size=size)
        offsets = np.arange(k)[:, None]
        ends = self.rows[-1][(starts + offsets) % self.capacity, worlds].astype(bool)
        usable = np.where(ends.any(0), ends.argmax(0) + 1, k)
        valid = offsets < usable
        # Pad with the true terminal sample. No observation after reset enters the window.
        indices = (starts + np.minimum(offsets, usable - 1)) % self.capacity
        s, t, a, y, _ = jax.tree.map(lambda x: x[indices, worlds], self.rows)
        return Batch(s, t, a, y, valid)


def train(sim, cfg, out, log_interval=25):
    if not (0 < cfg.k <= cfg.warmup < cfg.iterations and cfg.capacity >= cfg.k):
        raise ValueError("require 0 < k <= warmup < iterations and capacity >= k")
    if (
        min(cfg.h, cfg.batch, cfg.width, cfg.updates, log_interval) < 1
        or not 0 <= cfg.lam <= 1
        or not 0 < cfg.gamma <= 1
    ):
        raise ValueError("invalid update parameters")
    rng = np.random.default_rng(cfg.seed)
    replay = Replay(cfg.capacity)
    ref, ctrl = jax.device_put((sim.reference, sim.control))
    state, t = sim.reset()
    params = initialize(jax.random.PRNGKey(cfg.seed), state, t, ref, cfg.width)
    opts, fit, improve = make_updates(cfg)
    wm, actor, critic = [(p, opt.init(p)) for p, opt in zip(params, opts, strict=True)]
    policy = jax.jit(act)
    updates = 0
    for i in range(1, cfg.iterations + 1):
        mean = np.asarray(policy(actor[0], state, t, ref))
        action = np.clip(mean + cfg.noise * rng.standard_normal(mean.shape), -1, 1).astype(np.float32)
        if not np.isfinite(action).all():
            raise FloatingPointError("non-finite policy output")
        nxt, end, truncated, _ = sim.step(action)
        finished = end | truncated
        replay.append(state, t, action, nxt, finished)
        if finished.any():
            state, t = sim.reset(mask=finished)
        else:
            state, t = nxt, t + 1
        if i < cfg.k:
            continue
        for _ in range(cfg.updates):
            batch = jax.device_put(replay.sample(rng, cfg.batch, cfg.k))
            wm, wm_loss = fit(wm, batch, ref, ctrl)
        metrics = {"world_loss": wm_loss}
        if i > cfg.warmup:
            start = jax.tree.map(lambda x: x[0], batch.state)
            actor, critic, stats = improve(actor, critic, wm[0], start, batch.frame[0], ref, ctrl)
            metrics.update(zip(("actor_loss", "critic_loss", "grad_norm"), stats, strict=True))
            updates += 1
        if i % log_interval == 0 or i == cfg.iterations:
            values = {k: float(v) for k, v in metrics.items()}
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError(values)
            print(f"steps={i * len(t)} actor_updates={updates} {values}", flush=True)
    if not all(np.isfinite(np.asarray(p)).all() for p in jax.tree.leaves((wm[0], actor[0], critic[0]))):
        raise FloatingPointError("non-finite parameters")
    steps = cfg.iterations * len(t)
    metadata = dict(sim.metadata, transitions=steps, actor_updates=updates, width=cfg.width)
    path = Path(out) / f"virtuoso_policy_{steps}.safetensors"
    save_checkpoint(path, actor[0], metadata=metadata)
    save_checkpoint(
        Path(out) / f"virtuoso_models_{steps}.safetensors",
        (wm[0], critic[0]),
        metadata=metadata,
    )
    return path
