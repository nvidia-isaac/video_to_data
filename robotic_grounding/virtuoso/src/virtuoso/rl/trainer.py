# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Virtuoso training loop decoupled from any specific simulator via SimBackend."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np

from ..schema import TrainingConfig
from ..sim.protocol import SimBackend
from ..world_model.dynamics import act, initialize, make_updates, save_checkpoint
from .replay import EpisodeSafeReplay


def train(sim: SimBackend, cfg: TrainingConfig, output_dir: str | Path) -> Path:
    """Train a Virtuoso world model + residual actor-critic against any ``SimBackend``."""
    if not (0 < cfg.k <= cfg.warmup < cfg.iterations and cfg.capacity >= cfg.k):
        raise ValueError("require 0 < k <= warmup < iterations and capacity >= k")
    if (
        min(cfg.h, cfg.batch, cfg.width, cfg.updates, cfg.log_interval) < 1
        or not (0.0 <= cfg.lam <= 1.0)
        or not (0.0 < cfg.gamma <= 1.0)
    ):
        raise ValueError("invalid training hyperparameters")

    rng = np.random.default_rng(cfg.seed)
    use_device_replay = bool(cfg.gpu_replay and any(d.platform != "cpu" for d in jax.devices()))
    replay = EpisodeSafeReplay(cfg.capacity, on_device=use_device_replay)
    ref, ctrl = jax.device_put((sim.reference, sim.control))

    state, t = sim.reset()
    params = initialize(jax.random.PRNGKey(cfg.seed), state, t, ref, cfg.width)
    opts, fit, improve = make_updates(cfg)
    wm, actor, critic = [(p, opt.init(p)) for p, opt in zip(params, opts, strict=True)]
    policy = jax.jit(act)

    actor_updates = 0
    for step_idx in range(1, cfg.iterations + 1):
        mean = np.asarray(policy(actor[0], state, t, ref), dtype=np.float32)
        action = np.clip(mean + cfg.noise * rng.standard_normal(mean.shape), -1.0, 1.0).astype(np.float32)
        if not np.isfinite(action).all():
            raise FloatingPointError("non-finite policy output")

        step = sim.step(action)
        finished = np.asarray(step.terminated, dtype=bool) | np.asarray(step.truncated, dtype=bool)
        replay.append(state, t, action, step.state, finished)

        if finished.any():
            state, t = sim.reset(env_mask=finished)
        else:
            state, t = step.state, t + 1

        if step_idx < cfg.k:
            continue

        for _ in range(cfg.updates):
            batch = replay.sample(rng, cfg.batch, cfg.k)
            if not use_device_replay:
                batch = jax.device_put(batch)
            wm, wm_loss = fit(wm, batch, ref, ctrl)

        metrics = {"world_loss": wm_loss}
        if step_idx > cfg.warmup:
            start = jax.tree.map(lambda x: x[0], batch.state)
            actor, critic, stats = improve(actor, critic, wm[0], start, batch.frame[0], ref, ctrl)
            metrics.update(zip(("actor_loss", "critic_loss", "grad_norm"), stats, strict=True))
            actor_updates += 1

        if step_idx % cfg.log_interval == 0 or step_idx == cfg.iterations:
            values = {k: float(v) for k, v in metrics.items()}
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError(f"non-finite training metrics: {values}")
            print(
                f"steps={step_idx * len(t)} actor_updates={actor_updates} {values}",
                flush=True,
            )

    if not all(np.isfinite(np.asarray(p)).all() for p in jax.tree.leaves((wm[0], actor[0], critic[0]))):
        raise FloatingPointError("non-finite trained parameters")

    total_transitions = cfg.iterations * sim.num_envs
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        sim.metadata,
        transitions=total_transitions,
        actor_updates=actor_updates,
        width=cfg.width,
    )
    policy_path = save_checkpoint(
        out_dir / f"virtuoso_policy_{total_transitions}.safetensors",
        actor[0],
        metadata=metadata,
    )
    save_checkpoint(
        out_dir / f"virtuoso_models_{total_transitions}.safetensors",
        (wm[0], critic[0]),
        metadata=metadata,
    )
    return policy_path
