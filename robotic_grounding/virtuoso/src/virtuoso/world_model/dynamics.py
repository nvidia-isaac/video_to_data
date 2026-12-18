# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Modular differentiable world model (robot + object), TD(lambda) critic, actor, and safetensors I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from safetensors import safe_open
from safetensors.numpy import save_file

from ..control import command_jax
from ..schema import Batch, ControlParams, ReferenceData, SimState, TrainingConfig


def _cat(*xs: jnp.ndarray) -> jnp.ndarray:
    return jnp.concatenate(xs, axis=-1)


def _cat_time(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    return jnp.concatenate((x, y), axis=0)


def _unit(x: jnp.ndarray) -> jnp.ndarray:
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x**2, axis=-1, keepdims=True), 1e-10))


def _align(q: jnp.ndarray, base: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(jnp.sum(q * base, axis=-1, keepdims=True) < 0.0, -q, q)


def at(table: ReferenceData, t: jnp.ndarray) -> ReferenceData:
    """Gather reference fields at frame indices ``t``, clamped to the final frame."""
    return jax.tree.map(lambda x: x[jnp.minimum(t, x.shape[0] - 1)], table)


def _mlp(key: jax.Array, n_in: int, width: int, n_out: int, last_scale: float):
    sizes = (n_in, width, width, n_out)
    return tuple(
        (jax.random.normal(k, (m, p)) * (scale / m**0.5), jnp.zeros(p))
        for k, m, p, scale in zip(
            jax.random.split(key, 3),
            sizes[:-1],
            sizes[1:],
            (1.4, 1.4, last_scale),
            strict=True,
        )
    )


def _apply_mlp(params, x: jnp.ndarray) -> jnp.ndarray:
    for w, b in params[:-1]:
        x = jax.nn.silu(x @ w + b)
    return x @ params[-1][0] + params[-1][1]


def object_inputs(s: SimState) -> jnp.ndarray:
    num_tips = s.tips.shape[-1] // 3
    rel = s.tips.reshape((*s.tips.shape[:-1], num_tips, 3)) - s.pos[..., None, :]
    return _cat(s.pos, s.quat, s.twist / 3.0, 5.0 * rel.reshape((*s.tips.shape[:-1], num_tips * 3)))


def robot_inputs(s: SimState, target: jnp.ndarray) -> jnp.ndarray:
    return _cat(
        s.q,
        s.v / 3.0,
        s.tips,
        5.0 * (target - s.q),
        10.0 * (target - s.target),
        object_inputs(s),
    )


def features(s: SimState, t: jnp.ndarray, ref: ReferenceData) -> jnp.ndarray:
    """Actor/Critic observation: current state + current and 4-frame lookahead tracking errors."""

    def delta(g: ReferenceData) -> jnp.ndarray:
        return _cat(
            4.0 * (g.q - s.q),
            10.0 * (g.tips - s.tips),
            20.0 * (g.pos - s.pos),
            _align(g.quat, s.quat) - s.quat,
        )

    return _cat(robot_inputs(s, s.target), s.filtered, delta(at(ref, t)), delta(at(ref, t + 4)))


def initialize(key: jax.Array, s: SimState, t: jnp.ndarray, ref: ReferenceData, width: int):
    """Initialize modular world model ``(robot_net, object_net)``, zero-init actor, and critic."""
    k_rob, k_obj, k_pi, k_vf = jax.random.split(key, 4)
    n_joints = s.q.shape[-1]
    n_tips = s.tips.shape[-1]
    n_feat = features(s, t, ref).shape[-1]
    world = (
        _mlp(k_rob, robot_inputs(s, s.target).shape[-1], width, 2 * n_joints + n_tips, 0.1),
        _mlp(k_obj, object_inputs(s).shape[-1] + n_tips, width, 13, 0.1),
    )
    # Zero last-layer scale starts the actor at zero residual (pure reference drive).
    actor = _mlp(k_pi, n_feat, width, n_joints, 0.0)
    critic = _mlp(k_vf, n_feat, width, 1, 0.1)
    return world, actor, critic


def predict(world, s: SimState, action: jnp.ndarray, goal: ReferenceData, ctrl: ControlParams) -> SimState:
    """One differentiable world-model transition: control -> robot dynamics -> object interaction."""
    filt, target = command_jax(s.filtered, s.target, action, goal.drive, ctrl)
    n_joints = s.q.shape[-1]
    dq, v, dtip = jnp.split(
        _apply_mlp(world[0], robot_inputs(s, target)),
        (n_joints, 2 * n_joints),
        axis=-1,
    )
    dp, dr, twist = jnp.split(
        _apply_mlp(world[1], _cat(object_inputs(s), dtip)),
        (3, 7),
        axis=-1,
    )
    return SimState(
        q=s.q + 0.05 * dq,
        v=2.0 * v,
        tips=s.tips + 0.02 * dtip,
        pos=s.pos + 0.01 * dp,
        quat=_unit(s.quat + 0.08 * dr),
        twist=2.0 * twist,
        filtered=filt,
        target=target,
    )


def act(actor, s: SimState, t: jnp.ndarray, ref: ReferenceData) -> jnp.ndarray:
    """Deterministic policy mean in [-1, 1]^J."""
    return jnp.tanh(_apply_mlp(actor, features(s, t, ref)))


def _mse(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean(x**2, axis=-1)


def prediction_error(pred: SimState, truth: SimState) -> jnp.ndarray:
    return (
        _mse((pred.q - truth.q) / 0.05)
        + _mse((pred.v - truth.v) / 2.0)
        + _mse((pred.tips - truth.tips) / 0.02)
        + 2.0 * _mse((pred.pos - truth.pos) / 0.01)
        + _mse((_align(pred.quat, truth.quat) - truth.quat) / 0.08)
        + _mse((pred.twist - truth.twist) / 2.0)
    )


def world_loss(world, batch: Batch, ref: ReferenceData, ctrl: ControlParams) -> jnp.ndarray:
    """Open-loop K-step autoregressive rollout loss masked at episode boundaries."""

    def step(s: SimState, item):
        t, a, y = item
        pred = predict(world, s, a, at(ref, t), ctrl)
        return pred, prediction_error(pred, y)

    start = jax.tree.map(lambda x: x[0], batch.state)
    _, err = jax.lax.scan(step, start, (batch.frame, batch.action, batch.next_state))
    return jnp.sum(jnp.where(batch.valid, err, 0.0)) / jnp.maximum(batch.valid.sum(), 1)


def reward(s: SimState, nxt: SimState, action: jnp.ndarray, goal: ReferenceData) -> jnp.ndarray:
    """Differentiable manipulation tracking reward over imagined transitions."""
    obj_pos_err = jnp.sum((nxt.pos - goal.pos) ** 2, axis=-1)
    obj_rot_err = jnp.sum((_align(nxt.quat, goal.quat) - goal.quat) ** 2, axis=-1)
    tip_err = _mse(nxt.tips - goal.tips)
    q_err = _mse(nxt.q - goal.q)
    target_rate = _mse(nxt.target - s.target)
    act_pen = _mse(action)
    return (
        2.0 * jnp.exp(-40.0 * obj_pos_err)
        + 0.5 * jnp.exp(-4.0 * obj_rot_err)
        + 0.5 * jnp.exp(-80.0 * tip_err)
        + 0.25 * jnp.exp(-10.0 * q_err)
        - 0.25 * target_rate
        - 0.02 * act_pen
    )


def actor_loss(
    actor,
    world,
    critic,
    start: SimState,
    t0: jnp.ndarray,
    ref: ReferenceData,
    ctrl: ControlParams,
    horizon: int,
    gamma: float,
):
    """First-order policy gradient through H steps of imagined world-model dynamics + V(s_H)."""

    def step(s: SimState, k: jnp.ndarray):
        t = t0 + k
        live = t < ref.q.shape[0]
        x = features(s, t, ref)
        a = jnp.tanh(_apply_mlp(actor, x))
        g = at(ref, t)
        nxt = predict(world, s, a, g, ctrl)
        r = jnp.where(live, reward(s, nxt, a, g), 0.0)
        disc = gamma * (t + 1 < ref.q.shape[0])
        return nxt, (x, r, disc, live)

    final, (xs, rs, ds, live) = jax.lax.scan(step, start, jnp.arange(horizon))
    last = features(final, t0 + horizon, ref)
    boot = _apply_mlp(critic, last)[..., 0]
    weights = jnp.cumprod(_cat_time(jnp.ones_like(ds[:1]), ds), axis=0)
    objective = (weights[:-1] * rs).sum(axis=0) + weights[-1] * boot
    return -objective.mean(), (_cat_time(xs, last[None]), rs, ds, live)


def lambda_returns(
    rs: jnp.ndarray,
    ds: jnp.ndarray,
    values: jnp.ndarray,
    lam: float,
) -> jnp.ndarray:
    """TD(lambda) targets along an imagined trajectory."""

    def backup(tail: jnp.ndarray, row):
        r, d, vn = row
        target = r + d * ((1.0 - lam) * vn + lam * tail)
        return target, target

    return jax.lax.scan(backup, values[-1], (rs, ds, values[1:]), reverse=True)[1]


def critic_loss(critic, trajectory, lam: float) -> jnp.ndarray:
    xs, rs, ds, live = trajectory
    values = _apply_mlp(critic, xs)[..., 0]
    targets = jax.lax.stop_gradient(lambda_returns(rs, ds, values, lam))
    loss = optax.huber_loss(values[:-1], targets)
    return jnp.sum(jnp.where(live, loss, 0.0)) / jnp.maximum(live.sum(), 1)


def make_updates(cfg: TrainingConfig):
    """Build JIT-compiled world-model fit and actor-critic improve functions."""

    def optimizer(lr: float):
        return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))

    wm_tx, pi_tx, vf_tx = map(optimizer, (cfg.wm_lr, cfg.actor_lr, cfg.critic_lr))

    def apply_opt(tx, state, grads):
        params, opt_state = state
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state

    @jax.jit
    def fit(wm_state, batch: Batch, ref: ReferenceData, ctrl: ControlParams):
        loss, grads = jax.value_and_grad(world_loss)(wm_state[0], batch, ref, ctrl)
        return apply_opt(wm_tx, wm_state, grads), loss

    @jax.jit
    def improve(actor_state, critic_state, world_params, start: SimState, frame: jnp.ndarray, ref: ReferenceData, ctrl: ControlParams):
        (a_loss, traj), a_grads = jax.value_and_grad(actor_loss, has_aux=True)(
            actor_state[0], world_params, critic_state[0], start, frame, ref, ctrl, cfg.h, cfg.gamma
        )
        c_loss, c_grads = jax.value_and_grad(critic_loss)(
            critic_state[0], jax.lax.stop_gradient(traj), cfg.lam
        )
        return (
            apply_opt(pi_tx, actor_state, a_grads),
            apply_opt(vf_tx, critic_state, c_grads),
            (a_loss, c_loss, optax.tree.norm(a_grads)),
        )

    return (wm_tx, pi_tx, vf_tx), fit, improve


def save_checkpoint(path: str | Path, pytree: Any, *, metadata: dict[str, Any]) -> Path:
    """Serialize any JAX pytree to a safetensors file with string metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    leaves = jax.tree.leaves(pytree)
    tensors = {f"p{i:04d}": np.asarray(leaf, dtype=np.float32) for i, leaf in enumerate(leaves)}
    str_meta = {str(k): str(v) for k, v in metadata.items()}
    save_file(tensors, str(out), metadata=str_meta)
    return out


def read_checkpoint_metadata(path: str | Path) -> dict[str, str]:
    with safe_open(str(path), framework="numpy") as f:
        return dict(f.metadata() or {})


def load_checkpoint(path: str | Path, template: Any) -> tuple[Any, dict[str, str]]:
    """Load safetensors leaves back into ``template``'s JAX pytree structure."""
    leaves, treedef = jax.tree.flatten(template)
    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
        loaded = []
        for i, ref_leaf in enumerate(leaves):
            key = f"p{i:04d}"
            arr = jnp.asarray(f.get_tensor(key))
            if arr.shape != ref_leaf.shape:
                raise ValueError(f"checkpoint leaf {key} shape {arr.shape} != template {ref_leaf.shape}")
            loaded.append(arr)
    return jax.tree.unflatten(treedef, loaded), meta
