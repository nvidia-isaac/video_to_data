# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Small JAX reference implementation. All quaternion fields use wxyz."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


class State(NamedTuple):
    q: jax.Array
    v: jax.Array
    tips: jax.Array
    pos: jax.Array
    quat: jax.Array
    twist: jax.Array
    filtered: jax.Array
    target: jax.Array


class Reference(NamedTuple):
    q: jax.Array
    drive: jax.Array
    tips: jax.Array
    pos: jax.Array
    quat: jax.Array


class Control(NamedTuple):
    input_scale: jax.Array
    scale: jax.Array
    clip: jax.Array
    ema: float
    final_ema: jax.Array
    lower: jax.Array
    upper: jax.Array


class Batch(NamedTuple):
    state: State
    frame: jax.Array
    action: jax.Array
    next_state: State
    valid: jax.Array


def cat(*xs):
    return jnp.concatenate(xs, axis=-1)


def unit(x):
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x**2, axis=-1, keepdims=True), 1e-10))


def align(q, base):
    return jnp.where(jnp.sum(q * base, -1, keepdims=True) < 0, -q, q)


def at(table, t):
    return jax.tree.map(lambda x: x[jnp.minimum(t, x.shape[0] - 1)], table)


def command(s, a, g, c):
    # Same normalized/rational -> residual EMA -> clamp -> target EMA as Vega.
    a = jnp.clip(a, -1.0, 1.0)
    mapped = a / (1.0 - jnp.abs(a) + jnp.abs(a) / c.input_scale)
    filtered = jnp.clip(c.ema * s.filtered + (1 - c.ema) * mapped * c.scale, -c.clip, c.clip)
    absolute = jnp.clip(g.drive + filtered, c.lower, c.upper)
    return filtered, c.final_ema * s.target + (1.0 - c.final_ema) * absolute


def mlp(key, n, width, out, last_scale):
    sizes = (n, width, width, out)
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


def apply(params, x):
    for w, b in params[:-1]:
        x = jax.nn.silu(x @ w + b)
    return x @ params[-1][0] + params[-1][1]


def object_inputs(s):
    rel = s.tips.reshape((-1, 10, 3)) - s.pos[:, None, :]
    # Absolute position distinguishes the support surface from a free-space grasp.
    return cat(s.pos, s.quat, s.twist / 3.0, 5 * rel.reshape((-1, 30)))


def robot_inputs(s, target):
    return cat(
        s.q,
        s.v / 3.0,
        s.tips,
        5 * (target - s.q),
        10 * (target - s.target),
        object_inputs(s),
    )


def features(s, t, ref):
    def delta(g):
        return cat(
            4 * (g.q - s.q),
            10 * (g.tips - s.tips),
            20 * (g.pos - s.pos),
            align(g.quat, s.quat) - s.quat,
        )

    return cat(robot_inputs(s, s.target), s.filtered, delta(at(ref, t)), delta(at(ref, t + 4)))


def initialize(key, s, t, ref, width):
    a, b, c, d = jax.random.split(key, 4)
    n = s.q.shape[-1]
    nf = features(s, t, ref).shape[-1]
    world = (
        mlp(a, robot_inputs(s, s.target).shape[-1], width, 2 * n + 30, 0.1),
        mlp(b, object_inputs(s).shape[-1] + 30, width, 13, 0.1),
    )
    # Start at the reference drive so untrained residuals cannot disrupt the grasp.
    return world, mlp(c, nf, width, n, 0.0), mlp(d, nf, width, 1, 0.1)


def predict(world, s, a, g, ctrl):
    filt, target = command(s, a, g, ctrl)
    n = s.q.shape[-1]
    dq, v, dtip = jnp.split(apply(world[0], robot_inputs(s, target)), (n, 2 * n), axis=-1)
    # The object network depends on the predicted motion of all ten fingertips.
    dp, dr, twist = jnp.split(apply(world[1], cat(object_inputs(s), dtip)), (3, 7), axis=-1)
    return State(
        s.q + 0.05 * dq,
        2 * v,
        s.tips + 0.02 * dtip,
        s.pos + 0.01 * dp,
        unit(s.quat + 0.08 * dr),
        2 * twist,
        filt,
        target,
    )


def mse(x):
    return jnp.mean(x**2, axis=-1)


def prediction_error(s, y):
    return (
        mse((s.q - y.q) / 0.05)
        + mse((s.v - y.v) / 2)
        + mse((s.tips - y.tips) / 0.02)
        + 2 * mse((s.pos - y.pos) / 0.01)
        + mse((align(s.quat, y.quat) - y.quat) / 0.08)
        + mse((s.twist - y.twist) / 2)
    )


def world_loss(world, batch, ref, ctrl):
    def step(s, item):
        t, a, y = item
        pred = predict(world, s, a, at(ref, t), ctrl)
        return pred, prediction_error(pred, y)

    start = jax.tree.map(lambda x: x[0], batch.state)
    _, err = jax.lax.scan(step, start, (batch.frame, batch.action, batch.next_state))
    return jnp.sum(jnp.where(batch.valid, err, 0.0)) / jnp.maximum(batch.valid.sum(), 1)


def reward(s, nxt, a, goal):
    # The simulator compares the post-step state with the command at frame t.
    pos = mse((nxt.pos - goal.pos) / 0.03)
    rot = 1 - jnp.square(jnp.sum(nxt.quat * goal.quat, axis=-1))
    hand = mse((nxt.tips - goal.tips) / 0.03)
    joint = mse((nxt.q - goal.q) / 0.2)
    rate = mse((nxt.target - s.target) / 0.1)
    return -(jnp.log1p(pos) + 2 * rot + 0.3 * jnp.log1p(hand) + 0.1 * joint + 0.02 * rate + 0.05 * mse(a))


def act(actor, s, t, ref):
    return jnp.tanh(apply(actor, features(s, t, ref)))


def actor_loss(actor, world, critic, start, t0, ref, ctrl, horizon, gamma):
    def step(s, i):
        t = t0 + i
        x = features(s, t, ref)
        a = jnp.tanh(apply(actor, x))
        g = at(ref, t)
        y = predict(world, s, a, g, ctrl)
        live = t < ref.q.shape[0]
        nxt = jax.tree.map(lambda u, v: jnp.where(live[:, None], u, v), y, s)
        r = jnp.where(live, reward(s, nxt, a, g), 0.0)
        disc = gamma * (t + 1 < ref.q.shape[0])
        return nxt, (x, r, disc, live)

    final, (xs, rs, ds, live) = jax.lax.scan(step, start, jnp.arange(horizon))
    last = features(final, t0 + horizon, ref)
    # Differentiate through V(s_H) and the learned dynamics w.r.t. actor only.
    boot = apply(critic, last)[..., 0]
    weights = jnp.cumprod(cat_time(jnp.ones_like(ds[:1]), ds), axis=0)
    objective = (weights[:-1] * rs).sum(0) + weights[-1] * boot
    return -objective.mean(), (cat_time(xs, last[None]), rs, ds, live)


def cat_time(x, y):
    return jnp.concatenate((x, y), axis=0)


def lambda_returns(rs, ds, values, lam):
    def backup(tail, row):
        r, d, vn = row
        target = r + d * ((1 - lam) * vn + lam * tail)
        return target, target

    return jax.lax.scan(backup, values[-1], (rs, ds, values[1:]), reverse=True)[1]


def critic_loss(critic, trajectory, lam):
    xs, rs, ds, live = trajectory
    values = apply(critic, xs)[..., 0]
    targets = jax.lax.stop_gradient(lambda_returns(rs, ds, values, lam))
    loss = optax.huber_loss(values[:-1], targets)
    return jnp.sum(jnp.where(live, loss, 0.0)) / jnp.maximum(live.sum(), 1)


def make_updates(cfg):
    def optimizer(lr):
        return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))

    wm, pi, vf = map(optimizer, (cfg.wm_lr, cfg.actor_lr, cfg.critic_lr))

    def update(tx, state, grads):
        params, opt = state
        delta, opt = tx.update(grads, opt, params)
        return optax.apply_updates(params, delta), opt

    @jax.jit
    def fit(w, batch, ref, ctrl):
        loss, grad = jax.value_and_grad(world_loss)(w[0], batch, ref, ctrl)
        return update(wm, w, grad), loss

    @jax.jit
    def improve(a, v, w, start, frame, ref, ctrl):
        (loss, traj), grad = jax.value_and_grad(actor_loss, has_aux=True)(
            a[0], w, v[0], start, frame, ref, ctrl, cfg.h, cfg.gamma
        )
        vl, vg = jax.value_and_grad(critic_loss)(v[0], jax.lax.stop_gradient(traj), cfg.lam)
        return update(pi, a, grad), update(vf, v, vg), (loss, vl, optax.tree.norm(grad))

    return (wm, pi, vf), fit, improve
