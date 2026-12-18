# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""FlashCHORD adapter. Snapshot before resetting a finished world."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from .model import Control, Reference, State


def tip_positions(body, ids, offsets):
    selected = body[:, ids]
    xyz, w = selected[..., 3:6], selected[..., 6:]
    cross = np.cross(xyz, offsets)
    return selected[..., :3] + offsets + 2 * (w * cross + np.cross(xyz, cross))


def as_float(x):
    return np.asarray(x, dtype=np.float32).copy()


class Vega:
    def __init__(self, env, config):
        from flash_chord.training.environment import WarpRLEnv

        self.env = env
        self.vector = WarpRLEnv(env, publish_diagnostics=False, publish_step_metrics=False)
        self.n = env.world_count
        scene, ref, a = env.scene, env.reference, env.action
        robot = scene.robot_reference
        sel = a.selection
        self.names = tuple(sel.names)
        self.objects = tuple(ref.object_body_names())
        if (
            len(self.names) != 58
            or len(set(self.names)) != 58
            or len(self.objects) != 1
            or len(env.command.layout.body_ids) != 1
            or ref.object_articulation().shape[-1] != 0
        ):
            raise ValueError("expected Vega with 58 scalar joints and one free rigid body")
        if (
            env.config.auto_reset
            or env.config.voc_scale
            or env.config.reset.voc_decay_steps
            or a.input_mapping != "rational"
            or a.final_target_mode != "ema"
            or not a.clip_to_joint_limits
            or abs(env.frame_dt - 0.05) > 1e-6
        ):
            raise ValueError("use the unassisted 20 Hz Vega recipe with manual reset, rational mapping and target EMA")
        self.obj_id = env.command.layout.body_ids[0]
        self.qids, self.dofs = list(sel.q_ids), list(sel.dof_ids)
        sides = ("right", "left")
        tips = [f for side in sides for f in scene.layout.hand(side).fingertip_frames]
        if len(tips) != 10:
            raise ValueError("ten semantic fingertips are required")
        self.ids = [f.body_id for f in tips]
        self.offsets = as_float([f.body_to_frame_pos for f in tips])
        self.reference = Reference(
            *map(
                as_float,
                (
                    robot.joint_q[:, self.qids],
                    robot.joint_target[:, self.dofs],
                    np.concatenate([robot.hand(side).fingertip_pos_w for side in sides], 1).reshape(-1, 30),
                    ref.object_body_pos_w()[:, 0],
                    ref.object_body_quat_w()[:, 0],
                ),
            )
        )
        self.control = Control(
            *map(
                as_float,
                (
                    a.input_scale.numpy(),
                    a.scale.numpy(),
                    a.clip.numpy(),
                    a.ema,
                    a.final_target_ema.numpy(),
                    a.joint_limit_lower.numpy().reshape(self.n, -1)[0, self.dofs],
                    a.joint_limit_upper.numpy().reshape(self.n, -1)[0, self.dofs],
                ),
            )
        )
        digest = hashlib.sha256()
        for x in (*self.reference, *self.control):
            digest.update(x.tobytes())
        dynamics = {key: config[key] for key in ("action", "embodiment", "sim", "collision", "env")}
        dynamics["scene"] = {k: v for k, v in config["scene"].items() if k != "world_count"}
        digest.update(json.dumps(dynamics, sort_keys=True).encode())
        self.metadata = {
            "algorithm": "virtuoso_vega_v1",
            "reference_control_sha256": digest.hexdigest(),
            "joints": json.dumps(self.names),
            "objects": json.dumps(self.objects),
            "fps": 20,
            "resolved_config_json": json.dumps(config, sort_keys=True),
        }

    def read(self):
        # Warp owns mutable buffers. Host copies also make the reset boundary explicit.
        e, n = self.env, self.n
        q = e.state_0.joint_q.numpy().reshape(n, -1)[:, self.qids]
        v = e.state_0.joint_qd.numpy().reshape(n, -1)[:, self.dofs]
        body = e.state_0.body_q.numpy().reshape(n, -1, 7)
        obj = body[:, self.obj_id]
        twist = e.state_0.body_qd.numpy().reshape(n, -1, 6)[:, self.obj_id]
        tips = tip_positions(body, self.ids, self.offsets).reshape(n, 30)
        t = e.timestep.numpy().astype(np.int32, copy=True)
        filt = e.action.filtered_action.numpy().reshape(n, -1)
        target = np.where(
            e.action.rate_initialized.numpy()[:, None] != 0,
            e.action.processed_target.numpy().reshape(n, -1),
            self.reference.drive[t],
        )
        state = State(
            *map(
                as_float,
                (q, v, tips, obj[:, :3], obj[:, [6, 3, 4, 5]], twist, filt, target),
            )
        )
        if not all(np.isfinite(x).all() for x in state):
            raise FloatingPointError("non-finite simulator state")
        return state, t

    def reset(self, mask=None, first=False):
        import warp as wp

        reset_mask = None if mask is None else wp.array(mask.astype(np.int32), dtype=wp.int32, device=self.env.device)
        self.env.reset(frame_id=0 if first else None, reset_mask=reset_mask)
        return self.read()

    def step(self, action):
        data = self.vector.step(jnp.asarray(action, dtype=jnp.float32))
        term, trunc = (np.array(x, dtype=bool, copy=True) for x in jax.device_get((data.terminated, data.truncated)))
        state, _ = self.read()
        # The last physics substep can differ from the raw policy output or the initial substep.
        applied = self.env.control.joint_target_pos.numpy().reshape(self.n, -1)[:, self.dofs]
        return state, term, trunc, as_float(applied)


def build_vega(cfg):
    """Build a fresh simulator in the caller’s Warp device scope."""
    from flash_chord.configuration import instantiate_typed, resolved_dict
    from flash_chord.embodiments.base import Embodiment
    from flash_chord.envs.rl import RLEnv, RLEnvConfig
    from flash_chord.scene.collision import CollisionPolicy
    from flash_chord.scene.setup import setup_scene

    settings = instantiate_typed(cfg.env, RLEnvConfig)
    setup = setup_scene(
        **resolved_dict(cfg.task),
        **resolved_dict(cfg.scene),
        control_fps=settings.sim.fps,
        embodiment=instantiate_typed(cfg.embodiment, Embodiment),
        collision=instantiate_typed(cfg.collision, CollisionPolicy),
    )
    return Vega(RLEnv(setup.scene, setup.reference, config=settings), resolved_dict(cfg))
