# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks. Toy tracks exercise reset, autodiff and the file boundary only."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from flash_chord.training.checkpoint import load_checkpoint
from flash_chord.training.virtuoso import model as m
from flash_chord.training.virtuoso.export import export
from flash_chord.training.virtuoso.runner import Replay, train
from flash_chord.training.virtuoso.vega import tip_positions


class Toy:
    def __init__(self, n=2):
        self.n = n
        self.names = tuple(f"q{i}" for i in range(58))
        self.objects = ("box",)
        self.metadata = {
            "algorithm": "toy",
            "reference_control_sha256": "test",
            "fps": 20,
            "joints": json.dumps(self.names),
            "objects": json.dumps(self.objects),
        }
        q = np.repeat(np.arange(6, dtype="f")[:, None] / 100, 58, axis=1)
        self.reference = m.Reference(q, q, q[:, :30], q[:, :3], np.tile(np.eye(4, dtype="f")[0], (len(q), 1)))
        x = np.ones(58, "f")
        self.control = m.Control(10 * x, 0.1 * x, x, 0.3, 0.75 * x, -x, x)
        self.q = np.zeros((n, 58), "f")
        self.t = np.zeros(n, "i")
        self.fail = False

    def read(self):
        q = self.q.copy()
        return m.State(
            q,
            0 * q,
            q[:, :30],
            q[:, :3],
            self.reference.quat[self.t],
            0 * q[:, :6],
            0 * q,
            q,
        )

    def reset(self, mask=None, first=False):
        mask = np.ones(self.n, bool) if mask is None else mask
        self.q[mask] = 0
        self.t[mask] = 0
        return self.read(), self.t.copy()

    def step(self, action):
        self.q += 0.01 + 0.005 * np.asarray(action)
        trunc = self.t == 5
        self.t[~trunc] += 1
        return self.read(), np.full(self.n, self.fail), trunc, 1 + self.q


class TestVirtuoso(unittest.TestCase):
    def test_replay_wrap_and_pad(self):
        r = Replay(4)
        for i in range(7):
            t = np.array([i, i + 100])
            r.append(t, t, t, t + 1, np.array([i == 4, i == 3]))
        b = r.sample(np.random.default_rng(1), 50, 4)
        self.assertEqual(set(b.frame[0]), {3, 103})
        np.testing.assert_array_equal(b.valid.sum(0), np.where(b.frame[0] == 3, 2, 1))
        np.testing.assert_array_equal(b.frame[-1], np.where(b.frame[0] == 3, 4, 103))

    def test_td_boundary(self):
        rs = jnp.array([1.0, 2.0, 100.0])
        ds = jnp.array([0.5, 0.0, 0.5])
        v = jnp.array([3.0, 4.0, 5.0, 6.0])
        np.testing.assert_allclose(m.lambda_returns(rs, ds, v, 0.5), [2.5, 2.0, 103.0])

    def test_frame_offset_xyzw(self):
        pos = tip_positions(
            np.array([[[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0]]]),
            [0],
            np.array([[1.0, 0.0, 0.0]]),
        )
        np.testing.assert_allclose(pos, [[[0.0, 2.0, 3.0]]])

    def test_control_and_gradient(self):
        sim = Toy()
        s, t = sim.reset()
        ref, ctrl = jax.device_put((sim.reference, sim.control))
        a = 0.5 * jnp.ones_like(s.q)
        _, target = m.command(s, a, m.at(ref, t), ctrl)
        np.testing.assert_allclose(target, 0.25 * 0.7 * 0.1 * 0.5 / 0.55, rtol=1e-6)
        w, pi, vf = m.initialize(jax.random.PRNGKey(3), s, t, ref, 16)
        np.testing.assert_array_equal(m.act(pi, s, t, ref), np.zeros_like(s.q))
        g = m.at(ref, t + 1)
        # Isolate the action -> robot -> object branch, excluding action costs.
        grad = jax.grad(lambda u: m.predict(w, s, u, g, ctrl).pos.sum())(a)
        self.assertTrue(jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0)
        d = jax.grad(m.actor_loss, has_aux=True)(pi, w, vf, s, t, ref, ctrl, 3, 0.98)[0]
        self.assertGreater(float(sum((p * p).sum() for p in jax.tree.leaves(d))), 0)

    def test_training_and_export(self):
        sim = Toy()
        cfg = SimpleNamespace(
            k=2,
            h=3,
            seed=4,
            width=16,
            capacity=6,
            batch=4,
            warmup=3,
            iterations=8,
            gamma=0.98,
            lam=0.95,
            noise=0.05,
            wm_lr=0.001,
            actor_lr=0.001,
            critic_lr=0.001,
            updates=1,
        )
        with tempfile.TemporaryDirectory() as d:
            ckpt = train(sim, cfg, d)
            s, t = sim.reset()
            _, actor, _ = m.initialize(jax.random.PRNGKey(cfg.seed), s, t, sim.reference, cfg.width)
            params, meta = load_checkpoint(ckpt, actor)
            self.assertEqual(meta["actor_updates"], "5")
            self.assertFalse(np.array_equal(actor[-1][1], params[-1][1]))
            c = Path(d) / "contract.json"
            c.write_text(
                json.dumps(
                    {
                        "contract_id": "vega_sharpa_joint",
                        "schema_version": 1,
                        "fps": 20,
                        "joint_names": list(reversed(sim.names)),
                        "source_terminations": ["timeout"],
                    }
                )
            )
            out = Path(d) / "export"
            result = export(Toy(1), ckpt, c, out)
            self.assertEqual(result["source_successful_episode_count"], 1)
            with np.load(out / "episode_000000.npz") as episode:
                self.assertEqual(episode["object_pose"].shape, (6, 1, 7))
                self.assertEqual(episode["action_target"].shape, (6, 58))
                np.testing.assert_allclose(
                    episode["joint_pos"][1:],
                    episode["action_target"][:-1] - 1,
                    atol=1e-6,
                )
            changed = Toy(1)
            changed.metadata["reference_control_sha256"] = "other geometry"
            with self.assertRaisesRegex(ValueError, "reference_control_sha256"):
                export(changed, ckpt, c, Path(d) / "mismatch")
            failed = Toy(1)
            failed.fail = True
            self.assertEqual(
                export(failed, ckpt, c, Path(d) / "failure")["source_successful_episode_count"],
                0,
            )
            with self.assertRaises(FileExistsError):
                export(Toy(1), ckpt, c, out)


def test_warp_control_matches_jax():
    """Compare the real FlashCHORD control kernel on CPU, with no robot assets."""
    import runpy

    import warp as wp

    from flash_chord.configuration import compose_config, instantiate_typed
    from flash_chord.envs.rl import RLEnvConfig

    fixture = Path(__file__).parents[1] / "runtime" / "test_joint_action.py"
    build_scene = runpy.run_path(str(fixture))["_build_scene"]
    cfg = compose_config("train_virtuoso", ["task.parquet='fixture.parquet'"])
    with wp.ScopedDevice("cpu"):
        scene = build_scene(wp)
        action = instantiate_typed(cfg.env, RLEnvConfig).action.build(scene)
        ids = list(action.selection.dof_ids)
        ctrl = m.Control(
            action.input_scale.numpy(),
            action.scale.numpy(),
            action.clip.numpy(),
            action.ema,
            action.final_target_ema.numpy(),
            action.joint_limit_lower.numpy().reshape(2, -1)[0, ids],
            action.joint_limit_upper.numpy().reshape(2, -1)[0, ids],
        )
        rng = np.random.default_rng(8)
        for i in range(12):
            t = np.array([i % 2, (i + 1) % 2], dtype=np.int32)
            goal = SimpleNamespace(drive=scene.robot_reference.joint_target[t][:, ids])
            if i == 0:
                st = SimpleNamespace(filtered=0.0, target=goal.drive)
            x = rng.uniform(-1.2, 1.2, (2, 6)).astype(np.float32)
            u, v = m.command(st, jnp.asarray(x), goal, ctrl)
            action.process(wp.array(x.ravel(), dtype=wp.float32), wp.array(t, dtype=wp.int32))
            np.testing.assert_allclose(action.filtered_action.numpy().reshape(2, -1), u, atol=3e-6)
            np.testing.assert_allclose(action.processed_target.numpy().reshape(2, -1), v, atol=3e-6)
            st = SimpleNamespace(filtered=u, target=v)


def test_unassisted_recipe():
    from flash_chord.configuration import compose_config, instantiate_typed
    from flash_chord.envs.rl import RLEnvConfig
    from flash_chord.scene.collision import CollisionPolicy

    cfg = compose_config("train_virtuoso")
    env = instantiate_typed(cfg.env, RLEnvConfig)
    collision = instantiate_typed(cfg.collision, CollisionPolicy)
    assert env.voc_scale == 0 and env.reset.voc_decay_steps == 0
    assert not env.auto_reset and env.sim.fps == 20
    assert collision.ground and collision.ground_at_object_start
    assert collision.robot_object_collision and not cfg.scene.decompose_objects
