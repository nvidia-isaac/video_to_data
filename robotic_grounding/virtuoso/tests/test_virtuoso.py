# SPDX-FileCopyrightText: 2026 Human2Sim contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for standalone Virtuoso (replay, control parity, autodiff, task loader, batch export)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from virtuoso.control import TargetDelayQueue, build_control_params, command_jax, command_np
from virtuoso.export.rollouts import export_rollouts
from virtuoso.rl.replay import EpisodeSafeReplay
from virtuoso.rl.trainer import train
from virtuoso.schema import (
    ControlConfig,
    ControlParams,
    ReferenceData,
    ResetNoiseSpec,
    SimState,
    SimStep,
    TrainingConfig,
)
from virtuoso.sim.mujoco_warp import tip_positions_jax, tip_positions_np
from virtuoso.sim.protocol import SimBackend
from virtuoso.tasks import DEFAULT_VEGA_JOINT_NAMES, load_motion_v1_task
from virtuoso.world_model import dynamics as m


class ToyBackend:
    """Minimal SimBackend test double with zero physics-engine overhead."""

    def __init__(self, num_envs: int = 2) -> None:
        self.num_envs = num_envs
        self.dt = 0.05
        self.joint_names = tuple(f"q{i}" for i in range(58))
        self.object_names = ("box",)
        self.metadata = {
            "algorithm": "virtuoso_v1",
            "sim_backend": "toy",
            "control_sha256": "toy-control",
            "reference_control_sha256": "toy-ref-control",
            "fps": 20,
            "joints": json.dumps(self.joint_names),
            "objects": json.dumps(self.object_names),
        }
        q = np.repeat(np.arange(6, dtype=np.float32)[:, None] / 100.0, 58, axis=1)
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(q), 1))
        self.reference = ReferenceData(q=q, drive=q, tips=q[:, :30], pos=q[:, :3], quat=quat)
        ones = np.ones(58, dtype=np.float32)
        self.control = ControlParams(
            input_scale=10.0 * ones,
            scale=0.1 * ones,
            clip=ones,
            ema=0.3,
            final_ema=0.75 * ones,
            lower=-ones,
            upper=ones,
        )
        self.q = np.zeros((num_envs, 58), dtype=np.float32)
        self.t = np.zeros(num_envs, dtype=np.int32)
        self.fail = False
        self.rng = np.random.default_rng(7)

    def _state(self) -> SimState:
        q = self.q.copy()
        return SimState(
            q=q,
            v=np.zeros_like(q),
            tips=q[:, :30].copy(),
            pos=q[:, :3].copy(),
            quat=self.reference.quat[self.t].copy(),
            twist=np.zeros((self.num_envs, 6), dtype=np.float32),
            filtered=np.zeros_like(q),
            target=q.copy(),
        )

    def reset(
        self,
        env_mask: np.ndarray | None = None,
        *,
        first: bool = False,
        frame_ids: np.ndarray | None = None,
        init_noise: ResetNoiseSpec | None = None,
    ) -> tuple[SimState, np.ndarray]:
        mask = np.ones(self.num_envs, dtype=bool) if env_mask is None else np.asarray(env_mask, dtype=bool)
        self.q[mask] = 0.0
        if init_noise is not None and init_noise.enabled:
            self.q[mask] += self.rng.uniform(
                -init_noise.arm_noise_rad,
                init_noise.arm_noise_rad,
                size=(int(mask.sum()), 58),
            ).astype(np.float32)
        self.t[mask] = 0 if frame_ids is None else frame_ids[mask]
        return self._state(), self.t.copy()

    def step(self, action) -> SimStep:
        self.q = (self.q + 0.01 + 0.005 * np.asarray(action, dtype=np.float32)).astype(np.float32)
        trunc = self.t == 5
        self.t[~trunc] += 1
        return SimStep(
            state=self._state(),
            applied_target=(1.0 + self.q).astype(np.float32),
            terminated=np.full(self.num_envs, self.fail, dtype=bool),
            truncated=trunc,
        )

    def close(self) -> None:
        pass


def test_no_flash_chord_imports():
    """Virtuoso core must never import flash_chord."""
    assert isinstance(ToyBackend(), SimBackend)
    assert not any(name == "flash_chord" or name.startswith("flash_chord.") for name in sys.modules)


@pytest.mark.parametrize("on_device", [False, True])
def test_replay_wrap_and_episode_masking(on_device: bool):
    replay = EpisodeSafeReplay(4, on_device=on_device)
    for i in range(7):
        t = np.array([i, i + 100], dtype=np.int32)
        replay.append(t, t, t, t + 1, np.array([i == 4, i == 3]))
    batch = replay.sample(np.random.default_rng(1), 50, 4)
    frame = np.asarray(batch.frame)
    valid = np.asarray(batch.valid)
    assert set(frame[0].tolist()) == {3, 103}
    np.testing.assert_array_equal(valid.sum(0), np.where(frame[0] == 3, 2, 1))
    np.testing.assert_array_equal(frame[-1], np.where(frame[0] == 3, 4, 103))


def test_td_lambda_boundary():
    rs = jnp.array([1.0, 2.0, 100.0])
    ds = jnp.array([0.5, 0.0, 0.5])
    v = jnp.array([3.0, 4.0, 5.0, 6.0])
    np.testing.assert_allclose(m.lambda_returns(rs, ds, v, 0.5), [2.5, 2.0, 103.0])


def test_tip_positions_np_and_jax_parity():
    body = np.array([[[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0]]], dtype=np.float32)
    offsets = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    pos_np = tip_positions_np(body, [0], offsets)
    pos_jax = np.asarray(tip_positions_jax(jnp.asarray(body), jnp.asarray([0]), jnp.asarray(offsets)))
    np.testing.assert_allclose(pos_np, [[[0.0, 2.0, 3.0]]], atol=1e-6)
    np.testing.assert_allclose(pos_jax, pos_np, atol=1e-6)


def test_control_jax_np_parity_and_delay_queue():
    cfg = ControlConfig()
    lower = -np.ones(58, dtype=np.float32)
    upper = np.ones(58, dtype=np.float32)
    ctrl = build_control_params(DEFAULT_VEGA_JOINT_NAMES, lower, upper, cfg)
    ctrl_jax = jax.device_put(ctrl)
    rng = np.random.default_rng(8)
    filt_np = np.zeros((2, 58), dtype=np.float32)
    tgt_np = np.zeros((2, 58), dtype=np.float32)
    filt_j = jnp.zeros((2, 58), dtype=jnp.float32)
    tgt_j = jnp.zeros((2, 58), dtype=jnp.float32)

    for _ in range(10):
        act = rng.uniform(-1.2, 1.2, (2, 58)).astype(np.float32)
        drive = rng.uniform(-0.5, 0.5, (2, 58)).astype(np.float32)
        filt_np, tgt_np = command_np(filt_np, tgt_np, act, drive, ctrl)
        filt_j, tgt_j = command_jax(filt_j, tgt_j, jnp.asarray(act), jnp.asarray(drive), ctrl_jax)
        np.testing.assert_allclose(filt_np, np.asarray(filt_j), atol=1e-6)
        np.testing.assert_allclose(tgt_np, np.asarray(tgt_j), atol=1e-6)

    queue = TargetDelayQueue(num_envs=2, num_joints=3, delay_substeps=2)
    init = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float32)
    queue.reset(np.array([True, True]), init)
    t1 = np.array([[3.0, 3.0, 3.0], [4.0, 4.0, 4.0]], dtype=np.float32)
    t2 = np.array([[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]], dtype=np.float32)
    np.testing.assert_allclose(queue.push_and_pop(t1), init)
    np.testing.assert_allclose(queue.push_and_pop(t2), init)
    np.testing.assert_allclose(queue.push_and_pop(t2), t1)


def test_world_model_gradient_flow():
    sim = ToyBackend()
    s, t = sim.reset()
    ref, ctrl = jax.device_put((sim.reference, sim.control))
    a = 0.5 * jnp.ones_like(s.q)
    w, pi, vf = m.initialize(jax.random.PRNGKey(3), s, t, ref, 16)
    np.testing.assert_array_equal(m.act(pi, s, t, ref), np.zeros_like(s.q))
    g = m.at(ref, t + 1)
    grad = jax.grad(lambda u: m.predict(w, s, u, g, ctrl).pos.sum())(a)
    assert bool(jnp.isfinite(grad).all()) and float(jnp.linalg.norm(grad)) > 0.0
    actor_grad = jax.grad(m.actor_loss, has_aux=True)(pi, w, vf, s, t, ref, ctrl, 3, 0.98)[0]
    assert float(sum((p * p).sum() for p in jax.tree.leaves(actor_grad))) > 0.0


def test_training_and_single_plus_batched_export():
    sim = ToyBackend(num_envs=2)
    cfg = TrainingConfig(
        k=2,
        h=3,
        seed=4,
        width=16,
        capacity=6,
        batch=4,
        warmup=3,
        iterations=8,
        updates=1,
        noise=0.05,
        wm_lr=1e-3,
        actor_lr=1e-3,
        critic_lr=1e-3,
        log_interval=4,
        gpu_replay=False,
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt = train(sim, cfg, root / "train")
        s, t = sim.reset()
        _, template, _ = m.initialize(jax.random.PRNGKey(cfg.seed), s, t, sim.reference, cfg.width)
        params, meta = m.load_checkpoint(ckpt, template)
        assert meta["actor_updates"] == "5"
        assert not np.array_equal(np.asarray(template[-1][1]), np.asarray(params[-1][1]))

        contract = root / "contract.json"
        contract.write_text(
            json.dumps(
                {
                    "contract_id": "vega_sharpa_joint",
                    "schema_version": 1,
                    "fps": 20,
                    "joint_names": list(reversed(sim.joint_names)),
                    "source_terminations": ["timeout"],
                }
            ),
            encoding="utf-8",
        )

        # Single deterministic export
        out_single = root / "export_single"
        manifest = export_rollouts(ToyBackend(1), ckpt, contract, out_single)
        assert manifest["episode_count"] == 1
        assert manifest["source_successful_episode_count"] == 1
        with np.load(out_single / "episode_000000.npz") as ep:
            assert ep["object_pose"].shape == (6, 1, 7)
            assert ep["action_target"].shape == (6, 58)
            np.testing.assert_allclose(ep["joint_pos"][1:], ep["action_target"][:-1] - 1.0, atol=1e-6)

        # Batched multi-episode export with initial reset noise (for Stage 4 collection)
        out_batch = root / "export_batch"
        batch_manifest = export_rollouts(
            ToyBackend(2),
            ckpt,
            contract,
            out_batch,
            num_episodes=3,
            init_noise=ResetNoiseSpec(arm_noise_rad=0.02),
        )
        assert batch_manifest["episode_count"] == 3
        assert batch_manifest["source_successful_episode_count"] == 3
        assert len(list(out_batch.glob("episode_*.npz"))) == 3

        # Mismatch rejection & non-empty directory guard
        changed = ToyBackend(1)
        changed.metadata["reference_control_sha256"] = "other"
        with pytest.raises(ValueError, match="reference_control_sha256"):
            export_rollouts(changed, ckpt, contract, root / "mismatch")
        with pytest.raises(FileExistsError):
            export_rollouts(ToyBackend(1), ckpt, contract, out_single)


def test_load_motion_v1_task_resampling_and_static_scene():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        obj_urdf = root / "box.urdf"
        obj_urdf.write_text("<robot name='box'/>", encoding="utf-8")
        static_mesh = root / "scene_collision_mesh.obj"
        static_mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")

        # 31 frames at 30 Hz -> 1.0 s -> 21 frames at 20 Hz
        num_frames = 31
        src_names = list(reversed(DEFAULT_VEGA_JOINT_NAMES))
        joint_pos = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)[:, None] * np.ones((1, 58), dtype=np.float32)
        obj_pos = np.zeros((num_frames, 1, 3), dtype=np.float32)
        obj_pos[:, 0, 2] = np.linspace(0.8, 1.0, num_frames, dtype=np.float32)
        obj_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1, 1))

        part_dir = root / "sequence_id=demo_box" / "robot_name=vega_sharpa"
        part_dir.mkdir(parents=True)
        pq_path = part_dir / "data.parquet"
        table = pa.table(
            {
                "schema_version": ["motion_v1"],
                "motion_kind": ["single_robot"],
                "source_dataset": ["ego_recon"],
                "fps": [30.0],
                "coord_frame": ["robot_base_z_up"],
                "robot_joint_names": [src_names],
                "robot_joint_positions": [joint_pos.tolist()],
                "object_name": ["demo_box"],
                "object_body_names": [["demo_box"]],
                "object_mesh_paths": [[""]],
                "object_urdf_paths": [[str(obj_urdf)]],
                "object_body_position": [obj_pos.tolist()],
                "object_body_wxyz": [obj_quat.tolist()],
            }
        )
        pq.write_table(table, pq_path)

        task = load_motion_v1_task(part_dir, fps=20, motion_speed=1.0, static_collision_mesh=static_mesh)
        assert task.spec.task_id == "demo_box"
        assert task.spec.joint_names == DEFAULT_VEGA_JOINT_NAMES
        assert task.joint_pos.shape == (21, 58)
        assert task.object_pos.shape == (21, 1, 3)
        assert task.spec.scene.static_collision_mesh == static_mesh.resolve()
        assert not task.spec.scene.ground_plane
        np.testing.assert_allclose(task.object_pos[0, 0, 2], 0.8, atol=1e-5)
        np.testing.assert_allclose(task.object_pos[-1, 0, 2], 1.0, atol=1e-5)

        half_speed = load_motion_v1_task(part_dir, fps=20, motion_speed=0.5)
        assert half_speed.joint_pos.shape == (40, 58)

        archive = root / "fixed_scene.npz"
        with pytest.raises(FileNotFoundError, match="SimFoundry"):
            load_motion_v1_task(part_dir, simfoundry_scene=archive)
        np.savez(archive, metadata="{}")
        with pytest.raises(ValueError, match="mutually exclusive"):
            load_motion_v1_task(part_dir, static_collision_mesh=static_mesh, simfoundry_scene=archive)
        props = load_motion_v1_task(part_dir, simfoundry_scene=archive)
        assert props.spec.scene.simfoundry_scene == archive
        assert not props.spec.scene.ground_plane and not props.spec.scene.ground_at_object_start
        assert len(props.spec.objects) == 1
