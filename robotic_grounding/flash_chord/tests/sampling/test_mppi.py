# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for FlashCHORD Annealed Sampling-MPC (MPPI), Physics Gate, and export."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from flash_chord.sampling.config import (
    AugmentationConfig,
    MPPIConfig,
    PerturbationConfig,
    PhysicsGateConfig,
)
from flash_chord.sampling.export import (
    export_refined_parquet,
    generate_augmentation_variants,
)
from flash_chord.sampling.mppi import (
    AnnealedMPPIOptimizer,
    FlashChordMPPIRefiner,
    classify_physics_gate,
    compute_mppe_cm,
)
from flash_chord.sampling.perturbation import sample_object_wrenches


def test_annealing_and_voc_schedules() -> None:
    cfg = MPPIConfig(
        horizon=8,
        num_iterations=5,
        sigma_init=0.4,
        sigma_final=0.05,
        voc_schedule=(1.0, 0.5, 0.0),
        perturbation=PerturbationConfig(force_std_n=0.5, start_iteration_fraction=0.5),
    )
    opt = AnnealedMPPIOptimizer(cfg)

    sigmas = [opt.sigma_for_iteration(i) for i in range(5)]
    assert sigmas[0] == pytest.approx(0.4)
    assert sigmas[-1] == pytest.approx(0.05)
    assert all(a > b for a, b in itertools.pairwise(sigmas))

    vocs = [opt.voc_for_iteration(i) for i in range(5)]
    assert vocs == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])

    # Perturbation activates only in the second half of iterations (Do as I Do pattern).
    assert [opt.perturbation_active(i) for i in range(5)] == [False, False, True, True, True]


def test_mppi_sampling_elitism_and_temporal_smoothing() -> None:
    cfg = MPPIConfig(horizon=12, sigma_init=0.2, sigma_final=0.05, temporal_smoothing=0.7, action_clip=0.8)
    opt = AnnealedMPPIOptimizer(cfg)
    rng = np.random.default_rng(42)

    mean = np.full((12, 4), 0.1, dtype=np.float32)
    samples = opt.sample_action_sequences(mean, sigma=0.2, num_samples=512, rng=rng)
    assert samples.shape == (512, 12, 4)
    np.testing.assert_allclose(samples[0], mean)
    assert np.all(np.abs(samples) <= 0.8 + 1e-6)

    # Check AR(1) lag-1 autocorrelation is positive and near rho=0.7.
    centered = samples[1:] - mean[None, :, :]
    corr = np.corrcoef(centered[:, :-1, :].ravel(), centered[:, 1:, :].ravel())[0, 1]
    assert corr > 0.55


def test_cvar_risk_sensitive_aggregation() -> None:
    cfg = MPPIConfig(cvar_alpha=0.25)
    opt = AnnealedMPPIOptimizer(cfg)

    # Candidate 0: fragile (3 high returns, 1 catastrophic drop -> mean=7.5, CVaR_25% = 0.0)
    # Candidate 1: robust (consistent moderate returns -> mean=6.0, CVaR_25% = 5.5)
    returns = np.array([10.0, 10.0, 10.0, 0.0, 6.5, 6.0, 6.0, 5.5])
    agg = opt.aggregate_cohort_returns(returns, group_size=4)
    assert agg[1] > agg[0]
    assert agg[0] == pytest.approx(0.0)
    assert agg[1] == pytest.approx(5.5)


def test_sample_object_wrenches_clipping_and_determinism() -> None:
    cfg = PerturbationConfig(
        force_std_n=10.0, torque_std_nm=2.0, apply_probability=0.5, max_force_n=3.0, max_torque_nm=0.15
    )
    f1, t1 = sample_object_wrenches(32, 2, cfg, np.random.default_rng(7))
    f2, t2 = sample_object_wrenches(32, 2, cfg, np.random.default_rng(7))
    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(t1, t2)
    assert f1.shape == (64, 3)
    assert np.abs(f1).max() <= 3.0 + 1e-6
    assert np.abs(t1).max() <= 0.15 + 1e-6
    # Some entries masked out by apply_probability=0.5
    zero_rows = np.all(f1 == 0.0, axis=1)
    assert 0.2 < zero_rows.mean() < 0.8


def test_physics_gate_classification_tiers() -> None:
    cfg = PhysicsGateConfig(
        tier_a_max_mppe_cm=8.0,
        tier_a_min_completion=0.95,
        tier_a_min_perturbed_survival=0.85,
        tier_b_max_mppe_cm=20.0,
        tier_b_min_completion=0.50,
    )
    rep_a = classify_physics_gate(
        mean_mppe_cm=3.5, completion_ratio=1.0, perturbed_survival_ratio=0.95, nominal_return=50.0, config=cfg
    )
    assert rep_a.tier == "A"

    # Fragile grasp: passes nominal tracking but drops under force perturbations -> demoted to Tier B.
    rep_b_fragile = classify_physics_gate(
        mean_mppe_cm=3.5, completion_ratio=1.0, perturbed_survival_ratio=0.40, nominal_return=50.0, config=cfg
    )
    assert rep_b_fragile.tier == "B"
    assert any("perturbed survival" in r for r in rep_b_fragile.reasons)

    # Bad drop -> Tier C.
    rep_c = classify_physics_gate(
        mean_mppe_cm=35.0, completion_ratio=0.25, perturbed_survival_ratio=0.0, nominal_return=-10.0, config=cfg
    )
    assert rep_c.tier == "C"


def test_compute_mppe_cm_exact() -> None:
    T, B = 5, 1
    ref_p = np.zeros((T, B, 3), dtype=np.float32)
    ref_q = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, B, 1))
    assert compute_mppe_cm(ref_p, ref_q, ref_p, ref_q) == pytest.approx(0.0, abs=1e-9)

    # Pure 4 cm translation along X -> exact 4.0 cm MPPE
    shifted_p = ref_p.copy()
    shifted_p[:, :, 0] = 0.04
    assert compute_mppe_cm(shifted_p, ref_q, ref_p, ref_q) == pytest.approx(4.0, abs=1e-5)


@dataclass
class _AnalyticalSnapshot:
    obj_pos: np.ndarray
    robot_q: np.ndarray
    t: int


class _AnalyticalGraspBackend:
    """Analytical physics backend with gravity, VOC assist, and external force perturbations.

    Without residual action (``action=0``), gravity pulls the object downward by 0.015 m/step
    so open-loop zero-action replay drops the object (>15 cm -> terminates -> Tier C).
    A positive compensating residual action holds the object on the moving reference trajectory
    and resists external force perturbations.
    """

    def __init__(self, *, world_count: int = 128, num_frames: int = 18) -> None:
        self.world_count = world_count
        self.action_dim = 3
        self.num_frames = num_frames
        self.num_objects = 1
        t = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)
        self._ref_pos = np.stack([0.05 * t, np.zeros_like(t), 0.10 * t], axis=-1)[:, None, :]
        self._ref_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1, 1))
        self._obj_pos = np.zeros((world_count, 3), dtype=np.float64)
        self._robot_q = np.zeros((world_count, 6), dtype=np.float64)
        self._t = 0

    def reset_all(self, frame_id: int = 0) -> None:
        self._t = int(frame_id)
        self._obj_pos[:] = self._ref_pos[self._t, 0]
        self._robot_q[:] = 0.0

    def snapshot_world0(self) -> _AnalyticalSnapshot:
        return _AnalyticalSnapshot(
            obj_pos=self._obj_pos[0].copy(),
            robot_q=self._robot_q[0].copy(),
            t=self._t,
        )

    def restore_all_from_snapshot(self, snapshot: _AnalyticalSnapshot) -> None:
        self._obj_pos[:] = snapshot.obj_pos[None, :]
        self._robot_q[:] = snapshot.robot_q[None, :]
        self._t = snapshot.t

    def step_batch(
        self,
        actions: np.ndarray,
        *,
        voc_scale: float,
        ext_forces: np.ndarray | None = None,
        ext_torques: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del ext_torques
        next_t = min(self._t + 1, self.num_frames - 1)
        target = self._ref_pos[next_t, 0]

        # Dynamics: gravity pulls down (-0.015 z), action moves object by 0.03*action,
        # VOC pulls toward target, external force pushes proportionally.
        gravity = np.array([0.0, 0.0, -0.015], dtype=np.float64)
        delta = gravity[None, :] + 0.03 * np.asarray(actions, dtype=np.float64)
        if voc_scale > 0.0:
            delta += voc_scale * 0.8 * (target[None, :] - self._obj_pos)
        if ext_forces is not None:
            delta += 0.004 * np.asarray(ext_forces, dtype=np.float64)

        self._obj_pos = self._obj_pos + delta
        self._robot_q[:, :3] = self._obj_pos
        self._robot_q[:, 3:] = actions
        self._t = next_t

        err = np.linalg.norm(self._obj_pos - target[None, :], axis=-1)
        terminated = err > 0.12
        scores = np.exp(-20.0 * err) - 0.02 * np.sum(actions * actions, axis=-1) - 5.0 * terminated
        return scores, terminated

    def read_world0_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self._robot_q[0].astype(np.float32).copy(),
            self._obj_pos[0:1].astype(np.float32).copy(),
            self._ref_quat[self._t].copy(),
        )

    def reference_object_poses_w(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ref_pos.copy(), self._ref_quat.copy()


def test_mppi_refiner_upgrades_failing_zero_action_to_tier_a() -> None:
    backend = _AnalyticalGraspBackend(world_count=128, num_frames=18)
    cfg = MPPIConfig(
        horizon=6,
        num_iterations=5,
        sigma_init=0.45,
        sigma_final=0.05,
        temperature=0.15,
        voc_schedule=(1.0, 0.5, 0.2, 0.0, 0.0),
        perturbation=PerturbationConfig(force_std_n=0.4, torque_std_nm=0.0, apply_probability=0.5),
        seed=123,
    )
    refiner = FlashChordMPPIRefiner(backend, cfg)

    # Zero-residual baseline drops object under gravity -> Tier C.
    baseline = refiner.verify_and_package(np.zeros((18, 3), dtype=np.float32))
    assert baseline.gate.tier == "C"
    assert baseline.gate.mean_mppe_cm > 8.0

    # Annealed MPPI discovers compensating residual trajectory -> Tier A!
    refined = refiner.refine()
    assert refined.gate.tier == "A"
    assert refined.gate.mean_mppe_cm < 3.0
    assert refined.gate.completion_ratio == pytest.approx(1.0)
    assert refined.gate.perturbed_survival_ratio >= 0.85


def test_augmentation_variants_and_parquet_export_roundtrip(tmp_path: Path) -> None:
    aug_cfg = AugmentationConfig(
        num_variants=4,
        object_scale_range=(0.85, 1.15),
        contact_friction_range=(0.6, 1.4),
        mass_scale_range=(0.7, 1.3),
        root_xy_jitter_m=0.02,
        seed=9,
    )
    variants = generate_augmentation_variants(aug_cfg)
    assert len(variants) == 4
    for v in variants:
        assert 0.85 <= v.object_scale <= 1.15
        assert 0.6 <= v.contact_friction <= 1.4
        assert 0.7 <= v.mass_scale <= 1.3
        assert abs(v.root_xy_offset_m[0]) <= 0.02
        assert abs(v.root_xy_offset_m[1]) <= 0.02

    # Build a synthetic single-row motion_v1 Parquet and round-trip export_refined_parquet.
    T = 10
    src_parquet = tmp_path / "src.parquet"
    schema = pa.schema(
        [
            ("sequence_id", pa.string()),
            ("fps", pa.float32()),
            ("robot_joint_positions", pa.list_(pa.list_(pa.float32()))),
            ("object_body_position", pa.list_(pa.list_(pa.list_(pa.float32(), 3)))),
            ("object_body_wxyz", pa.list_(pa.list_(pa.list_(pa.float32(), 4)))),
        ]
    )
    table = pa.Table.from_arrays(
        [
            pa.array(["demo_01"], type=pa.string()),
            pa.array([30.0], type=pa.float32()),
            pa.array([np.zeros((T, 6), dtype=np.float32).tolist()], type=pa.list_(pa.list_(pa.float32()))),
            pa.array([np.zeros((T, 1, 3), dtype=np.float32).tolist()], type=pa.list_(pa.list_(pa.list_(pa.float32(), 3)))),
            pa.array([np.tile([1.0, 0.0, 0.0, 0.0], (T, 1, 1)).astype(np.float32).tolist()], type=pa.list_(pa.list_(pa.list_(pa.float32(), 4)))),
        ],
        schema=schema,
    )
    pq.write_table(table, src_parquet)

    backend = _AnalyticalGraspBackend(world_count=64, num_frames=12)
    refiner = FlashChordMPPIRefiner(
        backend,
        MPPIConfig(horizon=4, num_iterations=3, voc_schedule=(0.5, 0.0, 0.0), seed=1),
    )
    res = refiner.refine()

    out_dir = tmp_path / "exported"
    paths = export_refined_parquet(src_parquet, out_dir, res, control_fps=50.0, variant=variants[0])
    assert paths["parquet"].exists()
    assert paths["actions"].exists()
    assert paths["gate"].exists()

    reloaded = pq.read_table(paths["parquet"])
    assert reloaded.num_rows == 1
    assert reloaded["fps"][0].as_py() == pytest.approx(50.0)
    assert len(reloaded["robot_joint_positions"][0].as_py()) == 12
    assert len(reloaded["object_body_position"][0].as_py()) == 12

    gate_json = json.loads(paths["gate"].read_text())
    assert gate_json["gate"]["tier"] in ("A", "B", "C")
    assert gate_json["augmentation_variant"]["variant_id"] == 0
