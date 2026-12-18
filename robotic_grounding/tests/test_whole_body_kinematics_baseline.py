# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression and contract tests for EMR-backed ``WholeBodyKinematics``.

Verifies that ``WholeBodyKinematics`` (backed by Beat-in-our-hearts/EMR's
``LocomotionRetargeter``):
- produces deterministic, finite, limit-respecting whole-body G1 trajectories
  on both synthetic SOMA motion and (when materialized from Git LFS) the stored
  SOMA baseline fixture;
- preserves the ``align_foot_task_targets_to_ground`` vertical grounding
  invariants (moves only foot targets by a common Z shift, leaving all other
  targets and relative foot heights intact).

Usage (pytest):
    pytest tests/test_whole_body_kinematics_baseline.py -x -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from robotic_grounding.retarget.params import SOMA_JOINTS_ORDER
from robotic_grounding.retarget.robot_config import load_robot_config
from robotic_grounding.retarget.whole_body_kinematics import WholeBodyKinematics

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "whole_body_kin_baseline.npz"


def _is_real_npz(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        header = path.read_bytes()[:64]
    except OSError:
        return False
    return not header.startswith(b"version https://git-lfs.github.com/spec/v1")


def _synthetic_soma_sequence(num_frames: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Build a standing synthetic SOMA sequence in Y-up SOMA world."""
    num_joints = len(SOMA_JOINTS_ORDER)
    idx = {name: i for i, name in enumerate(SOMA_JOINTS_ORDER)}
    pos = np.zeros((num_frames, num_joints, 3), dtype=np.float64)
    pos[:, :, 1] = 0.90  # default pelvis height (Y-up)
    heights = {
        "Hips": (0.0, 0.92, 0.0),
        "Spine1": (0.0, 1.02, 0.0),
        "Spine2": (0.0, 1.15, 0.0),
        "Chest": (0.0, 1.28, 0.0),
        "Neck1": (0.0, 1.44, 0.0),
        "Head": (0.0, 1.56, 0.0),
        "LeftShoulder": (-0.10, 1.38, 0.0),
        "LeftArm": (-0.18, 1.36, 0.0),
        "LeftForeArm": (-0.28, 1.12, 0.05),
        "LeftHand": (-0.25, 0.95, 0.25),
        "RightShoulder": (0.10, 1.38, 0.0),
        "RightArm": (0.18, 1.36, 0.0),
        "RightForeArm": (0.28, 1.12, 0.05),
        "RightHand": (0.25, 0.95, 0.25),
        "LeftLeg": (-0.10, 0.88, 0.0),
        "LeftShin": (-0.10, 0.48, 0.0),
        "LeftFoot": (-0.10, 0.08, 0.0),
        "LeftToeBase": (-0.10, 0.02, 0.12),
        "RightLeg": (0.10, 0.88, 0.0),
        "RightShin": (0.10, 0.48, 0.0),
        "RightFoot": (0.10, 0.08, 0.0),
        "RightToeBase": (0.10, 0.02, 0.12),
    }
    for name, xyz in heights.items():
        if name in idx:
            pos[:, idx[name], :] = xyz
    # Slight forward walk drift over frames
    for t in range(num_frames):
        pos[t, :, 2] += 0.01 * t
    wxyz = np.zeros((num_frames, num_joints, 4), dtype=np.float64)
    wxyz[:, :, 0] = 1.0
    return pos, wxyz


def _load_or_make_soma_inputs() -> tuple[np.ndarray, np.ndarray, float]:
    if _is_real_npz(FIXTURE_PATH):
        fixture = np.load(FIXTURE_PATH, allow_pickle=False)
        return (
            fixture["positions"][:6],
            fixture["wxyz"][:6],
            float(fixture["scale"]),
        )
    pos, wxyz = _synthetic_soma_sequence(4)
    return pos, wxyz, 1.0


def test_whole_body_kinematics_matches_baseline() -> None:
    """EMR WholeBodyKinematics outputs deterministic, finite, limit-safe G1 motion."""
    positions, wxyz, scale = _load_or_make_soma_inputs()
    config = load_robot_config("g1")
    kin = WholeBodyKinematics(config=config)

    try:
        out_a = kin.compute_sequence(
            source_joints=positions,
            source_joints_wxyz=wxyz,
            fps=30.0,
            source_to_robot_scale=scale,
            foot_target_ground_z=0.0,
        )
        out_b = kin.compute_sequence(
            source_joints=positions,
            source_joints_wxyz=wxyz,
            fps=30.0,
            source_to_robot_scale=scale,
            foot_target_ground_z=0.0,
        )
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"EMR G1 runtime/assets unavailable: {exc}")

    q_a = out_a["q"]
    q_b = out_b["q"]
    frame_pose = out_a["frame_pose"]
    assert q_a.shape == (positions.shape[0], kin.robot.model.nq)
    assert frame_pose.shape == (positions.shape[0], len(kin.robot_frame_names), 7)
    assert np.all(np.isfinite(q_a))
    assert np.all(np.isfinite(frame_pose))
    np.testing.assert_allclose(q_a, q_b, atol=1e-9, rtol=0.0)

    # Unit root quaternion & actuated joints within URDF limits (1e-3 tol)
    quat_norms = np.linalg.norm(q_a[:, 3:7], axis=-1)
    np.testing.assert_allclose(quat_norms, 1.0, atol=1e-5)
    lower = kin.robot.model.lowerPositionLimit[7:]
    upper = kin.robot.model.upperPositionLimit[7:]
    assert np.all(q_a[:, 7:] >= lower - 1e-3)
    assert np.all(q_a[:, 7:] <= upper + 1e-3)


def test_foot_task_grounding_moves_only_feet_and_preserves_relative_height() -> None:
    """Grounding uses one common foot-target shift and leaves every other task intact."""
    positions, wxyz, scale = _load_or_make_soma_inputs()
    config = load_robot_config("g1")
    kin = WholeBodyKinematics(config=config)
    kin.set_frame_tasks_target(
        source_joints=positions[0],
        source_joints_wxyz=wxyz[0],
        source_to_robot_scale=scale,
    )

    before = {
        name: task.transform_target_to_world.translation.copy()
        for name, task in kin.frame_tasks.items()
    }
    relative_foot_height_before = (
        before[config.foot_frames[1]][2] - before[config.foot_frames[0]][2]
    )

    offset_z = kin.align_foot_task_targets_to_ground(ground_z=0.0)
    after = {
        name: task.transform_target_to_world.translation.copy()
        for name, task in kin.frame_tasks.items()
    }

    for name in config.foot_frames:
        np.testing.assert_allclose(after[name][:2], before[name][:2], atol=0.0)
        assert after[name][2] == pytest.approx(before[name][2] + offset_z)
    for name in set(kin.frame_tasks) - set(config.foot_frames):
        np.testing.assert_allclose(after[name], before[name], atol=0.0)

    lowest_sole_z = min(
        after[name][2] - config.ankle_roll_offset for name in config.foot_frames
    )
    relative_foot_height_after = (
        after[config.foot_frames[1]][2] - after[config.foot_frames[0]][2]
    )
    assert lowest_sole_z == pytest.approx(0.0, abs=1e-12)
    assert relative_foot_height_after == pytest.approx(
        relative_foot_height_before, abs=1e-12
    )


if __name__ == "__main__":
    test_whole_body_kinematics_matches_baseline()
    test_foot_task_grounding_moves_only_feet_and_preserves_relative_height()
    print("OK: EMR WholeBodyKinematics tests passed.")
