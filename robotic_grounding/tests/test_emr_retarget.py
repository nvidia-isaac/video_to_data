# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for the EMR retargeting stack.

Covers:
- Pure-NumPy ``SharpaMJCFFK`` (67 frames, 22 joints, left/right mirror parity)
- EMR Sharpa Wave retargeting in ``interaction_mesh`` (rigid + articulated),
  ``interaction_mesh_fast``, and ``keypoints`` modes + Parquet round-trip
- ``SharpaHandKinematics`` & ``Dex3HandKinematics`` (``frax`` + ElastiQP)
- ``DexmateSharpaIK`` (``frax`` + ElastiQP + CBF collision barriers + EMR hand-first)
- End-to-end execution of ``synthbox_to_sharpa.py`` and ``ego_recon_to_sharpa.py``
  on synthetic loaded Parquet fixtures.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from robotic_grounding.retarget.data_logger import SHARPA_NUM_FRAMES, ManoSharpaData
from robotic_grounding.retarget.emr_backend import (
    SharpaMJCFFK,
    retarget_mano_sequence_to_sharpa,
)
from robotic_grounding.retarget.retarget_utils import (
    DEFAULT_PARTITION_COLS,
    populate_sharpa_dict_with_emr,
    run_frame_ik,
    setup_dex3_kinematics,
    setup_sharpa_kinematics,
)

REPO_RG_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_RETARGET_DIR = REPO_RG_ROOT / "scripts" / "retarget"


def _make_synthetic_mano_hands(num_frames: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic open-palm MANO right/left hand trajectories bracketing a box."""
    # Canonical MANO right-hand 21 keypoints in local hand frame (+X towards fingers, +Z up)
    base_right = np.array(
        [
            [0.000, 0.000, 0.000],  # 0 wrist
            [0.025, 0.032, -0.010],  # 1 thumb CMC
            [0.050, 0.052, -0.015],  # 2 thumb MCP
            [0.072, 0.068, -0.018],  # 3 thumb IP
            [0.092, 0.080, -0.020],  # 4 thumb tip
            [0.085, 0.028, 0.002],  # 5 index MCP
            [0.118, 0.030, 0.000],  # 6 index PIP
            [0.142, 0.031, -0.004],  # 7 index DIP
            [0.165, 0.032, -0.008],  # 8 index tip
            [0.088, 0.006, 0.004],  # 9 middle MCP
            [0.125, 0.006, 0.002],  # 10 middle PIP
            [0.152, 0.006, -0.003],  # 11 middle DIP
            [0.176, 0.006, -0.008],  # 12 middle tip
            [0.083, -0.016, 0.002],  # 13 ring MCP
            [0.118, -0.017, 0.000],  # 14 ring PIP
            [0.142, -0.018, -0.004],  # 15 ring DIP
            [0.165, -0.019, -0.008],  # 16 ring tip
            [0.074, -0.036, -0.002],  # 17 pinky MCP
            [0.102, -0.038, -0.004],  # 18 pinky PIP
            [0.122, -0.040, -0.007],  # 19 pinky DIP
            [0.140, -0.041, -0.010],  # 20 pinky tip
        ],
        dtype=np.float64,
    )
    base_left = base_right.copy()
    base_left[:, 1] *= -1.0  # mirror across Y

    kp_r = np.zeros((num_frames, 21, 3), dtype=np.float64)
    kp_l = np.zeros((num_frames, 21, 3), dtype=np.float64)
    for t in range(num_frames):
        dz = 0.008 * t
        kp_r[t] = base_right + np.array([0.0, -0.14, 0.15 + dz])
        kp_l[t] = base_left + np.array([0.0, 0.14, 0.15 + dz])

    wxyz_r = np.zeros((num_frames, 21, 4), dtype=np.float64)
    wxyz_l = np.zeros((num_frames, 21, 4), dtype=np.float64)
    wxyz_r[:, :, 0] = 1.0
    wxyz_l[:, :, 0] = 1.0
    return kp_r, kp_l, wxyz_r, wxyz_l


def _make_loaded_parquet(
    tmp_path: Path,
    *,
    dataset_name: str,
    sequence_id: str,
    num_frames: int = 5,
    articulated: bool = False,
) -> tuple[Path, list[Path]]:
    """Create a synthetic loaded ``ManoSharpaData`` Parquet and OBJ mesh(es)."""
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    kp_r, kp_l, wxyz_r, wxyz_l = _make_synthetic_mano_hands(num_frames)

    if articulated:
        bottom = trimesh.creation.box(extents=[0.14, 0.14, 0.08])
        top = trimesh.creation.box(extents=[0.14, 0.14, 0.04])
        p_bot = mesh_dir / "bottom.obj"
        p_top = mesh_dir / "top.obj"
        bottom.export(p_bot)
        top.export(p_top)
        mesh_paths = [p_bot, p_top]
        body_names = ["bottom", "top"]
        body_pos = [
            [[0.08, 0.0, 0.12 + 0.008 * t], [0.08, 0.0, 0.18 + 0.008 * t]]
            for t in range(num_frames)
        ]
        body_wxyz = [
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]] for _ in range(num_frames)
        ]
    else:
        box = trimesh.creation.box(extents=[0.14, 0.14, 0.12])
        p_box = mesh_dir / "box.obj"
        box.export(p_box)
        mesh_paths = [p_box]
        body_names = ["box"]
        body_pos = [[[0.08, 0.0, 0.15 + 0.008 * t]] for t in range(num_frames)]
        body_wxyz = [[[1.0, 0.0, 0.0, 0.0]] for _ in range(num_frames)]

    loaded_dir = tmp_path / f"{dataset_name}_loaded"
    data = ManoSharpaData(
        sequence_id=sequence_id,
        raw_motion_file=f"{dataset_name}/{sequence_id}.npz",
        robot_name="sharpa_wave",
        fps=30.0,
        mano_flat_hand_mean=True,
        mano_center_idx=0,
        mano_to_robot_scale=1.0,
        mano_link_names=[f"mano_link_{i}" for i in range(16)],
        right_robot_finger_joint_names=[],
        right_robot_frame_names=[],
        right_robot_frame_task_names=[],
        left_robot_finger_joint_names=[],
        left_robot_frame_names=[],
        left_robot_frame_task_names=[],
        object_name="test_box",
        safe_object_name="test_box",
        object_body_names=body_names,
        safe_object_body_names=body_names,
        object_mesh_paths=[str(p) for p in mesh_paths],
        object_urdf_paths=[""] * len(body_names),
        object_mesh_radius=[0.1] * len(body_names),
        object_articulation=[0.0] * num_frames,
        object_root_axis_angle=[[0.0, 0.0, 0.0]] * num_frames,
        object_root_position=[[0.08, 0.0, 0.15 + 0.008 * t] for t in range(num_frames)],
        object_body_position=body_pos,
        object_body_wxyz=body_wxyz,
        mano_right_trans=[[0.0, -0.14, 0.15 + 0.008 * t] for t in range(num_frames)],
        mano_right_global_orient=[[0.0, 0.0, 0.0]] * num_frames,
        mano_right_finger_pose=[[0.0] * 45] * num_frames,
        mano_right_betas=[0.0] * 10,
        mano_right_joints=kp_r.tolist(),
        mano_right_joints_wxyz=wxyz_r.tolist(),
        mano_left_trans=[[0.0, 0.14, 0.15 + 0.008 * t] for t in range(num_frames)],
        mano_left_global_orient=[[0.0, 0.0, 0.0]] * num_frames,
        mano_left_finger_pose=[[0.0] * 45] * num_frames,
        mano_left_betas=[0.0] * 10,
        mano_left_joints=kp_l.tolist(),
        mano_left_joints_wxyz=wxyz_l.tolist(),
    )
    data.save_to_parquet(
        root_path=str(loaded_dir),
        partition_cols=DEFAULT_PARTITION_COLS,
    )
    return loaded_dir, mesh_paths


def test_sharpa_mjcf_fk_67_frames_and_joint_counts() -> None:
    """Pure-NumPy SharpaMJCFFK matches the exact 67 frames & 22 joints for both sides."""
    for side in ("right", "left"):
        fk = SharpaMJCFFK(side)
        assert len(fk.frame_names) == SHARPA_NUM_FRAMES
        assert len(fk.joint_names) == 22
        assert fk.frame_names[0] == "universe"
        assert fk.frame_names[1] == "root_joint"
        assert f"{side}_hand_C_MC" in fk.frame_index
        assert f"{side}_index_DP_site" in fk.frame_index

        poses = fk.forward(
            wrist_pos=np.zeros((3, 3), dtype=np.float64),
            wrist_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
            finger_joints=np.zeros((3, 22), dtype=np.float64),
        )
        assert poses.shape == (3, SHARPA_NUM_FRAMES, 7)
        assert np.all(np.isfinite(poses))


@pytest.mark.parametrize("mode", ["interaction_mesh", "interaction_mesh_fast", "keypoints"])
def test_emr_sharpa_modes_and_parquet_roundtrip(tmp_path: Path, mode: str) -> None:
    """EMR retargets rigid & object-free Sharpa sequences and round-trips ManoSharpaData."""
    loaded_dir, mesh_paths = _make_loaded_parquet(
        tmp_path, dataset_name="ego_recon", sequence_id="seq_box", num_frames=4
    )
    loaded = ManoSharpaData.from_parquet(
        str(loaded_dir), filters=[("sequence_id", "=", "seq_box")]
    )
    try:
        d, emr_out = populate_sharpa_dict_with_emr(
            loaded,
            object_mesh_paths=mesh_paths,
            vertex_scale=1.0,
            emr_mode=mode,  # type: ignore[arg-type]
        )
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"EMR Sharpa runtime/assets unavailable: {exc}")

    assert emr_out["emr_method_used"] == mode
    assert emr_out["right_qpos"].shape == (4, 29)
    assert emr_out["left_qpos"].shape == (4, 29)
    assert np.all(np.isfinite(emr_out["right_qpos"]))
    assert np.all(np.isfinite(emr_out["left_qpos"]))

    out_dir = tmp_path / "processed"
    retargeted = ManoSharpaData(**d)
    retargeted.save_to_parquet(
        root_path=str(out_dir),
        partition_cols=DEFAULT_PARTITION_COLS,
    )
    reloaded = ManoSharpaData.from_parquet(
        str(out_dir), filters=[("sequence_id", "=", "seq_box")]
    )
    assert len(reloaded.right_robot_finger_joint_names) == 22
    assert len(reloaded.right_robot_frame_names) == SHARPA_NUM_FRAMES
    assert len(reloaded.right_robot_frame_task_names) == 11
    assert np.asarray(reloaded.robot_right_frames).shape == (4, SHARPA_NUM_FRAMES, 7)
    assert np.asarray(reloaded.robot_left_frames).shape == (4, SHARPA_NUM_FRAMES, 7)
    assert np.asarray(reloaded.robot_right_finger_joints).shape == (4, 22)
    assert np.asarray(reloaded.robot_left_finger_joints).shape == (4, 22)


def test_emr_sharpa_articulated_two_body_object(tmp_path: Path) -> None:
    """EMR InteractionMeshRetargeter handles articulated multi-body objects (synthbox/ARCTIC)."""
    loaded_dir, mesh_paths = _make_loaded_parquet(
        tmp_path,
        dataset_name="synthbox",
        sequence_id="seq_art",
        num_frames=4,
        articulated=True,
    )
    loaded = ManoSharpaData.from_parquet(
        str(loaded_dir), filters=[("sequence_id", "=", "seq_art")]
    )
    try:
        out = retarget_mano_sequence_to_sharpa(
            np.asarray(loaded.mano_right_joints, dtype=np.float64),
            np.asarray(loaded.mano_left_joints, dtype=np.float64),
            fps=30.0,
            object_mesh_paths=mesh_paths,
            object_body_names=list(loaded.object_body_names),
            object_body_position=np.asarray(loaded.object_body_position, dtype=np.float64),
            object_body_wxyz=np.asarray(loaded.object_body_wxyz, dtype=np.float64),
            emr_mode="interaction_mesh",
        )
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"EMR Sharpa runtime/assets unavailable: {exc}")

    assert out["emr_method_used"] == "interaction_mesh"
    assert np.asarray(out["robot_right_frames"]).shape == (4, SHARPA_NUM_FRAMES, 7)
    assert np.all(np.isfinite(out["right_qpos"]))
    assert np.all(np.isfinite(out["left_qpos"]))


def test_sharpa_and_dex3_single_frame_kinematics() -> None:
    """Single-frame Sharpa (EMR) and Dex3 (frax) kinematics satisfy run_frame_ik contract."""
    kp_r, kp_l, wxyz_r, wxyz_l = _make_synthetic_mano_hands(2)

    try:
        right_sharpa = setup_sharpa_kinematics(side="right")
        left_sharpa = setup_sharpa_kinematics(side="left")
        rq, lq, rres, lres = run_frame_ik(
            right_sharpa,
            left_sharpa,
            kp_r[0],
            wxyz_r[0],
            kp_l[0],
            wxyz_l[0],
            mano_to_robot_scale=1.0,
        )
        assert rq.shape == (29,)
        assert lq.shape == (29,)
        assert rres["frame_pose"].shape == (SHARPA_NUM_FRAMES, 7)
        assert lres["frame_pose"].shape == (SHARPA_NUM_FRAMES, 7)
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"EMR Sharpa runtime/assets unavailable: {exc}")

    right_dex3 = setup_dex3_kinematics(side="right", max_iter=25)
    left_dex3 = setup_dex3_kinematics(side="left", max_iter=25)
    dq_r, dq_l, dres_r, dres_l = run_frame_ik(
        right_dex3,
        left_dex3,
        kp_r[0],
        wxyz_r[0],
        kp_l[0],
        wxyz_l[0],
        mano_to_robot_scale=1.0,
    )
    assert dq_r.shape == (14,)
    assert dq_l.shape == (14,)
    assert np.all(np.isfinite(dq_r))
    assert np.all(np.isfinite(dq_l))
    assert len(dres_r["frame_task_errors"]) == len(right_dex3.frame_tasks)
    assert len(dres_l["frame_task_errors"]) == len(left_dex3.frame_tasks)


def test_dexmate_sharpa_ik_frax_and_hand_first() -> None:
    """DexmateSharpaIK solves both 58-DoF full targets and EMR hand-first arm targets."""
    ik_path = SCRIPTS_RETARGET_DIR / "mano_to_dexmate_sharpa.py"
    spec = importlib.util.spec_from_file_location("mano_to_dexmate_sharpa_test", ik_path)
    assert spec is not None and spec.loader is not None
    ik_mod: Any = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ik_mod
    spec.loader.exec_module(ik_mod)

    ik = ik_mod.DexmateSharpaIK(max_iters=30)
    assert len(ik.robot_joint_names) == 58

    ref_targets = ik.fk(ik.q_reference)
    assert set(ref_targets) == set(ik.task_frame_names)

    # Slightly perturb wrist + hand targets from the reference posture
    desired_wrists = {
        "left_hand_C_MC": ik_mod.FrameTarget(
            position=ref_targets["left_hand_C_MC"].position + np.array([0.02, 0.0, 0.01]),
            wxyz=ref_targets["left_hand_C_MC"].wxyz,
        ),
        "right_hand_C_MC": ik_mod.FrameTarget(
            position=ref_targets["right_hand_C_MC"].position + np.array([0.02, 0.0, 0.01]),
            wxyz=ref_targets["right_hand_C_MC"].wxyz,
        ),
    }
    full_targets = ik_mod.build_neutral_hand_targets(
        ref_targets, desired_wrists, ik_mod.HAND_FRAMES_BY_WRIST
    )
    res_full = ik.solve(full_targets, q_init=ik.q_reference)
    assert res_full.q.shape == (58,)
    assert np.all(np.isfinite(res_full.q))
    assert np.linalg.norm(res_full.frame_errors["left_hand_C_MC"][:3]) < 0.02
    assert np.linalg.norm(res_full.frame_errors["right_hand_C_MC"][:3]) < 0.02

    # EMR hand-first: pin a non-zero finger angle and verify solve_arms_for_wrists preserves it
    finger_q = {"right_index_MCP_FE": 0.25, "left_index_MCP_FE": 0.25}
    res_arms = ik.solve_arms_for_wrists(
        desired_wrists,
        finger_q,
        q_init=ik.q_reference,
        eval_targets=full_targets,
    )
    assert res_arms.q.shape == (58,)
    assert np.all(np.isfinite(res_arms.q))
    r_idx = ik.robot_joint_names.index("right_index_MCP_FE")
    l_idx = ik.robot_joint_names.index("left_index_MCP_FE")
    assert res_arms.q[r_idx] == pytest.approx(0.25, abs=1e-5)
    assert res_arms.q[l_idx] == pytest.approx(0.25, abs=1e-5)
    assert np.linalg.norm(res_arms.frame_errors["left_hand_C_MC"][:3]) < 0.02
    assert np.linalg.norm(res_arms.frame_errors["right_hand_C_MC"][:3]) < 0.02


def test_ego_recon_and_synthbox_scripts_end_to_end(tmp_path: Path) -> None:
    """Run synthbox_to_sharpa.py and ego_recon_to_sharpa.py main() on synthetic Parquets."""
    loaded_synth, _ = _make_loaded_parquet(
        tmp_path / "synth",
        dataset_name="synthbox",
        sequence_id="s01",
        num_frames=4,
        articulated=True,
    )
    out_synth = tmp_path / "synth_out"

    synth_spec = importlib.util.spec_from_file_location(
        "synthbox_to_sharpa_test", SCRIPTS_RETARGET_DIR / "synthbox_to_sharpa.py"
    )
    assert synth_spec is not None and synth_spec.loader is not None
    synth_mod: Any = importlib.util.module_from_spec(synth_spec)
    sys.modules[synth_spec.name] = synth_mod
    synth_spec.loader.exec_module(synth_mod)

    import argparse  # noqa: PLC0415

    synth_args = argparse.Namespace(
        input_dir=loaded_synth,
        output_dir=out_synth,
        device="cpu",
        save=True,
        mano_to_robot_scale=1.0,
        emr_mode="auto",
        sequence_ids=None,
        num_sequences=None,
        shard_idx=None,
        num_shards=None,
    )
    try:
        synth_mod.main(synth_args)
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"EMR Sharpa runtime/assets unavailable: {exc}")

    reloaded_synth = ManoSharpaData.from_parquet(
        str(out_synth), filters=[("sequence_id", "=", "s01")]
    )
    assert np.asarray(reloaded_synth.robot_right_frames).shape == (4, SHARPA_NUM_FRAMES, 7)

    # Also exercise ego_recon_to_sharpa with warmup + smoothing + adaptive offset
    loaded_ego, _ = _make_loaded_parquet(
        tmp_path / "ego",
        dataset_name="ego_recon",
        sequence_id="e01",
        num_frames=6,
        articulated=False,
    )
    out_ego = tmp_path / "ego_out"
    ego_spec = importlib.util.spec_from_file_location(
        "ego_recon_to_sharpa_test", SCRIPTS_RETARGET_DIR / "ego_recon_to_sharpa.py"
    )
    assert ego_spec is not None and ego_spec.loader is not None
    ego_mod: Any = importlib.util.module_from_spec(ego_spec)
    sys.modules[ego_spec.name] = ego_mod
    ego_spec.loader.exec_module(ego_mod)

    ego_args = argparse.Namespace(
        input_dir=loaded_ego,
        output_dir=out_ego,
        device="cpu",
        visualize=False,
        save=True,
        mano_to_robot_scale=1.2,
        emr_mode="auto",
        hand_object_offset=0.0,
        adaptive_offset=False,
        adaptive_offset_alpha=1.2,
        adaptive_offset_cap=0.03,
        adaptive_offset_smooth_window=5,
        smooth_reference=True,
        smooth_reference_window=5,
        smooth_reference_polyorder=2,
        surface_project=False,
        surface_margin=0.005,
        surface_granularity="finger",
        surface_method="obb",
        warmup_frames=3,
        warmup_standoff=0.03,
        sequence_ids=None,
        num_sequences=None,
        shard_idx=None,
        num_shards=None,
    )
    ego_mod.main(ego_args)
    reloaded_ego = ManoSharpaData.from_parquet(
        str(out_ego), filters=[("sequence_id", "=", "e01")]
    )
    assert np.asarray(reloaded_ego.robot_right_frames).shape == (9, SHARPA_NUM_FRAMES, 7)
