# SPDX-License-Identifier: Apache-2.0
"""CPU-only render and time correspondence checks with a synthetic URDF."""

import json

import numpy as np
import pytest

from groot_finetune.contracts import VEGA_SHARPA_JOINT as contract
from groot_finetune.egomatrix_replay import camera_schedule, composite, synthesize


def test_camera_schedule_preserves_control_index():
    t, camera = camera_schedule(4, 20, 10, np.array([True, False, True]))
    assert t.tolist() == [0, 2] and camera.tolist() == [0, 2]
    with pytest.raises(ValueError, match="valid"):
        camera_schedule(4, 20, 10, np.zeros(2, bool))


def test_shadow_affects_only_plate_in_linear_space():
    bg = np.full((1, 2, 3), 255, np.uint8)
    fg = np.full_like(bg, 42)
    mask = np.array([[True, False]])
    out = composite(bg, fg, mask, np.full((1, 2), 0.5), np.ones((1, 2)))
    assert out.tolist() == [[[42] * 3, [188] * 3]]


def test_successful_rollout_to_paired_video(tmp_path):
    pytest.importorskip("yourdfpy")
    pytest.importorskip("igl")
    cv2 = pytest.importorskip("cv2")
    trimesh = pytest.importorskip("trimesh")
    export = tmp_path / "export"
    export.mkdir()
    meta = dict(
        format="joint_rollout",
        schema_version=1,
        embodiment_contract=contract.contract_id,
        embodiment_contract_sha256=contract.sha256,
        fps=contract.fps,
        joint_names=list(contract.joint_names),
        object_names=["cube"],
        timeout_termination="timeout",
    )
    (export / "manifest.json").write_text(json.dumps(meta))
    state = np.zeros((4, contract.action_dim))
    pose = np.zeros((4, 1, 7))
    pose[:, :, 3] = 1.0
    pose[2:, 0, 0] = 0.15
    np.savez(
        export / "episode_00000.npz",
        joint_pos=state,
        action_target=state + 0.25,
        object_pose=pose,
        source_success=True,
        termination_reasons=["timeout"],
    )
    urdf = tmp_path / "robot.urdf"
    xml = ['<robot name="mock"><link name="part0"/>']
    for i, name in enumerate(contract.joint_names):
        visual = '<visual><geometry><box size=".04 .05 .06"/></geometry></visual>' if i == 0 else ""
        xml.append(
            f'<link name="part{i + 1}">{visual}</link><joint type="continuous" name="{name}">'
            f'<parent link="part{i}"/><child link="part{i + 1}"/><axis xyz="0 0 1"/></joint>'
        )
    urdf.write_text("".join(xml) + "</robot>")
    camera = np.diag([1.0, -1.0, -1.0, 1.0])
    camera[2, 3] = 1
    np.savez(
        tmp_path / "result.npz",
        camera_to_world_transform=np.stack([camera] * 2),
        camera_is_valid=np.ones(2, bool),
        camera_intrinsics=[120, 120, 32, 24],
        object_is_valid=np.ones(2, bool),
        object_to_world_transform=np.stack([np.eye(4)] * 2),
    )
    trimesh.creation.box([0.1] * 3).export(tmp_path / "mesh.obj")
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"{i:06d}.png"), np.full((48, 64, 3), 250, np.uint8))
    output = tmp_path / "paired"
    synthesize(export, tmp_path, tmp_path, output, urdf, render_hz=10)
    directory = output / "episode_00000"
    with np.load(directory / "paired.npz") as info:
        np.testing.assert_array_equal(info["state_index"], [0, 2])
        np.testing.assert_array_equal(info["action_target"], state + 0.25)
        np.testing.assert_allclose(info["camera_to_sim"][0], camera)
    reader = cv2.VideoCapture(str(directory / "rgb.mp4"))
    try:
        ok, first = reader.read()
        assert ok and first[24, 32].mean() < 220 and first[0, 0].mean() > 220
        ok, second = reader.read()
        assert ok and second[24, 50].mean() < 220 and not reader.read()[0]
    finally:
        reader.release()
