# SPDX-License-Identifier: Apache-2.0
"""Check Vega retarget contact labels without a simulator."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

# Load standalone helpers without importing the Isaac Sim extension.
root = Path(__file__).resolve().parents[1]
labels = runpy.run_path(str(root / "scripts/retarget/contact_labels.py"))
compute_contacts = labels["compute_contacts"]
egomatrix_intervals = labels["egomatrix_intervals"]


def test_slice_and_resample_preserve_release_even_when_object_stationary(tmp_path):
    pytest.importorskip("rtree")
    times = np.arange(2, 9)
    assert egomatrix_intervals(tmp_path, times, 4, 30, 15) is None
    np.savez(tmp_path / "contacts.npz", right_contact=np.arange(9) < 6)
    gate = egomatrix_intervals(tmp_path, times, 4, 30, 15)
    assert gate.tolist() == [[False] * 4, [True, True, False, False]]
    path = tmp_path / "box.obj"
    trimesh.creation.box().export(path)
    probes = np.tile([0.5, 0, 0], (4, 22, 1))
    probes[:, -1, 0] = 0.7
    c = compute_contacts(
        path, probes, np.zeros((4, 3)), np.tile([1, 0, 0, 0], (4, 1)), 0.01, 2, hand_gate=gate
    )
    np.testing.assert_array_equal(c["active"].any(axis=-1), gate)
    assert not c["active"][:, :, -1].any()
    assert not c["positions"][:, 2:].any()


def test_reject_contact_frame_mismatch(tmp_path):
    np.savez(tmp_path / "contacts.npz", left_contact=np.ones(4, bool))
    with pytest.raises(ValueError, match="left_contact"):
        egomatrix_intervals(tmp_path, np.arange(5), 5, 30, 30)


def test_mechanical_power_does_not_cancel_between_arms():
    torch = pytest.importorskip("torch")
    path = (
        root
        / "source/robotic_grounding/robotic_grounding/tasks/v2d_whole_body/mdp/rewards/egomatrix.py"
    )
    reward = runpy.run_path(str(path))["joint_power"]
    robot = SimpleNamespace(
        actuators=SimpleNamespace(
            applied_effort=SimpleNamespace(torch=torch.tensor([[2.0, -2.0], [0.0, 0.0]]))
        ),
        data=SimpleNamespace(
            joint_vel=SimpleNamespace(torch=torch.tensor([[3.0, 3.0], [4.0, 4.0]]))
        ),
    )
    assert reward(SimpleNamespace(scene={"robot": robot})).tolist() == [12.0, 0.0]
