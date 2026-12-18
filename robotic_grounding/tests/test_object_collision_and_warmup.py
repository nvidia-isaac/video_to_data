# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for non-convex SDF surface projection and contact-aware warm-up prepend."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import trimesh
from robotic_grounding.retarget.object_collision import (
    MANO21_FINGER_GROUPS,
    ObbSurfaceProjector,
    OrientedBox,
    SdfSurfaceProjector,
    TriangleMeshSdf,
    make_object_projector,
)
from robotic_grounding.retarget.warmup import (
    prepend_hand_warmup,
    prepend_mano_sharpa_warmup,
    quintic_ease,
)


def _make_u_cup_mesh() -> trimesh.Trimesh:
    """Build a non-convex U-shaped cup (2 side walls + bottom slab, open top cavity)."""
    left_wall = trimesh.creation.box(extents=[0.02, 0.12, 0.12])
    left_wall.apply_translation([-0.05, 0.0, 0.06])
    right_wall = trimesh.creation.box(extents=[0.02, 0.12, 0.12])
    right_wall.apply_translation([0.05, 0.0, 0.06])
    bottom = trimesh.creation.box(extents=[0.12, 0.12, 0.02])
    bottom.apply_translation([0.0, 0.0, 0.01])
    return trimesh.util.concatenate([left_wall, right_wall, bottom])


def test_sdf_matches_obb_sign_convention_on_box() -> None:
    box_mesh = trimesh.creation.box(extents=[0.2, 0.2, 0.2])
    obb = ObbSurfaceProjector([OrientedBox.from_points(box_mesh.vertices)])
    sdf = SdfSurfaceProjector([TriangleMeshSdf(box_mesh)])

    pts = np.array(
        [
            [0.0, 0.0, 0.0],  # deep inside: -0.10
            [0.06, 0.0, 0.0],  # inside near +x face: -0.04
            [0.15, 0.0, 0.0],  # outside +x: +0.05
        ],
        dtype=np.float64,
    )
    pos = np.zeros((1, 3))
    wxyz = np.array([[1.0, 0.0, 0.0, 0.0]])

    sd_obb = obb.signed_distance(pts, pos, wxyz)
    sd_sdf = sdf.signed_distance(pts, pos, wxyz)
    np.testing.assert_allclose(sd_sdf, sd_obb, atol=1e-5)
    np.testing.assert_allclose(sdf.penetration(pts, pos, wxyz), obb.penetration(pts, pos, wxyz), atol=1e-5)


def test_sdf_preserves_concave_cavity_while_clearing_walls() -> None:
    cup = _make_u_cup_mesh()
    obb = ObbSurfaceProjector([OrientedBox.from_points(cup.vertices)])
    sdf = SdfSurfaceProjector([TriangleMeshSdf(cup)])

    cavity_pt = np.array([0.0, 0.0, 0.08])
    wall_pt = np.array([0.05, 0.0, 0.08])
    pts = np.vstack([cavity_pt, wall_pt])
    pos = np.zeros((1, 3))
    wxyz = np.array([[1.0, 0.0, 0.0, 0.0]])

    # OBB falsely flags the cavity as deep penetration; SDF accurately reports 0.
    assert obb.penetration(pts, pos, wxyz)[0] > 0.03
    assert sdf.penetration(pts, pos, wxyz)[0] == pytest.approx(0.0, abs=1e-9)
    assert sdf.penetration(pts, pos, wxyz)[1] == pytest.approx(0.01, abs=1e-4)

    projected = sdf.project_out(pts, pos, wxyz, margin=0.005, granularity="joint")
    np.testing.assert_allclose(projected[0], cavity_pt, atol=1e-9)
    assert sdf.penetration(projected, pos, wxyz).max() == pytest.approx(0.0, abs=1e-9)
    assert sdf.signed_distance(projected[1:2], pos, wxyz)[0, 0] >= 0.0045


def test_sdf_finger_granularity_preserves_intra_finger_rigidity() -> None:
    box_mesh = trimesh.creation.box(extents=[0.10, 0.10, 0.10])
    sdf = SdfSurfaceProjector([TriangleMeshSdf(box_mesh)])

    # Build a synthetic 21-joint MANO hand where only index fingertip penetrates.
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[:, 0] = 0.08  # outside +x face (face is at x=0.05)
    pts[8, 0] = 0.03  # index tip inside +x face by 2 cm
    for i in range(21):
        pts[i, 1] = 0.002 * i

    pos = np.zeros((1, 3))
    wxyz = np.array([[1.0, 0.0, 0.0, 0.0]])

    out = sdf.project_out(pts, pos, wxyz, margin=0.005, granularity="finger")
    assert sdf.penetration(out, pos, wxyz).max() == pytest.approx(0.0, abs=1e-9)

    # Every pair within the index finger group [5, 6, 7, 8] must preserve its relative vector.
    index_grp = MANO21_FINGER_GROUPS[2]
    orig_rel = pts[index_grp] - pts[index_grp[0]]
    new_rel = out[index_grp] - out[index_grp[0]]
    np.testing.assert_allclose(new_rel, orig_rel, atol=1e-9)

    # Other fingers that were already outside must remain untouched.
    thumb_grp = MANO21_FINGER_GROUPS[1]
    np.testing.assert_allclose(out[thumb_grp], pts[thumb_grp], atol=1e-9)


def test_make_object_projector_sdf_from_obj_file(tmp_path: Path) -> None:
    cup = _make_u_cup_mesh()
    mesh_file = tmp_path / "cup.obj"
    cup.export(mesh_file)

    proj = make_object_projector([str(mesh_file)], vertex_scale=1.0, method="sdf")
    assert isinstance(proj, SdfSurfaceProjector)

    # Test with non-trivial world translation and 90-deg Z rotation.
    pos = np.array([[0.5, -0.3, 0.2]])
    wxyz = np.array([[np.cos(np.pi / 4.0), 0.0, 0.0, np.sin(np.pi / 4.0)]])
    # Local right-wall center [0.05, 0, 0.08] rotated +90 deg around Z -> [0, 0.05, 0.08]
    world_wall_pt = np.array([[0.5, -0.3 + 0.05, 0.2 + 0.08]])
    assert proj.penetration(world_wall_pt, pos, wxyz)[0] == pytest.approx(0.01, abs=1e-4)

    with pytest.raises(ValueError, match="unknown projector method"):
        make_object_projector([str(mesh_file)], method="invalid_backend")


def test_quintic_ease_properties() -> None:
    ramp = quintic_ease(10)
    assert ramp.shape == (10,)
    assert ramp[0] == pytest.approx(0.0)
    assert np.all(np.diff(ramp) > 0.0)
    assert ramp[-1] < 1.0
    # Near-zero velocity at start and approaching frame 0
    assert ramp[1] - ramp[0] < 0.02
    assert 1.0 - ramp[-1] < 0.02


def test_prepend_hand_warmup_clears_frame0_penetration() -> None:
    box_mesh = trimesh.creation.box(extents=[0.10, 0.10, 0.10])
    sdf = SdfSurfaceProjector([TriangleMeshSdf(box_mesh)])

    # Hand starts partially penetrating the +x face at frame 0.
    T = 5
    jpos = np.zeros((T, 21, 3), dtype=np.float64)
    jpos[:, :, 0] = 0.04  # inside the 0.05 half-extent
    jwxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 21, 1))
    opos = np.zeros((T, 1, 3), dtype=np.float64)
    owxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1, 1))

    new_pos, new_wxyz = prepend_hand_warmup(
        jpos,
        jwxyz,
        opos,
        owxyz,
        num_warmup_frames=8,
        standoff_m=0.03,
        projector=sdf,
        margin=0.005,
        granularity="hand",
    )
    assert new_pos.shape == (T + 8, 21, 3)
    assert new_wxyz.shape == (T + 8, 21, 4)
    # Pre-grasp frame 0 must have zero penetration and be pulled outward by >= standoff.
    assert sdf.penetration(new_pos[0], opos[0], owxyz[0]).max() == pytest.approx(0.0, abs=1e-9)
    assert new_pos[0, 0, 0] >= 0.05 + 0.005 + 0.03 - 1e-6
    # Original tail preserved verbatim.
    np.testing.assert_allclose(new_pos[8:], jpos)


def test_prepend_mano_sharpa_warmup_extends_all_time_series_and_zeros_contacts() -> None:
    @dataclass
    class _DummyManoSharpa:
        sequence_id: str = "seq0"
        mano_right_joints: list = field(default_factory=list)
        mano_left_joints: list = field(default_factory=list)
        mano_right_joints_wxyz: list = field(default_factory=list)
        mano_left_joints_wxyz: list = field(default_factory=list)
        mano_right_trans: list = field(default_factory=list)
        mano_left_trans: list = field(default_factory=list)
        mano_right_object_contact_part_ids: list = field(default_factory=list)
        mano_left_object_contact_part_ids: list = field(default_factory=list)
        object_body_position: list = field(default_factory=list)
        object_body_wxyz: list = field(default_factory=list)

    T = 4
    W = 6
    data = _DummyManoSharpa(
        mano_right_joints=np.full((T, 21, 3), [0.06, 0.0, 0.0]).tolist(),
        mano_left_joints=np.full((T, 21, 3), [-0.06, 0.0, 0.0]).tolist(),
        mano_right_joints_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (T, 21, 1)).tolist(),
        mano_left_joints_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (T, 21, 1)).tolist(),
        mano_right_trans=np.full((T, 3), [0.06, 0.0, 0.0]).tolist(),
        mano_left_trans=np.full((T, 3), [-0.06, 0.0, 0.0]).tolist(),
        mano_right_object_contact_part_ids=np.ones((T, 16), dtype=int).tolist(),
        mano_left_object_contact_part_ids=np.ones((T, 16), dtype=int).tolist(),
        object_body_position=np.zeros((T, 1, 3)).tolist(),
        object_body_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (T, 1, 1)).tolist(),
    )

    prepend_mano_sharpa_warmup(data, num_warmup_frames=W, standoff_m=0.04)
    for attr in (
        "mano_right_joints",
        "mano_left_joints",
        "mano_right_joints_wxyz",
        "mano_left_joints_wxyz",
        "mano_right_trans",
        "mano_left_trans",
        "mano_right_object_contact_part_ids",
        "mano_left_object_contact_part_ids",
        "object_body_position",
        "object_body_wxyz",
    ):
        assert len(getattr(data, attr)) == T + W

    # Contact part IDs must be zero during warm-up and preserved after.
    assert np.asarray(data.mano_right_object_contact_part_ids[:W]).sum() == 0
    assert np.asarray(data.mano_right_object_contact_part_ids[W:]).sum() == T * 16
    # Right hand starts pulled outward along +X, left hand along -X.
    assert data.mano_right_joints[0][0][0] == pytest.approx(0.10, abs=1e-6)
    assert data.mano_left_joints[0][0][0] == pytest.approx(-0.10, abs=1e-6)
    # Trans shifts in lockstep with wrist delta.
    assert data.mano_right_trans[0][0] == pytest.approx(0.10, abs=1e-6)
    assert data.mano_left_trans[0][0] == pytest.approx(-0.10, abs=1e-6)
