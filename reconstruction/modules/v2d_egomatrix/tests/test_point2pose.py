# SPDX-License-Identifier: Apache-2.0
"""Point2Pose and occlusion tests. Only the optional integration test needs weights."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation
from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d
from v2d.egomatrix.lib.geometry import Surface
from v2d.egomatrix.lib.model_map import (
    build_map,
    correspondences,
    crop_transform,
    views,
)
from v2d.egomatrix.lib.object_motion import (
    MAX_GAP,
    Observation,
    grasp_motion,
    initialize,
    metric_scale,
    optimize,
)
from v2d.egomatrix.lib.point2pose_tracking import solve_pose, track


def box():
    m = trimesh.creation.box(extents=[0.1, 0.09, 0.06])
    return Surface(m.vertices, m.faces)


def test_obj_origin_texture_and_query_ids():
    mesh = trimesh.creation.box().apply_translation([7.0, 1.0, 2.0])
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.full((len(mesh.vertices), 2), 0.5),
        image=Image.new("RGB", (16, 16), (59, 128, 246)),
    )

    class Tracker:
        count = 0

        def add_query_points(self, frame, xy):
            assert frame.rgb[..., 2].max() > 140
            assert frame.rgb[..., 0].max() <= 59
            self.count += len(xy)
            return np.arange(self.count - len(xy), self.count)

    tracker = Tracker()
    xyz = build_map(mesh, tracker, [next(views(mesh))[0]])
    assert tracker.count == len(xyz) and len(xyz) > 150
    np.testing.assert_allclose(np.max(abs(xyz - mesh.centroid), axis=1), 0.5, atol=1e-5)


def test_crop_rejects_occluded_out_of_bounds_uncertain_and_hand_matches():
    visible = np.zeros((160, 240), bool)
    visible[40:126, :70] = True
    visible[50:74, 20:28] = False
    affine = crop_transform(visible)
    xy = np.array([[4, 43], [5, 44], [24, 52], [-0.6, 65], [11, 52], [np.nan, 0]])
    queries = xy @ affine[:, :2].T + affine[:, 2]
    tracker = SimpleNamespace(
        track_once=lambda f: (
            queries,
            np.array([0.01, 0.7, 0.01, 0.1, 0.1, 0.1]),
            np.array([True, True, True, True, False, True]),
        )
    )
    points = np.arange(18).reshape(-1, 3)
    xyz, pixels = correspondences(
        tracker, points, 5, np.zeros((160, 240, 3), np.uint8), visible, affine
    )
    np.testing.assert_allclose(xyz, points[:1])
    np.testing.assert_allclose(pixels, xy[:1])


def test_real_point2pose_pnp_rejects_outliers_and_recovers_scale():
    pytest.importorskip("point2pose.modules.register.pnp_cluster_ransac_register")
    k = np.array([[680, 0, 160], [0, 670, 90], [0, 0, 1.0]])
    surface = box()
    xyz = surface.samples(80)
    xy = (xyz + [0, 0, 0.5]) @ k.T
    xy = xy[:, :2] / xy[:, 2:]
    xy[:25] = np.random.default_rng(0).uniform([100, 38], [210, 130], (25, 2))
    visible = np.zeros((180, 320), bool)
    visible[32:149, 94:226] = True
    depth = np.full(visible.shape, (0.5 - 0.03) * 1.27)
    depth[32:59] = 10
    obs = solve_pose(xyz, xy, k, visible, depth, surface)
    assert len(obs.xy) == 55 and obs.error < 1e-4
    assert obs.depth_ratio == pytest.approx(1.27, abs=1e-4)
    assert metric_scale([obs, None], False) == pytest.approx(1.27, abs=1e-4)
    assert metric_scale([obs], True) == 1
    np.testing.assert_allclose(obs.pose[:3, 3], [0, 0, 0.5], atol=1e-5)
    assert solve_pose(xyz[:4], xy[:4], k, visible, depth, surface) is None
    assert solve_pose(xyz, xy, k, np.ones_like(visible), depth, surface) is None


def test_metric_scale_requires_a_lock_and_depth_unless_trusted():
    with pytest.raises(ValueError, match="no reliable"):
        metric_scale([None, None], True)
    obs = Observation(np.eye(4), None, None, None, 0)
    with pytest.raises(ValueError, match="No valid depth"):
        metric_scale([obs], False)
    assert metric_scale([obs], True) == 1.0


def test_grasp_motion_rejects_finger_outlier_missing_or_distant_hand():
    surface = box()
    pts = surface.samples(16)
    labels = np.arange(len(pts))
    r = Rotation.from_rotvec([0.12, 0.01, -0.02]).as_matrix()
    t = np.array([0.003, 0.002, -0.01])
    moved = pts @ r.T + t
    moved[7] += 0.05
    before, after = {"left": (pts, labels)}, {"left": (moved, labels)}
    motion = grasp_motion(before, after, surface, np.eye(4))
    np.testing.assert_allclose(motion[:3, :3], r, atol=0.003)
    np.testing.assert_allclose(motion[:3, 3], t, atol=0.001)
    assert grasp_motion(before, {}, surface, np.eye(4)) is None
    assert grasp_motion({"left": (pts + 1, labels)}, after, surface, np.eye(4)) is None
    assert grasp_motion(before, {"left": (moved + 0.2, labels)}, surface, np.eye(4)) is None


def test_motion_prior_stops_at_horizon_and_visual_track_recovers():
    surface = box()
    xyz = surface.samples(32)
    k = np.array([[300, 0, 160], [0, 300, 120], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[2, 3] = 0.6
    projected = (xyz + pose[:3, 3]) @ k.T
    obs = Observation(pose, xyz, projected[:, :2] / projected[:, 2:], 1.0, 0)
    observations = [None, obs] + [None] * (MAX_GAP + 1) + [obs]
    cameras = [np.eye(4)] * len(observations)
    hands = [{} for _ in observations]
    for i in (1, 2, 3):
        hands[i] = {"right": (xyz + [(i - 1) * 0.01, 0, 0.6], np.arange(len(xyz)))}
    poses, mode, priors = initialize(observations, cameras, hands, surface, 1.0)
    assert mode[:5].tolist() == ["missing", "visual", "hand", "hand", "hold"]
    assert mode[-2:].tolist() == ["missing", "reacquired"]
    assert poses[3, 0, 3] == pytest.approx(0.02)
    fitted = optimize(poses, mode, priors, observations, cameras, surface, k, 1.0)
    assert fitted[3, 0, 3] > 0.014
    np.testing.assert_allclose(fitted[-1], pose, atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(fitted[:, :3, :3]), 1.0, atol=1e-8)


@pytest.mark.skipif(
    not os.environ.get("V2D_POINT2POSE_WEIGHTS"), reason="optional BootsTAPIR weights"
)
def test_bootstapir_cpu_sequence(tmp_path):
    """Real network, moving colored mesh, unknown scale, one fully occluded frame."""
    weights = Path(os.environ["V2D_POINT2POSE_WEIGHTS"])
    for folder in ("frames", "masks/1", "depth"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "object_track.json").write_text('{"object_id": 1}')
    CameraIntrinsics(256, 256, 128, 128, 256, 256).save(tmp_path / "intrinsics_stable.json")
    mesh_path = tmp_path / "colored.obj"
    mesh = trimesh.creation.icosphere(subdivisions=3).apply_scale([0.061, 0.046, 0.041])
    mesh.visual.vertex_colors = np.random.default_rng(42).integers(
        0, 256, (len(mesh.vertices), 3), dtype=np.uint8
    )
    mesh.export(mesh_path)
    mesh = trimesh.load(mesh_path, process=False)
    truth = []
    scale = 1.27
    for i in range(7):
        r = Rotation.from_euler("xyz", [4 + i, 3 * i - 8, 2 * i - 4], degrees=True).as_matrix()
        rotated = mesh.copy()
        rotated.vertices = rotated.vertices @ r.T
        rgb, visible, origin, _, z = next(views(rotated))
        truth.append((r, -origin * scale))
        if i == 3:
            visible[:] = False
            rgb[:] = 0
        Image.fromarray(visible).save(tmp_path / f"masks/1/{i:06d}.png")
        Image.fromarray(rgb).save(tmp_path / f"frames/{i:06d}.png")
        depth = np.where(visible, z.reshape(visible.shape) * scale, 0)
        DepthImage(depth).save(tmp_path / f"depth/{i:06d}.png")
    out = tmp_path / "tracking"
    track(tmp_path, mesh_path, tmp_path / "depth", out, weights, device="cpu")
    report = json.loads((out / "tracking.json").read_text())
    assert report["mode"][3:5] == ["hold", "reacquired"]
    assert not (out / "measured/000003.json").exists()
    assert report["mesh_scale"] == pytest.approx(scale, abs=0.03)
    np.testing.assert_allclose(
        trimesh.load(out / "mesh.obj").extents, mesh.extents * scale, atol=0.003
    )
    for i, (r, t) in enumerate(truth):
        transform = Transform3d.load(out / f"poses/{i:06d}.json")
        assert transform.scale == [1, 1, 1]
        actual = transform.to_matrix()
        assert np.linalg.norm(actual[:3, 3] - t) < 0.005
        assert Rotation.from_matrix(actual[:3, :3].T @ r).magnitude() < np.deg2rad(6)


def test_surface_raycast_handles_dense_submillimeter_triangles():
    # High-resolution GenIA meshes have sub-millimeter triangles (||e1 x e2|| < 1e-6),
    # which libigl's raw Moller-Trumbore kernel rejects unless scaled before raycasting.
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=0.05)
    surface = Surface(mesh.vertices, mesh.faces)
    assert np.median(surface.area) < 1e-6
    origins = np.array([[0.0, 0.0, -0.3]])
    dirs = np.array([[0.0, 0.0, 1.0]])
    faces, z, _ = surface.ray_first(origins, dirs)
    assert faces[0] >= 0 and z[0] == pytest.approx(0.25, abs=1e-3)
    hits = list(surface.intersections(np.array([0.0, 0.0, -0.3]), np.array([[0.0, 0.0, 0.0]])))
    assert len(hits) == 2
    assert hits[0][2] == pytest.approx(-0.05, abs=1e-3)
    assert hits[1][2] == pytest.approx(0.05, abs=1e-3)


def test_missing_object_references_do_not_teleport_to_identity():
    from v2d.common.interaction import object_reference

    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[[1, 3], 0, 3] = [2, 4]
    poses[[1, 3], :3, :3] = Rotation.from_euler("z", [[170], [-170]], degrees=True).as_matrix()
    valid = np.array([False, True, False, True, False])
    data = dict(object_to_world_transform=poses, object_is_valid=valid)
    reference = object_reference(data)
    np.testing.assert_allclose(reference[:, 0, 3], [2, 2, 3, 4, 4])
    assert reference[2, 0, 0] == pytest.approx(-1)
    assert not valid[2] and poses[2, 0, 3] == 0
    data["camera_is_valid"] = np.array([True, True, True, False, True])
    np.testing.assert_allclose(object_reference(data)[:, 0, 3], 2)
    valid[:] = False
    with pytest.raises(ValueError, match="No valid"):
        object_reference(data)
