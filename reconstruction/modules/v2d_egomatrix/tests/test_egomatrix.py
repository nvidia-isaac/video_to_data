# SPDX-License-Identifier: Apache-2.0
"""CPU fixtures contain no MANO assets or model checkpoints."""

import json
import pickle
import sys

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image
from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d
from v2d.common.mano import load_mano_right_model
from v2d.common.result_bundle import write_result_bundle
from v2d.egomatrix.lib.contacts import (
    adjacency,
    contact_intervals,
    diverse_starts,
    dominant_cluster,
    stable_contacts,
    temporal_path,
)
from v2d.egomatrix.lib.geometry import Mano, Surface, array, rotation
from v2d.egomatrix.lib.observations import anchor
from v2d.egomatrix.lib.run import load_haco, reconstruct
from v2d.pipelines.export_result_threejs_scene import _mano_forward_camera


def toy_model(root):
    # Closed articulated proxy, 16 joints with nonzero rest wrist.
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.02)
    v = np.asarray(mesh.vertices)
    j = np.zeros((16, len(v)))
    j[:, 0] = 1
    j[1:, 1] = 0.5
    j[1:, 0] = 0.5
    w = np.zeros((len(v), 16))
    w[:, 0] = v[:, 0] < 0
    w[:, 1] = 1 - w[:, 0]
    raw = {
        "v_template": v,
        "f": mesh.faces,
        "weights": w,
        "J_regressor": j,
        "shapedirs": np.zeros((*v.shape, 10)),
        "posedirs": np.zeros((*v.shape, 135)),
        "kintree_table": np.array(
            [[0, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14], range(16)]
        ),
    }
    (root / "MANO_RIGHT.pkl").write_bytes(pickle.dumps(raw))
    return load_mano_right_model(root)


@pytest.mark.parametrize("side", ["left", "right"])
def test_fk_matches_exporter(tmp_path, side):
    model = toy_model(tmp_path)
    m = Mano(model, np.zeros(10), side, "cpu")
    pose = torch.linspace(-0.15, 0.23, 45).view(1, 15, 3).requires_grad_()
    orient = torch.tensor([0.3, -0.5, 0.2])
    actual = m(pose)[0] @ rotation(orient * m.axis_sign).T + m.pivot
    expected = _mano_forward_camera(
        model, array(orient), array(pose).ravel(), np.zeros(10), np.zeros(3), side == "right", 1
    )
    np.testing.assert_allclose(array(actual), expected, atol=1e-7)
    actual.sum().backward()
    assert torch.isfinite(pose.grad).all() and pose.grad.norm() > 0


def test_contact_filter_requires_evidence_and_three_frames():
    conf = np.r_[np.zeros(4), np.ones(7), np.zeros(3), np.ones(5), np.zeros(6)]
    valid = np.ones(len(conf), bool)
    p = np.ones(len(conf))
    active, _ = contact_intervals(conf, p, valid)
    assert np.flatnonzero(active).tolist() == list(range(4, 19))
    p[12] = 0
    active, _ = contact_intervals(conf, p, valid)
    assert not active[12]
    assert not contact_intervals(np.ones(2), np.ones(2), valid[:2])[0].any()
    assert not contact_intervals(np.ones_like(conf), p, ~valid)[0].any()


def test_ray_search_includes_near_and_far_surfaces():
    box = trimesh.creation.box(extents=[0.08, 0.08, 0.04])
    mesh = Surface(box.vertices, box.faces)
    hand = np.array([[-0.01, 0.01, -0.02], [0, 0, -0.02], [0.01, 0.01, -0.02]])
    graph = adjacency(np.array([[0, 1, 2]]), 3)
    options = diverse_starts(mesh, hand, np.array([0.0, 0.0, -1]), np.ones(3), graph)
    assert options[0][0] == 0 and len(options) == 5
    assert {round(float(t[1, 2]), 3) for _, t in options} == {-0.02, 0.02}
    assert len(diverse_starts(mesh, hand, np.array([0.0, 0.0, -1]), np.zeros(3), graph)) == 1


def test_stabilization_is_on_surface_and_respects_release():
    points = np.array([[0.0, 0, 0], [0.001, 0, 0], [0.002, 0, 0], [0.1, 0, 0]])
    medoid, size = dominant_cluster(points)
    assert size == 3 and np.array_equal(medoid, points[1])
    assert dominant_cluster(points[:2]) is None
    box = trimesh.creation.box(extents=[0.08, 0.08, 0.04])
    mesh = Surface(box.vertices, box.faces)
    v = np.tile([[[-0.01, 0.01, -0.02], [0, 0, -0.02], [0.01, 0.01, -0.02]]], (6, 1, 1))
    normal = np.tile([0.0, 0.0, 1.0], (6, 3, 1))
    graph = adjacency(np.array([[0, 1, 2]]), 3)
    target, weight = stable_contacts(
        mesh,
        v,
        normal,
        np.tile([0.0, 0.0, -1.0], (6, 1)),
        np.zeros((6, 15, 3)),
        np.ones((6, 3)),
        np.array([1, 1, 1, 0, 1, 1], bool),
        graph,
        np.zeros(3),
    )
    assert np.allclose(target[:3, :, 2], -0.02)
    assert np.allclose(weight[:3].sum(1), 1)
    assert not weight[3:].any()


def test_dp_uses_geometry_over_candidate_ids():
    cost = np.array([[0, np.inf], [0, 0.1], [0, np.inf]])
    state = np.zeros((3, 2, 1))
    state[1, 0] = 0.1
    assert temporal_path(cost, state * 0, state).tolist() == [0, 1, 0]


def sequence(root, n=6):
    model = toy_model(root)
    for d in ("frames", "vidihand/2", "depth", "masks/2", "masks/1", "poses", "slam"):
        (root / d).mkdir(parents=True)
    (root / "hand_tracks.json").write_text(
        json.dumps({"tracks": [{"object_id": 2, "is_right": True}]})
    )
    (root / "object_track.json").write_text('{"object_id":1}')
    CameraIntrinsics(300, 300, 48, 40, 96, 80).save(root / "intrinsics_stable.json")
    trimesh.creation.box(extents=[0.08, 0.08, 0.06]).export(root / "box.obj")
    y, x = np.mgrid[:80, :96]
    radius2 = (x - 48) ** 2 + (y - 40) ** 2
    m = radius2 <= 6**2
    for i in range(n):
        name = f"{i:06d}"
        rec = {
            "mano": {"betas": [0.0] * 10, "hand_pose": [0.0] * 45, "global_orient": [0.0] * 3},
            "camera": {"cam_t": [0.0, 0.0, 0.946]},
        }
        (root / "vidihand/2" / (name + ".json")).write_text(json.dumps(rec))
        obj = (np.abs(x - 48) <= 12) & (np.abs(y - 40) <= 12) & ~m
        depth = np.where(
            m, 0.946 - np.sqrt(np.maximum(0.02**2 - radius2 * (0.94 / 300) ** 2, 0)), 0.97
        )
        DepthImage((depth / 1.25).astype(np.float32)).save(root / "depth" / (name + ".png"))
        Image.fromarray(m).save(root / "masks/2" / (name + ".png"))
        Image.fromarray(obj).save(root / "masks/1" / (name + ".png"))
        Image.fromarray(m).save(root / "frames" / (name + ".png"))
        for directory, xyz in [("poses", [0.0, 0.0, 1.0]), ("slam", [i * 0.001, 0.0, 0.0])]:
            Transform3d([1.0, 0.0, 0.0, 0.0], xyz, [1.0, 1.0, 1.0]).save(
                root / directory / (name + ".json")
            )
    work = root / "egomatrix"
    write_result_bundle(
        str(work / "initial"),
        str(root / "frames"),
        str(root / "intrinsics_stable.json"),
        str(root / "box.obj"),
        object_poses_dir=str(root / "poses"),
        right_hand_dir=str(root / "vidihand/2"),
        camera_to_world_dir=str(root / "slam"),
        source_manifest={"trust_object_scale": True},
    )
    p = np.broadcast_to(
        (model["v_template"][:, 2] > 0.01).astype(float), (n, len(model["v_template"]))
    )
    np.savez(root / "haco.npz", right=p)
    return model


def test_reconstruct_and_export(tmp_path, monkeypatch):
    root = tmp_path
    model = sequence(root)
    anchor(root, root / "egomatrix", model)
    reconstruct(root, root / "result", model, root / "haco.npz", 6, 8, "cpu")
    report = json.loads((root / "result/manifest.json").read_text())["egomatrix"]
    assert abs(report["depth_scale"] - 1.25) < 0.005
    assert report["contact_source"] == "haco" and report["right_contact_frames"] == 6
    with np.load(root / "result/result.npz") as data, np.load(root / "result/contacts.npz") as info:
        assert np.all(info["candidate_count"] == 5)
        assert not data["hand_left_is_valid"].any()
        for entity in ("object", "hand_right_wrist"):
            cam = data[entity + "_to_camera_transform"]
            np.testing.assert_allclose(np.linalg.det(cam[:, :3, :3]), 1, atol=1e-5)
            np.testing.assert_allclose(
                data["camera_to_world_transform"] @ cam,
                data[entity + "_to_world_transform"],
                atol=1e-6,
            )
        assert np.isfinite(info["right_gap_m"]).all()
        assert info["right_weight"].sum() > 0
        assert np.max(info["right_penetration_m"]) < 0.005
        from v2d.common.interaction import load_contacts

        tracks = load_contacts(root / "result/contacts.npz", 6)
        assert set(tracks) == {"right"}
        t = np.argmax(info["right_weight"].sum(1))
        transform = data["object_to_world_transform"][t]
        ids, w, points, inward = tracks["right"].in_world(t, transform)
        np.testing.assert_allclose(w.sum(), 1, atol=1e-5)
        np.testing.assert_allclose(
            (points - transform[:3, 3]) @ transform[:3, :3],
            info["right_target_object"][t, ids],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            inward @ transform[:3, :3], -info["right_normal_object"][t, ids], atol=1e-6
        )

    from v2d.pipelines import export_result_threejs_scene as exporter

    monkeypatch.setattr(exporter, "_write_three_vendor_assets", lambda _: None)
    viewer = exporter.export_scene(
        root / "result",
        root / "viewer",
        root / "frames",
        None,
        None,
        None,
        6,
        4,
        256,
        2.0,
        500,
        root,
    )
    assert viewer["meta"]["contact_source"] == "haco"
    np.testing.assert_allclose(
        viewer["frames"][t]["hands"]["right"]["contact_targets"], points, atol=1e-6
    )


def test_malformed_haco_is_not_silently_replaced(tmp_path):
    path = tmp_path / "haco.npz"
    np.savez(path, right=np.full((6, 778), np.nan))
    with pytest.raises(ValueError, match="finite"):
        load_haco(path, ["right"], (6, 778))


def test_monocular_host_never_imports_legacy_tracker():
    import subprocess

    pytest.importorskip("v2d.pipelines.run_ego_wilor")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class BlockLegacy:
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith("v2d.foundation_pose"):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockLegacy())
from v2d.pipelines.run_ego_reconstruction import _import_run_ego_wilor
assert callable(_import_run_ego_wilor())
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("stage", ["provided", "pass1", "pass2"])
def test_host_pipeline_uses_anchored_depth_and_refreshes_old_bundle(tmp_path, monkeypatch, stage):
    """Stub only perception/tracking, execute both real stages via the uv adapter."""
    import shutil
    from pathlib import Path

    from v2d.pipelines import run_ego_reconstruction as pipeline

    upstream = pytest.importorskip("v2d.pipelines.run_ego_wilor")
    sequence(tmp_path)
    (tmp_path / "models").mkdir()
    shutil.move(tmp_path / "MANO_RIGHT.pkl", tmp_path / "models/MANO_RIGHT.pkl")
    (tmp_path / "geocalib").mkdir()
    for name in ("intrinsics", "distortion", "gravity", "calibration"):
        (tmp_path / "geocalib" / (name + ".json")).write_text(
            '{"gravity":{"vector_camera":[0,-1,0]}}'
        )
    for name in ("prompts_overlay.png", "masks_overlay.mp4"):
        (tmp_path / name).touch()
    monkeypatch.setattr(upstream, "_vidihand_outputs_current", lambda *args: True)
    monkeypatch.setattr(upstream, "_sam2_prompt_artifacts_match", lambda *args: True)

    def fake_slam(**kwargs):
        assert Path(kwargs["align_to_depth_folder"]) == tmp_path / "egomatrix/depth"
        shutil.copytree(tmp_path / "slam", kwargs["poses_folder"])

    calls = []

    def fake_tracker(**kwargs):
        assert Path(kwargs["depth_dir"]) == tmp_path / "egomatrix/depth"
        folder = Path(kwargs["output_dir"])
        calls.append(folder.name)
        assert kwargs["trust_scale"] == (stage == "provided")
        assert Path(kwargs["slam_dir"]).parent == folder.parent
        assert kwargs["weights_dir"].endswith("point2pose")
        assert kwargs["mano_assets_root"]
        shutil.copytree(tmp_path / "poses", folder / "poses")
        shutil.copytree(tmp_path / "poses", folder / "measured")
        (folder / "measured/000002.json").unlink()
        shutil.copy2(kwargs["mesh_path"], folder / "mesh.obj")
        (folder / "tracking.json").write_text(
            json.dumps(
                {
                    "backend": "point2pose",
                    "mode": ["visual", "visual", "hand", "reacquired", "visual", "visual"],
                    "mesh_scale": 1.0,
                }
            )
        )

    def fake_views(**kw):
        if "object_poses_dir" in kw:
            measured = Path(kw["object_poses_dir"])
            assert measured.name == "measured" and not (measured / "000002.json").exists()
        return {"mode": "test", "metadata": {}, "views": [{"frame_index": 0}]}

    def fake_reconstruct(**kw):
        shutil.copy2(tmp_path / "box.obj", kw["mesh_path"])
        Transform3d.from_matrix(np.eye(4)).save(kw["transform_path"])

    monkeypatch.setattr(upstream, "select_static_views", fake_views)
    monkeypatch.setattr(upstream, "select_tracked_object_views", fake_views)
    monkeypatch.setattr(upstream, "should_run_second_pass", lambda *a, **kw: stage == "pass2")
    monkeypatch.setattr(upstream, "run_reconstruct_object", fake_reconstruct)

    def fake_scene(**kwargs):
        assert Path(kwargs["depth_dir"]) == tmp_path / "egomatrix/depth"
        assert Path(kwargs["camera_poses_dir"]).parent == Path(kwargs["output_dir"]).parent
        Path(kwargs["output_dir"]).mkdir(exist_ok=True)
        for key in ("scene_mesh_path", "scene_gaussians_path"):
            trimesh.creation.box().export(kwargs[key])
        for key in ("scene_obj_path", "collision_mesh_path"):
            shutil.copy2(tmp_path / "box.obj", kwargs[key])

    from v2d.pipelines import export_result_threejs_scene as exporter

    monkeypatch.setattr(exporter, "_write_three_vendor_assets", lambda _: None)
    monkeypatch.setattr(upstream, "run_gaussian_wrapping_scene", fake_scene)
    monkeypatch.setattr(upstream, "run_video_to_slam", fake_slam)
    monkeypatch.setattr(upstream, "run_point2pose", fake_tracker)
    monkeypatch.setenv("V2D_RUNTIME", "uv")
    monkeypatch.setenv("V2D_UV_ENV_MAP", json.dumps({"v2d_egomatrix": sys.executable}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--video",
            "clip.mp4",
            "--object_prompt",
            "box",
            "--output_dir",
            str(tmp_path),
            *(
                ["--object_mesh", str(tmp_path / "box.obj"), "--skip_object_scale_estimation"]
                if stage == "provided"
                else []
            ),
            "--run_slam",
            "--run_static_scene",
            "--export_threejs_result",
            "--run_gravity_alignment",
            "--mano_weights",
            str(tmp_path),
            "--egomatrix_coarse_steps",
            "3",
            "--egomatrix_local_steps",
            "3",
        ],
    )
    for folder in ("result", "result_slam", "result_slam_gravity_aligned"):
        shutil.copytree(tmp_path / "egomatrix/initial", tmp_path / folder)
    pipeline.run_from_args(pipeline.parse_args())
    bundle = tmp_path / "result_slam_gravity_aligned"
    meta = json.loads((bundle / "manifest.json").read_text())
    assert calls == (["pass1", "pass2"] if stage == "pass2" else [stage])
    assert meta["sources"]["object_tracking"]["backend"] == "point2pose"
    assert meta["egomatrix"]["propagated_frames"] == [2]
    assert meta["sources"]["pipeline"] == "egomatrix"
    assert meta["egomatrix"]["contact_source"] == "geometry"
    assert meta["gravity_alignment"]["target"] == "z_up"
    assert (bundle / "contacts.npz").is_file()
    assert (bundle / "scene_collision_mesh.obj").is_file()
    assert "contact_targets" in (bundle / "threejs_scene/scene_data.js").read_text()
    with np.load(bundle / "result.npz") as data:
        np.testing.assert_allclose(
            data["camera_to_world_transform"] @ data["object_to_camera_transform"],
            data["object_to_world_transform"],
            atol=1e-6,
        )


def test_obscured_pose_propagates_world_motion(tmp_path):
    from v2d.egomatrix.lib.object_motion import Observation, initialize

    sequence(tmp_path)
    with np.load(tmp_path / "egomatrix/initial/result.npz") as src:
        cameras = src["camera_to_world_transform"]
        obs = [Observation(t, None, None, None, 0) for t in src["object_to_camera_transform"]]
    obs[2] = None
    poses, mode, _ = initialize(
        obs, cameras, [{}] * len(obs), Surface.from_obj(tmp_path / "box.obj"), 1
    )
    assert mode[2:4].tolist() == ["hold", "reacquired"]
    world = cameras @ poses
    np.testing.assert_allclose(world[2], world[1], atol=1e-6)


def test_shared_grasp_and_release(tmp_path):
    root = tmp_path
    model = sequence(root, n=7)
    anchor(root, root / "egomatrix", model)
    path = root / "egomatrix/initial/result.npz"
    with np.load(path) as src:
        data = dict(src)
    for key in list(data):
        if key.startswith("hand_right"):
            data[key.replace("right", "left")] = data[key].copy()
    data["hand_left_is_valid"][3] = False
    np.savez(path, **data)
    (root / "hand_tracks.json").write_text(
        json.dumps(
            {"tracks": [{"object_id": 2, "is_right": True}, {"object_id": 2, "is_right": False}]}
        )
    )
    with np.load(root / "haco.npz") as src:
        p = src["right"].copy()
    p[4:] = 0
    np.savez(root / "haco.npz", right=p, left=p)
    reconstruct(root, root / "result", model, root / "haco.npz", 2, 2, "cpu")
    with np.load(root / "result/contacts.npz") as info:
        assert info["candidate_count"].tolist() == [25, 25, 25, 5, 1, 1, 1]
        assert not info["left_contact"][3]
        assert not info["right_weight"][4:].any()
    with np.load(root / "result/result.npz") as out:
        assert out["object_to_camera_transform"].shape == (7, 4, 4)
        assert not out["hand_left_is_valid"][3]
        np.testing.assert_array_equal(
            out["hand_left_finger_pose"][3], data["hand_left_finger_pose"][3]
        )


def test_missing_wrist_does_not_bias_dynamic_program():
    costs = np.array([[0, np.inf], [1.0, 0.0], [0, np.inf]])
    rel = np.zeros((3, 2, 12))
    world = np.zeros((3, 2, 24))
    rel[1, 1, 0] = world[1, 1, 12] = 0.8
    valid = np.array([[False], [True], [False]])
    assert temporal_path(costs, rel, world, valid).tolist() == [0, 1, 0]


def test_loader_interpolates_world_wrist_without_inventing_contact():
    from v2d.common.interaction import fill_hand_gaps

    valid = np.array([False, True, False, True, False])
    t = np.zeros((5, 3))
    t[[1, 3], 2] = [1.0, 3.0]
    r = np.zeros((5, 3))
    r[[1, 3], 2] = np.deg2rad([170, -170])
    fingers = np.tile(r, (1, 15))
    fill_hand_gaps(valid, t, r, fingers)
    np.testing.assert_allclose(t[:, 2], [1, 1, 2, 3, 3])
    np.testing.assert_allclose(abs(r[2, 2]), np.pi)
    np.testing.assert_allclose(abs(fingers[2, 2::3]), np.full(15, np.pi))
    assert not valid[2]


def test_object_scale_baked_once_and_no_contact_without_evidence(tmp_path):
    root = tmp_path
    model = sequence(root)
    anchor(root, root / "egomatrix", model)
    path = root / "egomatrix/initial/manifest.json"
    meta = json.loads(path.read_text())
    meta["sources"]["object_tracking"] = {"backend": "point2pose", "mesh_scale": 1.08}
    mesh_path = root / "egomatrix/initial/mesh.obj"
    trimesh.load(mesh_path, force="mesh").apply_scale(1.08).export(mesh_path)
    path.write_text(json.dumps(meta))
    for frame in (root / "egomatrix/depth").glob("*.png"):
        depth = DepthImage.load(str(frame)).depth
        depth[np.asarray(Image.open(root / "masks/1" / frame.name), bool)] *= 1.08
        DepthImage(depth).save(str(frame))
    np.savez(root / "haco.npz", right=np.zeros((6, len(model["v_template"]))))
    reconstruct(root, root / "result", model, root / "haco.npz", 2, 2, "cpu")
    report = json.loads((root / "result/manifest.json").read_text())["egomatrix"]
    assert report["object_scale_correction"] == pytest.approx(1.08, abs=0.002)
    assert report["right_gap_p95_mm"] is None
    mesh = trimesh.load(root / "result/mesh.obj", force="mesh")
    np.testing.assert_allclose(mesh.extents, np.array([0.08, 0.08, 0.06]) * 1.08, atol=0.0002)
    with (
        np.load(root / "result/result.npz") as data,
        np.load(root / "result/contacts.npz") as tracks,
    ):
        assert data["object_scale"] == 1.0
        assert not tracks["right_contact"].any()
        assert not tracks["right_weight"].any()
        assert (tracks["candidate_count"] == 1).all()


def test_no_hand_depth_overlap_rejected(tmp_path):
    model = sequence(tmp_path)
    for path in (tmp_path / "masks/2").glob("*.png"):
        path.unlink()
    with pytest.raises(ValueError, match="overlap"):
        anchor(tmp_path, tmp_path / "egomatrix", model)
