# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2d_genia pose math, scene staging, view selection, and wrappers."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types
from unittest import mock

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation
import tifffile
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[4]
MODULES_DIR = REPO_ROOT / "reconstruction" / "modules"


def _ensure_v2d_namespace() -> None:
    if "v2d" not in sys.modules:
        pkg = types.ModuleType("v2d")
        pkg.__path__ = []
        sys.modules["v2d"] = pkg

    def _mount(pkg_name: str, directory: Path) -> None:
        if pkg_name in sys.modules:
            return
        mod = types.ModuleType(pkg_name)
        mod.__path__ = [str(directory)]
        sys.modules[pkg_name] = mod

    _mount("v2d.common", MODULES_DIR / "v2d_common")
    _mount("v2d.docker", MODULES_DIR / "v2d_docker")
    _mount("v2d.genia", MODULES_DIR / "v2d_genia")
    _mount("v2d.genia.lib", MODULES_DIR / "v2d_genia" / "lib")
    _mount("v2d.genia.docker", MODULES_DIR / "v2d_genia" / "docker")


_ensure_v2d_namespace()

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d  # noqa: E402
from v2d.genia.docker.run_download_weights import run_download  # noqa: E402
from v2d.genia.docker.run_image_to_mesh import run_image_to_mesh  # noqa: E402
from v2d.genia.docker.run_reconstruct_object import (  # noqa: E402
    _collect_manifest_volumes,
    run_reconstruct_object,
)
from v2d.genia.docker.view_selection import (  # noqa: E402
    compute_mask_quality,
    object_pose_to_equiv_c2w,
    select_static_views,
    select_tracked_object_views,
    should_run_second_pass,
)
from v2d.genia.lib.reconstruct_object import (  # noqa: E402
    build_genia_overrides,
    genia_pose_to_opencv_transform,
    parse_genia_final_outputs,
    reconstruct_object,
    resolve_sam3d_checkpoints_dir,
    stage_genia_scene,
)


def _se3_to_transform3d(T: np.ndarray) -> Transform3d:
    q_xyzw = Rotation.from_matrix(T[:3, :3]).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    return Transform3d(
        rotation=q_wxyz,
        translation=[float(x) for x in T[:3, 3]],
        scale=[1.0, 1.0, 1.0],
    )


def test_genia_pose_to_opencv_transform_matches_genia_projection() -> None:
    """Verify OpenCV Transform3d exactly reproduces GenIA's PyTorch3D -> R3 -> cam map."""
    rng = np.random.default_rng(7)
    pts_local = rng.normal(size=(64, 3))

    # Arbitrary non-trivial quaternion (wxyz), scale, translation, and camera c2w.
    rot = Rotation.from_euler("xyz", [25.0, -40.0, 115.0], degrees=True)
    q_xyzw = rot.as_quat()
    q_wxyz = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    R_q = rot.as_matrix()  # matches genia quaternion_to_matrix(wxyz)
    scale = np.array([0.18, 0.22, 0.15])
    trans = np.array([0.12, -0.07, 0.85])

    c2w_ref = np.eye(4, dtype=np.float64)
    c2w_ref[:3, :3] = Rotation.from_euler("zyx", [15.0, 10.0, -20.0], degrees=True).as_matrix()
    c2w_ref[:3, 3] = [0.3, -0.2, 0.1]

    # Reference GenIA forward path (core/final.py):
    #   vw_p3d = (v * s) @ R_q + t
    #   vw_r3  = vw_p3d with X, Y negated
    #   vc_r3  = vw_r3 @ w2c[:3,:3].T + w2c[:3,3]
    vw_p3d = (pts_local * scale) @ R_q + trans
    vw_r3 = vw_p3d.copy()
    vw_r3[:, :2] *= -1.0
    w2c_ref = np.linalg.inv(c2w_ref)
    expected_cam = vw_r3 @ w2c_ref[:3, :3].T + w2c_ref[:3, 3]

    tf = genia_pose_to_opencv_transform(q_wxyz, trans, scale, c2w_ref=c2w_ref)
    M = tf.to_matrix()
    actual_cam = (M[:3, :3] @ pts_local.T).T + M[:3, 3]

    np.testing.assert_allclose(actual_cam, expected_cam, atol=1e-6)
    # Determinant of rotation part (ignoring scale) must be +1 (proper rotation).
    R_tf = Rotation.from_quat([tf.rotation[1], tf.rotation[2], tf.rotation[3], tf.rotation[0]]).as_matrix()
    assert np.linalg.det(R_tf) == pytest.approx(1.0, abs=1e-6)


def test_resolve_sam3d_checkpoints_dir_layouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENIA_SAM3D_WEIGHTS", raising=False)
    ckpt = tmp_path / "hf-download" / "checkpoints" / "pipeline.yaml"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_text("dummy: 1\n")

    assert resolve_sam3d_checkpoints_dir(tmp_path) == ckpt.parent.resolve()

    override_dir = tmp_path / "custom_ckpts"
    override_dir.mkdir()
    (override_dir / "pipeline.yaml").write_text("dummy: 2\n")
    monkeypatch.setenv("GENIA_SAM3D_WEIGHTS", str(override_dir))
    assert resolve_sam3d_checkpoints_dir(tmp_path) == override_dir.resolve()


def test_stage_genia_scene_mvsynth_and_overrides(tmp_path: Path) -> None:
    w, h = 64, 48
    intr = CameraIntrinsics(fx=60.0, fy=60.0, cx=32.0, cy=24.0, width=w, height=h)

    views = []
    for i in range(2):
        rgb = np.full((h, w, 3), 100 + i * 20, dtype=np.uint8)
        rgb_path = tmp_path / f"rgb_{i}.png"
        Image.fromarray(rgb).save(rgb_path)

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[12:36, 16:48] = 255
        mask_path = tmp_path / f"mask_{i}.png"
        Image.fromarray(mask).save(mask_path)

        depth = np.full((h, w), 1.2 + 0.1 * i, dtype=np.float32)
        depth_path = tmp_path / f"depth_{i}.png"
        DepthImage(depth).save(str(depth_path))

        c2w = np.eye(4, dtype=np.float64)
        c2w[0, 3] = 0.2 * i
        views.append(
            {
                "frame_index": i * 10,
                "image_path": str(rgb_path),
                "mask_path": str(mask_path),
                "depth_path": str(depth_path),
                "c2w": c2w.tolist(),
            }
        )

    dataset_name, dataset_root, size = stage_genia_scene(
        views=views,
        staging_root=tmp_path / "staged",
        scene_name="obj",
        intrinsics=intr,
        use_gt_geometry=True,
        mask_depth_to_object=True,
    )
    assert dataset_name == "mvsynth"
    assert size == (w, h)

    scene_dir = dataset_root / "obj"
    seg0 = np.asarray(Image.open(scene_dir / "segmentations" / "00000.png"))
    assert set(np.unique(seg0).tolist()) == {0, 1}

    tiff0 = tifffile.imread(str(scene_dir / "gt" / "depth" / "00000.tiff"))
    assert tiff0.dtype == np.float32
    assert tiff0[0, 0] == 0.0  # background depth masked to 0
    assert tiff0[20, 30] == pytest.approx(1.2, abs=1e-2)

    cams = json.loads((scene_dir / "gt" / "cameras.json").read_text())
    assert cams["size"] == [w, h]
    assert len(cams["cameras"]) == 2
    np.testing.assert_allclose(cams["cameras"][0]["c2w"], np.eye(4), atol=1e-6)

    overrides = build_genia_overrides(
        dataset_name="mvsynth",
        dataset_root=dataset_root,
        scene_name="obj",
        output_dir=tmp_path / "run",
        num_views=2,
        depth_backend="gt",
        save_gaussian_ply=True,
        low_vram=True,
        seed=123,
    )
    assert "+experiment=mv_static" in overrides
    assert "dataset=mvsynth" in overrides
    assert "processing=ground_truth" in overrides
    assert "dataset.downscale_factor=1" in overrides
    assert "output.save_output_ply=true" in overrides
    assert "output.save_compressed_ply=false" in overrides
    assert "++finetuning.decoder_checkpoint_min_voxels=0" in overrides
    assert "processing.seed=123" in overrides


def test_reconstruct_object_end_to_end_mocked_genia(tmp_path: Path) -> None:
    w, h = 64, 48
    intr = CameraIntrinsics(fx=60.0, fy=60.0, cx=32.0, cy=24.0, width=w, height=h)
    intr_path = tmp_path / "intr.json"
    intr.save(str(intr_path))

    rgb_path = tmp_path / "frame.png"
    Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8)).save(rgb_path)
    mask_path = tmp_path / "mask.png"
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:38, 14:50] = 255
    Image.fromarray(mask).save(mask_path)
    depth_path = tmp_path / "depth.png"
    DepthImage(np.full((h, w), 0.9, dtype=np.float32)).save(str(depth_path))

    weights_dir = tmp_path / "weights"
    (weights_dir / "hf-download" / "checkpoints").mkdir(parents=True)
    (weights_dir / "hf-download" / "checkpoints" / "pipeline.yaml").write_text("ok: true\n")

    out_mesh = tmp_path / "out" / "mesh.obj"
    out_tf = tmp_path / "out" / "tf.json"
    out_intr = tmp_path / "out" / "intr_out.json"
    out_ply = tmp_path / "out" / "obj.ply"

    def _fake_genia(overrides: list[str], *, weights_dir: str | Path, low_vram: bool = False) -> None:
        out_arg = next(o.split("=", 1)[1] for o in overrides if o.startswith("output.output_dir="))
        final_dir = Path(out_arg) / "final"
        (final_dir / "meshes").mkdir(parents=True)
        (final_dir / "gaussians").mkdir(parents=True)
        box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        box.export(str(final_dir / "meshes" / "001.glb"))
        (final_dir / "gaussians" / "001.ply").write_bytes(b"ply\nend_header\n")
        poses_payload = {
            "objects": [
                {
                    "obj_idx": 1,
                    "mesh": "meshes/001.glb",
                    "ply": "gaussians/001.ply",
                    "transforms": [
                        {
                            "frame": 0,
                            "view": 0,
                            "rotation": [1.0, 0.0, 0.0, 0.0],
                            "translation": [0.1, -0.2, 0.9],
                            "scale": [0.2, 0.2, 0.2],
                        }
                    ],
                }
            ],
            "cameras": [
                {
                    "frame": 0,
                    "view": 0,
                    "c2w": np.eye(4).tolist(),
                    "K": intr.to_matrix().tolist(),
                }
            ],
        }
        (final_dir / "poses.json").write_text(json.dumps(poses_payload))

    with mock.patch("v2d.genia.lib.reconstruct_object._run_genia_subprocess", side_effect=_fake_genia):
        reconstruct_object(
            image_path=str(rgb_path),
            mask_path=str(mask_path),
            depth_path=str(depth_path),
            depth_intrinsics_path=str(intr_path),
            mesh_path=str(out_mesh),
            transform_path=str(out_tf),
            intrinsics_path=str(out_intr),
            gaussian_ply_path=str(out_ply),
            weights_dir=str(weights_dir),
            low_vram=False,
        )

    assert out_mesh.is_file()
    assert out_tf.is_file()
    assert out_intr.is_file()
    assert out_ply.is_file()
    tf = Transform3d.load(str(out_tf))
    # PyTorch3D -> OpenCV negates X and Y translation.
    np.testing.assert_allclose(tf.translation, [-0.1, 0.2, 0.9], atol=1e-6)
    np.testing.assert_allclose(tf.scale, [0.2, 0.2, 0.2], atol=1e-6)


def test_object_pose_to_equiv_c2w_rigid_invariance() -> None:
    """Any point on a rotating rigid object maps to the exact same world point."""
    rng = np.random.default_rng(42)
    pts_obj = rng.normal(scale=0.1, size=(32, 3))

    T_ref_obj = np.eye(4, dtype=np.float64)
    T_ref_obj[:3, :3] = Rotation.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True).as_matrix()
    T_ref_obj[:3, 3] = [0.0, 0.0, 0.8]

    T_t_obj = np.eye(4, dtype=np.float64)
    T_t_obj[:3, :3] = Rotation.from_euler("xyz", [-45.0, 110.0, 15.0], degrees=True).as_matrix()
    T_t_obj[:3, 3] = [0.15, -0.05, 0.65]

    p_ref = (T_ref_obj[:3, :3] @ pts_obj.T).T + T_ref_obj[:3, 3]
    p_t = (T_t_obj[:3, :3] @ pts_obj.T).T + T_t_obj[:3, 3]

    c2w_equiv = object_pose_to_equiv_c2w(T_ref_obj, T_t_obj)
    p_mapped = (c2w_equiv[:3, :3] @ p_t.T).T + c2w_equiv[:3, 3]

    np.testing.assert_allclose(p_mapped, p_ref, atol=1e-10)
    np.testing.assert_allclose(object_pose_to_equiv_c2w(T_ref_obj, T_ref_obj), np.eye(4), atol=1e-10)


def test_view_selection_static_and_two_pass_tracked(tmp_path: Path) -> None:
    w, h = 100, 100
    intr = CameraIntrinsics(fx=100.0, fy=100.0, cx=50.0, cy=50.0, width=w, height=h)
    intr_path = tmp_path / "intr.json"
    intr.save(str(intr_path))

    frames_dir = tmp_path / "frames"
    obj_masks_dir = tmp_path / "masks" / "1"
    hand_masks_dir = tmp_path / "masks" / "2"
    depth_dir = tmp_path / "depth"
    slam_dir = tmp_path / "slam_poses"
    poses_dir = tmp_path / "poses_smoothed"
    for d in (frames_dir, obj_masks_dir, hand_masks_dir, depth_dir, slam_dir, poses_dir):
        d.mkdir(parents=True)

    # Create 6 frames:
    # - Frame 0: ref frame, object stationary at [0, 0, 1] in world, camera at origin.
    # - Frame 1: camera orbits 25 deg around static object (should be picked in Pass 1).
    # - Frame 2: camera orbits 50 deg, but hand heavily occludes object (must be rejected).
    # - Frame 3: object moved in world by 0.25m & rotated 70 deg in hand (rejected in Pass 1, picked in Pass 2!).
    # - Frame 4: object moved & rotated 140 deg in hand (rejected in Pass 1, picked in Pass 2!).
    obj_world = np.array([0.0, 0.0, 1.0])
    for i in range(5):
        Image.fromarray(np.full((h, w, 3), 120, dtype=np.uint8)).save(frames_dir / f"{i:06d}.png")
        omask = np.zeros((h, w), dtype=np.uint8)
        omask[30:70, 30:70] = 255
        Image.fromarray(omask).save(obj_masks_dir / f"{i:06d}.png")

        hmask = np.zeros((h, w), dtype=np.uint8)
        if i == 2:
            hmask[25:75, 25:75] = 255  # full hand occlusion
        Image.fromarray(hmask).save(hand_masks_dir / f"{i:06d}.png")

        # Depth at object center.
        depth_m = 1.0 if i in (0, 1, 2) else 0.75
        DepthImage(np.full((h, w), depth_m, dtype=np.float32)).save(str(depth_dir / f"{i:06d}.png"))

        # Camera c2w for SLAM:
        c2w = np.eye(4, dtype=np.float64)
        if i in (1, 2):
            ang = math.radians(25.0 if i == 1 else 50.0)
            cam_pos = obj_world + np.array([math.sin(ang), 0.0, -math.cos(ang)])
            # Look from cam_pos toward obj_world (+Z camera axis points to obj_world).
            z_axis = obj_world - cam_pos
            z_axis /= np.linalg.norm(z_axis)
            y_axis = np.array([0.0, 1.0, 0.0])
            x_axis = np.cross(y_axis, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            c2w[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=1)
            c2w[:3, 3] = cam_pos
        _se3_to_transform3d(c2w).save(str(slam_dir / f"{i:06d}.json"))

        # Tracked object-to-camera pose for Pass 2:
        T_cam_obj = np.eye(4, dtype=np.float64)
        if i == 0:
            T_cam_obj[:3, 3] = [0.0, 0.0, 1.0]
        elif i == 1:
            # Same static object viewed from camera 1
            T_w_obj = np.eye(4, dtype=np.float64)
            T_w_obj[:3, 3] = obj_world
            T_cam_obj = np.linalg.inv(c2w) @ T_w_obj
        elif i == 2:
            T_cam_obj[:3, 3] = [0.0, 0.0, 1.0]
        elif i == 3:
            T_cam_obj[:3, :3] = Rotation.from_euler("y", 70.0, degrees=True).as_matrix()
            T_cam_obj[:3, 3] = [0.0, 0.0, 0.75]
        elif i == 4:
            T_cam_obj[:3, :3] = Rotation.from_euler("y", 140.0, degrees=True).as_matrix()
            T_cam_obj[:3, 3] = [0.0, 0.0, 0.75]
        _se3_to_transform3d(T_cam_obj).save(str(poses_dir / f"{i:06d}.json"))

    pass1 = select_static_views(
        frames_dir=str(frames_dir),
        object_masks_dir=str(obj_masks_dir),
        depth_dir=str(depth_dir),
        intrinsics_path=str(intr_path),
        reference_frame=0,
        slam_poses_dir=str(slam_dir),
        hand_masks_dirs=[str(hand_masks_dir)],
        max_views=4,
        min_angle_deg=10.0,
    )
    assert pass1["mode"] == "static_multiview"
    p1_frames = [v["frame_index"] for v in pass1["views"]]
    assert p1_frames == [0, 1]  # frame 2 rejected (hand), frames 3/4 rejected (object moved)

    pass2 = select_tracked_object_views(
        frames_dir=str(frames_dir),
        object_masks_dir=str(obj_masks_dir),
        depth_dir=str(depth_dir),
        object_poses_dir=str(poses_dir),
        intrinsics_path=str(intr_path),
        reference_frame=0,
        hand_masks_dirs=[str(hand_masks_dir)],
        max_views=4,
        min_angle_deg=15.0,
    )
    assert pass2["mode"] == "tracked_multiview"
    p2_frames = [v["frame_index"] for v in pass2["views"]]
    assert 0 in p2_frames
    assert 2 not in p2_frames  # hand-occluded frame still rejected
    assert 3 in p2_frames and 4 in p2_frames  # rotated in-hand views discovered!
    assert should_run_second_pass(pass1, pass2, min_gain_deg=15.0) is True


def test_mask_quality_penalizes_hand_and_border() -> None:
    obj = np.zeros((64, 64), dtype=bool)
    obj[20:44, 20:44] = True
    clean = compute_mask_quality(obj)
    assert clean["border_ratio"] == 0.0
    assert clean["hand_occlusion_ratio"] == 0.0

    hand = np.zeros((64, 64), dtype=bool)
    hand[20:44, 20:32] = True
    occluded = compute_mask_quality(obj, [hand], hand_dilate_px=0)
    assert occluded["hand_occlusion_ratio"] == pytest.approx(0.5, abs=1e-6)


def test_docker_wrappers_cli_and_manifest_volumes(tmp_path: Path) -> None:
    manifest_path = tmp_path / "views.json"
    img_dir = tmp_path / "frames"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    manifest_path.write_text(
        json.dumps(
            {
                "intrinsics_path": str(tmp_path / "intr.json"),
                "views": [
                    {
                        "frame_index": 0,
                        "image_path": str(img_dir / "000000.png"),
                        "mask_path": str(mask_dir / "000000.png"),
                    }
                ],
            }
        )
    )
    vols = _collect_manifest_volumes(str(manifest_path))
    assert f"{img_dir}:{img_dir}:ro" in vols
    assert f"{mask_dir}:{mask_dir}:ro" in vols

    with mock.patch("v2d.genia.docker.run_reconstruct_object.run_in_container") as run_mock:
        run_reconstruct_object(
            views_manifest_path=str(manifest_path),
            mesh_path=str(tmp_path / "mesh.obj"),
            transform_path=str(tmp_path / "tf.json"),
            intrinsics_path=str(tmp_path / "intr_out.json"),
            gaussian_ply_path=str(tmp_path / "obj.ply"),
            weights_dir=str(tmp_path / "weights"),
            low_vram=True,
        )
        run_mock.assert_called_once()
        kw = run_mock.call_args.kwargs
        assert kw["image"] == "v2d_genia"
        assert kw["module"] == "v2d.genia.lib.reconstruct_object"
        assert kw["gpus"] is True
        assert kw["outputs"]["gaussian_ply_path"] == str(tmp_path / "obj.ply")
        assert kw["extra_args"]["low_vram"] is True
        assert kw["extra_volumes"] == vols

    with mock.patch("v2d.genia.docker.run_reconstruct_object.run_in_container") as run_mock:
        run_image_to_mesh(
            image_path=str(img_dir / "000000.png"),
            mask_path=str(mask_dir / "000000.png"),
            mesh_path=str(tmp_path / "mesh.obj"),
            transform_path=str(tmp_path / "tf.json"),
            intrinsics_path=str(tmp_path / "intr_out.json"),
            weights_dir=str(tmp_path / "weights"),
        )
        run_mock.assert_called_once()
        assert run_mock.call_args.kwargs["module"] == "v2d.genia.lib.reconstruct_object"

    with mock.patch("v2d.genia.docker.run_download_weights.run_in_container") as dl_mock:
        run_download(output_dir=str(tmp_path / "weights"))
        dl_mock.assert_called_once()
        assert dl_mock.call_args.kwargs["image"] == "v2d_genia"
        assert dl_mock.call_args.kwargs["module"] == "v2d.genia.lib.download_weights"
