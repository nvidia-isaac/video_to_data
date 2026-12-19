# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2d_gaussian_wrapping (COLMAP builder, patcher, runner, docker wrapper)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from v2d.common.datatypes import CameraIntrinsics, DepthImage, Transform3d
from v2d.gaussian_wrapping.docker import run_reconstruct_scene as docker_wrapper
from v2d.gaussian_wrapping.lib import (
    apply_static_mask_patch,
    colmap_dataset,
    reconstruct_scene,
)


def _read_colmap_cameras_bin(path: Path) -> dict[int, tuple[int, int, int, tuple[float, ...]]]:
    cameras = {}
    with path.open("rb") as f:
        (num_cams,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_cams):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            assert model_id == 1  # PINHOLE
            params = struct.unpack("<4d", f.read(32))
            cameras[cam_id] = (model_id, width, height, params)
    return cameras


def _read_colmap_images_bin(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, int, str]]:
    images = {}
    with path.open("rb") as f:
        (num_imgs,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_imgs):
            vals = struct.unpack("<idddddddi", f.read(64))
            img_id = vals[0]
            qvec = np.array(vals[1:5], dtype=np.float64)
            tvec = np.array(vals[5:8], dtype=np.float64)
            cam_id = vals[8]
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            (num_pts2d,) = struct.unpack("<Q", f.read(8))
            if num_pts2d:
                f.read(24 * num_pts2d)
            images[img_id] = (qvec, tvec, cam_id, name_bytes.decode("utf-8"))
    return images


def _read_colmap_points3d_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyzs = []
    rgbs = []
    with path.open("rb") as f:
        (num_pts,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_pts):
            props = struct.unpack("<QdddBBBd", f.read(43))
            xyzs.append(props[1:4])
            rgbs.append(props[4:7])
            (track_len,) = struct.unpack("<Q", f.read(8))
            if track_len:
                f.read(8 * track_len)
    return np.asarray(xyzs, dtype=np.float64), np.asarray(rgbs, dtype=np.uint8)


def _make_synthetic_v2d_inputs(
    root: Path,
    *,
    n_frames: int = 4,
    width: int = 32,
    height: int = 24,
    with_depth: bool = True,
    with_masks: bool = True,
    pose_convention: str = "camera_to_world",
) -> dict[str, Path]:
    frames_dir = root / "frames"
    poses_dir = root / "poses"
    depth_dir = root / "depth"
    masks_dir = root / "masks"
    frames_dir.mkdir(parents=True)
    poses_dir.mkdir(parents=True)
    if with_depth:
        depth_dir.mkdir(parents=True)
    if with_masks:
        (masks_dir / "1").mkdir(parents=True)
        (masks_dir / "2").mkdir(parents=True)

    intr = CameraIntrinsics(fx=30.0, fy=30.0, cx=16.0, cy=12.0, width=width, height=height)
    intrinsics_path = root / "intrinsics_stable.json"
    intr.save(str(intrinsics_path))

    for i in range(n_frames):
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[:, :, 0] = 40 + i * 20
        rgb[:, :, 1] = 120
        rgb[:, :, 2] = 200
        Image.fromarray(rgb, mode="RGB").save(frames_dir / f"{i:06d}.png")

        angle = 0.1 * i
        R_c2w = Rotation.from_euler("y", angle).as_matrix()
        t_c2w = np.array([0.2 * i, 0.0, 0.0], dtype=np.float64)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = t_c2w
        mat = c2w if pose_convention == "camera_to_world" else np.linalg.inv(c2w)
        q_xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat()
        Transform3d(
            rotation=[float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])],
            translation=[float(v) for v in mat[:3, 3]],
            scale=[1.0, 1.0, 1.0],
        ).save(str(poses_dir / f"{i:06d}.json"))

        if with_depth:
            # Left half at depth 1.0m (dynamic region), right half at depth 3.0m (static scene).
            depth_arr = np.full((height, width), 3.0, dtype=np.float32)
            depth_arr[:, : width // 2] = 1.0
            DepthImage(depth=depth_arr).save(str(depth_dir / f"{i:06d}.png"))

        if with_masks:
            # Track 1 masks top-left dynamic region; track 2 masks bottom-left dynamic region.
            m1 = np.zeros((height, width), dtype=np.uint8)
            m1[: height // 2, : width // 2] = 255
            Image.fromarray(m1, mode="L").save(masks_dir / "1" / f"{i:06d}.png")

            m2 = np.zeros((height, width), dtype=np.uint8)
            m2[height // 2 :, : width // 2] = 255
            Image.fromarray(m2, mode="L").save(masks_dir / "2" / f"{i:06d}.png")

    return {
        "frames_dir": frames_dir,
        "poses_dir": poses_dir,
        "intrinsics_path": intrinsics_path,
        "depth_dir": depth_dir,
        "masks_dir": masks_dir,
    }


def test_colmap_quaternion_roundtrip():
    rng = np.random.default_rng(42)
    rotations = [
        np.eye(3),
        Rotation.from_euler("x", np.pi).as_matrix(),
        Rotation.from_euler("y", np.pi).as_matrix(),
        Rotation.from_euler("z", np.pi).as_matrix(),
        *[Rotation.random(random_state=rng).as_matrix() for _ in range(20)],
    ]
    for R in rotations:
        q = colmap_dataset.rotmat_to_colmap_qvec(R)
        assert q.shape == (4,)
        assert q[0] >= 0.0
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-12)
        R_back = colmap_dataset.colmap_qvec_to_rotmat(q)
        np.testing.assert_allclose(R_back, R, atol=1e-10)


@pytest.mark.parametrize("pose_convention", ["camera_to_world", "world_to_camera"])
def test_build_colmap_dataset_binaries_and_static_mask_filtering(tmp_path, pose_convention):
    inputs = _make_synthetic_v2d_inputs(tmp_path / "src", pose_convention=pose_convention)
    colmap_dir = tmp_path / "colmap"

    summary = colmap_dataset.build_colmap_dataset(
        frames_dir=str(inputs["frames_dir"]),
        intrinsics_path=str(inputs["intrinsics_path"]),
        camera_poses_dir=str(inputs["poses_dir"]),
        colmap_dir=str(colmap_dir),
        camera_pose_convention=pose_convention,
        depth_dir=str(inputs["depth_dir"]),
        masks_dir=str(inputs["masks_dir"]),
        dynamic_track_ids="all",
        depth_stride=1,
        voxel_size=0.0,
        max_init_points=100000,
        mask_dilation_px=0,
        write_static_masks=True,
    )

    assert summary.num_cameras == 1
    assert summary.num_images == 4
    assert summary.point_source == "depth_unprojection"
    assert summary.dynamic_track_ids == ("1", "2")
    assert summary.static_masks_dir is not None

    cams = _read_colmap_cameras_bin(colmap_dir / "sparse/0/cameras.bin")
    assert cams[1] == (1, 32, 24, (30.0, 30.0, 16.0, 12.0))

    imgs = _read_colmap_images_bin(colmap_dir / "sparse/0/images.bin")
    assert len(imgs) == 4
    # Verify frame 2 world-to-camera matches inverse of synthetic c2w.
    q2, t2, cam_id2, name2 = imgs[3]
    assert cam_id2 == 1
    assert name2 == "000002.png"
    R_w2c = colmap_dataset.colmap_qvec_to_rotmat(q2)
    expected_c2w_R = Rotation.from_euler("y", 0.2).as_matrix()
    expected_c2w_t = np.array([0.4, 0.0, 0.0])
    np.testing.assert_allclose(R_w2c, expected_c2w_R.T, atol=1e-6)
    np.testing.assert_allclose(t2, -expected_c2w_R.T @ expected_c2w_t, atol=1e-6)

    # Verify dynamic pixels (left half at depth=1.0m) were excluded from points3D.bin!
    xyz, rgb = _read_colmap_points3d_bin(colmap_dir / "sparse/0/points3D.bin")
    assert len(xyz) > 0
    assert rgb.shape == (len(xyz), 3)
    # In frame 0 (identity pose), every static point has z ~= 3.0m, never ~1.0m.
    # Even after small y-rotations (0..0.3 rad), x>=0 & z>=2.0 for all static points.
    assert float(xyz[:, 2].min()) > 2.0

    # Verify static_masks PNGs: left half is 0 (dynamic), right half is 255 (static).
    mask0 = np.asarray(Image.open(Path(summary.static_masks_dir) / "000000.png"))
    assert np.all(mask0[:, :16] == 0)
    assert np.all(mask0[:, 16:] == 255)


def test_build_colmap_dataset_fallback_without_depth(tmp_path):
    inputs = _make_synthetic_v2d_inputs(
        tmp_path / "src", n_frames=6, with_depth=False, with_masks=False
    )
    summary = colmap_dataset.build_colmap_dataset(
        frames_dir=str(inputs["frames_dir"]),
        intrinsics_path=str(inputs["intrinsics_path"]),
        camera_poses_dir=str(inputs["poses_dir"]),
        colmap_dir=str(tmp_path / "colmap"),
        frame_stride=2,
        max_frames=3,
    )
    assert summary.selected_frame_indices == (0, 2, 4)
    assert summary.point_source == "frustum_fallback"
    assert summary.num_points3d == 10000
    assert summary.static_masks_dir is None


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_static_mask_patch_applies_and_is_idempotent(tmp_path, newline):
    train_py = tmp_path / "gaussian_wrapping" / "train.py"
    train_py.parent.mkdir(parents=True)
    stub = (
        "        # Rendering loss\n"
        "        if args.decoupled_appearance or args.exposure_compensation:\n"
        "            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.uid)\n"
        "        else:\n"
        "            Ll1 = l1_loss(image, gt_image)\n"
        '        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0), padding="valid")\n'
        "        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)\n"
        "            depth_normal_loss = depth_normal_loss.mean()\n"
        '    parser.add_argument("--wandb_name", type=str, default=None)\n'
    )
    train_py.write_bytes(stub.replace("\n", newline).encode("utf-8"))

    assert not apply_static_mask_patch.is_patched(train_py)
    assert apply_static_mask_patch.patch_train_py(train_py) is True
    assert apply_static_mask_patch.is_patched(train_py)
    patched_bytes = train_py.read_bytes()
    assert b"--static_masks_dir" in patched_bytes
    assert b"image_for_loss" in patched_bytes
    # Idempotency check.
    assert apply_static_mask_patch.patch_train_py(train_py) is False
    assert train_py.read_bytes() == patched_bytes


def test_build_and_runtime_compat_patches_are_idempotent(tmp_path):
    # SOF Python 3.11+ mutable dataclass default patch (CRLF)
    sof_init = tmp_path / "sof_init.py"
    sof_init.write_bytes(
        (
            "from dataclasses import dataclass, asdict\r\n"
            "@dataclass\r\nclass SortSettings:\r\n"
            "    queue_sizes : SortQueueSizes = SortQueueSizes()\r\n"
            "@dataclass\r\nclass ExtendedSettings:\r\n"
            "    sort_settings : SortSettings = SortSettings()\r\n"
            "    culling_settings : CullingSettings = CullingSettings()\r\n"
            "    meshing_settings : MeshingSettings = MeshingSettings()\r\n"
        ).encode("utf-8")
    )
    assert apply_static_mask_patch.patch_sof_dataclasses(sof_init) is True
    assert apply_static_mask_patch.patch_sof_dataclasses(sof_init) is False
    sof_text = sof_init.read_text(encoding="utf-8")
    assert "from dataclasses import dataclass, asdict, field" in sof_text
    assert "= field(default_factory=SortQueueSizes)" in sof_text
    assert "= field(default_factory=MeshingSettings)" in sof_text

    # tetra_triangulation FindTorch.cmake CXX11 ABI patch
    find_torch = tmp_path / "FindTorch.cmake"
    find_torch.write_text(
        'string(APPEND CMAKE_CXX_FLAGS " -Wno-deprecated-declarations -D_GLIBCXX_USE_CXX11_ABI=0")\n',
        encoding="utf-8",
    )
    assert apply_static_mask_patch.patch_tetra_find_torch_abi(find_torch) is True
    assert apply_static_mask_patch.patch_tetra_find_torch_abi(find_torch) is False
    assert "TORCH_CXX11_ABI" in find_torch.read_text(encoding="utf-8")

    # scene/mesh.py headless nvdiffrast CUDA default patch
    mesh_py = tmp_path / "mesh.py"
    mesh_py.write_text(
        "        if use_opengl:\n"
        "            self.gl_context = dr.RasterizeGLContext()\n"
        "        else:\n"
        "            self.gl_context = dr.RasterizeCudaContext()\n",
        encoding="utf-8",
    )
    assert apply_static_mask_patch.patch_mesh_rasterizer_cuda(mesh_py) is True
    assert apply_static_mask_patch.patch_mesh_rasterizer_cuda(mesh_py) is False
    assert "V2D_GW_NVDIFFRAST_BACKEND" in mesh_py.read_text(encoding="utf-8")


def test_command_builders_and_mesh_naming(tmp_path):
    gw_root = tmp_path / "GaussianWrapping"
    train_py = gw_root / "gaussian_wrapping" / "train.py"
    train_py.parent.mkdir(parents=True)
    train_py.write_text("# [V2D_STATIC_MASK_PATCH] v2\n")

    static_masks = tmp_path / "colmap" / "static_masks"
    static_masks.mkdir(parents=True)

    train_cmd = reconstruct_scene.build_train_command(
        gw_root,
        colmap_dir=tmp_path / "colmap",
        model_dir=tmp_path / "model",
        rasterizer="ours",
        iterations=15000,
        resolution=2,
        max_gaussians=3000000,
        exposure_compensation=True,
        white_background=False,
        data_device="cpu",
        static_masks_dir=static_masks,
    )
    assert "--rasterizer" in train_cmd and train_cmd[train_cmd.index("--rasterizer") + 1] == "ours"
    assert train_cmd[train_cmd.index("--iterations") + 1] == "15000"
    assert train_cmd[train_cmd.index("--densify_until_iter") + 1] == "7500"
    assert train_cmd[train_cmd.index("--regularization_from_iter") + 1] == "3500"
    assert train_cmd[train_cmd.index("-r") + 1] == "2"
    assert "--static_masks_dir" in train_cmd

    assert (
        reconstruct_scene.expected_extracted_mesh_name(
            rasterizer="ours", isosurface_value=0.0, postprocess=True
        )
        == "mesh_ours_2pivots_post.ply"
    )
    assert (
        reconstruct_scene.expected_extracted_mesh_name(
            rasterizer="radegs", isosurface_value=0.2, postprocess=True
        )
        == "mesh_exact_computation_2pivots_transmittance_threshold_0.7_searched_post.ply"
    )


def test_reconstruct_static_scene_end_to_end_mocked(tmp_path, monkeypatch):
    inputs = _make_synthetic_v2d_inputs(tmp_path / "src")
    gw_root = tmp_path / "GaussianWrapping"
    train_py = gw_root / "gaussian_wrapping" / "train.py"
    train_py.parent.mkdir(parents=True)
    train_py.write_text("# [V2D_STATIC_MASK_PATCH] v2\n")

    recorded_cmds: list[list[str]] = []

    def fake_run_subprocess(cmd: list[str], cwd: Path) -> None:
        recorded_cmds.append(cmd)
        script_name = Path(cmd[1]).name
        model_dir = Path(cmd[cmd.index("-m") + 1])
        if script_name == "train.py":
            iters = cmd[cmd.index("--iterations") + 1]
            pc_path = model_dir / "point_cloud" / f"iteration_{iters}" / "point_cloud.ply"
            pc_path.parent.mkdir(parents=True, exist_ok=True)
            pc_path.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n")
        elif script_name == "pivot_based_mesh_extraction.py":
            box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
            box.visual.vertex_colors = np.full((len(box.vertices), 4), [120, 180, 210, 255], dtype=np.uint8)
            box.export(model_dir / "mesh_ours_2pivots_post.ply")
        elif script_name == "texture_mesh.py":
            in_mesh = Path(cmd[cmd.index("--mesh") + 1])
            n_iter = int(cmd[cmd.index("--n_iter") + 1])
            out_mesh = model_dir / f"{in_mesh.stem}_texture_refined_{n_iter - 1}{in_mesh.suffix}"
            box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
            box.visual.vertex_colors = np.full((len(box.vertices), 4), [200, 100, 50, 255], dtype=np.uint8)
            box.export(out_mesh)

    monkeypatch.setattr(reconstruct_scene, "_run_subprocess", fake_run_subprocess)

    out_dir = tmp_path / "static_scene"
    res = reconstruct_scene.reconstruct_static_scene(
        output_dir=str(out_dir),
        frames_dir=str(inputs["frames_dir"]),
        intrinsics_path=str(inputs["intrinsics_path"]),
        camera_poses_dir=str(inputs["poses_dir"]),
        depth_dir=str(inputs["depth_dir"]),
        masks_dir=str(inputs["masks_dir"]),
        scene_mesh_path=str(out_dir / "scene_mesh.ply"),
        scene_obj_path=str(out_dir / "scene_mesh.obj"),
        scene_gaussians_path=str(out_dir / "scene_gaussians.ply"),
        collision_mesh_path=str(out_dir / "scene_collision_mesh.obj"),
        iterations=1000,
        texture_iterations=20,
        gaussian_wrapping_root=str(gw_root),
    )

    assert [Path(c[1]).name for c in recorded_cmds] == [
        "train.py",
        "pivot_based_mesh_extraction.py",
        "texture_mesh.py",
    ]
    assert Path(res.scene_mesh_path).is_file()
    assert res.scene_obj_path and Path(res.scene_obj_path).is_file()
    assert res.scene_gaussians_path and Path(res.scene_gaussians_path).is_file()
    assert res.collision_mesh_path and Path(res.collision_mesh_path).is_file()
    assert Path(res.manifest_path).is_file()
    assert res.num_faces == 12

    manifest = json.loads(Path(res.manifest_path).read_text())
    assert manifest["method"] == "gaussian_wrapping"
    assert manifest["static_masks_used"] is True


def test_docker_wrapper_completeness_and_invocation(tmp_path, monkeypatch):
    lib_params = set(inspect.signature(reconstruct_scene.reconstruct_static_scene).parameters)
    docker_params = set(inspect.signature(docker_wrapper.run_reconstruct_scene).parameters)
    assert lib_params.issubset(docker_params), f"Missing wrapper params: {lib_params - docker_params}"

    captured = {}

    def fake_run_in_container(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(docker_wrapper, "run_in_container", fake_run_in_container)
    docker_wrapper.run_reconstruct_scene(
        output_dir=str(tmp_path / "out"),
        frames_dir=str(tmp_path / "frames"),
        intrinsics_path=str(tmp_path / "intrinsics.json"),
        camera_poses_dir=str(tmp_path / "poses"),
        depth_dir=str(tmp_path / "depth"),
        masks_dir=str(tmp_path / "masks"),
        dynamic_track_ids=[1, 2],
        rasterizer="radegs",
        iterations=15000,
        postprocess=False,
        refine_texture=False,
        use_static_masks=False,
    )
    assert captured["image"] == "v2d_gaussian_wrapping"
    assert captured["module"] == "v2d.gaussian_wrapping.lib.reconstruct_scene"
    assert captured["gpus"] is True
    assert captured["extra_args"]["dynamic_track_ids"] == "1,2"
    assert captured["extra_args"]["rasterizer"] == "radegs"
    assert captured["extra_args"]["iterations"] == 15000
    assert captured["extra_args"]["no_postprocess"] is True
    assert captured["extra_args"]["no_refine_texture"] is True
    assert captured["extra_args"]["no_static_masks"] is True


def test_gw_training_ray_matches_original_depth_and_masks(tmp_path):
    from v2d.common.static_masks import write_static_masks
    src = _make_synthetic_v2d_inputs(tmp_path / "src")
    k = CameraIntrinsics(30, 28, 13., 14., 32, 24)
    k.save(src["intrinsics_path"])
    slam_masks = write_static_masks(src["frames_dir"], src["masks_dir"], tmp_path / "slam", 0)
    src_mask = np.asarray(Image.open(Path(slam_masks) / "000000.png"))
    original = src["frames_dir"] / "000000.png"
    data = original.read_bytes()
    out = tmp_path / "dataset"
    kwargs = dict(frames_dir=src["frames_dir"], intrinsics_path=src["intrinsics_path"],
                  camera_poses_dir=src["poses_dir"], colmap_dir=out, depth_dir=src["depth_dir"],
                  masks_dir=src["masks_dir"], mask_dilation_px=0)
    colmap_dataset.build_colmap_dataset(**kwargs)
    result = colmap_dataset.build_colmap_dataset(**kwargs, center_for_gw=True)
    _, w, h, (fx, fy, cx, cy) = _read_colmap_cameras_bin(out / "sparse/0/cameras.bin")[1]
    assert (cx, cy) == ((w-1)/2, (h-1)/2)
    dx, dy = int(cx - k.cx), int(cy - k.cy)
    assert (dx, dy) == (5, 0)
    assert (20+dx-cx)/fx == pytest.approx((20-k.cx)/k.fx)
    assert (11+dy-cy)/fy == pytest.approx((11-k.cy)/k.fy)
    mask = np.asarray(Image.open(Path(result.static_masks_dir) / "000000.png"))
    np.testing.assert_array_equal(mask[dy:dy+24, dx:dx+32], src_mask)
    assert not mask[:, :dx].any() and not mask[24:].any()
    assert original.read_bytes() == data
    assert Image.open(out / "images/000000.png").size == (w, h)
    key = reconstruct_scene._training_key(out, Path(result.static_masks_dir), ["ours"])
    assert key != reconstruct_scene._training_key(out, None, ["ours"])


def test_losses_exclude_neighbour_occlusion_and_exposure_offset(tmp_path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from v2d.gaussian_wrapping.lib.static_supervision import (
        interior, mask_correspondences, masked_mean, masked_photometric,
    )
    h, w = 19, 25
    mask = torch.ones(1, h, w, dtype=torch.bool)
    mask[0, 7, 8] = False
    image = torch.ones(3, h, w, requires_grad=True)
    offset = torch.tensor(0.25, requires_grad=True)
    cost = masked_photometric(image, torch.zeros_like(image), mask, 0., None, lambda x: x + offset)
    cost.backward()
    assert cost.item() == pytest.approx(1.25) and offset.grad.item() == pytest.approx(1.)
    assert not image.grad[:, 7, 8].any()
    assert masked_mean(image.detach()[0], ~torch.ones_like(mask[0])).item() == 0
    assert not interior(mask, 1)[0, 7, 9]
    src = SimpleNamespace(image_name="src", _static_masks_dir=str(tmp_path))
    dst = SimpleNamespace(image_name="dst", original_image=image, Fx=1, Fy=1, Cx=0, Cy=0)
    Image.fromarray(mask[0].numpy().astype(np.uint8) * 255).save(tmp_path / "src.png")
    valid = np.ones((h, w), dtype=np.uint8) * 255
    valid[7, 16] = 0
    Image.fromarray(valid).save(tmp_path / "dst.png")
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    pts = torch.stack([x+2, y, torch.ones_like(x)], -1).float()
    filtered = mask_correspondences(torch.ones_like(mask[0]), src, dst, pts, 1)
    assert not filtered[7, 8] and not filtered[7, 14] and not filtered[7, 15]
    assert filtered[7, 4] and not filtered[:, -2:].any()


def test_patch_covers_both_matchers_and_early_reduction(tmp_path):
    patch = apply_static_mask_patch
    train = tmp_path / "train.py"
    train.write_text("\n".join([patch._LOSS_ANCHOR, patch._EARLY_MEAN, patch._DEPTH_NORMAL_ANCHOR, patch._CLI_ANCHOR]))
    patch.patch_train_py(train)
    assert patch._EARLY_MEAN not in train.read_text()
    assert "masked_mean(depth_normal_loss" in train.read_text()
    mv = tmp_path / "multiview_gggs.py"
    mv.write_text("            weights[~d_mask] = 0\n" * 2)
    assert patch.patch_multiview_py(mv)
    assert not patch.patch_multiview_py(mv)
    assert mv.read_text().count("d_mask = mask_correspondences") == 2


def test_texture_optimisation_uses_static_support(tmp_path):
    tex = tmp_path / "texture_mesh.py"
    tex.write_text('''def train():
    parser.add_argument("--n_iter", type=int)
    for _ in range(args.n_iter):
        Ll1 = l1_loss(mesh_rgb, gt_image)
        ssim_value = fused_ssim(mesh_rgb.unsqueeze(0), gt_image.unsqueeze(0))
        loss = ((1.0 - args.lambda_dssim) * Ll1 + args.lambda_dssim * (1.0 - ssim_value))
        loss.backward()
''')
    assert apply_static_mask_patch.patch_texture_mesh_py(tex)
    assert not apply_static_mask_patch.patch_texture_mesh_py(tex)
    assert "valid = static_mask(cameras[viewpoint_idx]" in tex.read_text()
    assert "loss = masked_photometric(mesh_rgb, gt_image" in tex.read_text()
    compile(tex.read_text(), str(tex), "exec")


def test_training_cache_tracks_mask_and_calibration_changes(tmp_path):
    masks = tmp_path / "static_masks"
    masks.mkdir()
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    key = reconstruct_scene._training_key
    (sparse / "cameras.bin").write_bytes(b"k1")
    (masks / "000000.png").write_bytes(b"first")
    a = key(tmp_path, masks, [15000])
    (masks / "000000.png").write_bytes(b"other")
    b = key(tmp_path, masks, [15000])
    (sparse / "cameras.bin").write_bytes(b"k2")
    c = key(tmp_path, masks, [15000])
    assert len({a, b, c, key(tmp_path, None, [15000]), key(tmp_path, masks, [30000])}) == 5
    assert c == key(tmp_path, masks, [15000])


def test_fusion_preserves_rays_and_distinguishes_occlusion_from_free_space():
    k = CameraIntrinsics(2, 2, 1., 0., 4, 1)
    points = np.array([[-.5, 0, 1], [0, 0, 1], [.5, 0, 1], [1, 0, 1.]])
    static = np.array([[True, True, True, False]])
    neighbours = [(np.eye(4), k, np.array([[z, .5, 2., 2.]]), static) for z in (1.02, 1.04)]
    fused, keep, support = colmap_dataset._fuse_static_rays(points, np.eye(4), neighbours, .1, 10.)
    np.testing.assert_allclose(fused[0], points[0] * 1.02)
    np.testing.assert_array_equal(keep, [True, True, False, True])
    np.testing.assert_array_equal(support, [2, 0, 0, 0])
