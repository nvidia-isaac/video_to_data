# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2d_vipe4d scale alignment, weight resolution, I/O, and CLI wiring."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[4]
MODULES_DIR = REPO_ROOT / "reconstruction" / "modules"


def _ensure_v2d_namespace() -> None:
    """Expose v2d.* packages from source tree without editable installs."""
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
    _mount("v2d.vipe4d", MODULES_DIR / "v2d_vipe4d")
    _mount("v2d.vipe4d.lib", MODULES_DIR / "v2d_vipe4d" / "lib")
    _mount("v2d.vipe4d.docker", MODULES_DIR / "v2d_vipe4d" / "docker")


_ensure_v2d_namespace()

from v2d.common.datatypes import DepthImage, Transform3d  # noqa: E402
from v2d.vipe4d.docker.run_video_to_slam import run_video_to_slam  # noqa: E402
from v2d.vipe4d.lib._vipe4d import (  # noqa: E402
    apply_translation_scale,
    resolve_weights,
    solve_global_scale,
    write_slam_outputs,
)


def test_resolve_weights_standard_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PI4_CHECKPOINT", raising=False)
    pi4_ckpt = tmp_path / "pi4" / "model.safetensors"
    pi4_ckpt.parent.mkdir(parents=True)
    pi4_ckpt.write_bytes(b"stub")
    droid_ckpt = tmp_path / "droid_slam" / "droid.pth"
    droid_ckpt.parent.mkdir(parents=True)
    droid_ckpt.write_bytes(b"stub")

    pi4_w, hub_dir = resolve_weights(str(tmp_path))
    assert pi4_w == str(pi4_ckpt.resolve())
    assert hub_dir == str(tmp_path.resolve())


def test_resolve_weights_direct_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PI4_CHECKPOINT", raising=False)
    ckpt = tmp_path / "custom.safetensors"
    ckpt.write_bytes(b"stub")

    pi4_w, hub_dir = resolve_weights(str(ckpt))
    assert pi4_w == str(ckpt.resolve())
    assert hub_dir is None


def test_solve_global_scale_ignores_dynamic_pixels() -> None:
    # Static background has true ratio ref / vipe = 2.5; dynamic hand region has ratio 0.2.
    h, w = 32, 32
    vipe_depth = np.full((h, w), 2.0, dtype=np.float32)
    ref_depth = np.full((h, w), 5.0, dtype=np.float32)
    static_mask = np.ones((h, w), dtype=bool)

    # Make 60% of the image dynamic with a wildly different depth ratio (0.2).
    static_mask[:20, :] = False
    ref_depth[:20, :] = 0.4

    scale = solve_global_scale(
        frame_indices=[0, 1],
        vipe_depths=[vipe_depth, vipe_depth],
        static_masks=[static_mask, static_mask],
        ref_depth_loader=lambda _idx: ref_depth,
    )
    assert scale == pytest.approx(2.5, rel=1e-4)


def test_solve_global_scale_falls_back_when_no_static_pixels() -> None:
    h, w = 16, 16
    vipe_depth = np.full((h, w), 2.0, dtype=np.float32)
    ref_depth = np.full((h, w), 3.0, dtype=np.float32)
    static_mask = np.zeros((h, w), dtype=bool)

    scale = solve_global_scale(
        frame_indices=[0],
        vipe_depths=[vipe_depth],
        static_masks=[static_mask],
        ref_depth_loader=lambda _idx: ref_depth,
    )
    assert scale == pytest.approx(1.5, rel=1e-4)


def test_apply_translation_scale_preserves_origin() -> None:
    c2w = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 3, axis=0)
    c2w[0, :3, 3] = [1.0, 2.0, 3.0]
    c2w[1, :3, 3] = [1.5, 2.0, 3.0]
    c2w[2, :3, 3] = [1.0, 3.0, 3.0]

    scaled = apply_translation_scale(c2w, 2.0)
    np.testing.assert_allclose(scaled[0, :3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(scaled[1, :3, 3], [2.0, 2.0, 3.0])
    np.testing.assert_allclose(scaled[2, :3, 3], [1.0, 4.0, 3.0])


def test_write_slam_outputs(tmp_path: Path) -> None:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], 2, axis=0)
    rot = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    poses[1, :3, :3] = rot
    poses[1, :3, 3] = [0.5, -0.25, 1.0]

    poses_dir = tmp_path / "slam_poses"
    traj_path = tmp_path / "slam_trajectory.txt"
    depth_dir = tmp_path / "slam_depth"
    vipe_depths = [np.full((16, 24), 1.5, dtype=np.float32), np.full((16, 24), 2.0, dtype=np.float32)]

    write_slam_outputs(
        frame_indices=[0, 5],
        c2w_poses=poses,
        poses_folder=str(poses_dir),
        trajectory_path=str(traj_path),
        depth_folder=str(depth_dir),
        vipe_depths=vipe_depths,
        source_hw=(32, 48),
        scale=2.0,
    )

    loaded_0 = Transform3d.load(str(poses_dir / "000000.json")).to_matrix()
    loaded_5 = Transform3d.load(str(poses_dir / "000005.json")).to_matrix()
    np.testing.assert_allclose(loaded_0, poses[0], atol=1e-5)
    np.testing.assert_allclose(loaded_5, poses[1], atol=1e-5)

    lines = traj_path.read_text().strip().splitlines()
    assert len(lines) == 2
    parts = lines[1].split()
    assert parts[0] == "5"
    np.testing.assert_allclose([float(x) for x in parts[1:4]], [0.5, -0.25, 1.0], atol=1e-6)

    d5 = DepthImage.load(str(depth_dir / "000005.png")).depth
    assert d5.shape == (32, 48)
    assert float(np.median(d5)) == pytest.approx(4.0, rel=1e-2)


def test_docker_wrapper_invokes_vipe4d_image(tmp_path: Path) -> None:
    with mock.patch("v2d.vipe4d.docker.run_video_to_slam.run_in_container") as run_mock:
        run_video_to_slam(
            video_path=str(tmp_path / "in.mp4"),
            poses_folder=str(tmp_path / "poses"),
            weights_path=str(tmp_path / "weights"),
            align_to_depth_folder=str(tmp_path / "depth"),
            trajectory_path=str(tmp_path / "traj.txt"),
            dev=True,
        )
    run_mock.assert_called_once()
    kwargs = run_mock.call_args.kwargs
    assert kwargs["image"] == "v2d_vipe4d"
    assert kwargs["module"] == "v2d.vipe4d.lib.video_to_slam"
    assert kwargs["gpus"] is True
    assert kwargs["pass_hf_token"] is True
    assert kwargs["dev"] is True
    assert "align_to_depth_folder" in kwargs["inputs"]
    assert "poses_folder" in kwargs["outputs"]


def test_ego_reconstruction_cli_flags() -> None:
    spec = importlib.util.spec_from_file_location(
        "run_ego_reconstruction",
        MODULES_DIR / "v2d_pipelines" / "run_ego_reconstruction.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base = [
        "prog",
        "--video",
        "clip.mp4",
        "--object_prompt",
        "mug",
        "--output_dir",
        "out",
        "--hand_tracking",
        "vidihand",
    ]

    with mock.patch.object(sys, "argv", [*base, "--run_slam"]):
        args = mod.parse_args()
        assert args.run_slam is True
        assert args.vipe4d_weights == "data/weights/vipe4d"

    # Legacy flag alias still maps to run_slam.
    with mock.patch.object(sys, "argv", [*base, "--run_droid_slam", "--slam_weights", "/w/vipe4d"]):
        args = mod.parse_args()
        assert args.run_slam is True
        assert args.vipe4d_weights == "/w/vipe4d"


def test_h2s_export_invalidates_old_filter_and_changed_ply(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "run_ego_reconstruction", MODULES_DIR / "v2d_pipelines" / "run_ego_reconstruction.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = tmp_path / "result"
    src.mkdir()
    (src / "result.npz").touch()
    ply = src / "scene_gaussians.ply"
    ply.touch()
    dataset = tmp_path / "result.h2s" / "dataset.json"
    dataset.parent.mkdir()
    dataset.write_text('{"metadata": {}}')
    args = types.SimpleNamespace(output_dir=tmp_path, undistort=False, video="clip.mp4")
    export = mock.Mock()
    with mock.patch.object(mod, "_import_h2s_exporter", return_value=export):
        assert mod._export_h2s_dataset(args, src) == dataset.parent
        export.assert_called_once()
        dataset.write_text('{"metadata": {"scene_export_version": 2}}')
        mod._export_h2s_dataset(args, src)
        export.assert_called_once()
        newer = dataset.stat().st_mtime_ns + 1_000_000_000
        os.utime(ply, ns=(newer, newer))
        mod._export_h2s_dataset(args, src)
        assert export.call_count == 2


def test_fixed_intrinsics_preserve_rays_and_intersect_prior(tmp_path):
    from v2d.common.datatypes import CameraIntrinsics
    from v2d.vipe4d.lib._vipe4d import _prepare_prior, _validate_calibration

    k = CameraIntrinsics(920., 880., 437.1, 289., 1024, 768)
    prior = types.SimpleNamespace(depth=np.ones((2, 192, 256)), dynamic=np.zeros((2, 192, 256)))
    prior.tracks_2d = np.array([[[16., 16.], [np.nan, np.nan], [33., 33.]]] * 2)
    prior.tracks_dynamic = np.zeros((2, 3))
    prior.dynamic[:, 0, 0] = 0.85
    static = np.ones((768, 1024), bool)
    static[64, 64] = False
    actual = _prepare_prior(prior, k, [4, 8], lambda i: static if i == 8 else None)
    np.testing.assert_allclose(actual, [230, 220, (437.1+.5)/4-.5, (289+.5)/4-.5])
    assert prior.dynamic[1, 16, 16] == 1 and prior.dynamic[0, 16, 16] == 0
    np.testing.assert_array_equal(prior.tracks_dynamic, [[0., 0., 0.], [1., 0., 0.]])
    assert prior.dynamic[1, 0, 0] == pytest.approx(0.85)
    down = k.resized(256, 192)
    _validate_calibration(k, [down, down.resized(1024, 768)], 2)
    with pytest.raises(ValueError, match="frame 1"):
        _validate_calibration(k, [down, CameraIntrinsics(230., 220., 0., 0., 256, 192)], 2)


def test_calibration_patch_is_scoped_and_idempotent(tmp_path):
    from v2d.vipe4d.lib.apply_calibration_patch import patch_pipeline
    source = tmp_path / "vipe4d.py"
    source.write_text("""class ViPE4DPipeline(Pipeline):
    def run(self, prior):
        slam_intrinsics = prior.shared_intrinsics()
        slam_intrinsics[2:] += 0.5
        return slam_intrinsics
""")
    assert patch_pipeline(source)
    assert not patch_pipeline(source)
    module = {"Pipeline": object}
    exec(source.read_text(), module)
    prior = types.SimpleNamespace(shared_intrinsics=lambda: np.ones(4))
    pipeline = module["ViPE4DPipeline"]()
    pipeline.v2d_prepare_prior = lambda _: np.array([9., 8., 7., 6.])
    np.testing.assert_allclose(pipeline.run(prior), [9, 8, 7.5, 6.5])
    np.testing.assert_allclose(module["ViPE4DPipeline"]().run(prior), [1, 1, 1.5, 1.5])


def test_external_mask_prevents_dynamic_scale_fallback():
    from v2d.vipe4d.lib._vipe4d import solve_global_scale_detailed
    z = np.ones((16, 16))
    scale, info = solve_global_scale_detailed(
        [0, 1], [z, z], [None, None], lambda i: z * (7 if i == 0 else 2),
        external_static_mask_loader=lambda i: np.full_like(z, i == 1, dtype=bool),
    )
    assert scale == pytest.approx(2.)
    assert info["valid_frames"] == 1


def test_static_track_transfer_resizes_masks_and_checks_unseen_samples():
    from v2d.common.datatypes import CameraIntrinsics
    from v2d.vipe4d.lib._vipe4d import _static_observations, _transfer_report
    k = CameraIntrinsics(200., 180., 100, 90, 200, 180)
    poses = np.repeat(np.eye(4)[None], 8, axis=0)
    poses[:, 0, 3] = np.arange(8) * .01
    uv = np.tile([[100., 90.], [80., 60.]], (8, 1, 1))
    uv[..., 0] -= poses[:, 0, 3, None] * k.fx
    prior = types.SimpleNamespace(
        depth=np.ones((8, 90, 100)), tracks_2d=(uv+.5)/2-.5,
        tracks_visibility=np.ones((8, 2)), tracks_dynamic=np.zeros((8, 2)),
        dynamic=np.zeros((8, 90, 100)),
    )
    prior.dynamic[0, 30, 40] = 1
    obs = _static_observations(prior, k)
    result = _transfer_report(poses, k, obs)
    assert result["tracks"] == 1 and result["samples"] == 4
    assert result["p95_px"] < 1e-6
    poses[1::2, 0, 3] += .02
    assert _transfer_report(poses, k, obs)["p50_px"] == pytest.approx(4.)
    poses[:, 0, 3] = 0
    assert _transfer_report(poses, k, (np.broadcast_to(obs[0][:1], obs[0].shape), obs[1]))["p50_px"] is None
