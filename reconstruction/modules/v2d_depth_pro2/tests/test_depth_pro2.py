# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for v2d_depth_pro2 weight resolution, I/O, wrappers, and pipeline wiring."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from PIL import Image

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
    _mount("v2d.depth", MODULES_DIR / "v2d_depth")
    _mount("v2d.depth.lib", MODULES_DIR / "v2d_depth" / "lib")
    _mount("v2d.docker", MODULES_DIR / "v2d_docker")
    _mount("v2d.depth_pro2", MODULES_DIR / "v2d_depth_pro2")
    _mount("v2d.depth_pro2.lib", MODULES_DIR / "v2d_depth_pro2" / "lib")
    _mount("v2d.depth_pro2.docker", MODULES_DIR / "v2d_depth_pro2" / "docker")


_ensure_v2d_namespace()

from v2d.common.datatypes import CameraIntrinsics, DepthImage  # noqa: E402
from v2d.depth.lib.stabilize_intrinsics import stabilize_intrinsics  # noqa: E402
from v2d.depth_pro2.docker.run_download_weights import run_download  # noqa: E402
from v2d.depth_pro2.docker.run_image_to_depth import run_image_to_depth  # noqa: E402
from v2d.depth_pro2.docker.run_video_to_depth import run_video_to_depth  # noqa: E402
from v2d.depth_pro2.lib._depth_pro2 import (  # noqa: E402
    APPLE_CDN_FILENAMES,
    APPLE_CDN_FOV_FILENAME,
    build_intrinsics,
    resolve_input_f_px,
    resolve_weights,
    sanitize_depth,
    unproject_depth,
    validity_mask,
)
from v2d.depth_pro2.lib.image_to_depth import image_to_depth  # noqa: E402
from v2d.depth_pro2.lib.video_to_depth import video_to_depth  # noqa: E402


class _FakeTensor:
    def __init__(self, arr: np.ndarray | float):
        self._arr = np.asarray(arr, dtype=np.float32)

    def float(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def item(self) -> float:
        return float(self._arr)


class _FakeNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> None:
        return None


def _fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.no_grad = _FakeNoGrad  # type: ignore[attr-defined]
    return mod


def test_resolve_weights_hf_layout(tmp_path: Path) -> None:
    model_dir = tmp_path / "depthpro2-l"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "model.safetensors").write_bytes(b"weights")
    fov_dir = tmp_path / "fov"
    fov_dir.mkdir()
    (fov_dir / "model.safetensors").write_bytes(b"fov")

    resolved = resolve_weights(str(tmp_path), "depthpro2-l")
    assert resolved.format == "hf_dir"
    assert resolved.model_path == model_dir.resolve()
    assert resolved.fov_path == (fov_dir / "model.safetensors").resolve()
    assert resolved.model_preset == "depthpro2-l"


def test_resolve_weights_apple_cdn_pt_layout(tmp_path: Path) -> None:
    model_pt = tmp_path / APPLE_CDN_FILENAMES["depthpro2-l"]
    fov_pt = tmp_path / APPLE_CDN_FOV_FILENAME
    model_pt.write_bytes(b"model")
    fov_pt.write_bytes(b"fov")

    resolved = resolve_weights(str(tmp_path), "depthpro2-l")
    assert resolved.format == "pt"
    assert resolved.model_path == model_pt.resolve()
    assert resolved.fov_path == fov_pt.resolve()


def test_resolve_weights_allows_missing_fov_when_not_required(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    with pytest.raises(FileNotFoundError, match="focal-length"):
        resolve_weights(str(tmp_path), "depthpro2-l", require_fov=True)

    resolved = resolve_weights(str(tmp_path), "depthpro2-l", require_fov=False)
    assert resolved.format == "hf_dir"
    assert resolved.fov_path is None


def test_resolve_input_f_px_scales_with_resolution(tmp_path: Path) -> None:
    intr_path = tmp_path / "intrinsics.json"
    CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480).save(
        str(intr_path)
    )

    f_px, pp = resolve_input_f_px(str(intr_path), width=1280, height=960)
    assert f_px == pytest.approx(1200.0)
    assert pp == pytest.approx((640.0, 480.0))

    f_none, pp_default = resolve_input_f_px(None, width=640, height=480)
    assert f_none is None
    assert pp_default == pytest.approx((320.0, 240.0))


def test_sanitize_depth_and_geometry_helpers() -> None:
    raw = np.array([[1.5, np.nan], [0.0, np.inf], [-2.0, 3.0]], dtype=np.float32)
    clean = sanitize_depth(raw)
    assert clean[0, 0] == pytest.approx(1.5)
    assert np.isinf(clean[0, 1])
    assert np.isinf(clean[1, 0])
    assert np.isinf(clean[1, 1])
    assert np.isinf(clean[2, 0])
    assert clean[2, 1] == pytest.approx(3.0)

    # Round-trip through DepthImage uint16 PNG encoding with zero warnings.
    encoded = np.array(DepthImage(depth=clean).to_pil_image())
    assert encoded.dtype == np.uint16
    assert encoded[0, 1] == 0
    assert encoded[1, 1] == 0
    assert encoded[0, 0] > 0

    mask = validity_mask(clean)
    assert mask[0, 0] == 255
    assert mask[0, 1] == 0
    assert mask[2, 1] == 255

    intr = build_intrinsics(500.0, width=2, height=3)
    pts = unproject_depth(clean, intr)
    assert pts.shape == (3, 2, 3)
    assert pts[0, 0, 2] == pytest.approx(1.5)
    assert pts[0, 1, 2] == pytest.approx(0.0)


def test_video_to_depth_end_to_end_mocked(tmp_path: Path) -> None:
    frames = [
        np.full((16, 24, 3), fill_value=idx * 40, dtype=np.uint8)
        for idx in range(3)
    ]
    recorded: dict[str, object] = {}

    class _FakeModel:
        def infer_video(self, frame_iter, *, window, overlap, f_px, mode):
            items = list(frame_iter)
            recorded["n_frames"] = len(items)
            recorded["window"] = window
            recorded["overlap"] = overlap
            recorded["f_px"] = f_px
            recorded["mode"] = mode
            eff_f = 720.0 if f_px is None else float(f_px)
            for idx, _item in enumerate(items):
                depth = np.full((16, 24), 1.0 + 0.5 * idx, dtype=np.float32)
                yield {
                    "depth": _FakeTensor(depth),
                    "focallength_px": _FakeTensor(eff_f),
                }

    depth_dir = tmp_path / "depth"
    intr_dir = tmp_path / "intrinsics"
    points_dir = tmp_path / "points"
    mask_dir = tmp_path / "mask"
    known_intr_path = tmp_path / "known_intr.json"
    CameraIntrinsics(fx=810.0, fy=810.0, cx=11.0, cy=7.5, width=24, height=16).save(
        str(known_intr_path)
    )

    with (
        mock.patch.dict(sys.modules, {"torch": _fake_torch_module()}),
        mock.patch(
            "v2d.depth_pro2.lib.video_to_depth._iter_video_frames",
            return_value=iter(frames),
        ),
        mock.patch(
            "v2d.depth_pro2.lib.video_to_depth.load_depth_pro2",
            return_value=(_FakeModel(), lambda rgb: rgb),
        ) as load_mock,
    ):
        count = video_to_depth(
            video_path=str(tmp_path / "dummy.mp4"),
            depth_folder=str(depth_dir),
            intrinsics_folder=str(intr_dir),
            weights_path=str(tmp_path / "weights"),
            model_preset="depthpro2-l",
            window=8,
            overlap=2,
            mode="buffered",
            precision="bf16",
            input_intrinsics_path=str(known_intr_path),
            points_folder=str(points_dir),
            mask_folder=str(mask_dir),
        )

    assert count == 3
    assert recorded == {
        "n_frames": 3,
        "window": 8,
        "overlap": 2,
        "f_px": 810.0,
        "mode": "buffered",
    }
    load_mock.assert_called_once_with(
        weights_path=str(tmp_path / "weights"),
        model_preset="depthpro2-l",
        precision="bf16",
        require_fov=False,
    )

    d0 = DepthImage.load(str(depth_dir / "000000.png")).depth
    d2 = DepthImage.load(str(depth_dir / "000002.png")).depth
    assert d0.shape == (16, 24)
    assert float(np.median(d0)) == pytest.approx(1.0, rel=1e-2)
    assert float(np.median(d2)) == pytest.approx(2.0, rel=1e-2)

    stable = stabilize_intrinsics(str(intr_dir), str(tmp_path / "intrinsics_stable.json"))
    assert stable.fx == pytest.approx(810.0)
    assert stable.fy == pytest.approx(810.0)
    assert stable.cx == pytest.approx(11.0)
    assert stable.cy == pytest.approx(7.5)
    assert np.load(points_dir / "000000.npy").shape == (16, 24, 3)
    assert np.array(Image.open(mask_dir / "000000.png")).min() == 255


def test_image_to_depth_end_to_end_mocked(tmp_path: Path) -> None:
    img_path = tmp_path / "img.png"
    Image.fromarray(np.zeros((12, 20, 3), dtype=np.uint8)).save(img_path)

    class _FakeModel:
        def infer(self, tensor, *, f_px=None):
            assert f_px is None
            return {
                "depth": _FakeTensor(np.full((12, 20), 2.5, dtype=np.float32)),
                "focallength_px": _FakeTensor(640.0),
            }

    depth_out = tmp_path / "depth.png"
    intr_out = tmp_path / "intr.json"
    with (
        mock.patch.dict(sys.modules, {"torch": _fake_torch_module()}),
        mock.patch(
            "v2d.depth_pro2.lib.image_to_depth.load_depth_pro2",
            return_value=(_FakeModel(), lambda rgb: rgb),
        ),
    ):
        image_to_depth(
            image_path=str(img_path),
            depth_path=str(depth_out),
            intrinsics_path=str(intr_out),
            weights_path=str(tmp_path / "weights"),
        )

    loaded_d = DepthImage.load(str(depth_out)).depth
    loaded_k = CameraIntrinsics.load(str(intr_out))
    assert float(np.median(loaded_d)) == pytest.approx(2.5, rel=1e-2)
    assert loaded_k.fx == pytest.approx(640.0)
    assert loaded_k.cx == pytest.approx(10.0)
    assert loaded_k.cy == pytest.approx(6.0)


def test_docker_wrappers_invoke_depth_pro2_image(tmp_path: Path) -> None:
    with mock.patch("v2d.depth_pro2.docker.run_video_to_depth.run_in_container") as run_mock:
        run_video_to_depth(
            video_path=str(tmp_path / "in.mp4"),
            depth_folder=str(tmp_path / "depth"),
            intrinsics_folder=str(tmp_path / "intrinsics"),
            weights_path=str(tmp_path / "weights"),
            window=12,
            overlap=3,
            mode="buffered",
            precision="bf16",
            input_intrinsics_path=str(tmp_path / "k.json"),
            dev=True,
        )
    kwargs = run_mock.call_args.kwargs
    assert kwargs["image"] == "v2d_depth_pro2"
    assert kwargs["module"] == "v2d.depth_pro2.lib.video_to_depth"
    assert kwargs["gpus"] is True
    assert kwargs["extra_args"] == {
        "model_preset": "depthpro2-l",
        "window": 12,
        "overlap": 3,
        "mode": "buffered",
        "precision": "bf16",
    }
    assert "input_intrinsics_path" in kwargs["inputs"]

    with mock.patch("v2d.depth_pro2.docker.run_image_to_depth.run_in_container") as img_mock:
        run_image_to_depth(
            image_path=str(tmp_path / "img.png"),
            depth_path=str(tmp_path / "d.png"),
            intrinsics_path=str(tmp_path / "k.json"),
            weights_path=str(tmp_path / "weights"),
        )
    assert img_mock.call_args.kwargs["image"] == "v2d_depth_pro2"
    assert img_mock.call_args.kwargs["module"] == "v2d.depth_pro2.lib.image_to_depth"

    with mock.patch("v2d.depth_pro2.docker.run_download_weights.run_in_container") as dl_mock:
        run_download(output_dir=str(tmp_path / "w"))
    assert dl_mock.call_args.kwargs["image"] == "v2d_depth_pro2"
    assert dl_mock.call_args.kwargs["module"] == "v2d.depth_pro2.lib.download_weights"
    assert dl_mock.call_args.kwargs["extra_args"]["model_preset"] == "depthpro2-l"


def test_ego_reconstruction_cli_depth_pro2_flags() -> None:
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
    ]
    with mock.patch.object(sys, "argv", base):
        args = mod.parse_args()
        assert args.depth_pro2_weights == "data/weights/depth_pro2"
        assert args.depth_pro2_window == 16
        assert args.depth_pro2_overlap == 4
        assert args.depth_pro2_mode == "buffered"
        assert args.depth_pro2_precision == "auto"

    # Legacy --moge_weights flag alias still maps to depth_pro2_weights.
    with mock.patch.object(
        sys,
        "argv",
        [*base, "--moge_weights", "/w/dp2", "--depth_pro2_window", "8", "--depth_pro2_mode", "unbuffered"],
    ):
        args = mod.parse_args()
        assert args.depth_pro2_weights == "/w/dp2"
        assert args.depth_pro2_window == 8
        assert args.depth_pro2_mode == "unbuffered"
