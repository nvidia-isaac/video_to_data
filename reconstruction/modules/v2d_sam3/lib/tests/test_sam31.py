# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


SAM3_LIB_DIR = Path(__file__).resolve().parents[1]
MODULES_DIR = Path(__file__).resolve().parents[3]


def _load_module(name: str, path: Path, extra_modules: dict[str, types.ModuleType] | None = None):
    extra_modules = extra_modules or {}
    previous = {k: sys.modules.get(k) for k in extra_modules}
    previous_target = sys.modules.get(name)
    sys.modules.update(extra_modules)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for k, prev in previous.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
        if previous_target is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous_target


def test_download_weights_defaults_to_modelscope_sam31(tmp_path: Path, monkeypatch):
    dl = _load_module("test_sam3_download_weights", SAM3_LIB_DIR / "download_weights.py")
    assert dl.DEFAULT_REPO_ID == "facebook/sam3.1"
    assert dl.DEFAULT_SOURCE == "modelscope"
    assert dl.MODELSCOPE_URL == "https://www.modelscope.cn/models/facebook/sam3.1"

    calls: list[tuple[str, str, str]] = []

    fake_ms = types.ModuleType("modelscope")
    fake_ms_hub = types.ModuleType("modelscope.hub")
    fake_ms_file = types.ModuleType("modelscope.hub.file_download")

    def fake_model_file_download(*, model_id: str, file_path: str, local_dir: str):
        calls.append((model_id, file_path, local_dir))
        dst = Path(local_dir) / file_path
        dst.write_bytes(b"ok")
        return str(dst)

    fake_ms_file.model_file_download = fake_model_file_download
    monkeypatch.delenv("V2D_WEIGHT_SOURCE", raising=False)
    monkeypatch.setitem(sys.modules, "modelscope", fake_ms)
    monkeypatch.setitem(sys.modules, "modelscope.hub", fake_ms_hub)
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", fake_ms_file)

    ckpt = dl.download_weights(str(tmp_path))

    assert ckpt == (tmp_path / "sam3.1_multiplex.pt").resolve()
    assert calls == [
        ("facebook/sam3.1", "config.json", str(tmp_path.resolve())),
        ("facebook/sam3.1", "sam3.1_multiplex.pt", str(tmp_path.resolve())),
    ]


def test_download_weights_auto_falls_back_from_modelscope_to_hf(tmp_path: Path, monkeypatch):
    dl = _load_module("test_sam3_download_weights_auto", SAM3_LIB_DIR / "download_weights.py")

    fake_ms = types.ModuleType("modelscope")
    fake_ms_hub = types.ModuleType("modelscope.hub")
    fake_ms_file = types.ModuleType("modelscope.hub.file_download")

    def fail_ms(**_kwargs):
        raise RuntimeError("modelscope offline")

    fake_ms_file.model_file_download = fail_ms

    hf_calls: list[tuple[str, str, str]] = []
    fake_hf = types.ModuleType("huggingface_hub")

    def fake_hf_download(*, repo_id: str, filename: str, local_dir: str):
        hf_calls.append((repo_id, filename, local_dir))
        dst = Path(local_dir) / filename
        dst.write_bytes(b"hf")
        return str(dst)

    fake_hf.hf_hub_download = fake_hf_download

    monkeypatch.delenv("V2D_WEIGHT_SOURCE", raising=False)
    monkeypatch.setitem(sys.modules, "modelscope", fake_ms)
    monkeypatch.setitem(sys.modules, "modelscope.hub", fake_ms_hub)
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", fake_ms_file)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    ckpt = dl.download_weights(str(tmp_path), source="auto")

    assert ckpt == (tmp_path / "sam3.1_multiplex.pt").resolve()
    assert hf_calls == [
        ("facebook/sam3.1", "config.json", str(tmp_path.resolve())),
        ("facebook/sam3.1", "sam3.1_multiplex.pt", str(tmp_path.resolve())),
    ]


def _make_video_to_masks_stubs():
    @dataclass
    class _Point:
        x: float
        y: float

    @dataclass
    class _Box:
        x0: float
        y0: float
        x1: float
        y1: float

    @dataclass
    class _Prompt:
        frame_index: int
        object_id: int
        points: list[_Point] | None = None
        point_labels: list[int] | None = None
        box: _Box | None = None
        mask_path: str | None = None
        text: str | None = None

    class _Prompts:
        def __init__(self, prompts):
            self.prompts = prompts

        @staticmethod
        def from_dict(d):
            prompts = []
            for p in d["prompts"]:
                prompts.append(
                    _Prompt(
                        frame_index=p["frame_index"],
                        object_id=p["object_id"],
                        points=[_Point(**pt) for pt in p["points"]] if p.get("points") else None,
                        point_labels=p.get("point_labels"),
                        box=_Box(**p["box"]) if p.get("box") else None,
                        mask_path=p.get("mask_path"),
                        text=p.get("text"),
                    )
                )
            return _Prompts(prompts)

    fake_torch = types.ModuleType("torch")

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    fake_torch.Tensor = _FakeTensor
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        get_device_capability=lambda: (8, 9),
    )

    class _NullCtx:
        def __enter__(self):
            return None

        def __exit__(self, *_args):
            return False

    fake_torch.inference_mode = lambda: _NullCtx()
    fake_torch.autocast = lambda **_kwargs: _NullCtx()
    fake_torch.bool = bool
    fake_torch.float32 = np.float32

    fake_cv2 = types.ModuleType("cv2")
    fake_v2d = types.ModuleType("v2d")
    fake_common = types.ModuleType("v2d.common")
    fake_dt = types.ModuleType("v2d.common.datatypes")
    fake_dt.Sam2Prompts = _Prompts
    fake_vid = types.ModuleType("v2d.common.video")
    fake_vid.FrameWriter = object

    stubs = {
        "torch": fake_torch,
        "cv2": fake_cv2,
        "v2d": fake_v2d,
        "v2d.common": fake_common,
        "v2d.common.datatypes": fake_dt,
        "v2d.common.video": fake_vid,
    }
    return stubs, _Prompt, _Box, _Point


def test_find_checkpoint_prefers_sam31_and_builds_multiplex_predictor(tmp_path: Path, monkeypatch):
    stubs, _, _, _ = _make_video_to_masks_stubs()
    vtm = _load_module("test_sam3_video_to_masks", SAM3_LIB_DIR / "video_to_masks.py", stubs)

    (tmp_path / "sam3.pt").write_bytes(b"v30")
    (tmp_path / "sam3.1_multiplex.pt").write_bytes(b"v31")
    assert Path(vtm._find_checkpoint(str(tmp_path))).name == "sam3.1_multiplex.pt"

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=r"modelscope\.cn/models/facebook/sam3\.1"):
        vtm._find_checkpoint(str(empty_dir))

    built_calls: list[dict] = []
    fake_sam3 = types.ModuleType("sam3")
    fake_builder = types.ModuleType("sam3.model_builder")

    def fake_build_multiplex(**kwargs):
        built_calls.append(kwargs)
        return types.SimpleNamespace(kind="multiplex", kwargs=kwargs)

    fake_builder.build_sam3_multiplex_video_predictor = fake_build_multiplex
    monkeypatch.delenv("SAM3_USE_FA3", raising=False)
    monkeypatch.setitem(sys.modules, "sam3", fake_sam3)
    monkeypatch.setitem(sys.modules, "sam3.model_builder", fake_builder)
    monkeypatch.setattr(vtm, "torch", stubs["torch"])

    pred = vtm._get_predictor(str(tmp_path))
    assert pred.kind == "multiplex"
    assert len(built_calls) == 1
    assert Path(built_calls[0]["checkpoint_path"]).name == "sam3.1_multiplex.pt"
    assert built_calls[0]["use_fa3"] is False
    assert built_calls[0]["use_rope_real"] is True


def test_start_session_handles_multiplex_init_state_without_offload_state_to_cpu():
    stubs, _, _, _ = _make_video_to_masks_stubs()
    vtm = _load_module("test_sam3_start_session", SAM3_LIB_DIR / "video_to_masks.py", stubs)

    received: list[dict] = []

    class FakeMultiplexModel:
        # Matches upstream Sam3MultiplexTrackingWithInteractivity.init_state
        # which omits offload_state_to_cpu.
        def init_state(
            self,
            resource_path,
            offload_video_to_cpu=False,
            async_loading_frames=False,
            use_torchcodec=False,
            use_cv2=False,
            input_is_mp4=False,
        ):
            received.append(
                {
                    "resource_path": resource_path,
                    "offload_video_to_cpu": offload_video_to_cpu,
                    "async_loading_frames": async_loading_frames,
                    "use_cv2": use_cv2,
                }
            )
            return {"num_frames": 1}

    class FakePredictor:
        def __init__(self):
            self.model = FakeMultiplexModel()
            self.async_loading_frames = False
            self._all_inference_states = {}

        def start_session(self, **_kwargs):
            raise AssertionError("should not call broken base start_session when offload_state_to_cpu is unsupported")

    pred = FakePredictor()
    sid = vtm._start_session(pred, "clip.mp4")

    assert sid in pred._all_inference_states
    assert pred._all_inference_states[sid]["state"] == {"num_frames": 1}
    assert received == [
        {
            "resource_path": "clip.mp4",
            "offload_video_to_cpu": False,
            "async_loading_frames": False,
            "use_cv2": True,
        }
    ]


def test_pcs_prompt_passes_is_last_batch_true_to_flush_multiplex_hotstart():
    stubs, _Prompt, _, _ = _make_video_to_masks_stubs()
    vtm = _load_module("test_sam3_pcs", SAM3_LIB_DIR / "video_to_masks.py", stubs)

    prop_calls: list[dict] = []

    class FakePredictor:
        def start_session(self, resource_path):
            return {"session_id": "s1"}

        def add_prompt(self, *, session_id, frame_idx, text=None, output_prob_thresh=0.5, **_kw):
            return {
                "frame_index": frame_idx,
                "outputs": {
                    "out_obj_ids": np.array([7]),
                    "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                    "out_probs": np.array([0.92]),
                },
            }

        def propagate_in_video(self, *, session_id, propagation_direction="both", start_frame_idx=None, output_prob_thresh=0.5, **kwargs):
            prop_calls.append(
                {
                    "session_id": session_id,
                    "propagation_direction": propagation_direction,
                    "start_frame_idx": start_frame_idx,
                    "output_prob_thresh": output_prob_thresh,
                    **kwargs,
                }
            )
            yield {
                "frame_index": 1,
                "outputs": {
                    "out_obj_ids": np.array([7]),
                    "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                },
            }

        def close_session(self, session_id):
            return {"is_success": True}

    prompt = _Prompt(frame_index=0, object_id=1, text="red mug")
    frames = vtm._run_pcs_prompt(
        predictor=FakePredictor(),
        resource="clip.mp4",
        prompt=prompt,
        kind="text",
        width=4,
        height=4,
        output_prob_thresh=0.5,
    )

    assert set(frames.keys()) == {0, 1}
    assert prop_calls == [
        {
            "session_id": "s1",
            "propagation_direction": "forward",
            "start_frame_idx": 0,
            "output_prob_thresh": 0.5,
            "is_last_batch": True,
        }
    ]


def test_pcs_prompt_splits_forward_and_backward_sessions_for_nonzero_ref_frame():
    stubs, _Prompt, _, _ = _make_video_to_masks_stubs()
    vtm = _load_module("test_sam3_pcs_bidir", SAM3_LIB_DIR / "video_to_masks.py", stubs)

    session_counter = 0
    prop_calls: list[dict] = []
    closed: list[str] = []

    class FakePredictor:
        def start_session(self, resource_path):
            nonlocal session_counter
            session_counter += 1
            return {"session_id": f"s{session_counter}"}

        def add_prompt(self, *, session_id, frame_idx, text=None, output_prob_thresh=0.5, **_kw):
            return {
                "frame_index": frame_idx,
                "outputs": {
                    "out_obj_ids": np.array([7]),
                    "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                    "out_probs": np.array([0.92]),
                },
            }

        def propagate_in_video(self, *, session_id, propagation_direction="both", start_frame_idx=None, output_prob_thresh=0.5, **kwargs):
            prop_calls.append(
                {
                    "session_id": session_id,
                    "propagation_direction": propagation_direction,
                    "start_frame_idx": start_frame_idx,
                    "output_prob_thresh": output_prob_thresh,
                    **kwargs,
                }
            )
            fidx = 6 if propagation_direction == "forward" else 4
            yield {
                "frame_index": fidx,
                "outputs": {
                    "out_obj_ids": np.array([7]),
                    "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                },
            }

        def close_session(self, session_id):
            closed.append(session_id)
            return {"is_success": True}

    prompt = _Prompt(frame_index=5, object_id=1, text="white bowl")
    frames = vtm._run_pcs_prompt(
        predictor=FakePredictor(),
        resource="clip.mp4",
        prompt=prompt,
        kind="text",
        width=4,
        height=4,
        output_prob_thresh=0.5,
    )

    assert set(frames.keys()) == {4, 5, 6}
    assert [c["propagation_direction"] for c in prop_calls] == ["forward", "backward"]
    assert [c["session_id"] for c in prop_calls] == ["s1", "s2"]
    assert closed == ["s1", "s2"]


def test_tracker_prompts_prepopulate_cached_frame_outputs():
    stubs, _Prompt, _, _Point = _make_video_to_masks_stubs()
    vtm = _load_module("test_sam3_tracker_cache", SAM3_LIB_DIR / "video_to_masks.py", stubs)

    class FakeMultiplexPredictor:
        def __init__(self):
            self._sessions: dict[str, dict] = {}
            self._counter = 0

        def start_session(self, resource_path):
            self._counter += 1
            sid = f"s{self._counter}"
            self._sessions[sid] = {
                "state": {"num_frames": 4, "cached_frame_outputs": {}},
            }
            return {"session_id": sid}

        def _get_session(self, session_id):
            return self._sessions[session_id]

        def add_prompt(self, *, session_id, frame_idx, points, point_labels, obj_id, rel_coordinates=True):
            cached = self._sessions[session_id]["state"]["cached_frame_outputs"]
            if frame_idx not in cached:
                return {"frame_index": frame_idx, "outputs": {"out_obj_ids": np.array([]), "out_binary_masks": np.zeros((0, 4, 4), dtype=bool)}}
            return {
                "frame_index": frame_idx,
                "outputs": {
                    "out_obj_ids": np.array([obj_id]),
                    "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                },
            }

        def propagate_in_video(self, *, session_id, propagation_direction="forward", start_frame_idx=0, **_kwargs):
            cached = self._sessions[session_id]["state"]["cached_frame_outputs"]
            frames = range(start_frame_idx, 4) if propagation_direction == "forward" else range(start_frame_idx, -1, -1)
            for fidx in frames:
                if fidx not in cached:
                    yield {"frame_index": fidx, "outputs": {"out_obj_ids": np.array([]), "out_binary_masks": np.zeros((0, 4, 4), dtype=bool)}}
                else:
                    yield {
                        "frame_index": fidx,
                        "outputs": {
                            "out_obj_ids": np.array([2]),
                            "out_binary_masks": np.ones((1, 4, 4), dtype=bool),
                        },
                    }

        def close_session(self, session_id):
            self._sessions.pop(session_id, None)
            return {"is_success": True}

    prompt = _Prompt(frame_index=2, object_id=2, points=[_Point(1.0, 2.0)], point_labels=[1])
    out = vtm._run_tracker_prompts(
        predictor=FakeMultiplexPredictor(),
        resource="clip.mp4",
        prompts_path="prompts.json",
        prompts=[prompt],
        width=4,
        height=4,
    )
    assert set(out[2].keys()) == {0, 1, 2, 3}


def test_container_uv_alias_routes_v2d_sam2_to_v2d_sam3(tmp_path: Path, monkeypatch):
    container = _load_module("test_v2d_docker_container", MODULES_DIR / "v2d_docker" / "container.py")
    sam3_py = tmp_path / "v2d_sam3" / "bin" / "python"
    sam3_py.parent.mkdir(parents=True)
    sam3_py.write_text("#!/bin/sh\n")

    monkeypatch.setenv("V2D_UV_ENV_ROOT", str(tmp_path))
    monkeypatch.delenv("V2D_UV_ENV_MAP", raising=False)

    resolved = container._resolve_uv_python("v2d_sam2")
    assert resolved == (sam3_py, tmp_path / "v2d_sam3")
