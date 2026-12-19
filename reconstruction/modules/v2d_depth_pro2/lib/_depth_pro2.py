# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared weight resolution, model loading, and geometry helpers for Depth Pro 2."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

from v2d.common.datatypes import CameraIntrinsics

DEPTH_PRO2_COMMIT = "aa389cbb0b74341664ed663a0966c859905cd6c0"
DEFAULT_MODEL_PRESET = "depthpro2-l"
DEFAULT_WINDOW = 16
DEFAULT_OVERLAP = 4
DEFAULT_MODE = "buffered"

HF_MODEL_REPOS: dict[str, str] = {
    "depthpro2-s": "apple/DepthPro2-S",
    "depthpro2-b": "apple/DepthPro2-B",
    "depthpro2-l": "apple/DepthPro2-L",
    "depthpro2-h": "apple/DepthPro2-H",
}
HF_FOV_REPO = "apple/DepthPro2-focal"

APPLE_CDN_ROOT = "https://ml-site.cdn-apple.com/models/depth-pro-2"
APPLE_CDN_FILENAMES: dict[str, str] = {
    "depthpro2-s": "depthpro2-s-bgcc6f8bg3.pt",
    "depthpro2-b": "depthpro2-b-xb7m9egktw.pt",
    "depthpro2-l": "depthpro2-l-tegstu7fim.pt",
    "depthpro2-h": "depthpro2-h-eivtm5w7m5.pt",
}
APPLE_CDN_FOV_FILENAME = "depthpro2-fov-ew55zg4kq7.pt"

_MODEL_CACHE: dict[tuple[str, str, str, str, bool], tuple[Any, Callable[..., Any]]] = {}


@dataclass(frozen=True)
class ResolvedWeights:
    """Resolved local Depth Pro 2 checkpoint paths."""

    format: str  # "hf_dir" or "pt"
    model_path: Path
    fov_path: Path | None
    model_preset: str


def _validate_preset(model_preset: str) -> str:
    preset = model_preset.strip().lower()
    if preset not in HF_MODEL_REPOS:
        choices = ", ".join(sorted(HF_MODEL_REPOS))
        raise ValueError(f"Unknown Depth Pro 2 preset {model_preset!r}; choose one of: {choices}")
    return preset


def _find_fov_checkpoint(root: Path) -> Path | None:
    """Locate a local Depth Pro 2 focal-length estimator checkpoint under ``root``."""
    candidates = [
        root / "fov" / "model.safetensors",
        root / "depthpro2-focal" / "model.safetensors",
        root / "focal" / "model.safetensors",
        root / APPLE_CDN_FOV_FILENAME,
        root / "fov.pt",
        root / "depthpro2-fov.pt",
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()
    for pattern in ("depthpro2-fov*.pt", "*focal*.safetensors"):
        matches = sorted(p for p in root.glob(pattern) if p.is_file() and p.stat().st_size > 0)
        if matches:
            return matches[0].resolve()
    return None


def resolve_weights(
    weights_path: str,
    model_preset: str = DEFAULT_MODEL_PRESET,
    *,
    require_fov: bool = True,
) -> ResolvedWeights:
    """Resolve local Depth Pro 2 model and optional focal-length weights.

    Supported layouts under ``weights_path``:
    1. Standard HF safetensors layout written by ``download_weights.py``:
       ``<weights_path>/<model_preset>/{config.json, model.safetensors}``
       and ``<weights_path>/fov/model.safetensors``.
    2. Flat HF safetensors directory:
       ``<weights_path>/{config.json, model.safetensors}``.
    3. Apple CDN ``.pt`` layout:
       ``<weights_path>/depthpro2-l-tegstu7fim.pt`` (or ``<model_preset>.pt``)
       and ``<weights_path>/depthpro2-fov-ew55zg4kq7.pt``.
    4. Direct checkpoint file path (``.pt`` or ``.safetensors``).
    """
    preset = _validate_preset(model_preset)
    base = Path(weights_path).expanduser().resolve()
    if not base.exists():
        raise FileNotFoundError(
            f"Depth Pro 2 weights path not found: {base}\n"
            f"Download weights with: python -m v2d.depth_pro2.docker.run_download_weights "
            f"--output_dir {weights_path} --model_preset {preset}"
        )

    # Case 4: Direct file path.
    if base.is_file():
        fov_path = _find_fov_checkpoint(base.parent)
        if base.suffix == ".safetensors" and (base.parent / "config.json").is_file():
            fmt = "hf_dir"
            model_path = base.parent
            if fov_path is None:
                fov_path = _find_fov_checkpoint(base.parent.parent)
        elif base.suffix == ".pt":
            fmt = "pt"
            model_path = base
        else:
            raise FileNotFoundError(
                f"Unsupported Depth Pro 2 checkpoint file {base}; expected .pt or HF model.safetensors + config.json"
            )
        if require_fov and fov_path is None:
            raise FileNotFoundError(
                f"Depth Pro 2 focal-length estimator weights not found near {base}. "
                f"Run download_weights or pass --input_intrinsics_path."
            )
        return ResolvedWeights(format=fmt, model_path=model_path, fov_path=fov_path, model_preset=preset)

    fov_path = _find_fov_checkpoint(base)

    # Case 1: Subdirectory HF layout (<weights_path>/<preset>/model.safetensors).
    preset_dir = base / preset
    if (preset_dir / "model.safetensors").is_file() and (preset_dir / "config.json").is_file():
        if require_fov and fov_path is None:
            raise FileNotFoundError(
                f"Found Depth Pro 2 model at {preset_dir}, but focal-length weights are missing under {base}/fov/. "
                f"Re-run: python -m v2d.depth_pro2.docker.run_download_weights --output_dir {weights_path} --model_preset {preset}"
            )
        return ResolvedWeights(
            format="hf_dir",
            model_path=preset_dir.resolve(),
            fov_path=fov_path,
            model_preset=preset,
        )

    # Case 2: Flat HF layout (<weights_path>/model.safetensors + config.json).
    if (base / "model.safetensors").is_file() and (base / "config.json").is_file():
        if require_fov and fov_path is None:
            raise FileNotFoundError(
                f"Found Depth Pro 2 model at {base}, but focal-length weights are missing under {base}/fov/. "
                f"Re-run download_weights or pass --input_intrinsics_path."
            )
        return ResolvedWeights(
            format="hf_dir",
            model_path=base,
            fov_path=fov_path,
            model_preset=preset,
        )

    # Case 3: Apple CDN .pt checkpoint layout.
    pt_candidates = [
        base / APPLE_CDN_FILENAMES[preset],
        base / f"{preset}.pt",
        base / "checkpoints" / APPLE_CDN_FILENAMES[preset],
    ]
    for candidate in pt_candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            if fov_path is None:
                fov_path = _find_fov_checkpoint(candidate.parent)
            if require_fov and fov_path is None:
                raise FileNotFoundError(
                    f"Found Depth Pro 2 checkpoint at {candidate}, but focal-length checkpoint "
                    f"({APPLE_CDN_FOV_FILENAME} or fov/model.safetensors) was not found under {base}."
                )
            return ResolvedWeights(
                format="pt",
                model_path=candidate.resolve(),
                fov_path=fov_path,
                model_preset=preset,
            )

    found = sorted(p.name for p in base.iterdir()) if base.is_dir() else []
    raise FileNotFoundError(
        f"Depth Pro 2 ({preset}) checkpoint not found in {base}.\n"
        f"Files found: {found}\n"
        f"Download weights with: python -m v2d.depth_pro2.docker.run_download_weights "
        f"--output_dir {weights_path} --model_preset {preset}"
    )


def resolve_precision(precision: str, device: Any) -> Any:
    """Resolve CLI precision string (``auto|bf16|fp16|fp32``) to a ``torch.dtype``."""
    import torch

    mode = precision.strip().lower()
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if mode == "fp32":
        return torch.float32
    if mode != "auto":
        raise ValueError(f"Unsupported precision {precision!r}; expected auto, bf16, fp16, or fp32")

    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def load_depth_pro2(
    weights_path: str,
    model_preset: str = DEFAULT_MODEL_PRESET,
    precision: str = "auto",
    device: str | None = None,
    *,
    require_fov: bool = True,
) -> tuple[Any, Callable[..., Any]]:
    """Load Depth Pro 2 (default ``depthpro2-l``) and its frame transform from local weights."""
    import torch
    from depth_pro_2 import PRESETS, DepthPro2, create_model_and_transforms
    from depth_pro_2.model import load_checkpoint, to_normalized_tensor
    from depth_pro_2.network.fov import FOVEstimator
    from depth_pro_2.utils import default_device
    from safetensors.torch import load_file

    resolved = resolve_weights(weights_path, model_preset=model_preset, require_fov=require_fov)
    torch_device = default_device() if device is None else torch.device(device)
    dtype = resolve_precision(precision, torch_device)
    load_fov = resolved.fov_path is not None

    cache_key = (
        str(resolved.model_path),
        str(resolved.fov_path) if resolved.fov_path is not None else "",
        str(torch_device),
        str(dtype),
        load_fov,
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    print(
        f"Loading Depth Pro 2 ({resolved.model_preset}, {resolved.format}) from {resolved.model_path} "
        f"on {torch_device} ({dtype})..."
    )

    if resolved.format == "pt":
        cfg = replace(
            PRESETS[resolved.model_preset],
            checkpoint_uri=str(resolved.model_path),
            fov_checkpoint_uri=str(resolved.fov_path) if (load_fov and resolved.fov_path.suffix == ".pt") else None,
        )
        model, transform = create_model_and_transforms(cfg, device=torch_device, precision=dtype)
        if load_fov and resolved.fov_path is not None and resolved.fov_path.suffix == ".safetensors":
            model.fov = FOVEstimator(dtype)
            model.fov.load_state_dict(load_file(str(resolved.fov_path)), strict=True)
            model = model.to(torch_device).eval()
    else:
        model = DepthPro2.from_pretrained(
            str(resolved.model_path),
            precision=dtype,
            local_files_only=True,
        )
        if load_fov and resolved.fov_path is not None:
            model.fov = FOVEstimator(dtype)
            if resolved.fov_path.suffix == ".safetensors":
                fov_sd = load_file(str(resolved.fov_path))
            else:
                fov_sd = load_checkpoint(resolved.fov_path)
            model.fov.load_state_dict(fov_sd, strict=True)
        model = model.to(torch_device).eval()
        transform = partial(to_normalized_tensor, device=torch_device)

    _MODEL_CACHE[cache_key] = (model, transform)
    return model, transform


def resolve_input_intrinsics(
    input_intrinsics_path: str | None,
    width: int,
    height: int,
) -> tuple[float | None, float | None, tuple[float, float]]:
    """Resolve optional known ``(fx, fy, (cx, cy))`` scaled to ``(width, height)``.

    Raises ``ValueError`` if ``(known.width, known.height)`` is aspect-transposed
    relative to the decoded frame ``(width, height)`` (e.g. landscape intrinsics
    paired with a portrait upright-rotated frame).
    """
    if input_intrinsics_path is None:
        return None, None, (width / 2.0, height / 2.0)

    known = CameraIntrinsics.load(input_intrinsics_path)
    if known.width > 0 and known.height > 0 and width > 0 and height > 0:
        known_landscape = known.width > known.height
        known_portrait = known.height > known.width
        frame_landscape = width > height
        frame_portrait = height > width
        if (known_landscape and frame_portrait) or (known_portrait and frame_landscape):
            raise ValueError(
                f"Input intrinsics resolution ({known.width}x{known.height}) is "
                f"aspect-transposed relative to decoded frame ({width}x{height}). "
                "Ensure intrinsics match the upright frame orientation."
            )

    sx = float(width) / float(known.width) if known.width > 0 else 1.0
    sy = float(height) / float(known.height) if known.height > 0 else 1.0
    fx = float(known.fx) * sx
    fy = float(known.fy) * sy
    cx = float(known.cx) * sx
    cy = float(known.cy) * sy
    return fx, fy, (cx, cy)


def resolve_input_f_px(
    input_intrinsics_path: str | None,
    width: int,
    height: int,
) -> tuple[float | None, tuple[float, float]]:
    """Resolve optional known focal length (px) and principal point for frame size ``(width, height)``."""
    fx, _fy, principal_point = resolve_input_intrinsics(input_intrinsics_path, width, height)
    return fx, principal_point


def sanitize_depth(depth: np.ndarray) -> np.ndarray:
    """Convert raw metric depth to float32, mapping NaN or non-positive values to ``+inf``."""
    arr = np.asarray(depth, dtype=np.float32)
    invalid = np.isnan(arr) | (arr <= 0.0)
    if np.any(invalid):
        arr = arr.copy()
        arr[invalid] = np.inf
    return arr


def build_intrinsics(
    f_px: float,
    width: int,
    height: int,
    principal_point: tuple[float, float] | None = None,
    *,
    fy_px: float | None = None,
) -> CameraIntrinsics:
    """Construct pinhole ``CameraIntrinsics`` from Depth Pro 2 focal length in pixels.

    Preserves anisotropic ``fy_px`` when provided instead of collapsing ``fy = fx``.
    """
    cx, cy = (width / 2.0, height / 2.0) if principal_point is None else principal_point
    fx = float(f_px)
    fy = fx if fy_px is None else float(fy_px)
    return CameraIntrinsics(
        fx=fx,
        fy=fy,
        cx=float(cx),
        cy=float(cy),
        width=int(width),
        height=int(height),
    )


def unproject_depth(depth: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Unproject a ``(H, W)`` metric depth map into ``(H, W, 3)`` float32 camera-space points."""
    h, w = depth.shape
    u = np.arange(w, dtype=np.float32)[None, :]
    v = np.arange(h, dtype=np.float32)[:, None]
    z = np.where(np.isfinite(depth) & (depth > 0.0), depth, 0.0).astype(np.float32)
    x = (u - np.float32(intrinsics.cx)) * z / np.float32(intrinsics.fx)
    y = (v - np.float32(intrinsics.cy)) * z / np.float32(intrinsics.fy)
    return np.stack([x, y, z], axis=-1)


def validity_mask(depth: np.ndarray) -> np.ndarray:
    """Return a uint8 validity mask (255 where depth is finite and positive, else 0)."""
    return (np.isfinite(depth) & (depth > 0.0)).astype(np.uint8) * 255
