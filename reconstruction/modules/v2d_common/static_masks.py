# SPDX-License-Identifier: Apache-2.0
"""A single convention for SAM tracks used by camera BA and scene reconstruction."""
from __future__ import annotations

import glob
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def _index_files_by_frame(directory: str, extensions: tuple[str, ...]) -> dict[int, str]:
    indexed: dict[int, str] = {}
    if not os.path.isdir(directory):
        return indexed
    for ext in extensions:
        for path in sorted(glob.glob(os.path.join(directory, f"*{ext}"))):
            stem = Path(path).stem
            if stem.isdigit():
                indexed.setdefault(int(stem), path)
    return indexed


def _resolve_dynamic_mask_dirs(
    masks_dir: str | None,
    dynamic_track_ids: Sequence[int | str] | str | None,
) -> tuple[list[str], tuple[str, ...]]:
    """Resolve mask track directories whose union defines dynamic foreground pixels."""
    if not masks_dir or not os.path.isdir(masks_dir):
        return [], ()

    if dynamic_track_ids is None:
        return [], ()

    if isinstance(dynamic_track_ids, str):
        raw = dynamic_track_ids.strip()
        if not raw or raw.lower() == "none":
            return [], ()
        if raw.lower() == "all":
            track_dirs: list[tuple[str, str]] = []
            for entry in sorted(os.listdir(masks_dir)):
                full = os.path.join(masks_dir, entry)
                if os.path.isdir(full):
                    track_dirs.append((entry, full))
            if track_dirs:
                return [p for _, p in track_dirs], tuple(k for k, _ in track_dirs)
            # Single flat mask directory fallback (e.g. masks/000000.png)
            if _index_files_by_frame(masks_dir, _IMAGE_EXTENSIONS):
                return [masks_dir], ("flat",)
            return [], ()
        requested = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        requested = [str(item).strip() for item in dynamic_track_ids if str(item).strip()]

    resolved_dirs: list[str] = []
    resolved_ids: list[str] = []
    for track_id in requested:
        candidate = os.path.join(masks_dir, track_id)
        if os.path.isdir(candidate):
            resolved_dirs.append(candidate)
            resolved_ids.append(track_id)
    return resolved_dirs, tuple(resolved_ids)


def _load_dynamic_mask_for_frame(
    frame_idx: int,
    mask_indices_per_dir: Sequence[dict[int, str]],
    height: int,
    width: int,
    dilation_px: int,
) -> np.ndarray:
    """Return boolean ``(H, W)`` mask where ``True`` indicates a dynamic pixel."""
    dynamic = np.zeros((height, width), dtype=bool)
    for per_frame in mask_indices_per_dir:
        mask_path = per_frame.get(frame_idx)
        if not mask_path:
            continue
        with Image.open(mask_path) as im:
            gray = im.convert("L")
            if gray.size != (width, height):
                gray = gray.resize((width, height), resample=Image.NEAREST)
            arr = np.asarray(gray, dtype=np.uint8)
        dynamic |= arr > 127

    if dilation_px > 0 and np.any(dynamic):
        dynamic = distance_transform_edt(~dynamic) <= dilation_px
    return dynamic


def write_static_masks(frames_dir: str, masks_dir: str, destination: str, dilation_px: int) -> str | None:
    """Union all per-frame tracks, including objects temporarily at rest. White = usable."""
    dirs, _ = _resolve_dynamic_mask_dirs(masks_dir, "all")
    indices = [_index_files_by_frame(d, _IMAGE_EXTENSIONS) for d in dirs]
    if not any(indices):
        return None
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    for i, frame in _index_files_by_frame(frames_dir, _IMAGE_EXTENSIONS).items():
        with Image.open(frame) as im:
            w, h = im.size
        moving = _load_dynamic_mask_for_frame(i, indices, height=h, width=w, dilation_px=dilation_px)
        Image.fromarray((~moving).astype(np.uint8) * 255).save(out / f"{i:06d}.png")
    return str(out)
