# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download Depth Pro 2-L and shared focal-length estimator checkpoints.

Default layout written to ``output_dir`` (Hugging Face / ModelScope safetensors):
    <output_dir>/
    ├── depthpro2-l/
    │   ├── config.json
    │   └── model.safetensors     # apple/DepthPro2-L (~1.3 GB)
    └── fov/
        ├── config.json
        └── model.safetensors     # apple/DepthPro2-focal (~94 MB)

When falling back to Apple CDN (``--source apple_cdn`` or HF failure in ``auto`` mode):
    <output_dir>/
    ├── depthpro2-l-tegstu7fim.pt
    └── depthpro2-fov-ew55zg4kq7.pt
"""
from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

from v2d.depth_pro2.lib._depth_pro2 import (
    APPLE_CDN_FILENAMES,
    APPLE_CDN_FOV_FILENAME,
    APPLE_CDN_ROOT,
    DEFAULT_MODEL_PRESET,
    HF_FOV_REPO,
    HF_MODEL_REPOS,
)


def _download_hf_repo(repo_id: str, dst_dir: Path, files: tuple[str, ...]) -> None:
    from huggingface_hub import hf_hub_download

    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        target = dst_dir / fname
        if target.is_file() and target.stat().st_size > 0:
            print(f"Already present: {target} — skipping")
            continue
        print(f"Downloading {repo_id}:{fname} -> {target}")
        hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(dst_dir))
        if not target.is_file() or target.stat().st_size == 0:
            raise FileNotFoundError(f"Expected downloaded file at {target}")


def _download_modelscope_repo(repo_id: str, dst_dir: Path, files: tuple[str, ...]) -> None:
    from modelscope.hub.file_download import model_file_download

    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        target = dst_dir / fname
        if target.is_file() and target.stat().st_size > 0:
            print(f"Already present: {target} — skipping")
            continue
        print(f"Downloading from ModelScope {repo_id}:{fname} -> {target}")
        model_file_download(model_id=repo_id, file_path=fname, local_dir=str(dst_dir))
        if not target.is_file() or target.stat().st_size == 0:
            raise FileNotFoundError(f"Expected downloaded file at {target}")


def _download_url(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"Already present: {dst} — skipping")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"Downloading {url} -> {dst}")
    try:
        try:
            import torch

            torch.hub.download_url_to_file(url, str(tmp), progress=True)
        except Exception:
            urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    if not dst.is_file() or dst.stat().st_size == 0:
        raise FileNotFoundError(f"Expected downloaded file at {dst}")


def _download_apple_cdn(out: Path, preset: str) -> None:
    model_file = APPLE_CDN_FILENAMES[preset]
    _download_url(f"{APPLE_CDN_ROOT}/{model_file}", out / model_file)
    _download_url(f"{APPLE_CDN_ROOT}/{APPLE_CDN_FOV_FILENAME}", out / APPLE_CDN_FOV_FILENAME)


def download_depth_pro2(
    output_dir: str | None = None,
    model_preset: str = DEFAULT_MODEL_PRESET,
    source: str = "auto",
) -> None:
    if output_dir is None:
        output_dir = os.environ.get("CHECKPOINT_DIR")
        if output_dir is None:
            raise ValueError("output_dir or CHECKPOINT_DIR environment variable must be set")

    preset = model_preset.strip().lower()
    if preset not in HF_MODEL_REPOS:
        choices = ", ".join(sorted(HF_MODEL_REPOS))
        raise ValueError(f"Unknown model_preset {model_preset!r}; choose one of: {choices}")

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model_repo = HF_MODEL_REPOS[preset]
    hf_files = ("config.json", "model.safetensors")

    eff_source = os.environ.get("V2D_WEIGHT_SOURCE", source).strip().lower()
    if eff_source == "apple_cdn":
        _download_apple_cdn(out, preset)
    elif eff_source == "modelscope":
        _download_modelscope_repo(model_repo, out / preset, hf_files)
        _download_modelscope_repo(HF_FOV_REPO, out / "fov", hf_files)
    elif eff_source == "huggingface":
        _download_hf_repo(model_repo, out / preset, hf_files)
        _download_hf_repo(HF_FOV_REPO, out / "fov", hf_files)
    else:
        try:
            _download_hf_repo(model_repo, out / preset, hf_files)
            _download_hf_repo(HF_FOV_REPO, out / "fov", hf_files)
        except Exception as exc:
            print(f"Hugging Face download failed ({exc}); falling back to Apple CDN...")
            _download_apple_cdn(out, preset)

    print(f"Depth Pro 2 ({preset}) weights ready in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Depth Pro 2 checkpoints")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for Depth Pro 2 checkpoints",
    )
    parser.add_argument(
        "--model_preset",
        choices=tuple(sorted(HF_MODEL_REPOS)),
        default=DEFAULT_MODEL_PRESET,
        help="Depth Pro 2 model size preset (default: depthpro2-l)",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "apple_cdn", "modelscope"),
        default="auto",
        help="Weight download source preference (default: auto)",
    )
    args = parser.parse_args()
    download_depth_pro2(
        output_dir=args.output_dir,
        model_preset=args.model_preset,
        source=args.source,
    )


if __name__ == "__main__":
    main()
