# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download SAM 3.1 checkpoints from ModelScope (default) or Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_REPO_ID = "facebook/sam3.1"
DEFAULT_SOURCE = "modelscope"
MODELSCOPE_URL = "https://www.modelscope.cn/models/facebook/sam3.1"


def checkpoint_files_for_repo(repo_id: str) -> tuple[str, ...]:
    """Return the required checkpoint and config filenames for ``repo_id``."""
    if repo_id == "facebook/sam3":
        return ("config.json", "sam3.pt")
    return ("config.json", "sam3.1_multiplex.pt")


def download_weights(
    output_dir: str,
    repo_id: str = DEFAULT_REPO_ID,
    source: str = DEFAULT_SOURCE,
) -> Path:
    os.makedirs(output_dir, exist_ok=True)
    out = Path(output_dir).resolve()
    files = checkpoint_files_for_repo(repo_id)

    def _download_modelscope() -> None:
        from modelscope.hub.file_download import model_file_download

        for filename in files:
            dst = out / filename
            if dst.is_file() and dst.stat().st_size > 0:
                print(f"  present: {dst}")
                continue
            print(f"  downloading (ModelScope {MODELSCOPE_URL}) {repo_id}:{filename} -> {dst}")
            model_file_download(model_id=repo_id, file_path=filename, local_dir=str(out))

    def _download_hf() -> None:
        from huggingface_hub import hf_hub_download

        for filename in files:
            dst = out / filename
            if dst.is_file() and dst.stat().st_size > 0:
                print(f"  present: {dst}")
                continue
            print(f"  downloading (HF) {repo_id}:{filename} -> {dst}")
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(out))

    eff_source = os.environ.get("V2D_WEIGHT_SOURCE", source).strip().lower()
    if eff_source == "modelscope":
        _download_modelscope()
    elif eff_source == "huggingface":
        _download_hf()
    else:
        try:
            _download_modelscope()
        except Exception as exc:
            print(f"  ModelScope download failed ({exc}); falling back to Hugging Face...")
            _download_hf()

    ckpt_path = out / files[-1]
    print(f"SAM 3.1 weights ready in {out} ({ckpt_path.name})")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--source",
        choices=("modelscope", "auto", "huggingface"),
        default=DEFAULT_SOURCE,
    )
    args = parser.parse_args()
    download_weights(output_dir=args.output_dir, repo_id=args.repo_id, source=args.source)


if __name__ == "__main__":
    main()
