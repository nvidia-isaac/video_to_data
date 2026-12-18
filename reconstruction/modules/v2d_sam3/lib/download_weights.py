# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download SAM 3 checkpoints from Hugging Face Hub into ``output_dir``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def download_weights(
    output_dir: str,
    repo_id: str = "facebook/sam3",
    source: str = "auto",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out = Path(output_dir).resolve()
    files = ("config.json", "sam3.pt") if repo_id == "facebook/sam3" else ("config.json", "sam3.1_multiplex.pt")

    def _download_hf() -> None:
        from huggingface_hub import hf_hub_download

        for filename in files:
            dst = out / filename
            if dst.is_file() and dst.stat().st_size > 0:
                print(f"  present: {dst}")
                continue
            print(f"  downloading (HF) {repo_id}:{filename} -> {dst}")
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(out))

    def _download_modelscope() -> None:
        from modelscope.hub.file_download import model_file_download

        for filename in files:
            dst = out / filename
            if dst.is_file() and dst.stat().st_size > 0:
                print(f"  present: {dst}")
                continue
            print(f"  downloading (ModelScope) {repo_id}:{filename} -> {dst}")
            model_file_download(model_id=repo_id, file_path=filename, local_dir=str(out))

    eff_source = os.environ.get("V2D_WEIGHT_SOURCE", source).strip().lower()
    if eff_source == "modelscope":
        _download_modelscope()
    elif eff_source == "huggingface":
        _download_hf()
    else:
        try:
            _download_hf()
        except Exception as exc:
            print(f"  HF download failed ({exc}); falling back to ModelScope mirror...")
            _download_modelscope()
    print(f"SAM 3 weights ready in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--repo_id", type=str, default="facebook/sam3")
    parser.add_argument("--source", choices=("auto", "huggingface", "modelscope"), default="auto")
    args = parser.parse_args()
    download_weights(output_dir=args.output_dir, repo_id=args.repo_id, source=args.source)


if __name__ == "__main__":
    main()
