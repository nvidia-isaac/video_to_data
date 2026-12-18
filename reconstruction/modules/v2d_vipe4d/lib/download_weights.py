# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download ViPE4D checkpoints (Pi4 4D prior + ViPE DroidNet backbone).

Layout written to ``output_dir``:
    <output_dir>/
    ├── pi4/model.safetensors        # Pi4 4D prior (yyfz233/Pi4 on Hugging Face)
    └── droid_slam/droid.pth         # ViPE dense-BA backbone (matched via torch.hub dir)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

PI4_DEFAULT_REPO_ID = "yyfz233/Pi4"
PI4_FILENAME = "model.safetensors"
DROID_GDRIVE_FILE_ID = "1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh"


def _download_pi4(pi4_dir: Path, repo_id: str, source: str) -> Path:
    pi4_dir.mkdir(parents=True, exist_ok=True)
    dst = pi4_dir / PI4_FILENAME
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"Pi4 checkpoint already present at {dst} — skipping download")
        return dst

    def _from_hf() -> None:
        from huggingface_hub import hf_hub_download

        print(f"Downloading Pi4 checkpoint from Hugging Face ({repo_id}:{PI4_FILENAME}) -> {dst}")
        hf_hub_download(repo_id=repo_id, filename=PI4_FILENAME, local_dir=str(pi4_dir))

    def _from_modelscope() -> None:
        from modelscope.hub.file_download import model_file_download

        print(f"Downloading Pi4 checkpoint from ModelScope ({repo_id}:{PI4_FILENAME}) -> {dst}")
        model_file_download(model_id=repo_id, file_path=PI4_FILENAME, local_dir=str(pi4_dir))

    eff_source = os.environ.get("V2D_WEIGHT_SOURCE", source).strip().lower()
    if eff_source == "modelscope":
        _from_modelscope()
    elif eff_source == "huggingface":
        _from_hf()
    else:
        try:
            _from_hf()
        except Exception as exc:
            print(f"HF download failed ({exc}); falling back to ModelScope mirror...")
            _from_modelscope()

    if not dst.is_file() or dst.stat().st_size == 0:
        raise FileNotFoundError(f"Expected Pi4 checkpoint at {dst} after download")
    return dst


def _download_droid_backbone(out_dir: Path) -> Path:
    droid_dir = out_dir / "droid_slam"
    droid_dir.mkdir(parents=True, exist_ok=True)
    dst = droid_dir / "droid.pth"
    if dst.is_file() and dst.stat().st_size > 0:
        print(f"ViPE DroidNet checkpoint already present at {dst} — skipping download")
        return dst

    import gdown

    url = f"https://drive.google.com/uc?id={DROID_GDRIVE_FILE_ID}"
    print(f"Downloading ViPE DroidNet checkpoint -> {dst}")
    gdown.download(url, str(dst), quiet=False)
    if not dst.is_file() or dst.stat().st_size == 0:
        raise FileNotFoundError(f"Expected DroidNet checkpoint at {dst} after download")
    return dst


def download_vipe4d(
    output_dir: str,
    pi4_repo_id: str = PI4_DEFAULT_REPO_ID,
    source: str = "auto",
) -> None:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _download_pi4(out / "pi4", repo_id=pi4_repo_id, source=source)
    _download_droid_backbone(out)
    print(f"ViPE4D weights ready in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ViPE4D checkpoints (Pi4 + DroidNet)")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for ViPE4D checkpoints",
    )
    parser.add_argument(
        "--pi4_repo_id",
        type=str,
        default=PI4_DEFAULT_REPO_ID,
        help="Hugging Face / ModelScope repo ID for Pi4 weights",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
        help="Download mirror preference for Pi4 weights",
    )
    args = parser.parse_args()
    download_vipe4d(
        output_dir=args.output_dir,
        pi4_repo_id=args.pi4_repo_id,
        source=args.source,
    )


if __name__ == "__main__":
    main()
