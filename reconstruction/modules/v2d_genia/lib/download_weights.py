# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download weights required by GenIA into a single self-contained directory.

Layout matches ``v2d_sam3d`` so existing ``data/weights/sam3d`` directories
can be reused directly without re-downloading SAM 3D Objects checkpoints:

  weights_dir/
    hf-download/      - SAM 3D Objects checkpoints (facebook/sam-3d-objects)
    hf_home/          - HuggingFace cache (MoGe v1 + optional MapAnything/LoopMap)
    torch_home/hub/   - DINOv2 + LPIPS VGG checkpoints
"""

from __future__ import annotations

import argparse
import getpass
import os
import subprocess
import urllib.request
import warnings


DINOV2_URLS = {
    "dinov2_vitl14_reg4_pretrain.pth": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/"
        "dinov2_vitl14_reg4_pretrain.pth"
    ),
    "dinov2_vitb14_reg4_pretrain.pth": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/"
        "dinov2_vitb14_reg4_pretrain.pth"
    ),
}

HF_PATTERNS = ["*.json", "*.safetensors", "*.pt"]


def _ensure_hf_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        result = subprocess.run(["hf", "whoami"], capture_output=True, text=True)
        if result.returncode == 0:
            return
    except FileNotFoundError:
        pass

    print("No HF_TOKEN found and you are not logged in to Hugging Face.")
    print("SAM 3D Objects (facebook/sam-3d-objects) is a gated repo.")
    print("Request access at: https://huggingface.co/facebook/sam-3d-objects")
    token = getpass.getpass("Enter your Hugging Face token (or Ctrl+C to abort): ")
    os.environ["HF_TOKEN"] = token


def _download_sam3d_hf(hf_download_dir: str) -> None:
    _ensure_hf_token()
    print(f"Downloading SAM 3D Objects checkpoints from Hugging Face to {hf_download_dir}...")
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="facebook/sam-3d-objects",
        local_dir=hf_download_dir,
        allow_patterns=["checkpoints/*"],
    )


def _download_sam3d_modelscope(hf_download_dir: str) -> None:
    print(f"Downloading SAM 3D Objects checkpoints from ModelScope to {hf_download_dir}...")
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download("facebook/sam-3d-objects", local_dir=hf_download_dir)


def _fetch_lpips_and_dinov2(torch_home_dir: str) -> None:
    os.environ["TORCH_HOME"] = torch_home_dir
    torch_ckpt_dir = os.path.join(torch_home_dir, "hub", "checkpoints")
    os.makedirs(torch_ckpt_dir, exist_ok=True)

    for filename, url in DINOV2_URLS.items():
        dest = os.path.join(torch_ckpt_dir, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"DINOv2 {filename} already exists, skipping.")
            continue
        print(f"Downloading DINOv2 {filename}...")
        urllib.request.urlretrieve(url, dest)

    try:
        import torch

        torch.hub.set_dir(os.path.join(torch_home_dir, "hub"))
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_reg", source="github", verbose=False)
    except Exception as exc:
        print(f"Warning: could not pre-warm torch.hub dinov2_vitl14_reg ({exc})")

    try:
        import lpips

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lpips.LPIPS(net="vgg", verbose=False)
            lpips.LPIPS(net="alex", verbose=False)
        print("Pre-warmed LPIPS VGG/AlexNet weights.")
    except Exception as exc:
        print(f"Warning: could not pre-warm LPIPS weights ({exc})")

    try:
        from torchvision.models import AlexNet_Weights, alexnet

        alexnet(weights=AlexNet_Weights.DEFAULT)
        print("Pre-warmed torchvision AlexNet weights.")
    except Exception as exc:
        print(f"Warning: could not pre-warm torchvision AlexNet weights ({exc})")


def download_weights(
    output_dir: str,
    source: str = "auto",
    include_map_anything: bool = False,
    include_loopmap: bool = False,
) -> None:
    hf_download_dir = os.path.join(output_dir, "hf-download")
    hf_home_dir = os.path.join(output_dir, "hf_home")
    torch_home_dir = os.path.join(output_dir, "torch_home")

    os.makedirs(hf_download_dir, exist_ok=True)
    os.makedirs(hf_home_dir, exist_ok=True)
    os.makedirs(torch_home_dir, exist_ok=True)

    ckpt_yaml = os.path.join(hf_download_dir, "checkpoints", "pipeline.yaml")
    if os.path.isfile(ckpt_yaml):
        print(f"SAM 3D Objects checkpoints already present at {ckpt_yaml}, skipping.")
    else:
        eff_source = os.environ.get("V2D_WEIGHT_SOURCE", source).strip().lower()
        if eff_source == "modelscope":
            _download_sam3d_modelscope(hf_download_dir)
        elif eff_source == "huggingface":
            _download_sam3d_hf(hf_download_dir)
        else:
            try:
                _download_sam3d_hf(hf_download_dir)
            except Exception as exc:
                print(f"HF download failed ({exc}); falling back to ModelScope mirror...")
                _download_sam3d_modelscope(hf_download_dir)

    os.environ["HF_HOME"] = hf_home_dir
    from huggingface_hub import snapshot_download as hf_snapshot_download

    print("Downloading MoGe v1 checkpoint (used by SAM3D/GenIA fallback depth)...")
    hf_snapshot_download(repo_id="Ruicheng/moge-vitl", allow_patterns=HF_PATTERNS)

    if include_map_anything:
        print("Downloading MapAnything checkpoint...")
        hf_snapshot_download(repo_id="facebook/map-anything", allow_patterns=HF_PATTERNS)

    if include_loopmap:
        _ensure_hf_token()
        print("Downloading LoopMap checkpoint...")
        hf_snapshot_download(repo_id="facebook/loopmap", allow_patterns=HF_PATTERNS)

    _fetch_lpips_and_dinov2(torch_home_dir)
    print("All GenIA weights downloaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download GenIA weights")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for weights")
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
        help="Download source for facebook/sam-3d-objects (or set V2D_WEIGHT_SOURCE).",
    )
    parser.add_argument(
        "--include_map_anything",
        action="store_true",
        help="Also download facebook/map-anything (only needed when running without external depth/poses).",
    )
    parser.add_argument(
        "--include_loopmap",
        action="store_true",
        help="Also download gated facebook/loopmap weights.",
    )
    args = parser.parse_args()
    download_weights(
        output_dir=args.output_dir,
        source=args.source,
        include_map_anything=args.include_map_anything,
        include_loopmap=args.include_loopmap,
    )
