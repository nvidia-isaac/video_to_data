# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Downloads all SAM3D weights into a single directory:
  weights_dir/
    hf-download/      - SAM3D checkpoints (facebook/sam-3d-objects)
    hf_home/          - MoGE v1 model cache (Ruicheng/moge-vitl)
    torch_home/hub/   - DINOv2 checkpoints (matches torch.hub cache layout)
"""
import argparse
import getpass
import os
import subprocess
import urllib.request


DINOV2_URLS = {
    "dinov2_vitl14_reg4_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2_vitb14_reg4_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
}


def _ensure_hf_token() -> None:
    """Check for HF_TOKEN and prompt the user if not found."""
    if os.environ.get("HF_TOKEN"):
        return

    result = subprocess.run(
        ["hf", "whoami"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        return

    print("No HF_TOKEN found and you are not logged in to Hugging Face.")
    print("SAM 3D Objects (facebook/sam-3d-objects) is a gated repo that requires authentication.")
    print("Request access at: https://huggingface.co/facebook/sam-3d-objects")
    print()
    token = getpass.getpass("Enter your Hugging Face token (or Ctrl+C to abort): ")
    os.environ["HF_TOKEN"] = token


def _download_sam3d_hf(hf_download_dir: str) -> None:
    _ensure_hf_token()
    print(f"Downloading SAM 3D checkpoints from Hugging Face to {hf_download_dir}...")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="facebook/sam-3d-objects", local_dir=hf_download_dir)


def _download_sam3d_modelscope(hf_download_dir: str) -> None:
    print(f"Downloading SAM 3D checkpoints from ModelScope to {hf_download_dir}...")
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download("facebook/sam-3d-objects", local_dir=hf_download_dir)


def download_weights(output_dir: str, source: str = "auto"):
    hf_download_dir = os.path.join(output_dir, "hf-download")
    hf_home_dir = os.path.join(output_dir, "hf_home")
    torch_ckpt_dir = os.path.join(output_dir, "torch_home", "hub", "checkpoints")

    os.makedirs(hf_download_dir, exist_ok=True)
    os.makedirs(hf_home_dir, exist_ok=True)
    os.makedirs(torch_ckpt_dir, exist_ok=True)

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

    print("Downloading MoGE v1 checkpoint (required for SAM3D)...")
    os.environ["HF_HOME"] = hf_home_dir
    from huggingface_hub import snapshot_download as hf_snapshot_download

    hf_snapshot_download(repo_id="Ruicheng/moge-vitl")

    for filename, url in DINOV2_URLS.items():
        dest = os.path.join(torch_ckpt_dir, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"DINOv2 {filename} already exists, skipping.")
            continue
        print(f"Downloading DINOv2 {filename}...")
        urllib.request.urlretrieve(url, dest)

    print("All SAM3D weights downloaded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download all SAM3D weights")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for all weights")
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
        help="Download source for facebook/sam-3d-objects (or set V2D_WEIGHT_SOURCE).",
    )
    args = parser.parse_args()
    download_weights(args.output_dir, source=args.source)
