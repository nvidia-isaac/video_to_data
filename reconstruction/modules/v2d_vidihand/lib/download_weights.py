# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download the public ViDiHand2 runtime weights.

Layout written under ``weights_dir`` (mirrors upstream's ``checkpoints/``):

    vidihand_v2/vdm.safetensors          ~6.1 GB  video-diffusion backbone + VAE
    vidihand_v2/projector.safetensors    ~41 MB   hand decoding heads
    mano/MANO_RIGHT.pkl                  ~10 MB   MANO right hand (left = mirrored)

Both Hugging Face repositories are public, so no token is required. MANO is
also accepted from the shared v2d weights tree at run time (see
``run_vidihand._stage_checkpoints``); this download only provides a fallback.
"""

from __future__ import annotations

import argparse
import os
import tempfile

# (repo_id, repo_type, path in repo, path under weights_dir)
_FILES = (
    ("WANG-XIXI/ViDiHand", "model", "vidihand_v2/vdm.safetensors", "vidihand_v2/vdm.safetensors"),
    ("WANG-XIXI/ViDiHand", "model", "vidihand_v2/projector.safetensors", "vidihand_v2/projector.safetensors"),
    (
        "WANG-XIXI/EgoHandBench",
        "dataset",
        "baselines/wilor/official/checkpoints/mano/MANO_RIGHT.pkl",
        "mano/MANO_RIGHT.pkl",
    ),
)


def run_download(weights_dir: str) -> None:
    from huggingface_hub import hf_hub_download

    weights_dir = os.path.abspath(weights_dir)
    os.makedirs(weights_dir, exist_ok=True)
    for repo_id, repo_type, remote, local in _FILES:
        dst = os.path.join(weights_dir, local)
        if os.path.isfile(dst) and os.path.getsize(dst) > 0:
            print(f"  present: {dst}")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print(f"  downloading {repo_id}:{remote} -> {dst}")
        with tempfile.TemporaryDirectory(prefix=".download_", dir=os.path.dirname(dst)) as staging:
            staged = hf_hub_download(repo_id, remote, repo_type=repo_type, local_dir=staging)
            os.replace(staged, dst)
    # Also expose models/MANO_RIGHT.pkl so manotorch (ManoLayer) can consume
    # weights_dir directly as mano_assets_root without duplicating MANO.
    mano_src = os.path.join(weights_dir, "mano", "MANO_RIGHT.pkl")
    mano_models_dst = os.path.join(weights_dir, "models", "MANO_RIGHT.pkl")
    if os.path.isfile(mano_src) and not os.path.exists(mano_models_dst):
        os.makedirs(os.path.dirname(mano_models_dst), exist_ok=True)
        try:
            os.symlink(os.path.relpath(mano_src, os.path.dirname(mano_models_dst)), mano_models_dst)
        except OSError:
            import shutil
            shutil.copy2(mano_src, mano_models_dst)
    print(f"ViDiHand2 weights ready in {weights_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights_dir", required=True)
    args = parser.parse_args()
    run_download(args.weights_dir)


if __name__ == "__main__":
    main()
