# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.container import run_in_container
from v2d.sam3.docker._config import IMAGE_NAME, MODULES_DIR


def run_download(output_dir: str, repo_id: str = "facebook/sam3", dev: bool = False) -> None:
    os.makedirs(output_dir, exist_ok=True)
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.sam3.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={"repo_id": repo_id},
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        env={"HF_HUB_DISABLE_XET": "1"},
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download SAM 3 checkpoint from Hugging Face")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--repo_id", type=str, default="facebook/sam3")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_download(output_dir=args.output_dir, repo_id=args.repo_id, dev=args.dev)
