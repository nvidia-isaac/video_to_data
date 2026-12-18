# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.container import run_in_container
from v2d.sam2.docker._config import IMAGE_NAME, MODULES_DIR

DEFAULT_REPO_ID = "facebook/sam3.1"
DEFAULT_SOURCE = "modelscope"


def run_download(
    output_dir: str,
    repo_id: str = DEFAULT_REPO_ID,
    source: str = DEFAULT_SOURCE,
    dev: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    env = {"HF_HUB_DISABLE_XET": "1"}
    if os.environ.get("V2D_WEIGHT_SOURCE"):
        env["V2D_WEIGHT_SOURCE"] = os.environ["V2D_WEIGHT_SOURCE"]
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.sam3.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={"repo_id": repo_id, "source": source},
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        env=env,
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download SAM 3.1 checkpoint from ModelScope (https://www.modelscope.cn/models/facebook/sam3.1)"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory for checkpoint"
    )
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--source",
        choices=("modelscope", "auto", "huggingface"),
        default=DEFAULT_SOURCE,
    )
    parser.add_argument(
        "--dev", action="store_true", help="Mount local modules for development"
    )
    args = parser.parse_args()
    run_download(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        source=args.source,
        dev=args.dev,
    )
