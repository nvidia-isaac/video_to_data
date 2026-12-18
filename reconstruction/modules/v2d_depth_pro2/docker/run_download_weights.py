# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.depth_pro2.docker._config import IMAGE_NAME, MODULES_DIR
from v2d.docker.container import run_in_container


def run_download(
    output_dir: str,
    model_preset: str = "depthpro2-l",
    source: str = "auto",
    dev: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.depth_pro2.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={
            "model_preset": model_preset,
            "source": source,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download Depth Pro 2 checkpoints")
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Output directory for checkpoints"
    )
    parser.add_argument(
        "--model_preset",
        choices=("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"),
        default="depthpro2-l",
        help="Depth Pro 2 model size preset (default: depthpro2-l)",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "apple_cdn", "modelscope"),
        default="auto",
        help="Download source preference (default: auto)",
    )
    parser.add_argument("--dev", action="store_true", help="Mount local modules for development")
    args = parser.parse_args()
    run_download(
        output_dir=args.output_dir,
        model_preset=args.model_preset,
        source=args.source,
        dev=args.dev,
    )
