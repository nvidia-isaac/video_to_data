# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os

from v2d.docker.container import run_in_container
from v2d.genia.docker._config import IMAGE_NAME, MODULES_DIR


def run_download(
    output_dir: str,
    source: str = "auto",
    include_map_anything: bool = False,
    include_loopmap: bool = False,
    dev: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.genia.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={
            "source": source,
            "include_map_anything": include_map_anything,
            "include_loopmap": include_loopmap,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        env={"HF_HUB_DISABLE_XET": "1"},
        pass_hf_token=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download GenIA weights")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
    )
    parser.add_argument("--include_map_anything", action="store_true")
    parser.add_argument("--include_loopmap", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_download(
        output_dir=args.output_dir,
        source=args.source,
        include_map_anything=args.include_map_anything,
        include_loopmap=args.include_loopmap,
        dev=args.dev,
    )
