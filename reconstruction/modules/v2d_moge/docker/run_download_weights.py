# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.container import run_in_container
from v2d.moge.docker._config import IMAGE_NAME, MODULES_DIR


def run_download(output_dir: str, dev: bool = False) -> None:
    os.makedirs(output_dir, exist_ok=True)
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.moge.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download MoGE v2 checkpoint")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for checkpoint")
    parser.add_argument("--dev", action="store_true", help="Mount local modules for development")
    args = parser.parse_args()
    run_download(output_dir=args.output_dir, dev=args.dev)
