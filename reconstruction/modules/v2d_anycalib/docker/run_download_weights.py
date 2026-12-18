# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os

from v2d.anycalib.docker._config import IMAGE_NAME, MODULES_DIR
from v2d.docker.container import resolve_runtime, run_in_container

DEFAULT_MODEL_ID = "anycalib_gen"


def run_download(output_dir: str, model_id: str = DEFAULT_MODEL_ID, dev: bool = False) -> None:
    os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.abspath(output_dir)
    torch_home = output_dir if resolve_runtime(IMAGE_NAME) == "uv" else "/data/output_dir"
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.anycalib.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={"model_id": model_id},
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        env={"TORCH_HOME": torch_home},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download AnyCalib checkpoint")
    parser.add_argument("--output_dir", required=True, help="Output directory for checkpoint")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID,
                        help="AnyCalib variant: anycalib_pinhole|gen|dist|edit")
    parser.add_argument("--dev", action="store_true", help="Mount local modules for development")
    args = parser.parse_args()
    run_download(output_dir=args.output_dir, model_id=args.model_id, dev=args.dev)
