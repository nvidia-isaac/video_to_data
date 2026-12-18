# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os

from v2d.docker.container import run_in_container
from v2d.vipe4d.docker._config import IMAGE_NAME, MODULES_DIR


def run_download(
    output_dir: str,
    pi4_repo_id: str = "yyfz233/Pi4",
    source: str = "auto",
    dev: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.vipe4d.lib.download_weights",
        inputs={},
        outputs={"output_dir": output_dir},
        extra_args={
            "pi4_repo_id": pi4_repo_id,
            "source": source,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=False,
        env={"HF_HUB_DISABLE_XET": "1"},
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download ViPE4D checkpoints (Pi4 + DroidNet)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--pi4_repo_id", type=str, default="yyfz233/Pi4")
    parser.add_argument(
        "--source",
        choices=("auto", "huggingface", "modelscope"),
        default="auto",
    )
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_download(
        output_dir=args.output_dir,
        pi4_repo_id=args.pi4_repo_id,
        source=args.source,
        dev=args.dev,
    )
