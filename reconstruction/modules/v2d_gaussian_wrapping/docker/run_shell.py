# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import subprocess

from v2d.gaussian_wrapping.docker._config import IMAGE_NAME, MODULES_DIR


def run_shell() -> None:
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-it",
            "--gpus",
            "all",
            "-v",
            f"{MODULES_DIR}:/workspace",
            IMAGE_NAME,
            "bash",
        ],
        check=True,
    )


if __name__ == "__main__":
    run_shell()
