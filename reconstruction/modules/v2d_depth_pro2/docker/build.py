# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
import subprocess

from v2d.depth_pro2.docker._config import IMAGE_NAME, MODULES_DIR

DOCKERFILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dockerfile")


def build_docker_image() -> None:
    subprocess.run(
        ["docker", "build", "-t", IMAGE_NAME, "-f", DOCKERFILE_PATH, MODULES_DIR],
        check=True,
    )


if __name__ == "__main__":
    build_docker_image()
