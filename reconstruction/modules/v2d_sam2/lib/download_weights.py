# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download SAM 3.1 checkpoints from ModelScope (replaces legacy SAM 2.1)."""

from __future__ import annotations

import argparse

from v2d.sam3.lib.download_weights import (
    DEFAULT_REPO_ID,
    DEFAULT_SOURCE,
    download_weights as _download_sam31_weights,
)


def download_weights(
    output_dir: str,
    repo_id: str = DEFAULT_REPO_ID,
    source: str = DEFAULT_SOURCE,
):
    return _download_sam31_weights(
        output_dir=output_dir,
        repo_id=repo_id,
        source=source,
    )


if __name__ == "__main__":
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
    args = parser.parse_args()
    download_weights(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        source=args.source,
    )
