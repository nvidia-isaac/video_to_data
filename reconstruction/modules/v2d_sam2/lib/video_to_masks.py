# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video-to-masks compatibility shim backed by SAM 3.1 (facebook/sam3.1)."""

from __future__ import annotations

import argparse

from v2d.sam3.lib.video_to_masks import video_to_masks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process video to masks using SAM 3.1 (facebook/sam3.1)"
    )
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--prompts_path", type=str, required=True, help="Path to prompts JSON file")
    parser.add_argument("--masks_dir", type=str, required=True, help="Output directory for masks")
    parser.add_argument("--weights_dir", type=str, required=True, help="Path to SAM 3.1 weights directory")
    parser.add_argument("--mask_extension", type=str, default="")
    parser.add_argument("--output_prob_thresh", type=float, default=0.5)

    args = parser.parse_args()
    video_to_masks(
        video_path=args.video_path,
        prompts_path=args.prompts_path,
        masks_dir=args.masks_dir,
        weights_dir=args.weights_dir,
        mask_extension=args.mask_extension,
        output_prob_thresh=args.output_prob_thresh,
    )
