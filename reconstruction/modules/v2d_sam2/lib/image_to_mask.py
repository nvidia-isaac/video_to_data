# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-image reference-frame masking compatibility shim backed by SAM 3.1."""

from __future__ import annotations

import argparse

from v2d.sam3.lib.image_to_mask import mask_reference_frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate reference frame mask using SAM 3.1 (facebook/sam3.1)"
    )
    parser.add_argument("--image_path", required=True, help="Path to reference frame image")
    parser.add_argument("--prompts_path", required=True, help="Path to prompts.json")
    parser.add_argument("--masks_dir", required=True, help="Output masks directory")
    parser.add_argument("--weights_dir", default=None, help="Path to SAM 3.1 weights directory")
    args = parser.parse_args()
    mask_reference_frame(
        image_path=args.image_path,
        prompts_path=args.prompts_path,
        masks_dir=args.masks_dir,
        weights_dir=args.weights_dir,
    )
