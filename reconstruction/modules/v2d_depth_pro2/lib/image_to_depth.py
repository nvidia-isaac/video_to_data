# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Depth Pro 2-L single-image metric depth and camera intrinsics estimation."""
from __future__ import annotations

import argparse
import os

import numpy as np
from PIL import Image, ImageOps

from v2d.common.datatypes import DepthImage
from v2d.depth_pro2.lib._depth_pro2 import (
    DEFAULT_MODEL_PRESET,
    build_intrinsics,
    load_depth_pro2,
    resolve_input_intrinsics,
    sanitize_depth,
    unproject_depth,
    validity_mask,
)


def image_to_depth(
    image_path: str,
    depth_path: str,
    intrinsics_path: str,
    weights_path: str,
    model_preset: str = DEFAULT_MODEL_PRESET,
    precision: str = "auto",
    input_intrinsics_path: str | None = None,
    points_path: str | None = None,
    mask_path: str | None = None,
) -> None:
    """Estimate metric depth and camera intrinsics for a single image using Depth Pro 2."""
    import torch

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)

    height, width = rgb.shape[:2]
    f_px_in, fy_px_in, principal_point = resolve_input_intrinsics(
        input_intrinsics_path, width, height
    )
    if f_px_in is not None:
        print(
            f"  Using known intrinsics fx={f_px_in:.2f}, fy={fy_px_in:.2f} px "
            f"from {input_intrinsics_path}"
        )

    model, transform = load_depth_pro2(
        weights_path=weights_path,
        model_preset=model_preset,
        precision=precision,
        require_fov=f_px_in is None,
    )

    with torch.no_grad():
        prediction = model.infer(transform(rgb), f_px=f_px_in)

    depth_t = prediction["depth"]
    f_px_t = prediction["focallength_px"]
    if depth_t is None or f_px_t is None:
        raise RuntimeError(
            "Depth Pro 2 returned empty depth or focal length; ensure focal weights "
            "are downloaded or provide --input_intrinsics_path."
        )

    depth_np = sanitize_depth(depth_t.float().cpu().numpy())
    f_px_val = float(f_px_t.item()) if hasattr(f_px_t, "item") else float(f_px_t)
    if f_px_in is not None and fy_px_in is not None and f_px_in > 0.0:
        fy_out = (
            fy_px_in
            if abs(f_px_val - f_px_in) <= 1e-3 * max(1.0, abs(f_px_in))
            else f_px_val * (fy_px_in / f_px_in)
        )
    else:
        fy_out = None
    intrinsics = build_intrinsics(
        f_px=f_px_val,
        width=width,
        height=height,
        principal_point=principal_point,
        fy_px=fy_out,
    )

    os.makedirs(os.path.dirname(os.path.abspath(depth_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(intrinsics_path)), exist_ok=True)
    DepthImage(depth=depth_np).to_pil_image().save(depth_path)
    intrinsics.save(intrinsics_path)

    if points_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(points_path)), exist_ok=True)
        np.save(points_path, unproject_depth(depth_np, intrinsics))
    if mask_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(mask_path)), exist_ok=True)
        Image.fromarray(validity_mask(depth_np)).save(mask_path)

    print(f"Saved depth to {depth_path} and intrinsics to {intrinsics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process image to metric depth with Depth Pro 2")
    parser.add_argument("--image_path", type=str, required=True, help="Path to input image")
    parser.add_argument("--depth_path", type=str, required=True, help="Output path for depth PNG")
    parser.add_argument(
        "--intrinsics_path", type=str, required=True, help="Output path for camera intrinsics JSON"
    )
    parser.add_argument("--weights_path", type=str, required=True, help="Path to Depth Pro 2 weights")
    parser.add_argument("--model_preset", type=str, default=DEFAULT_MODEL_PRESET)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument(
        "--input_intrinsics_path",
        type=str,
        default=None,
        help="Optional known camera intrinsics JSON (fx passed as f_px)",
    )
    parser.add_argument(
        "--points_path", type=str, default=None, help="Optional output path for pointmap .npy"
    )
    parser.add_argument(
        "--mask_path", type=str, default=None, help="Optional output path for validity mask PNG"
    )
    args = parser.parse_args()
    image_to_depth(
        image_path=args.image_path,
        depth_path=args.depth_path,
        intrinsics_path=args.intrinsics_path,
        weights_path=args.weights_path,
        model_preset=args.model_preset,
        precision=args.precision,
        input_intrinsics_path=args.input_intrinsics_path,
        points_path=args.points_path,
        mask_path=args.mask_path,
    )


if __name__ == "__main__":
    main()
