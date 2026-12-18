# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from v2d.depth_pro2.docker._config import IMAGE_NAME, MODULES_DIR
from v2d.docker.container import run_in_container


def run_image_to_depth(
    image_path: str,
    depth_path: str,
    intrinsics_path: str,
    weights_path: str,
    model_preset: str = "depthpro2-l",
    precision: str = "auto",
    input_intrinsics_path: str | None = None,
    points_path: str | None = None,
    mask_path: str | None = None,
    dev: bool = False,
) -> None:
    inputs = {"image_path": image_path, "weights_path": weights_path}
    if input_intrinsics_path is not None:
        inputs["input_intrinsics_path"] = input_intrinsics_path
    outputs = {"depth_path": depth_path, "intrinsics_path": intrinsics_path}
    if points_path is not None:
        outputs["points_path"] = points_path
    if mask_path is not None:
        outputs["mask_path"] = mask_path
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.depth_pro2.lib.image_to_depth",
        inputs=inputs,
        outputs=outputs,
        extra_args={
            "model_preset": model_preset,
            "precision": precision,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process image to depth with Depth Pro 2")
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--depth_path", type=str, required=True)
    parser.add_argument("--intrinsics_path", type=str, required=True)
    parser.add_argument("--weights_path", type=str, required=True)
    parser.add_argument("--model_preset", type=str, default="depthpro2-l")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--input_intrinsics_path", type=str, default=None)
    parser.add_argument("--points_path", type=str, default=None)
    parser.add_argument("--mask_path", type=str, default=None)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_image_to_depth(
        image_path=args.image_path,
        depth_path=args.depth_path,
        intrinsics_path=args.intrinsics_path,
        weights_path=args.weights_path,
        model_preset=args.model_preset,
        precision=args.precision,
        input_intrinsics_path=args.input_intrinsics_path,
        points_path=args.points_path,
        mask_path=args.mask_path,
        dev=args.dev,
    )
