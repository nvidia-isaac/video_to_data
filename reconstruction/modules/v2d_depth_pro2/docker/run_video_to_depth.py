# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from v2d.depth_pro2.docker._config import IMAGE_NAME, MODULES_DIR
from v2d.docker.container import run_in_container


def run_video_to_depth(
    video_path: str,
    depth_folder: str,
    intrinsics_folder: str,
    weights_path: str,
    model_preset: str = "depthpro2-l",
    window: int = 16,
    overlap: int = 4,
    mode: str = "buffered",
    precision: str = "auto",
    input_intrinsics_path: str | None = None,
    points_folder: str | None = None,
    mask_folder: str | None = None,
    dev: bool = False,
) -> None:
    inputs = {"video_path": video_path, "weights_path": weights_path}
    if input_intrinsics_path is not None:
        inputs["input_intrinsics_path"] = input_intrinsics_path
    outputs = {"depth_folder": depth_folder, "intrinsics_folder": intrinsics_folder}
    if points_folder is not None:
        outputs["points_folder"] = points_folder
    if mask_folder is not None:
        outputs["mask_folder"] = mask_folder
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.depth_pro2.lib.video_to_depth",
        inputs=inputs,
        outputs=outputs,
        extra_args={
            "model_preset": model_preset,
            "window": window,
            "overlap": overlap,
            "mode": mode,
            "precision": precision,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process video to depth with Depth Pro 2")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--depth_folder", type=str, required=True)
    parser.add_argument("--intrinsics_folder", type=str, required=True)
    parser.add_argument("--weights_path", type=str, required=True)
    parser.add_argument("--model_preset", type=str, default="depthpro2-l")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--overlap", type=int, default=4)
    parser.add_argument("--mode", choices=("buffered", "unbuffered"), default="buffered")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--input_intrinsics_path", type=str, default=None)
    parser.add_argument("--points_folder", type=str, default=None)
    parser.add_argument("--mask_folder", type=str, default=None)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_video_to_depth(
        video_path=args.video_path,
        depth_folder=args.depth_folder,
        intrinsics_folder=args.intrinsics_folder,
        weights_path=args.weights_path,
        model_preset=args.model_preset,
        window=args.window,
        overlap=args.overlap,
        mode=args.mode,
        precision=args.precision,
        input_intrinsics_path=args.input_intrinsics_path,
        points_folder=args.points_folder,
        mask_folder=args.mask_folder,
        dev=args.dev,
    )
