# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from v2d.docker.container import run_in_container
from v2d.sam3.docker._config import IMAGE_NAME, MODULES_DIR


def run_video_to_masks(
    video_path: str,
    prompts_path: str,
    masks_dir: str,
    weights_dir: str,
    mask_extension: str = "",
    output_prob_thresh: float = 0.5,
    dev: bool = False,
) -> None:
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.sam3.lib.video_to_masks",
        inputs={
            "video_path": video_path,
            "prompts_path": prompts_path,
            "weights_dir": weights_dir,
        },
        outputs={"masks_dir": masks_dir},
        extra_args={
            "mask_extension": mask_extension or None,
            "output_prob_thresh": output_prob_thresh,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
        pass_hf_token=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process video to masks using SAM 3")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--prompts_path", type=str, required=True)
    parser.add_argument("--masks_dir", type=str, required=True)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--mask_extension", type=str, default="")
    parser.add_argument("--output_prob_thresh", type=float, default=0.5)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_video_to_masks(
        video_path=args.video_path,
        prompts_path=args.prompts_path,
        masks_dir=args.masks_dir,
        weights_dir=args.weights_dir,
        mask_extension=args.mask_extension,
        output_prob_thresh=args.output_prob_thresh,
        dev=args.dev,
    )
