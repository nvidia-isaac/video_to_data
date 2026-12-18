# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from v2d.docker.container import run_in_container
from v2d.vidihand.docker._config import IMAGE_NAME, MODULES_DIR


def run_vidihand(
    frames_dir: str,
    intrinsics_path: str,
    hand_tracks_dir: str,
    weights: str,
    native_dir: str | None = None,
    mano_dir: str | None = None,
    intrinsics_dir: str | None = None,
    fps: float = 30.0,
    left_id: int = 2,
    right_id: int = 3,
    mode: str = "autoregressive",
    decode: str = "clip",
    resize: int = 480,
    bbox_pad: float = 0.15,
    dev: bool = False,
) -> None:
    inputs = {
        "frames_dir": frames_dir,
        "intrinsics_path": intrinsics_path,
        "weights": weights,
        "mano_dir": mano_dir,
        "intrinsics_dir": intrinsics_dir,
    }
    outputs = {"hand_tracks_dir": hand_tracks_dir, "native_dir": native_dir}
    run_in_container(
        image=IMAGE_NAME,
        module="v2d.vidihand.lib.run_vidihand",
        inputs=inputs,
        outputs=outputs,
        extra_args={
            "fps": fps,
            "left_id": left_id,
            "right_id": right_id,
            "mode": mode,
            "decode": decode,
            "resize": resize,
            "bbox_pad": bbox_pad,
        },
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ViDiHand2 and export canonical v2d hand tracks")
    parser.add_argument("--frames_dir", required=True)
    parser.add_argument("--intrinsics_path", required=True)
    parser.add_argument("--hand_tracks_dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--native_dir", default=None)
    parser.add_argument("--mano_dir", default=None)
    parser.add_argument("--intrinsics_dir", default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--left_id", type=int, default=2)
    parser.add_argument("--right_id", type=int, default=3)
    parser.add_argument("--mode", default="autoregressive")
    parser.add_argument("--decode", default="clip")
    parser.add_argument("--resize", type=int, default=480)
    parser.add_argument("--bbox_pad", type=float, default=0.15)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_vidihand(
        frames_dir=args.frames_dir,
        intrinsics_path=args.intrinsics_path,
        hand_tracks_dir=args.hand_tracks_dir,
        weights=args.weights,
        native_dir=args.native_dir,
        mano_dir=args.mano_dir,
        intrinsics_dir=args.intrinsics_dir,
        fps=args.fps,
        left_id=args.left_id,
        right_id=args.right_id,
        mode=args.mode,
        decode=args.decode,
        resize=args.resize,
        bbox_pad=args.bbox_pad,
        dev=args.dev,
    )
