# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host wrapper to invoke GenIA single-view or multi-view object reconstruction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from v2d.docker.container import run_in_container
from v2d.genia.docker._config import IMAGE_NAME, MODULES_DIR


def _collect_manifest_volumes(views_manifest_path: str) -> list[str]:
    """Build read-only Docker bind mounts for directories referenced in a views manifest."""
    manifest_file = Path(views_manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        return []
    with open(manifest_file) as f:
        manifest = json.load(f)

    dirs: set[str] = set()
    intr = manifest.get("intrinsics_path")
    if intr and os.path.isabs(intr):
        dirs.add(os.path.dirname(os.path.abspath(intr)))
    for view in manifest.get("views", []):
        for key in ("image_path", "mask_path", "depth_path", "depth_mask_path"):
            raw = view.get(key)
            if raw and os.path.isabs(raw):
                dirs.add(os.path.dirname(os.path.abspath(raw)))
    return [f"{d}:{d}:ro" for d in sorted(dirs)]


def run_reconstruct_object(
    mesh_path: str,
    transform_path: str,
    intrinsics_path: str,
    weights_dir: str,
    *,
    views_manifest_path: str | None = None,
    image_path: str | None = None,
    mask_path: str | None = None,
    depth_path: str | None = None,
    depth_intrinsics_path: str | None = None,
    depth_mask_path: str | None = None,
    pointmap_path: str | None = None,
    pointmap_intrinsics_path: str | None = None,
    gaussian_ply_path: str | None = None,
    depth_backend: str = "auto",
    low_vram: bool | None = None,
    icp: bool = False,
    seed: int | None = None,
    stage1_inference_steps: int | None = None,
    appearance_steps: int | None = None,
    finetune_iterations: int | None = None,
    downscale_factor: int = 1,
    mask_depth_to_object: bool = True,
    keep_workdir: str | None = None,
    dev: bool = False,
) -> None:
    weights_abs = os.path.abspath(weights_dir)
    weights_container = f"/data/weights_dir/{os.path.basename(weights_abs)}"

    inputs: dict[str, str] = {"weights_dir": weights_dir}
    extra_volumes: list[str] | None = None
    if views_manifest_path is not None:
        inputs["views_manifest_path"] = views_manifest_path
        extra_volumes = _collect_manifest_volumes(views_manifest_path) or None
    else:
        if image_path is not None:
            inputs["image_path"] = image_path
        if mask_path is not None:
            inputs["mask_path"] = mask_path
        if depth_path is not None:
            inputs["depth_path"] = depth_path
        if depth_intrinsics_path is not None:
            inputs["depth_intrinsics_path"] = depth_intrinsics_path
        if depth_mask_path is not None:
            inputs["depth_mask_path"] = depth_mask_path
        if pointmap_path is not None:
            inputs["pointmap_path"] = pointmap_path
        if pointmap_intrinsics_path is not None:
            inputs["pointmap_intrinsics_path"] = pointmap_intrinsics_path

    outputs: dict[str, str] = {
        "mesh_path": mesh_path,
        "transform_path": transform_path,
        "intrinsics_path": intrinsics_path,
    }
    if gaussian_ply_path is not None:
        outputs["gaussian_ply_path"] = gaussian_ply_path
    if keep_workdir is not None:
        outputs["keep_workdir"] = keep_workdir

    extra_args: dict[str, object] = {
        "depth_backend": depth_backend,
        "icp": icp,
        "seed": seed,
        "stage1_inference_steps": stage1_inference_steps,
        "appearance_steps": appearance_steps,
        "finetune_iterations": finetune_iterations,
        "downscale_factor": downscale_factor,
        "no_mask_depth_to_object": not mask_depth_to_object,
    }
    if low_vram is True:
        extra_args["low_vram"] = True
    elif low_vram is False:
        extra_args["no_low_vram"] = True

    run_in_container(
        image=IMAGE_NAME,
        module="v2d.genia.lib.reconstruct_object",
        inputs=inputs,
        outputs=outputs,
        extra_args=extra_args,
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
        extra_volumes=extra_volumes,
        env={
            "TORCH_HOME": f"{weights_container}/torch_home",
            "HF_HOME": f"{weights_container}/hf_home",
        },
        pass_hf_token=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct 3D object using GenIA")
    parser.add_argument("--views_manifest_path", type=str, default=None)
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--mask_path", type=str, default=None)
    parser.add_argument("--depth_path", type=str, default=None)
    parser.add_argument("--depth_intrinsics_path", type=str, default=None)
    parser.add_argument("--depth_mask_path", type=str, default=None)
    parser.add_argument("--pointmap_path", type=str, default=None)
    parser.add_argument("--pointmap_intrinsics_path", type=str, default=None)
    parser.add_argument("--mesh_path", type=str, required=True)
    parser.add_argument("--transform_path", type=str, required=True)
    parser.add_argument("--intrinsics_path", type=str, required=True)
    parser.add_argument("--gaussian_ply_path", type=str, default=None)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--depth_backend", type=str, default="auto")
    parser.add_argument("--low_vram", action="store_true", default=False)
    parser.add_argument("--no_low_vram", action="store_true", default=False)
    parser.add_argument("--icp", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage1_inference_steps", type=int, default=None)
    parser.add_argument("--appearance_steps", type=int, default=None)
    parser.add_argument("--finetune_iterations", type=int, default=None)
    parser.add_argument("--downscale_factor", type=int, default=1)
    parser.add_argument("--no_mask_depth_to_object", action="store_true", default=False)
    parser.add_argument("--keep_workdir", type=str, default=None)
    parser.add_argument("--dev", action="store_true", default=False)
    args = parser.parse_args()
    low_vram_val = True if args.low_vram else (False if args.no_low_vram else None)
    run_reconstruct_object(
        mesh_path=args.mesh_path,
        transform_path=args.transform_path,
        intrinsics_path=args.intrinsics_path,
        weights_dir=args.weights_dir,
        views_manifest_path=args.views_manifest_path,
        image_path=args.image_path,
        mask_path=args.mask_path,
        depth_path=args.depth_path,
        depth_intrinsics_path=args.depth_intrinsics_path,
        depth_mask_path=args.depth_mask_path,
        pointmap_path=args.pointmap_path,
        pointmap_intrinsics_path=args.pointmap_intrinsics_path,
        gaussian_ply_path=args.gaussian_ply_path,
        depth_backend=args.depth_backend,
        low_vram=low_vram_val,
        icp=args.icp,
        seed=args.seed,
        stage1_inference_steps=args.stage1_inference_steps,
        appearance_steps=args.appearance_steps,
        finetune_iterations=args.finetune_iterations,
        downscale_factor=args.downscale_factor,
        mask_depth_to_object=not args.no_mask_depth_to_object,
        keep_workdir=args.keep_workdir,
        dev=args.dev,
    )
