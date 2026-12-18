# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drop-in single-image wrapper compatible with ``v2d.sam3d.docker.run_image_to_mesh``."""

from __future__ import annotations

import argparse

from v2d.genia.docker.run_reconstruct_object import run_reconstruct_object


def run_image_to_mesh(
    image_path: str,
    mask_path: str,
    mesh_path: str,
    transform_path: str,
    intrinsics_path: str,
    weights_dir: str,
    seed: int | None = None,
    stage1_only: bool = False,
    with_mesh_postprocess: bool = False,
    with_texture_baking: bool = False,
    with_layout_postprocess: bool = False,
    use_vertex_color: bool = True,
    stage1_inference_steps: int | None = None,
    depth_path: str | None = None,
    depth_intrinsics_path: str | None = None,
    depth_mask_path: str | None = None,
    pointmap_path: str | None = None,
    pointmap_intrinsics_path: str | None = None,
    gaussian_ply_path: str | None = None,
    low_vram: bool | None = None,
    icp: bool = False,
    dev: bool = False,
) -> None:
    del with_mesh_postprocess, with_texture_baking, with_layout_postprocess, use_vertex_color
    run_reconstruct_object(
        image_path=image_path,
        mask_path=mask_path,
        mesh_path=mesh_path,
        transform_path=transform_path,
        intrinsics_path=intrinsics_path,
        weights_dir=weights_dir,
        depth_path=depth_path,
        depth_intrinsics_path=depth_intrinsics_path,
        depth_mask_path=depth_mask_path,
        pointmap_path=pointmap_path,
        pointmap_intrinsics_path=pointmap_intrinsics_path,
        gaussian_ply_path=gaussian_ply_path,
        seed=seed,
        stage1_inference_steps=stage1_inference_steps,
        finetune_iterations=0 if stage1_only else None,
        low_vram=low_vram,
        icp=icp,
        dev=dev,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process single image to mesh using GenIA")
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--mask_path", type=str, required=True)
    parser.add_argument("--mesh_path", type=str, required=True)
    parser.add_argument("--transform_path", type=str, required=True)
    parser.add_argument("--intrinsics_path", type=str, required=True)
    parser.add_argument("--weights_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stage1_only", action="store_true")
    parser.add_argument("--with_mesh_postprocess", action="store_true")
    parser.add_argument("--with_texture_baking", action="store_true")
    parser.add_argument("--with_layout_postprocess", action="store_true")
    parser.add_argument("--use_vertex_color", action="store_true", default=True)
    parser.add_argument("--stage1_inference_steps", type=int, default=None)
    parser.add_argument("--depth_path", type=str, default=None)
    parser.add_argument("--depth_intrinsics_path", type=str, default=None)
    parser.add_argument("--depth_mask_path", type=str, default=None)
    parser.add_argument("--pointmap_path", type=str, default=None)
    parser.add_argument("--pointmap_intrinsics_path", type=str, default=None)
    parser.add_argument("--gaussian_ply_path", type=str, default=None)
    parser.add_argument("--low_vram", action="store_true", default=False)
    parser.add_argument("--no_low_vram", action="store_true", default=False)
    parser.add_argument("--icp", action="store_true", default=False)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    low_vram_val = True if args.low_vram else (False if args.no_low_vram else None)
    run_image_to_mesh(
        image_path=args.image_path,
        mask_path=args.mask_path,
        mesh_path=args.mesh_path,
        transform_path=args.transform_path,
        intrinsics_path=args.intrinsics_path,
        weights_dir=args.weights_dir,
        seed=args.seed,
        stage1_only=args.stage1_only,
        with_mesh_postprocess=args.with_mesh_postprocess,
        with_texture_baking=args.with_texture_baking,
        with_layout_postprocess=args.with_layout_postprocess,
        use_vertex_color=args.use_vertex_color,
        stage1_inference_steps=args.stage1_inference_steps,
        depth_path=args.depth_path,
        depth_intrinsics_path=args.depth_intrinsics_path,
        depth_mask_path=args.depth_mask_path,
        pointmap_path=args.pointmap_path,
        pointmap_intrinsics_path=args.pointmap_intrinsics_path,
        gaussian_ply_path=args.gaussian_ply_path,
        low_vram=low_vram_val,
        icp=args.icp,
        dev=args.dev,
    )
