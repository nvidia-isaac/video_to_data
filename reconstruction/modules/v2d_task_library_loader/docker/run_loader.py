# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host wrapper: run a hand-object dataset loader (Stage 1 / MANO FK) in-container.

Mounts the (separately-licensed, never-vendored) MANO model dir, the raw
human-motion-data dir, and the output dir, then runs the module-dispatch loader.
The container produces the ``${dataset}_loaded`` Parquet (ManoSharpaData with
MANO + object only) consumed downstream by robotic_grounding's IK retarget.
"""
import os

from v2d.docker.container import resolve_runtime, run_in_container
from v2d.task_library_loader.docker._config import IMAGE_NAME, MODULES_DIR


def run_loader(
    dataset: str,
    output_dir: str,
    mano_model_dir: str,
    human_motion_data_dir: str,
    dataset_root: str | None = None,
    object_assets_dir: str | None = None,
    object_name: str | None = None,
    sequence_name: str | None = None,
    result_subpath: str | None = None,
    no_ground_align: bool = False,
    overwrite_object_assets: bool = False,
    device: str = "cuda:0",
    save: bool = True,
    sequence_pattern: str | None = None,
    sequence_id: str | None = None,
    max_sequences: int | None = None,
    shard_id: int | None = None,
    num_shards: int | None = None,
    dev: bool = False,
) -> None:
    use_uv = resolve_runtime(IMAGE_NAME) == "uv"
    human_motion_root = os.path.abspath(human_motion_data_dir)
    extra_volumes: list[str] = []
    if not use_uv:
        extra_volumes.append(f"{human_motion_root}:/data/human_motion_data")
    extra_args: dict[str, object] = {
        "dataset": dataset,
        "device": device,
        "save": save,
        "sequence_pattern": sequence_pattern,
        "sequence_id": sequence_id,
        "max_sequences": max_sequences,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "object_name": object_name,
        "sequence_name": sequence_name,
        "result_subpath": result_subpath,
        "no_ground_align": no_ground_align,
        "overwrite_object_assets": overwrite_object_assets,
    }
    if dataset_root is not None:
        absolute_dataset_root = os.path.abspath(dataset_root)
        if use_uv:
            extra_args["dataset_root"] = absolute_dataset_root
        else:
            relative_dataset_root = os.path.relpath(
                absolute_dataset_root, human_motion_root
            )
            if relative_dataset_root == os.pardir or relative_dataset_root.startswith(
                os.pardir + os.sep
            ):
                extra_volumes.append(f"{absolute_dataset_root}:/data/dataset_root:ro")
                extra_args["dataset_root"] = "/data/dataset_root"
            else:
                extra_args["dataset_root"] = os.path.join(
                    "/data/human_motion_data", relative_dataset_root
                )

    # Object assets (rigid URDFs + meshes). Mount the root containing
    # `urdfs/<dataset>/` and `meshes/<dataset>/` as ONE volume so the URDFs'
    # relative `../../meshes/<dataset>/…` refs resolve (MuJoCo loads arctic's
    # articulated URDF by path and follows those refs).
    if object_assets_dir is not None:
        abs_object_assets = os.path.abspath(object_assets_dir)
        if use_uv:
            extra_args["object_model_root"] = os.path.join(
                abs_object_assets, "urdfs", dataset
            )
            extra_args["mesh_dir"] = os.path.join(
                abs_object_assets, "meshes", dataset
            )
        else:
            extra_volumes.append(f"{abs_object_assets}:/data/object_assets")
            extra_args["object_model_root"] = f"/data/object_assets/urdfs/{dataset}"
            extra_args["mesh_dir"] = f"/data/object_assets/meshes/{dataset}"

    run_in_container(
        image=IMAGE_NAME,
        module="v2d.task_library_loader.lib.run_loader",
        inputs={"mano_model_dir": mano_model_dir},
        outputs={"output_dir": output_dir},
        extra_args=extra_args,
        # The loaders read raw inputs from $HUMAN_MOTION_DATA_DIR/<dataset>/...
        env={
            "HUMAN_MOTION_DATA_DIR": (
                human_motion_root if use_uv else "/data/human_motion_data"
            )
        },
        extra_volumes=extra_volumes or None,
        dev=dev,
        modules_dir=MODULES_DIR,
        gpus=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mano_model_dir", required=True)
    parser.add_argument("--human_motion_data_dir", required=True)
    parser.add_argument(
        "--dataset_root",
        default=None,
        help="Raw dataset or sequence root; mounted read-only when it is external.",
    )
    parser.add_argument("--object_name", default=None)
    parser.add_argument("--sequence_name", default=None)
    parser.add_argument("--result_subpath", default=None)
    parser.add_argument(
        "--no_ground_align",
        action="store_true",
        help="Preserve an already gravity-aligned bundle's world rotation.",
    )
    parser.add_argument(
        "--overwrite_object_assets",
        action="store_true",
        help="Overwrite existing object mesh assets when the mesh changed.",
    )
    parser.add_argument(
        "--object_assets_dir",
        default=None,
        help="Root holding urdfs/<dataset>/ + meshes/<dataset>/ (mounted as one "
        "volume so URDF '../../meshes/...' refs resolve). Omit for h2o/grab/dexycb.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save", action="store_true", default=True)
    parser.add_argument("--sequence_pattern", default=None)
    parser.add_argument("--sequence_id", default=None)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--shard_id", type=int, default=None)
    parser.add_argument("--num_shards", type=int, default=None)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    run_loader(
        dataset=args.dataset,
        output_dir=args.output_dir,
        mano_model_dir=args.mano_model_dir,
        human_motion_data_dir=args.human_motion_data_dir,
        dataset_root=args.dataset_root,
        object_assets_dir=args.object_assets_dir,
        object_name=args.object_name,
        sequence_name=args.sequence_name,
        result_subpath=args.result_subpath,
        no_ground_align=args.no_ground_align,
        overwrite_object_assets=args.overwrite_object_assets,
        device=args.device,
        save=args.save,
        sequence_pattern=args.sequence_pattern,
        sequence_id=args.sequence_id,
        max_sequences=args.max_sequences,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        dev=args.dev,
    )
