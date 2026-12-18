# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retarget DexYCB loaded data (ManoSharpaData with MANO+object only) to Sharpa via EMR.

Reads the dexycb_loaded Parquet (ManoSharpaData; produced upstream by
reconstruction's v2d_task_library_loader load workflow),
runs EMR sequence retargeting to fill robot_* fields, and saves to dexycb_processed.

Usage:
  1. (upstream) reconstruction load workflow writes dexycb_loaded Parquet
  2. python scripts/retarget/dexycb_to_sharpa.py --save
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from robotic_grounding.retarget import HUMAN_MOTION_DATA_DIR
from robotic_grounding.retarget.data_logger import (
    ManoSharpaData,
    add_sequence_filter_args,
    filter_sequence_ids,
    list_sequence_ids,
)
from robotic_grounding.retarget.retarget_utils import (
    DEFAULT_PARTITION_COLS,
    populate_sharpa_dict_with_emr,
    setup_sharpa_kinematics,
)

logging.getLogger().setLevel(logging.ERROR)

DEFAULT_INPUT_DIR = HUMAN_MOTION_DATA_DIR / "dexycb" / "dexycb_loaded"
DEFAULT_OUTPUT_DIR = HUMAN_MOTION_DATA_DIR / "dexycb" / "dexycb_processed"

# DexYCB uses no wrist link-to-site rotation offset (same as Hot3D, OakInk2).
DexYCB_LINK_TO_SITE_QUAT_XYZW = None


def _load_object_viser_handles(
    viser_server: Any,
    object_mesh_paths: list[str],
    object_body_names: list[str],
) -> dict[str, Any]:
    """Load DexYCB object meshes from stored schema paths and add to viser scene."""
    handles: dict[str, Any] = {}
    for part, path in zip(object_body_names, object_mesh_paths, strict=True):
        if not path or not Path(path).exists():
            continue
        mesh = trimesh.load(path)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        handles[part] = viser_server.scene.add_mesh_trimesh(
            name=f"/object/{part}",
            mesh=mesh,
            position=np.array([0.0, 0.0, 0.0]),
            wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
    return handles


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the DexYCB-to-Sharpa retargeting script."""
    parser = argparse.ArgumentParser(
        description="Retarget DexYCB loaded Parquet data to Sharpa (run IK, fill robot_*)."
    )
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--visualize", action="store_true", default=False)
    parser.add_argument("--save", action="store_true", default=False)
    parser.add_argument("--mano_to_robot_scale", type=float, default=1.2)
    parser.add_argument(
        "--emr_mode",
        type=str,
        default="auto",
        choices=["auto", "interaction_mesh", "interaction_mesh_fast", "keypoints"],
    )
    add_sequence_filter_args(parser)
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    """Read loaded DexYCB Parquet, run EMR retargeting, save retargeted Parquet."""
    _ = args.device, args.mano_to_robot_scale

    if args.visualize:
        import viser  # noqa: PLC0415

        viser_server = viser.ViserServer()
        right_sharpa_kinematics = setup_sharpa_kinematics(side="right")
        left_sharpa_kinematics = setup_sharpa_kinematics(side="left")
    else:
        viser_server = None
        right_sharpa_kinematics = None
        left_sharpa_kinematics = None

    if args.save:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    sequence_ids = list_sequence_ids(str(args.input_dir))
    sequence_ids = filter_sequence_ids(sequence_ids, args)
    print(f"Found {len(sequence_ids)} sequences in {args.input_dir}")

    viser_object_handles: dict[str, Any] = {}
    for seq_idx, sequence_id in enumerate(sequence_ids):
        print(
            f"[{seq_idx + 1}/{len(sequence_ids)}] starting {sequence_id}",
            flush=True,
        )
        if args.visualize:
            for handle in viser_object_handles.values():
                handle.remove()
            viser_object_handles.clear()

        data = ManoSharpaData.from_parquet(
            str(args.input_dir),
            filters=[("sequence_id", "=", sequence_id)],
        )
        num_frames = len(data.mano_right_trans)
        print(
            f"[{seq_idx + 1}/{len(sequence_ids)}] {sequence_id}: {num_frames} frames",
            flush=True,
        )

        d, emr_out = populate_sharpa_dict_with_emr(
            data,
            vertex_scale=1.0,
            emr_mode=args.emr_mode,
        )
        print(
            f"  [{sequence_id}] EMR ({emr_out['emr_method_used']}) retargeted {num_frames} frames",
            flush=True,
        )

        if args.visualize and viser_server is not None:
            object_mesh_paths = getattr(data, "object_mesh_paths", None) or []
            viser_object_handles = _load_object_viser_handles(
                viser_server,
                object_mesh_paths,
                data.object_body_names,
            )
            for t in range(num_frames):
                right_sharpa_kinematics.visualize(viser_server, emr_out["right_qpos"][t])
                left_sharpa_kinematics.visualize(viser_server, emr_out["left_qpos"][t])
                for obj_idx, obj_name in enumerate(data.object_body_names):
                    if obj_name in viser_object_handles:
                        viser_object_handles[obj_name].position = np.asarray(
                            data.object_body_position[t][obj_idx]
                        )
                        viser_object_handles[obj_name].wxyz = np.asarray(
                            data.object_body_wxyz[t][obj_idx]
                        )

        if args.save:
            retargeted = ManoSharpaData(**d)
            retargeted.save_to_parquet(
                root_path=str(args.output_dir),
                partition_cols=DEFAULT_PARTITION_COLS,
            )


if __name__ == "__main__":
    args = parse_args()
    main(args)
