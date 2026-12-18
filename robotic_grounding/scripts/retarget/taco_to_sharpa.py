# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retarget TACO loaded data (ManoSharpaData with MANO+object only) to Sharpa Wave via EMR.

Reads the taco_loaded Parquet, runs EMR sequence retargeting (with TACO object
meshes when available), and saves to taco_processed.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import viser
from robotic_grounding.retarget import HUMAN_MOTION_DATA_DIR, MESHES_DIR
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
from tqdm import tqdm

logging.getLogger().setLevel(logging.ERROR)

DEFAULT_INPUT_DIR = HUMAN_MOTION_DATA_DIR / "taco" / "taco_loaded"
DEFAULT_OUTPUT_DIR = HUMAN_MOTION_DATA_DIR / "taco" / "taco_processed"
TACO_OBJECT_MODEL_DIR = MESHES_DIR / "taco"


def _resolve_taco_mesh_paths(
    object_name: str,
    object_body_names: list[str],
    object_model_root: Path,
    fallback_paths: list[str] | None,
) -> list[str | Path]:
    """Resolve per-body TACO ``{id}_cm.obj`` mesh paths."""
    parts = object_name.split("_", 1)
    tool_id = parts[0] if parts else ""
    target_id = parts[1] if len(parts) > 1 else tool_id
    name_per_body = dict(zip(object_body_names, [tool_id, target_id], strict=False))
    resolved: list[str | Path] = []
    for idx, part in enumerate(object_body_names):
        mesh_id = name_per_body.get(part, "")
        cand = object_model_root / f"{mesh_id}_cm.obj" if mesh_id else None
        if cand is not None and cand.is_file():
            resolved.append(cand)
        elif fallback_paths and idx < len(fallback_paths) and fallback_paths[idx]:
            resolved.append(fallback_paths[idx])
    return resolved


def _load_object_viser_handles(
    viser_server: viser.ViserServer,
    object_name: str,
    object_body_names: list[str],
    object_model_root: Path,
) -> dict[str, Any]:
    """Load TACO tool/target meshes and add them to the viser scene."""
    handles: dict[str, Any] = {}
    parts = object_name.split("_", 1)
    tool_id = parts[0] if parts else ""
    target_id = parts[1] if len(parts) > 1 else parts[0] if parts else ""
    name_per_body = dict(zip(object_body_names, [tool_id, target_id], strict=True))
    for part in object_body_names:
        mesh_id = name_per_body.get(part, "")
        if not mesh_id:
            continue
        mesh_path = object_model_root / f"{mesh_id}_cm.obj"
        if not mesh_path.exists():
            continue
        mesh = trimesh.load(str(mesh_path))
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)
        mesh.vertices *= 0.01
        handles[part] = viser_server.scene.add_mesh_trimesh(
            name=f"/object/{part}",
            mesh=mesh,
            position=np.array([0.0, 0.0, 0.0]),
            wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        )
    return handles


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(
        description="Retarget TACO loaded Parquet data to Sharpa Wave via EMR."
    )
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--object_model_root",
        type=Path,
        default=TACO_OBJECT_MODEL_DIR,
        help="Directory with {id}_cm.obj meshes.",
    )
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
    """Read loaded TACO Parquet, run EMR retargeting, save retargeted Parquet."""
    _ = args.device, args.mano_to_robot_scale

    if args.visualize:
        viser_server = viser.ViserServer()

    if args.save:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    right_sharpa_kinematics = (
        setup_sharpa_kinematics(side="right") if args.visualize else None
    )
    left_sharpa_kinematics = (
        setup_sharpa_kinematics(side="left") if args.visualize else None
    )

    sequence_ids = list_sequence_ids(str(args.input_dir))
    sequence_ids = filter_sequence_ids(sequence_ids, args)
    print(f"Found {len(sequence_ids)} sequences in {args.input_dir}")

    viser_object_handles: dict[str, Any] = {}
    for sequence_id in tqdm(sequence_ids):
        if args.visualize:
            for handle in viser_object_handles.values():
                handle.remove()
            viser_object_handles.clear()

        data = ManoSharpaData.from_parquet(
            str(args.input_dir),
            filters=[("sequence_id", "=", sequence_id)],
        )
        mesh_paths = _resolve_taco_mesh_paths(
            data.object_name,
            data.object_body_names,
            args.object_model_root,
            getattr(data, "object_mesh_paths", None),
        )
        d, emr_out = populate_sharpa_dict_with_emr(
            data,
            object_mesh_paths=mesh_paths,
            vertex_scale=0.01,
            emr_mode=args.emr_mode,
        )

        if args.visualize and right_sharpa_kinematics is not None and left_sharpa_kinematics is not None:
            viser_object_handles = _load_object_viser_handles(
                viser_server,
                data.object_name,
                data.object_body_names,
                args.object_model_root,
            )
            for t in range(len(data.mano_right_trans)):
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
