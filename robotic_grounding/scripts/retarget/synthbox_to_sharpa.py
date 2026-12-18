# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retarget the synthetic ``synthbox`` loaded data to Sharpa Wave via EMR.

``synthbox`` is a fully synthetic, license-free dataset (see
``scripts/make_synthbox_fixtures.py``) used by the E2E tests. This retargeter
reads the ``synthbox_loaded`` Parquet, runs EMR sequence retargeting to fill
``robot_*`` fields, and writes ``synthbox_processed``.

Usage:
  python scripts/retarget/synthbox_to_sharpa.py --save
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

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
)
from tqdm import tqdm

logging.getLogger().setLevel(logging.ERROR)

DEFAULT_INPUT_DIR = HUMAN_MOTION_DATA_DIR / "synthbox" / "synthbox_loaded"
DEFAULT_OUTPUT_DIR = HUMAN_MOTION_DATA_DIR / "synthbox" / "synthbox_processed"


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(
        description="Retarget synthbox loaded Parquet to Sharpa Wave via EMR."
    )
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save", action="store_true", default=False)
    parser.add_argument("--mano_to_robot_scale", type=float, default=1.0)
    parser.add_argument(
        "--emr_mode",
        type=str,
        default="auto",
        choices=["auto", "interaction_mesh", "interaction_mesh_fast", "keypoints"],
    )
    add_sequence_filter_args(parser)
    return parser.parse_args()


def _resolve_synthbox_mesh_paths(
    input_dir: Path, data: ManoSharpaData
) -> list[str | Path]:
    """Resolve articulated synthbox meshes next to *input_dir* or from Parquet paths."""
    existing = [p for p in (data.object_mesh_paths or []) if p and Path(p).is_file()]
    if len(existing) == len(data.object_body_names):
        return existing
    box_dir = input_dir.parent / "object_assets" / "meshes" / "synthbox" / data.object_name
    cands = [box_dir / f"{part}.obj" for part in data.object_body_names]
    if all(p.is_file() for p in cands):
        return cands
    return list(data.object_mesh_paths or [])


def main(args: argparse.Namespace) -> None:
    """Read loaded synthbox Parquet, run EMR retargeting, save retargeted Parquet."""
    _ = args.device, args.mano_to_robot_scale

    if args.save:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    sequence_ids = list_sequence_ids(str(args.input_dir))
    sequence_ids = filter_sequence_ids(sequence_ids, args)
    print(f"Found {len(sequence_ids)} sequences in {args.input_dir}")

    for sequence_id in tqdm(sequence_ids):
        data = ManoSharpaData.from_parquet(
            str(args.input_dir),
            filters=[("sequence_id", "=", sequence_id)],
        )
        mesh_paths = _resolve_synthbox_mesh_paths(args.input_dir, data)
        d, emr_out = populate_sharpa_dict_with_emr(
            data,
            object_mesh_paths=mesh_paths,
            vertex_scale=1.0,
            emr_mode=args.emr_mode,
        )
        print(
            f"[synthbox_to_sharpa] {sequence_id}: EMR ({emr_out['emr_method_used']}) "
            f"retargeted {len(data.mano_right_trans)} frames."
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
