# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Motion data loading for tracking commands.

Thin shim over `robotic_grounding.motion_schema`: resolves a `cfg.motion_file`
(file or Hive partition directory) into a populated `MotionData`, then
resolves the EE body IDs on the live robot.

The `MotionData` dataclass is re-exported for backward compatibility with
callers that used to import it from this module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from robotic_grounding.motion_schema import (
    SINGLE_ROBOT,
    MotionData,
    load_motion_data_parquet,
    resolve_playback_timing,
)

if TYPE_CHECKING:
    import torch
    from isaaclab.assets import Articulation

    from .tracking_command_cfg import TrackingCommandCfg


__all__ = ["MotionData", "load_motion_data"]


def load_motion_data(
    cfg: TrackingCommandCfg,
    robot: Articulation,
    device: torch.device,
    step_dt: float,
    motion_file: str | None = None,
) -> MotionData:
    """Load motion data from a `motion_v1` parquet and resolve robot body IDs.

    Args:
        cfg: The tracking command configuration (uses `cfg.motion_file`).
        robot: The live robot articulation, used to resolve EE body IDs.
        device: Target torch device for tensors.
        step_dt: Environment command step used to derive the playback FPS.
        motion_file: Optional path override used when loading a motion bank.

    Returns:
        A populated `MotionData` with `ee_link_ids` resolved against the robot.

    Raises:
        ValueError: If the loaded file is not a `single_robot` motion. The
            whole-body `TrackingCommand` indexes whole-body joint state and
            cannot consume `dual_hand` files; those should be loaded through
            the dual-hand command term or `replay_data.load_replay_trajectory`.
    """
    motion_file = cfg.motion_file if motion_file is None else motion_file
    md = load_motion_data_parquet(motion_file, device=str(device))

    if md.motion_kind != SINGLE_ROBOT:
        raise ValueError(
            f"TrackingCommand requires motion_kind={SINGLE_ROBOT!r} but the "
            f"file at {motion_file!r} has motion_kind={md.motion_kind!r}. "
            f"Dual-hand motions belong to `dual_hands_object_tracking_command` "
            f"or `replay_data.load_replay_trajectory`."
        )

    end_frame = None if cfg.motion_end_frame < 0 else cfg.motion_end_frame
    md = md.trim(cfg.motion_start_frame, end_frame)
    _, target_fps = resolve_playback_timing(cfg.dt, step_dt, cfg.motion_speed)
    md = md.resample(target_fps)

    # Parquet motion_v1 stores quaternions in WXYZ; convert to Isaac Lab 3.0 XYZW at the
    # simulation-command boundary so all downstream tracking math matches Isaac Lab tensors.
    import isaaclab.utils.math as math_utils  # noqa: PLC0415

    if md.robot_root_wxyz is not None:
        md.robot_root_wxyz = math_utils.convert_quat(
            md.robot_root_wxyz.float(), to="xyzw"
        )
    if md.object_quat_w is not None:
        md.object_quat_w = math_utils.convert_quat(md.object_quat_w.float(), to="xyzw")
    if md.object_body_wxyz is not None:
        md.object_body_wxyz = math_utils.convert_quat(
            md.object_body_wxyz.float(), to="xyzw"
        )
    if md.ee_quat_w is not None:
        md.ee_quat_w = math_utils.convert_quat(md.ee_quat_w.float(), to="xyzw")
    for side in ("left", "right"):
        wrist_q = getattr(md, f"{side}_wrist_wxyz", None)
        if wrist_q is not None:
            setattr(
                md,
                f"{side}_wrist_wxyz",
                math_utils.convert_quat(wrist_q.float(), to="xyzw"),
            )
        frames = getattr(md, f"{side}_hand_frames", None)
        if frames is not None:
            frames_xyzw = frames.float().clone()
            frames_xyzw[..., 3:7] = math_utils.convert_quat(
                frames_xyzw[..., 3:7], to="xyzw"
            )
            setattr(md, f"{side}_hand_frames", frames_xyzw)

    if md.ee_link_names:
        ee_link_ids, _ = robot.find_bodies(list(md.ee_link_names))
        md.ee_link_ids = ee_link_ids

    return md
