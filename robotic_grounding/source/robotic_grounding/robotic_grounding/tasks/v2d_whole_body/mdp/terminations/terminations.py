# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import quat_error_magnitude

from robotic_grounding.tasks.v2d.mdp.terminations import (
    hand_wrist_away_from_trajectory as _v2d_hand_wrist_away_from_trajectory,
)


def robot_state_diverged(
    env: ManagerBasedRLEnv,
    asset_cfg: Any = None,
    max_joint_vel: float = 100.0,
) -> torch.Tensor:
    """Terminate envs whose robot state has gone non-finite or implausibly fast.

    Without it a rare PhysX blow-up in ONE env produces NaN/inf joint state, which flows
    into the observations and then into the PPO update, where it surfaces as
    ``RuntimeError: normal expects all elements of std >= 0.0`` and kills the whole run --
    observed on the vega manip baselines at ~5.6-6.3k iterations. Resetting only the
    offending env keeps its corrupted state out of the observations, rewards and value
    target.

    Root state is checked as well as joint state: a diverged base pose reaches the
    tracking observations even when joint velocities are still finite.

    Args:
        env: The environment instance.
        asset_cfg: Scene entity for the robot articulation (defaults to "robot").
        max_joint_vel: Joint-velocity magnitude above which the state is divergent.
            Set well above any legitimate motion so this only fires on real divergence.

    Returns:
        Boolean tensor of shape (num_envs,) indicating whether to terminate.
    """
    name = getattr(asset_cfg, "name", None) or "robot"
    data = env.scene[name].data
    joint_vel = data.joint_vel.torch
    diverged = ~torch.isfinite(joint_vel).all(dim=1)
    diverged |= (joint_vel.abs() > max_joint_vel).any(dim=1)
    diverged |= ~torch.isfinite(data.joint_pos.torch).all(dim=1)
    diverged |= ~torch.isfinite(data.root_state_w.torch).all(dim=1)
    return diverged


def _mask_freeze(command: Any, terminated: torch.Tensor) -> torch.Tensor:
    """Suppress termination during the post-reset freeze period."""
    freeze_steps = getattr(command.cfg, "reset_freeze_steps", 0)
    if freeze_steps > 0:
        in_freeze = command.steps_since_last_reset <= freeze_steps
        return terminated & ~in_freeze
    return terminated


def timestep_termination(
    env: ManagerBasedRLEnv,
    command_name: str,
) -> torch.Tensor:
    """Terminate when the trajectory is completed."""
    command = env.command_manager.get_term(command_name)
    end_timestep = getattr(
        command, "trajectory_end_timestep", command.num_timesteps - 1
    )
    return command.timestep >= end_timestep


def anchor_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 0.7,
) -> torch.Tensor:
    """Terminate when the anchor position is too far from the command."""
    command = env.command_manager.get_term(command_name)
    error = torch.norm(
        command.robot_anchor_pos_w - command.command_anchor_pos_w, dim=-1
    )
    return error > threshold


def anchor_quat_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 0.7,
) -> torch.Tensor:
    """Terminate when the anchor orientation is too far from the command."""
    command = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(
        command.robot_anchor_quat_w, command.command_anchor_quat_w
    )
    return error > threshold


def ee_position_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 0.15,
) -> torch.Tensor:
    """Terminate when either EE is too far from the command. Freeze-aware."""
    command = env.command_manager.get_term(command_name)
    # Per-link error, terminate if ANY link exceeds threshold
    error = torch.norm(
        command.command_ee_pos_w - command.robot_ee_pos_w, dim=-1
    )  # (num_envs, num_ee)
    terminated = error.max(dim=-1).values > threshold
    return _mask_freeze(command, terminated)


def ee_quat_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 1.5,
) -> torch.Tensor:
    """Terminate when either EE orientation is too far from the command. Freeze-aware."""
    command = env.command_manager.get_term(command_name)
    cmd_flat = command.command_ee_quat_w.reshape(-1, 4)
    robot_flat = command.robot_ee_quat_w.reshape(-1, 4)
    error = quat_error_magnitude(cmd_flat, robot_flat).reshape(command.num_envs, -1)
    terminated = error.max(dim=-1).values > threshold
    return _mask_freeze(command, terminated)


def joint_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 2.0,
) -> torch.Tensor:
    """Terminate when joint positions are too far from the command. Freeze-aware."""
    command = env.command_manager.get_term(command_name)
    error = torch.norm(command.robot_joint_pos - command.command_joint_pos, dim=-1)
    terminated = error > threshold
    return _mask_freeze(command, terminated)


def object_pos_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 0.1,
) -> torch.Tensor:
    """Terminate when any object body position is too far from the command."""
    command = env.command_manager.get_term(command_name)
    if hasattr(command, "object_body_position_command_e") and hasattr(
        command, "object_position_e"
    ):
        error = torch.norm(
            command.object_position_e - command.object_body_position_command_e,
            dim=-1,
        )
        terminated = (error > threshold).any(dim=-1)
    else:
        error = torch.norm(command.object_pos_w - command.command_object_pos_w, dim=-1)
        terminated = error > threshold
    return _mask_freeze(command, terminated)


def object_quat_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Terminate when any object body orientation is too far from the command."""
    command = env.command_manager.get_term(command_name)
    if hasattr(command, "object_body_wxyz_command_e") and hasattr(
        command, "object_orientation_e"
    ):
        error = quat_error_magnitude(
            command.object_orientation_e.reshape(-1, 4),
            command.object_body_wxyz_command_e.reshape(-1, 4),
        ).reshape(command.num_envs, -1)
        terminated = (error > threshold).any(dim=-1)
    else:
        error = quat_error_magnitude(
            command.object_quat_w, command.command_object_quat_w
        )
        terminated = error > threshold
    return _mask_freeze(command, terminated)


def hand_wrist_away_from_trajectory(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
) -> torch.Tensor:
    """V2D hands hand-away termination with whole-body reset-freeze masking."""
    command = env.command_manager.get_term(command_name)
    terminated = _v2d_hand_wrist_away_from_trajectory(
        env,
        command_name=command_name,
        threshold=threshold,
    )
    return _mask_freeze(command, terminated)
