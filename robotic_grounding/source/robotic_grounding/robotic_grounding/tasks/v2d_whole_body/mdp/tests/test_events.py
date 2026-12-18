# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for environment events."""

import unittest
from typing import Any

import torch
from robotic_grounding.tests.utils import APP_IS_READY

if APP_IS_READY:
    import isaaclab.utils.math as math_utils
    from isaaclab.envs import ManagerBasedRLEnv
    from robotic_grounding.assets import WHOLE_BODY_EXAMPLE_MOTION
    from robotic_grounding.motion_schema.reader import load_motion_data_parquet
    from robotic_grounding.tasks.v2d_whole_body import G1SonicEnvCfg


@unittest.skipIf(not APP_IS_READY, "App is not ready")
class TestEvents(unittest.TestCase):
    """Test suite for events."""

    env_cfg: Any
    motion_file: str
    env: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Set up the test environment once for all tests."""
        cls.env_cfg = G1SonicEnvCfg(scene_config_path=WHOLE_BODY_EXAMPLE_MOTION)
        cls.env_cfg.scene.num_envs = 2
        cls.env_cfg.commands.motion.object_pos_offset = [0.0, 0.0, 0.0]
        cls.env_cfg.commands.motion.robot_anchor_pos_offset = [0.0, 0.0, 0.0]
        # Reset lands on the window start, so the expected frame is deterministic.
        cls.env_cfg.commands.motion.always_reset_to_first_frame = True
        cls.env_cfg.events.reset_to_trajectory_frame.params["trajectory_time_index"] = (
            0,
            1,
        )
        cls.motion_file = WHOLE_BODY_EXAMPLE_MOTION
        cls.env = ManagerBasedRLEnv(cfg=cls.env_cfg)

    @classmethod
    def tearDownClass(cls) -> None:
        """Clean up after all tests."""
        cls.env.close()

    def test_reset_to_trajectory_start(self) -> None:
        """Test that reset_robot_to_trajectory_start correctly positions the robot."""
        # Load the motion data to compare against
        motion_data = load_motion_data_parquet(self.motion_file, device=self.env.device)

        # Extract first frame data (parquet stores WXYZ; Isaac Lab 3.0 uses XYZW)
        expected_root_pos = motion_data.robot_root_position[0]  # (3,)
        expected_root_quat = math_utils.convert_quat(
            motion_data.robot_root_wxyz[0], to="xyzw"
        )  # (4,)

        # Reset the environment
        obs_dict, _ = self.env.reset()

        # Get tracking command
        tracking_cmd = self.env.command_manager.get_term("motion")
        robot = self.env.scene["robot"]

        # Tracking timestep should be 0
        self.assertTrue(
            torch.all(tracking_cmd.timestep == 0),
            f"Tracking timestep should be 0, got {tracking_cmd.timestep}",
        )

        # Root position should match first frame (plus env origins)
        for env_id in range(self.env.num_envs):
            expected_pos_w = expected_root_pos + self.env.scene.env_origins[env_id]
            actual_pos_w = robot.data.root_pos_w.torch[env_id]

            pos_diff = torch.abs(expected_pos_w - actual_pos_w)
            self.assertTrue(
                torch.all(pos_diff < 0.01),  # 1cm tolerance
                f"Env {env_id}: Root position mismatch. "
                f"Expected: {expected_pos_w}, Got: {actual_pos_w}, Diff: {pos_diff}",
            )

        # Root orientation should match first frame
        for env_id in range(self.env.num_envs):
            expected_quat = expected_root_quat
            actual_quat = robot.data.root_quat_w.torch[env_id]

            # Check quaternion similarity (q and -q represent same rotation)
            quat_diff = torch.min(
                torch.abs(expected_quat - actual_quat),
                torch.abs(expected_quat + actual_quat),
            )

            self.assertTrue(
                torch.all(quat_diff < 0.01),
                f"Env {env_id}: Root orientation mismatch. "
                f"Expected: {expected_quat}, Got: {actual_quat}, Diff: {quat_diff}",
            )


if __name__ == "__main__":
    # Run tests
    unittest.main()
