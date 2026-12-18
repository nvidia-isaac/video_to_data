# SPDX-License-Identifier: Apache-2.0
"""Extra cost for contact-aware Vega Sharpa expert training."""


def joint_power(env):
    """Sum the absolute mechanical power of each actuator, in watts.

    Use the Isaac Lab 3 actuator estimate. Opposite joint velocities must
    not allow cancellation between a braking arm and a driven arm.
    """
    robot = env.scene["robot"]
    power = robot.actuators.applied_effort.torch * robot.data.joint_vel.torch
    return power.abs().sum(dim=-1)
