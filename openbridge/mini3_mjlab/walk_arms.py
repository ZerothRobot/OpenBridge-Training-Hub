"""Continuous shoulder coordination and arm-only motion regularization."""

from __future__ import annotations

import math
from typing import Any

import torch

from .control import ISAAC_JOINT_NAMES


ARM_ACTION_INDICES = (5, 6, 9, 10, 13, 14, 17, 18)
HIP_CENTER_OFFSET_RAD = 0.1
HIP_TARGET_LIMIT_RAD = 0.36
SHOULDER_FOLLOW_GAIN = 0.6
SHOULDER_TRACKING_SIGMA_RAD = 0.25
ARM_MOTION_FULL_SPEED_MPS = 0.1
ARM_REWARD_NAMES = (
    "shoulder_hip_smooth", "arms_action_rate_l2",
    "arms_action_smoothness_l2",
)


def validate_shoulder_follow_gain(value: float) -> float:
    """Keep the target between no hip following and the full bounded hip swing."""
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("--shoulder-follow-gain must be finite and within [0, 1]")
    return float(value)


def shoulder_hip_target(
    hip_delta: torch.Tensor,
    command: torch.Tensor,
    shoulder_forward_offset: float = 0.0,
    shoulder_follow_gain: float = SHOULDER_FOLLOW_GAIN,
) -> torch.Tensor:
    """Bound swing amplitude and blend continuously to neutral at a stop."""
    speed_fraction = (command[:, :2].norm(dim=-1) / ARM_MOTION_FULL_SPEED_MPS).clamp(0.0, 1.0)
    gate = speed_fraction.square() * (3.0 - 2.0 * speed_fraction)
    gain = validate_shoulder_follow_gain(shoulder_follow_gain)
    follow = -gain * HIP_TARGET_LIMIT_RAD * torch.tanh(
        (hip_delta - HIP_CENTER_OFFSET_RAD) / HIP_TARGET_LIMIT_RAD
    )
    return gate[:, None] * (follow - shoulder_forward_offset)


def arm_rewards(env: Any, shoulder_forward_offset: float = 0.0,
                shoulder_follow_gain: float = SHOULDER_FOLLOW_GAIN) -> dict[str, torch.Tensor]:
    """Return smooth shoulder tracking and costs restricted to the eight arm joints."""
    robot = env.scene["robot"]
    if not hasattr(env, "_walk_arm_policy_joint_ids"):
        env._walk_arm_policy_joint_ids = robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0]
    joint_ids = env._walk_arm_policy_joint_ids
    delta = robot.data.joint_pos[:, joint_ids] - robot.data.default_joint_pos[:, joint_ids]
    command = env.command_manager.get_command("twist")
    target = shoulder_hip_target(delta[:, :2], command, shoulder_forward_offset, shoulder_follow_gain)
    tracking_error = (delta[:, [5, 6]] - target) / SHOULDER_TRACKING_SIGMA_RAD
    upright = (-robot.data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    history = env.action_manager.get_term("joint_pos").history[:, :, ARM_ACTION_INDICES]
    return {
        "shoulder_hip_smooth": torch.exp(-tracking_error.square()).mean(dim=-1) * upright,
        "arms_action_rate_l2": (history[:, -1] - history[:, -2]).square().sum(dim=-1),
        "arms_action_smoothness_l2": (
            history[:, -1] - 2.0 * history[:, -2] + history[:, -3]
        ).square().sum(dim=-1),
    }
