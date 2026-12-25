"""Waist yaw amplitude and damping relative to the pelvis, independent of heading."""

from __future__ import annotations

import math
from typing import Any

import torch


WAIST_JOINT_NAME = "waist_yaw_joint"
WAIST_DEADBAND_RAD = math.radians(3.0)
WAIST_ERROR_CAP_RAD = math.radians(30.0)


def _waist_joint_id(env: Any) -> int:
    """Resolve the relative joint by name, never by simulator traversal order."""
    if not hasattr(env, "_walk_waist_yaw_joint_id"):
        joint_ids = env.scene["robot"].find_joints((WAIST_JOINT_NAME,), preserve_order=True)[0]
        env._walk_waist_yaw_joint_id = joint_ids[0]
    return env._walk_waist_yaw_joint_id


def waist_yaw_l2(env: Any) -> torch.Tensor:
    """Allow small counterrotation while discouraging excessive waist twist."""
    robot = env.scene["robot"]
    joint_id = _waist_joint_id(env)
    delta = robot.data.joint_pos[:, joint_id] - robot.data.default_joint_pos[:, joint_id]
    return (delta.abs() - WAIST_DEADBAND_RAD).clamp(0.0, WAIST_ERROR_CAP_RAD).square()


def waist_yaw_rate_l2(env: Any) -> torch.Tensor:
    """Damp waist motion relative to the pelvis, including during whole-body turns."""
    return env.scene["robot"].data.joint_vel[:, _waist_joint_id(env)].square()
