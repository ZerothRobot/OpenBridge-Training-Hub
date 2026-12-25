# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Observation and cost terms for dance tracking."""
from __future__ import annotations

import torch

from .control import ISAAC_JOINT_NAMES


def delayed_base_ang_vel(env) -> torch.Tensor:
    return env.delayed_imu()[:, :3]


def delayed_projected_gravity(env) -> torch.Tensor:
    return env.delayed_imu()[:, 3:]


def base_com_lin_vel(env) -> torch.Tensor:
    return env.scene["robot"].data.root_com_lin_vel_b


def joint_pos_rel(env, command_name: str = "motion") -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    data = command.robot.data
    return (data.joint_pos - data.default_joint_pos)[:, command.policy_joint_indexes]


def joint_vel_rel(env, command_name: str = "motion") -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    data = command.robot.data
    return (data.joint_vel - data.default_joint_vel)[:, command.policy_joint_indexes]


def joint_acc_l2(env) -> torch.Tensor:
    """Use velocity differences from consecutive physics steps."""
    robot = env.scene["robot"]
    ids = robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0]
    values = env.joint_acc_physics[:, ids]
    return values.square().sum(dim=-1)


def joint_torques_l2(env) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0]
    return robot.data.qfrc_actuator[:, ids].square().sum(-1)


def undesired_contacts(env, sensor_name: str = "undesired_contacts", threshold: float = 1.0) -> torch.Tensor:
    """Count bodies that exceed the force threshold in the sensor history."""
    data = env.scene[sensor_name].data
    if data.force_history is None:
        raise RuntimeError("Dance contact penalty requires three physics steps of force history")
    return (data.force_history.norm(dim=-1).amax(dim=-1) > threshold).sum(dim=-1).float()
