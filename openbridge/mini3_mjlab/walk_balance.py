"""Walking posture and whole-body balance."""

from __future__ import annotations

from typing import Any

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat


COM_ERROR_SCALE_M = 0.05

STOP_BALANCE_PARAMETERS = {
    "full_linear_command_mps": 0.03,
    "zero_linear_weight_mps": 0.10,
    "full_yaw_command_radps": 0.05,
    "zero_yaw_weight_radps": 0.20,
    "error_scale_m": COM_ERROR_SCALE_M,
    "max_squared_error": 9.0,
}


def stop_command_weight(command: torch.Tensor) -> torch.Tensor:
    """Activate immediately on small commands, including a moving robot's stop."""
    params = STOP_BALANCE_PARAMETERS
    linear = ((command[:, :2].norm(dim=-1) - params["full_linear_command_mps"])
              / (params["zero_linear_weight_mps"] - params["full_linear_command_mps"])).clamp(0, 1)
    yaw = ((command[:, 2].abs() - params["full_yaw_command_radps"])
           / (params["zero_yaw_weight_radps"] - params["full_yaw_command_radps"])).clamp(0, 1)
    return (1 - linear.square() * (3 - 2 * linear)) * (1 - yaw.square() * (3 - 2 * yaw))


def sole_center_midpoint_w(env: Any) -> torch.Tensor:
    """Compute the midpoint of both rotated sole centers."""
    from .walk_clearance import SOLE_X_RANGE_M, SOLE_Y_RANGE_M
    from .walk_calibration import SOLE_OFFSET_M
    from .walk_mdp import _ids

    data = env.scene["robot"].data
    feet = _ids(env)["feet"]
    positions = data.body_link_pos_w[:, feet]
    center = positions.new_tensor([
        sum(SOLE_X_RANGE_M) / 2, sum(SOLE_Y_RANGE_M) / 2, -SOLE_OFFSET_M,
    ]).expand_as(positions)
    return (positions + quat_apply(data.body_link_quat_w[:, feet], center)).mean(dim=1)


def stand_com_center_l2(env: Any) -> torch.Tensor:
    """Planar COM centering through arbitrary stopping poses and support changes."""
    data = env.scene["robot"].data
    params = STOP_BALANCE_PARAMETERS
    error = (whole_body_com_w(env)[:, :2] - sole_center_midpoint_w(env)[:, :2]) / params["error_scale_m"]
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return error.square().sum(-1).clamp_max(params["max_squared_error"]) * stop_command_weight(
        env.command_manager.get_command("twist"),
    ) * upright


BACKWARD_POSTURE_PARAMETERS = {
    "rear_limit_m": -0.04,
    "error_scale_m": 0.05,
    "max_squared_error": 9.0,
    "full_activation_backward_speed_mps": 0.2,
}

BACKWARD_COM_PARAMETERS = {
    "rear_limit_m": 0.0,
    "error_scale_m": COM_ERROR_SCALE_M,
    "max_squared_error": 9.0,
    "full_activation_backward_speed_mps": 0.2,
    "zero_command_threshold": 0.01,
}


def backward_torso_offset_l2(env: Any) -> torch.Tensor:
    """Discourage excessive torso displacement behind the feet in reverse."""
    from .walk_mdp import _ids

    robot = env.scene["robot"]
    if not hasattr(env, "_walk_backward_torso_id"):
        env._walk_backward_torso_id = robot.find_bodies(("waist_yaw_link",), preserve_order=True)[0][0]
    data = robot.data
    feet_midpoint = data.body_link_pos_w[:, _ids(env)["feet"]].mean(dim=1)
    relative = quat_apply_inverse(
        yaw_quat(data.root_link_quat_w),
        data.body_link_pos_w[:, env._walk_backward_torso_id] - feet_midpoint,
    )
    params = BACKWARD_POSTURE_PARAMETERS
    error = ((params["rear_limit_m"] - relative[:, 0]).clamp_min(0.0)
             / params["error_scale_m"])
    command = env.command_manager.get_command("twist")
    fraction = (-command[:, 0] / params["full_activation_backward_speed_mps"]).clamp(0.0, 1.0)
    gate = fraction.square() * (3.0 - 2.0 * fraction)
    return error.square().clamp_max(params["max_squared_error"]) * gate


def stand_velocity_l2(env: Any) -> torch.Tensor:
    """Resist zero-command drift without penalizing stepping joint motion."""
    command = env.command_manager.get_command("twist")
    data = env.scene["robot"].data
    standing = stop_command_weight(command)
    error = (data.root_com_lin_vel_w[:, :2] / 0.2).square().sum(-1)
    error += (data.root_com_ang_vel_w[:, 2] / 0.5).square()
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return error.clamp_max(9.0) * standing * upright


def whole_body_com_w(env: Any) -> torch.Tensor:
    """Return world COM using the randomized mass of each link."""
    robot = env.scene["robot"]
    mass = env.sim.model.body_mass[..., robot.indexing.body_ids]
    if mass.ndim == 1:
        mass = mass.unsqueeze(0)
    return (robot.data.body_com_pos_w * mass.unsqueeze(-1)).sum(dim=1) / mass.sum(
        dim=1, keepdim=True,
    ).clamp_min(1.0e-9)


def com_forward_position(env: Any) -> torch.Tensor:
    """Measure forward COM displacement relative to the ankle midpoint."""
    from .walk_mdp import _ids

    data = env.scene["robot"].data
    midpoint = data.body_link_pos_w[:, _ids(env)["feet"]].mean(dim=1)
    relative = quat_apply_inverse(yaw_quat(data.root_link_quat_w), whole_body_com_w(env) - midpoint)
    return relative[:, 0]


def backward_com_offset_l2(env: Any) -> torch.Tensor:
    """Discourage rearward COM during reverse walking and zero-command braking."""
    params = BACKWARD_COM_PARAMETERS
    data = env.scene["robot"].data
    command = env.command_manager.get_command("twist")
    standing = command[:, :2].norm(dim=-1) + command[:, 2].abs() < params["zero_command_threshold"]
    # Use yaw only so vertical motion under pitch/roll cannot activate braking.
    velocity = quat_apply_inverse(yaw_quat(data.root_link_quat_w), data.root_com_lin_vel_w)
    scale = params["full_activation_backward_speed_mps"]
    command_fraction = (-command[:, 0] / scale).clamp(0.0, 1.0)
    velocity_fraction = (-velocity[:, 0] / scale).clamp(0.0, 1.0)
    command_gate = command_fraction.square() * (3.0 - 2.0 * command_fraction)
    braking_gate = velocity_fraction.square() * (3.0 - 2.0 * velocity_fraction)
    gate = torch.maximum(command_gate, standing * braking_gate)
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    error = (params["rear_limit_m"] - com_forward_position(env)).clamp_min(0.0) / params["error_scale_m"]
    return error.square().clamp_max(params["max_squared_error"]) * gate * upright
