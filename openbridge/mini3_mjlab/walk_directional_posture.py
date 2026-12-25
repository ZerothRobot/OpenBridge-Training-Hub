"""Command-dependent posture preferences, without changing policy inputs."""

from __future__ import annotations

import math
from typing import Any

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat


DIRECTIONAL_POSTURE_PARAMETERS = {
    "lateral": {
        "lead_allowance_m": 0.03,
        "error_scale_m": 0.05,
        "max_squared_error": 9.0,
        "full_activation_speed_mps": 0.2,
    },
    "forward": {
        "backtilt_allowance_deg": 1.0,
        "excess_cap_deg": 30.0,
        "full_activation_forward_speed_mps": 0.2,
    },
}


def _smoothstep(value: torch.Tensor) -> torch.Tensor:
    fraction = value.clamp(0.0, 1.0)
    return fraction.square() * (3.0 - 2.0 * fraction)


def lateral_torso_lead_l2(env: Any) -> torch.Tensor:
    """Limit leading the feet along lateral-dominant commands, symmetrically."""
    from .walk_mdp import _ids

    robot = env.scene["robot"]
    if not hasattr(env, "_walk_lateral_torso_id"):
        env._walk_lateral_torso_id = robot.find_bodies(("waist_yaw_link",), preserve_order=True)[0][0]
    data = robot.data
    midpoint = data.body_link_pos_w[:, _ids(env)["feet"]].mean(dim=1)
    relative = quat_apply_inverse(
        yaw_quat(data.root_link_quat_w),
        data.body_link_pos_w[:, env._walk_lateral_torso_id] - midpoint,
    )[:, :2]
    command = env.command_manager.get_command("twist")[:, :2]
    speed = command.norm(dim=-1)
    direction = command / speed.clamp_min(1.0e-6).unsqueeze(-1)
    lead = (relative * direction).sum(dim=-1)
    lateral_fraction = command[:, 1].abs() / command.abs().sum(dim=-1).clamp_min(1.0e-6)
    params = DIRECTIONAL_POSTURE_PARAMETERS["lateral"]
    gate = _smoothstep(speed / params["full_activation_speed_mps"])
    gate *= _smoothstep(2.0 * lateral_fraction - 1.0)
    error = (lead - params["lead_allowance_m"]).clamp_min(0.0) / params["error_scale_m"]
    return error.square().clamp_max(params["max_squared_error"]) * gate


def forward_backtilt_l2(env: Any) -> torch.Tensor:
    """Add a one-sided cost for backward base pitch during forward travel."""
    gravity = env.scene["robot"].data.projected_gravity_b
    pitch = torch.atan2(gravity[:, 0], gravity[:, 1:].norm(dim=-1))
    params = DIRECTIONAL_POSTURE_PARAMETERS["forward"]
    error = (-pitch - math.radians(params["backtilt_allowance_deg"])).clamp(
        0.0, math.radians(params["excess_cap_deg"]),
    )
    command = env.command_manager.get_command("twist")
    gate = _smoothstep(command[:, 0] / params["full_activation_forward_speed_mps"])
    return error.square() * gate
