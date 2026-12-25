"""Smooth yaw-rate tracking during predominantly sideways walking."""

from __future__ import annotations

from typing import Any

import torch


LATERAL_TRACKING_PARAMETERS = {
    "full_activation_speed_mps": 0.1,
    "full_activation_max_yaw_command_radps": 0.02,
    "inactive_min_yaw_command_radps": 0.05,
    "yaw_rate_error_scale_radps": 0.2,
    "max_squared_error": 9.0,
}


def _smoothstep(value: torch.Tensor) -> torch.Tensor:
    fraction = value.clamp(0.0, 1.0)
    return fraction.square() * (3.0 - 2.0 * fraction)


def lateral_motion_gate(command: torch.Tensor) -> torch.Tensor:
    """Blend in lateral tracking as sideways motion becomes dominant."""
    planar = command[..., :2]
    speed = planar.norm(dim=-1)
    lateral_fraction = planar[..., 1].abs() / planar.abs().sum(dim=-1).clamp_min(1.0e-6)
    speed_gate = _smoothstep(speed / LATERAL_TRACKING_PARAMETERS["full_activation_speed_mps"])
    return speed_gate * _smoothstep(2.0 * lateral_fraction - 1.0)


def lateral_yaw_rate_l2(env: Any) -> torch.Tensor:
    """Resist sustained sideways yaw drift without storing a heading target."""
    params = LATERAL_TRACKING_PARAMETERS
    command = env.command_manager.get_command("twist")
    turn_start = params["full_activation_max_yaw_command_radps"]
    turn_end = params["inactive_min_yaw_command_radps"]
    turn_gate = 1.0 - _smoothstep((command[..., 2].abs() - turn_start) / (turn_end - turn_start))
    rate_error = env.scene["robot"].data.root_com_ang_vel_w[..., 2] - command[..., 2]
    cost = (rate_error / params["yaw_rate_error_scale_radps"]).square().clamp_max(params["max_squared_error"])
    return cost * lateral_motion_gate(command) * turn_gate
