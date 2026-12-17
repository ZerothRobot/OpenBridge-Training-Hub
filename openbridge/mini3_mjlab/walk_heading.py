"""Foot heading during translation."""

from __future__ import annotations

import math
from typing import Any

import torch

from mjlab.utils.lab_api.math import quat_apply, yaw_quat


FEET_HEADING_PARAMETERS = {
    "deadband_deg": 1.0,
    "error_scale_deg": 10.0,
    "max_squared_error": 9.0,
    "min_planar_speed_mps": 0.05,
    "max_yaw_rate_radps": 0.2,
}


def feet_heading_l2(env: Any) -> torch.Tensor:
    """Penalize toe-in/out without constraining foot roll, pitch or leg swing."""
    from .walk_mdp import _ids

    p = FEET_HEADING_PARAMETERS
    data = env.scene["robot"].data
    feet_quat = data.body_link_quat_w[:, _ids(env)["feet"]]
    forward = feet_quat.new_tensor((1.0, 0.0, 0.0))
    foot_forward = quat_apply(feet_quat, forward.expand(env.num_envs, 2, 3))[..., :2]
    base_forward = quat_apply(
        yaw_quat(data.root_link_quat_w), forward.expand(env.num_envs, 3),
    )[:, None, :2]
    cross = (base_forward[..., 0] * foot_forward[..., 1]
             - base_forward[..., 1] * foot_forward[..., 0])
    dot = (base_forward * foot_forward).sum(-1)
    heading_error = torch.atan2(cross, dot).abs()
    error = ((heading_error - math.radians(p["deadband_deg"])).clamp_min(0.0)
             / math.radians(p["error_scale_deg"]))
    cost = error.square().clamp_max(p["max_squared_error"]).sum(-1)
    command = env.command_manager.get_command("twist")
    eligible = ((command[:, :2].norm(dim=-1) > p["min_planar_speed_mps"])
                & (command[:, 2].abs() < p["max_yaw_rate_radps"]))
    upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    return cost * eligible * upright
