"""Allow sideways steps to open while discouraging inward ankle crowding."""

from __future__ import annotations

from typing import Any

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .walk_lateral_tracking import lateral_motion_gate
from .walk_calibration import (
    FEET_DISTANCE_RANGE_M, KNEE_DISTANCE_RANGE_M,
)


FEET_SEPARATION_PARAMETERS = {
    "minimum_width_m": 0.10,
    "error_scale_m": 0.03,
    "max_squared_error": 16.0,
}


def lateral_width_reward(env: Any, term: str) -> torch.Tensor:
    """Prefer the default standing width, relaxing its upper band for side steps."""
    from .walk_mdp import _ids, lateral_distance_reward

    body_key, bounds = {
        "feet_distance": ("feet", FEET_DISTANCE_RANGE_M),
        "knee_distance": ("knees", KNEE_DISTANCE_RANGE_M),
    }[term]
    data = env.scene["robot"].data
    return lateral_distance_reward(
        data.body_link_pos_w[:, _ids(env)[body_key]],
        data.root_link_pos_w, data.root_link_quat_w, *bounds,
        upper_relaxation=lateral_motion_gate(env.command_manager.get_command("twist")),
    )


def lateral_feet_separation_l2(env: Any) -> torch.Tensor:
    """Penalize narrow/crossed ankles, including the airborne foot."""
    from .walk_mdp import _ids

    params = FEET_SEPARATION_PARAMETERS
    data = env.scene["robot"].data
    feet = data.body_link_pos_w[:, _ids(env)["feet"]]
    difference = feet[:, 0] - feet[:, 1]
    width = quat_apply_inverse(yaw_quat(data.root_link_quat_w), difference)[:, 1]
    error = (params["minimum_width_m"] - width).clamp_min(0.0) / params["error_scale_m"]
    cost = error.square().clamp_max(params["max_squared_error"])
    command = env.command_manager.get_command("twist")
    return cost * lateral_motion_gate(command)
