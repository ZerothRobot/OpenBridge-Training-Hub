"""Knee flexion and roll costs, plus posture statistics for playback."""

from __future__ import annotations

import math
from typing import Any

import torch

from .walk_balance import stop_command_weight


KNEE_FLEXION_PARAMETERS = {
    "stand_threshold_deg": 40.0,
    "excess_scale_deg": 10.0,
}


def stand_knee_flexion_cost(
    knees: torch.Tensor, command: torch.Tensor, upright: torch.Tensor,
) -> torch.Tensor:
    """Discourage crouching on both knees as commands approach a stop."""
    params = KNEE_FLEXION_PARAMETERS
    scale = math.radians(params["excess_scale_deg"])
    excess = (knees - math.radians(params["stand_threshold_deg"])).clamp_min(0)
    return excess.sum(-1) * stop_command_weight(command) * upright / scale


ROLL_DEADBAND_RAD = math.radians(3.0)
ROLL_ERROR_CAP_RAD = math.radians(30.0)


def roll_angle(gravity_b: torch.Tensor) -> torch.Tensor:
    """Signed base roll, independent of heading and of ordinary pitch tilt."""
    return torch.atan2(-gravity_b[..., 1], -gravity_b[..., 2])


def base_roll_l2(env: Any) -> torch.Tensor:
    """Penalize excess roll in radians."""
    roll = roll_angle(env.scene["robot"].data.projected_gravity_b)
    return (roll.abs() - ROLL_DEADBAND_RAD).clamp(0.0, ROLL_ERROR_CAP_RAD).square()


def base_roll_rate_l2(env: Any) -> torch.Tensor:
    """Damp rotation about base forward x, without extra pitch/yaw damping."""
    return env.scene["robot"].data.root_com_ang_vel_b[:, 0].square()


def roll_statistics(roll_rad: torch.Tensor, base_x_rate_radps: torch.Tensor) -> dict:
    """Summarize pooled roll and rate samples."""
    roll = torch.rad2deg(roll_rad.detach().double().flatten())
    rate = base_x_rate_radps.detach().double().flatten()
    if roll.shape != rate.shape:
        raise ValueError("Roll angle and rate samples must have matching shapes")
    result = dict.fromkeys((
        "mean_deg", "rms_deg", "abs_p95_deg", "p05_p95_span_deg",
        "peak_to_peak_deg", "rate_rms_radps",
    ))
    if roll.numel():
        result.update(
            mean_deg=roll.mean().item(), rms_deg=roll.square().mean().sqrt().item(),
            abs_p95_deg=torch.quantile(roll.abs(), 0.95).item(),
            p05_p95_span_deg=(torch.quantile(roll, 0.95) - torch.quantile(roll, 0.05)).item(),
            peak_to_peak_deg=(roll.max() - roll.min()).item(),
            rate_rms_radps=rate.square().mean().sqrt().item(),
        )
    return {"sample_count": roll.numel(), "rate_axis": "base_local_x", **result}
