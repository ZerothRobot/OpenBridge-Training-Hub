"""Conservative clearance between the rotated sole and local terrain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from mjlab.sensor import ObjRef, RayCastSensorCfg
from mjlab.utils.lab_api.math import quat_apply

from .walk_calibration import SOLE_OFFSET_M
from .walk_mdp import FEET, FootGridPatternCfg


SOLE_X_RANGE_M = (-0.048055, 0.101999)
SOLE_Y_RANGE_M = (-0.031611, 0.031654)
SOLE_CLEARANCE_SCALE_M = 0.02


@dataclass
class SoleClearanceGridPatternCfg(FootGridPatternCfg):
    """17 x 9 yaw-aligned samples covering the nominal sole footprint."""

    size: tuple[float, float] = (0.16, 0.08)


def configure_sole_clearance_sensor(env_cfg: Any) -> None:
    """Share one reward-only scan between phase tracking and swing undershoot."""
    enabled = any(
        env_cfg.rewards[name].weight != 0.0
        for name in ("gait_swing_clearance", "gait_sole_clearance")
        if name in env_cfg.rewards
    )
    sensors = tuple(sensor for sensor in env_cfg.scene.sensors if sensor.name != "sole_clearance_scan")
    if enabled:
        sensors += (RayCastSensorCfg(
            name="sole_clearance_scan",
            frame=tuple(ObjRef(type="body", name=name, entity="robot") for name in FEET),
            pattern=SoleClearanceGridPatternCfg(),
            ray_alignment="yaw",
            max_distance=25.0,
            include_geom_groups=(0,),
            exclude_parent_body=True,
        ),)
    env_cfg.scene.sensors = sensors


def sole_clearance(env: Any) -> torch.Tensor:
    """Return a signed lower bound on sole clearance."""
    from .walk_mdp import _ids

    data = env.scene["robot"].data
    feet_ids = _ids(env)["feet"]
    position = data.body_link_pos_w[:, feet_ids]
    rotation = data.body_link_quat_w[:, feet_ids]
    corners = position.new_tensor([
        (x, y, -SOLE_OFFSET_M) for x in SOLE_X_RANGE_M for y in SOLE_Y_RANGE_M
    ]).expand(env.num_envs, 2, -1, -1)
    corner_z = position[..., 2, None] + quat_apply(rotation[:, :, None].expand(-1, -1, 4, -1), corners)[..., 2]
    scan = env.scene["sole_clearance_scan"].data
    ground_z = scan.hit_pos_w[..., 2].reshape(env.num_envs, 2, -1)
    distance = scan.distances.reshape(env.num_envs, 2, -1)
    valid = (distance >= 0.0) & torch.isfinite(distance) & torch.isfinite(ground_z)
    ground_max = torch.where(valid, ground_z, -torch.inf).amax(-1)
    clearance = corner_z.amin(-1) - ground_max
    return torch.where(valid.all(-1), clearance, -SOLE_CLEARANCE_SCALE_M)


def gait_sole_clearance(env: Any, gait_clock: dict | None) -> torch.Tensor:
    """Penalize swing undershoot even when the intended swing foot drags."""
    from .walk_phase import get_phase_clock, phase_targets

    if gait_clock is None:
        raise ValueError("gait_sole_clearance requires an enabled gait_clock")
    clock = get_phase_clock(env, gait_clock)
    phases = clock.foot_phases()
    _, target = phase_targets(phases, clock.config["duty_factor"])
    error = ((target - sole_clearance(env)).clamp_min(0.0) / SOLE_CLEARANCE_SCALE_M).square().clamp_max(9.0)
    swing = phases >= clock.config["duty_factor"]
    command = env.command_manager.get_command("twist")
    gravity = env.scene["robot"].data.projected_gravity_b
    upright = (-gravity[:, 2]).clamp(0.0, 0.7) / 0.7
    return (error * swing).sum(-1) * clock.active(command) * upright
