"""Foot path cost in the ground frame."""

from __future__ import annotations

import math
from typing import Any

import torch

from mjlab.utils.lab_api.math import quat_apply, yaw_quat

from .walk_calibration import SOLE_OFFSET_M
from .walk_lateral_tracking import lateral_motion_gate


SWING_PATH_PARAMETERS = {
    "deadband_m": 0.003,
    "lateral_deadband_m": 0.015,
    "error_scale_m": 0.02,
    "max_squared_error": 9.0,
    "velocity_deadband_mps": 0.02,
    "lateral_velocity_deadband_mps": 0.06,
    "velocity_error_scale_mps": 0.25,
    "velocity_max_squared_error": 9.0,
    "min_planar_speed_mps": 0.05,
    "max_yaw_rate_radps": 0.2,
    "command_change_tolerance": 1.0e-4,
}


class SwingPathTracker:
    """Track each foot from its last observed stance through touchdown."""

    def __init__(self, num_envs: int, device: str | torch.device):
        self.anchor_xy = torch.zeros(num_envs, 2, 2, device=device)
        self.direction_xy = torch.zeros_like(self.anchor_xy)
        self.command = torch.zeros(num_envs, 2, 3, device=device)
        self.was_contact = torch.zeros(num_envs, 2, device=device, dtype=torch.bool)
        self.valid = torch.zeros_like(self.was_contact)
        self.previous_xy = torch.zeros_like(self.anchor_xy)
        self.previous_command = torch.zeros(num_envs, 3, device=device)
        self.velocity_direction_xy = torch.zeros_like(self.anchor_xy)
        self.has_previous = torch.zeros(num_envs, device=device, dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.was_contact[ids] = False
        self.valid[ids] = False
        self.anchor_xy[ids] = 0.0
        self.direction_xy[ids] = 0.0
        self.command[ids] = 0.0
        self.previous_xy[ids] = 0.0
        self.previous_command[ids] = 0.0
        self.velocity_direction_xy[ids] = 0.0
        self.has_previous[ids] = False

    def compute(self, foot_pos_w: torch.Tensor, root_quat_w: torch.Tensor,
                command: torch.Tensor, in_contact: torch.Tensor) -> torch.Tensor:
        """Return the path cost at 50 Hz."""
        return self.compute_rewards(foot_pos_w, root_quat_w, command, in_contact, 0.02)["feet_swing_path_l2"]

    def compute_rewards(self, sole_pos_w: torch.Tensor, root_quat_w: torch.Tensor,
                        command: torch.Tensor, in_contact: torch.Tensor,
                        step_dt: float) -> dict[str, torch.Tensor]:
        """Track lateral displacement and speed."""
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError("Swing-path control timestep must be finite and positive")
        p = SWING_PATH_PARAMETERS
        speed = command[:, :2].norm(dim=-1)
        eligible = ((speed > p["min_planar_speed_mps"])
                    & (command[:, 2].abs() < p["max_yaw_rate_radps"]))
        liftoff = self.was_contact & ~in_contact
        direction_b = torch.cat((command[:, :2] / speed.clamp_min(1.0e-6)[:, None],
                                 torch.zeros_like(speed[:, None])), dim=-1)
        direction_w = quat_apply(yaw_quat(root_quat_w), direction_b)[:, :2]
        self.direction_xy[:] = torch.where(liftoff[..., None], direction_w[:, None], self.direction_xy)
        self.command[:] = torch.where(liftoff[..., None], command[:, None], self.command)
        stable = (command[:, None] - self.command).abs().amax(-1) <= p["command_change_tolerance"]
        self.valid[:] = torch.where(liftoff, eligible[:, None], self.valid & stable & eligible[:, None])

        # Allow more fore-aft motion during side steps.
        lateral_gate = lateral_motion_gate(command)
        position_deadband = p["deadband_m"] + lateral_gate * (p["lateral_deadband_m"] - p["deadband_m"])
        velocity_deadband = (p["velocity_deadband_mps"]
                             + lateral_gate * (p["lateral_velocity_deadband_mps"] - p["velocity_deadband_mps"]))
        displacement = sole_pos_w[..., :2] - self.anchor_xy
        cross_track = (displacement[..., 0] * self.direction_xy[..., 1]
                       - displacement[..., 1] * self.direction_xy[..., 0]).abs()
        error = (cross_track - position_deadband[:, None]).clamp_min(0.0) / p["error_scale_m"]
        # Include the first grounded sample, before replacing the swing anchor.
        cost = torch.where(self.valid, error.square().clamp_max(p["max_squared_error"]), 0.0).sum(-1)

        sample_stable = (command - self.previous_command).abs().amax(-1) <= p["command_change_tolerance"]
        new_velocity_frame = liftoff | (~self.has_previous | ~sample_stable)[:, None]
        self.velocity_direction_xy[:] = torch.where(
            new_velocity_frame[..., None], direction_w[:, None], self.velocity_direction_xy,
        )
        velocity = (sole_pos_w[..., :2] - self.previous_xy) / step_dt
        lateral_speed = (velocity[..., 0] * self.velocity_direction_xy[..., 1]
                         - velocity[..., 1] * self.velocity_direction_xy[..., 0]).abs()
        velocity_error = ((lateral_speed - velocity_deadband[:, None]).clamp_min(0.0)
                          / p["velocity_error_scale_mps"])
        velocity_valid = self.has_previous & sample_stable & eligible
        velocity_cost = torch.where(
            velocity_valid[:, None],
            velocity_error.square().clamp_max(p["velocity_max_squared_error"]), 0.0,
        ).sum(-1)

        self.anchor_xy[:] = torch.where(in_contact[..., None], sole_pos_w[..., :2], self.anchor_xy)
        self.valid[:] &= ~in_contact
        self.was_contact[:] = in_contact
        self.previous_xy[:] = sole_pos_w[..., :2]
        self.previous_command[:] = command
        self.has_previous[:] = True
        return {"feet_swing_path_l2": cost, "feet_swing_lateral_velocity_l2": velocity_cost}


def swing_path_rewards(env: Any) -> dict[str, torch.Tensor]:
    """Evaluate both sole-path costs once per step with existing foot contacts."""
    from .walk_mdp import _ids, contacts

    if getattr(env, "_walk_swing_path_reward_step", None) != env.common_step_counter:
        tracker = getattr(env, "_walk_swing_path", None)
        if tracker is None:
            tracker = env._walk_swing_path = SwingPathTracker(env.num_envs, env.device)
        data = env.scene["robot"].data
        feet = _ids(env)["feet"]
        foot_position = data.body_link_pos_w[:, feet]
        local_sole = foot_position.new_tensor((0.0, 0.0, -SOLE_OFFSET_M)).expand_as(foot_position)
        sole_position = foot_position + quat_apply(data.body_link_quat_w[:, feet], local_sole)
        costs = tracker.compute_rewards(
            sole_position, data.root_link_quat_w,
            env.command_manager.get_command("twist"), contacts(env), env.step_dt,
        )
        upright = (-data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
        env._walk_swing_path_reward_values = {name: cost * upright for name, cost in costs.items()}
        env._walk_swing_path_reward_step = env.common_step_counter
    return env._walk_swing_path_reward_values


def feet_swing_path_l2(env: Any) -> torch.Tensor:
    return swing_path_rewards(env)["feet_swing_path_l2"]


def feet_swing_lateral_velocity_l2(env: Any) -> torch.Tensor:
    return swing_path_rewards(env)["feet_swing_lateral_velocity_l2"]
