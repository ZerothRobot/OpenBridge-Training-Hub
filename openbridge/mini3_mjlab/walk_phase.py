"""Gait clock and contact timing."""

from __future__ import annotations

import math
from typing import Any

import torch

PHASE_FEATURE_SIZE = 4
DISABLED_GAIT_CLOCK = {"period_s": 0.0, "duty_factor": 0.55, "phase_offset": 0.5}
CONTACT_TRANSITION_PHASE = 0.03
SWING_CLEARANCE_M = 0.04
CLEARANCE_ERROR_SCALE_M = 0.03
PHASE_REWARD_WEIGHTS = {
    "gait_contact_schedule": -1.0,
    "gait_swing_clearance": -0.5,
    "gait_sole_clearance": -1.0,
}


def validate_gait_clock(gait_clock: dict | None) -> dict | None:
    """Normalize optional metadata and reject unsupported or unsafe schedules."""
    if gait_clock is None:
        return None
    if not isinstance(gait_clock, dict):
        raise ValueError("gait_clock must be a mapping or None")
    unknown = gait_clock.keys() - DISABLED_GAIT_CLOCK.keys()
    if unknown:
        raise ValueError(f"Unknown gait_clock fields: {sorted(unknown)}")
    values = DISABLED_GAIT_CLOCK | gait_clock
    for key in DISABLED_GAIT_CLOCK:
        if isinstance(values[key], bool) or not isinstance(values[key], (int, float)) or not math.isfinite(values[key]):
            raise ValueError(f"gait_clock {key} must be a finite number")
        values[key] = float(values[key])
    if not 0.5 <= values["duty_factor"] <= 0.8:
        raise ValueError("--gait-duty-factor must be within [0.5, 0.8]")
    if not 1.0 - values["duty_factor"] <= values["phase_offset"] <= values["duty_factor"]:
        raise ValueError("--gait-phase-offset must be within [1-duty_factor, duty_factor] to avoid a flight phase")
    if values["period_s"] == 0.0:
        if values != DISABLED_GAIT_CLOCK:
            raise ValueError("Gait duty/phase settings require --gait-period-s > 0")
        return None
    if not 0.3 <= values["period_s"] <= 2.0:
        raise ValueError("--gait-period-s must be 0 (disabled) or within [0.3, 2.0] seconds")
    return values


class WalkPhaseClock:
    """One resettable, control-rate phase per environment."""

    def __init__(self, num_envs: int, device: str | torch.device, gait_clock: dict):
        self.config = validate_gait_clock(gait_clock)
        if self.config is None:
            raise ValueError("WalkPhaseClock requires an enabled gait period")
        self.phase = torch.zeros(num_envs, device=device)

    def active(self, command: torch.Tensor) -> torch.Tensor:
        return command[:, :2].norm(dim=-1) + command[:, 2].abs() > 0.01

    def reset(self, env_ids=None) -> None:
        self.phase[slice(None) if env_ids is None else env_ids] = 0.0

    def advance(self, dt: float, command: torch.Tensor) -> None:
        self.phase[:] = torch.where(
            self.active(command), (self.phase + dt / self.config["period_s"]).remainder(1.0), 0.0,
        )

    def foot_phases(self) -> torch.Tensor:
        return torch.stack((self.phase, (self.phase + self.config["phase_offset"]).remainder(1.0)), dim=-1)

    def features(self, command: torch.Tensor) -> torch.Tensor:
        angles = 2.0 * math.pi * self.foot_phases()
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1) * self.active(command)[:, None]


def get_phase_clock(env: Any, gait_clock: dict) -> WalkPhaseClock:
    clock = getattr(env, "_walk_phase_clock", None)
    if clock is None:
        clock = env._walk_phase_clock = WalkPhaseClock(env.num_envs, env.device, gait_clock)
    elif clock.config != gait_clock:
        raise ValueError("Observation and reward gait_clock configurations must agree")
    return clock


def phase_features(env: Any, gait_clock: dict) -> torch.Tensor:
    return get_phase_clock(env, gait_clock).features(env.command_manager.get_command("twist"))


def phase_targets(phases: torch.Tensor, duty_factor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft contact targets and a 4 cm sinusoidal sole-clearance trajectory."""
    in_stance = phases < duty_factor
    stance_distance = torch.minimum(phases, duty_factor - phases)
    swing_distance = torch.minimum(phases - duty_factor, 1.0 - phases)
    signed_distance = torch.where(in_stance, stance_distance, -swing_distance)
    contact_target = (0.5 + signed_distance / (2.0 * CONTACT_TRANSITION_PHASE)).clamp(0.0, 1.0)
    swing_fraction = ((phases - duty_factor) / (1.0 - duty_factor)).clamp(0.0, 1.0)
    clearance_target = SWING_CLEARANCE_M * (math.pi * swing_fraction).sin().clamp_min(0.0)
    return contact_target, clearance_target


def phase_rewards(env: Any, gait_clock: dict, *, include_clearance: bool = True) -> dict[str, torch.Tensor]:
    """Track soft contact targets and signed swing clearance."""
    from .walk_mdp import contacts

    clock = get_phase_clock(env, gait_clock)
    command = env.command_manager.get_command("twist")
    phases = clock.foot_phases()
    target_contact, target_clearance = phase_targets(phases, clock.config["duty_factor"])
    upright = (-env.scene["robot"].data.projected_gravity_b[:, 2]).clamp(0.0, 0.7) / 0.7
    gate = clock.active(command).to(upright.dtype) * upright
    rewards = {
        "gait_contact_schedule": (contacts(env).to(upright.dtype) - target_contact).square().mean(-1) * gate,
    }
    if include_clearance:
        from .walk_clearance import sole_clearance

        clearance = sole_clearance(env)
        in_stance = phases < clock.config["duty_factor"]
        clearance = torch.where(in_stance, clearance.clamp_min(0.0), clearance)
        clearance_error = ((clearance - target_clearance) / CLEARANCE_ERROR_SCALE_M).square().clamp_max(9.0)
        rewards["gait_swing_clearance"] = clearance_error.mean(-1) * gate
    return rewards
