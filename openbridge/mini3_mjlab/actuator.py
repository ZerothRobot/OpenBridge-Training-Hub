# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Joint PD with position command delay and torque-speed limits."""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjwarp
import torch
from mjlab.actuator import ActuatorCmd, IdealPdActuator, IdealPdActuatorCfg
from mjlab.entity import Entity

from .domain_randomization import MOTOR_DELAY_STEPS
from .motor_parameters import MOTOR_PARAMETERS


def torque_speed_clip(torque: torch.Tensor, velocity: torch.Tensor, motor_type: str) -> torch.Tensor:
    """Limit torque in N·m at the instantaneous joint speed in rad/s."""
    spec = MOTOR_PARAMETERS[motor_type]
    peak = spec.peak_torque
    no_load = spec.no_load_speed_rpm
    slope = (no_load - spec.rated_speed_rpm) / peak
    rpm = velocity * 60.0 / (2.0 * math.pi)
    lower = ((-no_load - rpm) / slope).clamp(-peak, peak)
    upper = ((no_load - rpm) / slope).clamp(-peak, peak)
    return torque.clamp(min=lower, max=upper)


class PositionTargetDelay:
    """Per-environment ring buffer filled with the first target after reset."""

    def __init__(self, num_envs: int, num_channels: int, max_delay: int, device: str) -> None:
        self.history = torch.zeros(num_envs, max_delay + 1, num_channels, device=device)
        self.time_lags = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.env_ids = torch.arange(num_envs, device=device)
        self.write_index = 0

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.initialized[ids] = False

    def set_time_lag(self, lag: int | torch.Tensor, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        values = torch.as_tensor(lag)
        if torch.any(values < 0) or torch.any(values >= self.history.shape[1]):
            raise ValueError("Target delay exceeds the configured buffer capacity")
        self.time_lags[ids] = lag

    def compute(self, value: torch.Tensor) -> torch.Tensor:
        first = ~self.initialized
        self.history[first] = value[first, None, :]
        self.initialized[:] = True
        self.history[:, self.write_index] = value
        idx = (self.write_index - self.time_lags) % self.history.shape[1]
        self.write_index = (self.write_index + 1) % self.history.shape[1]
        return self.history[self.env_ids, idx]


@dataclass(kw_only=True)
class Mini3MotorActuatorCfg(IdealPdActuatorCfg):
    motor_type: str
    stiffness_by_joint: dict[str, float] | None = None
    min_delay: int = MOTOR_DELAY_STEPS[0]
    max_delay: int = MOTOR_DELAY_STEPS[1]

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.motor_type not in MOTOR_PARAMETERS:
            raise ValueError(f"Unknown Mini3 motor: {self.motor_type}")
        if not 0 <= self.min_delay <= self.max_delay:
            raise ValueError("Invalid position delay range")
        if self.delay_max_lag:
            raise ValueError("Set min_delay and max_delay for Mini3 position commands")

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> Mini3MotorActuator:
        return Mini3MotorActuator(self, entity, target_ids, target_names)

    def joint_stiffness(self, name: str) -> float:
        return self.stiffness if self.stiffness_by_joint is None else self.stiffness_by_joint[name]


class Mini3MotorActuator(IdealPdActuator[Mini3MotorActuatorCfg]):
    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        if self.cfg.stiffness_by_joint is not None:
            gains = [self.cfg.joint_stiffness(name) for name in self.target_names]
            self.stiffness[:] = self.stiffness.new_tensor(gains)
            self.default_stiffness.copy_(self.stiffness)
        self.positions_delay_buffer = PositionTargetDelay(data.nworld, len(self.target_names), self.cfg.max_delay, device)
        self.reset()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        lags = self.positions_delay_buffer.time_lags
        lags[ids] = torch.randint(self.cfg.min_delay, self.cfg.max_delay + 1, lags[ids].shape, device=lags.device)
        self.positions_delay_buffer.reset(ids)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        target = self.positions_delay_buffer.compute(cmd.position_target)
        torque = self.stiffness * (target - cmd.pos)
        torque += self.damping * (cmd.velocity_target - cmd.vel) + cmd.effort_target
        return torch.nan_to_num(torque_speed_clip(torque, cmd.vel, self.cfg.motor_type))
