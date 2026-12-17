"""Straight-motion yaw tracking."""

from __future__ import annotations

from typing import Any

import torch


def straight_yaw_rate_l2(env: Any) -> torch.Tensor:
    """Resist unintended turning during forward, backward and lateral motion."""
    command = env.command_manager.get_command("twist")
    active = ((command[:, :2].norm(dim=-1) > 0.05)
              & (command[:, 2].abs() < 0.05))
    rate_error = env.scene["robot"].data.root_com_ang_vel_w[:, 2] - command[:, 2]
    return rate_error.clamp(-1.5, 1.5).square() * active
