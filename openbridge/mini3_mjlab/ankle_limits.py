"""Mini3 pitch and roll limits, in joint coordinates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from ._ankle_radii import LEFT_HARD_RADII, LEFT_SOFT_RADII
from .control import ISAAC_JOINT_NAMES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg

    from .common import Mini3Env

FAILURE_MARGIN_RAD = 0.05
ANKLE_NAMES = tuple(
    (f"{side}_ankle_pitch_joint", f"{side}_ankle_roll_joint") for side in ("left", "right")
)
NON_ANKLE_JOINT_NAMES = tuple(name for name in ISAAC_JOINT_NAMES if "_ankle_" not in name)


@lru_cache(maxsize=16)
def ankle_indices(names: tuple[str, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor([[names.index(name) for name in pair] for pair in ANKLE_NAMES], device=device)


@lru_cache(maxsize=16)
def _boundary(device: torch.device, dtype: torch.dtype, soft: bool) -> tuple[torch.Tensor, ...]:
    radii = torch.tensor(LEFT_SOFT_RADII if soft else LEFT_HARD_RADII, dtype=torch.float64)
    theta = torch.arange(len(radii), dtype=torch.float64) * (math.tau / len(radii)) - math.pi
    vertices = radii[:, None] * torch.stack((theta.cos(), theta.sin()), dim=-1)
    edges = vertices.roll(-1, dims=0) - vertices
    normals = torch.stack((edges[:, 1], -edges[:, 0]), dim=-1)
    offsets = (vertices * normals).sum(-1)
    mirror = torch.tensor([[1, 1], [1, -1]], device=device, dtype=dtype)
    return normals.float().to(device, dtype), offsets.float().to(device, dtype), mirror


def project_ankles(pairs: torch.Tensor, *, soft: bool = False) -> torch.Tensor:
    """Project (..., left/right, pitch/roll) radially, preserving feasible pairs."""
    normals, offsets, mirror = _boundary(pairs.device, pairs.dtype, soft)
    finite = torch.isfinite(pairs).all(dim=-1, keepdim=True)
    points = torch.where(finite, pairs, 0.0) * mirror
    angle = torch.atan2(points[..., 1], points[..., 0])
    sector = ((angle + math.pi) * (len(offsets) / math.tau)).floor().long().remainder(len(offsets))
    denominator = (points * normals[sector]).sum(-1)
    scale = (offsets[sector] / denominator.clamp_min(1e-12)).clamp_max(1.0)
    return points * scale.unsqueeze(-1) * mirror


def project_targets_(target: torch.Tensor) -> torch.Tensor:
    """Limit policy-order targets in place and return the total correction per robot."""
    ids = ankle_indices(ISAAC_JOINT_NAMES, target.device)
    requested = target[..., ids]
    projected = project_ankles(requested)
    target[..., ids] = projected
    return torch.nan_to_num((requested - projected).norm(dim=-1), nan=1.0, posinf=1.0).sum(-1)


def limit_reset_state(
    names: Sequence[str], position: torch.Tensor, velocity: torch.Tensor, limits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply soft limits to a reset pose and stop only the corrected ankles."""
    limited = position.clamp(limits[..., 0], limits[..., 1])
    ids = ankle_indices(tuple(names), position.device)
    pairs = position[..., ids]
    projected = project_ankles(pairs, soft=True)
    speed = velocity[..., ids]
    changed = (projected - pairs).abs().amax(-1) > 1e-7
    changed |= ~torch.isfinite(pairs).all(-1) | ~torch.isfinite(speed).all(-1)
    limited[..., ids] = projected
    velocity = velocity.clone()
    velocity[..., ids] = torch.where(changed.unsqueeze(-1), 0.0, speed)
    return limited, velocity


def ankle_limit_exceeded(samples: torch.Tensor) -> torch.Tensor:
    """Check every physics sample in one control interval, keeping batch dimensions."""
    distance = (samples - project_ankles(samples)).norm(dim=-1)
    return (~torch.isfinite(distance) | (distance > FAILURE_MARGIN_RAD)).any(dim=(0, -1))


def ankle_workspace_failure(env: Mini3Env) -> torch.Tensor:
    return ankle_limit_exceeded(env.ankle_positions)


def ankle_workspace_limits(env: Mini3Env) -> torch.Tensor:
    pairs = env.ankle_positions[-1]
    excess = (pairs - project_ankles(pairs, soft=True)).norm(dim=-1)
    return torch.nan_to_num(excess, nan=1.0, posinf=1.0).sum(-1)


def ankle_target_limits(env: Mini3Env) -> torch.Tensor:
    return env.action_manager.get_term("joint_pos").ankle_target_violation


def configure_ankle_limits(cfg: ManagerBasedRlEnvCfg, weight: float) -> None:
    from mjlab.managers import RewardTermCfg, TerminationTermCfg

    cfg.rewards["ankle_workspace_limits"] = RewardTermCfg(func=ankle_workspace_limits, weight=weight)
    cfg.rewards["ankle_target_limits"] = RewardTermCfg(func=ankle_target_limits, weight=weight)
    cfg.terminations["ankle_workspace_limit"] = TerminationTermCfg(func=ankle_workspace_failure)
