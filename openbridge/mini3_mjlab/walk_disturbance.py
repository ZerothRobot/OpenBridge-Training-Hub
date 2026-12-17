"""World-frame disturbances on the torso."""

from __future__ import annotations

import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import EventTermCfg


class SustainedPush:
    """Apply independent force and torque pulses to the waist."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
        self.robot = env.scene["robot"]
        self.body_ids = self.robot.find_bodies(("waist_yaw_link",), preserve_order=True)[0]
        force_ranges = cfg.params["force_ranges_n"]
        torque_ranges = cfg.params["torque_ranges_nm"]
        for ranges, keys in ((force_ranges, ("x", "y", "z")), (torque_ranges, ("roll", "pitch", "yaw"))):
            if set(ranges) != set(keys):
                raise ValueError(f"Sustained wrench requires components {keys}")
            for lo, hi in ranges.values():
                if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                    raise ValueError("Invalid sustained wrench component bounds")
        self.force_bounds = torch.tensor([force_ranges[key] for key in ("x", "y", "z")], device=env.device)
        self.torque_bounds = torch.tensor([torque_ranges[key] for key in ("roll", "pitch", "yaw")], device=env.device)
        self.duration_range_s = tuple(cfg.params["duration_range_s"])
        self.rest_range_s = tuple(cfg.params["rest_range_s"])
        self.ramp_s = cfg.params["ramp_s"]
        for name, bounds in (("duration", self.duration_range_s), ("rest", self.rest_range_s)):
            lo, hi = bounds
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
                raise ValueError(f"Invalid sustained push {name} range")
        if not math.isfinite(self.ramp_s) or not 0 < 2 * self.ramp_s <= self.duration_range_s[0]:
            raise ValueError("Sustained push ramps must fit within the shortest duration")
        self.env_ids = torch.arange(env.num_envs, device=env.device)
        self.rest_left = torch.zeros(env.num_envs, device=env.device, dtype=torch.float64)
        self.elapsed = torch.zeros_like(self.rest_left)
        self.duration = torch.zeros_like(self.rest_left)
        self.peak_force = torch.zeros(env.num_envs, len(self.body_ids), 3, device=env.device)
        self.peak_torque = torch.zeros_like(self.peak_force)
        self.applied_force = torch.zeros_like(self.peak_force)
        self.torque = torch.zeros_like(self.peak_force)
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = self.env_ids if env_ids is None else env_ids
        self.rest_left[ids] = torch.empty_like(self.rest_left[ids]).uniform_(*self.rest_range_s)
        self.elapsed[ids] = 0.0
        self.duration[ids] = 0.0
        self.peak_force[ids] = 0.0
        self.peak_torque[ids] = 0.0
        self.applied_force[ids] = 0.0
        self.torque[ids] = 0.0
        self.robot.write_external_wrench_to_sim(
            self.applied_force[ids], self.torque[ids], env_ids=ids, body_ids=self.body_ids,
        )

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                 force_ranges_n: dict[str, tuple[float, float]], torque_ranges_nm: dict[str, tuple[float, float]],
                 duration_range_s: tuple[float, float],
                 rest_range_s: tuple[float, float], ramp_s: float) -> None:
        finished = (self.duration > 0) & (self.elapsed >= self.duration - 1e-9)
        ids = torch.nonzero(finished).flatten()
        if len(ids):
            self.reset(ids)
        start = (self.duration == 0) & (self.rest_left <= 1e-9)
        ids = torch.nonzero(start).flatten()
        if len(ids):
            for target, bounds in ((self.peak_force, self.force_bounds), (self.peak_torque, self.torque_bounds)):
                target[ids] = bounds[:, 0] + torch.rand_like(target[ids]) * (bounds[:, 1] - bounds[:, 0])
            self.duration[ids] = torch.empty_like(self.duration[ids]).uniform_(*self.duration_range_s)
            self.elapsed[ids] = 0.0
        active = self.duration > 0
        envelope = torch.minimum(self.elapsed, self.duration - self.elapsed) / self.ramp_s
        envelope = envelope.clamp(0.0, 1.0).to(self.peak_force.dtype)
        self.applied_force[:] = self.peak_force * envelope[:, None, None]
        self.torque[:] = self.peak_torque * envelope[:, None, None]
        self.robot.write_external_wrench_to_sim(
            self.applied_force, self.torque, body_ids=self.body_ids,
        )
        self.elapsed[active] += env.step_dt
        self.rest_left[~active] -= env.step_dt
