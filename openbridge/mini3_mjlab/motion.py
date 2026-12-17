# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Named Mini3 motion arrays and dance tracking commands."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch

from mjlab.managers import CommandTerm
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform, yaw_quat

from .ankle_limits import limit_reset_state
from .control import ISAAC_JOINT_NAMES
from .robot import MJCF_PATH, ROBOT_MODEL

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ISAAC_BODY_NAMES = ("base_link",) + tuple(
    name.replace("_joint", "_link") for name in ISAAC_JOINT_NAMES
)
TRACKING_BODY_NAMES = (
    "base_link",
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
    "left_knee_pitch_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
    "right_knee_pitch_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "waist_yaw_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link",
    "left_shoulder_yaw_link", "left_elbow_pitch_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link",
    "right_shoulder_yaw_link", "right_elbow_pitch_link",
)


def default_motion_file() -> Path:
    """Locate the default clip in the configured motion directory."""
    repo = Path(__file__).resolve().parents[2]
    return Path(os.environ.get("MINI3_MOTION_DIR", repo / "data" / "motions")) / "mengguwu_v2.npz"


def load_motion_arrays(
    motion_file: str | Path,
    joint_names: Sequence[str],
    body_names: Sequence[str],
    expected_fps: float = 50.0,
) -> dict[str, np.ndarray]:
    """Validate a named NPZ and remap its joint and body axes."""
    path = Path(motion_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Dance motion not found: {path}. Pass --motion-file pointing to a "
            "50 Hz Mini3 motion file, e.g. mengguwu_v2.npz."
        )
    fields = {
        "joint_pos": (21,), "joint_vel": (21,),
        "body_pos_w": (3,), "body_quat_w": (4,),
        "body_lin_vel_w": (3,), "body_ang_vel_w": (3,),
    }
    with np.load(path, allow_pickle=False) as data:
        missing = {"fps", "robot_model", "joint_names", "body_names", *fields}.difference(data.files)
        if missing:
            raise ValueError(f"{path}: missing motion arrays: {sorted(missing)}")
        if data["robot_model"].size != 1 or data["robot_model"].item() != ROBOT_MODEL:
            raise ValueError(f"{path}: expected robot_model={ROBOT_MODEL!r}")
        fps_array = np.asarray(data["fps"])
        if fps_array.size != 1:
            raise ValueError(f"{path}: fps must contain one scalar")
        fps = float(fps_array.reshape(-1)[0])
        if not np.isfinite(fps) or not np.isclose(fps, expected_fps, atol=1e-6, rtol=0):
            raise ValueError(f"{path}: expected {expected_fps:g} Hz motion, found {fps:g} Hz")
        names = {}
        for key in ("joint_names", "body_names"):
            labels = data[key]
            if labels.ndim != 1 or labels.dtype.kind != "U":
                raise ValueError(f"{path}: {key} must be a vector of strings")
            value = tuple(labels.tolist())
            if len(set(value)) != len(value):
                raise ValueError(f"{path}: {key} contains duplicate names")
            names[key] = value
        joint_order = _name_indices(path, "joint", names["joint_names"], joint_names)
        body_order = _name_indices(path, "body", names["body_names"], body_names)
        output = {}
        frame_count = None
        for key, shape in fields.items():
            value = np.asarray(data[key], dtype=np.float32)
            expected = (len(names["joint_names"]),) if key.startswith("joint_") else (len(names["body_names"]), *shape)
            if value.ndim != len(expected) + 1 or value.shape[1:] != expected:
                raise ValueError(f"{path}: {key} must have shape (frames, {expected}), found {value.shape}")
            if frame_count is None:
                frame_count = value.shape[0]
                if frame_count < 2:
                    raise ValueError(f"{path}: motion requires at least two frames")
            if value.shape[0] != frame_count or not np.isfinite(value).all():
                raise ValueError(f"{path}: {key} has inconsistent frames or nonfinite values")
            order = joint_order if key.startswith("joint_") else body_order
            output[key] = np.ascontiguousarray(value[:, order])
        norms = np.linalg.norm(output["body_quat_w"], axis=-1)
        if not np.allclose(norms, 1.0, atol=1e-3, rtol=0):
            raise ValueError(f"{path}: body_quat_w must contain normalized wxyz quaternions")
    output["fps"] = np.asarray(fps, dtype=np.float32)
    return output


def _name_indices(path: Path, kind: str, source: Sequence[str], target: Sequence[str]) -> list[int]:
    missing = set(target).difference(source)
    if missing:
        raise ValueError(f"{path}: missing {kind} names: {sorted(missing)}")
    return [source.index(name) for name in target]


class Mini3MotionLoader:
    """Read current-model references verbatim, remapping only named array axes."""

    def __init__(
        self, path: str | Path, joint_names: Sequence[str], body_names: Sequence[str],
        device: str | torch.device, step_dt: float = 0.02,
    ) -> None:
        path = Path(path).expanduser().resolve()
        data = load_motion_arrays(path, joint_names, body_names, expected_fps=1.0 / step_dt)
        self.reference_metadata = {
            "robot_model": ROBOT_MODEL,
            "model_sha256": hashlib.sha256(MJCF_PATH.read_bytes()).hexdigest(),
            "motion_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for key, value in data.items():
            if key != "fps":
                setattr(self, key, torch.as_tensor(value, device=device))
        self.fps = float(data["fps"])
        self.time_step_total = self.joint_pos.shape[0]


class Mini3MotionCommand(MotionCommand):
    """Motion tracking with mixed starts and center-of-mass velocities."""
    cfg: Mini3MotionCommandCfg

    def __init__(self, cfg: Mini3MotionCommandCfg, env: ManagerBasedRlEnv):
        # Bind the named motion axes to the simulator.
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
            device=self.device, dtype=torch.long,
        )
        self.policy_joint_indexes = torch.tensor(
            self.robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0],
            device=self.device, dtype=torch.long,
        )
        self.motion = Mini3MotionLoader(
            cfg.motion_file, self.robot.joint_names, cfg.body_names,
            self.device, env.step_dt,
        )
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[..., 0] = 1.0
        self.bin_count = int(self.motion.time_step_total // (1 / env.step_dt)) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, device=self.device)
        self._current_bin_failed = torch.zeros_like(self.bin_failed_count)
        self.kernel = torch.tensor(
            [cfg.adaptive_lambda ** i for i in range(cfg.adaptive_kernel_size)], device=self.device,
        )
        self.kernel /= self.kernel.sum()
        for name in (
            "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
            "error_body_pos", "error_body_rot", "error_joint_pos", "error_joint_vel",
            "sampling_entropy", "sampling_top1_prob", "sampling_top1_bin",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    @property
    def command(self) -> torch.Tensor:
        ids = self.policy_joint_indexes
        return torch.cat((self.joint_pos[:, ids], self.joint_vel[:, ids]), dim=1)

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_com_lin_vel_w[:, self.body_indexes]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_com_lin_vel_w[:, self.robot_anchor_body_index]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if not env_ids.numel():
            return
        # A sampled pose starts a new contact history.
        for name in ("dance_feet_contact", "dance_head_contact", "self_collisions"):
            if name in getattr(self._env.scene, "sensors", {}):
                self._env.scene[name].reset(env_ids)
        if self.cfg.sampling_mode == "start":
            self.time_steps[env_ids] = 0
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        else:
            self._adaptive_sampling(env_ids)

        # Standing starts follow frame zero.
        default_mask = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        if self.cfg.reset_to_default_ratio > 0.0:
            default_mask = torch.rand(len(env_ids), device=self.device) < self.cfg.reset_to_default_ratio
        default_ids = env_ids[default_mask]
        self.time_steps[default_ids] = 0

        root_pos = self.body_pos_w[env_ids, 0].clone()
        root_ori = self.body_quat_w[env_ids, 0].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()
        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids].clone()
        if default_ids.numel():
            default_root = self.robot.data.default_root_state[default_ids]
            root_pos[default_mask] = default_root[:, :3] + self._env.scene.env_origins[default_ids]
            root_pos[default_mask, :2] = self.anchor_pos_w[default_ids, :2]
            root_ori[default_mask] = yaw_quat(self.anchor_quat_w[default_ids])
            root_lin_vel[default_mask] = default_root[:, 7:10]
            root_ang_vel[default_mask] = default_root[:, 10:13]
            joint_pos[default_mask] = self.robot.data.default_joint_pos[default_ids]
            joint_vel[default_mask] = self.robot.data.default_joint_vel[default_ids]

        # Both start modes receive the same perturbations.
        axes = ("x", "y", "z", "roll", "pitch", "yaw")
        ranges = torch.tensor([self.cfg.pose_range.get(key, (0.0, 0.0)) for key in axes], device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos += noise[:, :3]
        root_ori = quat_mul(quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5]), root_ori)
        ranges = torch.tensor([self.cfg.velocity_range.get(key, (0.0, 0.0)) for key in axes], device=self.device)
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_lin_vel += noise[:, :3]
        root_ang_vel += noise[:, 3:]
        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, device=self.device)
        self._write_reference_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel,
        )

    def compute(self, dt: float) -> None:
        # A reset refreshes the pose at the current frame.
        if dt == 0.0:
            self.update_relative_body_poses()
            self._update_metrics()
            return
        super().compute(dt)

    def _update_command(self) -> None:
        self.time_steps += 1
        ended = torch.where(self.time_steps >= self.motion.time_step_total)[0]
        if ended.numel():
            self._resample_command(ended)
            # Refresh link poses before alignment.
            self._env.sim.forward()
        self.update_relative_body_poses()
        if self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (
                self.cfg.adaptive_alpha * self._current_bin_failed
                + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count
            )
            self._current_bin_failed.zero_()

    def _write_reference_state_to_sim(
        self, env_ids: torch.Tensor, root_pos: torch.Tensor, root_ori: torch.Tensor,
        root_lin_vel: torch.Tensor, root_ang_vel: torch.Tensor,
        joint_pos: torch.Tensor, joint_vel: torch.Tensor,
    ) -> None:
        root_pos = root_pos.clone()
        root_pos[:, 2] += self.cfg.reset_root_height_offset
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos, joint_vel = limit_reset_state(self.robot.joint_names, joint_pos, joint_vel, limits)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self.robot.write_root_link_pose_to_sim(torch.cat((root_pos, root_ori), dim=-1), env_ids=env_ids)
        self.robot.write_root_com_velocity_to_sim(
            torch.cat((root_lin_vel, root_ang_vel), dim=-1), env_ids=env_ids,
        )


@dataclass(kw_only=True)
class Mini3MotionCommandCfg(MotionCommandCfg):
    reset_root_height_offset: float = 0.02
    reset_to_default_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.reset_to_default_ratio) or not 0.0 <= self.reset_to_default_ratio <= 1.0:
            raise ValueError("reset_to_default_ratio must be finite and in [0, 1]")

    def build(self, env: ManagerBasedRlEnv) -> Mini3MotionCommand:
        return Mini3MotionCommand(self, env)
