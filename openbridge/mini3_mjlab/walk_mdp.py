"""Walking observations, actions and rewards adapted from RoboLab (BSD-3-Clause).

Copyright (c) 2022-2025 The Isaac Lab Project Developers.
Copyright (c) 2025-2026 The RoboLab Project Developers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.sensor import ContactSensor, ContactSensorCfg, GridPatternCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .ankle_limits import ankle_indices, project_targets_
from .control import ISAAC_JOINT_NAMES
from .walk_posture import stand_knee_flexion_cost
from .domain_randomization import JOINT_VEL_OBS_SCALE, OBSERVATION_NOISE
from .walk_calibration import TOTAL_FOOT_FORCE_THRESHOLD_N, WIDTH_UPPER_ERROR_SCALE_M


FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
KNEE_SLOTS = tuple(ISAAC_JOINT_NAMES.index(f"{side}_knee_pitch_joint") for side in ("left", "right"))
ACTOR_FRAME_SIZE = 72
CRITIC_FRAME_SIZE = 129
HISTORY_LENGTH = 10
TRAINING_JOINT_VEL_OBS_SCALE = JOINT_VEL_OBS_SCALE


class WalkVelocityCommand(UniformVelocityCommand):
    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1] / self._env.step_dt
        self.metrics["error_vel_xy"] += (self.vel_command_b[:, :2] - self.robot.data.root_com_lin_vel_b[:, :2]).norm(dim=-1) / steps
        self.metrics["error_vel_yaw"] += (self.vel_command_b[:, 2] - self.robot.data.root_com_ang_vel_b[:, 2]).abs() / steps

    def _resample_command(self, env_ids):
        # Sample mixed commands before assigning dedicated directions.
        sample = torch.empty(len(env_ids), device=self.device)
        for index, bounds in enumerate((self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)):
            self.vel_command_b[env_ids, index] = sample.uniform_(*bounds)
        self.is_standing_env[env_ids] = sample.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
        if (self.cfg.rel_forward_envs > 0.0 or self.cfg.rel_lateral_envs > 0.0
                or self.cfg.rel_backward_envs > 0.0):
            # Exclusive modes, each fraction conditional on non-standing.
            mode = sample.uniform_(0.0, 1.0)
            moving = ~self.is_standing_env[env_ids]
            forward = moving & (mode < self.cfg.rel_forward_envs)
            lateral_end = self.cfg.rel_forward_envs + self.cfg.rel_lateral_envs
            lateral = (moving & (mode >= self.cfg.rel_forward_envs)
                       & (mode < lateral_end))
            backward = (moving & (mode >= lateral_end)
                        & (mode < lateral_end + self.cfg.rel_backward_envs))
        if self.cfg.rel_forward_envs > 0.0:
            forward_ids = env_ids[forward]
            lower, upper = self.cfg.forward_speed_range
            split = self.cfg.forward_speed_split
            high = torch.rand(len(forward_ids), device=self.device) < 0.5
            unit = torch.rand(len(forward_ids), device=self.device)
            self.vel_command_b[forward_ids, 0] = torch.where(
                high, split + unit * (upper - split), lower + unit * (split - lower),
            )
            self.vel_command_b[forward_ids, 1:] = 0.0
        if self.cfg.rel_lateral_envs > 0.0:
            lateral_ids = env_ids[lateral]
            magnitudes = torch.empty(len(lateral_ids), device=self.device).uniform_(
                *self.cfg.lateral_speed_range
            )
            signs = torch.empty_like(magnitudes).uniform_(0.0, 1.0) < 0.5
            self.vel_command_b[lateral_ids, 0] = 0.0
            self.vel_command_b[lateral_ids, 1] = torch.where(signs, magnitudes, -magnitudes)
            self.vel_command_b[lateral_ids, 2] = 0.0
        if self.cfg.rel_backward_envs > 0.0:
            backward_ids = env_ids[backward]
            self.vel_command_b[backward_ids, 0] = torch.empty(
                len(backward_ids), device=self.device,
            ).uniform_(*self.cfg.backward_speed_range)
            self.vel_command_b[backward_ids, 1:] = 0.0


@dataclass(kw_only=True)
class WalkVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_lateral_envs: float = 0.0
    """Fraction of non-standing commands replaced by pure lateral motion."""
    rel_backward_envs: float = 0.0
    """Fraction of non-standing commands replaced by straight backward motion."""
    lateral_speed_range: tuple[float, float] = (0.15, 0.35)
    backward_speed_range: tuple[float, float] = (-0.5, -0.1)
    forward_speed_range: tuple[float, float] = (0.1, 0.8)
    forward_speed_split: float = 0.5
    """Half of dedicated forward draws come from each side of this speed."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_command_sampling()

    def validate_command_sampling(self) -> None:
        if not math.isfinite(self.rel_lateral_envs) or not 0.0 <= self.rel_lateral_envs <= 1.0:
            raise ValueError("--lateral-command-fraction must be finite and within [0, 1]")
        if not math.isfinite(self.rel_forward_envs) or not 0.0 <= self.rel_forward_envs <= 1.0:
            raise ValueError("--forward-command-fraction must be finite and within [0, 1]")
        if not math.isfinite(self.rel_backward_envs) or not 0.0 <= self.rel_backward_envs <= 1.0:
            raise ValueError("--backward-command-fraction must be finite and within [0, 1]")
        if self.rel_forward_envs + self.rel_lateral_envs + self.rel_backward_envs > 1.0:
            raise ValueError("Forward, lateral and backward command fractions must sum to <= 1")
        lower, upper = self.forward_speed_range
        if (not all(math.isfinite(value) for value in (lower, upper, self.forward_speed_split))
                or not 0.0 < lower < self.forward_speed_split < upper):
            raise ValueError("forward_speed_range must be positive and contain forward_speed_split")
        if self.rel_forward_envs > 0.0 and (
            self.ranges.lin_vel_x[0] > lower or self.ranges.lin_vel_x[1] < upper
        ):
            raise ValueError("forward_speed_range must fit within the forward command range")
        lower, upper = self.lateral_speed_range
        if not all(math.isfinite(value) for value in (lower, upper)) or not 0.0 < lower <= upper:
            raise ValueError("lateral_speed_range must contain finite positive ordered speeds")
        if self.rel_lateral_envs > 0.0 and (
            self.ranges.lin_vel_y[0] > -upper or self.ranges.lin_vel_y[1] < upper
        ):
            raise ValueError("lateral_speed_range must fit both signs within the lateral command range")
        lower, upper = self.backward_speed_range
        if not all(math.isfinite(value) for value in (lower, upper)) or not lower <= upper < 0.0:
            raise ValueError("backward_speed_range must contain finite negative ordered speeds")
        if self.rel_backward_envs > 0.0 and (
            self.ranges.lin_vel_x[0] > lower or self.ranges.lin_vel_x[1] < upper
        ):
            raise ValueError("backward_speed_range must fit within the forward/backward command range")

    def build(self, env):
        # Playback may mutate ranges after dataclass construction.
        self.validate_command_sampling()
        return WalkVelocityCommand(self, env)


@dataclass
class ForceContactSensorCfg(ContactSensorCfg):
    """Measure air time with a 1 N force threshold."""

    def build(self):
        return ForceContactSensor(self)


class ForceContactSensor(ContactSensor):
    def _update_air_time_tracking(self):
        state = self._air_time_state
        elapsed = (self._data.time - state.last_time).unsqueeze(-1)
        touching = self._extract_sensor_data().force.norm(dim=-1) > 1.0
        landed = (state.current_air_time > 0) & touching
        detached = (state.current_contact_time > 0) & ~touching
        state.last_air_time[:] = torch.where(landed, state.current_air_time + elapsed, state.last_air_time)
        state.last_contact_time[:] = torch.where(detached, state.current_contact_time + elapsed, state.last_contact_time)
        state.current_air_time[:] = torch.where(touching, 0.0, state.current_air_time + elapsed)
        state.current_contact_time[:] = torch.where(touching, state.current_contact_time + elapsed, 0.0)
        state.last_time[:] = self._data.time


@dataclass(kw_only=True)
class Mini3JointActionCfg(ActionTermCfg):
    scale: float = 0.25
    clip_raw: float | None = 100.0

    def build(self, env):
        return Mini3JointAction(self, env)


class Mini3JointAction(ActionTerm):
    """Position targets in policy joint order."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joint_ids = self._entity.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0]
        self.history = torch.zeros(self.num_envs, 3, self.action_dim, device=self.device)
        self.initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.target = self._entity.data.default_joint_pos[:, self.joint_ids].clone()
        self.ankle_target_violation = self.target.new_zeros(self.num_envs)

    @property
    def action_dim(self) -> int:
        return len(ISAAC_JOINT_NAMES)

    @property
    def raw_action(self) -> torch.Tensor:
        return self.history[:, -1]

    def process_actions(self, actions: torch.Tensor) -> None:
        self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = actions
        # Prime the history with the first sample.
        self.history[~self.initialized] = actions[~self.initialized, None]
        self.initialized.fill_(True)
        control = actions
        if self.cfg.clip_raw is not None:
            control = actions.clamp(-self.cfg.clip_raw, self.cfg.clip_raw)
        self.target.copy_(control * self.cfg.scale + self._entity.data.default_joint_pos[:, self.joint_ids])
        self.ankle_target_violation.copy_(project_targets_(self.target))

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self.target, joint_ids=self.joint_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        env_ids = slice(None) if env_ids is None else env_ids
        self.history[env_ids] = 0.0
        self.initialized[env_ids] = False
        self.target[env_ids] = self._entity.data.default_joint_pos[env_ids][:, self.joint_ids]
        self.ankle_target_violation[env_ids] = 0.0


@dataclass
class FootGridPatternCfg(GridPatternCfg):
    """RoboLab's yaw-aligned 13 x 5 grid, cast from 20 m above each foot."""

    size: tuple[float, float] = (0.12, 0.04)
    resolution: float = 0.01

    def generate_rays(self, mj_model, device):
        starts, directions = super().generate_rays(mj_model, device)
        starts += torch.tensor((0.025, 0.0, 20.0), device=device)
        return starts, directions


def _ids(env):
    if not hasattr(env, "_walk_ids"):
        robot = env.scene["robot"]
        env._walk_ids = {
            "joints": robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0],
            "feet": robot.find_bodies(FEET, preserve_order=True)[0],
            "knees": robot.find_bodies(("left_knee_pitch_link", "right_knee_pitch_link"), preserve_order=True)[0],
        }
    return env._walk_ids


def contacts(env, sensor_name="feet_contact"):
    """Detect force exceeding 1 N in the three newest samples."""
    data = env.scene[sensor_name].data
    return data.force_history[:, :, :3].norm(dim=-1).amax(dim=-1) > 1.0


def foot_height(env, ankle_height=0.04):
    sensor = env.scene["foot_height_scan"]
    data = sensor.data
    hit_z = data.hit_pos_w[..., 2].reshape(env.num_envs, 2, -1)
    # Missing rays yield zero height.
    misses = data.distances.reshape(env.num_envs, 2, -1) < 0
    hit_z = torch.where(misses, torch.inf, hit_z)
    heights = data.frame_pos_w[..., 2] - hit_z.mean(dim=-1)
    return torch.nan_to_num((heights - ankle_height).clamp(0.0, 1.0), nan=1.0, posinf=1.0, neginf=0.0)


def actor_frame(env, noisy=True, delayed=True,
                joint_vel_obs_scale: float = JOINT_VEL_OBS_SCALE, gait_clock: dict | None = None):
    data = env.scene["robot"].data
    joint_ids = _ids(env)["joints"]
    imu = env.delayed_imu() if delayed else torch.cat(
        (data.root_com_ang_vel_b, data.projected_gravity_b), dim=-1
    )
    obs = torch.cat((
        imu,
        env.command_manager.get_command("twist"),
        data.joint_pos[:, joint_ids] - data.default_joint_pos[:, joint_ids],
        (data.joint_vel[:, joint_ids] - data.default_joint_vel[:, joint_ids]) * joint_vel_obs_scale,
        env.action_manager.get_term("joint_pos").raw_action,
    ), dim=-1)
    if noisy:
        noise_scale = obs.new_tensor(
            [OBSERVATION_NOISE["base_ang_vel"]] * 3 + [OBSERVATION_NOISE["projected_gravity"]] * 3
            + [0.0] * 3 + [OBSERVATION_NOISE["joint_pos"]] * 21
            + [OBSERVATION_NOISE["joint_vel"] * joint_vel_obs_scale] * 21 + [0.0] * 21
        )
        obs = obs + (2.0 * torch.rand_like(obs) - 1.0) * noise_scale
    if gait_clock is not None:
        from .walk_phase import phase_features
        obs = torch.cat((obs, phase_features(env, gait_clock)), dim=-1)
    return obs


def joint_acceleration(env):
    acceleration = getattr(env, "joint_acc_physics", None)
    return env.scene["robot"].data.joint_acc if acceleration is None else acceleration


def critic_frame(env, joint_vel_obs_scale: float = JOINT_VEL_OBS_SCALE, gait_clock: dict | None = None):
    data = env.scene["robot"].data
    joint_ids = _ids(env)["joints"]
    feet = env.scene["feet_contact"].data
    obs = torch.cat((
        actor_frame(env, noisy=False, delayed=False, joint_vel_obs_scale=joint_vel_obs_scale),
        data.root_com_lin_vel_b,
        contacts(env).float(),
        feet.force.flatten(1),
        feet.current_air_time,
        foot_height(env),
        joint_acceleration(env)[:, joint_ids],
        data.qfrc_actuator[:, joint_ids],
    ), dim=-1)
    if gait_clock is not None:
        from .walk_phase import phase_features
        obs = torch.cat((obs, phase_features(env, gait_clock)), dim=-1)
    return obs


def illegal_contact(env):
    return contacts(env, "termination_contact").any(dim=-1)


def lateral_distance_reward(
    positions: torch.Tensor, root_pos: torch.Tensor, root_quat: torch.Tensor,
    lower: float, upper: float, upper_relaxation: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reward signed foot or knee width with a quadratic excess cost."""
    # Use yaw alone so roll and swing height cannot change the measured width.
    positions_b = quat_apply_inverse(yaw_quat(root_quat)[:, None].expand(-1, 2, -1), positions - root_pos[:, None])
    distance = positions_b[:, 0, 1] - positions_b[:, 1, 1]
    under = (distance - lower).clamp(-0.5, 0.0)
    over = (distance - upper).clamp_min(0.0)
    upper_scale = 1.0 if upper_relaxation is None else 1.0 - upper_relaxation
    upper_cost = (1.0 - torch.exp(-over.clamp_max(0.5) * 100.0)) / 2.0
    upper_cost = upper_cost + (over / WIDTH_UPPER_ERROR_SCALE_M).square()
    return (torch.exp(-under.abs() * 100.0) + 1.0) / 2.0 - upper_scale * upper_cost


def target_relative_gravity(gravity: torch.Tensor, forward_pitch_deg: float = 0.0) -> torch.Tensor:
    """Remove the desired forward lean from body-frame projected gravity."""
    if forward_pitch_deg == 0.0:
        return gravity
    angle = math.radians(forward_pitch_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    return torch.stack((
        cosine * gravity[:, 0] + sine * gravity[:, 2],
        gravity[:, 1],
        -sine * gravity[:, 0] + cosine * gravity[:, 2],
    ), dim=-1)


def _compute_rewards(env, shoulder_forward_offset: float = 0.0, forward_pitch_deg: float = 0.0):
    data = env.scene["robot"].data
    ids = _ids(env)
    joints, feet_ids = ids["joints"], ids["feet"]
    q = data.joint_pos[:, joints]
    q0 = data.default_joint_pos[:, joints]
    qvel = data.joint_vel[:, joints]
    qacc = joint_acceleration(env)[:, joints]
    torque = data.qfrc_actuator[:, joints]
    delta = q - q0
    grav = data.projected_gravity_b
    target_grav = target_relative_gravity(grav, forward_pitch_deg)
    upright = (-grav[:, 2]).clamp(0.0, 0.7) / 0.7
    cmd = env.command_manager.get_command("twist")
    cmd_speed = cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs()
    moving = cmd_speed > 0.01
    standing = cmd_speed < 0.01
    step_gate = moving.to(upright.dtype) * upright
    # Negative shoulder pitch moves the arms forward.
    shoulder_center = -shoulder_forward_offset * moving[:, None].to(q.dtype)
    shoulder_delta = delta[:, [5, 6]] - shoulder_center
    foot_data = env.scene["feet_contact"].data
    in_contact = contacts(env)
    single_stance = in_contact.sum(dim=-1) == 1
    velocity_yaw = quat_apply_inverse(yaw_quat(data.root_link_quat_w), data.root_com_lin_vel_w)
    action_history = env.action_manager.get_term("joint_pos").history
    mode_time = torch.where(in_contact, foot_data.current_contact_time, foot_data.current_air_time)
    air_reward = torch.where(single_stance[:, None], mode_time, 0.0).amin(dim=-1).clamp(0.0, 0.3)
    first_contact = env.scene["feet_contact"].compute_first_contact(env.step_dt)
    limits = data.soft_joint_pos_limits[:, joints]
    limits_violation = (limits[..., 0] - q).clamp_min(0.0) + (q - limits[..., 1]).clamp_min(0.0)
    limits_violation[:, ankle_indices(ISAAC_JOINT_NAMES, q.device)] = 0.0
    foot_gravity = quat_apply_inverse(
        data.body_link_quat_w[:, feet_ids],
        grav.new_tensor((0.0, 0.0, -1.0)).expand(env.num_envs, 2, 3),
    )
    return {
        "track_lin_vel_xy_exp": torch.exp(-(cmd[:, :2] - velocity_yaw[:, :2]).square().sum(-1)) * upright,
        "track_ang_vel_z_exp": torch.exp(-(cmd[:, 2] - data.root_com_ang_vel_w[:, 2]).square()) * upright,
        "track_lin_vel_y_exp": torch.exp(
            -(cmd[:, 1] - velocity_yaw[:, 1]).square() / 0.25 ** 2
        ) * upright * (cmd[:, 1].abs() > 0.05),
        "track_lin_vel_x_exp": torch.exp(
            -(cmd[:, 0] - velocity_yaw[:, 0]).square() / 0.25 ** 2
        ) * upright * (cmd[:, 0].abs() > 0.05),
        "base_pitch_l2": target_grav[:, 0].square(),
        "lin_vel_z_l2": data.root_com_lin_vel_b[:, 2].square() * upright,
        "ang_vel_xy_l2": data.root_com_ang_vel_b[:, :2].square().sum(-1) * upright,
        "energy": (torque * qvel).abs().sum(-1),
        "joint_torques_l2": torque.square().sum(-1),
        "joint_vel_l2": qvel.square().sum(-1),
        "dof_acc_l2": qacc.square().sum(-1),
        "action_rate_l2": (action_history[:, -1] - action_history[:, -2]).square().sum(-1),
        "action_smoothness_l2": (action_history[:, -3] - 2 * action_history[:, -2] + action_history[:, -1]).square().sum(-1),
        "undesired_contacts": contacts(env, "undesired_contact").sum(-1),
        "flat_orientation_l2": target_grav[:, :2].square().sum(-1),
        "termination_penalty": env.termination_manager.terminated.float(),
        "feet_air_time": air_reward * step_gate,
        "feet_slide": (data.body_com_lin_vel_w[:, feet_ids, :2].norm(dim=-1) * in_contact).sum(-1),
        "feet_force": (foot_data.force.norm(dim=-1).sum(-1) - TOTAL_FOOT_FORCE_THRESHOLD_N).clamp(0.0, TOTAL_FOOT_FORCE_THRESHOLD_N),
        "feet_stumble": (foot_data.force[..., :2].norm(dim=-1) > 3 * foot_data.force[..., 2].abs()).any(-1),
        "feet_orientation_l2": foot_gravity[..., :2].square().sum((-1, -2)),
        "joint_deviation_ankle_roll": delta[:, [19, 20]].abs().sum(-1),
        "dof_pos_limits": limits_violation.sum(-1),
        "joint_deviation_hip": delta[:, [3, 4, 7, 8]].abs().sum(-1),
        "joint_deviation_torso": delta[:, [2, 9, 10, 13, 14, 17, 18]].abs().sum(-1),
        "joint_deviation_arms": shoulder_delta.abs().sum(-1),
        "shoulder_pitch_envelope_asymmetry": shoulder_delta.square().sum(-1),
        "joint_deviation_legs": delta[:, [0, 1, 11, 12, 15, 16]].abs().sum(-1),
        "stand_knee_flexion": stand_knee_flexion_cost(q[:, KNEE_SLOTS], cmd, upright),
        "feet_contact_without_cmd": (in_contact.sum(-1) == 2).float() * standing * upright,
        "upward": -target_grav[:, 2],
        "feet_air_time_diff": (
            (foot_data.last_air_time[:, 0] - foot_data.last_air_time[:, 1]).square()
            * first_contact.any(-1) * step_gate
        ),
    }


def walk_reward(env, term: str, shoulder_forward_offset: float = 0.0,
                forward_pitch_deg: float = 0.0, gait_clock: dict | None = None,
                shoulder_follow_gain: float | None = None) -> torch.Tensor:
    """Compute and cache reward terms for one control step."""
    from .walk_arms import ARM_REWARD_NAMES, SHOULDER_FOLLOW_GAIN, arm_rewards

    if term in ARM_REWARD_NAMES:
        gain = SHOULDER_FOLLOW_GAIN if shoulder_follow_gain is None else shoulder_follow_gain
        arm_key = (env.common_step_counter, shoulder_forward_offset, gain)
        if getattr(env, "_walk_arm_reward_step", None) != arm_key:
            env._walk_arm_reward_values = arm_rewards(env, shoulder_forward_offset, gain)
            env._walk_arm_reward_step = arm_key
        return env._walk_arm_reward_values[term]
    if term == "straight_yaw_rate_l2":
        from .walk_tracking import straight_yaw_rate_l2
        return straight_yaw_rate_l2(env)
    if term == "lateral_yaw_rate_l2":
        from .walk_lateral_tracking import lateral_yaw_rate_l2
        return lateral_yaw_rate_l2(env)
    if term == "lateral_feet_separation_l2":
        from .walk_separation import lateral_feet_separation_l2
        return lateral_feet_separation_l2(env)
    if term in ("feet_distance", "knee_distance"):
        from .walk_separation import lateral_width_reward
        return lateral_width_reward(env, term)
    if term == "backward_torso_offset_l2":
        from .walk_balance import backward_torso_offset_l2
        return backward_torso_offset_l2(env)
    if term == "backward_com_offset_l2":
        from .walk_balance import backward_com_offset_l2
        return backward_com_offset_l2(env)
    if term == "self_collisions":
        from .collision_rewards import self_collisions
        return self_collisions(env)
    if term == "lateral_torso_lead_l2":
        from .walk_directional_posture import lateral_torso_lead_l2
        return lateral_torso_lead_l2(env)
    if term == "forward_backtilt_l2":
        from .walk_directional_posture import forward_backtilt_l2
        return forward_backtilt_l2(env)
    if term == "waist_yaw_l2":
        from .walk_waist import waist_yaw_l2
        return waist_yaw_l2(env)
    if term == "waist_yaw_rate_l2":
        from .walk_waist import waist_yaw_rate_l2
        return waist_yaw_rate_l2(env)
    if term == "stand_com_center_l2":
        from .walk_balance import stand_com_center_l2
        return stand_com_center_l2(env)
    if term == "stand_velocity_l2":
        from .walk_balance import stand_velocity_l2
        return stand_velocity_l2(env)
    if term == "base_roll_l2":
        from .walk_posture import base_roll_l2
        return base_roll_l2(env)
    if term == "base_roll_rate_l2":
        from .walk_posture import base_roll_rate_l2
        return base_roll_rate_l2(env)
    if term == "gait_sole_clearance":
        from .walk_clearance import gait_sole_clearance
        return gait_sole_clearance(env, gait_clock)
    if term in ("feet_swing_path_l2", "feet_swing_lateral_velocity_l2"):
        from .walk_swing import swing_path_rewards
        return swing_path_rewards(env)[term]
    if term == "feet_heading_l2":
        from .walk_heading import feet_heading_l2
        return feet_heading_l2(env)
    if term in ("gait_contact_schedule", "gait_swing_clearance"):
        from .walk_phase import phase_rewards
        if gait_clock is None:
            raise ValueError("Phase rewards require an enabled gait_clock")
        phase_key = (env.common_step_counter, tuple(sorted(gait_clock.items())))
        if getattr(env, "_walk_phase_reward_step", None) != phase_key:
            env._walk_phase_reward_values = {}
            env._walk_phase_reward_step = phase_key
        if term not in env._walk_phase_reward_values:
            env._walk_phase_reward_values.update(phase_rewards(
                env, gait_clock, include_clearance=term == "gait_swing_clearance",
            ))
        return env._walk_phase_reward_values[term]
    cache_key = (env.common_step_counter, shoulder_forward_offset, forward_pitch_deg)
    if getattr(env, "_walk_reward_step", None) != cache_key:
        env._walk_reward_values = _compute_rewards(env, shoulder_forward_offset, forward_pitch_deg)
        env._walk_reward_step = cache_key
    return env._walk_reward_values[term].float()


MIRROR_JOINT_INDICES = (1, 0, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19)
MIRROR_JOINT_SIGNS = (1, 1, -1, -1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1)


@lru_cache(maxsize=None)
def _mirror_tables(kind: str, device: torch.device, dtype: torch.dtype, with_phase: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    if kind == "actions":
        return torch.tensor(MIRROR_JOINT_INDICES, device=device), torch.tensor(MIRROR_JOINT_SIGNS, device=device, dtype=dtype)
    indices = list(range(9))
    signs = [-1, 1, -1, 1, -1, 1, 1, -1, -1]
    for start in (9, 30, 51):
        indices += [start + i for i in MIRROR_JOINT_INDICES]
        signs += MIRROR_JOINT_SIGNS
    step_size = ACTOR_FRAME_SIZE
    if kind == "critic":
        step_size = CRITIC_FRAME_SIZE
        indices += [72, 73, 74, 76, 75, 80, 81, 82, 77, 78, 79, 84, 83, 86, 85]
        signs += [1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1]
        for start in (87, 108):
            indices += [start + i for i in MIRROR_JOINT_INDICES]
            signs += MIRROR_JOINT_SIGNS
    if with_phase:
        indices += [step_size + i for i in (2, 3, 0, 1)]
        signs += [1, 1, 1, 1]
        step_size += 4
    indices = [i + frame * step_size for frame in range(HISTORY_LENGTH) for i in indices]
    return torch.tensor(indices, device=device), torch.tensor(signs * HISTORY_LENGTH, device=device, dtype=dtype)


def mirror_tensor(values: torch.Tensor, kind: str) -> torch.Tensor:
    with_phase = False
    if kind != "actions":
        expected = (CRITIC_FRAME_SIZE if kind == "critic" else ACTOR_FRAME_SIZE) * HISTORY_LENGTH
        if values.shape[-1] not in (expected, expected + 4 * HISTORY_LENGTH):
            raise ValueError(f"Unexpected {kind} observation size: {values.shape[-1]}")
        with_phase = values.shape[-1] != expected
    indices, signs = _mirror_tables(kind, values.device, values.dtype, with_phase)
    return values[..., indices] * signs


def symmetry_augmentation(env, obs, actions):
    """Mirror actions and observation histories across the sagittal plane."""
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        for name in ("actor", "policy"):
            if name in obs.keys():
                mirrored[name] = mirror_tensor(obs[name], "actor")
        if "critic" in obs.keys():
            mirrored["critic"] = mirror_tensor(obs["critic"], "critic")
        obs_aug = torch.cat((obs, mirrored), dim=0)
    actions_aug = None if actions is None else torch.cat((actions, mirror_tensor(actions, "actions")), dim=0)
    return obs_aug, actions_aug
