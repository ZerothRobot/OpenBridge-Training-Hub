# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Mini3 dance tracking on mjlab."""
from __future__ import annotations

from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.managers import (
    ObservationGroupCfg, ObservationTermCfg, RewardTermCfg,
    SceneEntityCfg, TerminationTermCfg,
)
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import SimulationCfg
from .physics import DECIMATION, make_mujoco_cfg
from mjlab.tasks.tracking import mdp as tracking
from mjlab.utils.noise import UniformNoiseCfg
from . import domain_randomization as domain
from mjlab.viewer import ViewerConfig

from . import dance_mdp
from .ankle_limits import NON_ANKLE_JOINT_NAMES, configure_ankle_limits
from .common import make_contact_penalty_match, make_events, make_scene_cfg
from .motion import Mini3MotionCommandCfg, TRACKING_BODY_NAMES, default_motion_file
from .walk_mdp import Mini3JointActionCfg
from .control import SOFT_LIMIT_PENALTY_MULTIPLIER
from .collision_rewards import self_collision_sensor, self_collisions
from .dance_contact import (
    configure_dance_contact_rewards, feet_contact_chatter, feet_swing_clearance, head_ground_contact,
)

ELBOW_BODY_NAMES = ("right_elbow_pitch_link", "left_elbow_pitch_link")
HIP_YAW_BODY_NAMES = ("right_hip_yaw_link", "left_hip_yaw_link")


def make_dance_env_cfg(
    play: bool = False,
    num_envs: int = 8192,
    motion_file: str | Path | None = None,
    use_terrain: bool = True,
    reset_to_default_ratio: float = 0.2,
    allow_elbow_contact: bool | None = None,
    allow_hip_yaw_contact: bool | None = None,
    foot_clearance_m: float | None = None,
    swing_reference_height_m: float | None = None,
    contact_window_s: float | None = None,
) -> ManagerBasedRlEnvCfg:
    motion_file = Path(motion_file or default_motion_file())
    clip = motion_file.stem
    if allow_elbow_contact is None:
        allow_elbow_contact = clip == "backflip_v2"
    if allow_hip_yaw_contact is None:
        allow_hip_yaw_contact = clip == "breaking_v2"
    track_feet = clip in {"mengguwu_v2", "breaking_v2"}
    if swing_reference_height_m is None:
        swing_reference_height_m = 0.008 if clip == "mengguwu_v2" else 0.015
    motion_params = {"command_name": "motion"}
    actor_terms = {
        "command": ObservationTermCfg(func=mdp.generated_commands, params=motion_params),
        "base_ang_vel": ObservationTermCfg(
            func=dance_mdp.delayed_base_ang_vel,
            noise=UniformNoiseCfg(n_min=-domain.OBSERVATION_NOISE["base_ang_vel"],
                                  n_max=domain.OBSERVATION_NOISE["base_ang_vel"]),
        ),
        "projected_gravity": ObservationTermCfg(
            func=dance_mdp.delayed_projected_gravity,
            noise=UniformNoiseCfg(n_min=-domain.OBSERVATION_NOISE["projected_gravity"],
                                  n_max=domain.OBSERVATION_NOISE["projected_gravity"]),
        ),
        "joint_pos": ObservationTermCfg(
            func=dance_mdp.joint_pos_rel,
            noise=UniformNoiseCfg(n_min=-domain.OBSERVATION_NOISE["joint_pos"],
                                  n_max=domain.OBSERVATION_NOISE["joint_pos"]),
        ),
        "joint_vel": ObservationTermCfg(
            func=dance_mdp.joint_vel_rel,
            noise=UniformNoiseCfg(n_min=-domain.OBSERVATION_NOISE["joint_vel"],
                                  n_max=domain.OBSERVATION_NOISE["joint_vel"]),
            scale=domain.JOINT_VEL_OBS_SCALE,
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    critic_terms = {
        "command": ObservationTermCfg(func=mdp.generated_commands, params=motion_params),
        "motion_anchor_pos_b": ObservationTermCfg(func=tracking.motion_anchor_pos_b, params=motion_params),
        "motion_anchor_ori_b": ObservationTermCfg(func=tracking.motion_anchor_ori_b, params=motion_params),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "body_pos": ObservationTermCfg(func=tracking.robot_body_pos_b, params=motion_params),
        "body_ori": ObservationTermCfg(func=tracking.robot_body_ori_b, params=motion_params),
        "base_lin_vel": ObservationTermCfg(func=dance_mdp.base_com_lin_vel),
        "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
        "joint_pos": ObservationTermCfg(func=dance_mdp.joint_pos_rel),
        "joint_vel": ObservationTermCfg(func=dance_mdp.joint_vel_rel),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }
    rewards = {
        "self_collisions": RewardTermCfg(func=self_collisions, weight=-0.5),
        "head_ground_contact": RewardTermCfg(
            func=head_ground_contact, weight=-10.0 if clip == "backflip_v2" else 0.0,
            params={"threshold_n": 1.0, "force_scale_n": 2000.0},
        ),
        "feet_swing_clearance": RewardTermCfg(
            func=feet_swing_clearance, weight=-0.5 if track_feet else 0.0,
            params={"target_height_m": 0.03 if foot_clearance_m is None else foot_clearance_m,
                    "reference_full_height_m": swing_reference_height_m},
        ),
        "feet_contact_chatter": RewardTermCfg(
            func=feet_contact_chatter, weight=-0.1 if track_feet else 0.0,
            params={"window_s": 0.03 if contact_window_s is None else contact_window_s},
        ),
        "joint_acc_l2": RewardTermCfg(func=dance_mdp.joint_acc_l2, weight=-3e-7),
        "joint_torques_l2": RewardTermCfg(func=dance_mdp.joint_torques_l2, weight=-1.2e-5),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.15),
        "joint_pos_limits": RewardTermCfg(
            func=mdp.joint_pos_limits, weight=-1.1 * SOFT_LIMIT_PENALTY_MULTIPLIER,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=NON_ANKLE_JOINT_NAMES)},
        ),
        "motion_global_anchor_pos": RewardTermCfg(
            func=tracking.motion_global_anchor_position_error_exp, weight=0.5,
            params={**motion_params, "std": 0.3},
        ),
        "motion_global_anchor_ori": RewardTermCfg(
            func=tracking.motion_global_anchor_orientation_error_exp, weight=0.5,
            params={**motion_params, "std": 0.4},
        ),
        "motion_body_pos": RewardTermCfg(
            func=tracking.motion_relative_body_position_error_exp, weight=2.0,
            params={**motion_params, "std": 0.3},
        ),
        "motion_body_ori": RewardTermCfg(
            func=tracking.motion_relative_body_orientation_error_exp, weight=2.0,
            params={**motion_params, "std": 0.4},
        ),
        "motion_body_lin_vel": RewardTermCfg(
            func=tracking.motion_global_body_linear_velocity_error_exp, weight=1.0,
            params={**motion_params, "std": 1.0},
        ),
        "motion_body_ang_vel": RewardTermCfg(
            func=tracking.motion_global_body_angular_velocity_error_exp, weight=1.0,
            params={**motion_params, "std": 3.14},
        ),
        "undesired_contacts": RewardTermCfg(func=dance_mdp.undesired_contacts, weight=-1.0),
    }
    contact = ContactSensorCfg(
        name="undesired_contacts",
        primary=make_contact_penalty_match(excluded_body_names=(
            *(ELBOW_BODY_NAMES if allow_elbow_contact else ()),
            *(HIP_YAW_BODY_NAMES if allow_hip_yaw_contact else ()),
        )),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",), reduce="netforce", history_length=3,
    )
    cfg = ManagerBasedRlEnvCfg(
        seed=42,
        scene=make_scene_cfg("dance", num_envs, (contact, self_collision_sensor()), use_terrain=use_terrain),
        actions={"joint_pos": Mini3JointActionCfg(entity_name="robot", scale=0.25, clip_raw=None)},
        commands={
            "motion": Mini3MotionCommandCfg(
                entity_name="robot", motion_file=str(motion_file),
                anchor_body_name="base_link", body_names=TRACKING_BODY_NAMES,
                resampling_time_range=(1e9, 1e9), debug_vis=play,
                pose_range={
                    "x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (0.0, 0.02),
                    "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (-0.2, 0.2),
                },
                velocity_range={
                    "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1),
                    "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3),
                },
                joint_position_range=(-0.03, 0.03), reset_root_height_offset=0.02,
                reset_to_default_ratio=reset_to_default_ratio,
                adaptive_kernel_size=1, adaptive_lambda=0.8,
                adaptive_uniform_ratio=0.1, adaptive_alpha=0.001,
                sampling_mode="start" if play else "adaptive",
            ),
        },
        observations={
            "actor": ObservationGroupCfg(
                terms=actor_terms, enable_corruption=not play,
                concatenate_terms=True, history_length=5, flatten_history_dim=True,
            ),
            "critic": ObservationGroupCfg(
                terms=critic_terms, enable_corruption=False,
                concatenate_terms=True, history_length=5, flatten_history_dim=True,
            ),
        },
        events=make_events("dance"), rewards=rewards,
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "anchor_pos": TerminationTermCfg(
                func=tracking.bad_anchor_pos_z_only, params={**motion_params, "threshold": 0.25},
            ),
            "anchor_ori": TerminationTermCfg(
                func=tracking.bad_anchor_ori,
                params={**motion_params, "asset_cfg": SceneEntityCfg("robot"), "threshold": 0.8},
            ),
            "ee_body_pos_z_only": TerminationTermCfg(
                func=tracking.bad_motion_body_pos_z_only,
                params={
                    **motion_params, "threshold": 0.3,
                    "body_names": (
                        "left_ankle_roll_link", "right_ankle_roll_link",
                        "left_elbow_pitch_link", "right_elbow_pitch_link",
                    ),
                },
            ),
        },
        curriculum={},
        sim=SimulationCfg(
            nconmax=512, njmax=2048, contact_sensor_maxmatch=1024,
            mujoco=make_mujoco_cfg(),
        ),
        decimation=DECIMATION, episode_length_s=20.0,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot", body_name="base_link", distance=2.0,
        ),
    )

    if play:
        cfg.events.pop("push")

    configure_ankle_limits(cfg, rewards["joint_pos_limits"].weight)
    configure_dance_contact_rewards(cfg)
    return cfg


def make_dance_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
            entropy_coef=0.005, num_learning_epochs=5, num_mini_batches=4,
            learning_rate=1e-3, schedule="adaptive", gamma=0.99, lam=0.95,
            desired_kl=0.01, max_grad_norm=1.0, normalize_advantage_per_mini_batch=False,
        ),
        experiment_name="mini3_dance_daisy", wandb_project="mini3_dance_daisy",
        num_steps_per_env=24, max_iterations=30001, save_interval=500,
        logger="tensorboard", clip_actions=None, upload_model=False,
    )
