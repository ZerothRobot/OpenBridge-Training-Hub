"""Mini3 walking environment and PPO configuration."""

from dataclasses import dataclass, field
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.rl.config import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ObjRef, RayCastSensorCfg
from mjlab.sim import SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.viewer import ViewerConfig

from . import walk_mdp
from .ankle_limits import configure_ankle_limits
from .control import SOFT_LIMIT_PENALTY_MULTIPLIER
from .physics import DECIMATION, make_mujoco_cfg


DEFAULT_SHOULDER_FORWARD_OFFSET = 0.1
DEFAULT_FORWARD_COMMAND_FRACTION = 0.5
DEFAULT_LATERAL_COMMAND_FRACTION = 0.1
DEFAULT_LATERAL_SPEED_RANGE = (0.1, 0.4)
DEFAULT_BACKWARD_COMMAND_FRACTION = 0.1
DEFAULT_TRAINING_GAIT_CLOCK = {
    "period_s": 0.6, "duty_factor": 0.65, "phase_offset": 0.5,
}

# RewardManager scales each term by step_dt.
REWARD_WEIGHTS = {
    "track_lin_vel_xy_exp": 1.5,
    "track_ang_vel_z_exp": 1.5,
    "lin_vel_z_l2": -0.2,
    "ang_vel_xy_l2": -0.1,
    "energy": -1.0e-4,
    "joint_torques_l2": -1.0e-5,
    "joint_vel_l2": -2.0e-4,
    "dof_acc_l2": -3.0e-7,
    "action_rate_l2": -5.5e-2,
    "action_smoothness_l2": -5.5e-2,
    "undesired_contacts": -1.0,
    "flat_orientation_l2": -1.5,
    "termination_penalty": -200.0,
    "feet_air_time": 1.5,
    "feet_slide": -0.3,
    "feet_force": -3.0e-3,
    "feet_distance": 0.15,
    "knee_distance": 0.15,
    "feet_stumble": -2.0,
    "feet_orientation_l2": -0.7,
    "joint_deviation_ankle_roll": -0.22,
    "dof_pos_limits": -SOFT_LIMIT_PENALTY_MULTIPLIER,
    "joint_deviation_hip": -0.12,
    "joint_deviation_torso": -1.0,
    "joint_deviation_arms": -0.06,
    "shoulder_pitch_envelope_asymmetry": -0.08,
    "joint_deviation_legs": -0.01,
    "feet_contact_without_cmd": 0.1,
    "upward": 0.4,
    "feet_air_time_diff": -0.5,
    "self_collisions": -0.5,
    "base_pitch_l2": -8.0,
    "base_roll_l2": -8.0,
    "base_roll_rate_l2": -0.15,
    "track_lin_vel_y_exp": 3.0,
    "track_lin_vel_x_exp": 3.0,
    "straight_yaw_rate_l2": -4.0,
    "lateral_yaw_rate_l2": -0.5,
    "lateral_feet_separation_l2": -1.0,
    "backward_torso_offset_l2": -0.25,
    "backward_com_offset_l2": -0.5,
    "lateral_torso_lead_l2": -0.5,
    "forward_backtilt_l2": -16.0,
    "waist_yaw_l2": -6.0,
    "waist_yaw_rate_l2": -0.05,
    "shoulder_hip_smooth": 0.5,
    "arms_action_rate_l2": -0.025,
    "arms_action_smoothness_l2": -0.05,
    "feet_swing_path_l2": -1.0,
    "feet_swing_lateral_velocity_l2": -0.2,
    "feet_heading_l2": -0.4,
    "stand_knee_flexion": -0.65,
    "stand_com_center_l2": -2.0,
    "gait_contact_schedule": 0.0,
    "gait_swing_clearance": 0.0,
    "gait_sole_clearance": 0.0,
    "stand_velocity_l2": -0.5,
}


def make_walk_sensors():
    from .common import make_contact_penalty_match
    from .collision_rewards import self_collision_sensor

    def contact(name, pattern, track_air_time=False, secondary=None):
        return walk_mdp.ForceContactSensorCfg(
            name=name,
            primary=pattern if isinstance(pattern, ContactMatch) else ContactMatch(
                mode="body", pattern=pattern, entity="robot",
            ),
            secondary=secondary,
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=track_air_time,
            history_length=10 if track_air_time else 3,
        )

    return (
        self_collision_sensor(),
        contact("feet_contact", walk_mdp.FEET, track_air_time=True),
        contact(
            "undesired_contact", make_contact_penalty_match(),
            secondary=ContactMatch(mode="body", pattern="terrain"),
        ),
        contact("termination_contact", ("base_link", "waist_yaw_link", ".*_hip_yaw_link", ".*_hip_roll_link")),
        RayCastSensorCfg(
            name="foot_height_scan",
            frame=tuple(ObjRef(type="body", name=name, entity="robot") for name in walk_mdp.FEET),
            pattern=walk_mdp.FootGridPatternCfg(),
            ray_alignment="yaw",
            max_distance=25.0,
            include_geom_groups=(0,),
            exclude_parent_body=True,
        ),
    )


def make_walk_env_cfg(play=False, num_envs=8192, *,
                      joint_vel_obs_scale: float = walk_mdp.TRAINING_JOINT_VEL_OBS_SCALE,
                      flat: bool = False, shoulder_forward_offset: float = DEFAULT_SHOULDER_FORWARD_OFFSET,
                      shoulder_follow_gain: float | None = None,
                      lateral_command_fraction: float = DEFAULT_LATERAL_COMMAND_FRACTION,
                      lateral_speed_range: tuple[float, float] = DEFAULT_LATERAL_SPEED_RANGE,
                      forward_command_fraction: float = DEFAULT_FORWARD_COMMAND_FRACTION,
                      backward_command_fraction: float = DEFAULT_BACKWARD_COMMAND_FRACTION,
                      forward_pitch_deg: float = 0.0,
                      gait_clock: dict | None = None) -> ManagerBasedRlEnvCfg:
    from .common import make_events, make_scene_cfg
    from .walk_clearance import configure_sole_clearance_sensor
    from .walk_phase import PHASE_REWARD_WEIGHTS, validate_gait_clock
    from .walk_arms import SHOULDER_FOLLOW_GAIN, validate_shoulder_follow_gain

    shoulder_follow_gain = validate_shoulder_follow_gain(
        SHOULDER_FOLLOW_GAIN if shoulder_follow_gain is None else shoulder_follow_gain,
    )
    gait_clock = validate_gait_clock(gait_clock)
    if not math.isfinite(joint_vel_obs_scale) or joint_vel_obs_scale <= 0:
        raise ValueError("--joint-vel-obs-scale must be finite and positive")
    if not math.isfinite(shoulder_forward_offset) or not -0.5 <= shoulder_forward_offset <= 0.5:
        raise ValueError("--shoulder-forward-offset must be finite and within [-0.5, 0.5] radians")
    if not math.isfinite(forward_pitch_deg) or not 0.0 <= forward_pitch_deg <= 15.0:
        raise ValueError("--forward-pitch-deg must be finite and within [0, 15] degrees")
    lateral_min_speed, lateral_max_speed = lateral_speed_range
    if (not all(math.isfinite(value) for value in lateral_speed_range)
            or not 0.0 < lateral_min_speed <= lateral_max_speed):
        raise ValueError("--lateral-speed-range must contain finite speeds with 0 < MIN <= MAX")
    lateral_speed_range = (lateral_min_speed, lateral_max_speed)
    reward_weights = REWARD_WEIGHTS | (PHASE_REWARD_WEIGHTS if gait_clock is not None else {})
    cfg = ManagerBasedRlEnvCfg(
        scene=make_scene_cfg("walk", num_envs, make_walk_sensors(), use_terrain=not flat),
        decimation=DECIMATION,
        episode_length_s=20.0,
        seed=42,
        sim=SimulationCfg(
            mujoco=make_mujoco_cfg(),
            nconmax=512,
            njmax=2048,
            contact_sensor_maxmatch=1024,
        ),
        viewer=ViewerConfig(body_name="base_link", entity_name="robot"),
        observations={
            # A single term keeps frame history time-major.
            "actor": ObservationGroupCfg(terms={
                "frame": ObservationTermCfg(
                    func=walk_mdp.actor_frame,
                    params={"noisy": not play, "joint_vel_obs_scale": joint_vel_obs_scale,
                            **({"gait_clock": gait_clock} if gait_clock is not None else {})},
                    clip=(-100.0, 100.0),
                    history_length=10,
                ),
            }),
            "critic": ObservationGroupCfg(terms={
                "frame": ObservationTermCfg(
                    func=walk_mdp.critic_frame,
                    params={"joint_vel_obs_scale": joint_vel_obs_scale,
                            **({"gait_clock": gait_clock} if gait_clock is not None else {})},
                    clip=(-100.0, 100.0),
                    history_length=10,
                ),
            }),
        },
        actions={"joint_pos": walk_mdp.Mini3JointActionCfg(entity_name="robot")},
        commands={
            "twist": walk_mdp.WalkVelocityCommandCfg(
                entity_name="robot",
                resampling_time_range=(10.0, 10.0),
                rel_standing_envs=0.2,
                rel_lateral_envs=lateral_command_fraction,
                lateral_speed_range=lateral_speed_range,
                rel_heading_envs=1.0,
                rel_forward_envs=forward_command_fraction,
                rel_backward_envs=backward_command_fraction,
                rel_world_envs=0.0,
                init_velocity_prob=0.0,
                heading_command=False,
                heading_control_stiffness=0.5,
                ranges=UniformVelocityCommandCfg.Ranges(
                    lin_vel_x=(-0.5, 0.8),
                    lin_vel_y=(-lateral_max_speed, lateral_max_speed),
                    ang_vel_z=(-1.57, 1.57),
                    heading=None,
                ),
            ),
        },
        rewards={
            name: RewardTermCfg(
                func=walk_mdp.walk_reward, weight=weight,
                params={
                    "term": name,
                    "shoulder_forward_offset": shoulder_forward_offset,
                    "shoulder_follow_gain": shoulder_follow_gain,
                    "forward_pitch_deg": forward_pitch_deg,
                    **({"gait_clock": gait_clock} if gait_clock is not None else {}),
                },
            )
            for name, weight in reward_weights.items()
        },
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "illegal_contact": TerminationTermCfg(func=walk_mdp.illegal_contact),
        },
        events=make_events("walk"),
    )
    configure_ankle_limits(cfg, reward_weights["dof_pos_limits"])
    if play:
        cfg.events = {name: cfg.events[name] for name in ("reset_root", "reset_joints")}
        for event in cfg.events.values():
            event.params["randomized"] = False
    configure_sole_clearance_sensor(cfg)
    return cfg


@dataclass
class Mini3WalkPpoCfg(RslRlPpoAlgorithmCfg):
    symmetry_cfg: dict = field(default_factory=lambda: {
        "use_data_augmentation": True,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.2,
        "data_augmentation_func": "mini3_mjlab.walk_mdp:symmetry_augmentation",
    })


def make_walk_runner_cfg(gait_clock: dict | None = None):
    from .walk_phase import validate_gait_clock

    gait_clock = validate_gait_clock(gait_clock)
    cfg = RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=24,
        max_iterations=20001,
        save_interval=500,
        experiment_name="mini3_walk_daisy",
        logger="tensorboard",
        upload_model=False,
        clip_actions=100.0,
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.3, "std_type": "scalar"},
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False),
        algorithm=Mini3WalkPpoCfg(
            learning_rate=1.0e-3,
            schedule="adaptive",
            num_learning_epochs=5,
            num_mini_batches=4,
            gamma=0.99,
            lam=0.95,
            clip_param=0.2,
            entropy_coef=0.005,
            desired_kl=0.01,
            max_grad_norm=1.0,
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            normalize_advantage_per_mini_batch=False,
        ),
    )
    if gait_clock is not None and gait_clock["phase_offset"] != 0.5:
        # Reflection changes an asymmetric phase offset to 1-offset.
        cfg.algorithm.symmetry_cfg = None
    return cfg
