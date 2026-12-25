"""Shared simulation, domain randomization and IMU history."""

from __future__ import annotations

import math
from copy import deepcopy

import torch

from .ankle_limits import ankle_indices, limit_reset_state
from .control import ISAAC_JOINT_NAMES
from .robot import BODY_NAMES, JOINT_NAMES
from . import domain_randomization as domain
from .terrain import SourceWalkGravelTerrainCfg, configure_walk_terrain_seed
from .shared_terrain import make_shared_terrain_generator_cfg
from .dance_terrain import SourceDanceWaveTerrainCfg, configure_dance_terrain_seed
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.types import VecEnvObs
from mjlab.envs.mdp import dr
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    TerrainEntityCfg,
)
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul


def make_contact_penalty_match(*, excluded_body_names: tuple[str, ...] = ()) -> ContactMatch:
    """Exclude feet and allowed supports from ground contact penalties."""
    return ContactMatch(
        mode="body", entity="robot", pattern=".*",
        exclude=(".*ankle.*", *excluded_body_names),
    )


def make_scene_cfg(task: str, num_envs: int, sensors=(), use_terrain: bool = True) -> SceneCfg:
    from .robot import make_robot_cfg

    if task not in ("walk", "dance"):
        raise ValueError(f"Unknown task: {task}")
    if use_terrain:
        patches = {
            "flat": BoxFlatTerrainCfg(proportion=0.5, size=(8.0, 8.0)),
            "wave": SourceDanceWaveTerrainCfg(
                size=(8.0, 8.0), proportion=0.3, amplitude_range=(0.005, 0.015), num_waves=3,
                horizontal_scale=0.05, vertical_scale=0.005, border_width=0.25,
            ),
            "gravel": SourceWalkGravelTerrainCfg(
                size=(8.0, 8.0), proportion=0.2, noise_range=(-0.005, 0.01), noise_step=0.005,
                horizontal_scale=0.05, vertical_scale=0.005, border_width=0.25,
            ),
        }
        terrain = TerrainEntityCfg(
            terrain_type="generator", num_envs=num_envs, env_spacing=2.5,
            max_init_terrain_level=None,
            terrain_generator=make_shared_terrain_generator_cfg(
                seed=42,
                size=(8.0, 8.0), border_width=20.0, border_height=1.0,
                num_rows=10, num_cols=20, curriculum=False,
                patches=patches,
            ),
        )
    else:
        terrain = TerrainEntityCfg(terrain_type="plane", num_envs=num_envs, env_spacing=2.5)
    return SceneCfg(
        num_envs=num_envs, env_spacing=2.5, entities={"robot": make_robot_cfg(task=task)},
        sensors=tuple(sensors), terrain=terrain,
    )


def _env_ids(env, env_ids):
    return torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids


@requires_model_fields("geom_friction")
def randomize_material(env, env_ids):
    """Sample materials once per environment and collision geometry."""
    ids = _env_ids(env, env_ids)
    robot = env.scene["robot"]
    lo = torch.tensor([domain.STATIC_FRICTION_RANGE[0], domain.SLIDING_FRICTION_RANGE[0],
                       domain.RESTITUTION_RANGE[0]], device=env.device)
    hi = torch.tensor([domain.STATIC_FRICTION_RANGE[1], domain.SLIDING_FRICTION_RANGE[1],
                       domain.RESTITUTION_RANGE[1]], device=env.device)
    buckets = lo + (hi - lo) * torch.rand(domain.MATERIAL_BUCKETS, 3, device=env.device)
    geoms = robot.indexing.geom_ids
    samples = buckets[torch.randint(domain.MATERIAL_BUCKETS, (len(ids), len(geoms)), device=env.device)]
    # Share one material across all collision pieces of each foot.
    model = env.sim.model
    feet, _ = robot.find_bodies(("left_ankle_roll_link", "right_ankle_roll_link"))
    geom_bodies = model.geom_bodyid[geoms]
    collision_geoms = model.geom_group[geoms] == 1
    for body_id in robot.indexing.body_ids[feet]:
        pieces = torch.nonzero((geom_bodies == body_id) & collision_geoms).flatten()
        if len(pieces) > 1:
            samples[:, pieces] = samples[:, pieces[:1]]
    # Keep the sliding coefficient as the baseline, including self contacts.
    env.material_samples = samples
    env.sim.model.geom_friction[ids[:, None], geoms, 0] = samples[..., 1]


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_mass(env, env_ids, ranges, operation, asset_cfg: SceneEntityCfg):
    ids = _env_ids(env, env_ids)
    bodies = env.scene[asset_cfg.name].indexing.body_ids[asset_cfg.body_ids]
    default_mass = env.sim.get_default_field("body_mass")[bodies]
    values = torch.empty(len(ids), len(bodies), device=env.device).uniform_(*ranges)
    mass = default_mass * values if operation == "scale" else default_mass + values
    mass = mass.clamp(min=1.0e-6)
    env.sim.model.body_mass[ids[:, None], bodies] = mass
    env.sim.model.body_inertia[ids[:, None], bodies] = (
        env.sim.get_default_field("body_inertia")[bodies] * (mass / default_mass).unsqueeze(-1)
    )


def randomize_default_joint_pos(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Draw one zero per controlled axis. Relative observations and actions share it."""
    ids = _env_ids(env, env_ids)
    if not len(ids):
        return
    robot = env.scene["robot"]
    data = robot.data
    if not hasattr(env, "_nominal_default_joint_pos"):
        env._nominal_default_joint_pos = data.default_joint_pos.clone()
    q = env._nominal_default_joint_pos[ids].clone()
    joints = robot.find_joints(ISAAC_JOINT_NAMES, preserve_order=True)[0]
    q[:, joints] += torch.empty_like(q[:, joints]).uniform_(*domain.DEFAULT_JOINT_POSITION_OFFSET_RAD)
    data.default_joint_pos[ids] = q


def randomize_gains(env, env_ids):
    ids = _env_ids(env, env_ids)
    for actuator in env.scene["robot"].actuators:
        ankle = any("_ankle_" in name for name in actuator.target_names)
        kd_range = domain.ANKLE_KD_SCALE if ankle else domain.GAIN_SCALE
        kp = actuator.default_stiffness[ids] * torch.empty_like(actuator.stiffness[ids]).uniform_(*domain.GAIN_SCALE)
        kd = actuator.default_damping[ids] * torch.empty_like(actuator.damping[ids]).uniform_(*kd_range)
        actuator.set_gains(ids, kp=kp, kd=kd)


VELOCITY_RANGE = {
    "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78),
}


def _velocity_samples(env, count, velocity_range=None):
    ranges = torch.tensor(list((VELOCITY_RANGE if velocity_range is None else velocity_range).values()), device=env.device)
    return ranges[:, 0] + torch.rand(count, 6, device=env.device) * (ranges[:, 1] - ranges[:, 0])


def push_robot(env, env_ids, velocity_range=None):
    ids = _env_ids(env, env_ids)
    robot = env.scene["robot"]
    ranges = domain.PUSH_VELOCITY_RANGE if velocity_range is None else velocity_range
    vel = robot.data.root_com_vel_w[ids].clone() + _velocity_samples(env, len(ids), ranges)
    robot.write_root_com_velocity_to_sim(vel, env_ids=ids)


class PushOnInterval:
    """Sample push times independently for each episode."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        self.interval_range_s = tuple(cfg.params["interval_range_s"])
        self.velocity_range = cfg.params.get("velocity_range", domain.PUSH_VELOCITY_RANGE)
        lower, upper = self.interval_range_s
        if not (math.isfinite(lower) and math.isfinite(upper) and 0 < lower <= upper):
            raise ValueError("Push interval bounds must be finite, positive and ordered")
        self.time_left = torch.empty(env.num_envs, device=env.device, dtype=torch.float64)
        self.reset()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.time_left[ids] = torch.empty_like(self.time_left[ids]).uniform_(*self.interval_range_s)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                 interval_range_s: tuple[float, float], velocity_range=None) -> None:
        # Push on the first control boundary at or after expiry.
        due = torch.nonzero(self.time_left <= 1.0e-9).flatten()
        if len(due):
            push_robot(env, due, self.velocity_range)
            self.reset(due)
        self.time_left -= env.step_dt


def reset_walk_root(env, env_ids, randomized: bool = True):
    ids = _env_ids(env, env_ids)
    robot = env.scene["robot"]
    state = robot.data.default_root_state[ids].clone()
    state[:, :3] += env.scene.env_origins[ids]
    if randomized:
        state[:, :2] += torch.empty(len(ids), 2, device=env.device).uniform_(-0.5, 0.5)
        yaw = torch.empty(len(ids), device=env.device).uniform_(-3.14, 3.14)
        state[:, 3:7] = quat_mul(state[:, 3:7], quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw))
        state[:, 7:] += _velocity_samples(env, len(ids))
    else:
        state[:, 7:] = 0.0
    robot.write_root_link_pose_to_sim(state[:, :7], env_ids=ids)
    robot.write_root_com_velocity_to_sim(state[:, 7:], env_ids=ids)


def reset_walk_joints(env, env_ids, randomized: bool = True):
    ids = _env_ids(env, env_ids)
    robot = env.scene["robot"]
    q = robot.data.default_joint_pos[ids].clone()
    velocity = robot.data.default_joint_vel[ids].clone()
    if randomized:
        q *= torch.empty_like(q).uniform_(0.5, 1.5)
    limits = robot.data.soft_joint_pos_limits[ids]
    q, velocity = limit_reset_state(robot.joint_names, q, velocity, limits)
    robot.write_joint_state_to_sim(q, velocity, env_ids=ids)


def make_events(task: str) -> dict[str, EventTermCfg]:
    walk = task == "walk"
    base = SceneEntityCfg("robot", body_names=("base_link", "waist_yaw_link"))
    events = {
        "material": EventTermCfg(func=randomize_material, mode="startup"),
        "base_mass": EventTermCfg(func=randomize_mass, mode="startup", params={
            "ranges": domain.TORSO_MASS_SCALE, "operation": "scale", "asset_cfg": base,
        }),
        "link_mass": EventTermCfg(func=randomize_mass, mode="startup", params={
            "ranges": domain.LIMB_MASS_SCALE, "operation": "scale",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=tuple(name for name in BODY_NAMES if name.startswith(("left_", "right_"))),
            ),
        }),
        "com": EventTermCfg(func=dr.body_com_offset, mode="startup", params={
            "ranges": dict(domain.COM_OFFSET_RANGE), "operation": "add",
            "asset_cfg": SceneEntityCfg("robot", body_names=domain.COM_BODIES),
        }),
        "default_joint_pos": EventTermCfg(func=randomize_default_joint_pos, mode="startup"),
        "gains": EventTermCfg(func=randomize_gains, mode="startup"),
        "push": EventTermCfg(func=PushOnInterval, mode="step",
                             params={"interval_range_s": domain.PUSH_INTERVAL_S,
                                     "velocity_range": dict(domain.WALK_PUSH_VELOCITY_RANGE if walk
                                                            else domain.PUSH_VELOCITY_RANGE)}),
    }
    for name, func in (
        ("friction", dr.joint_friction), ("viscous", dr.joint_damping),
        ("armature", dr.joint_armature),
    ):
        events[f"all_{name}"] = EventTermCfg(func=func, mode="startup", params={
            "ranges": domain.JOINT_PARAMETER_SCALE, "operation": "scale",
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
        })
    if walk:
        from .walk_disturbance import SustainedPush
        events["sustained_push"] = EventTermCfg(
            func=SustainedPush, mode="step", params=deepcopy(domain.WALK_SUSTAINED_FORCE),
        )
        events["reset_root"] = EventTermCfg(func=reset_walk_root, mode="reset")
        events["reset_joints"] = EventTermCfg(func=reset_walk_joints, mode="reset")
    return events


class Mini3Env(ManagerBasedRlEnv):
    """Manager environment with IsaacLab-compatible physics-rate IMU delay."""

    def __init__(self, cfg, *args, **kwargs):
        self._imu_history = None
        self.joint_acc_physics = None
        self._walk_phase_clock = None
        configure_walk_terrain_seed(cfg)
        configure_dance_terrain_seed(cfg)
        super().__init__(cfg, *args, **kwargs)
        robot = self.scene["robot"]
        self.joint_acc_physics = torch.zeros_like(robot.data.joint_vel)
        ankle_ids = ankle_indices(tuple(robot.joint_names), self.sim.data.qpos.device)
        self._ankle_qpos_ids = robot.indexing.joint_q_adr[ankle_ids]
        self.ankle_positions = self.sim.data.qpos.new_zeros((cfg.decimation, self.num_envs, 2, 2))
        self._imu_capacity = domain.imu_history_capacity(self.motor_dt)
        self._imu_history = torch.zeros(self._imu_capacity, self.num_envs, 6, device=self.device)
        self._imu_cursor = 0
        self._imu_delay = torch.zeros(self.num_envs, device=self.device)
        self._imu_env_ids = torch.arange(self.num_envs, device=self.device)
        self._prime_imu(self._imu_env_ids)

    def load_managers(self) -> None:
        super().load_managers()
        # Startup events have now sampled every world and expanded model fields.
        if hasattr(self, "material_samples"):
            from .contact_materials import install_contact_materials
            install_contact_materials(self.sim, self.scene["robot"].indexing.geom_ids, self.material_samples)

    @property
    def motor_dt(self) -> float:
        return self.physics_dt

    def _current_imu(self):
        data = self.scene["robot"].data
        return torch.cat((data.root_com_ang_vel_b, data.projected_gravity_b), dim=-1)

    def _prime_imu(self, ids):
        self._imu_delay[ids] = torch.empty(len(ids), device=self.device).uniform_(*domain.IMU_DELAY_S)
        self._imu_history[:, ids] = self._current_imu()[ids].unsqueeze(0)

    def delayed_imu(self):
        if self._imu_history is None:
            return self._current_imu()
        steps = self._imu_delay / self.motor_dt
        floor = steps.floor().long()
        alpha = (steps - floor).unsqueeze(-1)
        newer = self._imu_history[(self._imu_cursor - 1 - floor) % self._imu_capacity, self._imu_env_ids]
        older = self._imu_history[(self._imu_cursor - 2 - floor) % self._imu_capacity, self._imu_env_ids]
        return newer.lerp(older, alpha)

    get_delayed_imu = delayed_imu

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None,
              options: dict | None = None) -> tuple[VecEnvObs, dict]:
        """Reset without advancing motor command delays."""
        ids = _env_ids(self, env_ids)
        if seed is not None:
            self.seed(seed)
        self._reset_idx(ids)
        self.sim.forward()
        self.command_manager.compute(dt=0.0)
        self.sim.sense()
        self.obs_buf = self.observation_manager.compute(update_history=True)
        self.recorder_manager.record_post_reset(ids)
        return self.obs_buf, self.extras

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_walk_phase_clock", None) is not None:
            self._walk_phase_clock.reset(env_ids)
        if getattr(self, "_walk_swing_path", None) is not None:
            self._walk_swing_path.reset(env_ids)
            self._walk_swing_path_reward_step = None
        if self.joint_acc_physics is not None:
            ids = slice(None) if env_ids is None else env_ids
            self.joint_acc_physics[ids] = 0.0
            self.ankle_positions[:, ids] = 0.0
        if self._imu_history is not None:
            self.sim.forward()
            self._prime_imu(_env_ids(self, env_ids))

    def step(self, action):
        self.action_manager.process_action(action.to(self.device))
        # Apply disturbances before the physics step.
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        if "step" in self.event_manager.available_modes:
            self.event_manager.apply(mode="step", dt=self.step_dt)
        for substep in range(self.cfg.decimation):
            self._sim_step_counter += 1
            previous_joint_vel = self.scene["robot"].data.joint_vel.clone()
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step()
            self.sim.forward()
            self.scene.update(dt=self.motor_dt)
            self.ankle_positions[substep] = self.sim.data.qpos[:, self._ankle_qpos_ids]
            self.joint_acc_physics[:] = (
                self.scene["robot"].data.joint_vel - previous_joint_vel
            ) / self.motor_dt
            self._imu_history[self._imu_cursor] = self._current_imu()
            self._imu_cursor = (self._imu_cursor + 1) % self._imu_capacity
            self.metrics_manager.compute_substep()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        walking = "twist" in self.command_manager.active_terms
        if walking:
            self.command_manager.compute(dt=self.step_dt)
            if self._walk_phase_clock is not None:
                self._walk_phase_clock.advance(self.step_dt, self.command_manager.get_command("twist"))
        self.sim.sense()
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.metrics_manager.compute()
        ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(ids):
            self.recorder_manager.record_pre_reset(ids)
            self._reset_idx(ids)
        self.sim.forward()
        if not walking:
            self.command_manager.compute(dt=self.step_dt)
        self.sim.sense()
        self.obs_buf = self.observation_manager.compute(update_history=True)
        self._sanitize_nan_envs()
        if len(ids):
            self.recorder_manager.record_post_reset(ids)
        self.recorder_manager.record_post_step()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def _sanitize_nan_envs(self):
        """Reset environments with non-finite states and return finite observations."""
        data = self.sim.data
        bad = (
            ~torch.isfinite(data.qpos).all(dim=-1)
            | ~torch.isfinite(data.qvel).all(dim=-1)
            | ~torch.isfinite(data.qacc).all(dim=-1)
        )
        for value in self.obs_buf.values():
            bad |= ~torch.isfinite(value).all(dim=-1)
        bad |= ~torch.isfinite(self.reward_buf)
        count = int(bad.sum())
        if count:
            bad_ids = bad.nonzero(as_tuple=False).squeeze(-1)
            self._reset_idx(bad_ids)
            self.sim.forward()
            self.reset_terminated[bad_ids] = True
            self.reset_buf[bad_ids] = True
            self.reset_time_outs[bad_ids] = False
            self.reward_buf[bad_ids] = 0.0
            for value in self.obs_buf.values():
                value[bad_ids] = 0.0
            self._nan_env_count = getattr(self, "_nan_env_count", 0) + count
            print(f"[Mini3Env] Reset {count} NaN env(s) at step "
                  f"{self.common_step_counter}; cumulative={self._nan_env_count}", flush=True)
        # Hard guarantee: never surface non-finite values to the learner.
        for value in self.obs_buf.values():
            torch.nan_to_num_(value, nan=0.0, posinf=0.0, neginf=0.0)
        self.reward_buf = torch.nan_to_num(self.reward_buf, nan=0.0, posinf=0.0, neginf=0.0)
