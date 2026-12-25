"""Evaluate a Mini3 mjlab checkpoint with a viewer or a finite headless rollout."""

import argparse
import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .common import Mini3Env
from .checkpoint import resolve_gait_clock, resolve_joint_vel_obs_scale, validate_control_contract
from .runner import Mini3OnPolicyRunner
from .train import task_configs
from .walk_mdp import FEET

CONTACT_EVENT_TOLERANCE_S = 1.0e-4


def _sample_summary(samples: list[torch.Tensor]) -> dict[str, float | int | None]:
    """Summarize observed samples without inventing values for missing events."""
    if not samples:
        return {"sample_count": 0, "mean": None, "max": None, "p95": None}
    values = torch.cat(samples).float()
    return {
        "sample_count": values.numel(),
        "mean": values.mean().item(),
        "max": values.max().item(),
        "p95": torch.quantile(values, 0.95).item(),
    }


class _WalkingGaitDiagnostics:
    """Observe sensor windows and completed swings without joining episodes."""

    def __init__(self, sensor: Any, env: Any) -> None:
        self.sensor = sensor
        self.force_peaks: list[torch.Tensor] = []
        self.air_times: list[torch.Tensor] = []
        self.step_intervals: list[torch.Tensor] = []
        self.forward_separations: list[torch.Tensor] = []
        self.robot = env.scene["robot"]
        self.foot_ids = None
        if callable(getattr(self.robot, "find_bodies", None)) and all(
            getattr(self.robot.data, name, None) is not None for name in ("body_link_pos_w", "root_link_quat_w")
        ):
            self.foot_ids = self.robot.find_bodies(FEET, preserve_order=True)[0]
        self.last_foot = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.last_touchdown = torch.zeros(env.num_envs, device=env.device)
        self.touchdowns = torch.zeros(sensor.data.last_air_time.shape[1], device=env.device, dtype=torch.long)
        self.history_substeps = sensor.data.force_history.shape[2]

    def sample(self, episode_steps: torch.Tensor, step_dt: float, command: torch.Tensor) -> None:
        data = self.sensor.data
        valid = episode_steps > 0
        if valid.any():
            peaks = data.force_history.norm(dim=-1).amax(dim=-1)
            self.force_peaks.append(peaks[valid].flatten().clone())
        landed = (self.sensor.compute_first_contact(step_dt, abs_tol=CONTACT_EVENT_TOLERANCE_S)
                  & (data.last_air_time > 0) & valid[:, None])
        self.touchdowns += landed.sum(dim=0)
        if landed.any():
            self.air_times.append(data.last_air_time[landed].clone())
        if self.foot_ids is not None:
            straight = (command[:, 0].abs() > 0.1) & (command[:, 1].abs() < 0.1) & (command[:, 2].abs() < 0.2)
            selected = landed & straight[:, None]
            if selected.any():
                feet_pos = self.robot.data.body_link_pos_w[:, self.foot_ids]
                left_ahead = quat_apply_inverse(
                    yaw_quat(self.robot.data.root_link_quat_w), feet_pos[:, 0] - feet_pos[:, 1],
                )[:, 0]
                separation = torch.stack((left_ahead, -left_ahead), dim=-1) * command[:, :1].sign()
                self.forward_separations.append(separation[selected].clone())
        single = landed.sum(dim=-1) == 1
        foot = landed.long().argmax(dim=-1)
        contact_age = data.current_contact_time.gather(1, foot[:, None]).squeeze(1)
        touchdown_time = episode_steps * step_dt - contact_age
        interval = touchdown_time - self.last_touchdown
        alternating = single & (self.last_foot >= 0) & (foot != self.last_foot) & (interval > 0)
        if alternating.any():
            self.step_intervals.append(interval[alternating].clone())
        self.last_foot[single] = foot[single]
        self.last_touchdown[single] = touchdown_time[single]
        # Multiple touchdowns in one control sample have ambiguous ordering.
        self.last_foot[landed.sum(dim=-1) > 1] = -1

    def reset(self, done: torch.Tensor) -> None:
        self.last_foot[done] = -1
        self.last_touchdown[done] = 0.0

    def report(self) -> dict[str, Any]:
        intervals = _sample_summary(self.step_intervals)
        return {
            "sampling": "physics-window force peaks sampled before control step; terminal frames excluded by automatic resets; touchdowns use control-sampled contact timers",
            "force_history_substeps": self.history_substeps,
            "foot_force_window_peak_n": _sample_summary(self.force_peaks),
            "touchdowns_per_sensor_foot": self.touchdowns.tolist(),
            "completed_swing_air_time_s": _sample_summary(self.air_times),
            "touchdown_forward_separation_m": _sample_summary(self.forward_separations) if self.foot_ids is not None else None,
            "touchdown_forward_separation_sampling": "landing foot minus opposite foot in body yaw frame, signed along vx command; abs(vx)>0.1 m/s, abs(vy)<0.1 m/s, abs(yaw)<0.2 rad/s",
            "alternating_step_interval_s": intervals,
            "alternating_step_frequency_hz": 1.0 / intervals["mean"] if intervals["mean"] is not None else None,
        }


def evaluate(wrapped: RslRlVecEnvWrapper, policy: Callable, steps: int) -> dict[str, Any]:
    """Sample before each step so automatic resets cannot mask falls."""
    env = wrapped.unwrapped
    obs = wrapped.get_observations()
    episode_steps = env.episode_length_buf.clone()
    episode_returns = torch.zeros(env.num_envs, device=env.device)
    total_returns = torch.zeros_like(episode_returns)
    reset_counts = torch.zeros_like(episode_steps)
    reasons = {name: 0 for name in env.termination_manager.active_terms}
    durations, completed_returns = [], []
    heights, tilts, velocities, commands, action_maxima = [], [], [], [], []
    steady_velocities, steady_commands = [], []
    steady_rolls, steady_roll_rates = [], []
    steady_warmup_s = 2.0
    gait = None
    if "twist" in env.command_manager.active_terms:
        try:
            sensor = env.scene["feet_contact"]
        except KeyError:
            sensor = None
        if sensor is not None and all(getattr(sensor.data, name, None) is not None for name in (
            "force_history", "last_air_time", "current_contact_time",
        )):
            gait = _WalkingGaitDiagnostics(sensor, env)
    nan_before = getattr(env, "_nan_env_count", 0)
    first_step_s = 0.0
    start = perf_counter()
    with torch.inference_mode():
        for index in range(steps):
            data = env.scene["robot"].data
            heights.append((data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]).clone())
            tilts.append(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)))
            if "twist" in env.command_manager.active_terms:
                velocity = torch.cat((data.root_com_lin_vel_b[:, :2], data.root_com_ang_vel_b[:, 2:3]), dim=-1)
                command = env.command_manager.get_command("twist").clone()
                velocities.append(velocity)
                commands.append(command)
                steady = episode_steps * env.step_dt >= steady_warmup_s
                if steady.any():
                    from .walk_posture import roll_angle
                    steady_velocities.append(velocity[steady])
                    steady_commands.append(command[steady])
                    steady_rolls.append(roll_angle(data.projected_gravity_b[steady]))
                    steady_roll_rates.append(data.root_com_ang_vel_b[steady, 0].clone())
            if gait is not None and index > 0:
                gait.sample(episode_steps, env.step_dt, command)
            action = policy(obs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Non-finite evaluation policy action")
            action_maxima.append(action.abs().amax().clone())
            obs, reward, dones, _ = wrapped.step(action)
            if not torch.isfinite(reward).all() or not all(torch.isfinite(value).all() for value in obs.values()):
                raise FloatingPointError("Non-finite evaluation reward or observation")
            episode_steps += 1
            episode_returns += reward
            total_returns += reward
            done = dones.bool()
            if gait is not None:
                gait.reset(done)
            reset_counts += done.long()
            if done.any():
                durations.extend((episode_steps[done] * env.step_dt).tolist())
                completed_returns.extend(episode_returns[done].tolist())
                for name in reasons:
                    reasons[name] += int((env.termination_manager.get_term(name) & done).sum())
                episode_steps[done] = 0
                episode_returns[done] = 0
            if index == 0:
                first_step_s = perf_counter() - start
    wall_s = perf_counter() - start
    height_values = torch.stack(heights)
    tilt_values = torch.stack(tilts)
    report = {
        "steps": steps,
        "num_envs": env.num_envs,
        "sim_seconds_per_env": steps * env.step_dt,
        "wall_seconds": wall_s,
        "first_step_seconds": first_step_s,
        "realtime_factor": steps * env.step_dt / wall_s,
        "realtime_factor_after_first_step": (steps - 1) * env.step_dt / max(wall_s - first_step_s, 1e-9) if steps > 1 else None,
        "mean_return_per_env": total_returns.mean().item(),
        "policy_action_abs_max": torch.stack(action_maxima).max().item(),
        "resets": reset_counts.sum().item(),
        "resets_per_env": reset_counts.tolist(),
        "termination_reasons": reasons,
        "nan_resets": getattr(env, "_nan_env_count", 0) - nan_before,
        "completed_episode_seconds": {
            "mean": sum(durations) / len(durations) if durations else None,
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
        },
        "mean_completed_episode_return": sum(completed_returns) / len(completed_returns) if completed_returns else None,
        "unfinished_episode_seconds": (episode_steps * env.step_dt).tolist(),
        "root_height_above_env_origin_m": {"min": height_values.min().item(), "mean": height_values.mean().item()},
        "root_tilt_degrees": {"max": math.degrees(tilt_values.max().item()), "mean": math.degrees(tilt_values.mean().item())},
        "pose_sampling": "before_control_step; terminal poses are replaced by automatic resets",
    }
    if velocities:
        velocity = torch.stack(velocities)
        command = torch.stack(commands)
        report["mean_velocity_body_xy_yaw"] = velocity.mean((0, 1)).tolist()
        report["mean_command_xy_yaw"] = command.mean((0, 1)).tolist()
        report["tracking_rmse_xy_yaw"] = (velocity - command).square().mean((0, 1)).sqrt().tolist()
        steady_report = {
            "warmup_seconds_per_episode": steady_warmup_s,
            "sample_count": sum(value.shape[0] for value in steady_velocities),
            "mean_velocity_body_xy_yaw": None,
            "mean_command_xy_yaw": None,
            "tracking_rmse_xy_yaw": None,
        }
        if steady_velocities:
            velocity = torch.cat(steady_velocities)
            command = torch.cat(steady_commands)
            steady_report.update(
                mean_velocity_body_xy_yaw=velocity.mean(0).tolist(),
                mean_command_xy_yaw=command.mean(0).tolist(),
                tracking_rmse_xy_yaw=(velocity - command).square().mean(0).sqrt().tolist(),
            )
        report["steady_state_tracking"] = steady_report
        from .walk_posture import roll_statistics
        report["steady_state_roll"] = {
            "warmup_seconds_per_episode": steady_warmup_s,
            "sampling": "pooled_env_samples_before_control_step; warmup_restarts_after_reset",
            "sample_seconds": sum(value.numel() for value in steady_rolls) * env.step_dt,
            "sample_fraction": sum(value.numel() for value in steady_rolls) / (steps * env.num_envs),
            **roll_statistics(
                torch.cat(steady_rolls) if steady_rolls else torch.empty(0),
                torch.cat(steady_roll_rates) if steady_roll_rates else torch.empty(0),
            ),
        }
    if gait is not None:
        report["gait"] = gait.report()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("walk", "dance"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--motion-file", type=Path)
    parser.add_argument("--dance-reset-to-default-ratio", type=float,
                        help="Dance: override the saved default-pose reset probability in [0, 1]")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    terrain = parser.add_mutually_exclusive_group()
    terrain.add_argument("--flat", dest="flat", action="store_true", help="Override the source terrain with a plane")
    terrain.add_argument("--terrain", dest="flat", action="store_false", help="Use source generated terrain (default for walk and dance)")
    parser.set_defaults(flat=None)
    parser.add_argument("--terrain-height-scale", type=float,
                        help="Shared --terrain: multiply terrain heights and spawn elevations "
                             "(default: saved run value, otherwise 1; 0 is level)")
    parser.add_argument("--joint-vel-obs-scale", type=float,
                        help="Read training scale from checkpoint; dance requires recorded scale 1.0")
    parser.add_argument("--viewer", choices=("native", "viser"), default="native")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--randomized", action="store_true", help="Walking: retain training material/mass/gain/reset randomization (pushes remain disabled)")
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "YAW"), help="Walking: fixed body velocity command in m/s, m/s, rad/s")
    parser.add_argument("--report", type=Path, help="Write headless evaluation metrics as JSON")
    parser.add_argument("--export", type=Path, help="ONNX output directory")
    args = parser.parse_args(argv)
    motion_override = args.motion_file is not None
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if args.num_envs < 1 or args.steps < 1:
        parser.error("--num-envs and --steps must be positive")
    if args.report and not args.headless:
        parser.error("--report requires --headless")
    if (args.randomized or args.command is not None) and args.task != "walk":
        parser.error("--randomized and --command are only supported for walk")
    if args.command is not None and not all(math.isfinite(value) for value in args.command):
        parser.error("--command values must be finite")
    if args.device == "cpu":
        torch.set_num_threads(1)
    from .playback_config import resolve_playback_settings
    try:
        saved_settings = resolve_playback_settings(args.checkpoint, args.task, motion_file=args.motion_file)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.flat is None:
        args.flat = saved_settings["terrain"] == "flat"
    for name in ("seed", "motion_file", "dance_reset_to_default_ratio"):
        if getattr(args, name) is None:
            setattr(args, name, saved_settings[name])
    if not args.flat and args.terrain_height_scale is None:
        args.terrain_height_scale = saved_settings["terrain_height_scale"]
    try:
        validate_control_contract(args.checkpoint, task=args.task)
        joint_vel_obs_scale = resolve_joint_vel_obs_scale(
            args.checkpoint, task=args.task, requested=args.joint_vel_obs_scale,
        )
        gait_clock = resolve_gait_clock(args.checkpoint, task=args.task)
        cfg, runner_cfg = task_configs(args.task, num_envs=args.num_envs, motion_file=args.motion_file,
                                       flat=args.flat, play=True,
                                       joint_vel_obs_scale=joint_vel_obs_scale, gait_clock=gait_clock,
                                       terrain_height_scale=args.terrain_height_scale,
                                       dance_reset_to_default_ratio=args.dance_reset_to_default_ratio,
                                       **saved_settings["dance_contacts"])
    except ValueError as error:
        parser.error(str(error))
    cfg.sim.mujoco = replace(saved_settings["physics"], timestep=cfg.sim.mujoco.timestep)
    cfg.seed = runner_cfg.seed = args.seed
    from .terrain import configure_walk_terrain_seed
    configure_walk_terrain_seed(cfg)
    from .dance_terrain import configure_dance_terrain_seed
    configure_dance_terrain_seed(cfg)
    if args.randomized:
        from .common import make_events
        cfg.events = make_events("walk")
        cfg.events.pop("push", None)
        cfg.events.pop("sustained_push", None)
    if args.command is not None:
        command_cfg = cfg.commands["twist"]
        command_cfg.rel_standing_envs = 0.0
        command_cfg.rel_forward_envs = 0.0
        command_cfg.rel_lateral_envs = 0.0
        command_cfg.rel_backward_envs = 0.0
        command_cfg.heading_command = False
        command_cfg.ranges.lin_vel_x = (args.command[0], args.command[0])
        command_cfg.ranges.lin_vel_y = (args.command[1], args.command[1])
        command_cfg.ranges.ang_vel_z = (args.command[2], args.command[2])
    env = Mini3Env(cfg, device=args.device)
    try:
        if args.task == "dance":
            from .motion_contract import validate_motion_reference
            validate_motion_reference(args.checkpoint, env.command_manager.get_term("motion").motion.reference_metadata,
                                      allow_motion_override=motion_override)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
        runner = Mini3OnPolicyRunner(wrapped, asdict(runner_cfg), device=args.device, task=args.task,
                                    joint_vel_obs_scale=joint_vel_obs_scale, gait_clock=gait_clock)
        runner.load(str(args.checkpoint.resolve()), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        if args.export:
            runner.export_policy_to_onnx(str(args.export), filename="policy.onnx")
        if args.headless:
            report = evaluate(wrapped, policy, args.steps)
            report.update(checkpoint=str(args.checkpoint.resolve()), task=args.task,
                          flat=cfg.scene.terrain.terrain_type == "plane",
                          randomized=args.randomized, seed=args.seed)
            report["joint_vel_obs_scale"] = joint_vel_obs_scale
            if args.task == "walk":
                report["gait_clock"] = gait_clock
                generator = cfg.scene.terrain.terrain_generator
                report["terrain_height_scale"] = (
                    generator.patches["gravel"].height_scale
                    if cfg.scene.terrain.terrain_type == "generator" and generator is not None else None
                )
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(report, indent=2) + "\n")
            print("Evaluation complete: " + json.dumps(report, indent=2))
        else:
            from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
            viewer = NativeMujocoViewer if args.viewer == "native" else ViserPlayViewer
            viewer(wrapped, policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
