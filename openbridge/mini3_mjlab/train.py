"""Train Mini3 walking and dance policies on mjlab."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re


def normalize_run_name(run_name: str, device: str, visible_devices: str | None) -> str:
    """Tag CUDA runs with the selected host GPU, not the remapped CUDA index."""
    if not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        return run_name or "cpu"
    logical_gpu = int(device.split(":")[1]) if ":" in device else 0
    gpu = logical_gpu
    if visible_devices is not None:
        devices = [value.strip() for value in visible_devices.split(",")]
        if logical_gpu >= len(devices) or not devices[logical_gpu] or devices[logical_gpu] == "-1":
            raise ValueError(f"{device} is not available in CUDA_VISIBLE_DEVICES={visible_devices!r}")
        selected = devices[logical_gpu]
        gpu = int(selected) if re.fullmatch(r"[0-9]+", selected) else None
    tags = re.findall(r"(?:^|_)(?:g|gpu)([0-9]+)(?=_|$)", run_name)
    if len(tags) > 1:
        raise ValueError("--run-name must contain at most one GPU tag (_gN or _gpuN)")
    if tags:
        return run_name
    if gpu is None:
        raise ValueError("CUDA_VISIBLE_DEVICES uses UUID/MIG IDs; include the host GPU tag in --run-name, e.g. walk_g3")
    return f"{run_name}_g{gpu}" if run_name else f"g{gpu}"


def task_configs(task, *, num_envs, motion_file=None, flat: bool | None = None, play=False,
                 joint_vel_obs_scale: float | None = None,
                 shoulder_forward_offset: float | None = None,
                 shoulder_follow_gain: float | None = None,
                 lateral_command_fraction: float | None = None,
                 lateral_speed_range: tuple[float, float] | None = None,
                 forward_command_fraction: float | None = None,
                 backward_command_fraction: float | None = None,
                 forward_pitch_deg: float = 0.0, gait_clock: dict | None = None,
                 terrain_height_scale: float | None = None,
                 dance_reset_to_default_ratio: float | None = None,
                 allow_elbow_contact: bool | None = None, allow_hip_yaw_contact: bool | None = None,
                 dance_foot_clearance_m: float | None = None, dance_swing_reference_height_m: float | None = None,
                 dance_contact_window_s: float | None = None):
    """Build the task configuration using the resolved policy clock."""
    if task == "walk":
        from .walk import (
            DEFAULT_FORWARD_COMMAND_FRACTION, DEFAULT_LATERAL_COMMAND_FRACTION,
            DEFAULT_LATERAL_SPEED_RANGE, DEFAULT_BACKWARD_COMMAND_FRACTION,
            DEFAULT_SHOULDER_FORWARD_OFFSET,
        )
        if shoulder_forward_offset is None:
            shoulder_forward_offset = DEFAULT_SHOULDER_FORWARD_OFFSET
        if lateral_command_fraction is None:
            lateral_command_fraction = DEFAULT_LATERAL_COMMAND_FRACTION
        if lateral_speed_range is None:
            lateral_speed_range = DEFAULT_LATERAL_SPEED_RANGE
        if forward_command_fraction is None:
            forward_command_fraction = DEFAULT_FORWARD_COMMAND_FRACTION
        if backward_command_fraction is None:
            backward_command_fraction = DEFAULT_BACKWARD_COMMAND_FRACTION
    else:
        if shoulder_forward_offset is None:
            shoulder_forward_offset = 0.0
        if lateral_command_fraction is None:
            lateral_command_fraction = 0.0
        if forward_command_fraction is None:
            forward_command_fraction = 0.0
        if backward_command_fraction is None:
            backward_command_fraction = 0.0
    if task != "walk" and forward_pitch_deg != 0:
        raise ValueError("--forward-pitch-deg is only supported for walk")
    if task != "walk" and lateral_speed_range is not None:
        raise ValueError("--lateral-speed-range is only supported for walk")
    if task != "walk" and shoulder_follow_gain is not None:
        raise ValueError("--shoulder-follow-gain is only supported for walk")
    if task != "walk" and gait_clock is not None:
        raise ValueError("Gait clock is only supported for walk")
    if task != "walk" and (shoulder_forward_offset != 0 or lateral_command_fraction != 0
                           or forward_command_fraction != 0 or backward_command_fraction != 0):
        raise ValueError("Shoulder and command-sampling tuning is only supported for walk")
    if task != "dance" and dance_reset_to_default_ratio is not None:
        raise ValueError("--dance-reset-to-default-ratio is only supported for dance")
    if task != "dance" and any(value is not None for value in (
        allow_elbow_contact, allow_hip_yaw_contact, dance_foot_clearance_m,
        dance_swing_reference_height_m, dance_contact_window_s,
    )):
        raise ValueError("Dance contact options require --task dance")
    if task == "dance" and joint_vel_obs_scale not in (None, 1.0):
        raise ValueError("Dance requires --joint-vel-obs-scale=1.0")
    if flat is None:
        flat = False
    if task == "walk":
        from .walk import make_walk_env_cfg, make_walk_runner_cfg
        from .walk_mdp import TRAINING_JOINT_VEL_OBS_SCALE
        if joint_vel_obs_scale is None:
            joint_vel_obs_scale = TRAINING_JOINT_VEL_OBS_SCALE
        env = make_walk_env_cfg(
            play=play, num_envs=num_envs, flat=flat, joint_vel_obs_scale=joint_vel_obs_scale,
            shoulder_forward_offset=shoulder_forward_offset, lateral_command_fraction=lateral_command_fraction,
            shoulder_follow_gain=shoulder_follow_gain,
            lateral_speed_range=lateral_speed_range,
            forward_command_fraction=forward_command_fraction,
            backward_command_fraction=backward_command_fraction,
            forward_pitch_deg=forward_pitch_deg,
            gait_clock=gait_clock,
        )
        runner = make_walk_runner_cfg(gait_clock=gait_clock)
    elif task == "dance":
        from .dance import make_dance_env_cfg, make_dance_runner_cfg
        from .playback_config import resolve_dance_reset_ratio
        env = make_dance_env_cfg(
            play=play, num_envs=num_envs, motion_file=motion_file, use_terrain=not flat,
            reset_to_default_ratio=resolve_dance_reset_ratio(requested=dance_reset_to_default_ratio),
            allow_elbow_contact=allow_elbow_contact, allow_hip_yaw_contact=allow_hip_yaw_contact,
            foot_clearance_m=dance_foot_clearance_m, swing_reference_height_m=dance_swing_reference_height_m,
            contact_window_s=dance_contact_window_s,
        )
        runner = make_dance_runner_cfg()
    else:
        raise ValueError(f"Unknown task: {task}")
    from .terrain import configure_walk_terrain_height_scale
    configure_walk_terrain_height_scale(env, terrain_height_scale)
    return env, runner


def serializable(value):
    if is_dataclass(value):
        return serializable(asdict(value))
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if callable(value):
        return f"{value.__module__}:{value.__qualname__}"
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def apply_reward_weights(env_cfg, overrides: list[str]) -> None:
    """Apply explicit experiment weights while retaining unselected defaults."""
    weights: dict[str, float] = {}
    for override in overrides:
        name, separator, value = override.partition("=")
        if not separator or name not in env_cfg.rewards:
            raise ValueError(
                f"Invalid --reward-weight {override!r}; use NAME=VALUE with NAME in "
                + ", ".join(sorted(env_cfg.rewards))
            )
        if name in weights:
            raise ValueError(f"Duplicate --reward-weight for {name}")
        try:
            weight = float(value)
        except ValueError as error:
            raise ValueError(f"--reward-weight {name} must be a finite number") from error
        if not math.isfinite(weight):
            raise ValueError(f"--reward-weight {name} must be a finite number")
        weights[name] = weight
    for name, weight in weights.items():
        env_cfg.rewards[name].weight = weight
    if "gait_sole_clearance" in env_cfg.rewards:
        from .walk_clearance import configure_sole_clearance_sensor
        configure_sole_clearance_sensor(env_cfg)
    if "head_ground_contact" in env_cfg.rewards:
        from .dance_contact import configure_dance_contact_rewards
        configure_dance_contact_rewards(env_cfg)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("walk", "dance"), required=True)
    parser.add_argument("--num-envs", "--num_envs", type=int, default=8192)
    parser.add_argument("--max-iterations", "--max_iterations", type=int)
    parser.add_argument("--motion-file", type=Path, help="50 Hz Mini3 NPZ (dance only)")
    parser.add_argument("--allow-elbow-contact", action=argparse.BooleanOptionalAction,
                        help="Exclude elbow support from the dance ground contact penalty")
    parser.add_argument("--allow-hip-yaw-contact", action=argparse.BooleanOptionalAction,
                        help="Exclude hip yaw support from the dance ground contact penalty")
    parser.add_argument("--dance-foot-clearance-m", type=float, help="Target foot clearance during swing")
    parser.add_argument("--dance-swing-reference-height-m", type=float, help="Reference height for full swing")
    parser.add_argument("--dance-contact-window-s", type=float, help="Window for repeated foot contacts")
    parser.add_argument("--dance-reset-to-default-ratio", type=float,
                        help="Dance: default-pose reset probability in [0, 1]; new runs use 0.2, resume restores the saved value")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", "--run_name", default="", help="Run label; CUDA runs automatically append _g<host GPU> if missing")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/rsl_rl"))
    parser.add_argument("--checkpoint", type=Path, help="Resume an mjlab checkpoint")
    terrain = parser.add_mutually_exclusive_group()
    terrain.add_argument("--flat", dest="flat", action="store_true", help="Override the source terrain with a plane")
    terrain.add_argument("--terrain", dest="flat", action="store_false", help="Use the task's source generated terrain (default for walk and dance)")
    parser.add_argument("--keep-checkpoints", type=int, default=2, help="Keep this many highest-iteration checkpoints; 0 keeps all (default 2)")
    parser.set_defaults(flat=None)
    parser.add_argument("--terrain-height-scale", type=float,
                        help="Shared --terrain: multiply sampled heights (default 1; 0 preserves the height-field grid and collision path with zero relief)")
    parser.add_argument("--joint-vel-obs-scale", type=float,
                        help="Actor joint velocity observation scale (also walk critic); new runs default to 1.0, dance requires 1.0; walk resume restores its saved value")
    parser.add_argument("--shoulder-forward-offset", type=float,
                        help="Walk: move the moving-arm reward center forward by this many radians (positive means negative shoulder pitch; default 0.1)")
    parser.add_argument("--shoulder-follow-gain", type=float,
                        help="Walk: bounded hip-to-shoulder swing gain in [0, 1] (default 0.6); changes the reward target, not action scaling")
    parser.add_argument("--lateral-command-fraction", type=float,
                        help="Walk: fraction of non-standing commands dedicated to pure left/right motion, in [0, 1] (default 0.1)")
    parser.add_argument("--lateral-speed-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Walk: positive pure lateral speed magnitudes in m/s, with left/right equally likely; also limit mixed-command vy to +/-MAX (default 0.1 0.4)")
    parser.add_argument("--forward-command-fraction", type=float,
                        help="Walk: fraction of non-standing commands dedicated to straight forward motion; half sample 0.1-0.5, half 0.5-0.8 m/s (default 0.5)")
    parser.add_argument("--backward-command-fraction", type=float,
                        help="Walk: fraction of non-standing commands dedicated to straight backward motion, -0.5 to -0.1 m/s (default 0.1)")
    parser.add_argument("--forward-pitch-deg", type=float,
                        help="Walk: desired forward base lean in degrees, in [0, 15], standing and moving; shifts pitch/flat/upward reward targets (default 0)")
    parser.add_argument("--gait-period-s", type=float,
                        help="Walk: full stride period in [0.3, 2.0] seconds (new-run default 0.6); 0 disables; resume restores saved clock")
    parser.add_argument("--gait-duty-factor", type=float,
                        help="Walk: stance fraction per leg in [0.5, 0.8], default 0.65; can override the default enabled gait period")
    parser.add_argument("--gait-phase-offset", type=float,
                        help="Walk: right-minus-left phase in cycles, default 0.5; require [1-duty, duty]; asymmetric values disable PPO reflection")
    parser.add_argument("--dry-run", action="store_true", help="Validate task/motion/model configuration without simulation")
    parser.add_argument("--dump-config", type=Path)
    parser.add_argument("--smoke-test", type=int, metavar="STEPS", help="Run finite random-action steps without PPO")
    parser.add_argument("--init-std", "--init_std", type=float, help="Override Gaussian policy initial std")
    parser.add_argument("--learning-rate", "--learning_rate", "--lr", type=float, help="Override PPO learning rate")
    parser.add_argument("--entropy-coef", "--entropy_coef", type=float, help="Override PPO entropy coefficient")
    parser.add_argument("--solver-iterations", "--solver_iterations", type=int, help="Override MuJoCo solver iterations")
    parser.add_argument("--ls-iterations", "--ls_iterations", type=int, help="Override MuJoCo line-search iterations")
    parser.add_argument("--termination-penalty", "--termination_penalty", type=float, help="Override the termination penalty weight")
    parser.add_argument("--reward-weight", action="append", default=[], metavar="NAME=VALUE",
                        help="Override a reward weight; repeat for multiple terms (recorded in config.json)")
    parser.add_argument("--nan-guard", "--nan_guard", action="store_true", help="Dump pre-NaN sim states to help locate blow-ups")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    motion_override = args.motion_file is not None
    if args.num_envs < 1 or (args.max_iterations is not None and args.max_iterations < 1):
        parser.error("Environment and iteration counts must be positive")
    if args.smoke_test is not None and args.smoke_test < 1:
        parser.error("--smoke-test must be positive")
    if args.motion_file is not None and args.task != "dance":
        parser.error("--motion-file is only valid for dance")
    if args.dance_reset_to_default_ratio is not None and args.task != "dance":
        parser.error("--dance-reset-to-default-ratio is only valid for dance")
    for option in ("shoulder_forward_offset", "shoulder_follow_gain", "lateral_command_fraction", "lateral_speed_range", "forward_command_fraction",
                   "backward_command_fraction", "forward_pitch_deg",
                   "gait_period_s", "gait_duty_factor", "gait_phase_offset"):
        if getattr(args, option) is not None and args.task != "walk":
            parser.error(f"--{option.replace('_', '-')} is only valid for walk")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    try:
        run_name = normalize_run_name(args.run_name, args.device, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as error:
        parser.error(str(error))

    import torch
    from .checkpoint import resolve_gait_clock, resolve_joint_vel_obs_scale, validate_control_contract
    from .playback_config import DANCE_CONTACT_OPTIONS, resolve_dance_reset_ratio, resolve_playback_settings
    from .robot import MJCF_PATH, ROBOT_MODEL

    if args.device == "cpu":
        torch.set_num_threads(1)
    if args.keep_checkpoints < 0:
        parser.error("--keep-checkpoints must be >= 0")
    try:
        validate_control_contract(args.checkpoint, task=args.task)
        joint_vel_obs_scale = resolve_joint_vel_obs_scale(
            args.checkpoint, task=args.task, requested=args.joint_vel_obs_scale,
        )
        requested_gait = {
            key: value for key, value in (("period_s", args.gait_period_s),
                                         ("duty_factor", args.gait_duty_factor),
                                         ("phase_offset", args.gait_phase_offset))
            if value is not None
        }
        # An explicitly disabled clock must not inherit the enabled duty/phase defaults.
        if args.task == "walk" and args.checkpoint is None and args.gait_period_s != 0:
            from .walk import DEFAULT_TRAINING_GAIT_CLOCK
            requested_gait = DEFAULT_TRAINING_GAIT_CLOCK | requested_gait
        gait_clock = resolve_gait_clock(args.checkpoint, task=args.task, requested=requested_gait or None)
        if gait_clock is None and (args.gait_duty_factor is not None or args.gait_phase_offset is not None):
            raise ValueError("--gait-duty-factor and --gait-phase-offset require an enabled --gait-period-s")
        contact_options = {k: getattr(args, k) for k in DANCE_CONTACT_OPTIONS if getattr(args, k) is not None}
        if args.task == "dance":
            args.dance_reset_to_default_ratio = resolve_dance_reset_ratio(
                args.checkpoint, args.dance_reset_to_default_ratio,
            )
            if args.checkpoint is not None:
                saved_settings = resolve_playback_settings(args.checkpoint, "dance", motion_file=args.motion_file)
                if args.motion_file is None:
                    args.motion_file = saved_settings["motion_file"]
                contact_options = saved_settings["dance_contacts"] | contact_options
        env_cfg, runner_cfg = task_configs(
            args.task, num_envs=args.num_envs, motion_file=args.motion_file, flat=args.flat,
            joint_vel_obs_scale=joint_vel_obs_scale,
            shoulder_forward_offset=args.shoulder_forward_offset,
            shoulder_follow_gain=args.shoulder_follow_gain,
            lateral_command_fraction=args.lateral_command_fraction,
            lateral_speed_range=tuple(args.lateral_speed_range) if args.lateral_speed_range is not None else None,
            forward_command_fraction=args.forward_command_fraction,
            backward_command_fraction=args.backward_command_fraction,
            forward_pitch_deg=args.forward_pitch_deg if args.forward_pitch_deg is not None else 0.0,
            gait_clock=gait_clock,
            terrain_height_scale=args.terrain_height_scale,
            dance_reset_to_default_ratio=args.dance_reset_to_default_ratio,
            **contact_options,
        )
    except ValueError as error:
        parser.error(str(error))
    env_cfg.seed = runner_cfg.seed = args.seed
    from .terrain import configure_walk_terrain_seed
    from .dance_terrain import configure_dance_terrain_seed
    configure_walk_terrain_seed(env_cfg)
    configure_dance_terrain_seed(env_cfg)
    runner_cfg.run_name = run_name
    if args.max_iterations is not None:
        runner_cfg.max_iterations = args.max_iterations
    if args.init_std is not None:
        if runner_cfg.actor.distribution_cfg is None:
            parser.error("--init-std requires a stochastic actor distribution")
        runner_cfg.actor.distribution_cfg["init_std"] = args.init_std
    if args.learning_rate is not None:
        runner_cfg.algorithm.learning_rate = args.learning_rate
    if args.entropy_coef is not None:
        runner_cfg.algorithm.entropy_coef = args.entropy_coef
    if args.solver_iterations is not None:
        env_cfg.sim.mujoco.iterations = args.solver_iterations
    if args.ls_iterations is not None:
        env_cfg.sim.mujoco.ls_iterations = args.ls_iterations
    if args.termination_penalty is not None:
        if "termination_penalty" not in env_cfg.rewards:
            parser.error("--termination-penalty requires a termination_penalty reward")
        env_cfg.rewards["termination_penalty"].weight = args.termination_penalty
    try:
        if args.termination_penalty is not None and any(
            value.partition("=")[0] == "termination_penalty" for value in args.reward_weight
        ):
            raise ValueError("Use either --termination-penalty or --reward-weight termination_penalty=VALUE")
        apply_reward_weights(env_cfg, args.reward_weight)
        if args.task == "walk" and gait_clock is None:
            from .walk_phase import PHASE_REWARD_WEIGHTS
            if any(env_cfg.rewards[name].weight != 0 for name in PHASE_REWARD_WEIGHTS):
                raise ValueError("Nonzero gait phase reward weights require --gait-period-s > 0")
    except ValueError as error:
        parser.error(str(error))
    if args.nan_guard:
        env_cfg.sim.nan_guard.enabled = True
    from .policy_export import policy_contract
    metadata = {
        "task": args.task,
        "env": serializable(env_cfg),
        "runner": serializable(runner_cfg),
        "policy_contract": policy_contract(args.task, joint_vel_obs_scale, gait_clock=gait_clock),
        "checkpoint_retention": {"keep": args.keep_checkpoints},
    }
    if gait_clock is not None:
        metadata["gait_clock"] = gait_clock
    model = env_cfg.scene.entities["robot"].build().spec.compile()
    metadata["model"] = {
        "robot_model": ROBOT_MODEL, "sha256": metadata["policy_contract"]["model_sha256"],
        "nq": model.nq, "nv": model.nv, "nu": model.nu,
    }
    if args.task == "dance":
        metadata["dance_contacts"] = contact_options
        from .motion import Mini3MotionLoader, TRACKING_BODY_NAMES
        from .robot import JOINT_NAMES
        motion_path = Path(env_cfg.commands["motion"].motion_file)
        motion = Mini3MotionLoader(
            motion_path, JOINT_NAMES, TRACKING_BODY_NAMES, device="cpu",
            step_dt=env_cfg.sim.mujoco.timestep * env_cfg.decimation,
        )
        from .motion_contract import validate_motion_reference
        validate_motion_reference(args.checkpoint, motion.reference_metadata,
                                  allow_motion_override=motion_override)
        metadata["policy_contract"]["motion_reference"] = motion.reference_metadata
        metadata["motion"] = {
            "path": str(motion_path.resolve()),
            "sha256": hashlib.sha256(motion_path.read_bytes()).hexdigest(),
            "frames": motion.time_step_total,
        }
    if args.dump_config:
        args.dump_config.parent.mkdir(parents=True, exist_ok=True)
        args.dump_config.write_text(json.dumps(metadata, indent=2) + "\n")
    if args.dry_run:
        print(json.dumps({"task": args.task, "num_envs": args.num_envs, "dt": env_cfg.sim.mujoco.timestep,
                          "decimation": env_cfg.decimation, "rewards": len(env_cfg.rewards),
                          "iterations": runner_cfg.max_iterations, "run_name": runner_cfg.run_name, "model": metadata["model"],
                          "joint_vel_obs_scale": joint_vel_obs_scale,
                          "gait_clock": gait_clock,
                          "motion": metadata.get("motion")}, indent=2))
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu --num-envs 2 --flat --smoke-test 5 for a local smoke test.")

    print(f"Model: {MJCF_PATH.name}", flush=True)

    from .common import Mini3Env
    from mjlab.rl import RslRlVecEnvWrapper
    from .runner import Mini3OnPolicyRunner

    env = Mini3Env(env_cfg, device=args.device)
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg.clip_actions)
        if args.smoke_test is not None:
            obs = wrapped.get_observations()
            with torch.inference_mode():
                for _ in range(args.smoke_test):
                    actions = torch.randn(args.num_envs, wrapped.num_actions, device=args.device) * 0.05
                    obs, reward, _, _ = wrapped.step(actions)
                    if not torch.isfinite(reward).all() or not all(torch.isfinite(v).all() for v in obs.values()):
                        raise FloatingPointError("Non-finite reward or observation during smoke test")
            print(f"SMOKE PASS: {args.task}, {args.smoke_test} steps, "
                  f"actor={tuple(obs['actor'].shape)}, critic={tuple(obs['critic'].shape)}")
            return
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        name += "_" + runner_cfg.run_name
        run_dir = args.log_dir.expanduser().resolve() / runner_cfg.experiment_name / name
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        runner = Mini3OnPolicyRunner(
            wrapped, asdict(runner_cfg), str(run_dir), device=args.device, task=args.task,
            joint_vel_obs_scale=joint_vel_obs_scale, gait_clock=gait_clock,
            keep_checkpoints=args.keep_checkpoints,
        )
        if args.checkpoint:
            runner.load(str(args.checkpoint.resolve()), map_location=args.device)
        runner.learn(num_learning_iterations=runner_cfg.max_iterations, init_at_random_ep_len=True)
        print(f"Training output: {run_dir}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
