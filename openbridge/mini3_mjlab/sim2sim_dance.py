"""Native dance playback with the training motion and term-first actor contract."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import torch

from .ankle_limits import limit_reset_state
from .checkpoint import resolve_joint_vel_obs_scale
from .control import SOFT_JOINT_POS_LIMIT_FACTOR, ISAAC_JOINT_NAMES
from .domain_randomization import JOINT_VEL_OBS_SCALE
from .motion import Mini3MotionLoader, default_motion_file
from .robot import INITIAL_ROOT_HEIGHT, ROBOT_MODEL
from mjlab.sim import MujocoCfg
from .viewer_text import ViewerTextUpdater
from .sim2sim import (
    ACTION_SCALE, CONTROL_DT, KeyboardControls, NativeWalkPlayer,
    PHYSICS_DT, SlopeTerrainCfg, TrainingTerrainCfg, WalkObservation, load_actor,
)

DANCE_HISTORY_LENGTH = 5
DANCE_TERM_SIZES = (42, 3, 3, 21, 21, 21)


class DanceObservation(WalkObservation):
    """Store five oldest-first samples per term for the 555-value observation."""

    def __init__(self, delay: float) -> None:
        super().__init__(delay, joint_vel_obs_scale=JOINT_VEL_OBS_SCALE)
        self.history = np.zeros((DANCE_HISTORY_LENGTH, sum(DANCE_TERM_SIZES)), dtype=np.float32)

    def compute(self, command: np.ndarray, relative_position: np.ndarray,
                velocity: np.ndarray, last_action: np.ndarray) -> torch.Tensor:
        frame = np.concatenate((command, self.delayed_imu(), relative_position,
                                velocity * JOINT_VEL_OBS_SCALE, last_action))
        if not self.initialized:
            self.history[:] = frame
            self.initialized = True
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        terms = np.split(self.history, np.cumsum(DANCE_TERM_SIZES)[:-1], axis=1)
        return torch.from_numpy(np.concatenate([term.reshape(-1) for term in terms])[None])


class NativeDancePlayer(NativeWalkPlayer):
    """Play a dance policy and preserve observation history across clip restarts."""

    def __init__(self, actor: torch.nn.Module, motion_file: Path, *,
                 motion_start_step: int = 0, seed: int = 42,
                 motor_delay: int | None = None, imu_delay: float | None = None,
                 slope: SlopeTerrainCfg | None = None,
                 start_from_default_pos: bool = True,
                 training_terrain: TrainingTerrainCfg | None = None,
                 physics: MujocoCfg | None = None,
                 joint_limit_scale: float = 1.0, disable_self_collision: bool = False) -> None:
        self.motion_file = Path(motion_file).expanduser().resolve()
        self.motion_start_step = motion_start_step
        self.motion_cycles = 0
        self.start_from_default_pos = start_from_default_pos
        super().__init__(actor, command=(0, 0, 0), seed=seed,
                         motor_delay=motor_delay, imu_delay=imu_delay,
                         slope=slope,
                         task="dance", training_terrain=training_terrain, physics=physics,
                         joint_limit_scale=joint_limit_scale,
                         disable_self_collision=disable_self_collision)

    def _load_motion(self) -> None:
        names = tuple(self.model.joint(i).name for i in range(self.model.njnt)
                      if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE)
        self.motion = Mini3MotionLoader(self.motion_file, names, ("base_link",), "cpu")
        self.motion_reference_joint_ids = [names.index(name) for name in ISAAC_JOINT_NAMES]
        if not 0 <= self.motion_start_step < self.motion.time_step_total:
            raise ValueError(f"--motion-start-step must be in [0, {self.motion.time_step_total - 1}]")
        joints = [self.model.joint(name).id for name in ISAAC_JOINT_NAMES]
        ranges = self.model.jnt_range[joints]
        middle = ranges.mean(axis=1)
        half_range = (ranges[:, 1] - ranges[:, 0]) * (0.5 * SOFT_JOINT_POS_LIMIT_FACTOR)
        self.soft_limits = np.column_stack((middle - half_range, middle + half_range))
        self.soft_limits[~self.model.jnt_limited[joints].astype(bool)] = (-np.inf, np.inf)

    def reference_command(self) -> np.ndarray:
        ids = self.motion_reference_joint_ids
        frame = self.motion_step
        return np.concatenate((self.motion.joint_pos[frame, ids].numpy(),
                               self.motion.joint_vel[frame, ids].numpy()))

    def _write_reference_state(self) -> None:
        frame = self.motion_step
        self.data.qpos[:3] = self.motion.body_pos_w[frame, 0].numpy() + self.spawn_origin
        self.data.qpos[2] += 0.02
        self.data.qpos[3:7] = self.motion.body_quat_w[frame, 0].numpy()
        ids = self.motion_reference_joint_ids
        reference = self.motion.joint_pos[frame, ids]
        position, velocity = limit_reset_state(
            ISAAC_JOINT_NAMES, reference, self.motion.joint_vel[frame, ids],
            torch.as_tensor(self.soft_limits, dtype=reference.dtype),
        )
        self.data.qpos[self.qpos_ids] = position.numpy()
        self.data.qvel[self.qvel_ids] = velocity.numpy()
        # MuJoCo free qvel stores link-origin linear velocity in world axes and
        # angular velocity in body axes. NPZ root velocities are world COM data.
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[3:7])
        rotation = rotation.reshape(3, 3)
        angular = self.motion.body_ang_vel_w[frame, 0].numpy()
        linear = self.motion.body_lin_vel_w[frame, 0].numpy()
        self.data.qvel[:3] = linear - np.cross(angular, rotation @ self.model.body_ipos[self.base_id])
        self.data.qvel[3:6] = rotation.T @ angular
        # State teleport should not reuse contact accelerations from the old pose.
        self.data.qacc_warmstart.fill(0)
        self._physics.forward(self.data)

    def _foot_collision_vertices(self) -> np.ndarray:
        """Current world vertices of the actual develop_v2 collision feet."""
        points = []
        for side in ("left", "right"):
            body_id = self.model.body(f"{side}_ankle_roll_link").id
            geom_ids = np.flatnonzero(
                (self.model.geom_bodyid == body_id)
                & ((self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0))
            )
            if not len(geom_ids):
                raise ValueError(f"No collision geometry on {side} foot")
            for geom_id in geom_ids:
                if self.model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                    raise ValueError("Default dance startup expects develop_v2 mesh collision feet")
                mesh_id = self.model.geom_dataid[geom_id]
                start = self.model.mesh_vertadr[mesh_id]
                count = self.model.mesh_vertnum[mesh_id]
                local = self.model.mesh_vert[start:start + count]
                rotation = self.data.geom_xmat[geom_id].reshape(3, 3)
                points.append(local @ rotation.T + self.data.geom_xpos[geom_id])
        return np.concatenate(points)

    def _write_default_state(self) -> None:
        frame = self.motion_step
        self.data.qpos[:3] = self.spawn_origin + (0, 0, INITIAL_ROOT_HEIGHT)
        self.data.qpos[:2] += self.motion.body_pos_w[frame, 0, :2].numpy()
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.motion.body_quat_w[frame, 0].numpy().astype(float))
        yaw = np.arctan2(rotation[3], rotation[0])
        self.data.qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        self.data.qpos[self.qpos_ids] = self.default_position
        self.data.qvel.fill(0)
        self._physics.forward(self.data)

        # Allow 5 mm clearance at the lowest support vertex.
        offset = -np.inf
        group = np.array((1, 0, 0, 0, 0, 0), dtype=np.uint8)
        for vertex in self._foot_collision_vertices():
            ray_origin = vertex.copy()
            ray_origin[2] = max(2.0, ray_origin[2] + 1.0)
            distance = mujoco.mj_ray(
                self.model, self.data, ray_origin, np.array((0.0, 0.0, -1.0)),
                group, 1, -1, np.zeros(1, dtype=np.int32),
            )
            if distance < 0:
                raise ValueError("No terrain surface below the default dance stance")
            ground_z = ray_origin[2] - distance
            offset = max(offset, ground_z + 0.005 - vertex[2])
        self.data.qpos[2] += offset
        self.data.qacc_warmstart.fill(0)
        self._physics.forward(self.data)

    def reset(self) -> None:
        if not hasattr(self, "motion"):
            self._load_motion()
        # This resets motors, delays and time; replace only the walk initial
        # pose/observation with the dance reference before the first action.
        super().reset()
        self.motion_step = self.motion_start_step
        if self.start_from_default_pos:
            self._write_default_state()
        else:
            self._write_reference_state()
        self.observations = DanceObservation(self.imu_delay_s)
        self.observations.reset(self.current_imu())
        self._observe()

    def _observe(self) -> None:
        position, velocity = self.policy_joint_state()
        self.observation = self.observations.compute(
            self.reference_command(), position - self.default_position, velocity, self.last_action,
        )

    def set_command(self, command: np.ndarray) -> None:
        raise ValueError("Dance commands come from --motion-file; velocity commands are walk-only")

    @torch.inference_mode()
    def step(self) -> None:
        action = self.actor(self.observation).detach().cpu().numpy()[0]
        if action.shape != self.last_action.shape or not np.isfinite(action).all():
            raise FloatingPointError("Policy produced invalid actions")
        self.last_action[:] = action
        self._advance_physics(self.default_position + ACTION_SCALE * action)
        self.motion_step += 1
        if self.motion_step >= self.motion.time_step_total:
            self.motion_step = self.motion_start_step
            self.motion_cycles += 1
            self._write_reference_state()
        self._observe()


def run_dance(args: argparse.Namespace) -> None:
    """The dance branch of mini3-sim2sim; uses native CPU physics in both UIs."""
    if (args.vx, args.vy, args.yaw_rate) != (0.3, 0.0, 0.0):
        raise ValueError("--vx, --vy and --yaw-rate are walk-only; dance commands come from the motion")
    resolve_joint_vel_obs_scale(args.checkpoint, task="dance", requested=args.joint_vel_obs_scale)
    slope = None
    if args.terrain == "slope":
        rng = np.random.default_rng(args.seed)
        angle = float(rng.uniform(args.slope_angle_deg, args.slope_angle_deg))
        length = float(rng.uniform(1, 3)) if args.slope_length is None else args.slope_length
        slope = SlopeTerrainCfg(angle, length, args.slope_start_x, args.slope_width, args.slope_platform_length)
    player = NativeDancePlayer(
        load_actor(args.checkpoint, task="dance"), args.motion_file or default_motion_file(),
        motion_start_step=args.motion_start_step, seed=args.seed,
        motor_delay=args.motor_delay, imu_delay=args.imu_delay,
        slope=slope,
        start_from_default_pos=args.start_from_default_pos is not False,
        training_terrain=(TrainingTerrainCfg(seed=args.seed, patch=tuple(args.terrain_patch) if args.terrain_patch else None,
                                            height_scale=args.terrain_height_scale if args.terrain_height_scale is not None else 1.0,
                                            task="dance")
                          if args.terrain == "training" else None), physics=args.physics,
        joint_limit_scale=args.joint_limit_scale,
        disable_self_collision=args.disable_self_collision,
    )
    from .motion_contract import validate_motion_reference
    validate_motion_reference(args.checkpoint, player.motion.reference_metadata,
                              allow_motion_override=getattr(args, "motion_override", False))
    print(f"Native MuJoCo dance playback on {args.terrain} terrain.", flush=True)
    print(f"Joint limit scale: {args.joint_limit_scale:g}; "
          f"self-collision: {'disabled' if args.disable_self_collision else 'enabled'}.", flush=True)
    print(f"Motion: {player.motion_file}, {player.motion.time_step_total} frames; start={player.motion_start_step}; "
          "555 observations (term-first history), 21 unclipped actions.", flush=True)
    print("No training randomization or episode timeout; clip end returns to the start frame, preserving histories.", flush=True)
    if not args.headless:
        print("R/0: reset motion and robot; F: toggle camera follow.", flush=True)
    video = None
    if args.video is not None:
        from .sim2sim_video import PlaybackVideoWriter
        video = PlaybackVideoWriter(
            player.model, args.video, trackbody_id=player.base_id,
            fps=1.0 / CONTROL_DT, show_collision=args.show_collision,
        )
        print(f"Recording headless video to {video.path} at {1.0 / CONTROL_DT:g} Hz.", flush=True)
    keys: SimpleQueue[int] = SimpleQueue()
    controls = KeyboardControls(np.zeros(3))
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as native_viewer
        context = native_viewer.launch_passive(player.model, player.data, key_callback=keys.put,
                                             show_left_ui=False, show_right_ui=False)
    steps = resets = falls = 0
    was_fallen = False
    first_fall = None
    minimum_height = float(player.data.xpos[player.base_id, 2])
    joint_squared_error = np.zeros(21)
    text_updater = None
    started = time.perf_counter()
    try:
        with context as viewer:
            if viewer is not None:
                text_updater = ViewerTextUpdater(viewer)
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.0, 135, -15
            while steps < args.steps if args.headless else viewer.is_running():
                frame_started = time.perf_counter()
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key in (ord("R"), ord("r"), ord("0"), 320, ord("F"), ord("f")):
                        controls.handle_key(key)
                if controls.reset_requested:
                    player.reset()
                    controls.reset_requested = False
                    resets += 1
                    was_fallen = False
                player.step()
                steps += 1
                if video is not None:
                    video.capture(player.data)
                position, _ = player.policy_joint_state()
                joint_squared_error += (position - player.reference_command()[:21]) ** 2
                height = float(player.data.xpos[player.base_id, 2])
                minimum_height = min(minimum_height, height)
                fallen = player.fallen()
                if fallen and not was_fallen:
                    falls += 1
                    first_fall = steps * CONTROL_DT if first_fall is None else first_fall
                    print(f"Fall detected at t={steps * CONTROL_DT:.2f}s, motion frame={player.motion_step}", flush=True)
                was_fallen = fallen
                if fallen and args.reset_on_fall:
                    player.reset()
                    resets += 1
                    was_fallen = False
                if viewer is not None:
                    with viewer.lock():
                        viewer.opt.geomgroup[0] = viewer.opt.geomgroup[2] = 1
                        viewer.opt.geomgroup[1] = int(args.show_collision)
                        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 0
                        viewer.cam.type = (mujoco.mjtCamera.mjCAMERA_TRACKING if controls.follow_camera
                                           else mujoco.mjtCamera.mjCAMERA_FREE)
                        viewer.cam.trackbodyid = player.base_id if controls.follow_camera else -1
                    text_updater.publish((
                        mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "Dance reference frame\nMotion cycles\nR/0 reset | F follow",
                        f"{player.motion_step} / {player.motion.time_step_total - 1}\n{player.motion_cycles}\n"
                        f"Follow: {'on' if controls.follow_camera else 'off'}",
                    ))
                    viewer.sync()
                    remaining = CONTROL_DT / args.speed - (time.perf_counter() - frame_started)
                    if remaining > 0:
                        time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        if text_updater is not None:
            text_updater.close()
        if video is not None:
            video.close()
            print(f"Video: {video.path} ({video.frames} frames)", flush=True)
    elapsed = time.perf_counter() - started
    rmse = np.sqrt(joint_squared_error / max(steps, 1))
    print(f"Native dance playback: {steps} steps, {steps * CONTROL_DT:.2f}s simulated in {elapsed:.2f}s; "
          f"motion cycles={player.motion_cycles}, falls={falls}, resets={resets}, joint RMSE={np.sqrt(np.mean(rmse ** 2)):.4f} rad.", flush=True)
    if args.report:
        report = {
            "task": "dance", "checkpoint": str(args.checkpoint.resolve()),
            "backend": "native_mujoco_cpu", "mujoco_version": mujoco.__version__,
            "physics": asdict(player.physics_cfg),
            "robot_model": ROBOT_MODEL, "start_from_default_pos": player.start_from_default_pos,
            "startup_foot_clearance_m": 0.005 if player.start_from_default_pos else None,
            "motion_reference": player.motion.reference_metadata, "training_terrain": player.training_terrain,
            "joint_limit_scale": player.joint_limit_scale,
            "policy_joint_names": list(ISAAC_JOINT_NAMES),
            "effective_integrator": mujoco.mjtIntegrator(player.model.opt.integrator).name.removeprefix("mjINT_").lower(),
            "terrain": args.terrain, "randomization": False, "observation_noise": False,
            "motion_file": str(player.motion_file), "motion_frames": player.motion.time_step_total,
            "motion_start_step": player.motion_start_step, "motion_final_step": player.motion_step,
            "motion_cycles": player.motion_cycles, "clip_end_preserves_history": True,
            "observation_size": 555, "history_length": DANCE_HISTORY_LENGTH,
            "history_order": "term_first_oldest_to_newest", "joint_vel_obs_scale": JOINT_VEL_OBS_SCALE,
            "raw_action_clip": None, "physics_dt": player.model.opt.timestep,
            "motor_dt": PHYSICS_DT, "control_dt": CONTROL_DT,
            "motor_delay_override_steps": args.motor_delay, "imu_delay_override_s": args.imu_delay,
            "imu_delay_s": player.imu_delay_s,
            "motor_delay_steps_by_policy_joint": player.target_lags.tolist(),
            "seed": args.seed, "headless": args.headless,
            "video": video.report() if video is not None else None, "steps": steps,
            "simulated_seconds": steps * CONTROL_DT, "wall_seconds": elapsed,
            "realtime_factor": steps * CONTROL_DT / max(elapsed, 1e-9),
            "reset_on_fall": args.reset_on_fall, "falls": falls, "resets": resets,
            "fall_criterion": player.fall_criterion,
            "first_fall_seconds": first_fall, "minimum_base_height_m": minimum_height,
            "joint_tracking_rmse_rad": dict(zip(ISAAC_JOINT_NAMES, rmse.tolist(), strict=True)),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")
