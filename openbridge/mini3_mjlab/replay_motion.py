"""Display the stored dance reference directly, without a policy or integration."""

from __future__ import annotations

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import torch

from .motion import ISAAC_BODY_NAMES, ISAAC_JOINT_NAMES, Mini3MotionLoader, default_motion_file
from .sim2sim import make_native_model
from .viewer_text import ViewerTextUpdater


class MotionReplay:
    """Set the model state directly from each motion frame."""

    def __init__(self, motion_file: Path, start_frame: int = 0) -> None:
        self.motion = Mini3MotionLoader(motion_file, ISAAC_JOINT_NAMES, ISAAC_BODY_NAMES, "cpu")
        self.model = make_native_model(task="dance")
        self.data = mujoco.MjData(self.model)
        self.base_id = self.model.body("base_link").id
        self.qpos_ids = [self.model.joint(name).qposadr[0] for name in ISAAC_JOINT_NAMES]
        self.qvel_ids = [self.model.joint(name).dofadr[0] for name in ISAAC_JOINT_NAMES]
        self.start_frame = start_frame
        self.paused = False
        self.follow_camera = True
        self.set_frame(start_frame)

    def set_frame(self, frame: int) -> None:
        if not 0 <= frame < self.motion.time_step_total:
            raise ValueError(f"Frame must be in [0, {self.motion.time_step_total - 1}]")
        self.frame = frame
        self.data.qpos[:3] = self.motion.body_pos_w[frame, 0].numpy()
        self.data.qpos[3:7] = self.motion.body_quat_w[frame, 0].numpy()
        self.data.qpos[self.qpos_ids] = self.motion.joint_pos[frame].numpy()
        self.data.qvel[self.qvel_ids] = self.motion.joint_vel[frame].numpy()
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, self.data.qpos[3:7])
        rotation = rotation.reshape(3, 3)
        angular = self.motion.body_ang_vel_w[frame, 0].numpy()
        self.data.qvel[:3] = self.motion.body_lin_vel_w[frame, 0].numpy() - np.cross(
            angular, rotation @ self.model.body_ipos[self.base_id],
        )
        self.data.qvel[3:6] = rotation.T @ angular
        self.data.qacc_warmstart.fill(0)
        self.data.time = frame / self.motion.fps
        mujoco.mj_forward(self.model, self.data)

    def advance(self, delta: int = 1) -> None:
        self.set_frame((self.frame + delta) % self.motion.time_step_total)

    def handle_key(self, key: int) -> None:
        if key == ord(" "):
            self.paused = not self.paused
        elif key in (262, 263):  # GLFW right / left arrow.
            self.paused = True
            self.advance(1 if key == 262 else -1)
        elif key in (ord("R"), ord("r")):
            self.set_frame(self.start_frame)
        elif key in (ord("F"), ord("f")):
            self.follow_camera = not self.follow_camera


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", type=Path, default=default_motion_file())
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--paused", action="store_true", help="Start paused for frame inspection")
    parser.add_argument("--show-collision", action="store_true", help="Show the collision geometry too")
    parser.add_argument("--headless", action="store_true", help="Validate reference frames without a window")
    parser.add_argument("--frames", type=int, default=None, help="Headless frame count; defaults to one full clip")
    args = parser.parse_args(argv)
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if args.frames is not None and (not args.headless or args.frames <= 0):
        parser.error("--frames requires --headless and a positive count")
    torch.set_num_threads(1)
    try:
        replay = MotionReplay(args.motion_file, args.start_frame)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    replay.paused = args.paused
    metadata = replay.motion.reference_metadata
    print(f"Motion: {args.motion_file}; {replay.motion.time_step_total} frames at {replay.motion.fps:g} Hz; "
          f"model={metadata['robot_model']}; loaded directly from NPZ", flush=True)
    print("Kinematic reference replay: no policy, motor stepping or reset-height offset.", flush=True)
    if args.headless:
        count = args.frames if args.frames is not None else replay.motion.time_step_total
        for step in range(count):
            replay.set_frame((args.start_frame + step) % replay.motion.time_step_total)
            if not np.isfinite(replay.data.xpos).all() or not np.isfinite(replay.data.qvel).all():
                raise ValueError(f"Nonfinite reference at frame {replay.frame}")
        print(f"Validated {count} reference frames; final frame={replay.frame}.", flush=True)
        return

    from mujoco import viewer as native_viewer

    print("Space: pause/resume; Left/Right: single frame; R: restart; F: camera follow. Close window to exit.", flush=True)
    events: SimpleQueue[int] = SimpleQueue()
    text_updater = None
    try:
        with native_viewer.launch_passive(
            replay.model, replay.data, key_callback=events.put,
            show_left_ui=False, show_right_ui=False,
        ) as viewer:
            text_updater = ViewerTextUpdater(viewer)
            with viewer.lock():
                viewer.cam.distance = 1.8
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15
            frame_period = 1 / replay.motion.fps / args.speed
            next_frame_at = time.perf_counter() + frame_period
            while viewer.is_running():
                started = time.perf_counter()
                with viewer.lock():
                    while True:
                        try:
                            replay.handle_key(events.get_nowait())
                            next_frame_at = time.perf_counter() + frame_period
                        except Empty:
                            break
                    if replay.paused:
                        next_frame_at = started + frame_period
                    elif started >= next_frame_at:
                        replay.advance()
                        next_frame_at = started + frame_period
                    # Reapply reference state after any viewer perturbation.
                    replay.set_frame(replay.frame)
                    viewer.opt.geomgroup[0] = 1
                    viewer.opt.geomgroup[1] = int(args.show_collision)
                    viewer.opt.geomgroup[2] = 1
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 0
                    viewer.cam.type = (mujoco.mjtCamera.mjCAMERA_TRACKING if replay.follow_camera
                                       else mujoco.mjtCamera.mjCAMERA_FREE)
                    viewer.cam.trackbodyid = replay.base_id if replay.follow_camera else -1
                text_updater.publish((
                    mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "Motion reference\nFrame / time\nPlayback\nSpace pause | Arrows step\nR restart | F follow",
                    f"{args.motion_file.stem}\n{replay.frame} / {replay.motion.time_step_total - 1} | "
                    f"{replay.data.time:.2f} s\n{'Paused' if replay.paused else 'Playing'} | {args.speed:g}x",
                ))
                viewer.sync()
                # Poll controls even when playback is paused.
                refresh_period = min(1 / replay.motion.fps, frame_period)
                remaining = refresh_period - (time.perf_counter() - started)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        if text_updater is not None:
            text_updater.close()


if __name__ == "__main__":
    main()
