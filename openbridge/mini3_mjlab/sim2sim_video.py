"""Offscreen 50 Hz MP4 capture for native sim2sim playback."""
from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


class PlaybackVideoWriter:
    """Track the base and stream RGB frames to an H.264 video."""

    def __init__(
        self,
        model: mujoco.MjModel,
        path: Path,
        *,
        trackbody_id: int,
        width: int = 640,
        height: int = 480,
        fps: float = 50.0,
        show_collision: bool = False,
        distance: float = 2.0,
        azimuth: float = 135.0,
        elevation: float = -15.0,
    ) -> None:
        if width < 2 or height < 2 or width % 2 or height % 2:
            raise ValueError("Video width and height must be even and at least 2")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video fps must be a finite positive value")
        self.path = Path(path).expanduser().resolve()
        if self.path.suffix.lower() != ".mp4":
            raise ValueError(f"Video path must end with .mp4: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames = 0
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._camera.trackbodyid = int(trackbody_id)
        self._camera.distance = float(distance)
        self._camera.azimuth = float(azimuth)
        self._camera.elevation = float(elevation)
        self._option = mujoco.MjvOption()
        self._option.geomgroup[0] = 1
        self._option.geomgroup[1] = int(show_collision)
        self._option.geomgroup[2] = 1
        try:
            self._renderer = mujoco.Renderer(model, height=height, width=width)
        except (mujoco.FatalError, RuntimeError, OSError) as error:
            raise RuntimeError(
                "Offscreen video render failed; set MUJOCO_GL=egl on headless hosts"
            ) from error
        self._writer = imageio.get_writer(
            str(self.path),
            fps=float(fps),
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
            macro_block_size=1,
        )

    def capture(
        self,
        data: mujoco.MjData,
        *,
        draw_scene: Callable[[mujoco.MjvScene], None] | None = None,
        annotate: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self._renderer.update_scene(data, camera=self._camera, scene_option=self._option)
        if draw_scene is not None:
            draw_scene(self._renderer.scene)
        pixels = self._renderer.render()
        self._writer.append_data(pixels if annotate is None else annotate(pixels))
        self.frames += 1

    def close(self) -> None:
        try:
            self._writer.close()
        finally:
            self._renderer.close()

    def report(self) -> dict[str, object]:
        return {"path": str(self.path), "frames": self.frames}
