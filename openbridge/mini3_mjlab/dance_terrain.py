# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from IsaacLab terrain height fields.

"""Shared wave terrain and deterministic height seeds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
import uuid

import mujoco
import numpy as np
from mjlab.terrains import HfWaveTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from .terrain import SourceWalkGravelTerrainCfg
from .shared_terrain import terrain_patches

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg


def _height_field_output(
    cfg: HfWaveTerrainCfg,
    heights_xy: np.ndarray,
    origin: np.ndarray,
    spec: mujoco.MjSpec,
) -> TerrainOutput:
    """Keep physical elevations while transposing source [x,y] to MuJoCo [y,x]."""
    heights = heights_xy.T.astype(np.float64) * cfg.vertical_scale
    minimum = float(heights.min())
    # MuJoCo needs positive storage extent even when the surface is all zero.
    elevation = float(np.ptp(heights)) or cfg.vertical_scale
    field = spec.add_hfield(
        name=f"dance_source_{uuid.uuid4().hex}",
        nrow=heights.shape[0], ncol=heights.shape[1],
        size=(cfg.size[0] / 2, cfg.size[1] / 2, elevation,
              elevation * cfg.base_thickness_ratio),
        userdata=((heights - minimum) / elevation).ravel().astype(np.float32).tolist(),
    )
    geom = spec.body("terrain").add_geom(
        type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
        pos=(cfg.size[0] / 2, cfg.size[1] / 2, minimum),
        rgba=(0.45, 0.5, 0.35, 1.0),
    )
    return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])


@dataclass(kw_only=True)
class SourceDanceWaveTerrainCfg(HfWaveTerrainCfg):
    """Continuous sinusoid with source grid, border and spawn-origin conventions."""

    source_version: str = "mini3_shared_float_wave_v2"
    height_scale: float = 1.0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator,
    ) -> TerrainOutput:
        del rng
        if not np.isfinite(self.height_scale) or self.height_scale < 0:
            raise ValueError("Wave height scale must be finite and non-negative")
        if self.source_version != "mini3_shared_float_wave_v2":
            raise ValueError(f"Unsupported dance terrain version: {self.source_version}")
        if self.flat_patch_sampling is not None:
            raise ValueError("Source dance terrain does not configure flat-patch sampling")
        values = (*self.size, self.horizontal_scale, self.vertical_scale,
                  self.border_width, *self.amplitude_range, difficulty)
        if not np.isfinite(values).all():
            raise ValueError("Dance wave dimensions and difficulty must be finite")
        if min(*self.size, self.horizontal_scale, self.vertical_scale) <= 0:
            raise ValueError("Dance wave dimensions and scales must be positive")
        if self.num_waves <= 0:
            raise ValueError("Dance wave count must be positive")
        if self.border_width < 0 or 0 < self.border_width < self.horizontal_scale:
            raise ValueError("A nonzero border must be at least one horizontal cell wide")
        if self.amplitude_range[0] < 0 or self.amplitude_range[1] < self.amplitude_range[0]:
            raise ValueError("Dance wave amplitudes must be non-negative and ordered")

        shape = tuple(int(length / self.horizontal_scale) + 1 for length in self.size)
        border = int(self.border_width / self.horizontal_scale) + 1
        inner_shape = tuple(length - 2 * border for length in shape)
        if min(inner_shape) < 1:
            raise ValueError("Dance wave terrain is too small for its border")
        inner_size = tuple(length * self.horizontal_scale for length in inner_shape)
        width, length = (int(value / self.horizontal_scale) for value in inner_size)
        amplitude = self.amplitude_range[0] + difficulty * (
            self.amplitude_range[1] - self.amplitude_range[0]
        )
        amplitude_pixels = 0.5 * amplitude / self.vertical_scale
        wave_number = 2 * np.pi / (length / self.num_waves)
        interior = amplitude_pixels * (
            np.cos(np.arange(length)[None, :] * wave_number)
            + np.sin(np.arange(width)[:, None] * wave_number)
        )
        heights = np.zeros(shape, dtype=np.float64)
        heights[border:-border, border:-border] = interior
        x1, x2 = (int((self.size[0] * 0.5 + offset) / self.horizontal_scale)
                  for offset in (-1, 1))
        y1, y2 = (int((self.size[1] * 0.5 + offset) / self.horizontal_scale)
                  for offset in (-1, 1))
        central = heights[x1:x2, y1:y2]
        if not central.size:
            raise ValueError("Dance wave terrain is too small for the source spawn region")
        origin = np.array([self.size[0] / 2, self.size[1] / 2,
                           central.max() * self.vertical_scale])
        origin[2] *= self.height_scale
        return _height_field_output(self, heights * self.height_scale, origin, spec)


def configure_dance_terrain_seed(cfg: ManagerBasedRlEnvCfg) -> None:
    """Record reproducible layout and independent height seeds before building."""
    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator if terrain is not None else None
    if generator is None:
        return
    patches = [patch for patch in terrain_patches(generator).values()
               if isinstance(patch, (SourceDanceWaveTerrainCfg, SourceWalkGravelTerrainCfg))]
    if not patches:
        return
    if cfg.seed is None or not 0 <= cfg.seed < 2**32:
        raise ValueError("Source dance terrain requires an environment seed in [0, 2**32)")
    generator.seed = cfg.seed
    for patch in patches:
        if isinstance(patch, SourceWalkGravelTerrainCfg):
            patch.height_seed = cfg.seed
