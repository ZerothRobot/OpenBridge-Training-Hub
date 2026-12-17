"""Generate walking terrain on a regular MuJoCo height field."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import uuid

import mujoco
import numpy as np
from mjlab.terrains import HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from .terrain_source import generate_source_gravel
from .shared_terrain import terrain_patches

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnvCfg


@dataclass(kw_only=True)
class SourceWalkGravelTerrainCfg(HfRandomUniformTerrainCfg):
    """Generate gravel using a separate stream for height samples."""

    source_version: str = "gravel_heightfield"
    height_seed: int = 42
    height_scale: float = 1.0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator,
    ) -> TerrainOutput:
        del difficulty
        if self.source_version != "gravel_heightfield":
            raise ValueError(f"Unsupported walking terrain version: {self.source_version}")
        if self.flat_patch_sampling is not None:
            raise ValueError("Source walking terrain does not configure flat-patch sampling")
        if not 0 <= self.height_seed < 2**32:
            raise ValueError("Walking terrain height_seed must be in [0, 2**32)")
        if not np.isfinite(self.height_scale) or self.height_scale < 0:
            raise ValueError("Walking terrain height_scale must be finite and >= 0")
        if (getattr(self, "_layout_rng", None) is not rng
                or getattr(self, "_height_seed", None) != self.height_seed):
            self._layout_rng = rng
            self._height_seed = self.height_seed
            self._height_rng = np.random.RandomState(self.height_seed)
        patch = generate_source_gravel(
            size=self.size, horizontal_scale=self.horizontal_scale,
            vertical_scale=self.vertical_scale, noise_range=self.noise_range,
            noise_step=self.noise_step, border_width=self.border_width,
            downsampled_scale=self.downsampled_scale, slope_threshold=None,
            rng=self._height_rng, seed=self.height_seed,
        )
        # Convert [x, y] to [row, column] and scale after quantization.
        heights = patch.height_field.T.astype(np.float64) * self.vertical_scale * self.height_scale
        minimum = float(heights.min())
        # MuJoCo requires a positive storage extent even on a flat grid.
        elevation = float(np.ptp(heights)) or self.vertical_scale
        uid = uuid.uuid4().hex
        field = spec.add_hfield(
            name=f"walk_source_{uid}", nrow=heights.shape[0], ncol=heights.shape[1],
            size=(self.size[0] / 2, self.size[1] / 2, elevation,
                  elevation * self.base_thickness_ratio),
            userdata=((heights - minimum) / elevation).ravel().astype(np.float32).tolist(),
        )
        geom = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name,
            pos=(self.size[0] / 2, self.size[1] / 2, minimum),
            rgba=(0.45, 0.5, 0.35, 1.0),
        )
        origin = patch.origin.copy()
        origin[2] *= self.height_scale
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])


def configure_walk_terrain_height_scale(cfg: "ManagerBasedRlEnvCfg", scale: float | None) -> None:
    """Scale shared rough and wave elevations without changing sampled layouts."""
    from .dance_terrain import SourceDanceWaveTerrainCfg
    if scale is None:
        return
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("--terrain-height-scale must be finite and >= 0")
    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator if terrain is not None else None
    patches = ([] if generator is None else
               [patch for patch in terrain_patches(generator).values()
                if isinstance(patch, (SourceWalkGravelTerrainCfg, SourceDanceWaveTerrainCfg))])
    if not patches:
        raise ValueError("--terrain-height-scale requires generated --terrain")
    for patch in patches:
        patch.height_scale = float(scale)


def configure_walk_terrain_seed(cfg: "ManagerBasedRlEnvCfg") -> None:
    """Resolve both source streams from the environment seed before recording it."""
    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator if terrain is not None else None
    if generator is None:
        return
    patches = [patch for patch in terrain_patches(generator).values()
               if isinstance(patch, SourceWalkGravelTerrainCfg)]
    if patches:
        if cfg.seed is None or not 0 <= cfg.seed < 2**32:
            raise ValueError("Source walking terrain requires an environment seed in [0, 2**32)")
        generator.seed = cfg.seed
        for patch in patches:
            patch.height_seed = cfg.seed
