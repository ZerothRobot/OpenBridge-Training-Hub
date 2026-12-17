"""Fixed-quota shared terrain through mjlab's public sub-terrain interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeneratorCfg, TerrainOutput


LAYOUT_VERSION = "mini3_shared_terrain_v2"


@dataclass(frozen=True)
class SharedTerrainLayout:
    indices: np.ndarray
    difficulties: np.ndarray
    seed: int


def sample_shared_layout(
    num_rows: int, num_cols: int, proportions: Sequence[float], seed: int,
    difficulty_range: tuple[float, float] = (0.0, 1.0),
) -> SharedTerrainLayout:
    """Shuffle fixed largest-remainder quotas, then sample continuous difficulty."""
    if num_rows < 1 or num_cols < 1:
        raise ValueError("Shared terrain layout needs positive row and column counts")
    probabilities = np.asarray(proportions, dtype=float)
    if (probabilities.ndim != 1 or not probabilities.size
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or probabilities.sum() <= 0):
        raise ValueError("Shared terrain proportions must be finite and non-negative")
    if (not np.isfinite(difficulty_range).all()
            or difficulty_range[0] > difficulty_range[1]):
        raise ValueError("Shared terrain difficulty range must be finite and ordered")
    if not 0 <= seed < 2**32:
        raise ValueError("Shared terrain seed must be in [0, 2**32)")
    ideal = probabilities / probabilities.sum() * (num_rows * num_cols)
    counts = np.floor(ideal).astype(int)
    remainder = num_rows * num_cols - int(counts.sum())
    counts[np.argsort(-(ideal - counts), kind="stable")[:remainder]] += 1
    rng = np.random.default_rng(seed)
    indices = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    rng.shuffle(indices)
    difficulties = rng.uniform(*difficulty_range, size=(num_rows, num_cols))
    return SharedTerrainLayout(indices.reshape(num_rows, num_cols), difficulties, seed)


@dataclass(kw_only=True)
class SharedTerrainPatchCfg(SubTerrainCfg):
    """Assign terrain patches according to a fixed-quota layout."""

    patches: dict[str, SubTerrainCfg] = field(default_factory=dict)

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator,
    ) -> TerrainOutput:
        del difficulty
        cfg = self._generator_cfg
        if getattr(self, "_active_rng", None) is not rng:
            self._active_rng = rng
            self._layout = cfg.layout()
            self._cursor = 0
        index = self._cursor
        self._cursor += 1
        if index >= self._layout.indices.size:
            raise ValueError("Shared terrain generated more cells than configured")
        patch = tuple(self.patches.values())[int(self._layout.indices.flat[index])]
        patch.size = self.size
        return patch.function(float(self._layout.difficulties.flat[index]), spec, rng)


@dataclass(kw_only=True)
class SharedTerrainGeneratorCfg(TerrainGeneratorCfg):
    layout_version: str = LAYOUT_VERSION

    def __post_init__(self) -> None:
        if self.layout_version != LAYOUT_VERSION:
            raise ValueError(f"Unsupported shared terrain layout: {self.layout_version}")
        if self.curriculum:
            raise ValueError("Shared fixed-quota terrain does not use a curriculum")
        if (set(self.sub_terrains) != {"shared"}
                or not isinstance(self.sub_terrains["shared"], SharedTerrainPatchCfg)):
            raise ValueError("Shared terrain requires one SharedTerrainPatchCfg dispatcher")
        # Runtime-only reference: omitted by dataclass serialization. deepcopy
        # preserves the relationship between the copied generator and patch.
        self.sub_terrains["shared"]._generator_cfg = self

    @property
    def patches(self) -> dict[str, SubTerrainCfg]:
        return self.sub_terrains["shared"].patches

    def layout(self) -> SharedTerrainLayout:
        if self.seed is None:
            raise ValueError("Shared terrain requires an explicit seed")
        return sample_shared_layout(
            self.num_rows, self.num_cols, [p.proportion for p in self.patches.values()],
            self.seed, self.difficulty_range,
        )


def make_shared_terrain_generator_cfg(
    *, patches: dict[str, SubTerrainCfg], **kwargs,
) -> SharedTerrainGeneratorCfg:
    return SharedTerrainGeneratorCfg(
        sub_terrains={"shared": SharedTerrainPatchCfg(patches=patches)}, **kwargs,
    )


def terrain_patches(cfg: TerrainGeneratorCfg) -> dict[str, SubTerrainCfg]:
    """Access physical patch parameters for shared or standalone source fixtures."""
    return cfg.patches if isinstance(cfg, SharedTerrainGeneratorCfg) else cfg.sub_terrains
