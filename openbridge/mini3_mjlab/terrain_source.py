# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from IsaacLab terrains/height_field/{hf_terrains,utils}.py and
# terrains/terrain_generator.py. See licenses/NOTICE.txt for the license.

"""Generate gravel height fields with independent layout and elevation sampling."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SourceTerrainPatch:
    """A source surface before trimesh merges coincident vertices."""

    height_field: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    origin: np.ndarray
    seed: int | None


@dataclass(frozen=True)
class SourceTerrainLayout:
    """Row-major terrain types and sampled difficulties from the source RNG."""

    indices: np.ndarray
    difficulties: np.ndarray
    seed: int


def height_field_to_source_mesh(
    height_field: np.ndarray,
    horizontal_scale: float,
    vertical_scale: float,
    slope_threshold: float | None = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the source steep-slope correction and triangle winding exactly."""
    hf = np.asarray(height_field)
    if hf.ndim != 2 or min(hf.shape) < 2 or not np.isfinite(hf).all():
        raise ValueError("A finite height grid with at least two points per axis is required")
    if not np.isfinite([horizontal_scale, vertical_scale]).all() or min(
        horizontal_scale, vertical_scale
    ) <= 0:
        raise ValueError("Terrain scales must be finite and positive")
    if slope_threshold is not None and (
        not np.isfinite(slope_threshold) or slope_threshold < 0
    ):
        raise ValueError("Slope threshold must be finite and non-negative")

    num_rows, num_cols = hf.shape
    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    yy, xx = np.meshgrid(y, x)
    if slope_threshold is not None:
        threshold = slope_threshold * horizontal_scale / vertical_scale
        move_x = np.zeros(hf.shape)
        move_y = np.zeros(hf.shape)
        move_corners = np.zeros(hf.shape)
        move_x[:-1, :] += hf[1:, :] - hf[:-1, :] > threshold
        move_x[1:, :] -= hf[:-1, :] - hf[1:, :] > threshold
        move_y[:, :-1] += hf[:, 1:] - hf[:, :-1] > threshold
        move_y[:, 1:] -= hf[:, :-1] - hf[:, 1:] > threshold
        move_corners[:-1, :-1] += hf[1:, 1:] - hf[:-1, :-1] > threshold
        move_corners[1:, 1:] -= hf[:-1, :-1] - hf[1:, 1:] > threshold
        xx += (move_x + move_corners * (move_x == 0)) * horizontal_scale
        yy += (move_y + move_corners * (move_y == 0)) * horizontal_scale

    vertices = np.empty((num_rows * num_cols, 3), dtype=np.float32)
    vertices[:, 0] = xx.ravel()
    vertices[:, 1] = yy.ravel()
    vertices[:, 2] = hf.ravel() * vertical_scale
    if not np.isfinite(vertices).all():
        raise ValueError("Terrain vertices must fit finite float32 coordinates")
    faces = np.empty((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for row in range(num_rows - 1):
        ind0 = np.arange(num_cols - 1) + row * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * row * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        faces[start:stop:2] = np.column_stack((ind0, ind3, ind1))
        faces[start + 1:stop:2] = np.column_stack((ind0, ind2, ind3))
    return vertices, faces


def generate_source_gravel(
    *,
    size: tuple[float, float] = (8.0, 8.0),
    horizontal_scale: float = 0.05,
    vertical_scale: float = 0.005,
    noise_range: tuple[float, float] = (-0.02, 0.04),
    noise_step: float = 0.02,
    border_width: float = 0.25,
    slope_threshold: float | None = 0.75,
    downsampled_scale: float | None = None,
    rng: np.random.RandomState | None = None,
    seed: int | None = None,
) -> SourceTerrainPatch:
    """Generate one patch, sharing rng across patches for a continuous height stream."""
    values = (*size, horizontal_scale, vertical_scale, *noise_range, noise_step,
              border_width)
    if not np.isfinite(values).all():
        raise ValueError("Terrain dimensions and noise parameters must be finite")
    if min(*size, horizontal_scale, vertical_scale, noise_step) <= 0:
        raise ValueError("Terrain sizes, scales and noise step must be positive")
    if border_width < 0 or 0 < border_width < horizontal_scale:
        raise ValueError("A nonzero border must be at least one horizontal cell wide")
    if noise_range[0] > noise_range[1]:
        raise ValueError("Terrain noise minimum must not exceed its maximum")
    sample_scale = horizontal_scale if downsampled_scale is None else downsampled_scale
    if not np.isfinite(sample_scale) or sample_scale < horizontal_scale:
        raise ValueError("Downsampled scale must be finite and at least the horizontal scale")

    shape = tuple(int(length / horizontal_scale) + 1 for length in size)
    border = int(border_width / horizontal_scale) + 1
    inner_shape = tuple(length - 2 * border for length in shape)
    if min(inner_shape) < 1:
        raise ValueError("Terrain is too small for its flat border")
    # Keep source floating-point size/int conversions, including interpolation
    # endpoints, instead of replacing them with a different grid convention.
    inner_size = tuple(length * horizontal_scale for length in inner_shape)
    full_shape = tuple(int(length / horizontal_scale) for length in inner_size)
    sampled_shape = tuple(int(length / sample_scale) for length in inner_size)
    height_min = int(noise_range[0] / vertical_scale)
    height_max = int(noise_range[1] / vertical_scale)
    height_step = int(noise_step / vertical_scale)
    if height_step < 1:
        raise ValueError("Noise step must span at least one vertical unit")
    if height_min < np.iinfo(np.int16).min or height_max > np.iinfo(np.int16).max:
        raise ValueError("Terrain heights must fit the source int16 representation")
    if rng is None:
        rng = np.random.RandomState(seed)
    height_range = np.arange(height_min, height_max + height_step, height_step)
    sampled = rng.choice(height_range, size=sampled_shape)
    if sampled_shape == full_shape:
        # RectBivariateSpline evaluated at its own knots rounds back to the
        # original integer samples; avoid importing SciPy in the default case.
        interior = sampled.astype(np.int16)
    else:
        from scipy.interpolate import RectBivariateSpline

        if min(sampled_shape) < 4:
            raise ValueError("Cubic source interpolation needs four samples per axis")
        x = np.linspace(0, inner_size[0] * horizontal_scale, sampled_shape[0])
        y = np.linspace(0, inner_size[1] * horizontal_scale, sampled_shape[1])
        spline = RectBivariateSpline(x, y, sampled)
        x_full = np.linspace(0, inner_size[0] * horizontal_scale, full_shape[0])
        y_full = np.linspace(0, inner_size[1] * horizontal_scale, full_shape[1])
        interior = np.rint(spline(x_full, y_full)).astype(np.int16)
    heights = np.zeros(shape, dtype=np.int16)
    heights[border:-border, border:-border] = interior
    vertices, faces = height_field_to_source_mesh(
        heights, horizontal_scale, vertical_scale, slope_threshold
    )
    x1, x2 = (int((size[0] * 0.5 + offset) / horizontal_scale) for offset in (-1, 1))
    y1, y2 = (int((size[1] * 0.5 + offset) / horizontal_scale) for offset in (-1, 1))
    central = heights[x1:x2, y1:y2]
    if central.size == 0:
        raise ValueError("Terrain is too small for the source central spawn region")
    origin = np.array([size[0] / 2, size[1] / 2, central.max() * vertical_scale])
    return SourceTerrainPatch(heights, vertices, faces, origin, seed)


def sample_source_layout(
    num_rows: int,
    num_cols: int,
    proportions: Sequence[float],
    seed: int,
    difficulty_range: tuple[float, float] = (0.0, 1.0),
) -> SourceTerrainLayout:
    """Sample source non-curriculum layout with one choice/uniform per tile."""
    if num_rows < 1 or num_cols < 1:
        raise ValueError("Terrain layout needs positive row and column counts")
    probabilities = np.asarray(proportions, dtype=float)
    if (probabilities.ndim != 1 or not probabilities.size
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or probabilities.sum() <= 0):
        raise ValueError("Terrain proportions must be finite, non-negative and nonzero")
    if (not np.isfinite(difficulty_range).all()
            or difficulty_range[0] > difficulty_range[1]):
        raise ValueError("Difficulty range must be finite and ordered")
    probabilities = probabilities / probabilities.sum()
    rng = np.random.default_rng(seed)
    indices = np.empty((num_rows, num_cols), dtype=np.int32)
    difficulties = np.empty((num_rows, num_cols))
    for row in range(num_rows):
        for col in range(num_cols):
            indices[row, col] = rng.choice(len(probabilities), p=probabilities)
            difficulties[row, col] = rng.uniform(*difficulty_range)
    return SourceTerrainLayout(indices, difficulties, seed)
