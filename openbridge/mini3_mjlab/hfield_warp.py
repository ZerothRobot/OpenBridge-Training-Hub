# SPDX-License-Identifier: Apache-2.0
"""Correct contact witnesses on finite terrain triangles.

Adapted from MuJoCo Warp 4.0.0 collision_convex.py and collision_gjk.py.
Copyright 2025 The Newton Developers (Apache-2.0).
"""

from __future__ import annotations

import hashlib
import inspect
import linecache
import sys
from importlib.metadata import version
from pathlib import Path
from threading import Lock
from types import ModuleType

import warp as wp
from mujoco_warp._src import collision_convex, collision_gjk, warp_util
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import GJKResult, Polytope, SupportPoint
from mujoco_warp._src.types import GeomType


_ORIGINAL_SUPPORT = collision_gjk.support
_ORIGINAL_EPA_WITNESS = collision_gjk._epa_witness
_ORIGINAL_INFLATE = collision_gjk._inflate
_INSTALL_LOCK = Lock()
_INSTALLED = False
_EXPECTED_SOURCE = {
    "collision_gjk": "219c963a5bcc6e4f423b109fcdf6ec9fdec9b8416ee451bd7a3bec04e6ddc4af",
    "collision_convex": "07d12f9ebc3ea64ac29f62d88578c86d21db403dfcf992d70059717e6629190b",
}


@wp.func
def _support(geom: Geom, geomtype: int, direction: wp.vec3) -> SupportPoint:
    if geomtype != GeomType.HFIELD:
        return _ORIGINAL_SUPPORT(geom, geomtype, direction)
    result = SupportPoint()
    result.cached_index = -1
    result.vertex_index = -1
    best = float(-1.0e30)
    for index in range(6):
        vertex = geom.polyvert[index]
        projection = wp.dot(vertex, direction)
        if projection > best:
            best = projection
            result.point = vertex
            result.vertex_index = wp.where(index < 3, -2, -3)
    if geom.margin > 0.0:
        result.point += direction * (0.5 * geom.margin)
    return result


@wp.func
def _epa_witness(
    polytope: Polytope, first: Geom, second: Geom,
    first_type: int, second_type: int, face_index: int,
) -> tuple[wp.vec3, wp.vec3, float]:
    # BOX requests affine witnesses before the triangle correction.
    witness_type = wp.where(first_type == GeomType.HFIELD, int(GeomType.BOX), first_type)
    return _ORIGINAL_EPA_WITNESS(polytope, first, second, witness_type, second_type, face_index)


@wp.func
def _inflate(
    result: GJKResult, first: Geom, second: Geom,
    first_type: int, second_type: int, first_margin: float, second_margin: float,
) -> tuple[float, wp.vec3, wp.vec3]:
    witness_type = wp.where(first_type == GeomType.HFIELD, int(GeomType.BOX), first_type)
    return _ORIGINAL_INFLATE(result, first, second, witness_type, second_type, first_margin, second_margin)


@wp.func
def _inside_triangle(point: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> bool:
    ab = b - a
    ac = c - a
    ap = point - a
    d00 = wp.dot(ab, ab)
    d01 = wp.dot(ab, ac)
    d11 = wp.dot(ac, ac)
    d20 = wp.dot(ap, ab)
    d21 = wp.dot(ap, ac)
    denominator = d00 * d11 - d01 * d01
    inside = bool(False)
    if denominator > 1.0e-20:
        v = (d11 * d20 - d01 * d21) / denominator
        w = (d00 * d21 - d01 * d20) / denominator
        inside = v >= -1.0e-5 and w >= -1.0e-5 and v + w <= 1.00001
    return inside


@wp.func
def _surface_witness(
    terrain: Geom, body: Geom, body_type: int,
    original_first: wp.vec3, original_second: wp.vec3, original_distance: float,
    size: wp.vec4,
) -> tuple[float, wp.vec3, wp.vec3, wp.vec3]:
    a = terrain.polyvert[3]
    b = terrain.polyvert[4]
    c = terrain.polyvert[5]
    normal = wp.normalize(wp.cross(b - a, c - a))
    if normal[2] < 0.0:
        normal = -normal

    # The outer perimeter has real vertical walls. Keep its original contact
    # when the other geom's centre is outside the height-field footprint.
    outside = wp.abs(body.pos[0]) > size[0] or wp.abs(body.pos[1]) > size[1]
    on_perimeter = (
        wp.abs(wp.abs(original_first[0]) - size[0]) < 1.0e-6
        or wp.abs(wp.abs(original_first[1]) - size[1]) < 1.0e-6
    )
    if outside and on_perimeter:
        return original_distance, original_first, original_second, wp.normalize(original_first - original_second)

    # Prefer the true support point, but never extend a sloping triangle into
    # a neighbouring cell, over a valley, or beyond the map boundary.
    second = _support(body, body_type, -normal).point
    distance = wp.dot(second - a, normal)
    first = second - distance * normal
    if not _inside_triangle(first, a, b, c):
        second = original_second
        distance = wp.dot(second - a, normal)
        first = second - distance * normal
        if not _inside_triangle(first, a, b, c):
            return 1.0e30, original_first, original_second, normal
    return distance, first, second, normal


def enable_hfield_warp_fix() -> None:
    """Install before any collision kernels are built; safe to call repeatedly."""
    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            return
        if version("mujoco-warp") != "4.0.0" or version("warp-lang") != "1.17.0":
            raise RuntimeError("Mini3 height-field contact fix requires the locked Warp runtime.")
        for name, module in (("collision_gjk", collision_gjk), ("collision_convex", collision_convex)):
            source_hash = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            if source_hash != _EXPECTED_SOURCE[name]:
                raise RuntimeError(f"Unexpected {name} source; run uv sync --frozen before training.")
        for key in warp_util._KERNEL_CACHE:
            if key[-2] == collision_convex.__name__:
                raise RuntimeError("Install Mini3 contact corrections before creating simulations; restart this process.")

        source = inspect.getsource(collision_convex.ccd_hfield_kernel_builder)
        marker = "          # skip prisms not in contact: ccd reports ncontact == 1 for separated geoms\n"
        if source.count(marker) != 1:
            raise RuntimeError("Unsupported height-field collision kernel layout.")
        source = source.replace(marker, """          if ncontact > 0 and dist < margin + gap:
            dist, w1, w2, surface_normal = _mini3_surface_witness(geom1, geom2, geomtype2, w1, w2, dist, size)

""" + marker)
        source = source.replace("frame_local = make_frame(w1 - w2)", "frame_local = make_frame(surface_normal)")
        name = "mini3_mjlab._hfield_collision_kernel"
        filename = f"<{name}>"
        module = ModuleType(name)
        module.__dict__.update(vars(collision_convex))
        module.__name__ = name
        module.__file__ = filename
        module.__dict__["_mini3_surface_witness"] = _surface_witness
        module.__dict__["support"] = _support
        linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
        sys.modules[name] = module
        exec(compile(source, filename, "exec"), module.__dict__)
        collision_gjk.support = _support
        collision_gjk._epa_witness = _epa_witness
        collision_gjk._inflate = _inflate
        collision_convex.support = _support
        collision_convex.ccd_hfield_kernel_builder = module.ccd_hfield_kernel_builder
        _INSTALLED = True
