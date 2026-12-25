"""Apply sampled materials to Mini3 terrain contacts before constraint assembly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco_warp as mjwarp
from mujoco_warp._src.types import vec5
import torch
import warp as wp

from .domain_randomization import FRICTION_TRANSITION_SPEED_M_S
from .restitution import contact_solref

if TYPE_CHECKING:
    from mjlab.sim import Simulation


@wp.kernel(enable_backward=False)
def _terrain_materials(
    count: wp.array[int],
    world: wp.array[int],
    pair: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    frame: wp.array[wp.mat33],
    geom_slot: wp.array[int],
    geom_body: wp.array[int],
    body_root: wp.array[int],
    subtree_com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    material: wp.array2d[wp.vec4],
    transition_speed: float,
    friction: wp.array[vec5],
    solref: wp.array[wp.vec2],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = pair[i][0]
    b = pair[i][1]
    if a < 0 or b < 0:
        return
    # Only stationary terrain (slot -1) against a sampled robot geom.
    if geom_slot[a] == -1:
        g = b
    elif geom_slot[b] == -1:
        g = a
    else:
        return
    slot = geom_slot[g]
    if slot < 0:
        return

    w = world[i]
    body = geom_body[g]
    v = cvel[w, body]
    offset = pos[i] - subtree_com[w, body_root[body]]
    point_vel = wp.spatial_bottom(v) + wp.cross(wp.spatial_top(v), offset)
    local_vel = frame[i] @ point_vel
    slip_sq = local_vel[1] * local_vel[1] + local_vel[2] * local_vel[2]
    mat = material[w, slot]
    blend = wp.exp(-slip_sq / (transition_speed * transition_speed))
    mu = mat[1] + (mat[0] - mat[1]) * blend
    f = friction[i]
    f[0] = mu
    f[1] = mu
    friction[i] = f
    solref[i] = wp.vec2(mat[2], mat[3])


def install_contact_materials(
    sim: Simulation, geom_ids: torch.Tensor, samples: torch.Tensor,
) -> None:
    """Bind immutable per-world materials once, after the startup randomization."""
    if samples.shape != (sim.num_envs, len(geom_ids), 3):
        raise ValueError("Expected (world, robot geom, static/sliding/restitution) material samples")
    ref = contact_solref(samples[..., 2], sim.mj_model.opt.timestep)
    materials = wp.from_torch(torch.cat((samples[..., :2], ref), dim=-1).contiguous(), dtype=wp.vec4)
    slots = torch.full((sim.mj_model.ngeom,), -2, dtype=torch.int32, device=samples.device)
    slots[sim.model.geom_group == 0] = -1
    slots[geom_ids] = torch.arange(len(geom_ids), dtype=torch.int32, device=samples.device)
    geom_slot = wp.from_torch(slots)
    previous = sim.wp_model.callback.contactfilter

    def apply(model: mjwarp.Model, data: mjwarp.Data) -> None:
        if previous is not None:
            previous(model, data)
        # Collision runs after kinematics but before fwd_velocity. Refresh
        # spatial velocities for the current qvel, including the first reset.
        mjwarp.com_vel(model, data)
        c = data.contact
        wp.launch(
            _terrain_materials, dim=data.naconmax,
            inputs=[data.nacon, c.worldid, c.geom, c.pos, c.frame, geom_slot, model.geom_bodyid,
                    model.body_rootid, data.subtree_com, data.cvel, materials, FRICTION_TRANSITION_SPEED_M_S],
            outputs=[c.friction, c.solref],
        )

    sim.wp_model.callback.contactfilter = apply
    # mjlab originally captured both step and forward before startup.
    sim.create_graph()
