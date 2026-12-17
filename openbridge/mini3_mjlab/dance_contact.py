"""Dance foot clearance, contact continuity and head impacts against terrain."""

from functools import lru_cache
import math
from typing import Any

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .physics import DECIMATION, PHYSICS_DT
from .walk_clearance import SoleClearanceGridPatternCfg

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
REFERENCE_LIFTOFF_M = 0.001


@lru_cache(maxsize=1)
def foot_collision_vertices() -> tuple[np.ndarray, np.ndarray]:
    """Collision mesh vertices in each ankle frame."""
    from .robot import MJCF_PATH

    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    result = []
    for name in FEET:
        points = []
        selected = (model.geom_bodyid == model.body(name).id) & (model.geom_group == 1)
        for geom in np.flatnonzero(selected):
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"Expected a collision mesh on {name}")
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            points.append(model.mesh_vert[start:start + count] @ rotation.reshape(3, 3).T + model.geom_pos[geom])
        if not points:
            raise ValueError(f"No collision mesh on {name}")
        result.append(np.concatenate(points).astype(np.float32))
    return tuple(result)


def mesh_lowest_height(position: torch.Tensor, rotation: torch.Tensor,
                       vertices: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    up = torch.zeros_like(position)
    up[..., 2] = 1.0
    local_up = quat_apply_inverse(rotation, up)
    return torch.stack([
        position[..., index, 2] + (local_up[..., index, :] @ points.T).amin(-1)
        for index, points in enumerate(vertices)
    ], dim=-1)


def _geometry(env: Any) -> tuple[list[int], tuple[torch.Tensor, torch.Tensor]]:
    if not hasattr(env, "_dance_foot_geometry"):
        robot = env.scene["robot"]
        ids = robot.find_bodies(FEET, preserve_order=True)[0]
        vertices = tuple(torch.as_tensor(v, device=env.device) for v in foot_collision_vertices())
        env._dance_foot_geometry = (ids, vertices)
    return env._dance_foot_geometry


def reference_foot_clearance(env: Any) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    if not hasattr(command, "_foot_clearance_reference"):
        _, vertices = _geometry(env)
        ids = [command.cfg.body_names.index(name) for name in FEET]
        command._foot_clearance_reference = mesh_lowest_height(
            command.motion.body_pos_w[:, ids], command.motion.body_quat_w[:, ids], vertices,
        )
    return command._foot_clearance_reference[command.time_steps]


def actual_foot_clearance(env: Any) -> torch.Tensor:
    ids, vertices = _geometry(env)
    data = env.scene["robot"].data
    lowest = mesh_lowest_height(data.body_link_pos_w[:, ids], data.body_link_quat_w[:, ids], vertices)
    scan = env.scene["dance_foot_clearance_scan"].data
    height = scan.hit_pos_w[..., 2].reshape(env.num_envs, 2, -1)
    distance = scan.distances.reshape(env.num_envs, 2, -1)
    valid = (distance >= 0.0) & torch.isfinite(distance) & torch.isfinite(height)
    ground = torch.where(valid, height, -torch.inf).amax(-1)
    return torch.where(valid.all(-1), lowest - ground, -0.02)


def clearance_cost(actual: torch.Tensor, reference: torch.Tensor,
                   target_height_m: float, reference_full_height_m: float) -> torch.Tensor:
    fraction = ((reference - REFERENCE_LIFTOFF_M) / (reference_full_height_m - REFERENCE_LIFTOFF_M)).clamp(0, 1)
    gate = fraction.square() * (3.0 - 2.0 * fraction)
    error = (target_height_m * gate - actual).clamp_min(0.0) / 0.02
    return (error.square().clamp_max(9.0) * gate).mean(-1)


def feet_swing_clearance(env: Any, target_height_m: float = 0.03,
                         reference_full_height_m: float = 0.015) -> torch.Tensor:
    """Reference swing gates the cost even if the actual foot drags on the floor."""
    return clearance_cost(actual_foot_clearance(env), reference_foot_clearance(env),
                          target_height_m, reference_full_height_m)


def contact_chatter_cost(force_history: torch.Tensor) -> torch.Tensor:
    """Count repeated contact transitions with hysteresis, allowing one per foot."""
    force = force_history.norm(dim=-1).flip(-1)
    decisive = (force >= 2.0) | (force <= 0.5)
    index = torch.arange(force.shape[-1], device=force.device).expand_as(force)
    last = torch.where(decisive, index, -1).cummax(-1).values
    state = torch.gather(force >= 2.0, -1, last.clamp_min(0))
    transitions = (state[..., 1:] != state[..., :-1]) & (last[..., :-1] >= 0)
    return (transitions.sum(-1) - 1).clamp_min(0).float().mean(-1)


def feet_contact_chatter(env: Any, window_s: float = 0.03) -> torch.Tensor:
    history = env.scene["dance_feet_contact"].data.force_history
    samples = math.ceil(window_s / PHYSICS_DT) + 1
    if history is None or history.shape[-2] < samples:
        raise RuntimeError("Dance contact chatter requires a complete motor-rate history window")
    return contact_chatter_cost(history[:, :, :samples])


def head_ground_contact(
    env: Any, threshold_n: float = 1.0, force_scale_n: float = 2000.0,
) -> torch.Tensor:
    """Charge once per control interval, using the strongest head impact."""
    history = env.scene["dance_head_contact"].data.force_history
    if history is None or history.shape[-2] < DECIMATION:
        raise RuntimeError("Head contact requires a full control interval of motor-rate samples")
    peak_n = history[:, :, :DECIMATION].norm(dim=-1).amax(dim=(1, 2))
    return torch.where(peak_n > threshold_n, 1.0 + (peak_n / force_scale_n).clamp_max(1.0), 0.0)


def configure_dance_contact_rewards(env_cfg: ManagerBasedRlEnvCfg) -> None:
    """Enable sensors for active dance rewards."""
    clearance = env_cfg.rewards["feet_swing_clearance"]
    chatter = env_cfg.rewards["feet_contact_chatter"]
    target = clearance.params["target_height_m"]
    full = clearance.params["reference_full_height_m"]
    window = chatter.params["window_s"]
    if not math.isfinite(target) or not 0.0 < target <= 0.10:
        raise ValueError("--dance-foot-clearance-m must be within (0, 0.10]")
    if not math.isfinite(full) or not REFERENCE_LIFTOFF_M < full <= 0.10:
        raise ValueError("--dance-swing-reference-height-m must be within (0.001, 0.10]")
    if not math.isfinite(window) or not 0.004 <= window <= 0.10:
        raise ValueError("--dance-contact-window-s must be within [0.004, 0.10]")
    sensors = tuple(s for s in env_cfg.scene.sensors
                    if s.name not in ("dance_foot_clearance_scan", "dance_feet_contact", "dance_head_contact"))
    if env_cfg.rewards["head_ground_contact"].weight:
        # The head and torso share a body, so match head geometry directly.
        sensors += (ContactSensorCfg(
            name="dance_head_contact",
            primary=ContactMatch(mode="geom", pattern=r"head_Link_compact_[0-3]", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",), reduce="maxforce", history_length=DECIMATION,
        ),)
    if clearance.weight:
        sensors += (RayCastSensorCfg(
            name="dance_foot_clearance_scan",
            frame=tuple(ObjRef(type="body", name=name, entity="robot") for name in FEET),
            pattern=SoleClearanceGridPatternCfg(), ray_alignment="yaw", max_distance=25.0,
            include_geom_groups=(0,), exclude_parent_body=True,
        ),)
    if chatter.weight:
        sensors += (ContactSensorCfg(
            name="dance_feet_contact", primary=ContactMatch(mode="body", pattern=FEET, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",), reduce="netforce", history_length=math.ceil(window / PHYSICS_DT) + 1,
        ),)
    env_cfg.scene.sensors = sensors
