"""Play Mini3 policies using native MuJoCo physics."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np
import torch
from mjlab.sim import MujocoCfg

from . import domain_randomization as domain
from .native_hfield import NativeHfieldCollision

from .actuator import torque_speed_clip
from .ankle_limits import FAILURE_MARGIN_RAD, ankle_indices, ankle_limit_exceeded, project_targets_
from .checkpoint import resolve_gait_clock, resolve_joint_vel_obs_scale, validate_control_contract
from .control import ISAAC_JOINT_NAMES, control_default_positions
from .robot import INITIAL_ROOT_HEIGHT, MJCF_PATH, ROBOT_MODEL, make_robot_cfg
from .physics import CONTROL_DT, DECIMATION, PHYSICS_DT, make_mujoco_cfg
from .playback_config import (
    DEFAULT_WALK_LATERAL_SPEED_LIMIT, WALK_COMMAND_AXES,
    resolve_walk_command_bounds, resolve_walk_keyboard_bounds,
)
from .walk_mdp import ACTOR_FRAME_SIZE, HISTORY_LENGTH
from .walk_phase import validate_gait_clock
from .viewer_text import ViewerTextUpdater

STATUS_PERIOD_STEPS = int(round(1.0 / CONTROL_DT))
ACTION_SCALE = 0.25
ACTION_LIMIT = 100.0
COM_MARKER_RADIUS_M = 0.012


def update_com_projection(
    model: mujoco.MjModel, data: mujoco.MjData, scene: mujoco.MjvScene, base_id: int,
) -> None:
    """Draw the projected center of mass in the viewer."""
    scene.ngeom = 0
    point = data.subtree_com[base_id].copy()
    if scene.maxgeom < 1 or not np.isfinite(point).all():
        return
    point[2] = max(point[2] + 1.0, model.stat.center[2] + model.stat.extent + 1.0)
    distance = mujoco.mj_ray(
        model, data, point, np.array((0.0, 0.0, -1.0)),
        np.array((1, 0, 0, 0, 0, 0), dtype=np.uint8), 1, -1,
        np.zeros(1, dtype=np.int32),
    )
    if distance < 0:
        return
    # Lift the sphere just above the surface so its visible center marks COM XY.
    point[2] += -distance + COM_MARKER_RADIUS_M + 0.002
    geom = scene.geoms[0]
    mujoco.mjv_initGeom(
        geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, COM_MARKER_RADIUS_M),
        point, np.eye(3).ravel(), np.array((1.0, 0.0, 0.0, 1.0), dtype=np.float32),
    )
    geom.emission = 0.5
    scene.ngeom = 1


class KeyboardControls:
    """Queue GLFW keypad commands for the physics thread."""

    def __init__(self, command: np.ndarray, *,
                 command_bounds: tuple[tuple[float, float], ...] | None = None) -> None:
        self.command = np.asarray(command, dtype=np.float64).copy()
        if command_bounds is None:
            command_bounds = resolve_walk_keyboard_bounds(None)
        self.command_bounds = np.asarray(command_bounds, dtype=np.float64).copy()
        if (self.command_bounds.shape != (3, 2) or not np.isfinite(self.command_bounds).all()
                or np.any(self.command_bounds[:, 0] > self.command_bounds[:, 1])):
            raise ValueError("Keyboard command bounds must contain three finite ordered pairs")
        self.follow_camera = True
        self.reset_requested = False

    def handle_key(self, key: int) -> bool:
        if 320 <= key <= 329:
            key = ord("0") + key - 320
        increments = {
            ord("8"): (0, 0.1), ord("2"): (0, -0.1),
            ord("4"): (1, 0.1), ord("6"): (1, -0.1),
            ord("7"): (2, 0.1), ord("9"): (2, -0.1),
        }
        if key in increments:
            axis, delta = increments[key]
            bounds = self.command_bounds[axis]
            self.command[axis] = np.clip(self.command[axis] + delta, *bounds)
        elif key == ord("0"):
            self.command.fill(0)
            self.reset_requested = True
        elif key in (ord("R"), ord("r")):
            self.reset_requested = True
        elif key in (ord("F"), ord("f")):
            self.follow_camera = not self.follow_camera
        elif key == ord("5"):
            self.command.fill(0)
        else:
            return False
        return True


def playback_status(command: np.ndarray, measured: np.ndarray, follow_camera: bool) -> str:
    """Terminal line with the commanded and current body velocity."""
    return (
        f"Command: vx={command[0]:.2f}, vy={command[1]:.2f}, yaw_rate={command[2]:.2f}; "
        f"measured: vx={measured[0]:.2f}, vy={measured[1]:.2f}, yaw_rate={measured[2]:.2f}; "
        f"camera_follow={follow_camera}"
    )


@dataclass(frozen=True)
class SlopeTerrainCfg:
    """Triangular ramp and platform dimensions."""

    angle_deg: float = 10.0
    length: float = 2.0
    start_x: float = 3.0
    width: float = 10.0
    platform_length: float = 5.0

    def __post_init__(self) -> None:
        if not 0 < self.angle_deg <= 45:
            raise ValueError("--slope-angle-deg must be in (0, 45]")
        if not all(np.isfinite(value) and value > 0 for value in (self.length, self.width, self.platform_length)):
            raise ValueError("Slope length, width and platform length must be positive and finite")
        if not np.isfinite(self.start_x) or self.start_x < 0:
            raise ValueError("--slope-start-x must be non-negative and finite")

    @property
    def run(self) -> float:
        return float(self.length * np.cos(np.deg2rad(self.angle_deg)))

    @property
    def height(self) -> float:
        return float(self.length * np.sin(np.deg2rad(self.angle_deg)))


def add_slope(spec: mujoco.MjSpec, slope: SlopeTerrainCfg) -> None:
    """Use a single solid wedge with a continuous top, then a level platform."""
    run, height, half_width = slope.run, slope.height, slope.width / 2
    spec.add_mesh(
        name="walk_slope_wedge_mesh",
        uservert=[0, -half_width, 0, 0, half_width, 0,
                  run, -half_width, 0, run, half_width, 0,
                  run, -half_width, height, run, half_width, height],
        userface=[0, 4, 5, 0, 5, 1, 0, 1, 3, 0, 3, 2,
                  2, 3, 5, 2, 5, 4, 0, 2, 4, 1, 5, 3],
    )
    # The reference ramp/platform retain default priority 0: the foot
    # (priority 1) determines their combined contact friction and response.
    properties = dict(rgba=(0.38, 0.46, 0.28, 1), friction=(1, 0.005, 0.0001), group=0)
    spec.worldbody.add_geom(
        name="walk_slope_ramp", type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="walk_slope_wedge_mesh", pos=(slope.start_x, 0, 0), **properties,
    )
    spec.worldbody.add_geom(
        name="walk_slope_platform", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(slope.start_x + run + slope.platform_length / 2, 0, height / 2),
        size=(slope.platform_length / 2, half_width, height / 2), **properties,
    )


@dataclass(frozen=True)
class TrainingTerrainCfg:
    """Current training geometry; patch indices are zero-based row and column."""

    seed: int = 42
    patch: tuple[int, int] | None = None
    height_scale: float = 1.0
    task: str = "walk"

    def __post_init__(self) -> None:
        if self.task not in ("walk", "dance"):
            raise ValueError("Training terrain task must be walk or dance")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Training terrain seed must be in [0, 2**32)")
        if self.patch is not None and (len(self.patch) != 2 or any(i < 0 for i in self.patch)):
            raise ValueError("--terrain-patch requires non-negative row and column indices")
        if not np.isfinite(self.height_scale) or self.height_scale < 0:
            raise ValueError("Terrain height scale must be finite and non-negative")


def add_training_terrain(spec: mujoco.MjSpec, terrain: TrainingTerrainCfg) -> dict:
    """Reuse the full training grid, including the shared rough-patch RNG stream."""
    from mjlab.terrains.terrain_generator import TerrainGenerator

    from .common import make_scene_cfg
    from .terrain import SourceWalkGravelTerrainCfg
    from .shared_terrain import terrain_patches
    from .dance_terrain import SourceDanceWaveTerrainCfg

    scene = make_scene_cfg(terrain.task, num_envs=1)
    terrain_cfg = scene.terrain
    assert terrain_cfg is not None and terrain_cfg.terrain_generator is not None
    cfg = terrain_cfg.terrain_generator
    cfg.seed = terrain.seed
    patches = terrain_patches(cfg)
    for patch_cfg in patches.values():
        if isinstance(patch_cfg, SourceWalkGravelTerrainCfg):
            patch_cfg.height_seed = terrain.seed
            patch_cfg.height_scale = terrain.height_scale
        if isinstance(patch_cfg, SourceDanceWaveTerrainCfg):
            patch_cfg.height_scale = terrain.height_scale
    layout = cfg.layout()
    names = list(patches)
    rough = layout.indices == names.index("gravel")
    if terrain.patch is None:
        max_row = terrain_cfg.max_init_terrain_level
        initial_rough = rough if max_row is None else rough[:max_row + 1]
        candidates = np.argwhere(initial_rough)
        if not len(candidates):
            raise ValueError("No rough patch in the initial training rows; specify --terrain-patch ROW COL")
        row, col = map(int, candidates[0])
    else:
        row, col = terrain.patch
        if row >= cfg.num_rows or col >= cfg.num_cols:
            raise ValueError(f"--terrain-patch must fit the {cfg.num_rows} x {cfg.num_cols} training grid")
    generator = TerrainGenerator(cfg, device="cpu")
    generator.compile(spec)
    return {
        "seed": terrain.seed,
        "height_scale": terrain.height_scale,
        "source_version": patches["gravel"].source_version,
        "layout_version": cfg.layout_version,
        "wave_version": patches["wave"].source_version,
        "patch": [row, col],
        "patch_type": names[int(layout.indices[row, col])],
        "spawn_origin": generator.terrain_origins[row, col].tolist(),
        "grid_shape": [cfg.num_rows, cfg.num_cols],
        "patch_size_m": list(cfg.size),
        "rough_patch_count": int(rough.sum()),
        "flat_patch_count": int((layout.indices == names.index("flat")).sum()),
        "wave_patch_count": int((layout.indices == names.index("wave")).sum()),
        "task": terrain.task,
        "steep_slope_correction": False,
        "configuration_source": "shared fixed-quota terrain with saved run seed/height scale and explicit CLI overrides",
    }


def load_actor(checkpoint: Path, *, task: str = "walk") -> torch.nn.Module:
    """Load the deterministic, unnormalized ELU actor used by this project."""
    checkpoint = Path(checkpoint)
    validate_control_contract(checkpoint, task=task)
    gait_clock = resolve_gait_clock(checkpoint, task=task)
    expected_size = ((ACTOR_FRAME_SIZE + (4 if gait_clock is not None else 0)) * HISTORY_LENGTH
                     if task == "walk" else 555)
    if checkpoint.suffix.lower() == ".onnx":
        import onnx
        from onnx.reference import ReferenceEvaluator

        model = onnx.load(checkpoint)
        inputs, outputs = model.graph.input, model.graph.output
        if (len(inputs) != 1 or len(outputs) != 1
                or [dim.dim_value for dim in inputs[0].type.tensor_type.shape.dim] != [1, expected_size]
                or [dim.dim_value for dim in outputs[0].type.tensor_type.shape.dim] != [1, 21]):
            raise ValueError(f"ONNX {task} actor must accept [1, {expected_size}] and return [1, 21]")
        evaluator = ReferenceEvaluator(model)
        input_name, output_name = inputs[0].name, outputs[0].name

        class OnnxActor(torch.nn.Module):
            def forward(self, observation: torch.Tensor) -> torch.Tensor:
                result, = evaluator.run([output_name], {input_name: observation.detach().cpu().numpy()})
                return torch.from_numpy(np.asarray(result, dtype=np.float32))

        return OnnxActor().eval()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("actor_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Expected a current Mini3 RSL-RL checkpoint with actor_state_dict")
    unsupported = [key for key in state if not key.startswith(("mlp.", "distribution."))]
    if unsupported:
        raise ValueError(f"Unsupported actor state (normalization/recurrent state): {unsupported}")
    weights = sorted(
        (int(key.split(".")[1]), value) for key, value in state.items()
        if key.startswith("mlp.") and key.endswith(".weight")
    )
    if not weights or weights[0][1].shape[1] != expected_size:
        raise ValueError(f"This player requires a {task.upper()} actor with {expected_size} observations matching its metadata")
    if weights[-1][1].shape[0] != len(ISAAC_JOINT_NAMES):
        raise ValueError("This player requires a 21-action Mini3 actor")
    layers: list[torch.nn.Module] = []
    for index, (layer_index, weight) in enumerate(weights):
        if layer_index != 2 * index:
            raise ValueError("Unsupported actor MLP layout")
        layers.append(torch.nn.Linear(weight.shape[1], weight.shape[0]))
        if index != len(weights) - 1:
            layers.append(torch.nn.ELU())
    actor = torch.nn.Sequential(*layers)
    actor.load_state_dict({key.removeprefix("mlp."): value for key, value in state.items() if key.startswith("mlp.")})
    actor.eval()
    actor.requires_grad_(False)
    return actor


class MotorTorqueKernel(torch.nn.Module):
    """Apply the training gains and torque limits in policy order."""

    def __init__(self, task: str = "walk") -> None:
        super().__init__()
        self.groups: list[np.ndarray] = []
        self.parameters_by_group: list[tuple[float, str]] = []
        for index, cfg in enumerate(make_robot_cfg(task).articulation.actuators):
            ids = np.array([ISAAC_JOINT_NAMES.index(name) for name in cfg.target_names_expr])
            self.register_buffer(f"ids_{index}", torch.from_numpy(ids))
            gains = [cfg.joint_stiffness(name) for name in cfg.target_names_expr]
            self.register_buffer(f"kp_{index}", torch.tensor(gains, dtype=torch.float32))
            self.groups.append(ids)
            self.parameters_by_group.append((cfg.damping, cfg.motor_type))

    def forward(self, position: torch.Tensor, velocity: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(position)
        for index, (kd, family) in enumerate(self.parameters_by_group):
            ids = getattr(self, f"ids_{index}")
            kp = getattr(self, f"kp_{index}")
            speed = velocity[:, ids]
            torque = kp * (target[:, ids] - position[:, ids]) - kd * speed
            output[:, ids] = torque_speed_clip(torque, speed, family)
        return output


def _validate_imu_delay(delay: float) -> None:
    if not 0.0 <= delay <= domain.IMU_DELAY_S[1]:
        raise ValueError(f"IMU delay must be between 0 and {domain.IMU_DELAY_S[1]} seconds")


class WalkObservation:
    """Physics-rate fractional IMU delay and oldest-to-newest walking history."""

    def __init__(self, delay: float, joint_vel_obs_scale: float = domain.JOINT_VEL_OBS_SCALE,
                 gait_clock: dict | None = None) -> None:
        _validate_imu_delay(delay)
        if not np.isfinite(joint_vel_obs_scale) or joint_vel_obs_scale <= 0:
            raise ValueError("Joint velocity observation scale must be positive and finite")
        self.joint_vel_obs_scale = joint_vel_obs_scale
        self.gait_clock = validate_gait_clock(gait_clock)
        self.gait_phase = 0.0
        self.delay = delay / PHYSICS_DT
        self.imu = np.zeros((domain.imu_history_capacity(PHYSICS_DT), 6), dtype=np.float32)
        self.cursor = 0
        frame_size = ACTOR_FRAME_SIZE + (4 if self.gait_clock is not None else 0)
        self.history = np.zeros((HISTORY_LENGTH, frame_size), dtype=np.float32)
        self.initialized = False

    def gait_features(self, command: np.ndarray) -> np.ndarray:
        """Observe the clock at this action's start, resetting it when stopped."""
        if self.gait_clock is None:
            return np.empty(0, dtype=np.float32)
        if np.linalg.norm(command[:2]) + abs(command[2]) <= 0.01:
            self.gait_phase = 0.0
            return np.zeros(4, dtype=np.float32)
        phases = 2 * np.pi * np.array((self.gait_phase, self.gait_phase + self.gait_clock["phase_offset"]))
        return np.column_stack((np.sin(phases), np.cos(phases))).reshape(-1).astype(np.float32)

    def advance_gait(self, command: np.ndarray) -> None:
        """Advance once per completed control interval, independent of IMU delay."""
        if self.gait_clock is not None:
            if np.linalg.norm(command[:2]) + abs(command[2]) > 0.01:
                self.gait_phase = (self.gait_phase + CONTROL_DT / self.gait_clock["period_s"]) % 1.0
            else:
                self.gait_phase = 0.0

    def reset(self, imu: np.ndarray) -> None:
        self.imu[:] = imu
        self.cursor = 0
        self.history.fill(0)
        self.initialized = False
        self.gait_phase = 0.0

    def append_imu(self, imu: np.ndarray) -> None:
        self.imu[self.cursor] = imu
        self.cursor = (self.cursor + 1) % len(self.imu)

    def delayed_imu(self) -> np.ndarray:
        lag = int(self.delay)
        alpha = self.delay - lag
        newer = self.imu[(self.cursor - 1 - lag) % len(self.imu)]
        older = self.imu[(self.cursor - 2 - lag) % len(self.imu)]
        return newer + alpha * (older - newer)

    def compute(self, command: np.ndarray, relative_position: np.ndarray,
                velocity: np.ndarray, last_action: np.ndarray) -> torch.Tensor:
        frame = np.concatenate((self.delayed_imu(), command, relative_position,
                                velocity * self.joint_vel_obs_scale, last_action,
                                self.gait_features(command)))
        frame = np.clip(frame, -100.0, 100.0)
        if not self.initialized:
            self.history[:] = frame
            self.initialized = True
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        return torch.from_numpy(self.history.reshape(1, -1))


def disable_robot_self_collision(spec: mujoco.MjSpec) -> None:
    """Disable robot self-contact while retaining terrain collisions."""
    for geom in spec.geoms:
        if geom.group == 1:
            geom.contype = 0


def scale_joint_limits(model: mujoco.MjModel, scale: float) -> None:
    """Expand or shrink limited hinge/slide ranges about their midpoints."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("--joint-limit-scale must be finite and positive")
    if scale == 1.0:
        return
    limited = model.jnt_limited.astype(bool)
    if not limited.any():
        return
    ranges = model.jnt_range[limited]
    mid = ranges.mean(axis=1, keepdims=True)
    model.jnt_range[limited] = mid + scale * (ranges - mid)


def make_native_model(slope: SlopeTerrainCfg | None = None, *,
                      training_terrain: TrainingTerrainCfg | None = None, task: str = "walk",
                      joint_limit_scale: float = 1.0,
                      disable_self_collision: bool = False) -> mujoco.MjModel:
    """Compile the robot and selected terrain."""
    return _make_native_scene(
        slope, training_terrain, task=task,
        joint_limit_scale=joint_limit_scale,
        disable_self_collision=disable_self_collision,
    )[0]


def _make_native_scene(
    slope: SlopeTerrainCfg | None, training_terrain: TrainingTerrainCfg | None,
    *, task: str = "walk", physics: MujocoCfg | None = None,
    joint_limit_scale: float = 1.0,
    disable_self_collision: bool = False,
) -> tuple[mujoco.MjModel, dict | None]:
    if slope is not None and training_terrain is not None:
        raise ValueError("Slope and training terrain are mutually exclusive")
    if training_terrain is not None and training_terrain.task != task:
        raise ValueError("Training terrain task differs from the robot task")
    spec = make_robot_cfg(task).build().spec
    if disable_self_collision:
        disable_robot_self_collision(spec)
    spec.visual.headlight.ambient = (0.4, 0.4, 0.4)
    spec.visual.headlight.diffuse = (0.7, 0.7, 0.7)
    spec.visual.headlight.specular = (0, 0, 0)
    spec.visual.rgba.haze = (0.65, 0.75, 0.85, 1)
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.35, 0.50, 0.65), rgb2=(0.82, 0.88, 0.94), width=512, height=3072,
    )
    spec.add_texture(
        name="ground_checker", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=(0.55, 0.62, 0.69), rgb2=(0.35, 0.42, 0.49), markrgb=(0.85, 0.88, 0.91),
        width=300, height=300,
    )
    textures = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ground_checker"
    spec.add_material(
        name="ground_material", textures=textures, texuniform=True,
        texrepeat=(2, 2), reflectance=0.05, rgba=(1, 1, 1, 1),
    )
    terrain_info = None
    if training_terrain is None:
        # Same nominal plane geometry/material as mjlab TerrainEntity. The
        # robot's priority-1 contact settings determine both engines' response.
        spec.worldbody.add_body(name="terrain").add_geom(
            name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(0, 0, 0.01), material="ground_material", group=0,
        )
    else:
        # An infinite z=0 plane would fill negative pits and duplicate contacts.
        terrain_info = add_training_terrain(spec, training_terrain)
    spec.worldbody.add_light(
        pos=(0, -3, 4), dir=(0.2, 0.3, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        ambient=(0.25, 0.25, 0.25), diffuse=(0.7, 0.7, 0.7), castshadow=True,
    )
    if slope is not None:
        add_slope(spec, slope)
    model = spec.compile()
    (physics or make_mujoco_cfg()).apply(model)
    scale_joint_limits(model, joint_limit_scale)
    if terrain_info is not None:
        # MuJoCo scales clipping distances by the entire model's extent.
        # The 120 x 200 m map otherwise clips away a robot viewed from 2 m.
        model.vis.map.znear = 0.01 / model.stat.extent
        model.vis.map.zfar = max(100.0, 2 * model.stat.extent) / model.stat.extent
    return model, terrain_info


class NativeWalkPlayer:
    """Single-robot native simulator. Episodes only reset on explicit request."""

    def __init__(self, actor: torch.nn.Module, command: tuple[float, float, float] = (0.3, 0, 0),
                 seed: int = 42, motor_delay: int | None = None,
                 imu_delay: float | None = None, slope: SlopeTerrainCfg | None = None,
                 joint_vel_obs_scale: float = domain.JOINT_VEL_OBS_SCALE,
                 gait_clock: dict | None = None,
                 training_terrain: TrainingTerrainCfg | None = None,
                 *, task: str = "walk", physics: MujocoCfg | None = None,
                 joint_limit_scale: float = 1.0, disable_self_collision: bool = False) -> None:
        if motor_delay is not None and not 0 <= motor_delay <= 5:
            raise ValueError("Motor delay must be between 0 and 5 physics steps")
        if imu_delay is not None:
            _validate_imu_delay(imu_delay)
        if not np.isfinite(joint_vel_obs_scale) or joint_vel_obs_scale <= 0:
            raise ValueError("Joint velocity observation scale must be positive and finite")
        self.joint_vel_obs_scale = joint_vel_obs_scale
        self.gait_clock = validate_gait_clock(gait_clock)
        self.joint_limit_scale = joint_limit_scale
        self.disable_self_collision = disable_self_collision
        self.model, self.training_terrain = _make_native_scene(
            slope, training_terrain, task=task, physics=physics,
            joint_limit_scale=joint_limit_scale, disable_self_collision=disable_self_collision,
        )
        self.physics_cfg = replace(physics or make_mujoco_cfg(), timestep=self.model.opt.timestep)
        self._physics = NativeHfieldCollision(self.model)
        self.spawn_origin = np.array(self.training_terrain["spawn_origin"] if self.training_terrain else (0, 0, 0))
        self.data = mujoco.MjData(self.model)
        self.actor = actor
        self.command = np.asarray(command, dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self.motor_delay = motor_delay
        self.imu_delay = imu_delay
        self.base_id = self.model.body("base_link").id
        self.policy_joint_names = ISAAC_JOINT_NAMES
        self.qpos_ids = np.array([self.model.joint(name).qposadr[0] for name in self.policy_joint_names])
        self._ankle_qpos_ids = self.qpos_ids[ankle_indices(ISAAC_JOINT_NAMES, torch.device("cpu")).numpy()]
        self._ankle_positions = np.zeros((DECIMATION, 2, 2), dtype=np.float32)
        self.qvel_ids = np.array([self.model.joint(name).dofadr[0] for name in self.policy_joint_names])
        self.ctrl_ids = np.array([self.model.actuator(name).id for name in self.policy_joint_names])
        self.default_position = np.array(control_default_positions(task), dtype=np.float32)
        kernel = MotorTorqueKernel(task).eval()
        self.motor_groups = kernel.groups
        sample = torch.from_numpy(self.default_position[None])
        with torch.inference_mode():
            inputs = (sample, torch.zeros_like(sample), sample)
            self.torque = torch.jit.trace(kernel, inputs, check_trace=False)
            # Warm up TorchScript outside rollout timing.
            for _ in range(3):
                self.torque(*inputs)
        self.target_history = np.zeros((6, len(ISAAC_JOINT_NAMES)), dtype=np.float32)
        self.target_lags = np.zeros(len(ISAAC_JOINT_NAMES), dtype=np.int64)
        self.last_action = np.zeros(len(ISAAC_JOINT_NAMES), dtype=np.float32)
        self.reset()

    def set_command(self, command: np.ndarray) -> None:
        """Update this control frame, preserving all previous history frames."""
        if np.shape(command) != (3,) or not np.isfinite(command).all():
            raise ValueError("Command must contain finite vx, vy and yaw rate")
        self.command[:] = command
        self.observations.history[-1, 6:9] = self.command
        if self.gait_clock is not None:
            self.observations.history[-1, 72:76] = self.observations.gait_features(self.command)

    def current_imu(self) -> np.ndarray:
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        # cvel angular velocity is world aligned; training projects using the
        # link frame, not MuJoCo's generally rotated principal-inertia frame.
        angular_velocity = rotation.T @ self.data.cvel[self.base_id, :3]
        gravity = rotation.T @ np.array((0.0, 0.0, -1.0))
        return np.concatenate((angular_velocity, gravity)).astype(np.float32)

    def policy_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self.qpos_ids].copy(), self.data.qvel[self.qvel_ids].copy()

    def body_velocity(self) -> np.ndarray:
        """Return COM forward/lateral velocity and body yaw rate for reporting."""
        world_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
            self.base_id, world_velocity, 0,
        )
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        linear = rotation.T @ world_velocity[3:]
        angular = rotation.T @ world_velocity[:3]
        return np.array((linear[0], linear[1], angular[2]))

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = (0, 0, INITIAL_ROOT_HEIGHT, 1, 0, 0, 0)
        self.data.qpos[:3] += self.spawn_origin
        self.data.qpos[self.qpos_ids] = self.default_position
        self._physics.forward(self.data)
        self.last_action.fill(0)
        self._ankle_positions.fill(0)
        self.target_history[:] = self.default_position
        self.target_cursor = 0
        self.target_initialized = False
        for ids in self.motor_groups:
            lag = (self.rng.integers(domain.MOTOR_DELAY_STEPS[0], domain.MOTOR_DELAY_STEPS[1] + 1)
                   if self.motor_delay is None else self.motor_delay)
            self.target_lags[ids] = lag
        self.imu_delay_s = self.rng.uniform(*domain.IMU_DELAY_S) if self.imu_delay is None else self.imu_delay
        self.observations = WalkObservation(self.imu_delay_s, self.joint_vel_obs_scale, gait_clock=self.gait_clock)
        self.observations.reset(self.current_imu())
        position, velocity = self.policy_joint_state()
        self.observation = self.observations.compute(
            self.command, position - self.default_position, velocity, self.last_action,
        )

    def delayed_target(self, target: np.ndarray) -> np.ndarray:
        if not self.target_initialized:
            self.target_history[:] = target
            self.target_initialized = True
        self.target_history[self.target_cursor] = target
        delayed = self.target_history[
            (self.target_cursor - self.target_lags) % len(self.target_history),
            np.arange(len(ISAAC_JOINT_NAMES)),
        ]
        self.target_cursor = (self.target_cursor + 1) % len(self.target_history)
        return delayed

    @torch.inference_mode()
    def step(self) -> None:
        action = self.actor(self.observation).detach().cpu().numpy()[0]
        if action.shape != self.last_action.shape or not np.isfinite(action).all():
            raise FloatingPointError("Policy produced invalid actions")
        self.last_action[:] = action
        target = self.default_position + ACTION_SCALE * np.clip(action, -ACTION_LIMIT, ACTION_LIMIT)
        self._advance_physics(target)
        self.observations.advance_gait(self.command)
        position, velocity = self.policy_joint_state()
        self.observation = self.observations.compute(
            self.command, position - self.default_position, velocity, self.last_action,
        )

    def _advance_physics(self, target: np.ndarray) -> None:
        """Shared 500 Hz motor/IMU path for both policy contracts."""
        target = target.astype(np.float32, copy=True)
        project_targets_(torch.from_numpy(target))
        for substep in range(DECIMATION):
            motor_position, motor_velocity = self.policy_joint_state()
            position = torch.from_numpy(motor_position.astype(np.float32)[None])
            velocity = torch.from_numpy(motor_velocity.astype(np.float32)[None])
            delayed = torch.from_numpy(self.delayed_target(target)[None])
            effort = self.torque(position, velocity, delayed).numpy()[0]
            self.data.ctrl[self.ctrl_ids] = effort
            self._physics.step(self.data)
            # MuJoCo mj_step leaves derived poses at pre-integration state.
            self._physics.forward(self.data)
            self._ankle_positions[substep] = self.data.qpos[self._ankle_qpos_ids]
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise FloatingPointError("Non-finite native MuJoCo state")
            self.observations.append_imu(self.current_imu())

    def ground_height(self) -> float:
        """Local training surface for fall diagnostics; outside the map use z=0."""
        if self.training_terrain is None:
            return 0.0
        point = self.data.xpos[self.base_id].copy()
        point[2] = max(2.0, point[2] + 1.0)
        # Group 0 contains the static terrain. Robot collision/visual groups
        # are 1/2; flg_static=1 alone would also intersect the robot itself.
        distance = mujoco.mj_ray(
            self.model, self.data, point, np.array((0.0, 0.0, -1.0)),
            np.array((1, 0, 0, 0, 0, 0), dtype=np.uint8), 1, -1,
            np.zeros(1, dtype=np.int32),
        )
        return float(point[2] - distance) if distance >= 0 else 0.0

    def fallen(self) -> bool:
        return bool(self.data.xpos[self.base_id, 2] - self.ground_height() < 0.20
                    or self.data.xmat[self.base_id, 8] < 0.20
                    or ankle_limit_exceeded(torch.from_numpy(self._ankle_positions)))

    @property
    def fall_criterion(self) -> str:
        height = "base_height - local_terrain_height" if self.training_terrain else "base_height"
        return f"{height} < 0.20 m or upright_cosine < 0.20 or ankle_excess > {FAILURE_MARGIN_RAD:g} rad"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("walk", "dance"), default="walk")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--motion-file", type=Path, help="Dance: 50 Hz Mini3 motion NPZ")
    parser.add_argument("--motion-start-step", type=int, default=0,
                        help="Dance: initial/reset reference frame, zero-based")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--video", type=Path, metavar="MP4",
        help="Write a 50 Hz offscreen H.264 MP4 while running headless; implies --headless "
             "(set MUJOCO_GL=egl on machines without a display)",
    )
    parser.add_argument("--report", type=Path, help="Write playback metrics as JSON")
    parser.add_argument("--steps", type=int, default=1000, help="50 Hz steps in headless mode")
    parser.add_argument("--vx", type=float, default=0.3)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument(
        "--lateral-speed-limit", type=float,
        help=f"Walk keyboard vy limit in m/s (default: ±{DEFAULT_WALK_LATERAL_SPEED_LIMIT:g}); "
             "overrides the saved lateral range without clamping explicit --vy",
    )
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--terrain", choices=("flat", "slope", "training"), default=None,
                        help="Restore saved terrain by default; training uses the task's source mixed terrain and --seed")
    parser.add_argument("--terrain-patch", type=int, nargs=2, metavar=("ROW", "COL"),
                        help="Training spawn block (zero-based); defaults: walk first initial rough block, dance 0 0")
    parser.add_argument("--terrain-height-scale", type=float,
                        help="--terrain training: multiply heights and spawn elevations "
                             "(walk only; default: saved run value, otherwise 1; 0 is level)")
    parser.add_argument("--slope-terrain", "--slope_terrain", dest="terrain", action="store_const", const="slope")
    parser.add_argument("--slope-angle-deg", type=float, default=10.0)
    parser.add_argument("--slope-length", type=float, help="Ramp surface length in m; default: seeded sample in [1, 3]")
    parser.add_argument("--slope-start-x", type=float, default=3.0)
    parser.add_argument("--slope-width", type=float, default=10.0)
    parser.add_argument("--slope-platform-length", type=float, default=5.0)
    parser.add_argument("--show-collision", action="store_true", help="Show collision primitives in addition to visual meshes")
    parser.add_argument("--show-com-projection", action="store_true",
                        help="Walk viewer: show whole-robot COM projected vertically onto terrain as a red sphere")
    parser.add_argument(
        "--joint-limit-scale", type=float, default=1.0,
        help="Scale limited joint ranges about their midpoints",
    )
    parser.add_argument(
        "--disable-self-collision", action="store_true",
        help="Disable robot self-collision while keeping terrain/ground contact",
    )
    parser.add_argument("--seed", type=int, help="Default: recorded training seed")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer simulation speed relative to wall time")
    parser.add_argument("--motor-delay", type=int, help="Override motor delay in physics steps (0–5)")
    parser.add_argument("--imu-delay", type=float,
                        help=f"Fix IMU delay in seconds (0–{domain.IMU_DELAY_S[1]}). By default each reset "
                             f"samples uniformly from {domain.IMU_DELAY_S[0]} to {domain.IMU_DELAY_S[1]} s.")
    parser.add_argument(
        "--joint-vel-obs-scale", type=float,
        help="Joint velocity scale recorded by the policy",
    )
    parser.add_argument("--reset-on-fall", action="store_true",
                        help="Reset on low base clearance, loss of balance or excessive ankle travel")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--start-from-default-pos", dest="start_from_default_pos", action="store_true", default=None)
    startup.add_argument("--start-from-motion", dest="start_from_default_pos", action="store_false")
    args = parser.parse_args(argv)
    args.motion_override = args.motion_file is not None
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if args.steps < 1 or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--steps and --speed must be positive")
    if not np.isfinite((args.vx, args.vy, args.yaw_rate)).all():
        parser.error("Velocity commands must be finite")
    if not np.isfinite(args.joint_limit_scale) or args.joint_limit_scale <= 0:
        parser.error("--joint-limit-scale must be finite and positive")
    lateral_speed_limit_source = "cli" if args.lateral_speed_limit is not None else "default"
    if args.task != "walk" and args.show_com_projection:
        parser.error("--show-com-projection is walk-only")
    if args.task == "dance" and args.lateral_speed_limit is not None:
        parser.error("--lateral-speed-limit is walk-only")
    if args.task == "walk":
        if args.lateral_speed_limit is None:
            args.lateral_speed_limit = DEFAULT_WALK_LATERAL_SPEED_LIMIT
        try:
            resolve_walk_keyboard_bounds(None, args.lateral_speed_limit)
        except ValueError as error:
            parser.error(str(error))
    from .playback_config import resolve_playback_settings
    try:
        saved_settings = resolve_playback_settings(args.checkpoint, args.task)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.physics = saved_settings["physics"]
    for name in ("terrain", "seed", "motion_file"):
        if getattr(args, name) is None:
            setattr(args, name, saved_settings[name])
    if args.terrain == "training" and args.terrain_height_scale is None:
        args.terrain_height_scale = saved_settings["terrain_height_scale"]
    if args.terrain_patch is not None and args.terrain != "training":
        parser.error("--terrain-patch requires --terrain training")
    if args.terrain_height_scale is not None and args.terrain != "training":
        parser.error("--terrain-height-scale requires --terrain training")
    if args.video is not None:
        if args.video.suffix.lower() != ".mp4":
            parser.error("--video path must end with .mp4")
        args.headless = True
    torch.set_num_threads(1)
    if args.task == "dance":
        from .sim2sim_dance import run_dance
        try:
            run_dance(args)
        except (ValueError, FileNotFoundError, RuntimeError) as error:
            parser.error(str(error))
        return
    if args.motion_file is not None or args.motion_start_step != 0 or args.start_from_default_pos is not None:
        parser.error("--motion-file and --motion-start-step require --task dance")
    try:
        joint_vel_obs_scale = resolve_joint_vel_obs_scale(
            args.checkpoint, task="walk", requested=args.joint_vel_obs_scale,
        )
        gait_clock = resolve_gait_clock(args.checkpoint, task="walk")
        training_command_bounds = resolve_walk_command_bounds(args.checkpoint)
        slope = None
        training_terrain = (TrainingTerrainCfg(
            seed=args.seed, patch=tuple(args.terrain_patch) if args.terrain_patch else None,
            height_scale=1.0 if args.terrain_height_scale is None else args.terrain_height_scale,
        ) if args.terrain == "training" else None)
        if args.terrain == "slope":
            terrain_rng = np.random.default_rng(args.seed)
            # Preserve the source draw order, including its fixed-angle draw.
            angle = float(terrain_rng.uniform(args.slope_angle_deg, args.slope_angle_deg))
            length = float(terrain_rng.uniform(1, 3)) if args.slope_length is None else args.slope_length
            slope = SlopeTerrainCfg(angle, length, args.slope_start_x, args.slope_width, args.slope_platform_length)
        player = NativeWalkPlayer(
            load_actor(args.checkpoint), (args.vx, args.vy, args.yaw_rate),
            args.seed, args.motor_delay, args.imu_delay, slope,
            joint_vel_obs_scale=joint_vel_obs_scale, gait_clock=gait_clock,
            training_terrain=training_terrain, physics=args.physics,
            joint_limit_scale=args.joint_limit_scale,
            disable_self_collision=args.disable_self_collision,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Native MuJoCo CPU: nominal {args.terrain} ground, 500 Hz motors/IMU, 50 Hz policy; no training randomization.", flush=True)
    print(f"Joint limit scale: {args.joint_limit_scale:g}; "
          f"self-collision: {'disabled' if args.disable_self_collision else 'enabled'}.", flush=True)
    requested_integrator = "discrete"
    effective_integrator = mujoco.mjtIntegrator(player.model.opt.integrator).name.removeprefix("mjINT_").lower()
    integrator_reason = None
    if effective_integrator != requested_integrator:
        integrator_reason = "Explicit saved physics setting."
        print(f"Integrator: {effective_integrator} (requested {requested_integrator}). {integrator_reason}", flush=True)
    print(f"Joint velocity observation scale: {joint_vel_obs_scale:g}", flush=True)
    if player.training_terrain is not None:
        info = player.training_terrain
        print(f"Current training terrain: seed={info['seed']}, height_scale={info['height_scale']:g}, "
              f"patch={info['patch']} ({info['patch_type']}), "
              f"spawn_origin={info['spawn_origin']}, rough/flat={info['rough_patch_count']}/{info['flat_patch_count']}; "
              "regular height fields without steep-slope correction.", flush=True)
    if slope is not None:
        print(f"Slope: start={slope.start_x:g}m, angle={slope.angle_deg:g}deg, surface_length={slope.length:.3f}m, "
              f"height={slope.height:.3f}m, width={slope.width:g}m, platform_length={slope.platform_length:g}m", flush=True)
    print("No episode timeout. Fall reset: " + ("enabled" if args.reset_on_fall else "disabled"), flush=True)
    if not args.headless:
        print("Click the MuJoCo window to focus. Keypad/top row: 8/2 forward/back, 4/6 left/right, "
              "7/9 turn left/right; each press changes speed by 0.1. 5: stop; 0: stop and reset; "
              "R: reset pose; F: camera follow.", flush=True)
    video = None
    if args.video is not None:
        from .sim2sim_video import PlaybackVideoWriter
        try:
            video = PlaybackVideoWriter(
                player.model, args.video, trackbody_id=player.base_id,
                fps=1.0 / CONTROL_DT, show_collision=args.show_collision,
            )
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(f"Recording headless video to {video.path} at {1.0 / CONTROL_DT:g} Hz.", flush=True)
    keyboard_command_bounds = resolve_walk_keyboard_bounds(training_command_bounds, args.lateral_speed_limit)
    keyboard_command_bounds_source = (
        "saved_config+lateral_speed_limit" if training_command_bounds is not None
        else "default+lateral_speed_limit"
    )
    controls = KeyboardControls(player.command, command_bounds=keyboard_command_bounds)
    # Compare CLI doubles, not player.command's float32 representation of e.g. 0.2.
    outside_training_range = [
        axis for axis, value, bounds in zip(
            WALK_COMMAND_AXES, (args.vx, args.vy, args.yaw_rate), training_command_bounds or (),
        ) if not bounds[0] <= value <= bounds[1]
    ]
    print("Keyboard command bounds (" + keyboard_command_bounds_source + ")"
          + ": " + ", ".join(f"{axis}=[{low:g}, {high:g}]"
                             for axis, (low, high) in zip(WALK_COMMAND_AXES, keyboard_command_bounds)), flush=True)
    if outside_training_range:
        print("Explicit initial command exceeds the recorded training range on "
              + ", ".join(outside_training_range) + "; keeping it for playback evaluation.", flush=True)
    key_events: SimpleQueue[int] = SimpleQueue()
    command_changes = []
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as native_viewer
        context = native_viewer.launch_passive(
            player.model, player.data,
            key_callback=key_events.put,
            show_left_ui=False, show_right_ui=False,
        )
    steps = resets = falls = 0
    was_fallen = False
    first_fall = None
    measured_velocity = player.body_velocity()
    velocity_sum = np.zeros(3)
    velocity_error_squared = np.zeros(3)
    height_sum = 0.0
    minimum_height = float(player.data.xpos[player.base_id, 2])
    roll_samples, roll_rate_samples = [], []
    posture_episode_steps = 0
    posture_episode_fallen = False
    text_updater = None
    started = time.perf_counter()
    try:
        with context as viewer:
            if viewer is not None:
                text_updater = ViewerTextUpdater(viewer)
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = player.base_id
                viewer.cam.distance = 2.0
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -15
            while (steps < args.steps if args.headless else viewer.is_running()):
                frame_started = time.perf_counter()
                printed_status = False
                while True:
                    try:
                        key = key_events.get_nowait()
                    except Empty:
                        break
                    if controls.handle_key(key):
                        player.set_command(controls.command)
                        command_changes.append({"step": steps, "key": key, "command": controls.command.tolist()})
                        print(playback_status(player.command, measured_velocity, controls.follow_camera), flush=True)
                        printed_status = True
                if controls.reset_requested:
                    player.reset()
                    controls.reset_requested = False
                    resets += 1
                    was_fallen = False
                    posture_episode_steps = 0
                    posture_episode_fallen = False
                player.step()
                steps += 1
                if video is not None:
                    video.capture(player.data)
                posture_episode_steps += 1
                measured_velocity = player.body_velocity()
                if viewer is not None and not printed_status and steps % STATUS_PERIOD_STEPS == 0:
                    print(playback_status(player.command, measured_velocity, controls.follow_camera), flush=True)
                velocity_sum += measured_velocity
                velocity_error_squared += (measured_velocity - player.command) ** 2
                height = float(player.data.xpos[player.base_id, 2])
                height_sum += height
                minimum_height = min(minimum_height, height)
                fallen = player.fallen()
                posture_episode_fallen = posture_episode_fallen or fallen
                if args.report and args.task == "walk" and posture_episode_steps * CONTROL_DT > 2.0 and not posture_episode_fallen:
                    imu = player.current_imu()
                    roll_samples.append(float(np.arctan2(-imu[4], -imu[5])))
                    roll_rate_samples.append(float(imu[0]))
                if fallen and not was_fallen:
                    falls += 1
                    first_fall = steps * CONTROL_DT if first_fall is None else first_fall
                    print(f"Fall detected at simulation t={steps * CONTROL_DT:.2f}s, base height={player.data.xpos[player.base_id, 2]:.3f}m", flush=True)
                was_fallen = fallen
                if fallen and args.reset_on_fall:
                    player.reset()
                    resets += 1
                    was_fallen = False
                    posture_episode_steps = 0
                    posture_episode_fallen = False
                if viewer is not None:
                    with viewer.lock():
                        # MuJoCo's top-row 0/2 shortcuts run before its Python
                        # callback. Restore these groups so control keys cannot
                        # make the terrain or robot visual meshes disappear.
                        viewer.opt.geomgroup[0] = 1
                        viewer.opt.geomgroup[1] = int(args.show_collision)
                        viewer.opt.geomgroup[2] = 1
                        # F is reserved for following the robot, so suppress
                        # the viewer's built-in contact-force toggle as well.
                        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 0
                        viewer.cam.type = (mujoco.mjtCamera.mjCAMERA_TRACKING if controls.follow_camera
                                           else mujoco.mjtCamera.mjCAMERA_FREE)
                        viewer.cam.trackbodyid = player.base_id if controls.follow_camera else -1
                        if args.show_com_projection:
                            update_com_projection(player.model, player.data, viewer.user_scn, player.base_id)
                    text_updater.publish((
                        mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "Command vx / vy / yaw\nMeasured vx / vy / yaw\n8/2 forward | 4/6 lateral | 7/9 yaw\n5 stop | 0 stop+reset | R reset | F follow",
                        f"{player.command[0]:+.2f} / {player.command[1]:+.2f} / {player.command[2]:+.2f}\n"
                        f"{measured_velocity[0]:+.2f} / {measured_velocity[1]:+.2f} / {measured_velocity[2]:+.2f}\n\n"
                        f"Follow: {'on' if controls.follow_camera else 'off'} | Terrain: {args.terrain}",
                    ))
                    viewer.sync()
                    remaining = CONTROL_DT / args.speed - (time.perf_counter() - frame_started)
                    if remaining > 0:
                        time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        if video is not None:
            video.close()
            print(f"Video: {video.path} ({video.frames} frames)", flush=True)
        # Exiting the viewer context first releases any native HUD send.
        if text_updater is not None:
            text_updater.close()
    elapsed = time.perf_counter() - started
    print(f"Native playback: {steps} steps, {steps * CONTROL_DT:.2f}s simulated in {elapsed:.2f}s "
          f"({steps * CONTROL_DT / max(elapsed, 1e-9):.2f}x real time), falls={falls}, resets={resets}, "
          f"first_fall_s={first_fall}, minimum_height={minimum_height:.3f}m")
    velocity = velocity_sum / max(steps, 1)
    velocity_rmse = np.sqrt(velocity_error_squared / max(steps, 1))
    print(f"Mean body velocity: vx={velocity[0]:.3f}m/s, vy={velocity[1]:.3f}m/s, "
          f"yaw_rate={velocity[2]:.3f}rad/s; final_command=({player.command[0]:g}, {player.command[1]:g}, {player.command[2]:g})")
    print(f"Tracking RMSE: vx={velocity_rmse[0]:.3f}m/s, vy={velocity_rmse[1]:.3f}m/s, "
          f"yaw_rate={velocity_rmse[2]:.3f}rad/s")
    if args.report:
        def velocity_dict(values: np.ndarray) -> dict[str, float]:
            return dict(zip(("vx", "vy", "yaw_rate"), map(float, values), strict=True))

        report = {
            "checkpoint": str(args.checkpoint.resolve()),
            "backend": "native_mujoco_cpu",
            "robot_model": ROBOT_MODEL, "mjcf_path": str(MJCF_PATH),
            "physics": asdict(player.physics_cfg),
            "heightfield_contacts": "corrected_warp_cpu" if player._physics.enabled else "none",
            "mujoco_version": mujoco.__version__,
            "requested_integrator": requested_integrator,
            "effective_integrator": effective_integrator,
            "integrator_fallback_reason": integrator_reason,
            "terrain": args.terrain,
            "slope": asdict(slope) if slope is not None else None,
            "training_terrain": player.training_terrain,
            "randomization": False,
            "observation_noise": False,
            "joint_vel_obs_scale": joint_vel_obs_scale,
            "gait_clock": gait_clock,
            "joint_limit_scale": player.joint_limit_scale,
            "policy_joint_names": list(ISAAC_JOINT_NAMES),
            "seed": args.seed,
            "physics_dt": player.model.opt.timestep,
            "motor_dt": PHYSICS_DT,
            "control_dt": CONTROL_DT,
            "motor_delay_override_steps": args.motor_delay,
            "motor_delay_steps_by_policy_joint": player.target_lags.tolist(),
            "imu_delay_override_s": args.imu_delay, "imu_delay_s": player.imu_delay_s,
            "reset_on_fall": args.reset_on_fall,
            "fall_criterion": player.fall_criterion,
            "headless": args.headless,
            "video": video.report() if video is not None else None,
            "steps": steps,
            "simulated_seconds": steps * CONTROL_DT,
            "wall_seconds": elapsed,
            "realtime_factor": steps * CONTROL_DT / max(elapsed, 1e-9),
            "falls": falls,
            "resets": resets,
            "first_fall_seconds": first_fall,
            "minimum_base_height_m": minimum_height,
            "mean_base_height_m": height_sum / max(steps, 1),
            "final_base_height_m": float(player.data.xpos[player.base_id, 2]),
            "command": velocity_dict(player.command),
            "initial_command": velocity_dict(np.array((args.vx, args.vy, args.yaw_rate))),
            "training_command_bounds": dict(zip(WALK_COMMAND_AXES, training_command_bounds))
                                       if training_command_bounds is not None else None,
            "keyboard_command_bounds": dict(zip(WALK_COMMAND_AXES, keyboard_command_bounds)),
            "keyboard_command_bounds_source": keyboard_command_bounds_source,
            "keyboard_lateral_speed_limit": args.lateral_speed_limit,
            "keyboard_lateral_speed_limit_source": lateral_speed_limit_source,
            "initial_command_outside_training_range": outside_training_range,
            "command_changes": command_changes,
            "mean_body_velocity": velocity_dict(velocity),
            "tracking_rmse": velocity_dict(velocity_rmse),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.task == "walk":
            from .walk_posture import roll_statistics
            report["steady_state_roll"] = {
                "warmup_seconds_per_episode": 2.0,
                "sampling": "after_control_step; excludes_first_fall_and_later_until_reset",
                "sample_seconds": len(roll_samples) * CONTROL_DT,
                "sample_fraction": len(roll_samples) / max(steps, 1),
                **roll_statistics(torch.tensor(roll_samples), torch.tensor(roll_rate_samples)),
            }
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
