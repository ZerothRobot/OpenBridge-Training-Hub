"""Restore recorded nominal training settings for either playback entry point."""

from dataclasses import fields
import json
import math
from pathlib import Path
import warnings

from .checkpoint import _metadata_mapping
from .physics import make_mujoco_cfg
from .robot import ROBOT_MODEL

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LOCAL_MOTION_DIR = _REPO_ROOT / "data" / "motions"
DEFAULT_WALK_COMMAND_BOUNDS = ((-0.5, 0.8), (-0.4, 0.4), (-1.57, 1.57))
DEFAULT_WALK_LATERAL_SPEED_LIMIT = 0.4
WALK_COMMAND_AXES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
DANCE_CONTACT_OPTIONS = (
    "allow_elbow_contact", "allow_hip_yaw_contact", "dance_foot_clearance_m",
    "dance_swing_reference_height_m", "dance_contact_window_s",
)


def resolve_walk_command_bounds(checkpoint: Path) -> tuple[tuple[float, float], ...] | None:
    """Read the command limits saved with the policy."""
    config = _run_config(checkpoint)
    if config.get("task", "walk") != "walk":
        raise ValueError("Walk command bounds require a walking checkpoint")
    env = _metadata_mapping(config.get("env"), "Run environment")
    commands = _metadata_mapping(env.get("commands"), "Run commands")
    twist = _metadata_mapping(commands.get("twist"), "Run twist command")
    if "ranges" not in twist:
        return None
    ranges = _metadata_mapping(twist["ranges"], "Run twist ranges")
    bounds = []
    for axis in WALK_COMMAND_AXES:
        values = ranges.get(axis)
        if (not isinstance(values, (list, tuple)) or len(values) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(value) for value in values)
                or values[0] > values[1]):
            raise ValueError(f"Saved walk command range {axis} must contain two finite ordered numbers")
        bounds.append(tuple(float(value) for value in values))
    return tuple(bounds)


def resolve_walk_keyboard_bounds(
    training_bounds: tuple[tuple[float, float], ...] | None,
    lateral_speed_limit: float = DEFAULT_WALK_LATERAL_SPEED_LIMIT,
) -> tuple[tuple[float, float], ...]:
    """Apply the playback lateral limit without changing the saved training range."""
    if (isinstance(lateral_speed_limit, bool)
            or not isinstance(lateral_speed_limit, (int, float))
            or not math.isfinite(lateral_speed_limit) or lateral_speed_limit <= 0):
        raise ValueError("--lateral-speed-limit must be positive and finite")
    bounds = training_bounds if training_bounds is not None else DEFAULT_WALK_COMMAND_BOUNDS
    return (bounds[0], (-float(lateral_speed_limit), float(lateral_speed_limit)), bounds[2])


def resolve_dance_reset_ratio(checkpoint: Path | None = None,
                             requested: float | None = None) -> float:
    """Use 20% for new training; retain an existing run's recorded reset mix."""
    ratio = requested
    if ratio is None and checkpoint is not None:
        config = _run_config(checkpoint)
        env = _metadata_mapping(config.get("env"), "Run environment")
        commands = _metadata_mapping(env.get("commands"), "Run commands")
        motion = _metadata_mapping(commands.get("motion"), "Run motion command")
        ratio = motion.get("reset_to_default_ratio")
    if ratio is None:
        ratio = 0.2
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("--dance-reset-to-default-ratio must be finite and in [0, 1]")
    return float(ratio)


def resolve_motion_file(path: str | Path | None) -> Path | None:
    """Prefer the recorded path; fall back to vendored ``data/motions/<name>``."""
    if path is None:
        return None
    recorded = Path(path).expanduser()
    if recorded.is_file():
        return recorded
    local = _LOCAL_MOTION_DIR / recorded.name
    if local.is_file():
        warnings.warn(
            f"Recorded motion path is unavailable ({recorded}); using local {local}.",
            UserWarning,
            stacklevel=2,
        )
        return local
    return recorded


def _run_config(checkpoint: Path) -> dict:
    config_path = checkpoint.parent / "config.json"
    if not config_path.exists() and checkpoint.parent.name == "exported":
        config_path = checkpoint.parent.parent / "config.json"
    return _metadata_mapping(json.loads(config_path.read_text()) if config_path.is_file() else {}, "Run config")


def resolve_playback_settings(checkpoint: Path, task: str, *, motion_file: Path | None = None) -> dict:
    """Restore terrain, simulation and task settings."""
    checkpoint = Path(checkpoint)
    config = _run_config(checkpoint)
    if config.get("task", task) != task:
        raise ValueError("Run config task differs from the requested playback task")
    env = _metadata_mapping(config.get("env"), "Run environment")
    scene = _metadata_mapping(env.get("scene"), "Run scene")
    terrain = _metadata_mapping(scene.get("terrain"), "Run terrain")
    generator = _metadata_mapping(terrain.get("terrain_generator"), "Run terrain generator")
    from .shared_terrain import LAYOUT_VERSION
    if generator and generator.get("layout_version") != LAYOUT_VERSION:
        raise ValueError("Playback requires the shared terrain layout")
    dispatch = _metadata_mapping(generator.get("sub_terrains"), "Run terrain dispatcher")
    shared = _metadata_mapping(dispatch.get("shared"), "Run shared terrain")
    patches = _metadata_mapping(shared.get("patches"), "Run terrain patches")
    gravel = _metadata_mapping(patches.get("gravel"), "Run gravel terrain")
    physics = make_mujoco_cfg()
    model = _metadata_mapping(config.get("model"), "Run model")
    if model.get("robot_model", ROBOT_MODEL) != ROBOT_MODEL:
        raise ValueError("Playback robot model does not match")
    sim = _metadata_mapping(env.get("sim"), "Run simulation")
    saved = _metadata_mapping(sim.get("mujoco"), "Run MuJoCo physics")
    for field in fields(physics):
        if field.name in saved:
            setattr(physics, field.name, saved[field.name])
    if physics.integrator != "discrete" or physics.timestep != 0.002:
        raise ValueError("Playback requires discrete 500 Hz physics")
    motion = _metadata_mapping(config.get("motion"), "Run motion")
    recorded = resolve_motion_file(motion.get("path"))
    contacts = {}
    if task == "dance" and (motion_file is None or (recorded and motion_file.resolve() == recorded.resolve())):
        saved = _metadata_mapping(config.get("dance_contacts"), "Dance contacts")
        contacts = {name: saved[name] for name in DANCE_CONTACT_OPTIONS if name in saved}

    return {
        "terrain": "flat" if terrain.get("terrain_type") == "plane" else "training",
        "seed": env.get("seed") if env.get("seed") is not None else 42,
        "terrain_height_scale": gravel.get("height_scale", 1.0),
        "motion_file": recorded,
        "dance_contacts": contacts,
        "dance_reset_to_default_ratio": resolve_dance_reset_ratio(checkpoint) if task == "dance" else None,
        "physics": physics,
    }
