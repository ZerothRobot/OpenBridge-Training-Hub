"""Resolve observation settings before constructing a checkpoint's environment."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import torch

from .control import ISAAC_JOINT_NAMES
from .domain_randomization import JOINT_VEL_OBS_SCALE
from .robot import ROBOT_MODEL
from .walk_phase import DISABLED_GAIT_CLOCK, validate_gait_clock


def validate_control_contract(checkpoint: Path | None, *, task: str) -> None:
    """Check task and joint ordering before loading weights."""
    if checkpoint is None:
        return
    _, contract = _load_policy_metadata(Path(checkpoint))
    if contract.get("task") != task:
        raise ValueError(f"Checkpoint task must be {task!r}")
    if contract.get("robot_model") != ROBOT_MODEL:
        raise ValueError("Checkpoint robot model does not match")
    if contract.get("controller") != "joint_pd":
        raise ValueError("Checkpoint controller does not match joint PD")
    if contract.get("control_space") != "joint" or contract.get("joint_names") != list(ISAAC_JOINT_NAMES):
        raise ValueError("Checkpoint joint order does not match")
    if task == "dance" and (contract.get("motion_command_space") != "joint"
                            or contract.get("motion_joint_names") != list(ISAAC_JOINT_NAMES)):
        raise ValueError("Dance reference joint order does not match")


def _metadata_mapping(value: Any, name: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _positive_scale(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name}={value!r} must be a finite and positive number")
    return float(value)


def _load_policy_metadata(checkpoint: Path) -> tuple[Mapping, Mapping]:
    """Read a PT checkpoint or an exported ONNX actor's adjacent contract."""
    if checkpoint.suffix.lower() == ".onnx":
        metadata = checkpoint.with_suffix(".json")
        if not metadata.is_file():
            raise ValueError(f"ONNX policy requires its adjacent metadata file: {metadata}")
        return {}, _metadata_mapping(json.loads(metadata.read_text()), "ONNX policy contract")
    saved = _metadata_mapping(torch.load(checkpoint, map_location="cpu", weights_only=True), "Checkpoint")
    infos = _metadata_mapping(saved.get("infos"), "Checkpoint infos")
    return saved, _metadata_mapping(infos.get("policy_contract"), "Checkpoint policy_contract")


def resolve_gait_clock(
    checkpoint: Path | None,
    *,
    task: str,
    requested: dict | None = None,
) -> dict | None:
    """Restore gait phase settings without changing the observation layout."""
    if task not in ("walk", "dance"):
        raise ValueError(f"Unknown task: {task}")
    if requested is not None:
        _metadata_mapping(requested, "Requested gait_clock")
    if checkpoint is None:
        result = validate_gait_clock(requested)
        if task != "walk" and result is not None:
            raise ValueError("Gait clock is only supported for walk")
        return result
    checkpoint = Path(checkpoint)
    saved, contract = _load_policy_metadata(checkpoint)
    saved_task = contract.get("task")
    if saved_task is not None and saved_task != task:
        raise ValueError(f"Checkpoint task={saved_task!r} disagrees with requested task={task!r}")
    clock = contract.get("gait_clock")
    if isinstance(clock, Mapping):
        # Ignore inactive flags in saved metadata, but validate all numeric fields.
        clock = {k: v for k, v in clock.items() if k in DISABLED_GAIT_CLOCK or v is not False}
    input_shape = _metadata_mapping(contract.get("input"), "Checkpoint input").get("shape")
    actor_state = saved.get("actor_state_dict", {})
    if isinstance(actor_state, Mapping):
        weights = actor_state.get("mlp.0.weight")
        if isinstance(weights, torch.Tensor) and weights.ndim == 2:
            input_shape = [1, weights.shape[1]]
    result = validate_gait_clock(clock)
    if task != "walk":
        if result is not None or validate_gait_clock(requested) is not None:
            raise ValueError("Gait clock is only supported for walk")
        return None
    if input_shape == [1, 760] and result is None:
        raise ValueError("760-input walking checkpoint is missing its gait_clock metadata")
    if input_shape == [1, 720] and result is not None:
        raise ValueError("720-input walking checkpoint cannot contain an enabled gait_clock")
    if requested is not None:
        baseline = result if result is not None else DISABLED_GAIT_CLOCK
        candidate = validate_gait_clock({**baseline, **requested})
        if candidate != result:
            raise ValueError(f"Checkpoint gait_clock={result!r} disagrees with requested gait_clock={candidate!r}")
    return result


def resolve_joint_vel_obs_scale(
    checkpoint: Path | None,
    *,
    task: str,
    requested: float | None = None,
) -> float:
    """Validate the observation scale for training and playback."""
    if task not in ("walk", "dance"):
        raise ValueError(f"Unknown task: {task}")
    if requested is not None:
        requested = _positive_scale(requested, "--joint-vel-obs-scale")
    if task == "dance" and requested not in (None, JOINT_VEL_OBS_SCALE):
        raise ValueError("Dance requires --joint-vel-obs-scale=1.0")
    if checkpoint is None:
        default = JOINT_VEL_OBS_SCALE
        return default if requested is None else requested

    checkpoint = Path(checkpoint)
    _, contract = _load_policy_metadata(checkpoint)
    saved_task = contract.get("task")
    saved_scale = contract.get("training_joint_vel_scale")
    if saved_task is not None and saved_task != task:
        raise ValueError(f"Checkpoint task={saved_task!r} disagrees with requested task={task!r}")
    if task == "dance":
        for field in ("training_joint_vel_scale", "input_joint_vel_scale"):
            value = contract.get(field)
            if isinstance(value, bool) or value != JOINT_VEL_OBS_SCALE:
                raise ValueError(f"Dance checkpoint must record {field}=1.0; train a new policy")
        return JOINT_VEL_OBS_SCALE
    saved_scale = _positive_scale(saved_scale, "Checkpoint training_joint_vel_scale")
    if _positive_scale(contract.get("input_joint_vel_scale"), "Checkpoint input_joint_vel_scale") != saved_scale:
        raise ValueError("Checkpoint input_joint_vel_scale differs from training_joint_vel_scale")
    if requested is not None and not math.isclose(requested, saved_scale, rel_tol=1e-7):
        raise ValueError(f"Checkpoint training_joint_vel_scale={saved_scale} disagrees with requested scale={requested}")
    return saved_scale
