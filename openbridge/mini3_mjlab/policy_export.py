"""Export deterministic actors with the trained Mini3 observation contract."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile

import onnx
import torch

from .control import ISAAC_JOINT_NAMES, control_default_positions
from .domain_randomization import JOINT_VEL_OBS_SCALE
from .robot import ROBOT_MODEL, MJCF_PATH
from .walk_mdp import ACTOR_FRAME_SIZE
from .walk_phase import validate_gait_clock


def policy_contract(task: str, walk_joint_vel_scale: float = JOINT_VEL_OBS_SCALE,
                    gait_clock: dict | None = None, *, motion_reference: dict | None = None) -> dict:
    """Describe the exported actor's observation and action contract."""
    if task not in ("walk", "dance"):
        raise ValueError(f"Unknown task: {task}")
    if not math.isfinite(walk_joint_vel_scale) or walk_joint_vel_scale <= 0:
        raise ValueError("walk_joint_vel_scale must be finite and positive")
    gait_clock = validate_gait_clock(gait_clock)
    if task != "walk" and gait_clock is not None:
        raise ValueError("Gait clock is only supported for walk")
    contract = {
        "task": task,
        "robot_model": ROBOT_MODEL,
        "model_sha256": hashlib.sha256(MJCF_PATH.read_bytes()).hexdigest(),
        "control_space": "joint",
        "controller": "joint_pd",
        "input": {"name": "obs", "dtype": "float32", "shape": [1, 720 if task == "walk" else 555]},
        "output": {"name": "actions", "dtype": "float32", "shape": [1, 21]},
        "opset": 18,
        "control_hz": 50,
        "history_layout": "time_first_oldest_to_newest" if task == "walk" else "term_first_oldest_to_newest",
        "history_length": 10 if task == "walk" else 5,
        "joint_names": list(ISAAC_JOINT_NAMES),
        "default_joint_pos": control_default_positions(task),
        "action_scale": 0.25,
        "output_semantics": (
            "raw_deterministic_actions, apply action_clip if set, then default_joint_pos + 0.25 * actions, "
            "then project ankle pitch/roll targets before command delay"
        ),
        "ankle_projection": "mini3_mjlab.ankle_limits.project_targets_",
    }
    if task == "walk":
        contract.update(
            interface="mini3_mjlab_walk",
            frame_size=ACTOR_FRAME_SIZE,
            frame_terms=[
                {"name": "base_ang_vel", "slice": [0, 3]},
                {"name": "projected_gravity", "slice": [3, 6]},
                {"name": "velocity_commands", "slice": [6, 9]},
                {"name": "joint_pos_minus_default", "slice": [9, 30]},
                {"name": "joint_vel_minus_default", "slice": [30, 51]},
                {"name": "previous_actions", "slice": [51, 72]},
            ],
            input_joint_vel_scale=walk_joint_vel_scale,
            training_joint_vel_scale=walk_joint_vel_scale,
            observation_clip=100.0,
            action_clip=100.0,
        )
        if gait_clock is not None:
            contract["interface"] = "mini3_mjlab_walk_gait_clock"
            contract["input"]["shape"] = [1, 760]
            contract["frame_size"] = ACTOR_FRAME_SIZE + 4
            contract["frame_terms"].append({"name": "gait_phase_sin_cos_left_right", "slice": [72, 76]})
            contract["gait_clock"] = gait_clock
    else:
        contract.update(
            action_clip=None,
            input_joint_vel_scale=JOINT_VEL_OBS_SCALE,
            training_joint_vel_scale=JOINT_VEL_OBS_SCALE,
            motion_command_space="joint",
            motion_joint_names=list(ISAAC_JOINT_NAMES),
        )
        if motion_reference is not None:
            contract["motion_reference"] = dict(motion_reference)
    return contract


def export_policy(
    policy: torch.nn.Module,
    directory: Path,
    *,
    task: str,
    checkpoint: str | None = None,
    walk_joint_vel_scale: float = JOINT_VEL_OBS_SCALE,
    gait_clock: dict | None = None,
    motion_reference: dict | None = None,
    filename: str = "policy.onnx",
    verbose: bool = False,
) -> Path:
    """Check the CPU actor before replacing the export."""
    if Path(filename).name != filename or Path(filename).suffix != ".onnx":
        raise ValueError("filename must be a plain .onnx filename")
    metadata = policy_contract(task, walk_joint_vel_scale, gait_clock, motion_reference=motion_reference)
    actor = policy.as_onnx(verbose=verbose).cpu().eval()
    dummy_inputs = actor.get_dummy_inputs()
    if len(dummy_inputs) != 1 or list(dummy_inputs[0].shape) != metadata["input"]["shape"]:
        raise ValueError(f"Unexpected {task} policy input; expected {metadata['input']['shape']}")
    with torch.inference_mode():
        if list(actor(*dummy_inputs).shape) != metadata["output"]["shape"]:
            raise ValueError("Mini3 policy must produce 21 actions")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / filename
    # The temporary directory is on the same filesystem for atomic replacement.
    with tempfile.TemporaryDirectory(prefix=".policy-", dir=directory) as temporary:
        temporary_path = Path(temporary) / filename
        torch.onnx.export(
            actor, dummy_inputs, str(temporary_path), export_params=True,
            opset_version=18, verbose=verbose, input_names=["obs"],
            output_names=["actions"], dynamic_axes={}, dynamo=False,
        )
        onnx.checker.check_model(str(temporary_path))
        metadata.update(checkpoint=checkpoint, onnx_sha256=hashlib.sha256(temporary_path.read_bytes()).hexdigest())
        metadata_path = temporary_path.with_suffix(".json")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        temporary_path.replace(destination)
        metadata_path.replace(destination.with_suffix(".json"))
    return destination
