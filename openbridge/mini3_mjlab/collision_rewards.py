"""Self-contact costs."""

from typing import Any

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg


SELF_COLLISION_PARAMETERS = {
    "force_threshold_n": 1.0,
    "history_motor_samples": 10,
    "sample_rate_hz": 500,
}


def self_collision_sensor() -> ContactSensorCfg:
    return ContactSensorCfg(
        name="self_collisions",
        primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base_link", entity="robot"),
        secondary_policy="error", fields=("force",), reduce="maxforce",
        history_length=SELF_COLLISION_PARAMETERS["history_motor_samples"],
    )


def self_collisions(env: Any, threshold: float = SELF_COLLISION_PARAMETERS["force_threshold_n"]) -> torch.Tensor:
    """Count bodies in self-contact."""
    history = env.scene["self_collisions"].data.force_history
    if history is None:
        raise RuntimeError("Self-collision reward requires motor-rate contact history")
    return (history.norm(dim=-1).amax(dim=-1) > threshold).sum(dim=-1).float()
