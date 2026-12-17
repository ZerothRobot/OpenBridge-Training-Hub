"""Check motion identity for checkpoints trained on the current model."""

from pathlib import Path
import warnings

from .checkpoint import _load_policy_metadata, _metadata_mapping


def validate_motion_reference(checkpoint: Path | None, actual: dict, *,
                              allow_motion_override: bool = False) -> None:
    if checkpoint is None:
        return
    _, contract = _load_policy_metadata(Path(checkpoint))
    reference = _metadata_mapping(contract.get("motion_reference"), "Motion reference")
    if not reference.get("motion_sha256") or not reference.get("robot_model"):
        raise ValueError("Dance policy requires a motion reference")
    if reference["robot_model"] != actual.get("robot_model"):
        raise ValueError("Dance motion reference robot_model differs from the policy")
    if reference["motion_sha256"] == actual.get("motion_sha256"):
        return
    if not allow_motion_override:
        raise ValueError("Dance motion SHA256 differs from the saved reference. Pass --motion-file to override.")
    warnings.warn("Explicit --motion-file changes the checkpoint's recorded dance reference.",
                  UserWarning, stacklevel=2)
