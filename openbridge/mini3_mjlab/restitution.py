"""Normal restitution for Mini3 ground contacts."""

import torch

from .physics import PHYSICS_DT


# Sphere-drop damping ratios for restitution 0, 0.05, ..., 0.50 at 500 Hz.
_DAMPING_RATIOS = (2.0, 1.26404, .99221, .74636, .56545, .42908, .32239, .23796, .17024, .11272, .06448)


def contact_solref(restitution: torch.Tensor, timestep: float) -> torch.Tensor:
    """Interpolate damping at fixed nominal contact stiffness."""
    if timestep != PHYSICS_DT:
        raise ValueError(f"Restitution is calibrated for {PHYSICS_DT} s, got {timestep}")
    if not restitution.is_floating_point():
        restitution = restitution.float()
    table = restitution.new_tensor(_DAMPING_RATIOS)
    position = restitution.clamp(0., .5) * 20.
    left = position.long().clamp(0, len(table) - 2)
    damping = torch.lerp(table[left], table[left + 1], position - left)
    return torch.stack((.005 / damping, damping), dim=-1)
