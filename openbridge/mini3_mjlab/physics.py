"""Nominal physics shared by training, mjlab playback and native sim2sim."""

from dataclasses import dataclass, replace
from typing import Literal

import mujoco
from mjlab.sim import MujocoCfg

PHYSICS_DT = 0.002
DECIMATION = 10
CONTROL_DT = PHYSICS_DT * DECIMATION


@dataclass
class Mini3MujocoCfg(MujocoCfg):
    """Expose MuJoCo 4's discrete integrator through the pinned mjlab config."""

    integrator: Literal["euler", "implicitfast", "discrete"] = "discrete"

    def apply(self, model: mujoco.MjModel) -> None:
        if self.integrator == "discrete":
            # mjlab 1.3 handles the remaining solver options.
            MujocoCfg.apply(replace(self, integrator="implicitfast"), model)
            model.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        else:
            super().apply(model)


def make_mujoco_cfg() -> Mini3MujocoCfg:
    return Mini3MujocoCfg(timestep=PHYSICS_DT, integrator="discrete",
                         iterations=50, ls_iterations=50)
