"""Use Warp height-field contacts with native MuJoCo dynamics."""

from __future__ import annotations

import copy
import ctypes
from typing import Any

import mujoco
import numpy as np


def _load_discrete_metric_builder() -> Any:
    """Bind mj_effBuild to restore the discrete metric after constraint allocation."""
    if mujoco.mj_version() != 4000000:
        raise RuntimeError("Discrete height-field playback requires pinned MuJoCo 4.0.0")
    try:
        library = ctypes.CDLL(mujoco._functions.__file__)
        builder = library.mj_effBuild
    except (OSError, AttributeError) as exc:
        raise RuntimeError("MuJoCo must export mj_effBuild for discrete height-field playback") from exc
    builder.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    builder.restype = None
    return builder


class NativeHfieldCollision:
    """Cache per-player collision buffers for a fixed model. Rebuild after model changes."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.enabled = bool(np.any(model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD))
        self._warp_model: Any = None
        self._warp_data: Any = None
        self._build_metric: Any = None
        if not self.enabled:
            return
        if model.nflex or model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP):
            raise ValueError("Native height-field playback requires rigid, awake bodies")
        if model.opt.integrator not in (
            mujoco.mjtIntegrator.mjINT_EULER,
            mujoco.mjtIntegrator.mjINT_IMPLICIT,
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
            mujoco.mjtIntegrator.mjINT_DISCRETE,
        ):
            raise ValueError("Native height-field playback requires Euler, implicit or discrete integration")
        if model.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
            self._build_metric = _load_discrete_metric_builder()

        import mujoco_warp as mjwarp
        import warp as wp
        from mini3_mjlab.hfield_warp import enable_hfield_warp_fix

        enable_hfield_warp_fix()
        with wp.ScopedDevice("cpu"):
            self._warp_model = mjwarp.put_model(model)
            # Collision alone needs no constraint matrix. Capacity covers all
            # robot geoms even when a fallen robot overlaps adjacent patches.
            capacity = max(512, 8 * int(np.count_nonzero(model.body_dofnum[model.geom_bodyid])))
            self._warp_data = mjwarp.make_data(
                model, nworld=1, nconmax=capacity, nccdmax=capacity, njmax=0,
            )

    def _replace_contacts(self, data: mujoco.MjData) -> None:
        import mujoco_warp as mjwarp
        import warp as wp
        from mujoco_warp._src.types import ContactType

        warp_data = self._warp_data
        with wp.ScopedDevice("cpu"):
            # Native step1/fwdPosition has already computed these poses. The
            # rigid, non-sleeping collision pipeline needs no force/velocity or
            # independently integrated state from Warp.
            warp_data.geom_xpos.assign(data.geom_xpos.astype(np.float32)[None])
            warp_data.geom_xmat.assign(data.geom_xmat.astype(np.float32).reshape(1, -1, 3, 3))
            warp_data.overflow.zero_()
            mjwarp.collision(self._warp_model, warp_data)
            count = int(warp_data.nacon.numpy()[0])
            if count > warp_data.naconmax or np.any(warp_data.overflow.numpy()):
                raise RuntimeError("Native height-field collision buffer overflow")
            # Copy rather than retain views into native contact storage: adding
            # contacts may move its arena and invalidate the original views.
            contacts = [copy.copy(contact) for contact in data.contact
                        if not np.any(self.model.geom_type[contact.geom] == mujoco.mjtGeom.mjGEOM_HFIELD)]
            fields = {name: getattr(warp_data.contact, name).numpy()[:count]
                      for name in (
                          "dist", "pos", "frame", "includemargin", "dim", "geom",
                          "friction", "solref", "solreffriction", "solimp",
                          "adhesion", "surfacevel", "type",
                      )}
            array_fields = (
                "pos", "frame", "geom", "friction", "solref", "solreffriction",
                "solimp", "surfacevel",
            )
            for index in range(count):
                if not np.any(self.model.geom_type[fields["geom"][index]] == mujoco.mjtGeom.mjGEOM_HFIELD):
                    continue
                kind = int(fields["type"][index])
                if not kind & int(ContactType.CONSTRAINT | ContactType.PASSIVE):
                    continue
                contact = mujoco.MjContact()
                for name in array_fields:
                    target = getattr(contact, name)
                    target[:] = fields[name][index].reshape(target.shape)
                for name in ("dist", "includemargin", "dim", "adhesion"):
                    setattr(contact, name, fields[name][index].item())
                contact.geom1, contact.geom2 = map(int, contact.geom)
                contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
                contact.efc_address = -1
                # This matches Warp's own get_data_into conversion. Gap-only
                # contacts do not carry CONSTRAINT/PASSIVE and were skipped.
                contact.exclude = 4 if kind & int(ContactType.PASSIVE) else 0
                contacts.append(contact)

        data.ncon = 0
        for contact in contacts:
            if mujoco.mj_addContact(self.model, data, contact):
                raise RuntimeError("Native MuJoCo contact arena exhausted")
        mujoco.mj_makeConstraint(self.model, data)
        mujoco.mj_island(self.model, data)
        mujoco.mj_projectConstraint(self.model, data)
        if self._build_metric is not None:
            self._build_metric(self.model._address, data._address, 1, 1)
        else:
            mujoco.mj_referenceConstraint(self.model, data)

    def step(self, data: mujoco.MjData) -> None:
        """Advance one native physics step with corrected terrain contacts."""
        if not self.enabled:
            mujoco.mj_step(self.model, data)
            return
        mujoco.mj_step1(self.model, data)
        self._replace_contacts(data)
        if self._build_metric is not None:
            # The rebuilt metric needs its velocity-stage values again. No
            # control callback is repeated here; step1 already called it once.
            mujoco.mj_fwdVelocity(self.model, data)
            mujoco.mj_sensorVel(self.model, data)
        # MuJoCo 4 step2 calls mj_discrete for discrete, including actuation-
        # stage metric regularization. It does not fall back to Euler.
        mujoco.mj_step2(self.model, data)

    def forward(self, data: mujoco.MjData) -> None:
        """Refresh native poses, forces and sensors without integrating time."""
        if not self.enabled:
            mujoco.mj_forward(self.model, data)
            return
        mujoco.mj_fwdPosition(self.model, data)
        self._replace_contacts(data)
        mujoco.mj_sensorPos(self.model, data)
        if self.model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_ENERGY):
            mujoco.mj_energyPos(self.model, data)
        else:
            data.energy[:] = 0.0
        # Recompute velocity, actuation and acceleration exactly once, including
        # force/acceleration sensors and the normal native control callback.
        mujoco.mj_forwardSkip(self.model, data, mujoco.mjtStage.mjSTAGE_POS, 0)
