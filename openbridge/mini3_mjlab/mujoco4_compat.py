# SPDX-License-Identifier: Apache-2.0
"""MuJoCo Warp 4 adapter based on mjlab 1.3.0 src/mjlab/sim/sim.py (Apache-2.0)."""

from __future__ import annotations

from importlib.metadata import version
from threading import Lock
from typing import TYPE_CHECKING, Any

from mjlab.sim.sim_data import TorchArray, WarpBridge

if TYPE_CHECKING:
    import mujoco
    from mjlab.sim import Simulation, SimulationCfg


class _ModelBridge(WarpBridge):
    """Expose Warp 4's declared world axis as mjlab's broadcast Torch view."""

    def __getattr__(self, name: str) -> Any:
        value = super().__getattr__(name)
        if isinstance(value, TorchArray) and self._nworld is not None:
            field = getattr(type(self._struct), "__dataclass_fields__", {}).get(name)
            shape = getattr(field.type, "shape", ()) if field is not None else ()
            if shape and shape[0] == "*" and value.shape[0] == 1:
                # Warp 4 uses contiguous singleton arrays instead of stride-0
                # arrays. Only schema-declared batch axes may be broadcast;
                # a static length-one index array must remain one-dimensional.
                value._tensor = value._tensor.expand(self._nworld, *value.shape[1:])
        elif isinstance(value, WarpBridge) and not isinstance(value, _ModelBridge):
            value = _ModelBridge(value.struct, nworld=self._nworld)
            self._wrapped_cache[name] = value
        return value


_INSTALL_LOCK = Lock()
_EXPECTED_VERSIONS = {
    "mjlab": "1.3.0",
    "mujoco": "4.0.0",
    "mujoco-core": "4.0.0",
    "mujoco-warp": "4.0.0",
    "warp-lang": "1.17.0",
}

# Randomized worlds need separate storage for derived model fields.
_FIXED_DERIVED_FIELDS = (
    "body_subtreemass", "geom_aabb", "geom_rbound", "geom_size",
)
_KINEMATIC_DERIVED_FIELDS = (
    "tendon_length0", "eq_data", "cam_pos0", "cam_poscom0", "cam_mat0",
    "light_pos0", "light_poscom0", "light_dir0",
)
_INERTIAL_DERIVED_FIELDS = (
    "dof_invweight0", "body_invweight0", "tendon_invweight0", "actuator_acc0",
)


def _mujoco4_model_fields(fields: tuple[str, ...]) -> tuple[str, ...]:
    """Expand per-world fields for MuJoCo Warp 4."""
    result = list(fields)
    if "body_subtreemass" in fields:
        # set_const_fixed, or the full set_const group. geom_size is an
        # output for height fields; bounds are outputs for primitive geoms.
        result.extend(_FIXED_DERIVED_FIELDS)
    if any(name in fields for name in (
        "dof_invweight0", "body_invweight0", "tendon_length0", "tendon_invweight0",
    )):
        # mjlab set_const_0 recomputes both KIN0 and INERT0. The full
        # set_const level includes these fields as well.
        result.extend(_KINEMATIC_DERIVED_FIELDS)
        result.extend(_INERTIAL_DERIVED_FIELDS)
    return tuple(dict.fromkeys(result))


def _simulation_init(
    self: Simulation, num_envs: int, cfg: SimulationCfg,
    model: mujoco.MjModel, device: str,
) -> None:
    import mujoco
    import mujoco_warp as mjwarp
    import warp as wp
    from mjlab.utils.nan_guard import NanGuard

    self.cfg = cfg
    self.device = device
    self.wp_device = wp.get_device(device)
    self.num_envs = num_envs
    self._default_model_fields = {}
    self._expanded_fields = set()

    self._mj_model = model
    cfg.mujoco.apply(self._mj_model)
    self._mj_data = mujoco.MjData(model)
    mujoco.mj_forward(self._mj_model, self._mj_data)

    with wp.ScopedDevice(self.wp_device):
        self._wp_model = mjwarp.put_model(self._mj_model)
        self._wp_model.opt.contact_sensor_maxmatch = cfg.contact_sensor_maxmatch
        self._wp_data = mjwarp.put_data(
            self._mj_model, self._mj_data, nworld=num_envs,
            nconmax=cfg.nconmax, njmax=cfg.njmax,
        )
        self._reset_mask_wp = wp.zeros(num_envs, dtype=bool)
        self._reset_mask = TorchArray(self._reset_mask_wp)

    self._model_bridge = _ModelBridge(self._wp_model, nworld=num_envs)
    self._data_bridge = WarpBridge(self._wp_data)
    self._sensor_context = None
    self.use_cuda_graph = self._should_use_cuda_graph()
    self.create_graph()
    self.nan_guard = NanGuard(cfg.nan_guard, num_envs, self._mj_model)


def _should_use_cuda_graph(self: Simulation) -> bool:
    """Use Warp's public driver query; wp.context was removed in Warp 1.17."""
    import warp as wp

    if not self.wp_device.is_cuda:
        return False
    driver_version = wp.get_cuda_driver_version()
    enabled = (
        driver_version is not None and driver_version >= (12, 4)
        and wp.is_mempool_enabled(self.wp_device)
    )
    if not enabled:
        print("[WARNING] CUDA graphs require a CUDA >= 12.4 driver and memory pools")
    return enabled


def enable_mujoco4_compat() -> None:
    """Install once before any Mini3 simulation, rejecting untested versions."""
    with _INSTALL_LOCK:
        from mjlab.sim import Simulation

        if Simulation.__init__ is _simulation_init:
            return
        actual = {name: version(name) for name in _EXPECTED_VERSIONS}
        if actual != _EXPECTED_VERSIONS:
            raise RuntimeError(
                "Mini3's MuJoCo 4 adapter requires the locked runtime. "
                f"Expected {_EXPECTED_VERSIONS}; found {actual}. Run uv sync --frozen."
            )
        import mujoco

        if mujoco.mj_versionString() != "4.0.0":
            raise RuntimeError("The loaded MuJoCo native library must be 4.0.0.")
        from .hfield_warp import enable_hfield_warp_fix

        enable_hfield_warp_fix()
        original_expand = Simulation.expand_model_fields

        def expand_model_fields(self: Simulation, fields: tuple[str, ...]) -> None:
            original_expand(self, _mujoco4_model_fields(fields))

        Simulation.__init__ = _simulation_init
        Simulation.expand_model_fields = expand_model_fields
        Simulation._should_use_cuda_graph = _should_use_cuda_graph
