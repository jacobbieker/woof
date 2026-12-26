"""WRF's lightning diagnostics (lightning_option 1, 2, 3) on the WOOF-ArWen column route (opt-in, off by default).

THE SWITCH.  WRF's own &physics names, given as ``--physics KEY=VALUE`` on the WOOF-ArWen route (each absent = WRF's
default)::

    lightning_option         0 (off), 1 (PR92, maximum w), 2 (PR92, cloud-top height), 3 (LPI)
    lightning_dt             s; 0 = every step
    lightning_start_seconds  s; first activation
    flashrate_factor         1.
    iccg_method              0..3 (0 = 2: Boccippio's CONUS climatology, else the prescribed ratio; 1 prescribed;
                             3 Price & Rind 1993 cold-cloud depth)
    iccg_prescribed_num      0.
    iccg_prescribed_den      1.
    cellcount_method         0..2

Off (``lightning_option`` absent or 0) nothing here is constructed, allocated or compiled, the keys go where they went
before this module (the engine's settings, which drop WRF's off defaults), and the forecast is byte-identical to a run
without it.  On, the keys are recorded in the physics resolution and never handed to the engine: the column seam runs
the engine's physics, not WRF's end-of-step diagnostics (woof.core.dycore ``_post_step_diagnostics``), so the engine
would compute nothing with them.

WHY THE ENGINE DOES NOT RUN IT.  woof.core.lightning.update_lightning is called by the WRF dycore after each step; the
hex driver integrates with the MPAS-A dycore and calls the engine once per step for the column physics, so the engine's
lightning never runs here.  This module is that call, fed from the hex driver's committed state after every step, as
woof.hex.mpasdiag.lightning_diag_v842 is on the MPAS-A suite route.

What it writes.  WRF's fields (woof.lightning_contract: names, units and descriptions), (nCells,) in every history
frame::

    ic_flashcount cg_flashcount  #      accumulated intra-cloud / cloud-to-ground flashes (the whole run, as WRF's)
    ic_flashrate  cg_flashrate   # s-1  the last activation's rates (WRF keeps them out of history; written here)
    lpi                          lightning potential index (option 3 only)

Option 3 is WRF's ``ltng_lpi`` package: it computes LPI only, and its flash fields stay 0, as WRF's do.

Nothing is re-derived.  The columns run through the WRF route's own launcher (woof.core.lightning.launch_lightning,
woof/core/kernels/lightning.cu: WRF module_lightning_driver.F, module_ltng_crmpr92.F, module_ltng_lpi.F and
module_ltng_iccg.F) and its activation clock (woof.core.lightning.next_activation), with one mesh cell as one WRF
column (``ny = 1``, ``nx = nCells``), every field with WRF's extra top memory level, as
woof.core.lightning.update_lightning hands a WRF column over (:func:`assemble_columns`):

* ``theta`` the dry potential temperature ``theta_m / (1 + rvord * qv)`` (rvord = 461.6 / 287, MPAS's), ``theta_m``
  from the prognostic pair ``rho_theta / rho`` (so it is the step's end state, after the microphysics); ``pi`` the
  driver's ``exner``; ``t = theta * exner``; mid-layer heights ``z = (zgrid(k) + zgrid(k+1)) / 2``; ``dz`` the layer
  depth (0 on the top memory level); ``w`` the vertical velocity at the layer faces; ``ht = zgrid(1)``;
* ``qc qr qi qs qg`` from the run's scalars (zeros where the scheme carries none, as WRF's absent species);
* ``land`` = the run's ``xland`` (WRF's 1 land / 2 water); ``lat``/``lon`` = ``latCell``/``lonCell`` in degrees on
  (-180, 180] (the IC:CG climatology box of iccg_method 0/2);
* options 1 and 2 read the step's 10 cm reflectivity, formed by the microphysics' own radar operator inside the
  step (the backend's ``refl_10cm_due``, WRF's diagflag: the driver asks for it on every lightning step, as the WRF
  route forms refl_10cm on every lightning step), top memory level -35 dBZ.  On a lightning step that writes no
  history frame the loop then clears it (``take_history_refl10cm``), as it does after a nest-trigger look.
* ``dx = dy = sqrt(mean(areaCell))``: WRF's PR92 rate is per column of the identified convective region (independent
  of the column's area); ``dx`` only chooses ``cellcount_method = 0``'s patch or domain count, as on the MPAS route.

Timing.  WRF folds lightning after each step on the step's end state when the activation clock (``ltngacttime``)
falls in [step start, step start + dt]; the clock then advances by ``lightning_dt`` (every step when 0).  The same
here: :meth:`ArwenLightning.due` is asked before the step (so the step forms its reflectivity) and
:meth:`ArwenLightning.update` runs after the step commits (step start = (step - 1) * dt).

Refused by name (resolve time): ``lightning_option = 11`` (the table's refused_settings row: the column seam hands back
no Grell-Freitas deep-cloud top), ``iccg_method = 4`` (held on the WRF route too), ``cldtop_adjustment`` (read only by
option 11), ``lightning_dt < 0``, and WRF's own admission (woof.lightning_contract.validate_lightning).  Refused at the
driver: a microphysics that forms no reflectivity (options 1, 2) or carries no graupel (option 3); and every layout
whose cells are not one patch on one clock: same-host ranks and local time stepping (WRF's PR92 convective-cell
statistics reduce over the whole patch; a rank's or a class's would be its own), the adaptive timestep (the activation
window is on the fixed step), and checkpoint/restart (the counts and the activation clock are not carried by the
WOOF-ArWen checkpoint).
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

import numpy as np

from .errors import ConfigurationRefusal

OPTION_KEY = "lightning_option"
#: WRF &physics key -> (woof.hex.mpasdiag.lightning_diag_v842.LightningConfig attribute, kind)
_KEYS = {
    "lightning_option": ("option", int),
    "lightning_dt": ("lightning_dt", float),
    "lightning_start_seconds": ("start_seconds", float),
    "flashrate_factor": ("flashrate_factor", float),
    "iccg_method": ("iccg_method", int),
    "iccg_prescribed_num": ("iccg_prescribed_num", float),
    "iccg_prescribed_den": ("iccg_prescribed_den", float),
    "cellcount_method": ("cellcount_method", int),
}
CLDTOP_KEY = "cldtop_adjustment"
KEYS = (*_KEYS, CLDTOP_KEY)
SUPPORTED = (1, 2, 3)
SPECIES = ("qc", "qr", "qi", "qs", "qg")
#: MPAS's rv / rd (mpas_constants.F), the moist-theta factor the driver's theta_m carries
RVORD = np.float32(np.float32(461.6) / np.float32(287.0))
RECEIPT_SCHEMA = "gpuwm-hex.arwen-lightning/v1"


def requested(overrides: Mapping[str, Any] | None) -> bool:
    """Whether the request turns lightning on (``lightning_option`` given and not 0)."""

    overrides = overrides or {}
    if OPTION_KEY not in overrides:
        return False
    value = overrides[OPTION_KEY]
    try:
        return float(str(value).strip()) != 0.0
    except ValueError:
        return True            # a malformed value is refused by typed_value, by name


def typed_value(key: str, value: Any) -> Any:
    """One of :data:`KEYS`, typed as WRF's Registry types it, or a refusal by name."""

    kind = int if key in ("lightning_option", "iccg_method", "cellcount_method") else float
    if key not in KEYS:
        raise KeyError(key)
    if isinstance(value, bool):
        number = None
    else:
        try:
            number = float(str(value).strip())
        except ValueError:
            number = None
    if number is None or not math.isfinite(number) or (kind is int and not number.is_integer()):
        raise ConfigurationRefusal(key, value, f"WRF's Registry types it {'integer' if kind is int else 'real'}"
                                   f"{'' if kind is int else ' and finite'}", f"{key}=<{kind.__name__}>")
    typed = int(number) if kind is int else float(number)
    if key == OPTION_KEY and typed not in SUPPORTED:
        raise ConfigurationRefusal(
            key, value, f"lightning_option={typed} has no flash or LPI producer on this route",
            "lightning_option=1 (PR92 maximum w), 2 (PR92 cloud-top height) or 3 (LPI)")
    if key == "lightning_dt" and typed < 0:
        raise ConfigurationRefusal(key, value, "the activation interval cannot be negative",
                                   "lightning_dt=0 (every step) or a positive interval in seconds")
    if key == "iccg_method" and typed == 4:
        raise ConfigurationRefusal(
            key, value, "iccg_method=4 is held, as on the WRF route: WRF's Registry allocates ICCG_IN_NUM/DEN with "
            "one plane while module_ltng_iccg.F reads twelve monthly planes, and hex stages no monthly IC:CG input",
            "iccg_method=0..3")
    if key == CLDTOP_KEY:
        raise ConfigurationRefusal(
            key, value, "cldtop_adjustment is read only by lightning_option=11, which this route refuses (no "
            "Grell-Freitas deep-cloud top), so it would be recorded and never read",
            "leave cldtop_adjustment out (option 11 runs on the MPAS-A v8.4.2 suite route, &diagnostics "
            "config_cldtop_adjustment)")
    return typed


def request_from(overrides: Mapping[str, Any] | None):
    """The run's lightning configuration (woof.hex.mpasdiag.lightning_diag_v842.LightningConfig), or None when off.

    Every key is typed by :func:`typed_value`; the combination is then judged by WRF's own admission
    (woof.lightning_contract.validate_lightning, with this route's reflectivity: the driver forms it on every
    lightning step, so ``do_radar_ref`` is satisfied).  Raises :class:`ConfigurationRefusal` by name.
    """

    overrides = dict(overrides or {})
    if not requested(overrides):
        return None
    from woof.hex.mpasdiag.lightning_diag_v842 import LightningConfig
    from woof.lightning_contract import validate_lightning
    values = {}
    for key, (attr, _) in _KEYS.items():
        if key in overrides:
            values[attr] = typed_value(key, overrides[key])
    if CLDTOP_KEY in overrides:
        typed_value(CLDTOP_KEY, overrides[CLDTOP_KEY])
    config = LightningConfig(**values)
    from types import SimpleNamespace
    probe = SimpleNamespace(lightning_option=config.option, moist=True, mp_physics=8, do_radar_ref=1, cu_physics=0,
                            lightning_dt=config.lightning_dt, lightning_start_seconds=config.start_seconds,
                            flashrate_factor=config.flashrate_factor, iccg_method=config.iccg_method,
                            iccg_prescribed_num=config.iccg_prescribed_num,
                            iccg_prescribed_den=config.iccg_prescribed_den,
                            cellcount_method=config.cellcount_method, cldtop_adjustment=0.0)
    try:
        validate_lightning(probe)
    except ValueError as error:
        raise ConfigurationRefusal(OPTION_KEY, config.option, f"WRF's lightning admission: {error}",
                                   "a combination WRF admits (woof.lightning_contract)") from None
    return config


def host_request(host: Mapping[str, Any]):
    resolution = host.get("physics_resolution") or {}
    return request_from(resolution.get("overrides"))


def refuse_unwired(host: Mapping[str, Any] | None, mode: str) -> None:
    """Refuse a launch mode whose cells are not one patch on one clock when the run asks for lightning."""

    if host is None or host_request(host) is None:
        return
    raise ConfigurationRefusal(
        OPTION_KEY, host_request(host).option,
        f"{mode} splits the mesh into ranks or rate classes, and WRF's PR92 convective-cell statistics reduce over "
        "the whole patch (each rank's or class's own would be a different count); the WOOF-ArWen lightning runs on "
        "one card on the fixed step", "the forecast on one card without local time stepping, or lightning_option=0")


def refuse_for_run(host: Mapping[str, Any], *, adaptive: Any = None, cycling: Mapping[str, Any] | None = None) -> None:
    """The one-card driver's refusals, before the run takes a card."""

    config = host_request(host)
    if config is None:
        return
    if adaptive is not None:
        raise ConfigurationRefusal(
            OPTION_KEY, config.option, "the activation window [step start, step start + dt] is formed on the fixed "
            "step; the adaptive timestep's steps are not wired to the lightning clock",
            "a fixed --dt, or lightning_option=0")
    if cycling is not None and (cycling.get("restart_from") is not None or cycling.get("checkpoint_steps")):
        raise ConfigurationRefusal(
            OPTION_KEY, config.option, "the WOOF-ArWen checkpoint does not carry the accumulated flash counts and the "
            "activation clock, so a resumed run would restart them from zero",
            "a straight run (no --restart-from / --checkpoint-hours), or lightning_option=0")


def assemble_columns(xp: Any, *, theta_m: Any, qv: Any, exner: Any, w: Any, zgrid: Any,
                     species: Mapping[str, Any], refl: Any | None, xland: Any, lat: Any, lon: Any,
                     n: int) -> dict[str, Any]:
    """The mesh columns as woof.core.lightning.update_lightning hands WRF's over: (nl + 1, 1, n) float32 with WRF's
    top memory level; planes (1, n).  Level-major inputs (nl, cells) / (nl + 1, cells), the first ``n`` cells read.
    ``xp`` is numpy or cupy."""

    f32 = np.float32
    nl = int(theta_m.shape[0])

    def cells(value, rows):
        return xp.ascontiguousarray(value[:rows, :n], dtype=xp.float32)

    def extend(value, top=None):
        value = value.reshape(nl, 1, n)
        last = value[-1:] if top is None else xp.full((1, 1, n), top, dtype=xp.float32)
        return xp.ascontiguousarray(xp.concatenate((value, last)))

    zgrid = cells(zgrid, nl + 1)
    vapour = cells(qv, nl)
    theta = xp.divide(cells(theta_m, nl), xp.add(f32(1.0), xp.multiply(RVORD, vapour)))
    exner = cells(exner, nl)
    z = xp.multiply(f32(0.5), xp.add(zgrid[:-1], zgrid[1:]))
    dz = xp.subtract(zgrid[1:], zgrid[:-1])
    fields = {"t": extend(xp.multiply(theta, exner)), "theta": extend(theta), "pi": extend(exner),
              "z": extend(z), "dz": extend(dz, 0.0),
              "w": xp.ascontiguousarray(cells(w, nl + 1).reshape(nl + 1, 1, n)),
              "ht": xp.ascontiguousarray(zgrid[0].reshape(1, n)),
              "land": xp.ascontiguousarray(xp.asarray(xland, dtype=xp.float32)[:n].reshape(1, n)),
              "lat": xp.ascontiguousarray(xp.asarray(lat, dtype=xp.float32)[:n].reshape(1, n)),
              "lon": xp.ascontiguousarray(xp.asarray(lon, dtype=xp.float32)[:n].reshape(1, n))}
    zero = xp.zeros((nl + 1, 1, n), dtype=xp.float32)
    for name in SPECIES:
        value = species.get(name)
        fields[name] = zero if value is None else extend(cells(value, nl), 0.0)
    fields["refl"] = zero if refl is None else extend(cells(refl, nl), -35.0)
    fields["top"] = xp.ones((1, n), dtype=xp.int32)
    fields["inputnum"] = fields["inputden"] = xp.zeros((12, 1, n), dtype=xp.float32)
    return fields


def geography(lat_cell: Any, lon_cell: Any, area_cell: Any, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """latCell/lonCell (radians) in float32 degrees, longitude on (-180, 180], and sqrt(mean(areaCell)) of the n
    cells."""

    lat = np.degrees(np.asarray(lat_cell, dtype=np.float64).reshape(-1)[:n])
    lon = np.degrees(np.asarray(lon_cell, dtype=np.float64).reshape(-1)[:n])
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    area = np.asarray(area_cell, dtype=np.float64).reshape(-1)[:n]
    return lat.astype(np.float32), lon.astype(np.float32), float(np.sqrt(np.mean(area)))


class ArwenLightning:
    """The activation clock and WRF's flash/LPI fields of one WOOF-ArWen run, on the card."""

    def __init__(self, cp: Any, config: Any, *, n_cells: int, dt: float, scalar_names: Any, xland: Any,
                 lat_cell: Any, lon_cell: Any, area_cell: Any) -> None:
        self.cp, self.config = cp, config
        self.n = int(n_cells)
        self.dt = float(dt)
        self.interval = config.lightning_dt if config.lightning_dt > 0 else self.dt
        self.activation = float(np.float32(config.start_seconds))
        self.names = config.names
        names = [str(name) for name in scalar_names]
        self.index = {name: names.index(name) for name in ("qv", *SPECIES) if name in names}
        if "qv" not in self.index:
            raise ConfigurationRefusal(OPTION_KEY, config.option, "the run carries no water vapour scalar, so the "
                                       "dry potential temperature cannot be formed", "a moist run")
        if config.option == 3 and "qg" not in self.index:
            raise ConfigurationRefusal(
                OPTION_KEY, 3, "LPI reads the graupel mass (WRF's graupel producers) and this run's microphysics "
                f"carries no qg (scalars {names})", "a microphysics with graupel (WSM6, Thompson, TEMPO), or "
                "lightning_option=1 or 2")
        lat, lon, self.spacing = geography(lat_cell, lon_cell, area_cell, self.n)
        self.lat, self.lon = cp.asarray(lat), cp.asarray(lon)
        self.xland = cp.asarray(np.ascontiguousarray(np.asarray(xland, dtype=np.float32).reshape(-1)[:self.n]))
        self.out = {name: cp.zeros((1, self.n), dtype=cp.float32) for name in (*self.names, "lpi")}
        self.activations = 0
        self.frames = 0

    @property
    def needs_reflectivity(self) -> bool:
        return self.config.option in (1, 2)

    def following(self, step: int) -> float | None:
        """The activation clock's next value when ``step`` (1-based, start (step - 1) * dt) is due, else None."""

        from woof.core.lightning import next_activation
        if int(step) < 1:
            return None
        return next_activation(self.activation, (int(step) - 1) * self.dt, self.dt, self.interval)

    def due(self, step: int) -> bool:
        return self.following(step) is not None

    def update(self, step: int, driver: Any, *, refl: Any | None) -> None:
        """Fold the committed step's end state when ``step`` is due (call once after each committed step)."""

        following = self.following(step)
        if following is None:
            return
        if self.needs_reflectivity and refl is None:
            raise ValueError("lightning has no reflectivity from this microphysics call; convective cells cannot "
                             "be identified")
        from woof.core.lightning import launch_lightning
        cp, c = self.cp, self.config
        atmosphere = driver.atmosphere
        state, saved = atmosphere.state, atmosphere.saved
        theta_m = cp.divide(state.rho_theta, state.rho)
        species = {name: state.scalars[self.index[name]] for name in SPECIES if name in self.index}
        fields = assemble_columns(cp, theta_m=theta_m, qv=state.scalars[self.index["qv"]], exner=saved.exner,
                                  w=saved.vertical_velocity, zgrid=atmosphere.vertical.zgrid, species=species,
                                  refl=refl if self.needs_reflectivity else None, xland=self.xland, lat=self.lat,
                                  lon=self.lon, n=self.n)
        launch_lightning(fields, self.out, option=c.option, method=c.iccg_method,
                         cellcount_method=c.cellcount_method, dx=self.spacing, dy=self.spacing,
                         interval=self.interval, factor=c.flashrate_factor, num=c.iccg_prescribed_num,
                         den=c.iccg_prescribed_den, adjust=0.0, month=1)
        self.activation = following
        self.activations += 1

    def history_arrays(self) -> dict[str, np.ndarray]:
        """The option's fields on the host, (nCells,) by name, for a history frame."""

        self.frames += 1
        return {name: self.cp.asnumpy(self.out[name]).reshape(-1).astype(np.float32, copy=False)
                for name in self.names}

    def receipt(self) -> dict[str, Any]:
        return {"schema": RECEIPT_SCHEMA, "enabled": True, "package": self.config.package,
                "config": self.config.receipt(), "fields": list(self.names), "cells": self.n,
                "dx_m": self.spacing, "activations": self.activations, "frames": self.frames,
                "next_activation_seconds": self.activation,
                "launcher": "woof.core.lightning.launch_lightning (woof/core/kernels/lightning.cu)"}

    def write_receipt(self, path) -> None:
        path.write_text(json.dumps(self.receipt(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def for_arwen(cp: Any, host: Mapping[str, Any], backend: Any, *, n_cells: int, dt: float) -> ArwenLightning | None:
    """The run's lightning on the one-card WOOF-ArWen driver, or None when off (nothing constructed)."""

    config = host_request(host)
    if config is None:
        return None
    if config.option in (1, 2) and not backend.computes_reflectivity():
        raise ConfigurationRefusal(
            OPTION_KEY, config.option, "PR92 identifies the storms by their 10 cm reflectivity and this run's "
            "selection runs no microphysics that forms one", "a microphysics scheme, or lightning_option=3")
    from woof.hex.drivers.run_cuda_v841_full_physics_x4 import _mesh_value
    mesh = host["prepared"].mesh
    return ArwenLightning(cp, config, n_cells=n_cells, dt=dt, scalar_names=host["scalar_names"],
                          xland=host["constructor_values"]["xland"], lat_cell=_mesh_value(mesh, "latCell"),
                          lon_cell=_mesh_value(mesh, "lonCell"), area_cell=_mesh_value(mesh, "areaCell"))
