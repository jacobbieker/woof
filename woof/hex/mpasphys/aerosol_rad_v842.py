"""WRF's aer_opt 1 and 2 in the RRTMG shortwave of the MPAS-A v8.4.2 suite route (WOOF-only).

MPAS v8.4.2's shortwave takes no aerosol, except mp_thompson_aerosols' own (its aer_opt = 3).  ``--physics`` takes
the WRF route's keys::

    aer_opt                  0 (default) / 1 the six-type Tegen climatology / 2 the user's 550 nm optical depth,
                             Angstrom exponent, single-scattering albedo and asymmetry factor
    aer_type, aer_{aod550,angexp,ssa,asy}_opt, aer_{aod550,angexp,ssa,asy}_val
    aer_auxinput15, aer_auxinput15_interval        the gridded fields' WRF auxinput15 file(s) and record interval

Nothing is re-derived: the optics are woof.core.rrtmg_aerosol_optics (1) and woof.core.aer_opt2 (2), the kernels the
WRF route runs, on MPAS's radiation sounding (``pres_hyd_p``, ``t_p``, ``dz_p``, the unmodified ``qv_p``, ``zgrid(1)``),
and the auxinput15 records reach the cells by woof.hex.aerosol_inputs.  MPAS's shortwave takes the per-band optics
where Thompson's enter.  The longwave takes none, as in WRF.  AOD diagnostics are not published on this route.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

F = np.float32
_INTS = {"aer_opt": 0, "aer_type": 1, "aer_aod550_opt": 1, "aer_angexp_opt": 1, "aer_ssa_opt": 1, "aer_asy_opt": 1,
         "aer_auxinput15_interval": 0}
_REALS = {"aer_aod550_val": 0.12, "aer_angexp_val": 1.3, "aer_ssa_val": 0.85, "aer_asy_val": 0.9}
#: The --physics keys, with the WRF route's RunConfig defaults.
DEFAULTS: dict[str, Any] = {**_INTS, **_REALS, "aer_auxinput15": ""}
KEYS = tuple(DEFAULTS)


@dataclass(frozen=True)
class AerosolConfig:
    settings: Mapping[str, Any]

    @property
    def option(self) -> int:
        return int(self.settings["aer_opt"])

    def wrf(self) -> SimpleNamespace:
        """The settings as the RunConfig attributes woof.core.aer_opt2 reads."""
        return SimpleNamespace(**self.settings, grid_id=1)

    @property
    def gridded(self) -> bool:
        from woof.core.aer_opt2 import required_fields
        return self.option == 2 and bool(required_fields(self.wrf()))

    def receipt(self) -> dict[str, Any]:
        return {"aer_opt": 1} if self.option == 1 else dict(self.settings)


def resolve(given: Mapping[str, str]) -> AerosolConfig | None:
    """The keys (KEY -> the text after ``=``), judged as the WRF route judges them; None when off."""
    values = dict(DEFAULTS)
    for key, text in given.items():
        text = str(text).strip().strip("\"'")
        try:
            values[key] = int(text) if key in _INTS else float(text) if key in _REALS else text
        except ValueError:
            raise ValueError(f"--physics {key}={text}: {'an integer' if key in _INTS else 'a number'}") from None
    option = values["aer_opt"]
    if option not in (0, 1, 2):
        raise ValueError(f"--physics aer_opt={option}: 0, 1 (Tegen climatology) or 2 (user aerosol) on the MPAS v8.4.2 "
                         "suite route; its Thompson aerosol shortwave (WRF's 3) comes with "
                         "config_microp_scheme='mp_thompson_aerosols'")
    idle = sorted(key for key in given if key != "aer_opt" and values[key] != DEFAULTS[key])
    if option != 2 and idle:
        raise ValueError(f"--physics {', '.join(idle)}: read only under aer_opt=2, so it would do nothing here")
    if option == 0:
        return None
    if option == 2:
        from woof.core.aer_opt2 import OPTION_KEYS, VALUE_KEYS, validate_options
        validate_options(aer_type=values["aer_type"], options=tuple(values[k] for k in OPTION_KEYS),
                         values=tuple(values[k] for k in VALUE_KEYS))
        gridded = any(values[k] == 2 for k in OPTION_KEYS)
        if gridded and (not values["aer_auxinput15"] or values["aer_auxinput15_interval"] <= 0):
            raise ValueError("--physics aer_opt=2 with a gridded field (an aer_*_opt of 2) needs aer_auxinput15 and a "
                             "positive aer_auxinput15_interval (seconds): the records are put on the mesh before the "
                             "run starts")
        if not gridded and (values["aer_auxinput15"] or values["aer_auxinput15_interval"]):
            raise ValueError("--physics aer_auxinput15 is read only by a gridded field (an aer_*_opt of 2), so it "
                             "would do nothing here")
    return AerosolConfig(values)


def configure(config, given: Mapping[str, str]):
    aerosol = resolve(given) if given else None
    if aerosol is None:
        return config
    table = getattr(config, "table_key", "mpasphys_v842")
    if table != "mpasphys_v842" or config.selectors.get("radiation_sw") != "rrtmg_sw":
        raise ValueError(f"--physics aer_opt={aerosol.option} acts on the RRTMG shortwave of an MPAS v8.4.2 suite "
                         "(config_radt_sw_scheme='rrtmg_sw'); this run has "
                         f"radiation_sw={config.selectors.get('radiation_sw')!r} on the {table} table")
    from .solar_forcing_v842 import require_cuda_shortwave
    require_cuda_shortwave(config, f"aer_opt={aerosol.option}")
    if config.options.get("config_microp_scheme") == "mp_thompson_aerosols":
        raise ValueError(f"--physics aer_opt={aerosol.option}: mp_thompson_aerosols hands its own aerosol to the "
                         "shortwave (MPAS's aer_opt = 3); choose one")
    if str(getattr(config, "service_backends", {}).get("farms_sw", "off")) != "off":
        raise ValueError(f"--physics aer_opt={aerosol.option} with FARMS (swint_opt=2): this route's FARMS takes no "
                         "aerosol, so the surface shortwave would drop it between and at radiation calls")
    from dataclasses import replace
    return replace(config, aerosol_radiation=aerosol)


def runtime_refusal(config, *, execution, moving) -> str | None:
    aerosol = getattr(config, "aerosol_radiation", None)
    if aerosol is None or not aerosol.gridded:
        return None
    from .features_v842 import splits_mesh
    where = ("a same-host rank or local-time-stepping run"
             if splits_mesh(execution) else
             "a moving region" if moving is not None and not getattr(moving, "fixed_mesh", False) else None)
    return None if where is None else (f"aer_opt=2's gridded fields are put on one card's fixed mesh before the run "
                                       f"starts; {where} is not served.  Fixed values (aer_*_opt=1) are")


def attach(session, *, mesh, grid, origin: datetime, run_seconds: float) -> dict[str, Any] | None:
    """Stage the auxinput15 records of a run that began at ``origin`` and ends ``run_seconds`` later on the cells.

    ``grid`` is the mesh's file: its double-precision cells take the overlaps.  ``origin`` is the straight run's start,
    a resumed run's included: WRF cuts the record time from it.
    """
    aerosol = getattr(session.config, "aerosol_radiation", None)
    if aerosol is None or not aerosol.gridded:
        return None
    if getattr(session.native, "clock_state", None) is None:
        raise ValueError("--physics aer_opt=2's gridded fields read the ported framework's clock; this run is on the "
                         "native MPAS library (a scheme on native-cpu), which has none")
    from woof.core.aer_opt2 import UserAerosolFrames, required_fields

    from ..aerosol_inputs import file_cells, stage_user_aerosol
    cfg = aerosol.wrf()
    frames, offsets = stage_user_aerosol(cfg, origin, mesh=mesh, run_seconds=run_seconds,
                                         cells=file_cells(grid, mesh))
    session.user_aerosol = (UserAerosolFrames(offsets, frames, required_fields(cfg)), origin)
    return dict(aerosol.receipt(), origin=origin.isoformat(), offsets_seconds=offsets.tolist(),
                means={name: [float(f[j].mean()) for f in frames] for j, name in enumerate(required_fields(cfg))})


def attach_run(session, *, arguments, layout, mesh, execution, moving, steps, dt) -> dict[str, Any] | None:
    """The runtime's call before the first step: refuse what is not served, then stage the run's records.

    A resumed run's records keep the straight run's phase: its origin, not the checkpoint's time.
    """
    refused = runtime_refusal(session.config, execution=execution, moving=moving)
    if refused is not None:
        raise ValueError(refused)
    stamp = "%Y-%m-%d_%H:%M:%S"
    begins = datetime.strptime(layout.configs["config_start_time"], stamp)
    origin = datetime.strptime(moving.origin_time, stamp) if getattr(moving, "origin_time", None) else begins
    return attach(session, mesh=mesh, grid=getattr(arguments, "grid", None) or arguments.init, origin=origin,
                  run_seconds=(begins - origin).total_seconds() + float(steps) * float(dt))


def _user_inputs(session, cfg, nc):
    from woof.core.aer_opt2 import auxinput15_offset, required_fields
    if not required_fields(cfg):
        return {}
    staged = getattr(session, "user_aerosol", None)
    if staged is None:
        raise RuntimeError("aer_opt=2's auxinput15 records were not staged for this session")
    frames, origin = staged
    start = datetime.strptime(session.native.clock_state.start_time.stamp(), "%Y-%m-%d_%H:%M:%S")
    from .solar_forcing_v842 import segment_seconds
    elapsed = (start - origin).total_seconds() + segment_seconds(session)
    return frames.select(cfg, auxinput15_offset(cfg, elapsed), (nc,))


def source(provider, call):
    """The shortwave call's aerosol: a function of its (column, level) sounding, or None without the keys."""
    session = provider.session
    aerosol = getattr(getattr(session, "config", None), "aerosol_radiation", None)
    if aerosol is None:
        return None
    if aerosol.option == 2:
        cfg = aerosol.wrf()

        def user(cp, *, p, t, qv, dz, ht, p8w, latitude, longitude):
            from woof.core.aer_opt2 import OPTION_KEYS, VALUE_KEYS, optics_device
            tau, ssa, asy, _aod, _diagnostics = optics_device(
                p, t, qv, dz, ht, aer_type=cfg.aer_type, options=tuple(getattr(cfg, k) for k in OPTION_KEYS),
                values=tuple(getattr(cfg, k) for k in VALUE_KEYS), inputs=_user_inputs(session, cfg, p.shape[0]),
                nlayers=p.shape[1] + 1)
            return dict(tauaer=tau, asyaer=asy, ssaaer=ssa)
        return user
    julian = provider.native.get_table("mpas_atmphys_manager.curr_julday")[0][()]

    def climatology(cp, *, p, t, qv, dz, ht, p8w, latitude, longitude):
        from woof.core import rrtmg_aerosol_optics as optics
        held = getattr(session, "_tegen", None)
        if held is None:
            from woof.core.rrtmg_sw import load_sw_tables
            tables = load_sw_tables(aer_opt=1)
            # WRF's XLONG runs from -180 to 180; MPAS's lonCell from 0 to 2 pi
            west = cp.where(longitude > F(180.0), longitude - F(360.0), longitude)
            held = session._tegen = (tables, optics.aer1_climatology_device(latitude, cp.ascontiguousarray(west),
                                                                           tables.aer1_climatology))
        tables, monthly = held
        aerod, _total, _ = optics.aer1_time_pressure_device(monthly, julian, p, p8w, tables.aer1_climatology)
        tau, asy, ssa = optics.aer1_sw_optics_device(aerod, p.shape[1] + 1, tables)
        return dict(tauaer=tau, asyaer=asy, ssaaer=ssa)
    return climatology
