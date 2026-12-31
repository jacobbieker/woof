"""Time-varying solar irradiance and the sun-angle land albedo on the MPAS-A v8.4.2 suite route (WOOF-only).

``--physics solar_tsi_opt=1`` (``solar_tsi_source``, ``solar_tsi_mode``)
    The WRF route's TSI forcing (woof.spacewx.solar_irradiance.SolarVariability): every flux and heating rate of an
    RRTMG shortwave call is multiplied by ``TSI(t) / reference`` at the call's time.  MPAS's ``solcon`` is WRF's
    ``1370 * eccfac``, so the two modes mean what they mean there (RP14's 1361 is allowed for).  A series that misses the run is refused before
    the first step; a moving run checks each segment as it starts.  The ``&radtran`` diagnostic is not scaled.

``--physics alb_sol=1`` (service ``solar_albedo``, ``config_alb_sol_backend``)
    NOAA-EMC/HRRR v4.1.21's sun-angle land albedo (woof.core.solar_albedo): at each shortwave call, snow-free,
    ice-free, sunlit land takes ``albbck * (1 + 2d) / (1 + 2d cos z)`` with MPAS's zenith cosine of the call.  The
    fork keeps two extra fields, ALBSOL and ALBBCKSOL, which its shortwave and RUC take as ALBEDO and ALBBCK.  Here
    ``sfc_albedo`` is that live albedo itself (every reader of ``gsw`` forms its shortwave with it), and
    ``albbcksol`` is Noah's background albedo during its slot; ``sfc_albbck`` keeps the overhead-sun background.
    The fork caps ALBSOL at 0.9 in every column, snow and ice included, so ``sfc_albedo`` is capped too.
    ``albbcksol`` is allocated, and joins the restart stream, only with the service.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np

F = np.float32

# -- solar_tsi_opt -------------------------------------------------------------------------------------------------
TSI_DEFAULTS = {"solar_tsi_opt": 0, "solar_tsi_source": "", "solar_tsi_mode": "absolute"}
TSI_KEYS = tuple(TSI_DEFAULTS)


@dataclass(frozen=True)
class TsiConfig:
    solar_tsi_source: str
    solar_tsi_mode: str = "absolute"

    def receipt(self) -> dict[str, Any]:
        return {"solar_tsi_opt": 1, "solar_tsi_source": self.solar_tsi_source, "solar_tsi_mode": self.solar_tsi_mode}


def require_cuda_shortwave(config, name: str, why: str = "does not read it") -> None:
    """Refuse ``name`` when the shortwave slot runs MPAS's own Fortran."""
    from .driver_v842 import Backend
    backend = config.backends["radiation_sw"]
    if backend != Backend.HEX_CUDA:
        raise ValueError(f"--physics {name} needs radiation_sw on hex-cuda: MPAS's own Fortran RRTMG ({backend}) "
                         f"{why}")


def configure(config, given: Mapping[str, str]):
    """``config`` (a DriverConfig) with the TSI forcing the ``--physics`` keys ask for."""
    if not given:
        return config
    values = dict(TSI_DEFAULTS)
    for key, text in given.items():
        values[key] = str(text).strip().strip("\"'")
    from woof.config import ConfigurationRefused, validate_solar_tsi_keys
    try:
        values["solar_tsi_opt"] = int(values["solar_tsi_opt"])
        on = validate_solar_tsi_keys(*(values[key] for key in TSI_KEYS))
    except (ConfigurationRefused, ValueError) as exc:
        raise ValueError(f"--physics solar_tsi keys on the MPAS v8.4.2 suite route: {exc}") from None
    if not on:
        return config
    table = getattr(config, "table_key", "mpasphys_v842")
    if table != "mpasphys_v842" or config.selectors.get("radiation_sw") != "rrtmg_sw":
        raise ValueError("--physics solar_tsi_opt=1 scales the RRTMG shortwave of an MPAS v8.4.2 suite "
                         "(config_radt_sw_scheme='rrtmg_sw'); this run has "
                         f"radiation_sw={config.selectors.get('radiation_sw')!r} on the "
                         f"{table} table")
    require_cuda_shortwave(config, "solar_tsi_opt=1")
    if str(config.service_backends.get("farms_sw", "off")) != "off":
        raise ValueError("--physics solar_tsi_opt=1 with FARMS (swint_opt=2): FARMS recomputes the surface shortwave "
                         "every step from its own solar constant, outside the radiation call the TSI factor scales")
    from dataclasses import replace
    return replace(config, solar_tsi=TsiConfig(values["solar_tsi_source"], values["solar_tsi_mode"]))


def variability(session):
    """The session's :class:`SolarVariability`, built once on MPAS's own clock; None without the key."""
    config = getattr(getattr(session, "config", None), "solar_tsi", None)
    if config is None:
        return None
    held = getattr(session, "_solar_variability", None)
    if held is None:
        import json

        from woof.spacewx.solar_irradiance import SolarVariability
        clock = getattr(session.native, "clock_state", None)
        if clock is None:
            raise ValueError("--physics solar_tsi_opt=1 reads the ported framework's clock; this run is on the native "
                             "MPAS library (a scheme on native-cpu), which has none")
        start, stop = (datetime.strptime(t.stamp(), "%Y-%m-%d_%H:%M:%S") for t in (clock.start_time, clock.stop_time))
        run = SimpleNamespace(**config.receipt(), run_seconds=max(0.0, (stop - start).total_seconds()))
        held = session._solar_variability = SolarVariability.for_run(run, start)
        print("[spacewx tsi] " + json.dumps(held.receipt(), sort_keys=True, default=str), flush=True)
    return held


def segment_seconds(session) -> float:
    """Seconds since ``clock_state.start_time`` at this physics call.  ``call.time_seconds`` is not that after a
    checkpoint: a continuation's physics clock runs on from the original run's start (physics_clock_offset), while
    the MPAS clock starts at the checkpoint."""
    return float(session.native.clock_state.elapsed)


def call_factor(session, call) -> float:
    """``TSI(t) / reference`` at a shortwave call.  ``call.time_seconds`` is not the time to ask for: see
    :func:`segment_seconds`."""
    held = variability(session)
    factor = held.factor(segment_seconds(session))
    if held.mode == "absolute" and "RP14" in getattr(call, "corrections", ()):
        # correct mode's sun is the almanac's 1361 W m-2 already, not MPAS's 1370: TSI(t) replaces that one
        from woof.spacewx.solar_irradiance import WRF_SOLAR_CONSTANT
        from .almanac_sun import SOLAR_CONSTANT
        factor *= WRF_SOLAR_CONSTANT / SOLAR_CONSTANT
    return factor


def scale_shortwave(out: dict[str, Any], factor: float) -> dict[str, Any]:
    """Every shortwave flux and heating rate of a call times ``factor``, one float32 rounding each, as
    SolarVariability.scale does; the zenith cosine and the aerosol optical depths are not fluxes."""
    f = F(factor)
    return {name: value if name == "coszr" or name.startswith("taod") else value * f for name, value in out.items()}


# -- alb_sol -------------------------------------------------------------------------------------------------------
SERVICE, SELECTOR, PACKAGE = "solar_albedo", "config_alb_sol_backend", "alb_sol"
BACKGROUND = "albbcksol"
#: The land-use table whose class numbers the scheme's map is written for.
LANDUSE = "MODIFIED_IGBP_MODIS_NOAH"


def albedo_enabled(config) -> bool:
    return str(getattr(config, "service_backends", {}).get(SERVICE, "off")) != "off" and config.active("radiation_sw")


def wrf_options(value, explicit={}) -> dict[str, str]:
    """``--physics alb_sol=0|1`` as the service's backend selector; ``explicit`` as swint_v842.wrf_options takes it."""
    from .swint_v842 import turn_on
    text = str(value).strip().strip("\"'")
    if text not in ("0", "1"):
        raise ValueError(f"--physics alb_sol={text}: 0 (the land surface's albedo) or 1 (sun-angle dependent)")
    return turn_on(SELECTOR, "alb_sol=1", explicit) if text == "1" else {}


def check(config) -> None:
    if str(getattr(config, "service_backends", {}).get(SERVICE, "off")) == "off":
        return
    for slot, wanted, why in (("radiation_sw", "rrtmg_sw", "refreshes the albedo at the RRTMG shortwave's calls"),
                              ("land_surface", "sf_noah", "hands Noah its background albedo")):
        if config.selectors.get(slot) != wanted:
            raise ValueError(f"alb_sol=1 ({SELECTOR}) {why}; this run has {slot}={config.selectors.get(slot)!r}")
    require_cuda_shortwave(config, "alb_sol=1", "has not been tested with the refreshed albedo")
    if not config.options.get("config_sfc_albedo", True):
        raise ValueError("alb_sol=1 needs config_sfc_albedo = true: without it Noah takes its background albedo from "
                         "the land-use table on every step and the sun-angle one would be dropped")


def packages(config) -> set[str]:
    return {PACKAGE} if str(getattr(config, "service_backends", {}).get(SERVICE, "off")) != "off" else set()


FIELDS = {BACKGROUND: ("1", "surface background albedo at the last shortwave call's sun (HRRR alb_sol)")}


def field_definition(name: str) -> dict[str, Any]:
    units, description = FIELDS[name]
    return {"type": "real", "dimensions": ["nCells", "Time"], "attrs": {"units": units, "long_name": description},
            "gates": [PACKAGE]}


def extend_registry(root, active: set[str]) -> None:
    """Add :data:`FIELDS` to diag_physics and the restart stream when the package is active."""
    from .swint_v842 import add_restart_fields
    if PACKAGE in active:
        add_restart_fields(root, FIELDS, PACKAGE)


class SolarAlbedoService:
    """``solar_albedo`` before the shortwave slot; ``solar_albedo_land`` / ``solar_albedo_land_end`` around Noah."""

    def __init__(self, session):
        self.session, self.held, self.started = session, None, False

    def _pools(self, call, body):
        provider = self.session.device_pools
        provider.begin(call, {})
        try:
            return body(provider, int(provider.session.layout.dimensions["nCellsSolve"]))
        finally:
            provider.commit()

    def refresh(self, call):
        return self._pools(call, lambda provider, nc: self._refresh(provider, call, nc))

    def _refresh(self, provider, call, nc):
        from woof.core.solar_albedo import update_solar_albedo_cuda

        from .farms_v842 import mpas_coszen
        cp, native = provider.cp, provider.native
        diag, sfc, mesh, constants = (provider[n] for n in ("diag_physics", "sfc_input", "mesh", "constants"))
        # the fork's itimestep == 1: the background starts as the land surface's (0 is the field's allocation word,
        # no albedo), and a resumed run keeps the one it carried
        initialize = False
        if not self.started:
            landuse = native.get_text_field("sfc_input", "mminlu").strip()
            if landuse != LANDUSE:
                raise ValueError(f"alb_sol=1 needs the {LANDUSE} vegetation classes; this init has {landuse!r}")
            initialize = nc > 0 and not bool(cp.any(diag[BACKGROUND][:nc]))
            self.started = True
        copy = lambda array: cp.array(array[:nc], copy=True)
        table = lambda name: native.get_table("mpas_atmphys_manager." + name)[0][()]
        # mpas_sw_prep's cosine: the middle of the radiation interval
        middle = F(F(call.time_seconds) / F(60.0)) + F(F(F(provider["scalar_state"]["dt_radtsw"]) / F(60.0)) * F(0.5))
        cosine = mpas_coszen(cp, lat_cell=mesh["latCell"][:nc], lon_cell=mesh["lonCell"][:nc],
                             julian=table("curr_julday"), xtime_min=F(middle), gmt=table("gmt"),
                             degrad=F(constants["degrad"]), dpd=F(constants["dpd"]))
        fields = dict(albedo=copy(diag["sfc_albedo"]), albbck=copy(sfc["sfc_albbck"]), xland=copy(sfc["xland"]),
                      snow=copy(sfc["snow"]), xice=copy(sfc["xice"]), ivgtyp=copy(sfc["ivgtyp"]),
                      albsol=copy(diag["sfc_albedo"]), albbcksol=copy(diag[BACKGROUND]))
        update_solar_albedo_cuda(fields, cosine, initialize=initialize)
        diag["sfc_albedo"][:nc] = fields["albsol"]
        diag[BACKGROUND][:nc] = fields["albbcksol"]
        return fields

    def land(self, call):
        def body(provider, nc):
            albbck = provider["sfc_input"]["sfc_albbck"]
            self.held = provider.cp.array(albbck[:nc], copy=True)
            albbck[:nc] = provider["diag_physics"][BACKGROUND][:nc]
        return self._pools(call, body)

    def land_end(self, call):
        def body(provider, nc):
            albbck = provider["sfc_input"]["sfc_albbck"]
            provider["diag_physics"][BACKGROUND][:nc] = albbck[:nc]
            held, self.held = self.held, None
            albbck[:nc] = held
        return self._pools(call, body)

    def callbacks(self):
        return {"solar_albedo": self.refresh, "solar_albedo_land": self.land, "solar_albedo_land_end": self.land_end}
