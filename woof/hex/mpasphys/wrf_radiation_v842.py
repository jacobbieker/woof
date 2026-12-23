"""WRF's ``ra_sw_eclipse`` and ``ghg_input`` on the MPAS-A v8.4.2 suite route (WOOF-only, opt-in).

MPAS-A v8.4.2's RRTMG has neither: it dims no shortwave in an eclipse, and it runs fixed gases (CO2 379 ppmv,
CH4 1774 ppbv, N2O 319 ppbv, CFC-11 0.251 ppbv, CFC-12 0.538 ppbv; module_ra_rrtmg_lw.F, the hex prep kernels).
Both stay that way unless the run names the WRF key on the command line:

``--physics ra_sw_eclipse=1``
    WRF v4.6.1's solar eclipse (phys/module_ra_eclipse.F, the WRF route's woof.eclipse_windows): at every RRTMG
    shortwave call each column's obscuration is computed from the pinned Besselian table at WRF's hour
    ``gmt + mod(xtime + radt, 1440) / 60`` (module_radiation_driver.F:1194, module_ra_eclipse.F:150-156), and the
    solver's solar input is ``scon = solcon * (1 - obscur)`` per column, as WRF's RRTMG_SWRAD forms it
    (module_ra_rrtmg_sw.F; woof.core.rrtmg_legacy_prep).  ``xtime``, ``radt`` and ``gmt`` are the MPAS driver's
    own words for the call, the ones its zenith cosine is computed from; the date is the MPAS clock's.  Outside an
    eclipse window every word is the route's own.  ``ra_sw_eclipse=0`` is this route's default and changes nothing.

``--physics ghg_input=1``
    WRF's CAMtr greenhouse gases (phys/module_ra_clWRF_support.F read_CAMgases; woof.core.camtr_gases, the packaged
    ``CAMtr_volume_mixing_ratio.SSP245``): at every RRTMG call, CO2, N2O and CH4 (shortwave and longwave) and
    CFC-11 and CFC-12 (longwave) are the file's values at the call's year and WRF's REAL(4) ``julian``
    (woof.core.wrf_radiation_clock), narrowed to REAL(4) per layer as WRF does.  O2, CFC-22 and CCl4 keep MPAS's
    values.  ``ghg_input=0`` is refused by name: in WRF it means the year-curve gases of RRTMG's ghg_input=0
    branch, which this route does not run (its default is MPAS's fixed gases, above).

Both need the RRTMG slots on hex-cuda (MPAS's own Fortran reads neither), and are refused by name on the RRFS
table, beside FARMS and the other services that form the surface shortwave between radiation calls (eclipse:
it dims the call only), and in an MPAS namelist (the Registry has no such option).  Neither carries state: a resumed run recomputes both at its
first radiation call, so a checkpoint carries only the receipt.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Mapping

import numpy as np

F = np.float32

KEYS = ("ra_sw_eclipse", "ghg_input")

#: MPAS's own gases, in the longwave solver's argument order (rrtmg_lw_v842.rrtmg_lwrad_device):
#: co2, ch4, n2o, o2, cfc11, cfc12, cfc22, ccl4.
MPAS_LW_GASES = (379.e-6, 1774.e-9, 319.e-9, .209488, .251e-9, .538e-9, .169e-9, .093e-9)
#: Which of those the CAMtr file sets (read_CAMgases: co2, n2o, ch4, cfc11, cfc12).
LW_CAMTR_SLOTS = {"co2": 0, "ch4": 1, "n2o": 2, "cfc11": 4, "cfc12": 5}
#: Services that form the surface shortwave between RRTMG calls (FARMS, and swint/couple_farms where the route has
#: them): the eclipse dims the call only, so it is refused beside any of them.
SURFACE_SHORTWAVE_SERVICES = ("farms_sw", "swint_sw", "farms_couple")
#: The shortwave prep kernel's layer rows (mpas_sw_prep: L(4)=co2, L(5)=ch4, L(6)=n2o).
SW_CAMTR_ROWS = {"co2": 4, "ch4": 5, "n2o": 6}


@dataclass(frozen=True)
class WrfRadiationInputs:
    """The resolved keys: WRF's eclipse dimming and CAMtr gases, each on or off."""

    eclipse: bool = False
    ghg: bool = False

    def receipt(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.eclipse:
            out["ra_sw_eclipse"] = 1
        if self.ghg:
            from woof.core.camtr_gases import camtr_identity
            out["ghg_input"] = 1
            out["ghg_source"] = camtr_identity()
        return out


def is_key(key: str) -> bool:
    return key.strip().casefold() in KEYS


def namelist_refusal(keys) -> str | None:
    """The refusal of either key in an MPAS suite-route namelist group, or None."""
    named = sorted({str(key).strip() for key in keys if is_key(str(key))})
    if not named:
        return None
    return (f"{', '.join(named)} in an MPAS namelist: the MPAS v8.4.2 Registry has no such option, so nothing "
            f"would read it; name it on the command line instead, --physics {named[0].casefold()}=1 "
            "(woof.hex.mpasphys.wrf_radiation_v842)")


def _flag(key: str, text: str) -> int:
    value = str(text).strip().strip("\"'")
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"--physics {key}={value}: WRF defines {key} as an integer, 0 or 1") from None
    if number not in (0, 1):
        raise ValueError(f"--physics {key}={value}: WRF defines {key} 0 or 1")
    return number


def configure(config, given: Mapping[str, str]):
    """``config`` (a DriverConfig) with what the ``--physics`` keys ask for; refused where nothing would read them."""
    if not given:
        return config
    values = {key.strip().casefold(): _flag(key.strip().casefold(), text) for key, text in given.items()}
    if values.get("ghg_input") == 0:
        raise ValueError("--physics ghg_input=0 on the MPAS v8.4.2 suite route: WRF's ghg_input=0 is RRTMG's "
                         "year-curve gases, which this route does not run; its default is MPAS's own fixed gases "
                         "(leave the key out), and ghg_input=1 runs WRF's CAMtr gases")
    eclipse, ghg = bool(values.get("ra_sw_eclipse", 0)), bool(values.get("ghg_input", 0))
    if not (eclipse or ghg):
        return config
    from .driver_v842 import Backend
    table = getattr(config, "table_key", "mpasphys_v842")
    named = " ".join(f"{k}=1" for k, on in (("ra_sw_eclipse", eclipse), ("ghg_input", ghg)) if on)
    if table != "mpasphys_v842":
        raise ValueError(f"--physics {named} reads the MPAS v8.4.2 suite's RRTMG slots; this run is on the "
                         f"{table} table")
    selectors, backends = config.selectors, config.backends
    if eclipse:
        if selectors.get("radiation_sw") != "rrtmg_sw" or not config.active("radiation_sw"):
            raise ValueError("--physics ra_sw_eclipse=1 dims the RRTMG shortwave (config_radt_sw_scheme='rrtmg_sw'); "
                             f"this run has radiation_sw={selectors.get('radiation_sw')!r}")
        if backends["radiation_sw"] != Backend.HEX_CUDA:
            raise ValueError("--physics ra_sw_eclipse=1 needs radiation_sw on hex-cuda: MPAS's own Fortran RRTMG "
                             f"({backends['radiation_sw']}) has no eclipse")
        services = getattr(config, "service_backends", {})
        for service in SURFACE_SHORTWAVE_SERVICES:
            if str(services.get(service, Backend.OFF)) != str(Backend.OFF):
                raise ValueError(f"--physics ra_sw_eclipse=1 with the {service} service: it forms the surface "
                                 "shortwave between radiation calls, outside the call the eclipse dims")
    if ghg:
        sides = [(slot, scheme) for slot, scheme in (("radiation_sw", "rrtmg_sw"), ("radiation_lw", "rrtmg_lw"))
                 if config.active(slot)]
        if not sides:
            raise ValueError("--physics ghg_input=1 sets the RRTMG gases; this run has no radiation")
        for slot, scheme in sides:
            if selectors.get(slot) != scheme:
                raise ValueError(f"--physics ghg_input=1 sets the RRTMG gases; this run's {slot} is "
                                 f"{selectors.get(slot)!r}, which would keep its own")
            if backends[slot] != Backend.HEX_CUDA:
                raise ValueError(f"--physics ghg_input=1 needs {slot} on hex-cuda: MPAS's own Fortran RRTMG "
                                 f"({backends[slot]}) has fixed gases")
    return replace(config, wrf_radiation=WrfRadiationInputs(eclipse=eclipse, ghg=ghg))


def inputs(session) -> WrfRadiationInputs | None:
    return getattr(getattr(session, "config", None), "wrf_radiation", None)


def current_time(session) -> datetime:
    """The MPAS clock at this physics call (the driver's calendar, mpas_atmphys_manager.F:204-213)."""
    calendar = getattr(getattr(session, "arguments", None), "calendar", None) or {}
    stamp = calendar.get("current_date")
    if stamp is None:
        clock = getattr(getattr(session, "native", None), "clock_state", None)
        if clock is None:
            raise ValueError("ra_sw_eclipse/ghg_input need the MPAS clock at the radiation call, and this "
                             "session carries none")
        stamp = clock.current_time.stamp()
    return datetime.strptime(str(stamp).strip()[:19], "%Y-%m-%d_%H:%M:%S")


def camtr_gases(session) -> dict[str, float]:
    """``read_CAMgases(yr, julian)`` at this call: REAL(8) mole fractions (woof.core.camtr_gases)."""
    from woof.core.camtr_gases import camtr_trace_gases
    from woof.core.wrf_radiation_clock import wrf_calendar_scalars
    now = current_time(session)
    julian = wrf_calendar_scalars(now, 0.0)[0]
    return camtr_trace_gases(now.year, julian)


def lw_gases(gases: Mapping[str, float] | None) -> tuple[float, ...]:
    """The longwave solver's eight gas values: MPAS's, with the CAMtr ones in their slots."""
    values = list(MPAS_LW_GASES)
    for name, slot in LW_CAMTR_SLOTS.items():
        if gases is not None:
            values[slot] = gases[name]
    return tuple(values)


def wrf_eclipse_hour(gmt, xtime, radt) -> float:
    """module_ra_eclipse.F:150-156: ``gmt + mod(xtime + radt, 1440) / 60`` in REAL(4), less 24 past midnight."""
    hour = F(F(gmt) + F(F(np.fmod(F(F(xtime) + F(radt)), F(1440))) / F(60)))
    if hour >= F(24):
        hour = F(hour - F(24))
    return float(hour)


def obscuration(session, latitude_deg, longitude_deg, *, xtime, radt, gmt):
    """Each column's eclipse obscuration at this shortwave call, on the device (woof.eclipse_windows)."""
    from woof.eclipse_windows import EclipseGeometry
    geometry = getattr(session, "_wrf_eclipse_geometry", None)
    if geometry is None or geometry.latitude.shape != latitude_deg.shape:
        geometry = session._wrf_eclipse_geometry = EclipseGeometry(latitude_deg, longitude_deg)
    else:
        # A moving region re-points its cells: the shadow follows the live grid.
        geometry.locate(latitude_deg, longitude_deg)
    return geometry.at(current_time(session), native_hour=wrf_eclipse_hour(gmt, xtime, radt)).copy()
