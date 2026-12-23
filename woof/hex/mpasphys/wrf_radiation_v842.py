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
it dims the call only), and in an MPAS namelist (the Registry has no such option).  Neither carries model state: a
resumed run recomputes both at its first radiation call.

History.  With ``ra_sw_eclipse=1`` every history frame (the ``output`` stream) also carries WRF's eclipse fields,
the rows WRF v4.8.1's package ``eclipsescheme`` (Registry.EM_COMMON:1004-1007, 3190) writes, under WRF's netCDF
names (the Registry data names upper-cased, tools/gen_wrf_io.c), its units and its description text (as
``long_name`` and ``description``)::

    ECMASK      integer [nCells]  0 none, 1 partial, 2 total, 3 annular   "ECLIPSE MASK"       dimensionless
    ECOBSC      real    [nCells]  the obscuration the shortwave used       "ECLIPSE OBSCURITY"  dimensionless
    ELON_TRACK  real    [Time]    the centre line's longitude              "ECLIPSE LON"        degrees
    ELAT_TRACK  real    [Time]    the centre line's latitude               "ECLIPSE LAT"        degrees

They are the last shortwave call's words, as WRF's state holds them between radiation calls: ECOBSC is, word for
word, the obscuration that call's ``scon`` was formed from; the track is 1e30 (module_ra_eclipse.F MISSING) outside
an eclipse window.  Before the first shortwave call they are WRF's Registry initial words (zeros).  WRF carries
them in its restart ("rh"); a one-card hex checkpoint carries them too (``wrf_eclipse``), so a resumed run's frames
before its first shortwave call hold the straight run's words (an LTS class checkpoint does not: its resume holds
zeros until that call, and the receipt's ``resume`` row says so).  They are written on one card and on the LTS class
executor (class 0 gathers the classes' cells); same-host ranks do not write them (the receipt says so).  Without
the key nothing here is built and every frame is word for word what it was.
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


#: WRF v4.8.1 Registry/Registry.EM_COMMON:1004-1007 (package eclipsescheme, ra_sw_eclipse==1, line 3190; all "rh"),
#: in the Registry's order: netCDF name -> (Registry type, axes without Time, units, description).
HISTORY = {
    "ECMASK": ("integer", ("nCells",), "dimensionless", "ECLIPSE MASK"),
    "ECOBSC": ("real", ("nCells",), "dimensionless", "ECLIPSE OBSCURITY"),
    "ELON_TRACK": ("real", (), "degrees", "ECLIPSE LON"),
    "ELAT_TRACK": ("real", (), "degrees", "ECLIPSE LAT"),
}
#: The checkpoint payload key (moving_v842.carrier_payload).
CARRIER_KEY = "wrf_eclipse"


class EclipseHistory:
    """WRF's eclipse fields for the history frames: the last shortwave call's words (module docstring)."""

    def __init__(self, session, ncells: int):
        self.session, self.ncells = session, int(ncells)
        self.held = None                    # a checkpoint's words, until the first shortwave call

    def words(self) -> dict[str, np.ndarray]:
        """name -> host words: ECMASK int32 [nCells], ECOBSC float32 [nCells], the tracks float32 scalars.

        The geometry (obscuration) exists from the first shortwave call on; before it, a checkpoint's words or
        zeros."""
        geometry = getattr(self.session, "_wrf_eclipse_geometry", None)
        if geometry is None:
            if self.held is not None:
                return {name: value.copy() for name, value in self.held.items()}
            # Before the first call: WRF's Registry initial words.
            return {"ECMASK": np.zeros(self.ncells, np.int32), "ECOBSC": np.zeros(self.ncells, np.float32),
                    "ELON_TRACK": np.zeros((), np.float32), "ELAT_TRACK": np.zeros((), np.float32)}
        import cupy as cp
        solve = int(geometry.obscuration.size)
        if solve > self.ncells:
            raise ValueError(f"the eclipse geometry holds {solve} cells, the history frame {self.ncells}")
        mask, obscur = np.zeros(self.ncells, np.int32), np.zeros(self.ncells, np.float32)
        mask[:solve] = cp.asnumpy(geometry.mask).reshape(-1)
        obscur[:solve] = cp.asnumpy(geometry.obscuration).reshape(-1)
        return {"ECMASK": mask, "ECOBSC": obscur,
                "ELON_TRACK": np.asarray(cp.asnumpy(geometry.track_longitude).reshape(-1)[0], np.float32),
                "ELAT_TRACK": np.asarray(cp.asnumpy(geometry.track_latitude).reshape(-1)[0], np.float32)}

    def history_fields(self) -> dict[str, tuple]:
        """The writer's extra fields: name -> (words, axes, units, attributes)."""
        words = self.words()
        return {name: (words[name], dims, units, {"long_name": text, "description": text})
                for name, (_, dims, units, text) in HISTORY.items()}

    def restart_state(self) -> dict[str, Any]:
        return {"ncells": self.ncells, **self.words()}

    def restore(self, state) -> str:
        """A checkpoint's words, held until the first shortwave call; how the resume took them."""
        if state is None:
            return "the checkpoint carries no eclipse fields: zeros until the first shortwave call"
        if int(state.get("ncells", -1)) != self.ncells:
            return (f"the checkpoint's eclipse fields cover {state.get('ncells')} cells, this mesh "
                    f"{self.ncells}: zeros until the first shortwave call")
        self.held = {"ECMASK": np.asarray(state["ECMASK"], np.int32).reshape(self.ncells),
                     "ECOBSC": np.asarray(state["ECOBSC"], np.float32).reshape(self.ncells),
                     "ELON_TRACK": np.asarray(state["ELON_TRACK"], np.float32).reshape(()),
                     "ELAT_TRACK": np.asarray(state["ELAT_TRACK"], np.float32).reshape(())}
        return "restored from the checkpoint until the first shortwave call"


def attach_history(session, output, *, ncells: int, halo=None, resumed: bool = False, carrier=None):
    """Put WRF's eclipse fields on the history frames of an ``ra_sw_eclipse=1`` run; its receipt row, or None.

    Nothing is built without the key."""
    wrf = inputs(session)
    if wrf is None or not wrf.eclipse:
        return None
    names = list(HISTORY)
    if halo is not None:
        return {"fields": names, "written": False,
                "reason": "same-host ranks: the writer's extra fields are written from one card's cells"}
    history = session._wrf_eclipse_history = EclipseHistory(session, ncells)
    row = {"fields": names, "written": True, "source": "WRF v4.8.1 Registry.EM_COMMON:1004-1007"}
    if resumed:
        row["resume"] = history.restore(None if carrier is None else carrier.get(CARRIER_KEY))
    previous = getattr(output, "extra_history", None)
    output.extra_history = lambda: {**(previous() if previous else {}), **history.history_fields()}
    return row
