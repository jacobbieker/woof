"""PV power at listed solar sites: every-step irradiance and PV conversion.

NOT WRF.  WRF has no photovoltaic conversion; this is a woof addition, off
unless ``[output] solar_sites = "sites.csv"`` names a PV-system CSV
(:func:`woof.solarfarm.system.read_sites`).  Every sidecar it writes says so
(``wrf_equivalent = "none"``).

A solar farm is graded on GENERATION, and generation is a non-linear
function of irradiance, cell temperature and inverter clipping: the power
of a 15-minute mean irradiance is not the 15-minute mean power, and a
history frame every 15-60 minutes aliases every cloud edge that crosses
the farm between frames.  WRF-Solar answers the first half of that with
per-step point output (tslist, ``process_time_series = 2``); this
diagnostic adds the second half.  With ``[output] solar_sites`` set:

1. **every completed model step** (the dycore epilogue, beside the
   hub-wind and wind-farm windows of :mod:`woof.core.interval_diagnostics`)
   copies, at each listed site's NEAREST mass cell
   (:func:`woof.core.hub_wind_diag.locate_sites`), the model's own float32
   words of: SWDOWN (GHI), SWDDNI (DNI), SWDDIF (DHI) -- the per-step
   swint fit when ``swint_opt = 1`` (WRF's driver rewrites them every step
   there; otherwise they are held between radiation calls, as WRF holds
   them) -- T2, U10, V10, the surface albedo, SNOWNC, and, when the run
   carries them, FARMS' SWDOWN2/SWDDNI2/SWDDIF2 and the clear-sky
   SWDOWNC/SWDDNIC.  These are gathers, not arithmetic: on the device they
   are index copies into a growing (sample, field, site) buffer, so the
   CUDA, Metal and NumPy roads record the same words, and nothing reaches
   the host until a history frame is written;
2. **at each history write** the window's samples come to the host and
   :func:`woof.solarfarm.system.simulate` turns each site's series into
   plane-of-array irradiance, cell temperature, DC and AC power
   (float64, exact against pvlib 0.13.1; see that module), and the
   window is flushed to a sidecar ``solar_d0N_<valid time>.nc``: the
   per-step series of every input and output, and per-site and
   farm-summed time-weighted means and energy over the window.

THE TIME OF A SAMPLE.  A sample is recorded at the END of its step, but the
physics that produced its irradiance ran at the step's START (WRF's
radiation driver and swint evaluate at the step's ``xtime``).  The PV
conversion takes the sample at its step's start time -- the instant whose
sun the fluxes belong to -- and weights it by the step length in the window
means: each sample stands for its step ``[t, t + dt)``.  Under
``swint_opt = 0`` the irradiance is held between radiation calls; the
sidecar records ``swint_opt`` so a reader knows which it has.

WHAT A RESTART DOES.  Like the other interval windows, the window restarts
on resume, and the carried panel-snow state (``snow = "nrel"`` systems)
starts again from bare panels.  Nothing here is a trajectory input: no
restart identity binds it.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta
import os
from pathlib import Path

import numpy as np

from woof.core.hub_wind_diag import (_array_module, _epoch_seconds,
                                     locate_sites)

DTYPE = np.float32

#: Registry name of this diagnostic (:mod:`woof.core.interval_diagnostics`).
DIAGNOSTIC_NAME = "solar_sites"

#: More sites than this in one CSV is a typo, not a farm: a site is a PV
#: system (an inverter block or a whole plant), not a panel.
MAX_SITES = 20000

#: The always-present sampled fields, in buffer order: sidecar name and
#: the long name written beside it.
CORE_FIELDS = (
    ("GHI", "W m-2", "global horizontal irradiance (SWDOWN)"),
    ("DNI", "W m-2", "direct normal irradiance (SWDDNI)"),
    ("DHI", "W m-2", "diffuse horizontal irradiance (SWDDIF)"),
    ("T2", "K", "2 m air temperature"),
    ("U10", "m s-1", "10 m grid-relative x wind"),
    ("V10", "m s-1", "10 m grid-relative y wind"),
    ("ALBEDO", "1", "surface albedo"),
    ("SNOWNC", "mm", "accumulated grid-scale snow and ice (water)"),
)
#: Sampled when the run carries them (clear sky, FARMS).
OPTIONAL_FIELDS = (
    ("GHI_CLEAR", "W m-2", "clear-sky global horizontal irradiance (SWDOWNC)"),
    ("DNI_CLEAR", "W m-2", "clear-sky direct normal irradiance (SWDDNIC)"),
    ("GHI_FARMS", "W m-2", "FARMS global horizontal irradiance (SWDOWN2)"),
    ("DNI_FARMS", "W m-2", "FARMS direct normal irradiance (SWDDNI2)"),
    ("DHI_FARMS", "W m-2", "FARMS diffuse horizontal irradiance (SWDDIF2)"),
)
_OPTIONAL_SOURCES = {"GHI_CLEAR": "swdownc", "DNI_CLEAR": "swddnic",
                     "GHI_FARMS": "swdown2", "DNI_FARMS": "swddni2",
                     "DHI_FARMS": "swddif2"}


class SolarSitesError(RuntimeError):
    """A solar-site window that cannot be built or folded."""


class SolarSitesUnsupportedRoad(SolarSitesError):
    """A publisher or road that cannot honour the window."""


def surface_sources(state) -> dict:
    """Name -> live 2-D float32 surface array for every sampled field the
    state carries (``None`` where absent).

    GHI/DNI/DHI are exactly the arrays history publishes as SWDOWN, SWDDNI
    and SWDDIF (:func:`woof.io.history_layout.surface_solar_history_fields`
    picks the per-step swint pair under ``swint_opt = 1``); for Dudhia and
    GSFC, which history leaves without either, DNI/DHI are the driver's
    Ruiz-Arias SWDDNI/SWDDIF (:mod:`woof.core.ruiz_arias`).
    """
    from woof.io.history_layout import surface_solar_history_fields

    physics = getattr(state, "physics", None)
    if physics is None:
        raise SolarSitesError(
            "solar sites need the domain's physics driver; this state has none")
    fields = physics.fields
    out = dict.fromkeys([row[0] for row in CORE_FIELDS + OPTIONAL_FIELDS])
    if getattr(physics, "radiation_active", False):
        out["GHI"] = fields.get("swdown")
        solar = surface_solar_history_fields(physics)
        out["DNI"] = solar.get("SWDDNI")
        out["DHI"] = solar.get("SWDDIF")
        if (out["DNI"] is None and out["DHI"] is None
                and _ruiz_arias_scheme(physics)):
            # Dudhia/GSFC: WRF's driver fills SWDDNI/SWDDIF with its
            # Ruiz-Arias split, which the physics driver runs while this
            # window is attached (PhysicsDriver._ruiz_arias_wanted); under
            # swint_opt = 1 the same fields carry the per-step fit.
            out["DNI"] = fields.get("swddni")
            out["DHI"] = fields.get("swddif")
        for name, key in _OPTIONAL_SOURCES.items():
            out[name] = fields.get(key)
    for name, key in (("T2", "t2"), ("U10", "u10"), ("V10", "v10"),
                      ("ALBEDO", "albedo")):
        out[name] = fields.get(key)
    micro = getattr(physics, "microphysics", None)
    out["SNOWNC"] = None if micro is None else getattr(micro, "snownc", None)
    return out


def _ruiz_arias_scheme(physics) -> bool:
    """Whether the driver's shortwave takes WRF's Ruiz-Arias split."""
    from woof.core.ruiz_arias import RUIZ_ARIAS_SW_SCHEMES
    return (int(getattr(physics, "ra_sw_physics", 0) or 0)
            in RUIZ_ARIAS_SW_SCHEMES)


class _Series:
    """The window's per-step samples, held where the model state is."""

    def __init__(self, xp, sj, si, names):
        self.xp = xp
        self.sj, self.si = sj, si
        self.names = tuple(names)
        self.n_sites = int(sj.shape[0])
        self._capacity = 0
        self._buffer = None
        self.reset()

    def reset(self) -> None:
        #: (step start offset in the window, step length) per sample.
        self.steps: list[tuple[float, float]] = []

    def _grow(self) -> None:
        capacity = max(64, 2 * self._capacity)
        buffer = self.xp.empty((capacity, len(self.names), self.n_sites),
                               dtype=DTYPE)
        n = len(self.steps)
        if n:
            buffer[:n] = self._buffer[:n]
        self._buffer, self._capacity = buffer, capacity

    def record(self, start_s: float, dt: float, sources) -> None:
        n = len(self.steps)
        if n >= self._capacity:
            self._grow()
        # Index the buffer directly (no row view): the MLX facade's views
        # are copies, so a write through one would be lost.
        for k, name in enumerate(self.names):
            source = sources[name]
            if source is None:
                self._buffer[n, k] = DTYPE(np.nan)
            else:
                self._buffer[n, k] = source[self.sj, self.si]
        self.steps.append((float(start_s), float(dt)))

    def load(self, steps, samples) -> None:
        while self._capacity < len(steps):
            self._grow()
        self._buffer[:len(steps)] = self.xp.asarray(samples)
        self.steps = [(float(s), float(d)) for s, d in steps]

    def host(self) -> np.ndarray:
        n = len(self.steps)
        if n == 0:
            return np.zeros((0, len(self.names), self.n_sites), dtype=DTYPE)
        part = self._buffer[:n]
        return part.copy() if self.xp is np else part.get()


class SolarSitesDiagnostic:
    """One domain's solar-site window (see the module docstring).

    Construct through :func:`attach_solar_sites`.  ``located`` is the
    ``inside`` list of :func:`locate_sites`; its order is the site axis of
    the sidecar.
    """

    name = DIAGNOSTIC_NAME

    def __init__(self, request, located, *, xp=np, device_id=None,
                 outside=(), grid_id: int = 1, swint_opt: int = 0,
                 sampled=None):
        self.request = request
        self.xp = xp
        self.device_id = device_id
        self.grid_id = int(grid_id)
        self.outside = tuple(outside)
        self.swint_opt = int(swint_opt)
        by_name = {s.id: s for s in request.systems}
        self.rows = tuple(located)
        self.systems = tuple(by_name[row[0]] for row in self.rows)
        self.n = len(self.systems)
        if not self.n:
            raise SolarSitesError(
                f"d{self.grid_id:02d}: a solar-site window needs at least one "
                "site inside the domain")
        #: The sampled names: the core set plus whichever optional fields
        #: the run carries, fixed at the first step (the driver may not
        #: exist yet when the window is attached) unless given here.
        self.names = None
        self.series = None
        if sampled is not None:
            self._bind(sampled)
        #: What GHI/DNI/DHI are between radiation calls, where the route's differ from WRF's.
        self.irradiance_source = None
        self.window_s = 0.0
        self.window_steps = 0
        #: Per-system panel-snow state carried from window to window.
        self.snow_state = [None] * self.n
        # SNOWNC at the previous window's last sample (None on a fresh or
        # resumed run), so a later window's first step keeps its snowfall.
        self.last_snownc = None

    def _bind(self, sampled) -> None:
        self.names = tuple(row[0] for row in CORE_FIELDS) + tuple(
            name for name, *_ in OPTIONAL_FIELDS if name in sampled)
        sj = np.array([r[3] for r in self.rows], dtype=np.int64)
        si = np.array([r[4] for r in self.rows], dtype=np.int64)
        with self._device():
            self.series = _Series(self.xp, self.xp.asarray(sj),
                                  self.xp.asarray(si), self.names)

    def _device(self):
        if self.xp is np or self.device_id is None:
            return nullcontext()
        import cupy as cp
        return cp.cuda.Device(self.device_id)

    # -- the registry protocol ----------------------------------------------

    def on_step(self, state, dt: float) -> None:
        """Record one completed step of length ``dt``."""
        dt = float(dt)
        sources = surface_sources(state)
        if self.series is None:
            physics = state.physics
            # swint_opt as the driver built it: a swint fit object under 1,
            # the FARMS fields under 2, neither under 0.
            self.swint_opt = (
                1 if getattr(physics, "swint", None) is not None else
                2 if "swdown2" in physics.fields else 0)
            self._bind({name for name, *_ in OPTIONAL_FIELDS
                        if sources[name] is not None})
        missing = [name for name in self.names[:3] if sources[name] is None]
        if missing:
            raise SolarSitesError(
                f"d{self.grid_id:02d}: [output] solar_sites needs "
                f"{', '.join(missing)} from the shortwave scheme, and this "
                "run's scheme publishes none.  SWDDNI/SWDDIF come from RRTMG "
                "or RTE-RRTMGP (ra_sw_physics = 4), or from the radiation "
                "driver's Ruiz-Arias split for Dudhia (1) and GSFC (2); CAM, "
                "GFDL and the others hand over no direct/diffuse split.")
        with self._device():
            self.series.record(self.window_s, dt, sources)
        self.window_s += dt
        self.window_steps += 1

    def history_fields(self, state) -> dict:
        """No history fields: everything goes to the sidecar."""
        return {}

    def close_interval(self, state, *, valid_time, output_dir,
                       grid_id: int) -> Path | None:
        """Convert and flush this window, and restart it."""
        path = None
        if self.window_steps:
            path = write_solar_sidecar(self, valid_time=valid_time,
                                       output_dir=output_dir,
                                       grid_id=int(grid_id))
        if self.series is not None:
            self.series.reset()
        self.window_s = 0.0
        self.window_steps = 0
        return path

    # -- a checkpoint -----------------------------------------------------------

    def restart_state(self) -> dict:
        """The open window's samples and the snow carried between windows, on the host."""
        samples = None if self.series is None else self.series.host()
        return {"names": self.names, "samples": samples,
                "steps": [] if self.series is None else list(self.series.steps),
                "swint_opt": self.swint_opt, "window_s": self.window_s, "window_steps": self.window_steps,
                "snow_state": list(self.snow_state),
                "last_snownc": None if self.last_snownc is None else self.last_snownc.copy()}

    def restore(self, saved) -> None:
        """Continue the window of :meth:`restart_state`, taken with the same sites."""
        if saved["steps"]:
            core = {row[0] for row in CORE_FIELDS}
            self._bind({name for name in saved["names"] if name not in core})
            with self._device():
                self.series.load(saved["steps"], saved["samples"])
            self.swint_opt = int(saved["swint_opt"])
        self.window_s, self.window_steps = float(saved["window_s"]), int(saved["window_steps"])
        self.snow_state = list(saved["snow_state"])
        last = saved["last_snownc"]
        self.last_snownc = None if last is None else np.array(last)

    def refuse_publisher(self, reason: str) -> None:
        from woof.explain import layered
        raise SolarSitesUnsupportedRoad(layered(
            f"[output] solar_sites is configured on d{self.grid_id:02d}, "
            f"but {reason}.  Remove solar_sites from this domain's [output], "
            "or run it on the resident road.",
            "The solar-site window records every step in the dycore "
            "epilogue and flushes at every history write; this road would "
            "publish frames without it."))

    # -- conversion ------------------------------------------------------------

    def window_samples(self, valid_time: datetime) -> dict:
        """The window's samples on the host: ``times`` (each sample's step
        START, datetime64[ns] UTC), ``dt`` (s) and ``fields`` name ->
        (sample, site) float32."""
        data = self.series.host()
        steps = self.series.steps
        end = valid_time if valid_time.tzinfo is None else \
            valid_time.replace(tzinfo=None)
        start = end - timedelta(seconds=self.window_s)
        times = np.array([np.datetime64(start + timedelta(seconds=s), "ns")
                          for s, _ in steps], dtype="datetime64[ns]")
        dt = np.array([d for _, d in steps], dtype=np.float64)
        fields = {name: data[:, k, :] for k, name in enumerate(self.names)}
        return {"times": times, "dt": dt, "fields": fields}

    def convert(self, samples) -> list[dict]:
        """:func:`woof.solarfarm.system.simulate` per site over the window."""
        from woof.solarfarm import simulate

        f = samples["fields"]
        out = []
        snowfall_all = None
        if "SNOWNC" in f:
            # Snowfall per step (cm of snow) from the accumulated water
            # equivalent: 1 mm water ~ 1 cm snow (the 10:1 ratio).  The
            # increment into the first sample comes from the previous
            # window's last sample; on a fresh or resumed run it is zero.
            snownc = f["SNOWNC"].astype(np.float64)
            snowfall_all = np.zeros_like(snownc)
            snowfall_all[1:] = np.maximum(np.diff(snownc, axis=0), 0.0)
            if self.last_snownc is not None:
                snowfall_all[0] = np.maximum(snownc[0] - self.last_snownc,
                                             0.0)
            self.last_snownc = snownc[-1].copy()
        for k, system in enumerate(self.systems):
            col = {name: f[name][:, k].astype(np.float64) for name in f}
            wind = np.hypot(col["U10"], col["V10"])
            result = simulate(
                system, samples["times"], col["GHI"], col["DNI"], col["DHI"],
                col["T2"] - 273.15, wind,
                albedo=col["ALBEDO"],
                snowfall=None if snowfall_all is None else snowfall_all[:, k],
                snow_state=self.snow_state[k])
            self.snow_state[k] = result.get("snow_state")
            out.append(result)
        return out


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------

def sidecar_filename(valid_time: datetime, grid_id: int) -> str:
    """``solar_d0N_YYYY-MM-DD_HH:MM:SS.nc``, the wrfout time spelling."""
    return f"solar_d{int(grid_id):02d}_{valid_time:%Y-%m-%d_%H:%M:%S}.nc"


#: PV outputs written per (sample, site): key in simulate's result,
#: sidecar name, units, long name.
PV_SERIES = (
    ("solar_zenith", "SOLAR_ZENITH", "degree", "solar zenith angle"),
    ("surface_tilt", "SURFACE_TILT", "degree", "module tilt"),
    ("surface_azimuth", "SURFACE_AZIMUTH", "degree", "module azimuth"),
    ("aoi", "AOI", "degree", "angle of incidence"),
    ("poa_global", "POA_GLOBAL", "W m-2", "front plane-of-array irradiance"),
    ("poa_direct", "POA_DIRECT", "W m-2", "front plane-of-array beam"),
    ("poa_back", "POA_BACK", "W m-2", "rear plane-of-array irradiance"),
    ("effective_irradiance", "EFFECTIVE_IRRADIANCE", "W m-2",
     "irradiance reaching the cells after IAM, shading, bifacial and snow"),
    ("cell_temperature", "CELL_T", "degC", "cell temperature"),
    ("dc_w", "PDC", "W", "DC power"),
    ("ac_w", "PAC", "W", "AC power"),
    ("clipping_w", "PCLIP", "W", "power lost to inverter clipping"),
)


def _weighted_mean(values: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Time-weighted mean over the window along axis 0 (sample)."""
    return np.sum(values * dt[:, None], axis=0) / np.sum(dt)


def write_solar_sidecar(diagnostic: SolarSitesDiagnostic, *, valid_time,
                        output_dir, grid_id: int) -> Path:
    """One window's per-step series and window statistics, atomically."""
    import netCDF4

    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

    samples = diagnostic.window_samples(valid_time)
    results = diagnostic.convert(samples)
    dt = samples["dt"]
    n_t = dt.shape[0]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / sidecar_filename(valid_time, grid_id)
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    systems, rows = diagnostic.systems, diagnostic.rows
    pv = {name: np.stack([np.asarray(r[key], dtype=np.float64)
                          for r in results], axis=1)
          for key, name, _, _ in PV_SERIES if key in results[0]}
    methods = results[0].get("methods", {})
    epoch = np.array([_epoch_seconds(datetime.fromisoformat(
        str(np.datetime_as_string(t, unit="us"))))
        for t in samples["times"]], dtype=np.float64)
    units = {row[0]: row[1] for row in CORE_FIELDS + OPTIONAL_FIELDS}
    longs = {row[0]: row[2] for row in CORE_FIELDS + OPTIONAL_FIELDS}
    with NETCDF4_IO_LOCK:
        with netCDF4.Dataset(temp, "w", format="NETCDF4") as ds:
            ds.createDimension("site", diagnostic.n)
            ds.createDimension("sample", n_t)
            var = ds.createVariable("site_name", str, ("site",))
            for index, system in enumerate(systems):
                var[index] = system.id
            for name, values, dtype, unit, long_name in (
                    ("site_lat", [s.lat for s in systems], "f8",
                     "degree_north", "listed site latitude"),
                    ("site_lon", [s.lon for s in systems], "f8",
                     "degree_east", "listed site longitude"),
                    ("grid_j", [r[3] for r in rows], "i4", "1",
                     "0-based south_north index of the sampled mass cell"),
                    ("grid_i", [r[4] for r in rows], "i4", "1",
                     "0-based west_east index of the sampled mass cell"),
                    ("site_distance_m", [r[7] for r in rows], "f8", "m",
                     "great-circle distance site to cell centre"),
                    ("dc_capacity", [s.dc_kw * 1000.0 for s in systems], "f8",
                     "W", "DC nameplate"),
                    ("ac_capacity", [s.ac_kw * 1000.0 for s in systems], "f8",
                     "W", "AC (inverter) nameplate")):
                v = ds.createVariable(name, dtype, ("site",))
                v.units, v.long_name = unit, long_name
                v[:] = np.asarray(values)
            v = ds.createVariable("time", "f8", ("sample",))
            v.units = "seconds since 1970-01-01 00:00:00 UTC"
            v.long_name = "start of the model step the sample stands for"
            v[:] = epoch
            v = ds.createVariable("step_seconds", "f8", ("sample",))
            v.units, v.long_name = "s", "length of the sample's model step"
            v[:] = dt
            for name in diagnostic.names:
                v = ds.createVariable(name, "f4", ("sample", "site"))
                v.units, v.long_name = units[name], longs[name]
                v[:] = samples["fields"][name]
            for _, name, unit, long_name in PV_SERIES:
                if name not in pv:
                    continue
                v = ds.createVariable(name, "f8", ("sample", "site"))
                v.units, v.long_name = unit, long_name
                v[:] = pv[name]
            seconds = float(np.sum(dt))
            for name, source, unit, long_name in (
                    ("GHI_MEAN", samples["fields"]["GHI"], "W m-2",
                     "time-mean GHI over the window"),
                    ("DNI_MEAN", samples["fields"]["DNI"], "W m-2",
                     "time-mean DNI over the window"),
                    ("DHI_MEAN", samples["fields"]["DHI"], "W m-2",
                     "time-mean DHI over the window"),
                    ("POA_GLOBAL_MEAN", pv.get("POA_GLOBAL"), "W m-2",
                     "time-mean front plane-of-array irradiance"),
                    ("PAC_MEAN", pv.get("PAC"), "W",
                     "time-mean AC power over the window")):
                if source is None:
                    continue
                v = ds.createVariable(name, "f8", ("site",))
                v.units, v.long_name = unit, long_name
                v[:] = _weighted_mean(np.asarray(source, np.float64), dt)
            if "PAC" in pv:
                v = ds.createVariable("ENERGY_AC", "f8", ("site",))
                v.units = "Wh"
                v.long_name = "AC energy over the window"
                v[:] = np.sum(pv["PAC"] * dt[:, None], axis=0) / 3600.0
                farm = np.sum(pv["PAC"], axis=1)
                v = ds.createVariable("PAC_FARM", "f8", ("sample",))
                v.units, v.long_name = "W", "summed AC power of every site"
                v[:] = farm
                for name, value, unit, long_name in (
                        ("PAC_FARM_MEAN", float(np.sum(farm * dt) / seconds),
                         "W", "time-mean summed AC power over the window"),
                        ("ENERGY_AC_FARM", float(np.sum(farm * dt) / 3600.0),
                         "Wh", "summed AC energy over the window")):
                    v = ds.createVariable(name, "f8", ())
                    v.units, v.long_name = unit, long_name
                    v.assignValue(value)
            ds.setncatts({
                "title": "woof PV power at listed solar sites",
                "wrf_equivalent": "none (non-WRF PV conversion, opt-in)",
                "grid_id": np.int32(grid_id),
                "valid_time": f"{valid_time:%Y-%m-%d_%H:%M:%S}",
                "valid_time_epoch_s": _epoch_seconds(valid_time),
                "window_seconds": seconds,
                "swint_opt": np.int32(diagnostic.swint_opt),
                "irradiance_between_radiation_calls": (
                    diagnostic.irradiance_source or
                    ("swint fit every step" if diagnostic.swint_opt == 1 else
                     "held from the last radiation call")),
                "sites_source": str(diagnostic.request.source or ""),
                "sites_outside_domain": ",".join(diagnostic.outside),
                "pv_methods": "; ".join(f"{k}={v}" for k, v in
                                        sorted(dict(methods).items())),
                "method": (
                    "nearest mass cell; the model's own float32 words of "
                    "SWDOWN/SWDDNI/SWDDIF (and T2, U10, V10, ALBEDO, SNOWNC) "
                    "every model step, each sample at its step's start time "
                    "and weighted by its step length; PV conversion by "
                    "woof.solarfarm.system.simulate (float64, exact against "
                    "pvlib 0.13.1)"),
            })
    os.replace(temp, path)
    return path


# ---------------------------------------------------------------------------
# Attachment
# ---------------------------------------------------------------------------

def _host(array):
    return array if isinstance(array, np.ndarray) else array.get()


def attach_solar_sites(state, selection, *, nx: int, ny: int, dx: float,
                       dy: float, grid_id: int, latlon=None,
                       streamed: bool = False):
    """Attach the window ``selection`` asks for to ``state`` (or nothing);
    :func:`woof.core.windfarm_power_diag.attach_windfarm_power`'s rules."""
    from woof.core import interval_diagnostics
    from woof.explain import layered

    request = getattr(selection, "solar_sites", None)
    if request is None:
        return None
    if len(request.systems) > MAX_SITES:
        raise SolarSitesError(
            f"[output] solar_sites lists {len(request.systems)} sites; the "
            f"limit is {MAX_SITES}")
    if streamed or getattr(state, "_streamed_domain", None) is not None:
        raise SolarSitesUnsupportedRoad(layered(
            f"[output] solar_sites is configured on d{int(grid_id):02d}, "
            "which runs [tiles]-streamed.  Run the domain resident (its own "
            "tiles = { mode = \"off\" }) or remove solar_sites.",
            "The step is a tile sweep that never reaches the dycore "
            "epilogue the window records in."))
    existing = interval_diagnostics.get(state, DIAGNOSTIC_NAME)
    if existing is not None:
        if existing.request == request:
            return existing
        raise SolarSitesError(
            f"d{int(grid_id):02d} already carries a solar-site window built "
            "from a different [output] request")
    if latlon is None:
        raise SolarSitesError(
            f"d{int(grid_id):02d}: [output] solar_sites needs the domain's "
            "mass-point latitude/longitude to place the sites")
    lat, lon = (_host(plane) for plane in latlon())
    located = locate_sites([(s.id, s.lat, s.lon) for s in request.systems],
                           lat, lon, dx=dx, dy=dy)
    if not located["inside"]:
        from woof.explain import warn
        warn(f"d{int(grid_id):02d}: none of the {len(request.systems)} "
             "[output] solar_sites lies inside this domain, so it writes no "
             "solar sidecar",
             why="a site is diagnosed by every domain that contains it and "
                 "by no other")
        return None
    xp = _array_module(state)
    device_id = None if xp is np else int(state.u.device.id)
    diagnostic = SolarSitesDiagnostic(
        request, located["inside"], xp=xp, device_id=device_id,
        outside=located["outside"], grid_id=grid_id)
    interval_diagnostics.attach(state, diagnostic)
    return diagnostic


__all__ = [
    "CORE_FIELDS",
    "DIAGNOSTIC_NAME",
    "OPTIONAL_FIELDS",
    "PV_SERIES",
    "SolarSitesDiagnostic",
    "SolarSitesError",
    "SolarSitesUnsupportedRoad",
    "attach_solar_sites",
    "sidecar_filename",
    "surface_sources",
    "write_solar_sidecar",
]
