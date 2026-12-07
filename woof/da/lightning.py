"""Lightning data assimilation (EXPERIMENTAL, uncalibrated for any region).

Two ways in, from one formula.

**The nudging function** is Fierro et al. (2012, Mon. Wea. Rev. 140,
2609-2627), written here from the published description and not from any
code:

    Qv = A Qsat + B Qsat tanh(C X) [1 - tanh(D Qg^alpha)]

* ``X`` is the gridded flash rate: flashes per 9 km2 per 10 min in the
  2012 paper (a 3 km cell), which is what
  :func:`woof.obs.lightning.grid_flashes` scales its ``rate`` to.
* ``Qg`` is the model's graupel mixing ratio, in g/kg; ``Qsat`` is the
  saturation mixing ratio.
* A = 0.81, B = 0.2, C = 0.01, D = 0.25, alpha = 2.2.
* Water vapour is added at constant temperature, and only:
  - in the mixed-phase layer between the 0 C and -20 C isotherms;
  - where a flash was observed;
  - where the result exceeds the background (the function never dries);
  - where the background relative humidity is below a threshold: 80% on
    24 May 2011, 90% on 29 June 2012 (Fierro et al. 2014 preprint);
  - where graupel is below 3 g/kg. An existing storm is left to its own
    dynamics.

The paper nudges at every time step through each 10-minute lightning bin.
:func:`qv_increment` is that update at one instant. A driver that applies
it once per bin, at checkpoint boundaries, is doing intermittent nudging,
which is weaker. It says so in its receipts.

**Pseudo-humidity observations** follow Wang et al. (2017, Atmosphere 8,
55). The target ``Qv`` becomes a relative humidity profile and enters
3D-Var as a sounding. :func:`pseudo_rh_reports` builds FM-35 TEMP reports
at lit columns, and :func:`write_obs_gts` writes them beside the
conventional reports in one ``ob.ascii``. Each level carries the
background temperature, because WRFDA derives q from p, T and RH. That
temperature is written with QC -88, so it is not assimilated. The RH error
is a stated assumption (default 15%). WRFDA's ``check_max_iv`` can reject
large humidity innovations, so dry-environment columns may lose their
pseudo-obs to the gross check.

Saturation is taken over liquid water (Bolton/Tetens, the same arithmetic
as the increment writer's saturation cap). The paper does not say which
phase its ``Qsat`` used.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

KELVIN = 273.15


@dataclass(frozen=True)
class FierroConfig:
    """The nudging function's constants and gates (defaults: Fierro et al. 2012)."""

    a: float = 0.81
    b: float = 0.2
    c: float = 0.01
    d: float = 0.25
    alpha: float = 2.2
    t_warm_k: float = KELVIN          # 0 C isotherm
    t_cold_k: float = KELVIN - 20.0   # -20 C isotherm
    rh_max: float = 0.80              # no nudging at or above this background RH (fraction)
    qg_max_gkg: float = 3.0           # no nudging at or above this graupel (g/kg)
    min_rate: float = 0.0             # columns need rate > this

    def record(self) -> dict:
        return {"method": "fierro2012-qv-nudging", "source": "Fierro et al. 2012 MWR 140:2609 (from the paper)",
                **asdict(self)}


def saturation_mixing_ratio(temperature_k, pressure_pa):
    """Saturation mixing ratio over liquid water (kg/kg); the increment writer's own formula."""
    from woof.ensemble.increments import liquid_saturation_mixing_ratio

    return liquid_saturation_mixing_ratio(np.asarray(temperature_k, dtype=np.float64),
                                          np.asarray(pressure_pa, dtype=np.float64))


def target_qv(qsat, rate, qg_gkg, cfg: FierroConfig = FierroConfig()):
    """Fierro's ``Qv = A Qsat + B Qsat tanh(C X) [1 - tanh(D Qg^alpha)]`` (kg/kg in, kg/kg out)."""
    qg = np.maximum(np.asarray(qg_gkg, dtype=np.float64), 0.0)
    return (cfg.a * qsat + cfg.b * qsat * np.tanh(cfg.c * np.asarray(rate, dtype=np.float64))
            * (1.0 - np.tanh(cfg.d * qg ** cfg.alpha)))


@dataclass
class ColumnState:
    """The fields the lightning and cloud operators read, mass grid ``(nz, ny, nx)``."""

    temperature: np.ndarray   # K
    pressure: np.ndarray      # Pa
    height: np.ndarray        # m above sea level, mass levels
    qv: np.ndarray            # kg/kg
    hydrometeors: dict        # WRF name -> kg/kg (QCLOUD, QICE, QSNOW, QGRAUP, QRAIN, ...)
    theta: np.ndarray         # K (dry)
    terrain: np.ndarray       # m (ny, nx)
    skin_temperature: np.ndarray | None
    lat: np.ndarray
    lon: np.ndarray
    time: np.datetime64
    source: str = ""
    dx_m: float = 0.0
    dy_m: float = 0.0

    @property
    def qg(self):
        return self.hydrometeors.get("QGRAUP", np.zeros_like(self.qv))


def read_wrf_state(path, time_index: int = 0) -> ColumnState:
    """Read a wrfout/wrfinput frame (WRF names) into a :class:`ColumnState`."""
    import netCDF4
    from woof.core import constants as c

    def get(ds, name):
        v = ds.variables[name]
        return np.asarray(v[time_index] if v.dimensions and v.dimensions[0] == "Time" else v[:], dtype=np.float64)

    with netCDF4.Dataset(path) as ds:
        theta = get(ds, "T") + c.T0
        p = get(ds, "P") + get(ds, "PB")
        ph = get(ds, "PH") + get(ds, "PHB")
        z = 0.5 * (ph[1:] + ph[:-1]) / c.G
        qv = get(ds, "QVAPOR")
        hyd = {n: get(ds, n) for n in ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QHAIL")
               if n in ds.variables}
        times = ds.variables["Times"][time_index].tobytes().decode().strip().replace("_", "T")
        tsk = get(ds, "TSK") if "TSK" in ds.variables else None
        state = ColumnState(theta * (p / c.P0) ** c.RCP, p, z, qv, hyd, theta, get(ds, "HGT"), tsk,
                            get(ds, "XLAT"), get(ds, "XLONG"), np.datetime64(times, "s"), str(path),
                            float(getattr(ds, "DX", 0.0)), float(getattr(ds, "DY", 0.0)))
    return state


def qv_increment(state: ColumnState, rate: np.ndarray, cfg: FierroConfig = FierroConfig()):
    """Water-vapour increment (kg/kg, ``(nz, ny, nx)``) and a receipt, at constant temperature."""
    rate = np.asarray(rate, dtype=np.float64)
    if rate.shape != state.qv.shape[1:]:
        raise ValueError(f"lightning rate {rate.shape} does not match the grid {state.qv.shape[1:]}")
    qs = saturation_mixing_ratio(state.temperature, state.pressure)
    qg_gkg = state.qg * 1000.0
    target = target_qv(qs, rate[None], qg_gkg, cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        rh = np.where(qs > 0, state.qv / qs, 1.0)
    gate = ((rate[None] > cfg.min_rate) & (rate[None] > 0)
            & (state.temperature <= cfg.t_warm_k) & (state.temperature >= cfg.t_cold_k)
            & (rh < cfg.rh_max) & (qg_gkg < cfg.qg_max_gkg) & (target > state.qv))
    dqv = np.where(gate, target - state.qv, 0.0)
    lit = rate > max(cfg.min_rate, 0.0)
    receipt = {
        "config": cfg.record(),
        "lit_columns": int(lit.sum()),
        "nudged_columns": int(gate.any(axis=0).sum()),
        "nudged_points": int(gate.sum()),
        "max_increment_gkg": float(dqv.max(initial=0.0) * 1000.0),
        "added_vapour_kg_per_kg_sum": float(dqv.sum()),
        "rejected": {
            "background_rh_at_or_above_max": int((lit[None] & (rh >= cfg.rh_max)
                                                  & (state.temperature <= cfg.t_warm_k)
                                                  & (state.temperature >= cfg.t_cold_k)).sum()),
            "graupel_at_or_above_max": int((lit[None] & (qg_gkg >= cfg.qg_max_gkg)).sum()),
        },
        "valid_time": str(state.time) + "Z",
        "background": state.source,
    }
    return dqv, receipt


def theta_m_increment(state: ColumnState, dqv: np.ndarray) -> np.ndarray:
    """Moist-theta increment that keeps temperature fixed when the model carries theta_m (use_theta_m = 1)."""
    from woof.core import constants as c

    return state.theta * (c.RV / c.RD) * dqv


# --------------------------------------------------------------------------- pseudo observations
@dataclass(frozen=True)
class PseudoObsConfig:
    rh_error_pct: float = 15.0
    thin_cells: int = 3           # at most one profile per thin x thin block, at the block's most lit cell
    max_levels: int = 12          # levels per profile, evenly picked through the mixed-phase layer
    t_qc: int = -88               # the background temperature is carried, never assimilated


def pseudo_rh_reports(state: ColumnState, rate: np.ndarray, cfg: FierroConfig = FierroConfig(),
                      pcfg: PseudoObsConfig = PseudoObsConfig(), *, time=None):
    """FM-35 reports of the Fierro target RH at lit columns (woof.obs.wis2.Report objects).

    Only levels the nudging gate admits are reported, so the pseudo-obs and
    the nudging agree on where lightning says the air should be moist.
    """
    from woof.obs.wis2 import Report

    dqv, _ = qv_increment(state, rate, cfg)
    qs = saturation_mixing_ratio(state.temperature, state.pressure)
    ny, nx = rate.shape
    when = np.datetime64(time if time is not None else state.time, "s")
    reports = []
    t = max(int(pcfg.thin_cells), 1)
    for j0 in range(0, ny, t):
        for i0 in range(0, nx, t):
            block = rate[j0:j0 + t, i0:i0 + t]
            if not (block > 0).any():
                continue
            bj, bi = np.unravel_index(np.argmax(block), block.shape)
            j, i = j0 + bj, i0 + bi
            levels = np.nonzero(dqv[:, j, i] > 0)[0]
            if levels.size == 0:
                continue
            if levels.size > pcfg.max_levels:
                levels = levels[np.round(np.linspace(0, levels.size - 1, pcfg.max_levels)).astype(int)]
            q = state.qv[levels, j, i] + dqv[levels, j, i]
            rh = np.minimum(100.0 * q / qs[levels, j, i], 100.0)
            n = levels.size
            nan = np.full(n, np.nan)
            reports.append(Report(
                family="lightning", fm=35, station=f"LTG{j:04d}{i:04d}", name="lightning pseudo-RH",
                lat=float(state.lat[j, i]), lon=float(state.lon[j, i]), elev=float(state.terrain[j, i]),
                time=when, received=when, p=state.pressure[levels, j, i].copy(),
                z=state.height[levels, j, i].copy(), t=state.temperature[levels, j, i].copy(),
                td=nan.copy(), rh=rh, spd=nan.copy(), wdir=nan.copy(), surface=False,
                extras={"pseudo": "lightning", "rate": float(rate[j, i])}))
    return reports


def _pseudo_lines(rep, table, pcfg: PseudoObsConfig) -> list[str]:
    from woof.obs import wis2

    lon = ((rep.lon + 180.0) % 360.0) - 180.0
    date = str(np.datetime64(rep.time, "s")).replace("T", "_")
    order = np.argsort(-rep.p, kind="stable")
    info = (f"{wis2.FM_PLATFORM[35]:<12} {date:<19} {rep.name[:40]:<40} {len(order):6d}"
            + "".join(wis2._f(x, 12, 3) + " " * 11 for x in (rep.lat, lon, rep.elev)) + " " * 6
            + f"{rep.station[:40]:<40}")
    srfc = (wis2._triple(None, wis2.SLP_ERROR_PA) + wis2._f(wis2.MISSING, 12, 3)
            + f"{wis2.MISSING_QC:4d}" + wis2._f(wis2.PW_ERROR_CM, 7, 3))
    lines = [info, srfc]
    for k in order:
        err = table.errors(35, rep.p[k], rep.z[k])
        t_flagged = wis2._f(rep.t[k], 12, 3) + f"{pcfg.t_qc:4d}" + wis2._f(err["t"], 7, 2)
        lines.append(wis2._triple(rep.p[k], err["p"]) + wis2._triple(None, err["speed"])
                     + wis2._triple(None, err["direction"]) + " " * 11
                     + wis2._triple(rep.z[k], err["height"]) + t_flagged
                     + wis2._triple(None, err["td"]) + " " * 11
                     + wis2._triple(rep.rh[k], pcfg.rh_error_pct))
    return lines


def write_obs_gts(reports, pseudo, path, table, *, domain: dict | None = None,
                  pcfg: PseudoObsConfig = PseudoObsConfig()) -> Counter:
    """One ``ob.ascii``: conventional reports (as :func:`woof.obs.wis2.write_obs_gts`) plus lightning pseudo-RH."""
    from woof.obs import wis2

    kept = [r for r in reports if r.fm in wis2.FM_PLATFORM and len(r.p)
            and not (r.fm == 88 and r.extras.get("polar") and r.extras.get("imager") not in ("AVHRR", "MODIS"))]
    pseudo = list(pseudo)
    counts = Counter(r.fm for r in kept) + Counter(35 for _ in pseudo)
    entries = [(r.time, r.fm, r.station, wis2.obs_gts_report(r, table)) for r in kept]
    entries += [(r.time, 35, r.station, _pseudo_lines(r, table, pcfg)) for r in pseudo]
    body = [line for *_, lines in sorted(entries, key=lambda e: e[:3]) for line in lines]
    Path(path).write_text("\n".join(wis2.obs_gts_header(counts, domain) + body) + "\n", encoding="latin-1")
    return counts
