"""Per-window books for ``--ocean-mode mpas-ocean`` (X1), opt-in.

Until the E3SM budget diagnostics (``seq_diag``) are on the spine, each
coupling window is held to this contract (:func:`window_books`,
:func:`check`):

- the exchange is word for word: every flux and state the atmosphere
  exported (its window means in ``a2x``/``xao``) is the column of ``x2o``
  the coupler sent, and the ocean's forcing pool holds that column after
  its import (``shortWaveHeatFlux``, ``latentHeatFlux``, ...);
- heat: the change of the ocean's heat content ``rho_sw cp_sw sum(T h A)``
  is the window's applied surface heat, ``rho_sw cp_sw sum_steps sum_cells
  (F_T + F_T,runoff + F_T,pen) A dt`` (the temperature fluxes the ocean's
  tendencies took each step: the imported heat fluxes, plus the heat the
  freshwater carries at the top layer's temperature, which MPAS-Ocean adds
  to the imported fluxes), relative to the heat content;
- volume: the change of ``sum(h A)`` is ``sum((P - E + R) A) window /
  rho_sw`` from the imported freshwater (``Faxa_rain + Faxa_snow +
  Foxx_evap + Foxx_rofl + Foxx_rofi + Fioi_meltw``), relative to the
  volume;
- salt: ``sum(S h A)`` does not change, relative to itself.

Sums are on the host with :func:`math.fsum` (exact sums of the float64
products), so what is left is the products' and the ocean's own rounding.
"""
from __future__ import annotations

import math

import numpy as np

#: the books' tolerance (relative to the content)
TOLERANCE = 1.0e-12
#: the ocean's imported freshwater, kg m-2 s-1 (x2o columns)
FRESHWATER = ("Faxa_rain", "Faxa_snow", "Foxx_evap", "Foxx_rofl", "Foxx_rofi", "Fioi_meltw")
#: x2o's non-advective heat fluxes, W m-2
HEAT = ("Foxx_swnet", "Faxa_lwdn", "Foxx_lwup", "Foxx_lat", "Foxx_sen", "Fioi_melth")
#: the ocean's forcing arrays and the x2o column each holds after the import
IMPORTED = (("shortWaveHeatFlux", "Foxx_swnet"), ("latentHeatFlux", "Foxx_lat"), ("sensibleHeatFlux", "Foxx_sen"),
            ("longWaveHeatFluxUp", "Foxx_lwup"), ("longWaveHeatFluxDown", "Faxa_lwdn"),
            ("evaporationFlux", "Foxx_evap"), ("rainFlux", "Faxa_rain"), ("windStressZonal", "Foxx_taux"),
            ("windStressMeridional", "Foxx_tauy"), ("atmosphericPressure", "Sa_pslv"))


def _host(x) -> np.ndarray:
    import cupy as cp
    return cp.asnumpy(x) if isinstance(x, cp.ndarray) else np.asarray(x)


def _geometry(ocean):
    m = ocean.pools["mesh"]
    n = int(m["nCellsSolve"])
    area = _host(m["areaCell"])[:n].astype(np.float64)
    nl = int(m["nVertLevels"])
    levels = _host(m["maxLevelCell"])[:n].astype(np.int64)
    active = np.arange(nl)[None, :] < levels[:, None]
    return n, area, active


def ocean_content(ocean) -> dict:
    """The ocean's ``sum(T h A)`` (degC m3), ``sum(h A)`` (m3) and ``sum(S h A)`` (PSU m3) on its active layers."""
    n, area, active = _geometry(ocean)
    t = ocean.pools["tracers"]
    h = _host(ocean.pools["state"]["layerThickness"])[:n].astype(np.float64)
    tr = _host(t["activeTracers"])[:n].astype(np.float64)
    it, isal = int(t["index_temperature"]) - 1, int(t["index_salinity"]) - 1
    w = np.where(active, h * area[:, None], 0.0)
    return {"heat": math.fsum((w * tr[:, :, it]).ravel()), "volume": math.fsum(w.ravel()),
            "salt": math.fsum((w * tr[:, :, isal]).ravel())}


class AppliedFluxes:
    """The temperature fluxes the ocean's tendencies took, step by step (``HybridOcean.after_step``)."""

    def __init__(self, ocean):
        self.ocean = ocean
        self.n, self.area, _ = _geometry(ocean)
        self.heat_parts: list[float] = []
        ocean.after_step = self._after_step

    def reset(self) -> None:
        self.heat_parts = []

    def _after_step(self, ocean) -> None:
        p = ocean.pools
        it = int(p["tracers"]["index_temperature"]) - 1
        tsf, n = p["tracersSurfaceFlux"], self.n
        flux = (_host(tsf["activeTracersSurfaceFlux"][:n, it]).astype(np.float64)
                + _host(tsf["activeTracersSurfaceFluxRunoff"][:n, it]).astype(np.float64))
        pen = p["forcing"].get("penetrativeTemperatureFlux")
        if pen is not None:
            flux = flux + _host(pen[:n]).astype(np.float64)
        self.heat_parts.append(math.fsum(flux * self.area) * float(ocean.clock.step))

    @property
    def heat(self) -> float:
        """The window's applied heat, degC m3."""
        return math.fsum(self.heat_parts)


def _column(vector, names, name):
    return vector[:, list(names).index(name)]


def exchange_exact(exported, x2o, lists: dict, ocean) -> dict:
    """Which exchanged fields are not word for word (empty: all are): the atmosphere's export against x2o,
    x2o against the ocean's forcing after the import."""
    import cupy as cp
    from .hex_atmosphere import X2O_FROM_EXPORT
    bad = {}
    a2x, xao = exported.a2x, exported.xao
    for xname, ename in X2O_FROM_EXPORT.items():
        src = xao if ename in lists["xao"] else a2x
        names = lists["xao"] if ename in lists["xao"] else lists["a2x"]
        if ename == "Faxa_swnet":
            ename = "Faxa_swvdr"   # the merge reads the visible direct band (the ocean's albedos 0)
        got = _column(x2o, lists["x2o"], xname)
        want = _column(src, names, ename)
        if not bool(cp.all(got == want)):
            bad[f"x2o:{xname}"] = int(cp.sum(got != want))
    rain = _column(a2x, lists["a2x"], "Faxa_rainc") + _column(a2x, lists["a2x"], "Faxa_rainl")
    got = _column(x2o, lists["x2o"], "Faxa_rain")
    if not bool(cp.all(got == rain)):
        bad["x2o:Faxa_rain"] = int(cp.sum(got != rain))
    f = ocean.pools["forcing"]
    n = int(ocean.n_cells_solve)
    for array, xname in IMPORTED:
        if f.get(array) is None:
            continue
        got = f[array][:n]
        want = _column(x2o, lists["x2o"], xname)
        if xname == "Foxx_swnet":
            want = cp.maximum(want, 0.0)
        if not bool(cp.all(got == want)):
            bad[f"forcing:{array}"] = int(cp.sum(got != want))
    return bad


def window_books(*, exported, x2o, lists: dict, ocean, before: dict, after: dict, applied: AppliedFluxes,
                 window_s: float) -> dict:
    """One window's books (plain numbers, JSON-ready)."""
    n, area, _ = _geometry(ocean)
    x = _host(x2o).astype(np.float64)
    names = list(lists["x2o"])
    fw = sum((x[:, names.index(k)] for k in FRESHWATER), np.zeros(n))
    q = sum((x[:, names.index(k)] for k in HEAT), np.zeros(n))
    rho = float(ocean.configs.get("config_density0", 1026.0))
    from .hex_atmosphere import CP_SW
    imported_volume = math.fsum(fw * area) * float(window_s) / rho
    imported_heat_j = math.fsum(q * area) * float(window_s)
    d = {k: after[k] - before[k] for k in after}
    bad = exchange_exact(exported, x2o, lists, ocean)
    heat_applied = applied.heat
    return {
        "exchange_exact": not bad, "exchange_mismatches": bad,
        "heat_content_j": rho * CP_SW * before["heat"], "dheat_j": rho * CP_SW * d["heat"],
        "heat_applied_j": rho * CP_SW * heat_applied, "heat_imported_j": imported_heat_j,
        "heat_freshwater_advected_j": rho * CP_SW * heat_applied - imported_heat_j,
        "heat_rel": (d["heat"] - heat_applied) / before["heat"],
        "heat_rel_flux": (d["heat"] - heat_applied) / heat_applied if heat_applied else None,
        "volume_m3": before["volume"], "dvolume_m3": d["volume"], "volume_imported_m3": imported_volume,
        "volume_rel": (d["volume"] - imported_volume) / before["volume"],
        "salt": before["salt"], "dsalt": d["salt"], "salt_rel": d["salt"] / before["salt"],
    }


def check(book: dict, *, tolerance: float = TOLERANCE) -> None:
    """Refuse a window whose books do not close."""
    if not book["exchange_exact"]:
        raise AssertionError(f"mpas-ocean books: the exchange is not word for word: {book['exchange_mismatches']}")
    for key in ("heat_rel", "volume_rel", "salt_rel"):
        if not abs(book[key]) <= tolerance:
            raise AssertionError(f"mpas-ocean books: {key} {book[key]:.3e} exceeds {tolerance:g}")


__all__ = ["AppliedFluxes", "FRESHWATER", "HEAT", "IMPORTED", "TOLERANCE", "check", "exchange_exact",
           "ocean_content", "window_books"]
