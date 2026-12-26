"""The 4dvar engine's free-forecast physics ("RDA anywhere" item A8; user decision 2026-12-13).

Every recipe's free forecast (and spin-up leg) runs ``python -m woof.hex.cli forecast --physics-suite hrrrv5``:
TEMPO, MYNN-EDMF, RUC land, GSL drag and no convection scheme, the RRFS/HRRR 3 km configuration.  On a coarse mesh
(spacing above about 8 km, where convection is not resolved) the tropics need a cumulus scheme.  ``woof rda run
--forecast-suite NAME`` picks one of the allowlisted rows below; the default stays ``hrrrv5`` for every recipe.

A cumulus row is the hrrrv5 suite with one MPAS selector overridden, ``config_convection_scheme``, on the hex door's
RRFS route (``--physics config_convection_scheme=...``; ``woof hex physics resolve`` resolves both rows to
backend row ``mpasphys_rrfs`` with the scheme on hex-cuda).  The rest of the suite, the 59-level mesh, the RUC
soil and TEMPO species of RDA's init, the DA's inner model and the history writer are hrrrv5's, so the init, the
analysis and the history readers see the same fields as before.  MPAS's own ``convection_permitting`` (Thompson,
MYNN, Noah) and ``mesoscale_reference`` (WSM6, YSU, Noah) would carry Grell-Freitas and New Tiedtke too, but they
need a Noah-land init the hrrrv5 mesh receipt does not have.

Rows (``model.free_forecast_suite`` plus ``model.free_forecast_convection`` in the resolved recipe):

* ``hrrrv5``: no convection scheme (every recipe's default).
* ``hrrrv5-gf`` (alias ``cumulus``, the coarse-tropics default the user chose): Grell-Freitas
  (``cu_grell_freitas``, MPAS v8.4.2's GF).
* ``hrrrv5-ntiedtke``: New Tiedtke (``cu_ntiedtke``, MPAS v8.4.2's).

Automatic choice (any-area runs only, user decision 2026-12-13, "Grell-Freitas default for coarse tropics"): with no
``--forecast-suite`` and a recipe that names no suite of its own, a mesh whose cell spacing (5th percentile of ``dcEdge``) is at least
``COARSE_DX_KM`` (9 km, where convection is not resolved; a refined core vetoes it) around a domain centre within ``TROPICS_LAT_DEG`` (23.5
degrees) of the equator runs ``hrrrv5-gf``.  The receipt's ``run_selections.forecast_suite_auto`` records the
spacing, the centre and the thresholds.  Every other run keeps hrrrv5 (exact physics mode never switches), and ``--forecast-suite`` always wins.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from .errors import RefusedInputError

DEFAULT = "hrrrv5"
#: name -> (physics suite, config_convection_scheme or None)
ROWS: Dict[str, tuple] = {
    "hrrrv5": ("hrrrv5", None),
    "hrrrv5-gf": ("hrrrv5", "cu_grell_freitas"),
    "hrrrv5-ntiedtke": ("hrrrv5", "cu_ntiedtke"),
}
ALIASES: Dict[str, str] = {"cumulus": "hrrrv5-gf"}
CHOICES = tuple(ROWS) + tuple(ALIASES)
#: the convection schemes a recipe's model.free_forecast_convection may name
CONVECTION_SCHEMES = tuple(c for _s, c in ROWS.values() if c)


#: automatic coarse-tropics choice (module docstring)
COARSE_DX_KM = 9.0
TROPICS_LAT_DEG = 23.5
AUTO_ROW = "hrrrv5-gf"


def mean_cell_spacing_km(grid_nc) -> float:
    """Cell-centre spacing of an MPAS grid file (km) for the coarse test: the 5th percentile of ``dcEdge`` (so a
    refined core inside a coarse background ring counts as refined; on a quasi-uniform mesh it is within about 10%
    of the mean), else the hexagon spacing of the 5th-percentile ``areaCell``."""
    import numpy as np
    from netCDF4 import Dataset

    with Dataset(str(grid_nc)) as d:
        if "dcEdge" in d.variables:
            return float(np.percentile(np.asarray(d.variables["dcEdge"][:], np.float64), 5.0)) / 1000.0
        area = float(np.percentile(np.asarray(d.variables["areaCell"][:], np.float64), 5.0))
        return (2.0 * area / 3.0 ** 0.5) ** 0.5 / 1000.0


def auto_choice(cfg: Mapping[str, Any], area, grid_nc) -> Optional[Dict[str, Any]]:
    """The automatic coarse-tropics row for an any-area run, or None.  ``area`` is the command line's area (None
    for a CONUS run, which never switches); a recipe with its own suite or convection scheme is left alone."""
    if area is None:
        return None
    m_cfg = cfg["model"]
    if str(m_cfg.get("free_forecast_suite", DEFAULT)) != DEFAULT or m_cfg.get("free_forecast_convection") is not None:
        return None
    dx = mean_cell_spacing_km(grid_nc)
    lat = float(area.center_lat)
    if dx < COARSE_DX_KM or abs(lat) > TROPICS_LAT_DEG:
        return None
    return {"name": AUTO_ROW, "dx_km": round(dx, 3), "center_lat": lat, "min_dx_km": COARSE_DX_KM,
            "max_abs_lat": TROPICS_LAT_DEG,
            "reason": f"coarse tropical mesh (mean spacing {dx:.1f} km >= {COARSE_DX_KM:g} km, centre latitude "
                      f"{lat:g} within {TROPICS_LAT_DEG:g} deg): Grell-Freitas cumulus (user decision 2026-12-13)"}


def resolve(name: Optional[str]) -> str:
    """The row's name (an alias resolved), or a refusal naming the spelling and the allowlist."""
    if name is None:
        return DEFAULT
    key = str(name).strip()
    key = ALIASES.get(key, key)
    if key not in ROWS:
        raise RefusedInputError(f"UNSUPPORTED --forecast-suite {name!r}: expected one of {list(CHOICES)}")
    return key


def apply(cfg: Dict[str, Any], name: str) -> Dict[str, Any]:
    """``cfg`` with the row's suite and convection scheme in its ``model`` block (a copy).  A recipe whose free
    forecast runs another suite is refused, so the flag never swaps a recipe's suite silently."""
    suite, conv = ROWS[resolve(name)]
    model = dict(cfg["model"])
    own = str(model.get("free_forecast_suite", "hrrrv5"))
    if own != suite:
        raise RefusedInputError(f"--forecast-suite {name}: the recipe's free forecast runs {own!r}, and every "
                                f"allowlisted row is {suite!r} based")
    model["free_forecast_suite"] = suite
    if conv is None:
        model.pop("free_forecast_convection", None)
    else:
        model["free_forecast_convection"] = conv
    return {**cfg, "model": model}


def convection(m_cfg: Mapping[str, Any]) -> Optional[str]:
    """The recipe's ``model.free_forecast_convection`` (None: the suite's own), refused outside the allowlist."""
    conv = m_cfg.get("free_forecast_convection")
    if conv is None:
        return None
    if str(conv) not in CONVECTION_SCHEMES:
        raise RefusedInputError(f"UNSUPPORTED model.free_forecast_convection {conv!r}: expected one of "
                                f"{list(CONVECTION_SCHEMES)}")
    if str(m_cfg.get("free_forecast_suite", "hrrrv5")) != "hrrrv5":
        raise RefusedInputError("model.free_forecast_convection overrides the hrrrv5 suite only")
    return str(conv)


def physics_argv(m_cfg: Mapping[str, Any]) -> List[str]:
    """The ``--physics KEY=VALUE`` overrides of the free forecast and spin-up legs (none for plain hrrrv5)."""
    conv = convection(m_cfg)
    return [] if conv is None else [f"config_convection_scheme={conv}"]


def name_of(m_cfg: Mapping[str, Any]) -> str:
    """The allowlisted row a recipe's model block runs (for the receipt)."""
    suite, conv = str(m_cfg.get("free_forecast_suite", "hrrrv5")), convection(m_cfg)
    for name, row in ROWS.items():
        if row == (suite, conv):
            return name
    return suite


def receipt_record(m_cfg: Mapping[str, Any], source: str) -> Dict[str, Any]:
    """The cycle receipt's ``forecast_suite`` block: the row, the hex suite and overrides, and who chose it."""
    return {"name": name_of(m_cfg), "physics_suite": str(m_cfg.get("free_forecast_suite", "hrrrv5")),
            "physics": physics_argv(m_cfg), "source": source}
