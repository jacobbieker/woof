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
