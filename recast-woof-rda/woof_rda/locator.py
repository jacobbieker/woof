"""The 4dvar engine's observation locator and gross-check limits as recipe keys (fork; "RDA anywhere" item A2).

Upstream WOOF-RDA 1.2.4 finds an observation's mesh cell with a planar tree on (lat, lon * cos(mean lat)) and
gates it in degrees (0.08 surface, 0.10 upper air).  That tree does not wrap at the 180th meridian and degenerates
towards the poles, so the regional engine refuses such areas (:meth:`woof_rda.area.Area.regional_refusal`).

``observations.locator: spherical`` swaps it for a tree on the cells' unit vectors that answers in degrees of
great-circle arc (:class:`woof_rda.engines.fast.multi_radar_obs_gpu.SphericalDegTree`), so the same gates hold at
any longitude and latitude.  Without the key (every recipe before the any-area spherical recipe) the locator is
upstream's, word for word.

``observations.qc_limits`` sets the gross checks a polar or tropical area needs (upstream's surface check drops
every 2 m temperature below 230 K, so a polar winter).  Each limit defaults to upstream's constant.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from .errors import RefusedInputError

LOCATORS = ("planar", "spherical")

#: Upstream 1.2.4's gross-check limits: surface 2 m temperature (K) and 10 m wind (|u|, |v| m/s); sounding and
#: aircraft temperature (K) and wind (|u| m/s).
QC_DEFAULTS: Dict[str, Any] = {
    "surface_t_k": (230.0, 325.0),
    "surface_wind_ms": 40.0,
    "raob_t_k": (180.0, 330.0),
    "acars_t_k": (190.0, 330.0),
    "upper_wind_ms": 90.0,
}


def locator(o_cfg: Mapping[str, Any]) -> str:
    value = str((o_cfg or {}).get("locator", "planar"))
    if value not in LOCATORS:
        raise RefusedInputError(f"INVALID observations.locator {value!r}: expected one of {list(LOCATORS)}")
    return value


def _range(key: str, value: Any) -> Tuple[float, float]:
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise RefusedInputError(f"INVALID observations.qc_limits.{key} {value!r}: expected [low, high]") from exc
    if not 100.0 < lo < hi < 400.0:
        raise RefusedInputError(f"INVALID observations.qc_limits.{key} {value!r}: expected 100 < low < high < 400 K")
    return lo, hi


def qc_limits(o_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """The run's gross-check limits: :data:`QC_DEFAULTS` overridden by ``observations.qc_limits``."""
    spec = (o_cfg or {}).get("qc_limits") or {}
    if not isinstance(spec, Mapping):
        raise RefusedInputError(f"INVALID observations.qc_limits {spec!r}: expected a mapping")
    bad = sorted(set(spec) - set(QC_DEFAULTS))
    if bad:
        raise RefusedInputError(f"INVALID observations.qc_limits keys {bad}: expected some of {sorted(QC_DEFAULTS)}")
    out = dict(QC_DEFAULTS)
    for key, value in spec.items():
        if key.endswith("_t_k"):
            out[key] = _range(key, value)
        else:
            try:
                out[key] = float(value)
            except (TypeError, ValueError) as exc:
                raise RefusedInputError(f"INVALID observations.qc_limits.{key} {value!r}: expected m/s") from exc
            if not 0.0 < out[key] <= 200.0:
                raise RefusedInputError(f"INVALID observations.qc_limits.{key} {value!r}: expected (0, 200] m/s")
    return out
