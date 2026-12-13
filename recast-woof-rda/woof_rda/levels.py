"""The model levels of the 4dvar engine's column operators (fork; reconciliation plan item R3).

Upstream WOOF-RDA 1.2.4 fixes two column operators to level indices of its 59-level hrrrv5 mesh:

* the clear-sky water-vapour proxy averages levels 30-37 (6.2 um), 22-29 (6.9 um) and 15-21 (7.3 um);
* the lightning (flash extent density) term pulls graupel and updraft over levels 16-29.

On the CONUS case (README, 2025-03-15 18Z) those levels lie, by domain median, in the pressure layers of
:data:`WV_LAYERS_HPA` and :data:`GLM_LAYER_HPA` (layer edges halfway between neighbouring levels).  Elsewhere (a
high plateau, another vertical grid) the same indices sit at other pressures, so a recipe may ask for the layers by
pressure instead: ``observations.column_levels: pressure`` picks the levels whose domain-median pressure lies in each
layer.  Without the key (upstream's recipes) the indices are upstream's, word for word.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np

from .errors import RefusedInputError

KRange = Tuple[int, int]

#: Upstream 1.2.4's indices: the WV proxy's three bands (6.2, 6.9, 7.3 um) and the lightning layer, [k0, k1).
UPSTREAM_WV_LEVELS: Tuple[KRange, KRange, KRange] = ((30, 38), (22, 30), (15, 22))
UPSTREAM_GLM_LEVELS: KRange = (16, 30)

#: The pressure layers (bottom, top) in hPa those indices span on the CONUS case's median column.
WV_LAYERS_HPA: Tuple[Tuple[float, float], ...] = ((590.7, 346.2), (795.6, 590.7), (901.7, 795.6))
GLM_LAYER_HPA: Tuple[float, float] = (890.4, 590.7)

MODES = ("indices", "pressure")


def mode(o_cfg: Mapping[str, Any]) -> str:
    value = str((o_cfg or {}).get("column_levels", "indices"))
    if value not in MODES:
        raise RefusedInputError(f"INVALID observations.column_levels {value!r}: expected one of {list(MODES)}")
    return value


def layer_levels(p_median_hpa: Sequence[float], bottom_hpa: float, top_hpa: float) -> KRange:
    """[k0, k1) of the levels whose pressure lies in (top, bottom]; refused when none does or they are not
    contiguous (pressure must fall with k)."""
    p = np.asarray(p_median_hpa, dtype=np.float64)
    ks = np.nonzero((p <= bottom_hpa) & (p > top_hpa))[0]
    if ks.size == 0:
        raise RefusedInputError(f"no model level lies in the {bottom_hpa:.1f}-{top_hpa:.1f} hPa layer "
                                f"(column {p.max():.1f}-{p.min():.1f} hPa)")
    k0, k1 = int(ks[0]), int(ks[-1]) + 1
    if ks.size != k1 - k0:
        raise RefusedInputError(f"the {bottom_hpa:.1f}-{top_hpa:.1f} hPa layer's levels are not contiguous: {ks.tolist()}")
    return k0, k1


def median_pressure_hpa(nc_path: Path) -> np.ndarray:
    """The domain-median pressure of each level of an MPAS init or history file (hPa)."""
    import netCDF4 as nc

    with nc.Dataset(str(nc_path), "r") as ds:
        if "pressure" in ds.variables:
            p = np.asarray(ds["pressure"][0], np.float64)
        elif "pressure_base" in ds.variables and "pressure_p" in ds.variables:
            p = np.asarray(ds["pressure_base"][0], np.float64) + np.asarray(ds["pressure_p"][0], np.float64)
        else:
            from .errors import RefusedInputError

            raise RefusedInputError(f"column_levels: pressure needs pressure, or pressure_base and pressure_p, in "
                                    f"{nc_path}")
    return np.median(p, axis=0) / 100.0


def column_levels(o_cfg: Mapping[str, Any], bg_nc: Path) -> Dict[str, Any]:
    """The WV proxy's and the lightning term's level ranges for this run, and how they were chosen."""
    if mode(o_cfg) == "indices":
        return {"mode": "indices", "wv": UPSTREAM_WV_LEVELS, "glm": UPSTREAM_GLM_LEVELS}
    p = median_pressure_hpa(bg_nc)
    wv = tuple(layer_levels(p, bot, top) for bot, top in WV_LAYERS_HPA)
    glm = layer_levels(p, *GLM_LAYER_HPA)
    return {"mode": "pressure", "wv": wv, "glm": glm}


def as_receipt(levels: Mapping[str, Any]) -> Dict[str, Any]:
    return {"mode": levels["mode"], "wv": [list(r) for r in levels["wv"]], "glm": list(levels["glm"]),
            "wv_layers_hpa": [list(x) for x in WV_LAYERS_HPA], "glm_layer_hpa": list(GLM_LAYER_HPA)}
