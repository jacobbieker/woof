"""The model levels of the 4dvar engine's column operators (fork; reconciliation plan item R3).

Upstream WOOF-RDA 1.2.4 fixes two column operators to level indices of its 59-level hrrrv5 mesh:

* the clear-sky water-vapour proxy averages levels 30-37 (6.2 um), 22-29 (6.9 um) and 15-21 (7.3 um);
* the lightning (flash extent density) term pulls graupel and updraft over levels 16-29.

On the CONUS case (README, 2025-03-15 18Z) those levels lie, by domain median, in the pressure layers of
:data:`WV_LAYERS_HPA` and :data:`GLM_LAYER_HPA` (layer edges halfway between neighbouring levels).  Elsewhere (a
high plateau, another vertical grid) the same indices sit at other pressures, so a recipe may ask for the layers by
pressure instead: ``observations.column_levels: pressure`` picks the levels whose domain-median pressure lies in each
layer.  Without the key (upstream's recipes) the indices are upstream's, word for word.

On a high plateau (Tibet, the Andes, the Greenland and Antarctic ice sheets) the lower layers lie under the ground
and ``pressure`` refuses.  ``observations.column_levels: pressure_agl`` ("RDA anywhere" item A8) puts the same
layers relative to the ground instead: each level's pressure is taken as the domain median of its ratio to the
lowest level's pressure, times :data:`AGL_REFERENCE_HPA`, the lowest level's median pressure on the CONUS case the
layers came from.  On that case it gives upstream's indices, as ``pressure`` does; over terrain at sea level the
layers sit about 3 % higher in pressure than ``pressure`` puts them (the same depth above the ground as on the
CONUS case); on a plateau they follow the ground up.  The lowest level, not ``surface_pressure``, is the reference
so the levels do not depend on which file (init or history) carries which field.

Outside the Americas the two terms read Meteosat Third Generation instead of GOES (plan item R5,
:mod:`woof_rda.obs.mtg`): ``observations.mtg_li_lightning`` and ``observations.mtg_fci_clear_wv``, each refused
alongside its GOES key.  FCI has two water-vapour channels (6.3 and 7.3 um) where ABI has three, so the proxy runs on
two layers; ``observations.fci_wv_proxy`` may set their ``a`` and layers (``woof rda build-mtg fit-wv`` fits both).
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

#: ``pressure_agl``: the CONUS case's domain-median pressure of the lowest model level (hPa), the reference the
#: level-to-ground pressure ratios are scaled to (recast-woof-rda/tests/test_backgrounds.py CONUS_MEDIAN_HPA[0]).
AGL_REFERENCE_HPA = 979.7

MODES = ("indices", "pressure", "pressure_agl")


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


def _pressure_pa(nc_path: Path, what: str) -> np.ndarray:
    """The (nCells, nVertLevels) pressure of an MPAS init or history file (Pa)."""
    import netCDF4 as nc

    with nc.Dataset(str(nc_path), "r") as ds:
        if "pressure" in ds.variables:
            return np.asarray(ds["pressure"][0], np.float64)
        if "pressure_base" in ds.variables and "pressure_p" in ds.variables:
            return np.asarray(ds["pressure_base"][0], np.float64) + np.asarray(ds["pressure_p"][0], np.float64)
    raise RefusedInputError(f"column_levels: {what} needs pressure, or pressure_base and pressure_p, in {nc_path}")


def median_pressure_hpa(nc_path: Path) -> np.ndarray:
    """The domain-median pressure of each level of an MPAS init or history file (hPa)."""
    return np.median(_pressure_pa(nc_path, "pressure"), axis=0) / 100.0


def median_pressure_agl_hpa(nc_path: Path) -> np.ndarray:
    """``pressure_agl``'s pressure of each level (hPa): the domain median of its ratio to the lowest level's
    pressure, times :data:`AGL_REFERENCE_HPA`."""
    p = _pressure_pa(nc_path, "pressure_agl")
    if not np.all(p[:, 0] > 0.0):
        raise RefusedInputError(f"column_levels: pressure_agl needs a positive lowest-level pressure in {nc_path}")
    return np.median(p / p[:, :1], axis=0) * AGL_REFERENCE_HPA


def column_pressure_hpa(nc_path: Path, level_mode: str) -> np.ndarray:
    """The column the layers are picked on: the median pressure (``pressure``, and ``indices`` where a recipe names
    hPa layers of its own) or the ground-relative one (``pressure_agl``)."""
    return median_pressure_agl_hpa(nc_path) if level_mode == "pressure_agl" else median_pressure_hpa(nc_path)


def column_levels(o_cfg: Mapping[str, Any], bg_nc: Path) -> Dict[str, Any]:
    """The WV proxy's and the lightning term's level ranges for this run, and how they were chosen."""
    if mode(o_cfg) == "indices":
        return {"mode": "indices", "wv": UPSTREAM_WV_LEVELS, "glm": UPSTREAM_GLM_LEVELS}
    level_mode = mode(o_cfg)
    p = column_pressure_hpa(bg_nc, level_mode)
    wv = tuple(layer_levels(p, bot, top) for bot, top in WV_LAYERS_HPA)
    glm = layer_levels(p, *GLM_LAYER_HPA)
    return {"mode": level_mode, "wv": wv, "glm": glm}


#: The FCI proxy's defaults: ABI's 6.2 and 7.3 um coefficients and layers (FCI 6.3 and 7.3 um sit close to them).
FCI_WV_A: Tuple[float, float] = (9.0, 11.5)
FCI_WV_LAYERS_HPA: Tuple[Tuple[float, float], Tuple[float, float]] = (WV_LAYERS_HPA[0], WV_LAYERS_HPA[2])


def satellite_terms(o_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Which instrument feeds the water-vapour and lightning terms: ``goes_abi`` / ``mtg_fci`` and ``goes_glm`` /
    ``mtg_li`` (``None`` when off).  GOES keys default on (upstream's recipes), MTG keys off; both on is refused."""
    o = o_cfg or {}
    out: Dict[str, Any] = {}
    for term, goes_key, goes_name, mtg_key, mtg_name in (
            ("wv", "goes_abi_clear_wv", "goes_abi", "mtg_fci_clear_wv", "mtg_fci"),
            ("lightning", "goes_glm_lightning", "goes_glm", "mtg_li_lightning", "mtg_li")):
        goes, mtg = bool(o.get(goes_key, True)), bool(o.get(mtg_key, False))
        if goes and mtg:
            raise RefusedInputError(f"observations.{mtg_key} needs observations.{goes_key}: false (one instrument "
                                    f"per term)")
        out[term] = mtg_name if mtg else (goes_name if goes else None)
    return out


def fci_proxy(o_cfg: Mapping[str, Any], levels: Mapping[str, Any], bg_nc: Path) -> Dict[str, Any]:
    """The FCI proxy's ``a`` and [k0, k1) for WV 6.3 and 7.3 um.  Without ``fci_wv_proxy.layers_hpa`` the layers
    are the run's 6.2 and 7.3 um ABI layers (``levels``); with it, they are picked by pressure on ``bg_nc``."""
    spec = dict((o_cfg or {}).get("fci_wv_proxy") or {})
    a = tuple(float(x) for x in spec.get("a", FCI_WV_A))
    if len(a) != 2 or not all(0.0 < x < 40.0 for x in a):
        raise RefusedInputError(f"INVALID observations.fci_wv_proxy.a {spec.get('a')!r}: two values in (0, 40)")
    layers = spec.get("layers_hpa")
    if layers is None:
        ks = (tuple(levels["wv"][0]), tuple(levels["wv"][2]))
        hpa = [list(x) for x in FCI_WV_LAYERS_HPA] if levels["mode"] != "indices" else None
    else:
        if len(layers) != 2 or any(len(x) != 2 or not float(x[0]) > float(x[1]) for x in layers):
            raise RefusedInputError(f"INVALID observations.fci_wv_proxy.layers_hpa {layers!r}: two [bottom, top] "
                                    "pairs with bottom > top")
        # pressure_agl reads the recipe's layers in its own (ground-relative) frame, the other modes in pressure
        p = column_pressure_hpa(bg_nc, levels["mode"])
        ks = tuple(layer_levels(p, float(b), float(t)) for b, t in layers)
        hpa = [[float(b), float(t)] for b, t in layers]
    return {"a": list(a), "k_ranges": [list(k) for k in ks], "layers_hpa": hpa}


def as_receipt(levels: Mapping[str, Any]) -> Dict[str, Any]:
    out = {"mode": levels["mode"], "wv": [list(r) for r in levels["wv"]], "glm": list(levels["glm"]),
           "wv_layers_hpa": [list(x) for x in WV_LAYERS_HPA], "glm_layer_hpa": list(GLM_LAYER_HPA)}
    if levels["mode"] == "pressure_agl":
        out["agl_reference_hpa"] = AGL_REFERENCE_HPA
    return out
