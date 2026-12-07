"""WRF-named analysis increments onto a woof tree checkpoint set (EXPERIMENTAL).

``woof run --analysis`` refuses nested runs. Its bundle is one grid. A nested
cycle therefore corrects its state between legs by rewriting the tree
checkpoint set that the next leg restores. This module is that rewrite for
increments named as WRF names them: the fields of a 3D-Var bundle's
``increment.nc``, of :mod:`woof.da.lightning` and of
:mod:`woof.da.satellite_cloud`. The write itself is
:func:`woof.ensemble.increments.apply_increments_to_checkpoint`. That is the
same writer the LETKF cycle uses, with the same refusals, the saturation cap
and moment repair. Only the names are mapped. The layout is WRF's
``(bottom_top, south_north, west_east)``, staggered for U/V/W/PH, the same as
the engine's arrays, and a shape mismatch is a refusal.

``T`` is WRF's perturbation potential temperature. Its increment equals the
increment of the engine's ``thp`` (theta - thb) when the run does not carry
moist theta. With ``use_theta_m = 1`` the caller converts first
(:func:`woof.da.lightning.theta_m_increment`).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Mapping

import numpy as np

WRF_TO_STATE = {
    "U": "u", "V": "v", "W": "w", "T": "thp", "PH": "php", "MU": "mup",
    "QVAPOR": "qv", "QCLOUD": "qc", "QRAIN": "qr", "QICE": "qi", "QSNOW": "qs",
    "QGRAUP": "qg", "QHAIL": "qh",
}


def to_state_names(increments: Mapping[str, np.ndarray]) -> dict:
    out = {}
    for name, value in increments.items():
        key = WRF_TO_STATE.get(name, name)
        value = np.asarray(value, dtype=np.float64)
        if key in out:
            out[key] = out[key] + value
        else:
            out[key] = value
    return {k: v for k, v in out.items() if np.any(v)}


def merge(*parts: Mapping[str, np.ndarray]) -> dict:
    """Sum several increment dicts (WRF names) field by field."""
    out: dict = {}
    for part in parts:
        for name, value in part.items():
            out[name] = out[name] + value if name in out else np.asarray(value, dtype=np.float64)
    return out


def read_increment_nc(path, fields=("U", "V", "T", "QVAPOR")) -> dict:
    """The named fields of a bundle's ``increment.nc`` (first record)."""
    import netCDF4

    out = {}
    with netCDF4.Dataset(path) as ds:
        for name in fields:
            if name in ds.variables:
                v = ds.variables[name]
                out[name] = np.asarray(v[0] if v.dimensions and v.dimensions[0] == "Time" else v[:],
                                       dtype=np.float64)
    return out


def apply_to_tree(checkpoint, increments_by_grid: Mapping[int, Mapping[str, np.ndarray]], out_dir, *,
                  mp_physics: int | None = None, moment_repair: bool = True) -> dict:
    """Write the analysed checkpoint set under ``out_dir`` and return its root path and receipts.

    ``checkpoint`` is any member of the set. A domain with no increments is
    copied unchanged, so the set stays whole.
    """
    from woof.ensemble.increments import apply_increments_to_checkpoint, publish_staged_analysis
    from woof.io.restart import tree_restart_members

    members = tree_restart_members(checkpoint)
    unknown = set(int(g) for g in increments_by_grid) - set(members)
    if unknown:
        raise ValueError(f"increments for grid(s) {sorted(unknown)} that the checkpoint set does not carry")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    receipts, staged = {}, []
    try:
        for gid, src in sorted(members.items()):
            dst = out_dir / src.name
            inc = to_state_names(increments_by_grid.get(gid, {}))
            if not inc:
                shutil.copy2(src, dst)
                receipts[gid] = {"copied": str(src)}
                continue
            r = apply_increments_to_checkpoint(src, inc, dst, publish=False, mp_physics=mp_physics,
                                               moment_repair=moment_repair)
            staged.append((Path(r["staged"]), dst))
            receipts[gid] = {k: v for k, v in r.items() if k not in ("staged",)}
        for path, dst in staged:
            publish_staged_analysis(path, dst)
    except BaseException:
        for path, _ in staged:
            path.unlink(missing_ok=True)
        raise
    root = out_dir / members[min(members)].name
    return {"checkpoint": str(root), "domains": receipts}
