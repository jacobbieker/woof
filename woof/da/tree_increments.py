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


def _add(out: dict, key: str, value, name: str) -> None:
    value = np.asarray(value, dtype=np.float64)
    if key in out:
        if out[key].shape != value.shape:
            raise ValueError(f"increment {name!r} has shape {value.shape}, expected {out[key].shape}")
        out[key] = out[key] + value
    else:
        out[key] = value


def to_state_names(increments: Mapping[str, np.ndarray]) -> dict:
    """Engine-named increments; empty when every field is zero (a whole-domain no-op).

    Zero fields are kept when any field is non-zero, so the writer still
    validates them and an explicit zero moment (e.g. ``ni`` beside ``qi``)
    satisfies its moment contract.
    """
    out: dict = {}
    for name, value in increments.items():
        _add(out, WRF_TO_STATE.get(name, name), value, name)
    return out if any(np.any(v) for v in out.values()) else {}


def merge(*parts: Mapping[str, np.ndarray]) -> dict:
    """Sum several increment dicts (WRF names) field by field."""
    out: dict = {}
    for part in parts:
        for name, value in part.items():
            _add(out, name, value, name)
    return out


def read_increment_nc(path, fields=None) -> dict:
    """A bundle's ``increment.nc`` fields (first record).

    ``fields=None`` reads every field this module maps (``U V W T PH MU`` and
    the moisture species) that the file holds, so geopotential and dry mass
    move with temperature.  An explicit ``fields`` list is a filter, and a
    name the file lacks is a refusal rather than a silent no-op.
    """
    import netCDF4

    out = {}
    with netCDF4.Dataset(path) as ds:
        if fields is None:
            names = [n for n in WRF_TO_STATE if n in ds.variables]
        else:
            missing = [n for n in fields if n not in ds.variables]
            if missing:
                raise KeyError(f"{path}: no increment field(s) {missing}")
            names = list(fields)
        for name in names:
            v = ds.variables[name]
            out[name] = np.asarray(v[0] if v.dimensions and v.dimensions[0] == "Time" else v[:],
                                   dtype=np.float64)
    return out


#: Engine fields that are mixing ratios: an analysis never takes them below zero.
MIXING_RATIOS = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")


def floor_mixing_ratios(src, inc: dict) -> dict:
    """``inc`` with each mixing-ratio increment held to ``>= -background``.

    WRFDA clips analysed moisture at zero; without that a drying increment
    larger than the background leaves ``q < 0``, which the engine's health
    gate refuses at the restore.  The receipt counts what was clipped.
    """
    names = [n for n in MIXING_RATIOS if n in inc]
    if not names:
        return {}
    clipped = {}
    with np.load(src, allow_pickle=False) as data:
        for name in names:
            key = f"state/{name}"
            if key not in data.files:
                continue
            bg = np.asarray(data[key], dtype=np.float64)
            value = np.asarray(inc[name], dtype=np.float64)
            if value.shape != bg.shape:
                continue   # the writer refuses the shape mismatch by name
            low = np.isfinite(value) & (value < -bg)   # non-finite stays for the writer to refuse
            if low.any():
                clipped[name] = int(low.sum())
                inc[name] = np.where(low, -bg, value)
    return clipped


def apply_to_tree(checkpoint, increments_by_grid: Mapping[int, Mapping[str, np.ndarray]], out_dir, *,
                  mp_physics: int | None = None, moment_repair: bool = True,
                  moment_policy: str = "full-moment") -> dict:
    """Write the analysed checkpoint set under ``out_dir`` and return its root path and receipts.

    ``checkpoint`` is any member of the set. A domain with no increments is
    copied unchanged, so the set stays whole.  Mixing ratios are floored at
    zero (:func:`floor_mixing_ratios`), as WRFDA does.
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
            clipped = floor_mixing_ratios(src, inc)
            r = apply_increments_to_checkpoint(src, inc, dst, publish=False, mp_physics=mp_physics,
                                               moment_policy=moment_policy, moment_repair=moment_repair)
            staged.append((gid, Path(r["staged"]), dst))
            receipts[gid] = {k: v for k, v in r.items() if k not in ("staged",)}
            receipts[gid]["floored_at_zero"] = clipped
        for gid, path, dst in staged:
            publish_staged_analysis(path, dst)
            receipts[gid]["published"] = True
    except BaseException:
        for _, path, _ in staged:
            path.unlink(missing_ok=True)
        raise
    root = out_dir / members[min(members)].name
    return {"checkpoint": str(root), "domains": receipts}
