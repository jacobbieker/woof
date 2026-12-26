"""Opt-in use of the quality flags of ``bkr/obs/wis2.icechunk`` (``WOOF_WIS2_QC=1``; off by default).

A value is dropped (made missing) when its own ``<name>_quality`` says ``outside_physical_range``,
``outside_plausible_range`` or ``vertically_inconsistent``.  The row ``quality_flag`` is never used
(``provider_flagged`` alone covers a quarter of the aircraft reports on some days), and
``internally_inconsistent`` is left to each reader's own checks, so calms are kept.  The store itself
never alters a value.
"""
from __future__ import annotations

import os
import sys

import numpy as np

ENV = "WOOF_WIS2_QC"
#: flag_masks of the per-variable quality columns: 1 outside_physical_range,
#: 2 outside_plausible_range, 8 vertically_inconsistent (4 is internally_inconsistent).
BAD_BITS = 1 | 2 | 8


def enabled() -> bool:
    text = os.environ.get(ENV, "").strip().lower()
    if text in ("", "0", "off"):
        return False
    if text in ("1", "on"):
        return True
    raise ValueError(f"{ENV}={text!r}: use 1 (drop values the store flags) or 0")


def quality_names(names) -> tuple:
    """The quality columns to read beside ``names`` (none when the option is off)."""
    return tuple(f"{n}_quality" for n in names) if enabled() else ()


def log(what: str, dropped: int, total: int) -> None:
    print(f"[wis2 qc] {what}: dropped {dropped} of {total}", file=sys.stderr, flush=True)


def apply(cols: dict, names, reader: str) -> dict:
    """``cols`` with the flagged values of ``names`` made NaN (in place; nothing when the option is off)."""
    if not enabled():
        return cols
    for name in names:
        values = np.asarray(cols[name], np.float64)
        flags = np.nan_to_num(np.asarray(cols.pop(f"{name}_quality"), np.float64)).astype(np.int64)
        bad = np.isfinite(values) & ((flags & BAD_BITS) != 0)
        log(f"{reader} {name}", int(bad.sum()), int(np.isfinite(values).sum()))
        cols[name] = np.where(bad, np.nan, values)
    return cols
