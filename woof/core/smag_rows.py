"""How much memory the Smagorinsky step holds beyond the fields.

Two choices, each word for word the same either way:

* the mass-point scalar rows one multi launch takes,
  :data:`SMAG_MULTI_ROWS` of them; every row past the
  first holds one H1/H2 face pair (``smag_fx_n`` / ``smag_fy_n``), so fewer
  rows hold less and take more launches (tests/test_smag_multi.py);
* the u/v stress coefficients stored once a step (``smag_cm`` /
  ``smag_c12``); without them ``wrf_smag_hd_u`` / ``_v`` recompute each one
  where it is read (tests/test_smag2d_uv_faces.py).

A forecast that fits its card keeps both.  One that does not goes down the
ladder of :func:`rungs`: fewer rows first, the stored coefficients last.
Preflight prices the arrays and the dycore allocates them from the same two
readings, so the price is what the run holds.  The resident admission
chooses the rung (:func:`woof.core.preflight.fit_resident_smag_rung`) and
pins it for the process before the build.  ``WOOF_SMAG_MULTI`` and
``WOOF_SMAG_UV_FACES``, set by the user, win over the ladder.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

#: Scalar rows per multi-row Smagorinsky launch: diff6_x/y plus
#: SMAG_MULTI_ROWS - 1 preflight-registered face pairs (smag_fx_n/smag_fy_n)
#: hold a chunk's H1/H2 fluxes.  Bounded by kernels/smag2d.cu
#: SMAG_MULTI_MAX_ROWS.  A forecast that does not fit its card at this
#: count runs at fewer.  Held here, not in the dycore, so preparation-only
#: installs, which carry no executor, can read it.
SMAG_MULTI_ROWS = 4

_PINNED: tuple[int, bool] | None = None
_PRICING: ContextVar[tuple[int, bool] | None] = ContextVar(
    "smag_rung_pricing", default=None)


def _checked(rung):
    rows, stored = rung
    if not 1 <= rows <= SMAG_MULTI_ROWS:
        raise ValueError(f"Smagorinsky rows per launch must be 1.."
                         f"{SMAG_MULTI_ROWS}, not {rows}")
    return int(rows), bool(stored)


def smag_rung() -> tuple[int, bool]:
    """``(rows, stored)`` in force: the one being priced, else the pinned
    one, else the full count with the coefficients stored."""
    priced = _PRICING.get()
    if priced is not None:
        return priced
    if _PINNED is not None:
        return _PINNED
    return SMAG_MULTI_ROWS, True


def smag_multi_rows() -> int:
    """Scalar rows per multi launch."""
    return smag_rung()[0]


def smag_uv_faces_stored() -> bool:
    """False on the last rung, unless ``WOOF_SMAG_UV_FACES`` says otherwise
    (:func:`woof.core.dycore._smag_uv_faces_enabled`)."""
    return smag_rung()[1]


def rungs() -> list[tuple[int, bool]]:
    """The ladder from the rung in force down: one row fewer at a time, then
    one row without the stored coefficients.  The last step is left out when
    the user set ``WOOF_SMAG_UV_FACES``."""
    rows, stored = smag_rung()
    ladder = [(n, stored) for n in range(rows, 0, -1)]
    if stored and "WOOF_SMAG_UV_FACES" not in os.environ:
        ladder.append((1, False))
    return ladder


def pin_smag_rung(rung: tuple[int, bool] | None) -> None:
    """Fix this process's rung; ``None`` restores the full one."""
    global _PINNED
    _PINNED = None if rung is None else _checked(rung)


@contextmanager
def smag_rung_pricing(rows: int, stored: bool = True):
    """Price at a rung without changing what a run allocates."""
    token = _PRICING.set(_checked((rows, stored)))
    try:
        yield
    finally:
        _PRICING.reset(token)


def rung_text(rung: tuple[int, bool]) -> str:
    """The rung as a run's log and reports name it."""
    rows, stored = rung
    text = (f"{rows} Smagorinsky scalar rows per launch of "
            f"{SMAG_MULTI_ROWS}")
    if not stored:
        text += ", u/v stress coefficients not stored"
    return text


def report_entry() -> dict:
    """``{"smag_narrowing": ...}`` for a run report while a lower rung is
    pinned, else nothing."""
    if _PINNED is None:
        return {}
    rows, stored = _PINNED
    return {"smag_narrowing": {"rows_per_launch": rows,
                               "uv_faces_stored": stored,
                               "text": rung_text(_PINNED)}}
