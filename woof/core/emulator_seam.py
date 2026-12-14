"""The opt-in scheme-substitution seam (``--nn`` with ``mode = "substitute"``).

A scheme's call site asks :func:`get` for a stand-in under the seam's
name.  The default is an empty table: every call site then runs its scheme
exactly as before, and this module imports nothing.  Only
:mod:`woof.nn.substitute` installs a stand-in, and only on a launch whose
``--nn`` file asks for one (refused in exact mode and under
``GPUWM_WRF_EXACT=1``).  A stand-in REPLACES the scheme's call (the scheme
does not run), which is where the time saved comes from; it may still call
the scheme itself when its fallback policy needs it, through the ``real``
callable the call site hands over.

Seat names, one per call site:

``wrf.radiation``    :meth:`woof.core.physics.PhysicsDriver._run_radiation`,
                     the WRF route's one LW+SW radiation call.
``hex.radiation_sw`` :func:`woof.hex.mpasphys.rrtmg_sw_v842.shortwave_slot`,
                     the MPAS suite's RRTMG shortwave engine call.
``hex.radiation_lw`` :func:`woof.hex.mpasphys.rrtmg_lw_v842.radiation_lw_slot`,
                     the MPAS suite's RRTMG longwave engine call.
"""

from __future__ import annotations

from typing import Any, Callable

SEATS = ("wrf.radiation", "hex.radiation_sw", "hex.radiation_lw")

_ACTIVE: dict[str, Callable[..., Any]] = {}


def get(seat: str) -> Callable[..., Any] | None:
    """The stand-in installed at ``seat``, or None (the default)."""
    return _ACTIVE.get(seat)


def install(seat: str, stand_in: Callable[..., Any]) -> None:
    if seat not in SEATS:
        raise ValueError(f"unknown substitution seat {seat!r}; known: {SEATS}")
    if seat in _ACTIVE and _ACTIVE[seat] is not stand_in:
        raise RuntimeError(f"substitution seat {seat!r} already holds a stand-in; one forecast per process")
    _ACTIVE[seat] = stand_in


def remove(seat: str) -> None:
    _ACTIVE.pop(seat, None)


def installed() -> tuple[str, ...]:
    return tuple(sorted(_ACTIVE))
