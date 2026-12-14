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

import weakref
from typing import Any, Callable

SEATS = ("wrf.radiation", "hex.radiation_sw", "hex.radiation_lw")

#: seat -> (stand-in, weak reference to the run object it serves, or None).
_ACTIVE: dict[str, tuple[Callable[..., Any], Any]] = {}


def _live(seat: str, owner: Any = None) -> Callable[..., Any] | None:
    entry = _ACTIVE.get(seat)
    if entry is None:
        return None
    stand_in, ref = entry
    if ref is not None:
        held = ref()
        if held is None:
            # The run it served is gone (it raised before closing its seat): never serve another run.
            _ACTIVE.pop(seat, None)
            return None
        if owner is not None and held is not owner:
            return None
    return stand_in


def get(seat: str, owner: Any = None) -> Callable[..., Any] | None:
    """The stand-in installed at ``seat``, or None (the default).

    A stand-in installed for a run object (``install(..., owner=)``) serves
    only while that object lives, and, when the call site names its own run
    object (``owner``), only that object: a run that raised before closing
    its seat cannot leak its stand-in into the next forecast in the process.
    """
    return _live(seat, owner) if _ACTIVE else None


def install(seat: str, stand_in: Callable[..., Any], owner: Any = None) -> None:
    if seat not in SEATS:
        raise ValueError(f"unknown substitution seat {seat!r}; known: {SEATS}")
    current = _live(seat)
    if current is not None and current is not stand_in:
        raise RuntimeError(f"substitution seat {seat!r} already holds a stand-in; one forecast per process")
    _ACTIVE[seat] = (stand_in, None if owner is None else weakref.ref(owner))


def remove(seat: str) -> None:
    _ACTIVE.pop(seat, None)


def installed() -> tuple[str, ...]:
    return tuple(sorted(seat for seat in list(_ACTIVE) if _live(seat) is not None))
