"""Which route the simplified-physics routines (DUCU, the modified Kessler)
take inside a composite's tape (4D-Var L0).

- fused (the default on CUDA outside exact mode): each routine is one
  CUDA kernel for its base and TL and one for its adjoint
  (``kernels/ducu.cu``, ``kernels/mkessler.cu``), recorded on the tape as
  a single :meth:`~woof.grad.wrfplus._lintape.Tape.custom` statement.
  Its words differ from the tape route's in the last bits (sums run in
  another order; the user accepted that for the fast default,
  2026-12-17).  The Kessler kernel loops each column's own ``nfall``, so
  nothing reads the card ahead of a graph.
- tape (exact mode, ``WOOF_WRFPLUS_FUSED_PHYSICS=0``, or off CUDA): every
  statement on the linear tape, replayed as a CUDA graph
  (:mod:`._tapegraph`); exact mode's and the WRFPLUS parity gates' words.

``WOOF_WRFPLUS_FUSED_PHYSICS`` unset (or ``auto``): fused on CUDA outside
exact mode (``GPUWM_WRF_EXACT=1``), tape in exact mode.  ``1`` asks for the
fused route in either mode (an explicit opt-in in exact mode, whose words
it changes); ``0`` keeps the tape route.  The 4D-Var window runs in either
mode (fast, the default, since 2026-12-18), so L0 takes the fused kernels
by default and the tape in exact mode; ``woof var``'s receipt records the
route (:func:`route`).
"""

from __future__ import annotations

import os

ENV = "WOOF_WRFPLUS_FUSED_PHYSICS"
_FALSY = frozenset(("0", "false", "no", "off"))


def _real_cupy(xp) -> bool:
    return (getattr(xp, "__name__", "") == "cupy" and not getattr(xp, "__woof_facade__", False)
            and hasattr(xp, "RawModule"))


def active(xp) -> bool:
    """True when the routines run their fused kernels with array module
    ``xp``."""
    v = os.environ.get(ENV, "").strip().lower()
    if v in _FALSY:
        return False
    if v not in ("", "auto", "1", "true", "yes", "on"):
        raise ValueError(f"{ENV} must be auto, 0 or 1, not {v!r}")
    if v in ("", "auto"):
        from woof import wrf_exact
        if wrf_exact.ENABLED:
            return False
    return _real_cupy(xp)


def route(xp=None) -> str:
    """``"fused"`` or ``"tape"``: the route :func:`active` picks for ``xp``
    (default: CuPy if importable; off CUDA the tape)."""
    if xp is None:
        try:
            import cupy as xp
        except ImportError:
            return "tape"
    return "fused" if active(xp) else "tape"
