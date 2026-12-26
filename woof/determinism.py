"""Run-to-run determinism: an opt-in (user decision 2026-12-13).

The default for data assimilation and forecasts is the fastest path: a
route may use atomics or reductions that accumulate in whatever order its
threads finish, so two identical runs can differ in the last bits.
``WOOF_DETERMINISTIC=1`` selects each such route's ordered variant, which
gives the same words on every run (and, where the route had a fixed order
before it gained an unordered default, the old words).

Exact and strict modes imply determinism: ``GPUWM_WRF_EXACT=1``,
``GPUWM_NUMERICS=strict`` or ``WOOF_HEX_NUMERICS=strict`` (which the hex
``--numerics strict`` door sets) force it on, even with
``WOOF_DETERMINISTIC=0``.  Word gates and the test battery set it
(tests/conftest.py).  Receipts record it (:func:`receipt`, in
``woof.numerics.receipt`` and the hex numerics block).

Routes read :func:`enabled` when they run, so a test may change the switch
between calls.
"""

from __future__ import annotations

import os

ENV = "WOOF_DETERMINISTIC"
#: (variable, value) pairs that force determinism on: exact mode, and strict numerics on either side.
FORCING = (("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"), ("WOOF_HEX_NUMERICS", "strict"))


def _forced_by(environ) -> str | None:
    for name, value in FORCING:
        if (environ.get(name) or "").strip().lower() == value:
            return f"{name}={value}"
    return None


def _requested(environ) -> bool:
    value = (environ.get(ENV) or "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, not {value!r}")
    return value == "1"


def enabled(environ=None) -> bool:
    """Whether ordered (run-to-run reproducible) variants are selected."""
    environ = os.environ if environ is None else environ
    return _requested(environ) or _forced_by(environ) is not None


def receipt(environ=None) -> dict:
    """What a receipt records about determinism.  It reads the environment as it is now (the hex door's
    ``set_mode`` writes both numerics variables, so they agree with the modes a run compiled under).  It
    never raises: receipts are written at the end of a run, so a bad value is recorded, not refused (a
    route that reads :func:`enabled` refuses it when the run starts)."""
    environ = os.environ if environ is None else environ
    forced = _forced_by(environ)
    try:
        requested = _requested(environ)
    except ValueError:
        return {"deterministic": forced is not None, "env": ENV, "forced_by": forced,
                "invalid_value": environ.get(ENV)}
    return {"deterministic": requested or forced is not None, "env": ENV,
            "forced_by": None if requested else forced}
