"""The physics mode of WOOF-RDA's forecast legs (fork; reconciliation plan item I3, user decision D9).

Every hex forecast WOOF-RDA starts (the fast engine's window, polish and +2 h forecasts and its control; the 4dvar
engine's free forecast) runs ``python -m woof.hex.cli forecast --physics-suite hrrrv5``.  The physics mode of those
legs is chosen here and recorded in the cycle receipt:

* ``correct`` (the default, D9): the fork's correct mode.  The leg is passed ``--physics-mode correct`` and applies
  every correction the fork carries on its route.
* ``exact``: upstream WOOF-RDA 1.2.4's words.  Upstream RDA passes no ``--physics-mode``, so its legs run upstream
  1.2.4's door default, which is correct mode with upstream's correction set (on hrrrv5: RC1 and TP4 to TP7 in 1.2.4, RC1 and TP4 to TP9 since 1.2.10, of
  ``woof.hex.mpasphys.rrfs.fork_corrections``).  So RDA's exact mode is NOT the hex door's ``--physics-mode exact``
  (the native MPAS-RRFS arithmetic, which upstream RDA never ran): it is the forecast upstream RDA ran.  It runs
  only while the fork's route applies exactly upstream's set (:data:`UPSTREAM_1_2_4_CORRECTIONS`) and is refused
  by name otherwise, so it can never carry a fork-only correction under an upstream label.

On today's tree the two sets are equal (recast-woof-rda/tests/test_physics_mode.py resolves them), so both modes
run the same forecast.  When the fork adds a correction on this route, the two modes part and that test fails
until exact mode is given a way to leave the addition out.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence

from .errors import RefusedInputError

PHYSICS_MODE_CORRECT = "correct"
PHYSICS_MODE_EXACT = "exact"
PHYSICS_MODES = (PHYSICS_MODE_CORRECT, PHYSICS_MODE_EXACT)
DEFAULT_PHYSICS_MODE = PHYSICS_MODE_CORRECT

#: What exact mode reproduces.
UPSTREAM_REFERENCE = "recast-woof-rda 1.2.10 (upstream-v1.2.10; the set was 1.2.4's until 1.2.10): hex forecast legs at the door default, correct mode"

#: The corrections upstream WOOF 1.2.4's hex door applies to each forecast suite RDA runs, resolved from the
#: upstream-v1.2.4 tree (woof.hex.mpasphys.forecast_v842.native_route, door default 'correct').
#: Upstream 1.2.10 added TP8 (TEMPO dry-mass) and TP9 to the hrrrv5 route at the door default, so the set
#: upstream RDA 1.2.10 runs is RC1 and TP4 to TP9 (the name is kept for its callers).
UPSTREAM_1_2_4_CORRECTIONS: Dict[str, frozenset] = {
    "hrrrv5": frozenset({"RC1", "TP4", "TP5", "TP6", "TP7", "TP8", "TP9"}),
}

#: The receipt key.
RECEIPT_KEY = "physics_mode"


def validate(mode: Optional[str]) -> str:
    """The mode, or a refusal naming the bad spelling (None is the default)."""
    if mode is None:
        return DEFAULT_PHYSICS_MODE
    if mode not in PHYSICS_MODES:
        raise RefusedInputError(f"INVALID --physics-mode {mode!r}: expected one of {list(PHYSICS_MODES)}")
    return mode


def forecast_argv(mode: Optional[str]) -> List[str]:
    """The arguments a forecast leg's ``woof.hex.cli forecast`` command takes for this mode.

    Both modes name correct mode: upstream 1.2.4's door default, which is what upstream RDA ran."""
    validate(mode)
    return ["--physics-mode", PHYSICS_MODE_CORRECT]


def resolved_corrections(suite: str, physics: Sequence[str] = ()) -> frozenset:
    """The corrections this tree's hex door applies to a ``--physics-suite SUITE --physics-mode correct`` forecast
    with ``--physics`` overrides ``physics`` (CPU only: the suite table's resolution, no device)."""
    from woof.hex.mpasphys import forecast_v842

    ns = argparse.Namespace(physics_suite=str(suite), physics_mode=PHYSICS_MODE_CORRECT, physics_correct_skip=None,
                            physics_namelist=None, physics=list(physics) or None)
    config, _text = forecast_v842.native_route(ns, default_mode=PHYSICS_MODE_CORRECT)
    if config is None:
        raise ValueError(f"--physics-suite {suite!r} has no MPAS suite route on this tree")
    return frozenset(config.corrections)


def receipt_record(mode: Optional[str], suite: str, physics: Sequence[str] = ()) -> Dict[str, Any]:
    """The cycle receipt's ``physics_mode`` block; refuses exact mode where it cannot reproduce upstream's words.

    ``physics`` are the forecast's ``--physics`` overrides (woof_rda.forecast_suite's cumulus rows); upstream 1.2.4
    ran none, so exact mode refuses them."""
    mode = validate(mode)
    if mode == PHYSICS_MODE_EXACT and physics:
        raise RefusedInputError(f"--physics-mode exact reproduces upstream WOOF-RDA 1.2.4's forecast, which ran no "
                                f"physics overrides (this run's: {list(physics)}); use --physics-mode correct")
    upstream = UPSTREAM_1_2_4_CORRECTIONS.get(str(suite))
    try:
        applied: Optional[frozenset] = resolved_corrections(suite, physics) if physics else resolved_corrections(suite)
        error = None
    except Exception as exc:  # recorded in correct mode; exact mode refuses below
        applied, error = None, f"{type(exc).__name__}: {' '.join(str(exc).split())[:300]}"
    if mode == PHYSICS_MODE_EXACT:
        if upstream is None:
            raise RefusedInputError(
                f"--physics-mode exact reproduces upstream WOOF-RDA 1.2.4, which has no recorded correction set for "
                f"forecast suite {suite!r} (known: {sorted(UPSTREAM_1_2_4_CORRECTIONS)})")
        if applied is None:
            raise RefusedInputError(f"--physics-mode exact: the forecast suite {suite!r} did not resolve ({error})")
        if applied != upstream:
            raise RefusedInputError(
                f"--physics-mode exact cannot reproduce upstream WOOF-RDA 1.2.4: this tree's {suite} forecast applies "
                f"{sorted(applied)}, upstream 1.2.4 applies {sorted(upstream)} (added {sorted(applied - upstream)}, "
                f"missing {sorted(upstream - applied)})")
    record: Dict[str, Any] = {
        "mode": mode,
        "forecast_suite": str(suite),
        "forecast_argv": forecast_argv(mode),
        **({"forecast_physics": list(physics)} if physics else {}),
        "forecast_corrections": sorted(applied) if applied is not None else None,
        "upstream_reference": UPSTREAM_REFERENCE,
        "upstream_corrections": sorted(upstream) if upstream is not None else None,
    }
    if error is not None:
        record["forecast_corrections_error"] = error
    return record
