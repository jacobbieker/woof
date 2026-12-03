"""How many transported scalars' coupled updates one launch may take.

``moist.advance_scalars_stage`` (the default route; WRF-exact keeps its
per-species order) gives each deferred species its own tendency plane, and
on a positive-definite stage its own source-folded copy, so the coupled
update of every species of a stage runs as one ``glue_update_scalars``
launch instead of one launch each, with the specified-ring exclusion inside
it.  The planes are two scratch slots of ``(rows, nz, ny, nx)``:
``moist_rq_species`` and ``moist_pd_q0_species``.

The row count is bounded by memory, not by the species count: at most
:data:`MAX_ROWS` and at most :data:`budget_bytes` for both slots together
(and a sixty-fourth of the domain's state, and what admission leaves on the
card: ``preflight.estimate_experiment`` shrinks it when the priced envelope
is over the card's budget; the run falls back to the per-species loop if the
allocation still fails).
A stage with more deferred species than rows flushes each full set; a
domain whose fields are too large for two rows takes no slot and keeps the
per-species loop.  ``WOOF_MOIST_SPECIES_BATCH_MB=0`` turns the batching off.

Pure (no CuPy): the preflight scratch registry sizes the same slots from
the same function.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

#: Species per launch: two GlueWordTable rows each (bandwidth_glue.cu).
MAX_ROWS = 32

#: Default bound on both slots together, in MiB.
DEFAULT_BUDGET_MB = 256

#: A domain whose state is at least this big is bandwidth-bound (see _rows).
LARGE_DOMAIN_BYTES = 256 << 20

#: Mass-point fields with a time-t copy that advance_scalars_stage does not
#: advance (the dynamics' own theta perturbation).
_NOT_TRANSPORTED = frozenset({"thp", "t", "thm", "th"})

TEND_SLOT = "moist_rq_species"
FOLD_SLOT = "moist_pd_q0_species"


#: A tighter bound set by admission (:func:`budget_limit`); None = none.
_LIMIT: ContextVar = ContextVar("moist_batch_limit", default=None)


def configured_budget_bytes() -> int:
    """The bound the environment (or the default) asks for."""
    raw = os.environ.get("WOOF_MOIST_SPECIES_BATCH_MB", "").strip()
    mb = DEFAULT_BUDGET_MB if not raw else max(0, int(raw))
    return mb << 20


def budget_bytes() -> int:
    limit = _LIMIT.get()
    want = configured_budget_bytes()
    return want if limit is None else min(want, max(0, int(limit)))


@contextmanager
def budget_limit(limit_bytes: int):
    """Shrink the bound (0 = no batching) while admission prices a card:
    the batch is optional scratch, so a domain that fits without it must
    not be refused for it.  The batched and unbatched updates write the
    same words."""
    token = _LIMIT.set(int(limit_bytes))
    try:
        yield
    finally:
        _LIMIT.reset(token)


def _transported_count(cfg) -> int:
    from woof.core.device_inventory import state_array_shapes
    shapes = state_array_shapes(cfg)
    mass = (cfg.nz, cfg.ny, cfg.nx)
    return sum(1 for name, shape in shapes.items()
               if tuple(shape) == mass and name + "0" in shapes
               and name not in _NOT_TRANSPORTED)


def fold_planes(cfg) -> bool:
    """A positive-definite final stage can run on this domain."""
    if getattr(cfg, "open_x", False) or getattr(cfg, "open_y", False):
        return False
    return (getattr(cfg, "moist_adv_opt", 0) == 1
            or getattr(cfg, "scalar_adv_opt", 0) == 1
            or getattr(cfg, "tracer_adv_opt", 0) == 1)


def species_batch_rows(cfg) -> int:
    """Rows of the per-species planes for ``cfg``; 0 is no batching."""
    from woof.wrf_exact import ENABLED as WRF_EXACT
    if WRF_EXACT or not getattr(cfg, "moist", False):
        return 0
    budget = budget_bytes()
    try:
        return _rows(cfg, budget)
    except TypeError:                   # an unhashable configuration
        return _rows.__wrapped__(cfg, budget)


@lru_cache(maxsize=64)
def _rows(cfg, budget: int) -> int:
    count = _transported_count(cfg)
    field = 4 * cfg.nz * cfg.ny * cfg.nx
    # Launch overhead is what the batch saves, and only a small domain is
    # bound by it; a large one is bandwidth-bound, and is also the domain
    # whose card is full.  So from LARGE_DOMAIN_BYTES up the scratch never exceeds a
    # sixty-fourth of the domain's own state (admission shrinks it further to a card:
    # preflight.estimate_experiment).
    from woof.core.device_inventory import state_array_shapes
    state = 4 * sum(math.prod(shape) for shape in state_array_shapes(cfg).values())
    if state >= LARGE_DOMAIN_BYTES:
        budget = min(budget, state >> 6)
    per_row = field * (2 if fold_planes(cfg) else 1)
    rows = min(count, MAX_ROWS, budget // max(per_row, 1))
    return rows if rows >= 2 else 0


def scratch_shapes(cfg) -> dict[str, tuple[int, ...]]:
    """The two slots (or none) for the preflight scratch registry."""
    rows = species_batch_rows(cfg)
    if not rows:
        return {}
    plane = (rows, cfg.nz, cfg.ny, cfg.nx)
    shapes = {TEND_SLOT: plane}
    if fold_planes(cfg):
        shapes[FOLD_SLOT] = plane
    return shapes
