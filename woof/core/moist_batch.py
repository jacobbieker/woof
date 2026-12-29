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
(and, from :data:`LARGE_DOMAIN_BYTES` of state up, a sixty-fourth of the
domain's state: a large domain is bandwidth-bound and is the one whose card
is full, so the optional scratch stays inside the allocator headroom every
envelope already carries; the headline 550x550x49 domain takes no rows and
prices exactly as before the batch.  Pricing and the run share this
function, so they cannot disagree.  The cliff at LARGE_DOMAIN_BYTES is
deliberate.  The run falls back to the per-species loop if the allocation
still fails).
A stage with more deferred species than rows flushes each full set; a
domain whose fields are too large for two rows takes no slot and keeps the
per-species loop.  ``WOOF_MOIST_SPECIES_BATCH_MB=0`` turns the batching off.

Pure (no CuPy): the preflight scratch registry sizes the same slots from
the same function.
"""
from __future__ import annotations

import math
import os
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


def configured_budget_bytes() -> int:
    """The bound the environment (or the default) asks for."""
    raw = os.environ.get("WOOF_MOIST_SPECIES_BATCH_MB", "").strip()
    mb = DEFAULT_BUDGET_MB if not raw else max(0, int(raw))
    return mb << 20


def budget_bytes() -> int:
    return configured_budget_bytes()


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


def bound_bytes(cfg) -> int:
    """The most both slots take on a window like ``cfg``'s, as long or shorter.

    THE BREAKAGE THIS PREVENTS: the planes go away where a window's state passes :data:`LARGE_DOMAIN_BYTES`, so a tile
    window's price fell there by all of them (126 MiB on a 49-level Thompson forecast with two buffers).  The planner
    looks for the largest window under its bound and takes a price that never falls for granted: it could choose a
    smaller tile that cost more than the bound.  This figure never falls as the window grows."""
    from woof.core.device_inventory import state_array_shapes
    from woof.wrf_exact import ENABLED as WRF_EXACT
    rows, budget = min(_transported_count(cfg), MAX_ROWS), budget_bytes()
    if WRF_EXACT or not getattr(cfg, "moist", False) or rows < 2:
        return 0
    planes = 2 if fold_planes(cfg) else 1
    state = 4 * sum(math.prod(shape) for shape in state_array_shapes(cfg).values())
    cells = cfg.nz * cfg.ny * cfg.nx
    small = min(cells, -(-cells * LARGE_DOMAIN_BYTES // state))     # the largest window that still takes them all
    bound = min(budget, 4 * rows * planes * small)
    if state >> 6 >= 8 * planes * cells:        # so many species that a sixty-fourth of the state holds two rows
        bound = max(bound, min(budget, state >> 6))
    return bound
