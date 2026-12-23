"""QNSE and BouLac per-thread column tiers, importable without CuPy.

``kernels/qnsepbl.cu`` (``QNSE_KMAX``) and ``kernels/boulac.cu``
(``BOULAC_KMAX``) hold the whole column in per-thread local arrays.  Each
compiles at one of two tiers: the source's own ``#ifndef`` default (128) for
every column of at most 128 levels -- the unchanged translation unit, so
those runs are word-for-word the pre-tier kernel -- and 256 above it.
Deeper columns, to the dynamical core's 1,024 levels, compile the same unit
with those arrays in a device workspace (:mod:`woof.core.column_workspace`).
The launchers
(:mod:`woof.core.myjpbl`, :mod:`woof.core.boulac`) and the local-frame
pricing (:mod:`woof.core.preflight`) read this one ladder.
"""

from __future__ import annotations

#: The ``#ifndef`` default of ``QNSE_KMAX`` / ``BOULAC_KMAX``.
SHIPPED_KMAX = 128
#: The deepest tier that keeps the column in the thread's frame.
DEEP_KMAX = 256
#: The deepest column, through the device workspace: the dynamical core's
#: level ceiling (``woof.core.column_workspace.MAX_LEVELS``).
MAX_KMAX = 1024


def kmax_tier(nz: int) -> int:
    """``QNSE_KMAX`` / ``BOULAC_KMAX`` an ``nz``-level column compiles at."""
    nz = int(nz)
    if nz <= SHIPPED_KMAX:
        return SHIPPED_KMAX
    if nz <= DEEP_KMAX:
        return DEEP_KMAX
    if nz <= MAX_KMAX:
        from woof.core.column_workspace import capacity
        return capacity(nz)
    raise ValueError(
        f"QNSE/BouLac hold at most {MAX_KMAX} levels per column; "
        f"this domain has {nz}")


def tiered_kernel(module: str, func: str, define: str, nz: int, get_kernel):
    """``module``'s ``func`` at the tier of an ``nz``-level column: the plain
    loader ``get_kernel`` (unchanged source) up to :data:`SHIPPED_KMAX`, the
    ``define`` = :data:`DEEP_KMAX` build above it, and the workspace build
    past that (launched by ``column_workspace.launch_columns``).  Callers pass their own
    module-level ``get_kernel`` so a test that replaces it there still owns
    the shipped tier.  CuPy is imported only here."""
    from woof.core.kernels import get_kernel_int_defines

    tier = kmax_tier(nz)
    if tier == SHIPPED_KMAX:
        return get_kernel(module, func)
    if tier > DEEP_KMAX:
        from woof.core.column_workspace import unit_defines
        return get_kernel_int_defines(module, func, unit_defines(module, nz))
    return get_kernel_int_defines(module, func, ((define, tier),))
