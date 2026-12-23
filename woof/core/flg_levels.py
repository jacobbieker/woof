"""WRF Fu-Liou-Gu (FLG) level tiers, importable without CuPy.

WRF's ``module_ra_flg.F`` sizes its level scratch by ``PARA_FILE``'s
``nvx = 100`` (``nv1x = nvx + 1``).  The generated CUDA keeps that bound as
the compile-time macro ``FLG_NVX``, whose ``#ifndef`` default is the stock
100: a column of at most 100 layers compiles stock WRF's bound, word for word
the pre-tier kernel.  A deeper column adds ``-D FLG_NVX=256`` or ``1024``, the
bound of the patched-``nvx`` oracle it is verified against
(``tools/flg_wrf461_oracle/nvx256.patch``, ``nvx1024.patch``).

In the forecast column (``flg_column``) every per-level array already lives
in the global workspace sized by ``FLG_NV1`` (the column's interface count),
so ``FLG_NVX`` there sizes only the aerosol arrays that stock RAD_FLG
(``naero = 0``) never touches; the local frame does not grow with the tier.
In the standalone component oracles (``flg``, ``flg_gases``,
``flg_streams``) it sizes thread-local level arrays.
"""

from __future__ import annotations

#: Device bytes of column workspace one launch aims at.  The kernel forms a
#: column's workspace offset in int, so an arena may not pass 2**31 words.
WORKSPACE_BUDGET_BYTES = 2 << 30


def launch_columns(columns: int, words: int) -> int:
    """Columns per launch (a multiple of 32) at ``words`` workspace floats each."""
    budget = max(32, WORKSPACE_BUDGET_BYTES // (4 * int(words)) // 32 * 32)
    return min(budget, (int(columns) + 31) // 32 * 32)


#: The ``#ifndef`` default of ``FLG_NVX``: stock WRF's ``nvx``.
SHIPPED_NVX = 100
#: The deep tiers; the last is the dynamical core's level ceiling.
NVX_TIERS = (SHIPPED_NVX, 256, 1024)
DEEP_NVX = NVX_TIERS[-1]
#: Model layers FLG admits: its three maximum-random cloud groups need a
#: layer each above the surface layer, and the deep tier is the ceiling.
VERTICAL_LEVEL_BOUNDS = (4, DEEP_NVX)


def nvx_tier(layers: int) -> int:
    """``FLG_NVX`` a column of ``layers`` layers compiles at."""
    layers = int(layers)
    for tier in NVX_TIERS:
        if layers <= tier:
            return tier
    raise ValueError(
        f"WRF FLG holds at most {DEEP_NVX} layers per column (FLG_NVX tier); "
        f"this column has {layers}")


def tier_defines(nvx: int) -> tuple[tuple[str, int], ...]:
    """Loader integer defines for an ``FLG_NVX = nvx`` build: none at the
    shipped tier, so it compiles the unchanged source."""
    nvx = int(nvx)
    if nvx not in NVX_TIERS:
        raise ValueError(f"FLG_NVX tiers are {NVX_TIERS}, not {nvx}")
    return () if nvx == SHIPPED_NVX else (("FLG_NVX", nvx),)


def nvx_defines(layers: int) -> tuple[tuple[str, int], ...]:
    """Loader integer defines for a column of ``layers`` layers."""
    return tier_defines(nvx_tier(layers))
