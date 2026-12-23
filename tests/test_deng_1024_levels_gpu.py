"""Deng shallow cumulus (shcu_physics = 5) on 1,024 levels.

Its arena grows with the depth: 2.1 MB a column at 1,024 levels.  Past about
2 GiB the columns go through it in several launches:

1. several launches give the words of one;
2. a 1,024-level forecast runs, finite, and convects;
3. preflight prices the arena the launcher allocates (no device).
"""
from __future__ import annotations

import numpy as np
import pytest


def test_the_arena_stays_near_two_gib():
    from woof.core import deng_contract as d

    assert d.chunk_columns(50, 10_000) == 10_000        # one launch, as before
    for nz in (50, 256, 1024):
        held = d.chunk_columns(nz, 10**6)
        assert held % 64 == 0
        assert 1 << 30 < 4 * d.arena_slots(nz) * held <= 2 << 30


def test_preflight_prices_the_arena_that_is_allocated():
    from test_shcu_deng_integration import _cfg
    from woof.core import cam5_memory, deng_contract as d

    small, wide = (cam5_memory.workspace_bytes(_cfg(nz=1024, nx=n, ny=100)) for n in (100, 200))
    fields = cam5_memory.workspace_bytes(_cfg(nz=1024, nx=200, ny=100, shcu_physics=0))
    assert d.chunk_columns(1024, 10_000) == d.chunk_columns(1024, 20_000)
    assert 0 < small < wide < fields + (6 << 30)


def _words(nz, dt, calls=2, **more):
    from test_deng_nwp_windows_forecast_gpu import _build
    from test_shcu_deng_driver_gpu import _snapshot
    from test_shcu_deng_integration import _cfg
    from woof.core.dycore import step

    cfg = _cfg(nz=nz, dt=dt, **more)
    state, driver = _build(cfg)
    for _ in range(calls):
        step(state, cfg)
    return _snapshot(state, driver)


@pytest.mark.gpu
def test_several_launches_give_the_words_of_one(monkeypatch):
    from woof.core import deng_contract as d

    whole = _words(40, 20.0, nx=20, ny=10)
    monkeypatch.setattr(d, "ARENA_BUDGET_BYTES", 1)
    assert d.chunk_columns(40, 200) == 64               # 64, 64, 64 and 8 columns
    parts = _words(40, 20.0, nx=20, ny=10)
    assert np.count_nonzero(whole["fields/cw_rad"]) > 0
    assert [n for n in whole if whole[n].tobytes() != parts[n].tobytes()] == []


@pytest.mark.gpu
def test_a_1024_level_forecast_runs_deng():
    out = _words(1024, 6.0)
    for name in ("cldfra_sh", "cw_rad", "tkeavg", "w0avg"):
        assert np.isfinite(out[f"fields/{name}"]).all(), name
    assert np.count_nonzero(out["fields/tkeavg"]) > 0
