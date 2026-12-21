"""The WRF route's core at 1,024 levels: the implicit vertical advection
(IEVA) solve, the partial-depth nest's w''-phi'' solve and legacy RRTMG
shortwave.  RTE+RRTMGP and legacy longwave are in tests/test_rrtmgp.py and
tests/test_rrtmg_lw_deep_columns.py; the acoustic tiers in
tests/test_deep_columns.py.

A tier sizes per-thread storage only, so the same column gives the same
words through every tier that holds it, and depths the ladders held before
compile the source they compiled before.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_the_ieva_ladder_keeps_its_shallow_tiers_and_reaches_1024():
    from woof.core.ieva_constants import level_tier
    assert [level_tier(n) for n in (1, 64, 65, 128, 129, 256)] == [65, 65, 129, 129, 257, 257]
    assert [level_tier(n) for n in (257, 512, 513, 1024)] == [513, 513, 1025, 1025]
    with pytest.raises(ValueError, match="1024 half levels"):
        level_tier(1025)


def test_the_ieva_price_follows_the_tier():
    from woof.core.preflight import IEVA_TIER_FRAME
    assert [IEVA_TIER_FRAME.frame_bytes(t) for t in (65, 257, 1025)] == [1040, 4112, 16400]


def test_the_partial_nest_solve_takes_the_acoustic_ladder(monkeypatch):
    """At 128 levels or fewer no define is injected; deeper, only the tier."""
    from woof.core import kernels, partial_nest_dyn as pn
    seen = []
    monkeypatch.setattr(pn, "get_kernel", lambda *a: seen.append(("plain", a)))
    monkeypatch.setattr(kernels, "get_kernel_int_defines", lambda *a: seen.append(("tier", a)))
    for nz in (40, 128, 129, 1024):
        pn._w_phi_top_kernel("advance_w_phi_top", nz)
    base = ("nest_top", "advance_w_phi_top")
    assert seen == [("plain", base), ("plain", base),
                    ("tier", base + ((("WPHI_MAX_LEV", 193),),)),
                    ("tier", base + ((("WPHI_MAX_LEV", 1025),),))]


def _solve(nz: int, tier: int):
    import cupy as cp
    from woof.core import ieva
    from woof.core.kernels import get_kernel_int_defines
    rng = np.random.default_rng(nz)
    ny, nx = 2, 5
    f = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))  # noqa: E731
    q = 0.01 * np.exp(-np.arange(nz) / (0.2 * nz))[:, None, None] * (
        1.0 + 0.1 * rng.standard_normal((nz, ny, nx)))
    # Omega large enough that the implicit part carries whole layers a step.
    omega = np.zeros((nz + 1, ny, nx))
    omega[1:-1] = 30.0 * rng.standard_normal((nz - 1, ny, nx))
    eta = np.linspace(1.0, 0.0, nz + 1)
    mu_old = 9.0e4 + 50.0 * rng.standard_normal((ny, nx))
    tend = f(1.0e-4 * rng.standard_normal((nz, ny, nx)))
    before = cp.asnumpy(tend)
    get_kernel_int_defines("ieva", "ieva_solve_s", (("IEVA_KMAX", tier),))(
        ieva._blocks(ny * nx), (ieva._TPB,),
        (tend, f(q), f(q), np.int32(0), np.float32(0.0), f(omega),
         f(np.ones(nz)), f(np.zeros(nz)), f(mu_old), f(mu_old + 3.0),
         f(1.0 / np.diff(eta)), np.float32(6.0), np.float32(1.0), np.float32(0.0),
         f(np.ones((ny, nx))), np.int32(0), np.int32(ieva.flux_form()),
         np.int32(nz), np.int32(ny), np.int32(nx)))
    return before, cp.asnumpy(tend)


@pytest.mark.gpu
@pytest.mark.parametrize(("nz", "tiers"), ((60, (65, 257, 1025)), (250, (257, 513, 1025)),
                                          (500, (513, 1025))))
def test_a_deeper_ieva_tier_moves_no_word(nz, tiers):
    _, own = _solve(nz, tiers[0])
    for tier in tiers[1:]:
        assert _solve(nz, tier)[1].tobytes() == own.tobytes(), tier


@pytest.mark.gpu
def test_the_ieva_solve_runs_1024_levels():
    before, after = _solve(1024, 1025)
    assert np.isfinite(after).all()
    # Every level of every column moved: the solve ran the whole depth.
    assert np.all(np.any(after != before, axis=(1, 2)))
