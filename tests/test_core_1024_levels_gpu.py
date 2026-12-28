"""The WRF route's core at 1,024 levels: the implicit vertical advection
(IEVA) solve.  The ladders and prices are in tests/test_core_1024_levels.py,
RTE+RRTMGP and legacy longwave are in tests/test_rrtmgp.py and
tests/test_rrtmg_lw_deep_columns.py; the acoustic tier selection in
tests/test_deep_columns.py.  Here the whole dry dynamical core also steps at
depth, which compiles the acoustic unit at its deep tiers.

A tier sizes per-thread storage only, so the same column gives the same
words through every tier that holds it, and depths the ladders held before
compile the source they compiled before.
"""
from __future__ import annotations

import numpy as np
import pytest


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
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(0), np.int32(0)))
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


def _bubble_steps(nz: int, steps: int = 4) -> dict:
    """A warm bubble on a small doubly periodic box, stepped by the core."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.dycore import run_steps
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced

    n = 16
    cfg = RunConfig(nx=n, ny=n, nz=nz, dx=1000.0, dy=1000.0, ztop=20000.0,
                    dt=2.0, run_seconds=0.0, moist=True)
    coord = make_vertical_coord(nz)
    base = make_base_state(
        coord, lambda z: 300.0 + 0.004 * np.asarray(z, float),
        p_surf=cfg.p_surf, ztop=cfg.ztop)
    s = init_moist_balanced(cfg, coord, base,
                            lambda z: 0.0 * np.asarray(z, float))
    z = np.asarray(s.height_half(), float)[:, None, None]
    x = (np.arange(n) - n / 2)[None, None, :] / 4.0
    y = (np.arange(n) - n / 2)[None, :, None] / 4.0
    r = np.sqrt(x**2 + y**2 + ((z - 2000.0) / 1500.0) ** 2)
    s.thp += cp.asarray(np.where(
        r < 1.0, 2.0 * np.cos(0.5 * np.pi * np.minimum(r, 1.0)) ** 2, 0.0),
        s.thp.dtype)
    run_steps(s, cfg, steps)
    return {name: cp.asnumpy(getattr(s, name))
            for name in ("u", "v", "w", "php", "thp", "mup")}


@pytest.mark.gpu
@pytest.mark.parametrize("nz", (300, 512, 1024))
def test_the_dynamical_core_steps_a_deep_column(nz):
    out = _bubble_steps(nz)
    for name, a in out.items():
        assert np.isfinite(a).all(), name
    # The bubble rises, and the solve reaches every interior level.
    assert out["w"].max() > 0.05
    assert np.all(np.any(out["w"][1:-1] != 0.0, axis=(1, 2)))


@pytest.mark.gpu
def test_the_deep_acoustic_unit_moves_no_word(monkeypatch):
    from woof.core import acoustic
    own = _bubble_steps(200)
    monkeypatch.setattr(acoustic, "WPHI_LEVEL_TIERS", (1025,))
    deep = _bubble_steps(200)
    assert [n for n in own if own[n].tobytes() != deep[n].tobytes()] == []
