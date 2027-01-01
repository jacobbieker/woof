"""The anelastic leaf's convective boundary layer.

Device (CUDA and Metal): the constant-Cd surface drag takes the lowest
layer's wind at its rate; a short CBL on the leaf spins up with an upward
heat flux near the ground and keeps the heat the surface supplied.  The
comparison against the compressible leaf
(:func:`woof.verify.cases.anelastic_cbl.compare`, 45 simulated minutes) is
slow and runs with ``WOOF_ANELASTIC_BENCHMARKS=1``.
"""
import json
import os

import numpy as np
import pytest

from conftest import requires_gpu


@requires_gpu
@pytest.mark.gpu
def test_the_surface_drag_slows_the_lowest_layer_at_its_rate():
    import cupy as cp
    from woof.core.anelastic.leaf import AnelasticConfig, AnelasticLeaf
    nz = 8
    cfg = AnelasticConfig(nx=12, ny=12, dx=100.0, dy=100.0, z_w=tuple(np.linspace(0, 800.0, nz + 1)),
                          dt=1.0, theta0=tuple(np.full(nz, 300.0)), sgs=False,
                          drag_coefficient=0.0013)
    leaf = AnelasticLeaf.build(cfg)
    s = leaf.zeros()
    s.u[0] = 5.0
    rho, rhow, dz = float(leaf.rho[0]), float(leaf.rhow[0]), 100.0
    want = -0.0013 * 5.0 * 5.0 * rhow / (rho * dz)
    # The drag alone (it rides the mixing branch in a run).
    tu = cp.zeros_like(s.u)
    leaf._drag(cp, s, tu, cp.zeros_like(s.v))
    got = float(tu[0].mean())
    assert abs(got / want - 1.0) < 1e-5, (got, want)
    assert float(cp.abs(tu[1:]).max()) == 0.0


@requires_gpu
@pytest.mark.gpu
def test_a_short_cbl_spins_up_and_keeps_the_surface_heat():
    import cupy as cp
    from woof.verify.cases import anelastic_cbl as a
    from woof.verify.cases import convective_boundary_layer as cbl
    cfg = cbl.make_config(nx=16, ny=16, nz=24, dx=100.0, ztop=2400.0, dt=0.5,
                          minutes=4.0, km_opt=3)
    out, (leaf, s) = a.run_anelastic(cfg, sample_every_s=60.0, average_minutes=1.0)
    assert not out["nan"]
    prof = out["profiles"]
    assert prof["wth"][1] > 0.0
    c = leaf.cfg
    heat = leaf.theta_content(s)
    start = cbl.build(cfg, seed=0)
    s0 = leaf.zeros()
    s0.theta = cp.ascontiguousarray(start.thp.astype(cp.float32))
    heat0 = leaf.theta_content(s0)
    want = cfg.tke_heat_flux * float(leaf.rhow[0]) * c.nx * c.dx * c.ny * c.dy * cfg.run_seconds
    assert abs((heat - heat0) / want - 1.0) < 1e-3, (heat - heat0, want)
    print("SHORTCBL", out["zi"], float(prof["wth"][1]), (heat - heat0) / want)


_benchmarks = pytest.mark.skipif(not os.environ.get("WOOF_ANELASTIC_BENCHMARKS"),
                                 reason="set WOOF_ANELASTIC_BENCHMARKS=1 for the CBL comparison")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.slow
@_benchmarks
def test_the_cbl_matches_the_compressible_leafs():
    from woof.verify.cases import anelastic_cbl as a
    r = a.compare(nx=32, ny=32, nz=40, minutes=45.0, average_minutes=15.0)
    r.pop("profiles")
    print("CBL", json.dumps(r, default=float))
    assert not r["compressible"]["nan"] and not r["anelastic"]["nan"]
    assert abs(r["zi_rel"]) < 0.15, r
    assert abs(r["wvar_rel"]) < 0.30, r
    assert abs(r["theta_ml_diff"]) < 0.3, r
