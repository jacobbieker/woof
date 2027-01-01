"""Resolved obstacles and passive tracers in the anelastic leaf.

Device (CUDA and Metal): the masked projection (preconditioned conjugate
gradients, the DFT solver as the preconditioner) solves its operator,
closes every wall exactly and leaves the fluid's divergence at the
solver's tolerance; flow past a block keeps the walls shut, the tracer out
of the building and the tracer's mass equal to what the source released.
"""
import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")


def _block(nz=12, ny=24, nx=32):
    solid = np.zeros((nz, ny, nx), bool)
    solid[:5, 9:15, 12:18] = True
    return solid


def _leaf(**kw):
    from woof.core.anelastic.leaf import AnelasticConfig, AnelasticLeaf
    nz = 12
    values = dict(nx=32, ny=24, dx=10.0, dy=10.0, z_w=tuple(np.linspace(0.0, 120.0, nz + 1)),
                  dt=0.5, theta0=tuple(np.full(nz, 300.0)))
    values.update(kw)
    return AnelasticLeaf.build(AnelasticConfig(**values), solid=_block())


@requires_gpu
@pytest.mark.gpu
def test_the_masked_solver_and_its_walls():
    leaf = _leaf()
    m = leaf.projection
    rng = np.random.default_rng(0)
    rhs = cp.asarray(rng.standard_normal(m.solid.shape).astype(np.float32))
    rhs = cp.where(m.fluid, rhs - rhs[m.fluid].mean(), 0.0)
    pi = m.solve(rhs)
    gu, gv, gw = m._grad(pi)
    lm = leaf.poisson.divergence(gu, gv, gw)
    err = float(cp.abs(cp.where(m.fluid, lm - rhs, 0.0)).max() / cp.abs(rhs).max())
    assert err < 1e-4, (err, m.iterations)
    assert m.iterations < 60, m.iterations
    u = cp.asarray(rng.standard_normal(m.solid.shape).astype(np.float32))
    v = cp.asarray(rng.standard_normal(m.solid.shape).astype(np.float32))
    w = cp.asarray(rng.standard_normal((m.solid.shape[0] + 1,) + m.solid.shape[1:]).astype(np.float32))
    w[0] = w[-1] = 0.0
    before = float(cp.abs(leaf.poisson.divergence(u, v, w)).max())
    m.project(u, v, w, 0.5)
    after = float(cp.abs(cp.where(m.fluid, leaf.poisson.divergence(u, v, w), 0.0)).max())
    assert after < 1e-4 * before, (before, after)
    for face, open_ in ((u, m.open_u), (v, m.open_v), (w, m.open_w)):
        assert float(cp.abs(cp.where(open_, 0.0, face)).max()) == 0.0
    print("MASKED", err, m.iterations, after / before)


@requires_gpu
@pytest.mark.gpu
def test_flow_past_a_block_keeps_the_walls_shut_and_the_tracer_out():
    rate = 1e-3
    leaf = _leaf(tracers=1, tracer_sources=((0, 1, 12, 4, rate),))
    m = leaf.projection
    s = leaf.zeros()
    s.u[...] = 2.0
    m.mask(s.u, s.v, s.w)
    steps = 40
    leaf.step(s, n=steps)
    assert bool(cp.isfinite(s.u).all()) and float(cp.abs(s.u).max()) < 10.0
    for face, open_ in ((s.u, m.open_u), (s.v, m.open_v), (s.w, m.open_w)):
        assert float(cp.abs(cp.where(open_, 0.0, face)).max()) == 0.0
    q = s.tracer[0]
    assert float(cp.abs(cp.where(m.solid, q, 0.0)).max()) == 0.0
    vol = (leaf.rho * leaf.dz)[:, None, None] * leaf.cfg.dx * leaf.cfg.dy
    mass = float(cp.sum(q * vol))
    want = rate * float(vol[1, 0, 0]) * steps * leaf.cfg.dt
    assert abs(mass / want - 1.0) < 1e-4, (mass, want)
    div = float(cp.abs(leaf.divergence(s)).max())
    assert div < 1e-4 * 2.0 / leaf.cfg.dx, div
    print("BLOCKFLOW", mass / want - 1.0, div, m.iterations)


@requires_gpu
@pytest.mark.gpu
def test_a_checkpoint_binds_the_obstacles(tmp_path):
    from woof.core.anelastic.leaf import AnelasticLeaf, AnelasticRefused
    leaf = _leaf(tracers=1)
    s = leaf.zeros()
    s.u[...] = 1.0
    leaf.projection.mask(s.u, s.v, s.w)
    leaf.step(s, n=3)
    path = tmp_path / "walls.npz"
    leaf.save(path, s)
    leaf.step(s, n=3)
    resumed = leaf.load(path)
    leaf.step(resumed, n=3)
    for name in ("u", "v", "w", "theta", "tracer"):
        assert np.array_equal(cp.asnumpy(getattr(s, name)).view(np.uint32),
                              cp.asnumpy(getattr(resumed, name)).view(np.uint32)), name
    other = AnelasticLeaf.build(leaf.cfg, solid=np.zeros_like(_block()))
    with pytest.raises(AnelasticRefused, match="other obstacles"):
        other.load(path)
