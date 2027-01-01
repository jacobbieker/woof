"""The anelastic leaf against the Taylor-Green vortex, and its restart.

The 2-D Taylor-Green vortex, u = U sin(kx) cos(ky), v = -U cos(kx) sin(ky),
w = 0, on every level, is a steady solution of the Euler equations with
div(rho0 u) = 0; under a constant viscosity it keeps its shape and decays
as exp(-2 nu k^2 t).  The leaf holds the shape and the decay rate, and,
inviscid, the kinetic energy.  A checkpoint written half way and restored
continues to the words of the unbroken run.
"""
import numpy as np
import pytest

from conftest import requires_gpu

L = 1000.0
N = 32


def _leaf(viscosity):
    from woof.core.anelastic.leaf import AnelasticConfig, AnelasticLeaf
    nz = 4
    cfg = AnelasticConfig(nx=N, ny=N, dx=L / N, dy=L / N, z_w=tuple(np.linspace(0.0, 400.0, nz + 1)),
                          dt=1.0, theta0=tuple(np.full(nz, 300.0)), viscosity=viscosity)
    return AnelasticLeaf.build(cfg)


def _vortex(leaf, u0=1.0):
    import cupy as cp
    k = 2 * np.pi / L
    xf = np.arange(N) * L / N                 # faces
    xc = (np.arange(N) + 0.5) * L / N         # centres
    nz = leaf.rho.shape[0]
    s = leaf.zeros()
    u = u0 * np.sin(k * xf)[None, :] * np.cos(k * xc)[:, None]          # (y, x)
    v = -u0 * np.cos(k * xc)[None, :] * np.sin(k * xf)[:, None]
    s.u = cp.asarray(np.broadcast_to(u, (nz, N, N)).astype(np.float32).copy())
    s.v = cp.asarray(np.broadcast_to(v, (nz, N, N)).astype(np.float32).copy())
    return s, u


@requires_gpu
@pytest.mark.gpu
def test_taylor_green_decays_at_the_viscous_rate():
    import cupy as cp
    nu = 50.0
    leaf = _leaf(nu)
    s, u_exact = _vortex(leaf)
    steps = 100
    leaf.step(s, n=steps)
    k = 2 * np.pi / L
    # the discrete Laplacian's own rate for the mode on this grid
    kd2 = 2 * (2 - 2 * np.cos(k * L / N)) / (L / N) ** 2
    want = np.exp(-nu * kd2 * steps * leaf.cfg.dt)
    u = cp.asnumpy(s.u)
    amp = float((u * u_exact[None]).sum() / (u_exact[None] ** 2).sum() / u.shape[0])
    shape = float(np.abs(u - amp * u_exact[None]).max())
    assert abs(amp / want - 1.0) < 5e-3, (amp, want)
    assert shape < 5e-3 * amp, shape
    assert float(cp.abs(s.w).max()) < 1e-5
    print("TAYLOR", amp, want, shape)


@requires_gpu
@pytest.mark.gpu
def test_inviscid_taylor_green_keeps_its_energy():
    import cupy as cp
    from dataclasses import replace
    from woof.core.anelastic.leaf import AnelasticLeaf
    leaf = _leaf(0.0)
    leaf = AnelasticLeaf.build(replace(leaf.cfg, sgs=False))
    s, _ = _vortex(leaf)
    e0 = float(cp.sum(s.u ** 2 + s.v ** 2))
    leaf.step(s, n=100)
    e1 = float(cp.sum(s.u ** 2 + s.v ** 2))
    assert abs(e1 / e0 - 1.0) < 1e-3, (e0, e1)
    print("INVISCID", e1 / e0 - 1.0)


@requires_gpu
@pytest.mark.gpu
def test_a_checkpoint_continues_to_the_words_of_the_unbroken_run(tmp_path):
    import cupy as cp
    from dataclasses import replace
    from woof.core.anelastic.leaf import AnelasticLeaf, AnelasticRefused
    leaf = _leaf(0.0)
    leaf = AnelasticLeaf.build(replace(leaf.cfg, surface_heat_flux=0.1))
    whole, _ = _vortex(leaf)
    rng = np.random.default_rng(2)
    whole.theta = cp.asarray((0.1 * rng.standard_normal(whole.theta.shape)).astype(np.float32))
    leaf.step(whole, n=5)
    path = tmp_path / "anelastic.npz"
    leaf.save(path, whole)
    leaf.step(whole, n=5)
    resumed = leaf.load(path)
    leaf.step(resumed, n=5)
    for name in leaf.CHECKPOINT_FIELDS:
        if getattr(whole, name) is None:
            continue
        assert np.array_equal(cp.asnumpy(getattr(whole, name)).view(np.uint32),
                              cp.asnumpy(getattr(resumed, name)).view(np.uint32)), name
    assert resumed.steps == whole.steps == 10 and resumed.time == whole.time
    other = AnelasticLeaf.build(replace(leaf.cfg, surface_heat_flux=0.2))
    with pytest.raises(AnelasticRefused, match="other anelastic settings"):
        other.load(path)
    print("RESTART", whole.steps)
