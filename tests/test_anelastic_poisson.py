"""The anelastic pressure-Poisson solver (woof.core.anelastic.poisson).

Device (CUDA, and Metal through the CuPy facade): the solver inverts its
own operator on a stretched grid with a varying base density; a projection
leaves div(rho0 u) at rounding; against an analytic solution the error
falls by four per halving of the spacing (second order).
"""
import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")


def _grid(nx=32, ny=24, nz=20, top=2000.0, stretch=True):
    s = np.linspace(0.0, 1.0, nz + 1)
    z_w = top * (0.6 * s + 0.4 * s ** 2) if stretch else top * s
    zm = 0.5 * (z_w[1:] + z_w[:-1])
    rho = 1.2 * np.exp(-zm / 8000.0)
    rhow = 1.2 * np.exp(-z_w / 8000.0)
    return z_w, rho, rhow


def _solver(nx=32, ny=24, nz=20, dx=50.0, dy=40.0, **kw):
    from woof.core.anelastic.poisson import AnelasticPoisson
    z_w, rho, rhow = _grid(nx, ny, nz, **kw)
    return AnelasticPoisson.build(nx, ny, dx, dy, z_w, rho, rhow)


@requires_gpu
@pytest.mark.gpu
def test_the_solver_inverts_its_operator():
    s = _solver()
    rng = np.random.default_rng(0)
    pi = rng.standard_normal((s.nz, s.ny, s.nx))
    pi = cp.asarray((pi - pi.mean()).astype(np.float32))
    got = s.solve(s.apply(pi))
    err = float(cp.abs(got - pi).max() / cp.abs(pi).max())
    assert err < 2e-4, err


@requires_gpu
@pytest.mark.gpu
def test_a_projection_leaves_the_divergence_at_rounding():
    s = _solver()
    rng = np.random.default_rng(1)
    u = cp.asarray(rng.standard_normal((s.nz, s.ny, s.nx)).astype(np.float32))
    v = cp.asarray(rng.standard_normal((s.nz, s.ny, s.nx)).astype(np.float32))
    w = cp.asarray(rng.standard_normal((s.nz + 1, s.ny, s.nx)).astype(np.float32))
    w[0] = 0.0
    w[-1] = 0.0
    before = float(cp.abs(s.divergence(u, v, w)).max())
    s.project(u, v, w, dt=0.5)
    after = float(cp.abs(s.divergence(u, v, w)).max())
    assert after < 1e-5 * before, (before, after)
    assert float(cp.abs(w[0]).max()) == 0.0 and float(cp.abs(w[-1]).max()) == 0.0


@requires_gpu
@pytest.mark.gpu
def test_second_order_against_an_analytic_solution():
    """rho0 = 1, pi = cos(2 pi x / Lx) cos(2 pi y / Ly) cos(pi z / H):
    L pi = -k^2 pi; the discrete solution's error falls as spacing^2."""
    from woof.core.anelastic.poisson import AnelasticPoisson
    lx, ly, h = 800.0, 600.0, 400.0
    errors = []
    for n in (16, 32, 64):
        nx, ny, nz = n, n, n // 2
        z_w = np.linspace(0.0, h, nz + 1)
        s = AnelasticPoisson.build(nx, ny, lx / nx, ly / ny, z_w, np.ones(nz), np.ones(nz + 1))
        x = (np.arange(nx) + 0.5) * lx / nx
        y = (np.arange(ny) + 0.5) * ly / ny
        z = 0.5 * (z_w[1:] + z_w[:-1])
        exact = (np.cos(2 * np.pi * x / lx)[None, None, :] * np.cos(2 * np.pi * y / ly)[None, :, None]
                 * np.cos(np.pi * z / h)[:, None, None])
        k2 = (2 * np.pi / lx) ** 2 + (2 * np.pi / ly) ** 2 + (np.pi / h) ** 2
        got = cp.asnumpy(s.solve(cp.asarray((-k2 * exact).astype(np.float32))))
        errors.append(float(np.abs(got - (exact - exact.mean())).max()))
    ratios = [errors[i] / errors[i + 1] for i in range(2)]
    assert all(3.5 < r < 4.5 for r in ratios), (errors, ratios)
    print("POISSON", errors, ratios)
