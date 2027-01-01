"""The dry anelastic LES leaf (woof.core.anelastic.leaf).

Host: the configuration refusals (exact mode by name).  Device (CUDA, and
Metal through the facade): every stage's winds keep div(rho0 u) at
rounding; theta' is conserved without a surface flux and gains exactly the
surface heat with one; a warm bubble rises, mirror-symmetric.
"""
import numpy as np
import pytest

from conftest import requires_gpu


def _cfg(**kw):
    from woof.core.anelastic.leaf import AnelasticConfig
    nz = 16
    values = dict(nx=24, ny=24, dx=50.0, dy=50.0, z_w=tuple(np.linspace(0.0, 1600.0, nz + 1)),
                  dt=1.0, theta0=tuple(np.full(nz, 300.0)))
    values.update(kw)
    return AnelasticConfig(**values)


def test_exact_mode_refuses_the_leaf_by_name(monkeypatch):
    from woof import correct_mode
    from woof.core.anelastic.leaf import AnelasticRefused
    monkeypatch.setattr(correct_mode, "exact_run", lambda environ=None: True)
    with pytest.raises(AnelasticRefused, match="exact mode"):
        _cfg()


@pytest.mark.parametrize("kw, match", [
    (dict(z_w=(0.0, 10.0)), "at least 2 layers"),
    (dict(theta0=(300.0,)), "one value per layer"),
    (dict(dt=0.0), "dt must be positive"),
    (dict(nx=4), "nx, ny >= 6"),
])
def test_refusals(kw, match):
    from woof.core.anelastic.leaf import AnelasticRefused
    with pytest.raises(AnelasticRefused, match=match):
        _cfg(**kw)


def test_the_base_state_is_hydrostatic():
    from woof.core.anelastic.leaf import base_state
    th, rho, thw, rhow = base_state(_cfg())
    assert np.all(np.diff(rho) < 0) and abs(rho[0] - 1.16) < 0.02
    assert np.allclose(thw, 300.0)


def _bubble(leaf, amplitude=2.0):
    import cupy as cp
    c = leaf.cfg
    s = leaf.zeros()
    x = (np.arange(c.nx) + 0.5) * c.dx
    y = (np.arange(c.ny) + 0.5) * c.dy
    z_w = np.asarray(c.z_w)
    z = 0.5 * (z_w[1:] + z_w[:-1])
    r = np.sqrt(((x[None, None] - x.mean()) / 250.0) ** 2 + ((y[None, :, None] - y.mean()) / 250.0) ** 2
                + ((z[:, None, None] - 400.0) / 250.0) ** 2)
    s.theta = cp.asarray((amplitude * np.cos(0.5 * np.pi * np.minimum(r, 1.0)) ** 2).astype(np.float32))
    return s


@requires_gpu
@pytest.mark.gpu
def test_a_warm_bubble_rises_keeping_the_constraint_and_its_heat():
    import cupy as cp
    from woof.core.anelastic.leaf import AnelasticLeaf
    leaf = AnelasticLeaf.build(_cfg())
    s = _bubble(leaf)
    heat0 = leaf.theta_content(s)
    div = []
    for _ in range(20):
        leaf.step(s)
        div.append(float(cp.abs(leaf.divergence(s)).max()))
    wmax = float(s.w.max())
    scale = wmax / leaf.cfg.dx
    assert wmax > 0.5, wmax
    assert max(div) < 1e-5 * scale, (max(div), scale)
    heat = leaf.theta_content(s)
    assert abs(heat / heat0 - 1.0) < 1e-5, (heat, heat0)
    # The bubble sits on the mirror planes: w stays symmetric in x.
    w = cp.asnumpy(s.w)
    asym = np.abs(w - w[:, :, ::-1]).max() / np.abs(w).max()
    assert asym < 1e-3, asym
    print("BUBBLE", wmax, max(div) / scale, heat / heat0 - 1.0, asym)


@requires_gpu
@pytest.mark.gpu
def test_the_surface_flux_adds_its_heat():
    from woof.core.anelastic.leaf import AnelasticLeaf
    q = 0.2
    leaf = AnelasticLeaf.build(_cfg(surface_heat_flux=q))
    s = _bubble(leaf, amplitude=0.0)
    heat0 = leaf.theta_content(s)
    leaf.step(s, n=10)
    c = leaf.cfg
    want = q * float(leaf.rhow[0]) * c.nx * c.dx * c.ny * c.dy * c.dt * 10
    got = leaf.theta_content(s) - heat0
    assert abs(got / want - 1.0) < 1e-4, (got, want)
    print("SURFACE", got / want)
