"""Shallow-water TRiSK stepper: TC2, conservation and the discrete geostrophic mode (G6 groundwork)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sw_trisk as sw  # noqa: E402

pytest.importorskip("netCDF4")
DATA = HERE / "data"


def _mesh(name):
    return sw.load_mesh(DATA / name)


def _tc2_run(name, dt, hours, alpha=0.4):
    m = _mesh(name)
    h, u, f, height = sw.tc2(m, alpha)
    b = 0 * h
    ref = height(m["xyz_c"])
    m0, e0 = sw.mass(m, h), sw.energy(m, h, u, b)
    t0 = time.time()
    h1, u1 = sw.run(m, h, u, b, f, dt, int(hours * 3600 / dt))
    return m, h1, ref, (sw.mass(m, h1) - m0) / m0, (sw.energy(m, h1, u1, b) - e0) / e0, time.time() - t0


def test_edge_normals_and_vorticity_follow_the_conventions():
    m = _mesh("sw_uniform642.nc")
    xp = sw.get_xp()
    c, e = m["cells_on_edge"], m["xyz_e"]
    chord = m["xyz_c"][c[:, 1]] - m["xyz_c"][c[:, 0]]
    n = sw.edge_normal(m)
    cosang = sw.to_host((n * chord).sum(1) / xp.sqrt((chord * chord).sum(1)))
    assert cosang.min() > 0.99
    _, u, f, _ = sw.tc2(m, 0.0)
    zeta = sw.to_host(sw.curl(m, u))
    exact = 2 * (2 * np.pi * m["radius"] / (12 * 86400.0)) / m["radius"] * sw.to_host(m["xyz_v"][:, 2])
    assert np.abs(zeta - exact).max() / np.abs(exact).max() < 0.05


def test_tc2_error_is_small_and_converges():
    out = {}
    for name, dt in (("sw_uniform642.nc", 1800.0), ("sw_uniform2562.nc", 900.0)):
        m, h, ref, dm, de, secs = _tc2_run(name, dt, 24)
        out[name] = sw.l2_error(m, h, ref)
        print(f"TC2 {name}: l2 {out[name][0]:.3e} linf {out[name][1]:.3e} mass {dm:.2e} energy {de:.2e} ({secs:.1f}s)")
    coarse, fine = out["sw_uniform642.nc"][0], out["sw_uniform2562.nc"][0]
    assert coarse < 5e-3 and fine < 2e-3
    assert coarse / fine > 1.5, (coarse, fine)


def test_mass_to_round_off_and_energy_drift_small():
    for name, dt in (("sw_uniform642.nc", 1800.0), ("sw_graded642.nc", 900.0)):
        _, _, _, dm, de, _ = _tc2_run(name, dt, 24)
        print(f"conservation {name}: dmass {dm:.2e} denergy {de:.2e}")
        assert abs(dm) < 1e-12
        assert abs(de) < 1e-7


def test_discrete_geostrophic_mode_is_steady_to_round_off():
    f0 = 1e-4
    depth, g = 1000.0, sw.GRAVITY
    for name in ("sw_uniform642.nc", "sw_graded642.nc"):
        m = _mesh(name)
        xyz = m["xyz_v"]
        psi = 1e6 * (xyz[:, 2] * (1 + 0.4 * xyz[:, 0]) + 0.3 * xyz[:, 0] * xyz[:, 1] * xyz[:, 2] + 0.2 * xyz[:, 1] ** 2 * xyz[:, 0])
        v = m["verts_on_edge"]
        u = -(psi[v[:, 1]] - psi[v[:, 0]]) / m["dv"]
        psi_cell = sw.vertex_to_cell(m, psi)
        h = f0 * psi_cell / g
        f_v = f0 + 0 * psi
        b = 0 * h
        dh, du = sw.tendency(m, h, u, b, f_v, g, linear_depth=depth)
        rel_u = float(abs(du).max()) / (f0 * float(abs(u).max()))
        rel_h = float(abs(dh).max()) * 86400 / depth
        h1, u1 = sw.run(m, h, u, b, f_v, 600.0, 20, g, linear_depth=depth)
        drift = max(float(abs(u1 - u).max()) / float(abs(u).max()), float(abs(h1 - h).max()) / float(abs(h).max()))
        print(f"geostrophic {name}: du/dt {rel_u:.2e} dh/dt {rel_h:.2e} 20-step drift {drift:.2e}")
        assert rel_u < 1e-11 and rel_h < 1e-11 and drift < 1e-11

