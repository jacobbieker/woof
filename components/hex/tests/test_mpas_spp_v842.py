"""WRF's spp_pbl on the MPAS-A v8.4.2 suite route (&spp, woof/hex/mpasphys/spp_v842.py).

* the option resolves off by default and on with config_spp_pbl; spp_conv/spp_lsm, a PBL other
  than MYNN, WRF's own spp_* keys in &physics and the RRFS fork route are refused by name;
* a door --physics override lands in the &spp group;
* the pattern is the column route's law (woof.hex.spp.HexSppPatterns) at the owned cells: the
  same words for the same centres, zero in the boundary zone and past nCellsSolve, and a
  restored provider continues word for word;
* the MYNN surface layer's stochastic branch (module_sf_mynn.F rstoch1d) is inert under a zero
  pattern (bit for bit the spp-off call) and moves the fluxes under a nonzero one.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import resolve_namelist
from woof.hex.mpasphys import spp_v842 as mpspp


def _namelist(spp=None, physics=None, backends=None):
    lines = ["&physics", " config_physics_suite='convection_permitting'"]
    lines += [f" {k}={v!r}" for k, v in (physics or {}).items()]
    lines += ["/"]
    if backends:
        lines += ["&hex_mpasphys"] + [f" {k}={v!r}" for k, v in backends.items()] + ["/"]
    if spp is not None:
        lines += ["&spp"] + [f" {k}={'.true.' if v else '.false.'}" for k, v in spp.items()] + ["/"]
    return "\n".join(lines) + "\n"


def test_off_by_default_and_on_with_the_switch():
    assert resolve_namelist(_namelist(), default_backend="hex-cuda").spp is None
    assert resolve_namelist(_namelist(dict(config_spp_pbl=False)), default_backend="hex-cuda").spp is None
    config = resolve_namelist(_namelist(dict(config_spp_pbl=True)), default_backend="hex-cuda")
    assert config.spp.schemes == ("pbl",)
    assert config.receipt()["spp"] == {"schemes": ["pbl"]}
    assert "config_spp_pbl" not in config.options


@pytest.mark.parametrize("spp, physics, match", [
    (dict(config_spp_pbl=True, config_spp_conv=True), None, "no SPP consumer"),
    (dict(config_spp_lsm=True), None, "no SPP consumer"),
    (dict(config_spp_pbl=True), dict(config_pbl_scheme="bl_ysu", config_sfclayer_scheme="sf_monin_obukhov"),
     "needs config_pbl_scheme = 'bl_mynn'"),
    (None, dict(spp_pbl=1), "WRF's &stoch switch"),
])
def test_refusals_name_the_breakage(spp, physics, match):
    with pytest.raises(ValueError, match=match):
        resolve_namelist(_namelist(spp, physics), default_backend="hex-cuda")


def test_unknown_option_and_cpu_pbl_are_refused():
    with pytest.raises(ValueError, match="has no option 'config_spp_mp'"):
        resolve_namelist(_namelist() + "&spp\n config_spp_mp=.true.\n/\n", default_backend="hex-cuda")
    with pytest.raises(ValueError, match="GPU port"):
        resolve_namelist(_namelist(dict(config_spp_pbl=True), backends=dict(config_pbl_backend="native-cpu")),
                         default_backend="hex-cuda")


def test_rrfs_fork_route_refuses_the_group():
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as resolve_rrfs
    base = "&physics\n config_physics_suite='hrrrv5'\n/\n"
    with pytest.raises(ValueError, match="not available on the RRFS fork route"):
        resolve_rrfs(base + "&spp\n config_spp_pbl=.true.\n/\n")


def test_door_override_lands_in_the_group():
    from woof.hex.mpasphys.forecast_v842 import native_route
    arguments = SimpleNamespace(physics_namelist=None, physics_suite="convection_permitting",
                                physics=["config_spp_pbl=true"])
    config, text = native_route(arguments)
    assert config.spp.schemes == ("pbl",)
    assert "&spp" in text


# ---------------------------------------------------------------------------
# on a device
# ---------------------------------------------------------------------------

def _mesh(n, zone=()):
    lat = np.arcsin(1 - 2 * (np.arange(n) + 0.5) / n)
    lon = np.mod(np.arange(n) * (math.pi * (3 - math.sqrt(5))), 2 * math.pi) - math.pi
    mask = np.zeros(n, np.int32)
    mask[list(zone)] = 1
    return SimpleNamespace(arrays=dict(latCell=lat, lonCell=lon, bdyMaskCell=mask),
                           attrs=dict(sphere_radius=6371229.0)), lat, lon, mask


@pytest.mark.gpu
def test_the_pattern_is_the_column_routes_law_at_the_owned_cells():
    cp = pytest.importorskip("cupy")
    from woof.hex.spp import HexSppPatterns
    n, solve, nz = 700, 640, 7
    zone = list(range(20)) + list(range(300, 312))
    mesh, lat, lon, mask = _mesh(n, zone)
    provider = mpspp.MpasSpp(mpspp.SppOptions(), mesh, n_solve=solve, levels=nz,
                             stochastic={"member": 3, "seed": 11})
    reference = HexSppPatterns(("pbl",), latitude_rad=lat[:solve], longitude_rad=lon[:solve],
                               shapes={"pbl": (nz, 1, solve)}, active=mask[:solve] == 0,
                               member=3, seed=11, radius=6371229.0)
    for t in (0.0, 18.0, 36.0):
        got = cp.asnumpy(provider.cells(t, n))
        want = cp.asnumpy(reference.advance(t)["pbl"])
        assert np.array_equal(got[:solve].view(np.uint32), want.view(np.uint32))
        assert not np.any(got[solve:]) and not np.any(got[zone])
        assert np.any(got) and np.max(np.abs(got)) <= np.float32(reference.wrf["pbl"].stddev
                                                                  * reference.wrf["pbl"].cutoff_sigma)
        grid = cp.asnumpy(provider.column_grid(t, solve, nz))
        assert grid.shape == (solve, nz) and np.array_equal(grid, np.repeat(got[:solve, None], nz, axis=1))
    saved = provider.restart_state()
    after = cp.asnumpy(provider.cells(54.0, solve)).copy()
    again = mpspp.MpasSpp(mpspp.SppOptions(), mesh, n_solve=solve, levels=nz,
                          stochastic={"member": 3, "seed": 11})
    again.restore_restart_state(saved)
    assert np.array_equal(cp.asnumpy(again.cells(54.0, solve)).view(np.uint32), after.view(np.uint32))
    assert provider.receipt()["route"] == "mpas_suite"


def _surface_columns(cp, n):
    from woof.hex.mpasphys import sf_mynn_v842 as port
    values = dict(u1d=6.0, v1d=-2.0, t1d=289.0, qv1d=0.009, p1d=96500.0, dz8w1d=48.0, rho1d=1.15,
                  u1d2=7.0, v1d2=-2.5, dz2w1d=52.0, psfcpa=97000.0, chs=0.01, chs2=0.005, cqs2=0.005,
                  cpm=1004.0, pblh=700.0, rmol=0.0, znt=0.08, ust=0.3, mavail=0.4, zol=0.0, mol=0.0,
                  regime=0.0, psim=0.0, psih=0.0, xland=1.0, hfx=0.0, qfx=0.0, tsk=294.0, u10=0.0,
                  v10=0.0, th2=0.0, t2=0.0, q2=0.0, flhc=0.0, flqc=0.0, snowh=0.0, qgh=0.0, qsfc=0.011,
                  lh=0.0, gz1oz0=0.0, wspd=6.0, br=0.0, dx=3000.0, ch=0.01, qcg=0.0, wstar=0.0,
                  qstar=0.0, ustm=0.3, ck=0.0, cka=0.0, cd=0.0, cda=0.0, rstoch1d=0.0)
    packed = cp.empty((len(port.FIELDS), n), cp.float32)
    for i, name in enumerate(port.FIELDS):
        packed[i] = values[name]
    packed[port.FIELDS.index("xland")][n // 2:] = 2.0       # half the columns water
    constants = dict(cp=1004.5, g=9.81, rovcp=0.2857, r=287.0, xlv=2.5e6, svp1=0.6112, svp2=17.67,
                     svp3=29.65, svpt0=273.15, ep1=0.608, ep2=0.622, karman=0.4)
    return port, packed, cp.asarray([constants[k] for k in port.CONSTANTS], cp.float32)


@pytest.mark.gpu
def test_the_surface_layers_stochastic_branch_is_inert_at_zero_and_live_otherwise():
    cp = pytest.importorskip("cupy")
    n = 64
    port, packed, constants = _surface_columns(cp, n)
    off, zero, live = packed.copy(), packed.copy(), packed.copy()
    live[port.FIELDS.index("rstoch1d")] = cp.linspace(-0.4, 0.4, n, dtype=cp.float32)
    port.run_packed(off, constants, itimestep=1, spp_pbl=False)
    port.run_packed(zero, constants, itimestep=1, spp_pbl=True)
    port.run_packed(live, constants, itimestep=1, spp_pbl=True)
    rows = [port.FIELDS.index(name) for name in port.OUTPUTS]
    a, b, c = (cp.asnumpy(x[rows]) for x in (off, zero, live))
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(c))
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    assert not np.array_equal(a.view(np.uint32), c.view(np.uint32))
