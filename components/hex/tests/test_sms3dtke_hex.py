"""SMS-3DTKE (km_opt=5) hex operators (woof/hex/sms3dtke_hex.py).

No MPAS oracle exists (docs/hex-km5.md). These tests check: the hex
operators against the WRF route's km5 kernels on horizontally uniform
columns, where the C-grid averages equal the cell values; the deformation
against the host LES authority; the slope on a regular hexagon; and
conservation, boundedness and positivity of the implicit solves.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from _les_mesh import build_tiny_mesh  # noqa: E402
from woof.core.kernels import get_kernel  # noqa: E402
from woof.hex import les_v841  # noqa: E402
from woof.hex.sms3dtke_hex import Sms3dtkeHex, Sms3dtkeSettings  # noqa: E402

NZ = 24
G = np.float32(9.81)
SLOPE = np.float32(0.05)


@pytest.fixture(scope="module")
def mesh():
    return build_tiny_mesh(2)


@pytest.fixture(scope="module")
def geom(mesh):
    return les_v841.les_geometry_from_mesh(mesh, dtype=np.float32)


def _angle_edge(a):
    """Edge-normal angle from local east (MPAS angleEdge) on the tiny sphere."""
    x = np.c_[a["xCell"], a["yCell"], a["zCell"]]
    m = np.c_[a["xEdge"], a["yEdge"], a["zEdge"]]
    m = m / np.linalg.norm(m, axis=1)[:, None]
    n = x[a["cellsOnEdge"][:, 1]] - x[a["cellsOnEdge"][:, 0]]
    n -= (n * m).sum(axis=1)[:, None] * m
    lat, lon = np.arcsin(m[:, 2]), np.arctan2(m[:, 1], m[:, 0])
    east = np.c_[-np.sin(lon), np.cos(lon), np.zeros_like(lon)]
    north = np.c_[-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    return np.arctan2((n * north).sum(axis=1), (n * east).sum(axis=1))


def _ops(mesh, geom, settings=None):
    a = dict(mesh.arrays)
    a.setdefault("angleEdge", _angle_edge(a))
    return Sms3dtkeHex(
        cells_on_edge=a["cellsOnEdge"], edges_on_cell=a["edgesOnCell"],
        n_edges_on_cell=a["nEdgesOnCell"], dc_edge=a["dcEdge"], dv_edge=a["dvEdge"],
        area_cell=a["areaCell"], angle_edge=a["angleEdge"], coef_c2=geom.coef_c2,
        coef_s2=geom.coef_s2, coef_cs=geom.coef_cs, coef_c=geom.coef_c, coef_s=geom.coef_s,
        scale_del2=geom.scale_del2, nz=NZ, settings=settings)


def _d(x):
    return cp.asarray(np.ascontiguousarray(np.asarray(x, dtype=np.float32)))


def _h(x):
    return cp.asnumpy(x)


def _column(nc, *, rng, uniform=True):
    """A convective column: well mixed to ~1 km, stable above."""
    dz = np.linspace(40.0, 300.0, NZ)
    zgrid = np.concatenate([[0.0], np.cumsum(dz)])
    zmid = 0.5 * (zgrid[1:] + zgrid[:-1])
    theta = 300.0 + np.where(zmid < 1000.0, 0.0, 0.004 * (zmid - 1000.0))
    qv = 0.012 * np.exp(-zmid / 2000.0)
    u = 4.0 + 0.004 * zmid
    v = -1.0 + 0.001 * zmid
    tke = 0.6 * np.exp(-zmid / 800.0) + 0.01
    rho = 1.2 * np.exp(-zmid / 8500.0)
    def plane(x, nlev):
        out = np.repeat(np.asarray(x, np.float64)[:, None], nc, axis=1)
        if not uniform and nlev == NZ:
            out = out * (1.0 + 0.01 * rng.standard_normal((nlev, nc)))
        return out
    return dict(zgrid=np.repeat(zgrid[:, None], nc, axis=1), theta=plane(theta, NZ), qv=plane(qv, NZ),
                u=plane(u, NZ), v=plane(v, NZ), tke=plane(tke, NZ), rho=plane(rho, NZ))


# --------------------------------------------------------------------------
# WRF-route kernels on a horizontally uniform periodic grid
# --------------------------------------------------------------------------
def _wrf_bounds(nz, ny, nx):
    return tuple(np.int32(x) for x in (nz, ny, nx, 0, nx, 0, ny))


def _wrf_grid(nx, ny, levels):
    return ((nx + 127) // 128, ny, levels), (128, 1, 1)


def _tile(x, ny, nx):
    x = np.asarray(x, np.float32)
    return cp.asarray(np.ascontiguousarray(np.broadcast_to(x.reshape(x.shape + (1, 1)), x.shape + (ny, nx))))


def test_coefficients_and_tke_source_match_wrf_on_uniform_columns(mesh, geom):
    rng = np.random.default_rng(0)
    nc = mesh.arrays["nEdgesOnCell"].size
    col = _column(nc, rng=rng)
    ops = _ops(mesh, geom)
    area = float(np.asarray(mesh.arrays["areaCell"], np.float64).mean())
    # Uniform cell length: the WRF grid has dx = dy = sqrt(area).
    ops.msft[...] = cp.float32(1.0 / np.sqrt(area))
    dx = np.float32(np.sqrt(area))
    ws = ops.ws
    zg = col["zgrid"][:, 0]
    rdzw = (1.0 / np.diff(zg)).astype(np.float32)
    zmid = 0.5 * (zg[1:] + zg[:-1])
    rdz = np.zeros(NZ + 1, np.float32)
    rdz[0] = 2 * rdzw[0]
    rdz[1:NZ] = 1.0 / np.diff(zmid)
    prof = dict(theta=col["theta"][:, 0], tke=col["tke"][:, 0], grad=np.gradient(col["theta"][:, 0], zmid),
                dlk=np.full(NZ, 80.0), d11=np.full(NZ, 2e-4), d22=np.full(NZ, -1e-4),
                d12=np.full(NZ, 3e-4), d33=np.full(NZ, 1e-4),
                d13=np.r_[np.linspace(6e-3, 1e-3, NZ), 0.0], d23=np.r_[np.linspace(-2e-3, 1e-3, NZ), 0.0],
                bn2=np.where(zmid < 1000, -1e-5, 1.3e-4))
    nlflux = np.zeros(NZ + 1, np.float32)
    nlflux[:6] = np.linspace(0.02, 0.0, 6)
    hpbl, ust, hfx, rho_zz = 1000.0, 0.35, 150.0, 1.1
    # Hex.
    for name in ("theta", "grad", "dlk", "d11", "d22", "d12", "d33", "d13", "d23"):
        x = np.asarray(prof[name])
        ws[name][:x.size] = _d(np.repeat(x[:, None], nc, axis=1))
    ws["rdzw"][:NZ] = _d(np.repeat(rdzw[:, None], nc, axis=1))
    ws["rdz"][...] = _d(np.repeat(rdz[:, None], nc, axis=1))
    ws["slope"].fill(SLOPE)  # a uniform tilt: WRF's face average equals the hex magnitude
    ws["hpbl"].fill(hpbl)
    ws["hfx"].fill(hfx)
    ws["nlflux"][...] = _d(np.repeat(nlflux[:, None], nc, axis=1))
    ws["qv"][:NZ] = _d(col["qv"])
    ws["rho"][:NZ] = _d(col["rho"])
    tke = _d(col["tke"])
    ops.coefficients(tke=tke)
    ucell, vcell = _d(col["u"]), _d(col["v"])
    tend = cp.zeros((NZ, nc), cp.float32)
    ops.tke_source(tke=tke, bn2=_d(np.repeat(prof["bn2"][:, None], nc, axis=1)), ucell=ucell,
                   vcell=vcell, rho_zz=cp.full((NZ, nc), rho_zz, cp.float32),
                   ust=cp.full(nc, ust, cp.float32), tend=tend, dt=10.0)
    # WRF on a 3 x 3 periodic grid of the same column.
    ny = nx = 3
    def full(x):
        return _tile(np.concatenate([np.asarray(x, np.float32), [0]]) if len(x) == NZ else x, ny, nx)

    def mass(x):
        return _tile(x, ny, nx)

    out = {n: cp.zeros((NZ, ny, nx), cp.float32) for n in ("kmh", "khh", "kmv", "khv", "meso")}
    msft = cp.ones((ny, nx), cp.float32)
    zx = cp.full((NZ + 1, ny, nx + 1), SLOPE, cp.float32)
    zy = cp.zeros((NZ + 1, ny + 1, nx), cp.float32)
    hp = cp.full((ny, nx), hpbl, cp.float32)
    get_kernel("km5", "km5_coefficients")(*_wrf_grid(nx, ny, NZ), (
        full(prof["theta"]), full(col["tke"][:, 0]), full(prof["grad"]), full(rdzw),
        mass(prof["d11"]), mass(prof["d22"]), mass(prof["d12"]), zx, zy, msft, msft, hp,
        full(prof["dlk"]), out["kmh"], out["khh"], out["kmv"], out["khv"], out["meso"],
        dx, dx, np.float32(0.25), np.float32(0.15), np.float32(1 / 3), np.float32(0),
        np.int32(nx + 1), np.int32(ny), np.int32(nx), np.int32(ny + 1)) + _wrf_bounds(NZ, ny, nx))
    for hex_name, wrf_name in (("kmh", "kmh"), ("khh", "khh"), ("kmv", "kmv"), ("khv", "khv"),
                               ("kmv_meso", "meso")):
        np.testing.assert_allclose(_h(ws[hex_name]), np.repeat(_h(out[wrf_name])[:, :1, 0], nc, axis=1),
                                   rtol=2e-5, atol=1e-7, err_msg=hex_name)
    # tke_rhs: d13/d23 on w-planes, horizontally uniform, so WRF's four faces are the cell value.
    u = _tile(np.full(NZ, 0, np.float32), ny, nx + 1)
    u[...] = cp.asarray(np.asarray(col["u"][:, 0], np.float32))[:, None, None]
    v = cp.zeros((NZ, ny + 1, nx), cp.float32)
    v[...] = cp.asarray(np.asarray(col["v"][:, 0], np.float32))[:, None, None]
    rtke = cp.zeros((NZ, ny, nx), cp.float32)
    l_diss = cp.zeros((NZ + 1, ny, nx), cp.float32)
    get_kernel("km5", "km5_tke_source")(*_wrf_grid(nx, ny, NZ), (
        full(prof["theta"]), full(col["tke"][:, 0]), mass(prof["bn2"]), mass(prof["d11"]),
        mass(prof["d22"]), mass(prof["d33"]), mass(prof["d12"]), full(prof["d13"]),
        full(prof["d23"]), u, v, out["kmh"], out["kmv"], out["khv"],
        cp.full((ny, nx), rho_zz, cp.float32), cp.ones(NZ, cp.float32), cp.zeros(NZ, cp.float32),
        full(rdzw), msft, msft, cp.full((ny, nx), ust, cp.float32), cp.full((ny, nx), hfx, cp.float32),
        full(col["qv"][:, 0]), full(col["rho"][:, 0]), _tile(nlflux, ny, nx), hp, full(prof["dlk"]),
        l_diss, rtke, dx, dx, np.float32(10), np.float32(0.15), np.float32(0), np.float32(0),
        np.int32(1), np.int32(nx + 1), np.int32(ny), np.int32(nx), np.int32(ny + 1))
        + _wrf_bounds(NZ, ny, nx))
    np.testing.assert_allclose(_h(tend), np.repeat(_h(rtke)[:, :1, 0], nc, axis=1), rtol=2e-5, atol=1e-9)
    np.testing.assert_allclose(_h(ws["l_diss"][:NZ]), np.repeat(_h(l_diss)[:NZ, :1, 0], nc, axis=1),
                               rtol=2e-5)


def _wrf_implicit_scalar(kind, var, k, rho, rdz, nlflux, l_diss, qv, theta, hfx, qfx, mu,
                         rdzw_zeta, fz, dt):
    ny = nx = 1
    def t(x):
        return _tile(x, ny, nx)

    tend = cp.zeros((NZ, ny, nx), cp.float32)
    q = cp.zeros((NZ + 1, ny, nx), cp.float32)
    s = cp.zeros_like(q)
    dnw = (-G / np.asarray(rdzw_zeta, np.float32)).astype(np.float32)
    get_kernel("km5", "km5_implicit_scalar")(*_wrf_grid(nx, ny, 1), (
        t(var), tend, cp.zeros(NZ, cp.float32), t(k), t(rho), cp.full((ny, nx), mu, cp.float32),
        cp.ones(NZ, cp.float32), cp.zeros(NZ, cp.float32), _d(fz[0]), _d(fz[1]), _d(dnw), t(rdz),
        t(nlflux), t(l_diss), t(qv), t(theta), cp.full((ny, nx), hfx, cp.float32),
        cp.full((ny, nx), qfx, cp.float32), q, s, np.float32(dt), np.float32(461.6) / np.float32(287.0),
        np.int32(kind), np.int32(0), np.int32(1)) + _wrf_bounds(NZ, ny, nx))
    return _h(tend)[:, 0, 0]


@pytest.mark.parametrize("kind", [0, 1, 2, 3])
def test_implicit_scalar_matches_wrf_for_the_same_rho_dz(mesh, geom, kind):
    rng = np.random.default_rng(1)
    nc = mesh.arrays["nEdgesOnCell"].size
    col = _column(nc, rng=rng)
    ops = _ops(mesh, geom)
    ws = ops.ws
    zg = col["zgrid"][:, 0]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    rdz = np.zeros(NZ + 1, np.float32)
    rdz[0] = 2.0 / (zg[1] - zg[0])
    rdz[1:NZ] = 1.0 / np.diff(zmid)
    rdzw_zeta = (1.0 / np.diff(zg)).astype(np.float32)
    kprof = np.concatenate([40.0 * np.sin(np.pi * np.minimum(zmid, 1200) / 1200.0) + 0.1, [0]])
    nlflux = np.zeros(NZ + 1, np.float32)
    nlflux[:6] = np.linspace(0.03, 0.0, 6)
    l_diss = np.concatenate([np.linspace(20, 200, NZ), [0]])
    var = {0: col["qv"][:, 0] * 0.1, 1: col["qv"][:, 0], 2: col["theta"][:, 0] * (1 + 1.608 * col["qv"][:, 0]),
           3: col["tke"][:, 0]}[kind]
    def full(x):
        return np.concatenate([np.asarray(x, np.float32), [0]])

    mu, hfx, qfx, dt = 1.05, 200.0, 1.2e-4, 30.0
    fzm = np.linspace(0.35, 0.65, NZ).astype(np.float32)
    fz = (fzm, (1 - fzm).astype(np.float32))
    def rep(x):
        return _d(np.repeat(np.asarray(x, np.float32)[:, None], nc, axis=1))

    ws["rho"][...] = rep(full(col["rho"][:, 0]))
    ws["rdz"][...] = rep(rdz)
    ws["nlflux"][...] = rep(nlflux)
    ws["l_diss"][...] = rep(l_diss)
    ws["qv"][...] = rep(full(col["qv"][:, 0]))
    ws["theta"][...] = rep(full(col["theta"][:, 0]))
    ws["kmv" if kind == 3 else "khv"][...] = rep(kprof[:NZ])
    ws["hfx"].fill(hfx)
    tend = cp.zeros((NZ, nc), cp.float32)
    ops.implicit_scalar(rep(var), tend, kind=kind, rho_zz=cp.full((NZ, nc), mu, cp.float32),
                        rdzw_zeta=_d(rdzw_zeta), fzm=_d(fz[0]), fzp=_d(fz[1]),
                        qfx=cp.full(nc, qfx, cp.float32), dt=dt)
    expected = _wrf_implicit_scalar(kind, full(var), kprof, full(col["rho"][:, 0]), rdz, nlflux, l_diss,
                                    full(col["qv"][:, 0]), full(col["theta"][:, 0]), hfx, qfx, mu,
                                    rdzw_zeta, fz, dt)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(_h(tend), np.repeat(expected[:, None], nc, axis=1), rtol=1e-4,
                               atol=1e-5 * scale)


def test_implicit_u_is_the_normal_projection_of_wrf_u_and_v(mesh, geom):
    rng = np.random.default_rng(2)
    a = mesh.arrays
    nc, ne = a["nEdgesOnCell"].size, a["cellsOnEdge"].shape[0]
    col = _column(nc, rng=rng)
    ops = _ops(mesh, geom)
    ws = ops.ws
    zg = col["zgrid"][:, 0]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    rdz = np.zeros(NZ + 1, np.float32)
    rdz[0] = 2.0 / (zg[1] - zg[0])
    rdz[1:NZ] = 1.0 / np.diff(zmid)
    rdzw_zeta = (1.0 / np.diff(zg)).astype(np.float32)
    kv = 30.0 * np.exp(-zmid / 700.0) + 0.5
    meso = 10.0 * np.exp(-zmid / 900.0)
    def rep(x):
        return _d(np.repeat(np.asarray(x, np.float32)[:, None], nc, axis=1))

    def full(x):
        return np.concatenate([np.asarray(x, np.float32), [0]])

    ws["kmv"][...] = rep(kv)
    ws["kmv_meso"][...] = rep(meso)
    ws["rho"][...] = rep(full(col["rho"][:, 0]))
    ws["rdz"][...] = rep(rdz)
    gamu, gamv, ust, mu, dt = 2e-4, -1e-4, 0.4, 1.05, 20.0
    ws["gamu"].fill(gamu)
    ws["gamv"].fill(gamv)
    U, V = col["u"][:, 0], col["v"][:, 0]
    ang = np.asarray(a.get("angleEdge", _angle_edge(a)), np.float64)
    un = U[:, None] * np.cos(ang)[None] + V[:, None] * np.sin(ang)[None]
    vt = -U[:, None] * np.sin(ang)[None] + V[:, None] * np.cos(ang)[None]
    tend = cp.zeros((NZ, ne), cp.float32)
    fz = (np.full(NZ, 0.5, np.float32), np.full(NZ, 0.5, np.float32))
    ops.implicit_u(_d(un), _d(vt), tend, rho_edge=cp.full((NZ, ne), mu, cp.float32),
                   rdzw_zeta=_d(rdzw_zeta), fzm=_d(fz[0]), fzp=_d(fz[1]),
                   ust=cp.full(nc, ust, cp.float32), dt=dt)
    # WRF on a 3 x 3 periodic grid of the same column.
    ny = nx = 3
    def t(x):
        return _tile(x, ny, nx)

    u = cp.zeros((NZ, ny, nx + 1), cp.float32)
    u[...] = cp.asarray(U.astype(np.float32))[:, None, None]
    v = cp.zeros((NZ, ny + 1, nx), cp.float32)
    v[...] = cp.asarray(V.astype(np.float32))[:, None, None]
    out = []
    for component, (field, gamma) in enumerate(((u, gamu), (v, gamv))):
        rt = cp.zeros_like(field)
        q = cp.zeros((NZ + 1, ny, nx), cp.float32)
        get_kernel("km5", "km5_implicit_momentum")(*_wrf_grid(nx, ny, 1), (
            u, v, rt, t(kv), t(meso), t(full(col["rho"][:, 0])), t(rdz), cp.full((ny, nx), mu, cp.float32),
            cp.full((ny, nx), ust, cp.float32), cp.full((ny, nx), gamma, cp.float32), _d(fz[0]), _d(fz[1]),
            _d(-G / rdzw_zeta), cp.ones(NZ, cp.float32), cp.zeros(NZ, cp.float32), q, cp.zeros_like(q),
            np.float32(dt), np.int32(component), np.int32(nx + 1), np.int32(ny), np.int32(nx),
            np.int32(ny + 1)) + _wrf_bounds(NZ, ny, nx))
        out.append(_h(rt)[:, 1, 1])
    # Linear in (var, gamma) with the same coefficients, so the normal row is the projection,
    # except the surface stress, whose speed is the same |V| in both.
    expected = out[0][:, None] * np.cos(ang)[None] + out[1][:, None] * np.sin(ang)[None]
    # The tendency is rho (u' - u)/dt: float32 cancellation bounds the error by a few ulp of u.
    atol = 16 * np.finfo(np.float32).eps * np.abs(un).max() * mu / dt
    np.testing.assert_allclose(_h(tend), expected, rtol=1e-4, atol=atol)


# --------------------------------------------------------------------------
# Operators on the mesh
# --------------------------------------------------------------------------
def test_deformation_matches_the_host_les_authority(mesh, geom):
    rng = np.random.default_rng(3)
    a = mesh.arrays
    nc, ne = a["nEdgesOnCell"].size, a["cellsOnEdge"].shape[0]
    ops = _ops(mesh, geom)
    zgrid = np.repeat((np.arange(NZ + 1) * 50.0)[:, None], nc, axis=1).astype(np.float32)
    zgrid += rng.uniform(0, 5, size=zgrid.shape).astype(np.float32) * (np.arange(NZ + 1)[:, None] > 0)
    def f(*s):
        return rng.standard_normal(s).astype(np.float32)

    u, v, w, uc, vc = f(NZ, ne), f(NZ, ne), f(NZ + 1, nc), f(NZ, nc), f(NZ, nc)
    ops.deformation(u=_d(u), v=_d(v), w=_d(w), ucell=_d(uc), vcell=_d(vc), zgrid=_d(zgrid))
    ref = les_v841._strain_tensor(geom, u, v, uc, vc, w, zgrid)
    for name, expected in zip(("d11", "d22", "d33", "d12"), ref):
        np.testing.assert_allclose(_h(ops.ws[name]), expected, rtol=1e-4,
                                   atol=1e-5 * np.abs(expected).max(), err_msg=name)
    # d13/d23 live on w-planes: with no vertical shear the authority's mass level k reads w on plane k.
    zero = np.zeros_like(uc)
    ops.deformation(u=_d(u), v=_d(v), w=_d(w), ucell=_d(zero), vcell=_d(zero), zgrid=_d(zgrid))
    ref = les_v841._strain_tensor(geom, u, v, zero, zero, w, zgrid)
    for name, expected in (("d13", ref[4]), ("d23", ref[5])):
        got = _h(ops.ws[name])
        np.testing.assert_allclose(got[1:NZ], expected[1:NZ], rtol=1e-4, atol=1e-5 * np.abs(expected).max(),
                                   err_msg=name)
        assert np.all(got[0] == 0) and np.all(got[NZ] == 0)
    # du/dz on the plane between the two mass levels, exact for a linear profile.
    zmid = 0.5 * (zgrid[1:] + zgrid[:-1])
    ops.deformation(u=_d(u), v=_d(v), w=cp.zeros((NZ + 1, nc), cp.float32), ucell=_d(0.01 * zmid),
                    vcell=_d(-0.003 * zmid), zgrid=_d(zgrid))
    np.testing.assert_allclose(_h(ops.ws["d13"])[1:NZ], 0.01, rtol=1e-4)
    np.testing.assert_allclose(_h(ops.ws["d23"])[1:NZ], -0.003, rtol=1e-4)


def test_prep_extrapolates_theta_to_both_ends_and_forms_the_metrics(mesh, geom):
    nc = mesh.arrays["nEdgesOnCell"].size
    ops = _ops(mesh, geom)
    col = _column(nc, rng=np.random.default_rng(10))
    zg = col["zgrid"]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    theta = (300.0 + 0.01 * zmid).astype(np.float32)
    qv = col["qv"].astype(np.float32)
    zz = np.full((NZ, nc), 1.1, np.float32)
    ops.prepare(theta_m=_d(theta * (1 + (461.6 / 287.0) * qv)), qv=_d(qv), rho_zz=_d(col["rho"]), zz=_d(zz),
                zgrid=_d(zg), ucell=_d(col["u"]), vcell=_d(col["v"]))
    ws = ops.ws
    np.testing.assert_allclose(_h(ws["theta"])[:NZ], theta, rtol=2e-6)
    np.testing.assert_allclose(_h(ws["t8w"])[0], 300.0 + 0.01 * zg[0], rtol=2e-6)
    np.testing.assert_allclose(_h(ws["t8w"])[NZ], 300.0 + 0.01 * zg[NZ], rtol=2e-6)
    np.testing.assert_allclose(_h(ws["rho"])[:NZ], col["rho"] * 1.1, rtol=2e-6)
    np.testing.assert_allclose(_h(ws["rdzw"])[:NZ], 1.0 / np.diff(zg, axis=0), rtol=2e-6)
    np.testing.assert_allclose(_h(ws["rdz"])[1:NZ], 1.0 / np.diff(zmid, axis=0), rtol=2e-5)


def test_implicit_w_matches_wrf_for_the_same_rho_dz(mesh, geom):
    nc = mesh.arrays["nEdgesOnCell"].size
    ops = _ops(mesh, geom)
    col = _column(nc, rng=np.random.default_rng(11))
    zg = col["zgrid"][:, 0]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    rdzw = (1.0 / np.diff(zg)).astype(np.float32)
    rdzu = np.zeros(NZ + 1, np.float32)
    rdzu[1:NZ] = 1.0 / np.diff(zmid)
    fzm = np.linspace(0.35, 0.65, NZ + 1).astype(np.float32)
    fzp = (1 - fzm).astype(np.float32)
    kmh = (30.0 * np.sin(np.pi * np.minimum(zmid, 1500) / 1500.0) + 0.5).astype(np.float32)
    wv = np.r_[0.0, 0.4 * np.sin(np.pi * zg[1:NZ] / zg[NZ]), 0.0].astype(np.float32)
    mu, dt = 1.05, 15.0
    def rep(x):
        return _d(np.repeat(np.asarray(x, np.float32)[:, None], nc, axis=1))

    ops.ws["kmh"][...] = rep(kmh)
    ops.ws["rho"][:NZ] = rep(col["rho"][:, 0])
    ops.ws["rdzw"][:NZ] = rep(rdzw)
    tend = cp.zeros((NZ + 1, nc), cp.float32)
    ops.implicit_w(rep(wv), tend, rho_zz=cp.full((NZ, nc), mu, cp.float32), rdzu_zeta=_d(rdzu),
                   fzm=_d(fzm), fzp=_d(fzp), dt=dt)
    ny = nx = 1
    full = np.r_[col["rho"][:, 0], 0.0]
    expected = cp.zeros((NZ + 1, ny, nx), cp.float32)
    dn = np.zeros(NZ + 1, np.float32)
    dn[1:NZ] = -G / rdzu[1:NZ]
    get_kernel("km5", "km5_implicit_w")(*_wrf_grid(nx, ny, 1), (
        _tile(wv, ny, nx), expected, _tile(np.r_[kmh, 0.0], ny, nx), _tile(full, ny, nx),
        _tile(np.r_[rdzw, 0.0], ny, nx), _d(dn), cp.full((ny, nx), mu, cp.float32),
        cp.ones(NZ + 1, cp.float32), cp.zeros(NZ + 1, cp.float32),
        cp.zeros((NZ + 1, ny, nx), cp.float32), cp.zeros((NZ + 1, ny, nx), cp.float32), np.float32(dt))
        + _wrf_bounds(NZ, ny, nx))
    expected = _h(expected)[:, 0, 0]
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(_h(tend), np.repeat(expected[:, None], nc, axis=1), rtol=1e-4,
                               atol=1e-5 * np.abs(expected).max())
    # Height-varying rho_zz: the w-level coupling is fzm rho_zz(k) + fzp rho_zz(k-1).
    rzz = 1.0 + 0.3 * (-1.0) ** np.arange(NZ)
    kr = kmh.astype(np.float64) * col["rho"][:, 0]

    def reference(rzw):
        n = NZ - 1
        m = np.zeros((n, n))
        for i, k in enumerate(range(1, NZ)):
            rz = rdzu[k] / rzw[k]
            lo, hi = rz * rdzw[k - 1] * kr[k - 1] * dt, rz * rdzw[k] * kr[k] * dt
            m[i, i] = 1 + lo + hi
            if i > 0:
                m[i, i - 1] = -lo
            if i < n - 1:
                m[i, i + 1] = -hi
        out = np.zeros(NZ + 1)
        out[1:NZ] = rzw[1:NZ] * (np.linalg.solve(m, wv[1:NZ].astype(np.float64)) - wv[1:NZ]) / dt
        return out

    ref = reference(np.r_[0.0, fzm[1:NZ] * rzz[1:] + fzp[1:NZ] * rzz[:-1], 0.0])
    swapped = reference(np.r_[0.0, fzp[1:NZ] * rzz[1:] + fzm[1:NZ] * rzz[:-1], 0.0])
    tend = cp.zeros((NZ + 1, nc), cp.float32)
    ops.implicit_w(rep(wv), tend, rho_zz=rep(rzz), rdzu_zeta=_d(rdzu), fzm=_d(fzm), fzp=_d(fzp), dt=dt)
    got = _h(tend)[:, 0]
    # float32 x_new - x cancels where the tendency is small: the tolerance is on the column maximum.
    atol = 5e-4 * np.abs(ref).max()
    np.testing.assert_allclose(_h(tend), np.repeat(ref[:, None], nc, axis=1), rtol=1e-4, atol=atol)
    assert np.abs(got - swapped).max() > 20 * atol  # the weights' order is visible


def test_closed_mesh_and_edge_sign(mesh, geom):
    a = dict(mesh.arrays)
    a.setdefault("angleEdge", _angle_edge(a))
    ops = _ops(mesh, geom)
    coe, eoc, nec = a["cellsOnEdge"], a["edgesOnCell"], a["nEdgesOnCell"]
    sign = _h(ops.edge_sign)
    for c in range(nec.size):
        for s in range(nec[c]):
            assert sign[c, s] == (1.0 if coe[eoc[c, s], 0] == c else -1.0)
        assert np.all(sign[c, nec[c]:] == 0)
    open_mesh = SimpleNamespace(arrays={**a, "cellsOnEdge": np.where(
        np.arange(coe.shape[0])[:, None] == eoc[0, 0], np.array([[0, -1]]), coe)})
    with pytest.raises(ValueError, match="closed"):
        _ops(open_mesh, geom)


def test_horizontal_scalar_is_the_mpas_del2_form_and_conserves(mesh, geom):
    a = mesh.arrays
    nc, ne = a["nEdgesOnCell"].size, a["cellsOnEdge"].shape[0]
    ops = _ops(mesh, geom)
    rng = np.random.default_rng(12)
    var = rng.uniform(0, 1, size=(NZ, nc)).astype(np.float32)
    kmh = rng.uniform(1, 50, size=(NZ, nc)).astype(np.float32)
    rho_edge = rng.uniform(0.8, 1.2, size=(NZ, ne)).astype(np.float32)
    ops.ws["kmh"][...] = _d(kmh)
    tend = cp.zeros((NZ, nc), cp.float32)
    ops.horizontal_scalar(_d(var), tend, rho_edge=_d(rho_edge), factor=3.0)
    coe, dv, dc = a["cellsOnEdge"], np.asarray(a["dvEdge"], np.float64), np.asarray(a["dcEdge"], np.float64)
    scale = np.asarray(geom.scale_del2, np.float64)
    flux = (dv / dc * scale)[None, :] * rho_edge * 0.5 * (kmh[:, coe[:, 0]] + kmh[:, coe[:, 1]]) \
        * (var[:, coe[:, 1]] - var[:, coe[:, 0]])
    expected = np.zeros((NZ, nc))
    np.add.at(expected.T, coe[:, 0], flux.T)
    np.add.at(expected.T, coe[:, 1], -flux.T)
    expected *= 3.0 / np.asarray(a["areaCell"], np.float64)[None, :]
    np.testing.assert_allclose(_h(tend), expected, rtol=1e-4, atol=1e-6 * np.abs(expected).max())
    budget = (_h(tend).astype(np.float64) * np.asarray(a["areaCell"], np.float64)[None, :]).sum(axis=1)
    assert np.all(np.abs(budget) < 1e-4 * (np.abs(expected) * np.asarray(a["areaCell"])[None, :]).sum(axis=1))


def test_slope_is_exact_for_a_plane_on_a_regular_hexagon():
    # Seven cells: a centre and six neighbours at 60 degree steps, d apart.
    d, ax, ay = 900.0, 0.03, -0.05
    ang = np.arange(6) * np.pi / 3
    xy = np.vstack([[0, 0], d * np.c_[np.cos(ang), np.sin(ang)]])
    cells_on_edge = np.c_[np.zeros(6, int), np.arange(1, 7)]
    eoc = np.zeros((7, 6), int)
    eoc[0] = np.arange(6)
    nec = np.r_[6, np.ones(6, int)]
    zeros = np.zeros((7, 6))
    ops = Sms3dtkeHex(cells_on_edge=cells_on_edge, edges_on_cell=eoc, n_edges_on_cell=nec,
                      dc_edge=np.full(6, d), dv_edge=np.full(6, d / np.sqrt(3)),
                      area_cell=np.full(7, np.sqrt(3) / 2 * d * d), angle_edge=ang,
                      coef_c2=zeros, coef_s2=zeros, coef_cs=zeros, coef_c=zeros, coef_s=zeros,
                      scale_del2=np.ones(6), nz=3)
    zgrid = np.stack([k * 100.0 + 50.0 + ax * xy[:, 0] + ay * xy[:, 1] for k in range(4)])
    ops.deformation(u=cp.zeros((3, 6), cp.float32), v=cp.zeros((3, 6), cp.float32),
                    w=cp.zeros((4, 7), cp.float32), ucell=cp.zeros((3, 7), cp.float32),
                    vcell=cp.zeros((3, 7), cp.float32), zgrid=_d(zgrid))
    np.testing.assert_allclose(_h(ops.ws["slope"])[:, 0], np.hypot(ax, ay), rtol=2e-6)


def _solve_setup(mesh, geom, rng):
    nc = mesh.arrays["nEdgesOnCell"].size
    ops = _ops(mesh, geom)
    col = _column(nc, rng=rng, uniform=False)
    ops.prepare(theta_m=_d(col["theta"]), qv=_d(col["qv"]), rho_zz=_d(col["rho"]),
                zz=cp.ones((NZ, nc), cp.float32), zgrid=_d(col["zgrid"]), ucell=_d(col["u"]),
                vcell=_d(col["v"]))
    ops.ws["khv"][...] = _d(rng.uniform(0.1, 80.0, size=(NZ, nc)))
    ops.ws["kmv"][...] = _d(rng.uniform(0.1, 80.0, size=(NZ, nc)))
    ops.ws["l_diss"][:NZ] = _d(rng.uniform(5, 300, size=(NZ, nc)))
    # WRF leaves the top mass level out of the solve; close its lower face.
    for name in ("khv", "kmv"):
        ops.ws[name][NZ - 2:] = 0
    rdzw_zeta = 1.0 / np.diff(col["zgrid"][:, 0])
    return ops, col, nc, rdzw_zeta


def test_vapour_solve_conserves_the_column_with_a_surface_flux(mesh, geom):
    ops, col, nc, rdzw_zeta = _solve_setup(mesh, geom, np.random.default_rng(4))
    qfx = np.float32(2.0e-4)
    tend = cp.zeros((NZ, nc), cp.float32)
    half = _d(np.full(NZ, 0.5))
    ops.implicit_scalar(_d(col["qv"]), tend, kind=1, rho_zz=_d(col["rho"]), rdzw_zeta=_d(rdzw_zeta),
                        fzm=half, fzp=half, qfx=cp.full(nc, qfx, cp.float32), dt=60.0)
    budget = (_h(tend).astype(np.float64) / rdzw_zeta[:, None]).sum(axis=0)
    np.testing.assert_allclose(budget, qfx, rtol=2e-4)


def test_species_solve_is_bounded_and_uniform_profiles_stay_put_at_large_dt(mesh, geom):
    ops, col, nc, rdzw_zeta = _solve_setup(mesh, geom, np.random.default_rng(5))
    half = _d(np.full(NZ, 0.5))
    rho_zz = _d(col["rho"])
    x = np.random.default_rng(6).uniform(0, 1e-3, size=(NZ, nc)).astype(np.float32)
    tend = cp.zeros((NZ, nc), cp.float32)
    dt = 1.0e5
    ops.implicit_scalar(_d(x), tend, kind=0, rho_zz=rho_zz, rdzw_zeta=_d(rdzw_zeta), fzm=half, fzp=half,
                        qfx=cp.zeros(nc, cp.float32), dt=dt)
    new = x + dt * _h(tend) / col["rho"]
    assert new.min() >= x.min() * (1 - 1e-4) - 1e-9 and new.max() <= x.max() * (1 + 1e-4)
    tend.fill(0)
    ops.implicit_scalar(cp.full((NZ, nc), 3e-4, cp.float32), tend, kind=0, rho_zz=rho_zz,
                        rdzw_zeta=_d(rdzw_zeta), fzm=half, fzp=half, qfx=cp.zeros(nc, cp.float32), dt=dt)
    assert np.abs(_h(tend)).max() < 1e-8


def test_tke_solve_keeps_tke_non_negative(mesh, geom):
    ops, col, nc, rdzw_zeta = _solve_setup(mesh, geom, np.random.default_rng(7))
    half = _d(np.full(NZ, 0.5))
    tke = np.random.default_rng(8).uniform(0, 2, size=(NZ, nc)).astype(np.float32)
    for dt in (10.0, 1.0e4):
        tend = cp.zeros((NZ, nc), cp.float32)
        ops.implicit_scalar(_d(tke), tend, kind=3, rho_zz=_d(col["rho"]), rdzw_zeta=_d(rdzw_zeta),
                            fzm=half, fzp=half, qfx=cp.zeros(nc, cp.float32), dt=dt)
        assert (tke + dt * _h(tend) / col["rho"]).min() >= -1e-6


def test_closure_diagnoses_the_mixed_layer_top(mesh, geom):
    rng = np.random.default_rng(9)
    a = mesh.arrays
    nc, ne = a["nEdgesOnCell"].size, a["cellsOnEdge"].shape[0]
    col = _column(nc, rng=rng)
    ops = _ops(mesh, geom)
    tend = cp.zeros((NZ, nc), cp.float32)
    ops.closure(theta_m=_d(col["theta"] * (1 + 1.608 * col["qv"])), qv=_d(col["qv"]), rho_zz=_d(col["rho"]),
                zz=cp.ones((NZ, nc), cp.float32), zgrid=_d(col["zgrid"]), ucell=_d(col["u"]),
                vcell=_d(col["v"]), u=cp.zeros((NZ, ne), cp.float32), v=cp.zeros((NZ, ne), cp.float32),
                w=cp.zeros((NZ + 1, nc), cp.float32), tke=_d(col["tke"]),
                bn2=cp.full((NZ, nc), 1e-4, cp.float32), ust=cp.full(nc, 0.4, cp.float32),
                hfx=cp.full(nc, 200.0, cp.float32), br=cp.full(nc, -0.5, cp.float32),
                rmol=cp.full(nc, -0.01, cp.float32), wspd=cp.full(nc, 5.0, cp.float32),
                fzm=_d(np.full(NZ, 0.5)), fzp=_d(np.full(NZ, 0.5)), tke_tend=tend, dt=10.0)
    hpbl = _h(ops.ws["hpbl"])
    assert np.all((hpbl > 950) & (hpbl < 1700)), hpbl
    assert np.all(_h(ops.ws["nlflux"])[0] > 0)
    for name in ("kmh", "khh", "kmv", "khv", "kmv_meso"):
        assert np.all(np.isfinite(_h(ops.ws[name]))) and np.all(_h(ops.ws[name]) >= 0), name
    assert np.all(np.isfinite(_h(tend)))
    # GAMU/GAMV point along the surface wind.
    gamu, gamv = _h(ops.ws["gamu"]), _h(ops.ws["gamv"])
    assert np.all(gamu * col["u"][0] + gamv * col["v"][0] <= 0)


def test_settings_seed_rule():
    assert Sms3dtkeSettings().tke_seed == 0.0
    assert Sms3dtkeSettings(isfflx=0).tke_seed == 1.0e-6
    assert Sms3dtkeSettings(isfflx=0, tke_heat_flux=0.1).tke_seed == 0.0
