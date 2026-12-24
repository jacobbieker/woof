"""WRF's nwp_diagnostics maxima on the MPAS suite route (woof.hex.mpasdiag.nwp_diag_v842).

&diagnostics config_nwp_diagnostics = .true. adds T2MAX/T2MIN, WSPD10MAX, U10MAX/V10MAX, GUST, W_UP_MAX/W_DN_MAX,
GRPL_MAX, REFD_MAX and the PSD hail maxima as ``diag`` fields.  Here:

* the option resolves (off by default), is refused on the RRFS fork route, and the Registry and default streams
  carry the fields only with it, leaving every other row untouched;
* per mesh column, the module's words equal the WRF route's kernels on identical columns: the NWP windows
  (nwp_windows.cu replay entry, bitwise), the gust and 10 m wind peak (the NumPy mirror pinned to wind_gust_diag.cu),
  the PSD hail leaf (nwp_hail.py) and the CLWRF T2 extremes (clwrf.cu);
* REL_VORT_MAX/REL_VORT_MAX01 are WRF's gsd_vorticity_fold, word for word, on MPAS's kite-averaged cell vorticity
  (a float32 NumPy mirror on a planar hexagon patch); and (E2) on an analytic Gaussian vortex the hex field and the
  WRF route's own gsd_vorticity kernel on a C-grid both converge to the analytic peak, second order;
* a maximum is zeroed after the frame that carries it and its next interval starts clean, a maximum no due
  stream carries is left alone, and a checkpoint's accumulators resume.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasdiag import nwp_diag_v842 as nwp
from woof.hex.mpasphys import resolve_namelist

NL, NC = 24, 15


def _namelist(on=True):
    lines = ["&physics", " config_physics_suite='convection_permitting'", "/"]
    if on is not None:
        lines += ["&diagnostics", f" config_nwp_diagnostics={'.true.' if on else '.false.'}", "/"]
    return "\n".join(lines) + "\n"


def test_option_defaults_off_and_resolves():
    assert not resolve_namelist(_namelist(None), default_backend="hex-cuda").nwp_diagnostics
    assert not resolve_namelist(_namelist(False), default_backend="hex-cuda").nwp_diagnostics
    config = resolve_namelist(_namelist(True), default_backend="hex-cuda")
    assert config.nwp_diagnostics and config.receipt()["nwp_diagnostics"] is True
    assert nwp.OPTION not in config.options
    assert nwp.packages(config) == {nwp.PACKAGE}
    assert "nwp_diagnostics" not in resolve_namelist(_namelist(None), default_backend="hex-cuda").receipt()
    with pytest.raises(ValueError, match="has no option"):
        resolve_namelist(_namelist(None) + "&diagnostics\n config_nwp_diags=1\n/\n", default_backend="hex-cuda")
    # both WOOF options live in the one group
    both = _namelist(True).replace("config_nwp_diagnostics=.true.",
                                   "config_nwp_diagnostics=.true.\n config_solar_diagnostics=.false.")
    assert resolve_namelist(both, default_backend="hex-cuda").nwp_diagnostics


def test_rrfs_fork_route_refuses_the_option():
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as resolve_rrfs
    text = "&physics\n config_physics_suite='hrrrv5'\n/\n&diagnostics\n config_nwp_diagnostics=.true.\n/\n"
    with pytest.raises(ValueError, match="not available on the RRFS fork route"):
        resolve_rrfs(text)


def _layout(on):
    from woof.hex.mpasphys.framework_backend_v842 import registry_source
    from woof.hex.mpasphys.pool_v842 import RegistryLayout
    text = _namelist(on)
    config = resolve_namelist(text, default_backend="hex-cuda")
    dims = dict(nCells=10, nEdges=30, nVertices=20, nVertLevels=12, maxEdges=6, maxEdges2=12,
                vertexDegree=3, nSoilLevels=4, nOznLevels=59, nAerLevels=1, nMonths=12)
    return RegistryLayout(registry_source(), config, text, dims)


def test_pools_and_streams_only_with_the_option(tmp_path):
    from woof.hex.mpasphys.forecast_v842 import read_streams, write_default_streams
    from woof.hex.streams_v842 import field_definition, _all_packages
    off, on = _layout(False), _layout(True)
    rows = lambda layout: {r["name"]: r for r in layout.fields if r["pool"] == "diag"}
    assert not set(nwp.NAMES) & set(rows(off))
    assert set(nwp.NAMES) <= set(rows(on))
    assert [r for r in on.fields if r["name"] not in nwp.NAMES] == list(off.fields)
    assert nwp.PACKAGE in on.packages and nwp.PACKAGE not in off.packages
    for name in nwp.NAMES:
        assert rows(on)[name]["dimensions"] == ["nCells"] and rows(on)[name]["shape"] == [11]
    streams = {}
    for label, layout in (("off", off), ("on", on)):
        write_default_streams(layout, tmp_path / f"streams.{label}")
        streams[label] = {s.name: s for s in read_streams(tmp_path / f"streams.{label}", layout)}
    assert set(nwp.NAMES) <= set(streams["on"]["diagnostics"].fields)
    assert not set(nwp.NAMES) & set(streams["off"]["diagnostics"].fields)
    # every stream other than diagnostics, and the diagnostics stream's other words, are unchanged
    assert {n: s.fields for n, s in streams["on"].items() if n != "diagnostics"} == \
           {n: s.fields for n, s in streams["off"].items() if n != "diagnostics"}
    assert [f for f in streams["on"]["diagnostics"].fields if f not in nwp.NAMES] == \
           list(streams["off"]["diagnostics"].fields)
    d = field_definition("gust")
    assert d["attrs"]["units"] == "m s-1" and d["attrs"]["wrf_name"] == "GUST"
    assert nwp.PACKAGE in _all_packages()


# ---------------------------------------------------------------------------
# stand-in owner: the pools the module reads, as (level, cell) device arrays
# ---------------------------------------------------------------------------
def _columns(seed=7, nl=NL, nc=NC):
    rng = np.random.default_rng(seed)
    f = np.float32
    z = (np.linspace(0, 16000, nl + 1, dtype=f)[:, None]
         + rng.uniform(0, 600, nc).astype(f)[None, :] * np.linspace(1, 0, nl + 1, dtype=f)[:, None])
    p = np.linspace(97000, 9000, nl, dtype=f)[:, None] * rng.uniform(0.97, 1.03, nc).astype(f)[None, :]
    zm = 0.5 * (z[:-1] + z[1:])
    eta = np.linspace(0, 1, nl + 1, dtype=f)
    fzm = np.zeros(nl, f)
    fzm[1:] = (eta[1:nl] - 0.5 * (eta[:-1][:nl - 1] + eta[1:][:nl - 1])) / (
        0.5 * (eta[1:nl] + eta[2:nl + 1]) - 0.5 * (eta[:nl - 1] + eta[1:nl]))
    fzp = (f(1) - fzm).astype(f)
    return dict(
        zgrid=z.astype(f), p=p.astype(f), fzm=fzm.astype(f), fzp=fzp,
        rho_zz=(p / f(287.0) / f(270.0)).astype(f), zz=np.full((nl, nc), 1.0, f),
        qv=rng.uniform(0, 0.015, (nl, nc)).astype(f), qg=rng.uniform(0, 2e-3, (nl, nc)).astype(f),
        qr=rng.uniform(0, 1e-3, (nl, nc)).astype(f), qs=rng.uniform(0, 1e-3, (nl, nc)).astype(f),
        theta=(np.linspace(295, 380, nl, dtype=f)[:, None] * rng.uniform(0.99, 1.01, nc).astype(f)[None, :]), nr=rng.uniform(1e3, 1e6, (nl, nc)).astype(f),
        zm=zm.astype(f))


def _step_inputs(rng, nl=NL, nc=NC):
    f = np.float32
    return dict(
        w=rng.uniform(-6, 25, (nl + 1, nc)).astype(f),
        u=rng.uniform(-20, 30, (nl, nc)).astype(f), v=rng.uniform(-25, 25, (nl, nc)).astype(f),
        u10=rng.uniform(-15, 15, nc).astype(f), v10=rng.uniform(-15, 15, nc).astype(f),
        t2m=rng.uniform(260, 310, nc).astype(f), hpbl=rng.uniform(0, 4000, nc).astype(f),
        refl=rng.uniform(-30, 60, (nl, nc)).astype(f),
        vort=rng.normal(0, 4e-3, (nl, _PATCH["cov"].shape[0])).astype(f))


def _hex_patch(ni, nj, dc):
    """A planar Voronoi patch of regular hexagons (cells on a triangular lattice, spacing ``dc``) as MPAS's mesh
    arrays, zero-based: cellsOnVertex (nVertices, 3), kiteAreasOnVertex, areaCell, verticesOnCell (nCells, 6; -1
    unused, each cell's vertices counter-clockwise), nEdgesOnCell.  Edge cells keep only their own vertices."""
    jj, ii = np.divmod(np.arange(ni * nj), ni)
    xc, yc = dc * (ii + 0.5 * jj), dc * np.sqrt(3.0) / 2 * jj
    tris = []
    for j in range(nj - 1):
        for i in range(ni - 1):
            c = j * ni + i
            tris += [(c, c + 1, c + ni), (c + 1, c + ni + 1, c + ni)]        # up and down triangles, ccw
    cov = np.array(tris, np.int64)
    xv, yv = xc[cov].mean(axis=1), yc[cov].mean(axis=1)
    atri = np.sqrt(3.0) / 4 * dc * dc
    voc, count = -np.ones((ni * nj, 6), np.int64), np.zeros(ni * nj, np.int64)
    owner = np.argsort(cov.ravel(), kind="stable")
    for c, start in zip(*np.unique(cov.ravel()[owner], return_index=True)):
        stop = np.searchsorted(cov.ravel()[owner], c, side="right")
        vs = owner[start:stop] // 3
        vs = vs[np.argsort(np.arctan2(yv[vs] - yc[c], xv[vs] - xc[c]))]
        voc[c, :len(vs)], count[c] = vs, len(vs)
    return dict(xc=xc, yc=yc, cov=cov, kite=np.full(cov.shape, atri / 3), area=np.full(ni * nj, 2 * atri),
                voc=voc, count=count, atri=atri)


#: the stand-in owner's mesh: NC = 15 cells as a 5 x 3 patch
_PATCH = _hex_patch(5, 3, 3000.0)


def _cell_vorticity_and_fold(patch, vort, zgrid, max02, max01):
    """Float32 NumPy mirror of nwp_rel_vort_fold: the kite average in verticesOnCell order, then WRF's fold."""
    f = np.float32
    nl, nc = vort.shape[0], len(patch["area"])
    for c in range(nc):
        old, ht = max02[c], zgrid[0, c]
        for k in range(1, nl):
            zm = f(f(f(0.5) * f(zgrid[k, c] + zgrid[k + 1, c])) - ht)
            if not zm < f(2001.0):
                break
            s = f(0.0)
            for v in patch["voc"][c, :patch["count"][c]]:
                slot = list(patch["cov"][v]).index(c)
                s = f(s + f(f(patch["kite"][v, slot]) * vort[k, v]))
            rv = f(s / f(patch["area"][c]))
            max02[c] = max(rv, old)
            if zm < f(1001.0):
                max01[c] = max(rv, old)


class _Utils:
    def __init__(self):
        self.written = set()

    def stream_inclusion_count(self, name, direction=None, **kw):
        return 1

    def field_will_be_written(self, name):
        return name in self.written


def _owner(cp, col, mp="mp_thompson", scalars=("qv", "qr", "qg", "nr", "qs")):
    fields = {}
    buffers = {}

    def put(pool, name, value):
        fields[pool, name] = cp.asarray(value)

    for name in ("zgrid", "fzm", "fzp", "zz"):
        put("mesh", name, col[name])
    # native one-based (degree, nVertices) / (maxEdges, nCells) connectivity, MPAS's 0 for an unused slot
    put("mesh", "cellsOnVertex", (_PATCH["cov"] + 1).T.astype(np.int32))
    put("mesh", "kiteAreasOnVertex", _PATCH["kite"].T.astype(np.float32))
    put("mesh", "verticesOnCell", (_PATCH["voc"] + 1).T.astype(np.int32))
    put("mesh", "nEdgesOnCell", _PATCH["count"].astype(np.int32))
    put("mesh", "areaCell", _PATCH["area"].astype(np.float32))
    put("state", "rho_zz", col["rho_zz"])
    put("diag", "theta", col["theta"])
    put("diag", "pressure_base", col["p"] - np.float32(37.0))
    put("diag", "pressure_p", np.full_like(col["p"], 37.0))
    layout_fields = [dict(pool=p, pool_name=n) for p, n in
                     (("diag", "theta"), ("diag_physics", "u10"), ("diag_physics", "v10"), ("diag_physics", "t2m"),
                      ("diag_physics", "hpbl"), ("diag_physics", "refl10cm"))]
    names = list(scalars)
    stack = cp.asarray(np.stack([col[n] for n in names]))
    fields["state", "scalars"] = stack
    indices = {("state", "index_" + n): i + 1 for i, n in enumerate(names)}
    session = SimpleNamespace(
        layout=SimpleNamespace(dimensions=dict(nCellsSolve=NC, nVertLevels=NL, nVertices=len(_PATCH["cov"])),
                               fields=layout_fields,
                               indices=indices),
        config=SimpleNamespace(execution_options={"config_microp_scheme": mp}))

    def buffer(pool, name):
        return buffers.setdefault((pool, name), cp.zeros(NC + 1, dtype=cp.float32))

    owner = SimpleNamespace(cp=cp, session=session, authority=lambda pool, name: fields[pool, name],
                            buffer=buffer, fields=fields, buffers=buffers, put=put)
    # the step's vertex vorticity, as the owner solves it before every fold
    buffers["diag", "vorticity"] = cp.zeros((NL, len(_PATCH["cov"])), dtype=cp.float32)
    return owner


def _feed(owner, inputs):
    cp = owner.cp
    # a (level, cell) native array padded one cell, as the pools hold it
    pad = lambda a: np.concatenate([a, a[..., :1]], axis=-1)
    owner.put("state", "w", pad(inputs["w"]))
    owner.put("diag", "uReconstructZonal", pad(inputs["u"]))
    owner.put("diag", "uReconstructMeridional", pad(inputs["v"]))
    for name in ("u10", "v10", "t2m", "hpbl"):
        owner.put("diag_physics", name, pad(inputs[name]))
    owner.put("diag_physics", "refl10cm", pad(inputs["refl"]))
    owner.buffers["diag", "vorticity"][...] = cp.asarray(inputs["vort"])


@pytest.fixture
def cp():
    return pytest.importorskip("cupy")


def _module(cp, mp="mp_thompson", scalars=("qv", "qr", "qg", "nr", "qs"), seed=7):
    col = _columns(seed)
    owner = _owner(cp, col, mp, scalars)
    module = nwp.NwpDiagnosticsModule(owner)
    utils = _Utils()
    module.setup(utils)
    return module, owner, utils, col


def _structured(col, inputs, cp):
    """The same columns as a (ny, nx) WRF grid, through the WRF replay entry's own inputs."""
    ny, nx = 3, NC // 3
    f = np.float32
    sh = lambda a: np.ascontiguousarray(a.reshape(a.shape[:-1] + (ny, nx)))
    alt = f(1) / (col["rho_zz"] * col["zz"])
    return dict(
        ny=ny, nx=nx, sh=sh, alt=sh(alt), p=sh(col["p"]), qv=sh(col["qv"]), qg=sh(col["qg"]),
        php=np.zeros((NL + 1, ny, nx), f), phb=sh((col["zgrid"] * f(9.81)).astype(f)),
        fnm=col["fzm"], fnp=col["fzp"])


@pytest.mark.gpu
def test_windows_equal_the_wrf_kernels_on_identical_columns(cp):
    from woof.core.kernels import get_kernel
    from woof.core.nwp_windows import update as wrf_windows, FIELDS
    module, owner, utils, col = _module(cp)
    st = _structured(col, None, cp)
    ny, nx, sh = st["ny"], st["nx"], st["sh"]
    D = cp.asarray
    f = np.float32
    # WRF's own phy_prep words through the replay entry of nwp_prepare
    rho, pw, full_phb = (cp.zeros((NL, ny, nx), cp.float32), cp.zeros((NL + 1, ny, nx), cp.float32),
                         cp.zeros((NL + 1, ny, nx), cp.float32))
    get_kernel("nwp_windows", "nwp_prepare")(((ny * nx + 127) // 128,), (128,),
        (D(st["p"]), D(st["alt"]), D(st["qv"]), D(st["php"]), D(st["phb"]), D(st["fnm"]), D(st["fnp"]),
         rho, pw, full_phb, np.int32(NL), np.int32(ny * nx), np.int32(1)))
    out = cp.zeros((len(FIELDS), ny, nx), cp.float32)
    rng = np.random.default_rng(11)
    utils.written = set()
    for step in range(2, 6):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        wrf_windows(D(sh(inputs["w"])), pw, D(np.zeros(NL + 1, f)), D(st["qg"]), rho, D(st["php"]), D(st["phb"]),
                    D(sh(inputs["u10"])), D(sh(inputs["v10"])), D(sh(inputs["refl"])), out,
                    dt=1.0, xtime=0.0, history_minutes=nwp._NO_RESET_MINUTES, step=2)
        for field, name in (("WSPD10MAX", "wspd10max"), ("W_UP_MAX", "w_up_max"), ("W_DN_MAX", "w_dn_max"),
                            ("GRPL_MAX", "grpl_max"), ("REFD_MAX", "refd_max")):
            want = cp.asnumpy(out[FIELDS.index(field)]).reshape(-1)
            got = cp.asnumpy(module.acc[name])
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32), err_msg=f"{name} step {step}")
    # the interval really accumulated: the extremes are not the last step's words alone
    assert float(cp.asnumpy(module.acc["w_up_max"]).max()) > 0 > float(cp.asnumpy(module.acc["w_dn_max"]).min())
    assert float(cp.asnumpy(module.acc["grpl_max"]).max()) > 0


@pytest.mark.gpu
def test_gust_and_10m_peak_equal_the_numpy_mirror_of_the_wrf_kernel(cp):
    from woof.core import wind_gust_diag as wg
    module, owner, utils, col = _module(cp)
    f = np.float32
    rng = np.random.default_rng(5)
    mirror = {k: [np.zeros((1, 1), f) for _ in range(NC)] for k in
              ("wspd10max", "u10max", "v10max", "w_up_max", "w_dn_max", "gust_max")}
    for step in range(4):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        for c in range(NC):
            # one mesh cell is one 1x1 WRF column: its mass-point wind is both faces of the staggered grid
            u = np.repeat(inputs["u"][:, c][:, None, None], 2, axis=2)
            v = np.repeat(inputs["v"][:, c][:, None, None], 2, axis=1)
            ph = np.zeros((NL + 1, 1, 1), f)
            phb = (col["zgrid"][:, c] * f(9.81)).astype(f)[:, None, None]
            wg.mirror_wind_maxima_step_np(
                u, v, inputs["w"][:, c][:, None, None], col["p"][:, c][:, None, None], ph, phb,
                col["fzm"], col["fzp"], inputs["u10"][c].reshape(1, 1), inputs["v10"][c].reshape(1, 1),
                inputs["hpbl"][c].reshape(1, 1), {k: v_[c] for k, v_ in mirror.items()})
    for name, slot in (("u10max", "u10max"), ("v10max", "v10max"), ("gust", "gust_max")):
        want = np.concatenate([a.reshape(-1) for a in mirror[slot]])
        got = cp.asnumpy(module.acc[name])
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32), err_msg=name)
    assert float(cp.asnumpy(module.acc["gust"]).min()) > 0
    # the gust is at least the 10 m wind it starts from
    assert np.all(cp.asnumpy(module.acc["gust"]) >= cp.asnumpy(module.acc["wspd10max"]) - 1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("mp,scalars", [("mp_thompson", ("qv", "qr", "qg", "nr")), ("mp_wsm6", ("qv", "qg"))])
def test_hail_equals_the_psd_leaf_on_the_same_columns(cp, mp, scalars):
    from woof.core.nwp_hail import update as psd
    module, owner, utils, col = _module(cp, mp, scalars)
    rng = np.random.default_rng(3)
    inputs = _step_inputs(rng)
    _feed(owner, inputs)
    module.update()
    D = cp.asarray
    hail1, hail2 = cp.zeros((1, NC), cp.float32), cp.zeros((1, NC), cp.float32)
    rho = cp.asnumpy(module.rho).reshape(NL, 1, NC)
    kw = {}
    if mp == "mp_thompson":
        kw = dict(qr=D(col["qr"].reshape(NL, 1, NC)), nr=D(col["nr"].reshape(NL, 1, NC)))
    psd(D(col["qg"].reshape(NL, 1, NC)), D(rho), hail1, hail2, mp_physics=nwp.HAIL_MP[mp], **kw)
    for name, want in (("hail_maxk1", hail1), ("hail_max2d", hail2)):
        np.testing.assert_array_equal(cp.asnumpy(module.acc[name]).view(np.uint32),
                                      cp.asnumpy(want).reshape(-1).view(np.uint32), err_msg=name)
    assert float(cp.asnumpy(module.acc["hail_max2d"]).max()) > 0
    # a scheme without the PSD leaf leaves the hail words at 0
    other, o_owner, _, _ = _module(cp, "mp_kessler", ("qv",))
    _feed(o_owner, inputs)
    other.update()
    assert not cp.asnumpy(other.acc["hail_max2d"]).any()


@pytest.mark.gpu
def test_t2_extremes_equal_the_clwrf_kernel(cp):
    from woof.core import clwrf
    module, owner, utils, col = _module(cp)
    rng = np.random.default_rng(9)
    dt, period = 60.0, 3
    D = lambda a: cp.asarray(np.asarray(a, np.float32))
    out = {n: cp.zeros(NC, cp.float32) for n in clwrf.HISTORY}
    counter = cp.zeros(NC, cp.int32)
    zero = cp.zeros(NC, cp.float32)
    for k in range(period):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        clwrf.launch({"t2": D(inputs["t2m"]), "q2": zero, "tsk": D(inputs["t2m"]), "u10": zero, "v10": zero,
                      "raincv": zero, "rainncv": zero}, out, counter, dt=dt, xtime=k * dt / 60.,
                     seconds=k * dt, interval=period * dt / 60.)
    utils.written = {"t2max", "t2min"}
    module.compute()
    for name, slot in (("t2max", "clwrf_t2clmax"), ("t2min", "clwrf_t2clmin")):
        np.testing.assert_array_equal(cp.asnumpy(owner.buffers["diag", name])[:NC].view(np.uint32),
                                      cp.asnumpy(out[slot]).view(np.uint32), err_msg=name)


@pytest.mark.gpu
def test_reset_after_the_carrying_frame_and_resume(cp):
    module, owner, utils, col = _module(cp)
    rng = np.random.default_rng(21)
    first = [_step_inputs(rng) for _ in range(3)]
    second = [_step_inputs(rng) for _ in range(2)]
    run = lambda steps: [(_feed(owner, s), module.update()) for s in steps]
    run(first)
    utils.written = {"wspd10max", "w_up_max", "t2max", "t2min", "gust"}
    module.compute()
    pub = lambda n: cp.asnumpy(owner.buffers["diag", n])[:NC].copy()
    peak = np.max([np.hypot(s["u10"], s["v10"]) for s in first], axis=0)
    np.testing.assert_allclose(pub("wspd10max"), peak, rtol=1e-6)
    np.testing.assert_allclose(pub("t2max"), np.max([s["t2m"] for s in first], axis=0), atol=1e-4)
    np.testing.assert_allclose(pub("t2min"), np.min([s["t2m"] for s in first], axis=0), atol=1e-4)
    keep = cp.asnumpy(module.acc["grpl_max"]).copy()
    assert keep.max() > 0
    checkpoint = module.state()
    module.reset()                       # after_snapshot: only what the due stream carried
    assert not cp.asnumpy(module.acc["wspd10max"]).any()
    assert not cp.asnumpy(module.acc["w_up_max"]).any()
    assert np.isinf(cp.asnumpy(module.acc["t2max"])).all()
    np.testing.assert_array_equal(cp.asnumpy(module.acc["grpl_max"]), keep)      # not carried: left alone
    run(second)
    utils.written = {"wspd10max", "w_up_max", "t2max", "t2min"}
    module.compute()
    peak2 = np.max([np.hypot(s["u10"], s["v10"]) for s in second], axis=0)
    np.testing.assert_allclose(pub("wspd10max"), peak2, rtol=1e-6)
    np.testing.assert_allclose(pub("t2max"), np.max([s["t2m"] for s in second], axis=0), atol=1e-4)
    assert pub("w_up_max").max() <= max(s["w"].max() for s in second)
    # a continuation resumes the interval where the checkpoint left it
    fresh, f_owner, f_utils, _ = _module(cp)
    fresh.resume(checkpoint)
    for name in nwp.NAMES:
        np.testing.assert_array_equal(cp.asnumpy(fresh.acc[name]).view(np.uint32),
                                      checkpoint[nwp.STATE_PREFIX + name].view(np.uint32), err_msg=name)


@pytest.mark.gpu
def test_resident_provider_folds_resets_and_carries_the_module(cp):
    from woof.hex.mpasdiag.convective_v842 import MAXIMA
    from woof.hex.mpasphys.resident_output_diagnostics_v842 import PRODUCED, ResidentOutputDiagnostics as R
    module, owner, utils, col = _module(cp)
    calls = []
    provider = R.__new__(R)
    provider.cp, provider.nwp, provider.buffers, provider.acoustic = cp, module, {}, {}
    provider._event_views, provider._resume, provider.updates = None, None, 0
    provider.convective_maxima = MAXIMA
    provider.convective = SimpleNamespace(update=lambda: calls.append("convective"),
                                          reset=lambda: calls.append("reset"))
    # off: the produced set is the class's own (a receipt that names it is unchanged)
    assert R.produced is PRODUCED and not set(nwp.NAMES) & set(PRODUCED)
    _feed(owner, _step_inputs(np.random.default_rng(1)))
    provider._update_convective()
    assert calls == ["convective"] and cp.asnumpy(module.acc["wspd10max"]).any()
    state = provider.accumulator_state()
    assert {nwp.STATE_PREFIX + n for n in nwp.NAMES} <= set(state)
    provider.resume_accumulators(state)
    assert set(provider._resume) == {nwp.STATE_PREFIX + n for n in (*nwp.NAMES, 'g_wspd', nwp.W_MEAN_STEPS)}
    utils.written = {"wspd10max"}
    provider.after_snapshot()
    assert calls == ["convective", "reset"] and not cp.asnumpy(module.acc["wspd10max"]).any()
    assert cp.asnumpy(module.acc["gust"]).any()               # not carried by the due stream


@pytest.mark.gpu
def test_absent_scalars_are_not_read_as_the_last_row(cp):
    """RegistryLayout's index_qg is -1 without graupel; slicing it would read the last scalar row."""
    module, owner, utils, col = _module(cp)
    owner.session.layout.indices["state", "index_qg"] = -1
    assert module._scalar("qg") is None
    _feed(owner, _step_inputs(np.random.default_rng(2)))
    module.update()
    assert not cp.asnumpy(module.acc["grpl_max"]).any()
    assert cp.asnumpy(module.acc["wspd10max"]).any()


@pytest.mark.gpu
def test_refl10cm_is_read_from_diag_physics_only(cp):
    module, owner, utils, col = _module(cp)
    inputs = _step_inputs(np.random.default_rng(4))
    _feed(owner, inputs)
    module.update()
    got = cp.asnumpy(module.acc["refd_max"])
    np.testing.assert_array_equal(got, np.maximum(inputs["refl"][0], np.float32(0)))   # maxima start at 0
    assert got.any()
    # a layout whose only refl10cm is in the diag pool (not where the Registry puts it) reads as absent
    other, o_owner, _, _ = _module(cp)
    o_owner.session.layout.fields[:] = [r for r in o_owner.session.layout.fields if r["pool_name"] != "refl10cm"]
    _feed(o_owner, inputs)
    other.update()
    assert not cp.asnumpy(other.acc["refd_max"]).any()


@pytest.mark.gpu
def test_minus10c_reflectivity_equals_the_wrf_gsd_kernel_column_by_column(cp):
    """REFDM10C_MAX is gsd_columns' own word: the same kernel on the columns as a (ny, nx) WRF grid."""
    from woof.core.kernels import get_kernel
    module, owner, utils, col = _module(cp)
    assert module.m10
    st = _structured(col, None, cp)
    ny, nx, sh = st["ny"], st["nx"], st["sh"]
    f = np.float32
    D = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=f))
    z = lambda *shape: cp.zeros(shape, f)
    n = ny * nx
    rng = np.random.default_rng(13)
    want = z(ny, nx)
    for step in range(3):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        rho = D(sh(col["rho_zz"] * col["zz"]))
        rho = D(sh(f(1) / (col["rho_zz"] * col["zz"])))      # alt
        dens = D(sh(col["rho_zz"] * col["zz"] * (f(1) + col["qv"])))
        ones = D(np.ones((ny, nx)))
        outs = [z(ny, nx) for _ in range(31)]
        args = (D(np.zeros((NL, ny, nx + 1))), D(np.zeros((NL, ny + 1, nx))), D(sh(inputs["w"])),
                z(NL + 1, ny, nx), D(st["phb"]), np.int32(1), D(sh(col["theta"])), z(NL, ny, nx), np.int32(1),
                D(st["p"]), rho, D(st["qv"]), z(NL, ny, nx), D(sh(col["qr"])), z(NL, ny, nx),
                D(sh(col["qs"])), D(st["qg"]), z(NL, ny, nx), z(NL + 1), dens, z(NL, ny, nx), z(NL, ny, nx),
                z(NL, ny, nx), ones, z(NL, ny, nx), z(NL, ny, nx), D(sh(inputs["u10"])), D(sh(inputs["v10"])),
                z(NL + 1, ny, nx))
        tail = (np.int32(nx), np.int32(ny), np.int32(NL), f(0), np.int32(0), np.int32(0), np.int32(0))
        # outputs: 10 before refm10, refm10 (carried across steps), 10 after
        get_kernel("gsd_diagnostics", "gsd_columns")(((n + 127) // 128,), (128,),
            args + tuple(outs[:10]) + (want,) + tuple(outs[10:21]) + tail)
    got = cp.asnumpy(module.acc["refdm10c_max"])
    ref = cp.asnumpy(want).reshape(-1)
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
    assert (got != 0).any() and np.isfinite(got).all()
    # published when a due stream carries it, then zeroed after the frame
    utils.written = {"refdm10c_max"}
    module.compute()
    np.testing.assert_array_equal(cp.asnumpy(owner.buffers["diag", "refdm10c_max"])[:NC], got)
    module.reset()
    assert not cp.asnumpy(module.acc["refdm10c_max"]).any()


@pytest.mark.gpu
def test_minus10c_is_off_unless_a_stream_carries_it_and_needs_rain(cp):
    module, owner, utils, col = _module(cp)
    quiet = _Utils()
    quiet.stream_inclusion_count = lambda name, direction=None, **kw: 0 if name == "refdm10c_max" else 1
    off = nwp.NwpDiagnosticsModule(owner)
    off.setup(quiet)
    assert not off.m10
    _feed(owner, _step_inputs(np.random.default_rng(4)))
    off.update()
    assert not cp.asnumpy(off.acc["refdm10c_max"]).any()
    norain, n_owner, _, _ = _module(cp, "mp_kessler", ("qv",))
    _feed(n_owner, _step_inputs(np.random.default_rng(4)))
    norain.update()
    assert not cp.asnumpy(norain.acc["refdm10c_max"]).any()


# ---------------------------------------------------------------------------
# REL_VORT_MAX / REL_VORT_MAX01: WRF's fold on MPAS's cell vorticity
# ---------------------------------------------------------------------------
@pytest.mark.gpu
def test_rel_vort_max_is_wrfs_fold_on_the_kite_averaged_cell_vorticity(cp):
    """Three steps of random vertex vorticity: both fields equal the float32 mirror of WRF's gsd_vorticity_fold on
    the kite-averaged cell vorticity, word for word; published when a due stream carries them, zeroed after."""
    module, owner, utils, col = _module(cp)
    assert module.rel_vort is not None
    want = {n: np.zeros(NC, np.float32) for n in nwp.REL_VORT_NAMES}
    rng = np.random.default_rng(21)
    for step in range(3):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        _cell_vorticity_and_fold(_PATCH, inputs["vort"], col["zgrid"], want["rel_vort_max"], want["rel_vort_max01"])
        for name in nwp.REL_VORT_NAMES:
            np.testing.assert_array_equal(cp.asnumpy(module.acc[name]).view(np.uint32), want[name].view(np.uint32),
                                          err_msg=f"{name} step {step}")
    assert (want["rel_vort_max"] > 0).sum() > NC // 2 and (want["rel_vort_max01"] > 0).sum() > NC // 2
    utils.written = set(nwp.REL_VORT_NAMES)
    module.compute()
    for name in nwp.REL_VORT_NAMES:
        np.testing.assert_array_equal(cp.asnumpy(owner.buffers["diag", name])[:NC], want[name])
    module.reset()
    assert not any(cp.asnumpy(module.acc[n]).any() for n in nwp.REL_VORT_NAMES)


@pytest.mark.gpu
def test_rel_vort_max_is_off_unless_a_stream_carries_it(cp):
    module, owner, utils, col = _module(cp)
    quiet = _Utils()
    quiet.stream_inclusion_count = lambda name, direction=None, **kw: 0 if name in nwp.REL_VORT_NAMES else 1
    off = nwp.NwpDiagnosticsModule(owner)
    off.setup(quiet)
    assert off.rel_vort is None
    _feed(owner, _step_inputs(np.random.default_rng(4)))
    off.update()
    assert not any(cp.asnumpy(off.acc[n]).any() for n in nwp.REL_VORT_NAMES)


def _gaussian_vortex(x0, y0, length=20000.0, amplitude=-2.0e6):
    """Streamfunction A exp(-r^2/L^2): winds and the analytic peak vorticity -4A/L^2 (0.02 s-1 here)."""
    def wind(x, y):
        e = amplitude * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / length ** 2)
        return e * 2 * (y - y0) / length ** 2, -e * 2 * (x - x0) / length ** 2
    return wind, -4 * amplitude / length ** 2


def _hex_peak(cp, dc, levels=12):
    """REL_VORT_MAX of the vortex on a hexagon patch: MPAS's vertex vorticity (circulation of the edge-normal wind
    at the edge midpoints about the dual triangle, over its area), then nwp_rel_vort_fold; the interior maximum."""
    n = int(round(8 * 20000.0 / dc))
    patch = _hex_patch(n, n, dc)
    centre = (n // 2) * n + n // 2
    wind, peak = _gaussian_vortex(patch["xc"][centre], patch["yc"][centre])
    xc, yc, cov = patch["xc"], patch["yc"], patch["cov"]
    circulation = np.zeros(len(cov))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        A, B = cov[:, a], cov[:, b]
        u, v = wind(0.5 * (xc[A] + xc[B]), 0.5 * (yc[A] + yc[B]))
        circulation += u * (xc[B] - xc[A]) + v * (yc[B] - yc[A])
    vort = np.repeat((circulation / patch["atri"]).astype(np.float32)[None, :], levels, axis=0)
    zgrid = np.repeat(np.linspace(0.0, 6000.0, levels + 1, dtype=np.float32)[:, None], n * n, axis=1)
    fold = nwp.RelativeVorticityFold(cp, cells_on_vertex=cov, kite_areas_on_vertex=patch["kite"],
                                     area_cell=patch["area"], n_cells=n * n, vertices_on_cell=patch["voc"],
                                     n_edges_on_cell=patch["count"])
    out = [cp.zeros(n * n, dtype=cp.float32) for _ in range(2)]
    fold.fold(cp.asarray(vort), cp.asarray(zgrid), *out)
    interior = patch["count"] == 6
    return [float(cp.asnumpy(o)[interior].max()) for o in out], peak


def _wrf_peak(cp, dx, levels=12):
    """The WRF route's gsd_vorticity (HRRR cal_helicity, woof/core/kernels/gsd_helicity.cu) on a flat C-grid with
    map factors 1, the vortex centred on a corner point; the interior maximum."""
    from woof.core.kernels import get_kernel
    n = int(round(8 * 20000.0 / dx))
    wind, peak = _gaussian_vortex(n // 2 * dx, n // 2 * dx)
    f = np.float32
    yu, xu = np.meshgrid((np.arange(n) + 0.5) * dx, np.arange(n + 1) * dx, indexing="ij")
    yv, xv = np.meshgrid(np.arange(n + 1) * dx, (np.arange(n) + 0.5) * dx, indexing="ij")
    u = np.repeat(wind(xu, yu)[0].astype(f)[None], levels, axis=0)
    v = np.repeat(wind(xv, yv)[1].astype(f)[None], levels, axis=0)
    phb = np.repeat((9.81 * np.linspace(0.0, 6000.0, levels + 1)).astype(f)[:, None, None], n, axis=1)
    phb = np.repeat(phb, n, axis=2)
    D = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=f))
    eta = np.full(levels, -1.0 / levels, f)
    rv = cp.zeros((levels, n, n), dtype=cp.float32)
    get_kernel("gsd_helicity", "gsd_vorticity")(((levels * n * n + 127) // 128,), (128,),
        (D(u), D(v), D(np.zeros_like(phb)), D(phb), np.int32(1), D(np.ones((n, n + 1))), D(np.ones((n + 1, n))),
         D(eta), D(eta), D(np.full(levels, 0.5)), D(np.full(levels, 0.5)), f(1.5), f(-0.6), f(0.1),
         f(1.0 / dx), f(1.0 / dx), rv, np.int32(levels), np.int32(n), np.int32(n)))
    return float(cp.asnumpy(rv)[2, 2:-2, 2:-2].max()), peak


@pytest.mark.gpu
def test_rel_vort_max_e2_hex_and_the_wrf_route_converge_to_the_analytic_vortex(cp):
    """E2 evidence (REL_VORT_MAX is not word-for-word WRF's: the stencils differ).  A Gaussian vortex (L = 20 km,
    peak 0.02 s-1): at 2 km spacing the hex field (MPAS's vertex vorticity, kite-averaged, WRF's fold) and the WRF
    route's own vorticity kernel on a C-grid each hold the analytic peak to 1 %, agree with each other to 1 %, and
    the hex error falls by about 4 when the spacing halves (second order)."""
    (coarse, _), peak = _hex_peak(cp, 4000.0)
    (fine, fine01), _ = _hex_peak(cp, 2000.0)
    wrf, _ = _wrf_peak(cp, 2000.0)
    assert fine01 == fine                       # the vortex is height-uniform: both bands hold the same peak
    assert abs(fine / peak - 1) < 0.01, (fine, peak)
    assert abs(wrf / peak - 1) < 0.01, (wrf, peak)
    assert abs(fine / wrf - 1) < 0.01, (fine, wrf)
    assert abs(coarse - peak) / abs(fine - peak) > 3.0, (coarse, fine, peak)


# ---------------------------------------------------------------------------
# W_MEAN: a WOOF definition (p/psfc 0.5-0.8 for WRF's eta 0.5-0.8), WRF's fold and interval mean
# ---------------------------------------------------------------------------
def _w_mean_inputs(col):
    """The module's own words for the fold: p = pressure_base + pressure_p, PHB = 9.81 * zgrid (float32)."""
    f = np.float32
    p = ((col["p"] - f(37.0)) + f(37.0)).astype(f)
    return p, (col["zgrid"] * f(9.81)).astype(f), col["fzm"][:NL], col["fzp"][:NL]


@pytest.mark.gpu
def test_w_mean_equals_the_host_reference_word_for_word(cp):
    module, owner, utils, col = _module(cp)
    p, phb, fnm, fnp = _w_mean_inputs(col)
    rng = np.random.default_rng(31)
    acc = np.zeros(NC, np.float32)
    published = []
    for interval in (4, 3):
        for _ in range(interval):
            inputs = _step_inputs(rng)
            _feed(owner, inputs)
            module.update()
            pw, acc = nwp.w_mean_reference(p, phb, fnm, fnp, inputs["w"], acc)
            got_pw = cp.asnumpy(module.w_mean_pw)
            np.testing.assert_array_equal(got_pw[:NL].view(np.uint32), pw[:NL].view(np.uint32))
            # the top interface goes through the device's logf/expf (Metal's differ from NumPy's in the last
            # places); it is far above the layer, so the published words stay exact
            np.testing.assert_allclose(got_pw[NL], pw[NL], rtol=1e-5)
            np.testing.assert_array_equal(cp.asnumpy(module.acc["w_mean"]).view(np.uint32), acc.view(np.uint32))
        ratio = pw / pw[0]
        inside = ((ratio >= 0.5) & (ratio <= 0.8)).sum(axis=0)
        assert inside.min() >= 2 and not ((ratio[NL] >= 0.5) & (ratio[NL] <= 0.8)).any()
        assert module.w_mean_steps == interval
        utils.written = {"w_mean"}
        module.compute()
        want = (acc / np.float32(interval)).astype(np.float32)
        got = cp.asnumpy(owner.buffers["diag", "w_mean"])[:NC]
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        published.append(got.copy())
        checkpoint = module.state()
        assert (checkpoint[nwp.STATE_PREFIX + nwp.W_MEAN_STEPS] == interval).all()
        module.reset()
        assert module.w_mean_steps == 0 and not cp.asnumpy(module.acc["w_mean"]).any()
        acc = np.zeros(NC, np.float32)
    assert not np.array_equal(published[0], published[1])


@pytest.mark.gpu
def test_w_mean_continues_from_a_checkpoint_mid_interval(cp):
    module, owner, utils, col = _module(cp)
    rng = np.random.default_rng(41)
    steps = [_step_inputs(rng) for _ in range(5)]
    for inputs in steps[:2]:
        _feed(owner, inputs)
        module.update()
    checkpoint = module.state()
    for inputs in steps[2:]:
        _feed(owner, inputs)
        module.update()
    utils.written = {"w_mean"}
    module.compute()
    straight = cp.asnumpy(owner.buffers["diag", "w_mean"])[:NC].copy()
    fresh, f_owner, f_utils, _ = _module(cp)
    fresh.resume(checkpoint)
    assert fresh.w_mean_steps == 2
    for inputs in steps[2:]:
        _feed(f_owner, inputs)
        fresh.update()
    f_utils.written = {"w_mean"}
    fresh.compute()
    np.testing.assert_array_equal(cp.asnumpy(f_owner.buffers["diag", "w_mean"])[:NC].view(np.uint32),
                                  straight.view(np.uint32))


@pytest.mark.gpu
def test_w_mean_keeps_its_interval_through_a_frame_that_does_not_carry_it(cp):
    module, owner, utils, col = _module(cp)
    p, phb, fnm, fnp = _w_mean_inputs(col)
    rng = np.random.default_rng(61)
    acc = np.zeros(NC, np.float32)
    for frame in range(2):
        inputs = _step_inputs(rng)
        _feed(owner, inputs)
        module.update()
        _, acc = nwp.w_mean_reference(p, phb, fnm, fnp, inputs["w"], acc)
        if frame == 0:
            utils.written = {"wspd10max"}          # a due stream without w_mean: no publication, no reset
            module.compute()
            module.reset()
    assert module.w_mean_steps == 2
    utils.written = {"w_mean"}
    module.compute()
    want = (acc / np.float32(2)).astype(np.float32)
    np.testing.assert_array_equal(cp.asnumpy(owner.buffers["diag", "w_mean"])[:NC].view(np.uint32), want.view(np.uint32))


@pytest.mark.gpu
def test_w_mean_resumes_a_checkpoint_without_its_step_count_as_a_fresh_interval(cp):
    module, owner, utils, col = _module(cp)
    # a checkpoint from before W_MEAN: no step count (and no w_mean words)
    state = {k: v for k, v in module.state().items() if not k.endswith(("w_mean", nwp.W_MEAN_STEPS))}
    fresh, _, f_utils, _ = _module(cp)
    fresh.resume(state)
    assert fresh.w_mean_steps == 0
    f_utils.written = {"w_mean"}
    fresh.compute()                            # no step folded: publishes 0, not 0/0
    assert not cp.asnumpy(fresh.owner.buffers["diag", "w_mean"]).any()


@pytest.mark.gpu
def test_w_mean_is_off_unless_a_stream_carries_it(cp):
    col = _columns(7)
    owner = _owner(cp, col)

    class Utils(_Utils):
        def stream_inclusion_count(self, name, direction=None, **kw):
            return 0 if name == "w_mean" else 1

    module = nwp.NwpDiagnosticsModule(owner)
    module.setup(Utils())
    assert module.w_mean_kernel is None
    _feed(owner, _step_inputs(np.random.default_rng(3)))
    module.update()
    assert module.w_mean_steps == 0 and not cp.asnumpy(module.acc["w_mean"]).any()
    assert nwp.STATE_PREFIX + nwp.W_MEAN_STEPS not in module.state()


@pytest.mark.gpu
def test_w_mean_averaging_and_reset_equal_the_wrf_route_kernel(cp):
    """The WRF route's own W_MEAN window (woof/core/kernels/nwp_windows.cu, WRF 4.7.1 module_diag_nwp.F) on the same
    step sequence, one column at a time with ``znw`` marking the levels this route's layer selects: the per-step
    fold, the division by the interval's steps (idump) and the reset at the next interval give the same words.
    WRF's own interface pressure (phy_prep, nwp_prepare) is this route's to the last places (no contraction here)."""
    from woof.core.kernels import get_kernel
    from woof.core.nwp_windows import update as wrf_windows, FIELDS
    module, owner, utils, col = _module(cp)
    st = _structured(col, None, cp)
    ny, nx, sh = st["ny"], st["nx"], st["sh"]
    D, f = cp.asarray, np.float32
    rho, pw, full_phb = (cp.zeros((NL, ny, nx), cp.float32), cp.zeros((NL + 1, ny, nx), cp.float32),
                         cp.zeros((NL + 1, ny, nx), cp.float32))
    get_kernel("nwp_windows", "nwp_prepare")(((ny * nx + 127) // 128,), (128,),
        (D(st["p"]), D(st["alt"]), D(st["qv"]), D(st["php"]), D(st["phb"]), D(st["fnm"]), D(st["fnp"]),
         rho, pw, full_phb, np.int32(NL), np.int32(ny * nx), np.int32(1)))
    wrf_pw = cp.asnumpy(pw).reshape(NL + 1, NC)
    p, phb, fnm, fnp = _w_mean_inputs(col)
    ours_pw, _ = nwp.w_mean_reference(p, phb, fnm, fnp, np.zeros((NL + 1, NC), f), np.zeros(NC, f))
    # the same formula; the WRF route's build may contract a product and a sum into one rounding (FMA), where this
    # route rounds each on its own (as WRF's Fortran without contraction), so the words agree to a few last places
    np.testing.assert_array_max_ulp(ours_pw[:NL], wrf_pw[:NL], maxulp=4)
    ratio = ours_pw / ours_pw[0]
    znw = np.where((ratio >= f(0.5)) & (ratio <= f(0.8)), f(0.65), f(0)).astype(f)      # (NL + 1, NC)
    col1 = lambda a, c: np.ascontiguousarray(a.reshape(a.shape[:-1] + (NC,))[..., c].reshape(a.shape[:-1] + (1, 1)))
    outs = [cp.zeros((len(FIELDS), 1, 1), cp.float32) for _ in range(NC)]
    rng = np.random.default_rng(51)
    idump, dt, history_minutes = 3, 60.0, 3
    for interval in range(2):
        for i in range(idump):
            step = interval * idump + i + 1
            inputs = _step_inputs(rng)
            _feed(owner, inputs)
            module.update()
            for c in range(NC):
                wrf_windows(D(col1(inputs["w"], c)), D(col1(wrf_pw, c)), D(znw[:, c].copy()),
                            D(col1(col["qg"], c)), D(col1(cp.asnumpy(rho).reshape(NL, NC), c)),
                            D(np.zeros((NL + 1, 1, 1), f)), D(col1(phb, c)),
                            D(col1(inputs["u10"], c)), D(col1(inputs["v10"], c)), D(col1(inputs["refl"], c)),
                            outs[c], dt=dt, xtime=step * dt / 60.0, history_minutes=history_minutes, step=step)
        utils.written = {"w_mean"}
        module.compute()
        module.reset()
        want = np.array([cp.asnumpy(o[FIELDS.index("W_MEAN")]).reshape(-1)[0] for o in outs], f)
        got = cp.asnumpy(owner.buffers["diag", "w_mean"])[:NC]
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32), err_msg=f"interval {interval}")


def test_w_mean_is_labelled_a_woof_definition():
    d = nwp.field_definition("w_mean")
    assert d["attrs"]["wrf_name"] == "W_MEAN" and d["attrs"]["units"] == "m s-1"
    assert "WOOF definition" in d["attrs"]["long_name"] and "not MPAS" in d["attrs"]["definition"]
    assert d["gates"] == [nwp.PACKAGE]
