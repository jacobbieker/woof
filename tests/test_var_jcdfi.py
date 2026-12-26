"""WRFDA 4D-Var's digital-filter constraint ``Jc`` (``jcdfi_use``, :mod:`woof.da.var.jcdfi`).

Breakage this prevents:

- the DFI weights drifting from WRF's ``dfcoef``/``optfil_driver`` (the
  Dolph weights WRFDA 4.7.1 prints on the 4D-Var tutorial, ``dfi_nfilter =
  7``, 360 s over 6 h) or ``jcdfi_init_coef``'s ``1 - h`` at the middle;
- the TL accumulation and its adjoint not being each other's transpose,
  in the window (``Window.tl(accumulate=)``/``Window.ad(accumulated=)``
  through :class:`~woof.da.var.window4d.WindowModel`) and in
  :class:`~woof.da.var.fourd.FourDObsTerm`'s ``Jc`` entries;
- ``Jc`` leaking into ``Jo``, into ``J`` without ``jcdfi_use``, or into the
  gradient taken from the residual (WRFDA's ``jcdf_flag = .false.``), or
  missing from the CG's Hessian products with ``jcdfi_use``;
- WRFDA's own refusals (``jcdfi_use`` with ``jcdfi_diag != 1``) and
  ``dfi_nfilter = 8`` running.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.da.var import fourd as f4
from woof.da.var import jcdfi as jm
from woof.da.var import window4d as w4
from woof.da.var.cost import VarCost

from test_var_fourd import _case, _x
from test_var_window4d import FakeWindow, _dot, _fake, _tl_state

#: WRFDA 4.7.1's "In dolph: TIME, W" lines on the 4D-Var tutorial (l1x2's wrfda.out):
#: dfi_nfilter 7, deltat 360, taus 3600, M 30; W(0), W(1), W(10), W(20), W(30).
DOLPH = {0: 0.5612023e-01, 1: 0.5558921e-01, 10: 0.2116353e-01, 20: 0.7762616e-03, 30: 0.9622389e-07}


def test_dolph_weights_are_wrfs():
    h = jm.dfcoef(30, 360.0, 3600.0, 7)   # h(1) the far end .. h(31) the middle
    w = h[::-1]
    for n, v in DOLPH.items():
        assert w[n] == pytest.approx(v, rel=5e-7)
    assert 2 * h[:-1].sum() + h[-1] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("nfilter", range(8))
def test_jc_coefficients_are_the_middle_minus_the_filter(nfilter):
    c = jm.jc_coefficients(21600, 360.0, nfilter, 3600.0)
    assert c.size == 61
    assert np.allclose(c, c[::-1], rtol=0, atol=1e-15)
    assert abs(c.sum()) < 1e-12                       # the filter's weights sum to one
    h = -c.copy()
    h[30] += 1.0
    assert h[30] > h[29] > 0.0                        # the middle weight leads
    # an even number of states (WRF mirrors, and its weights no longer sum to one)
    c2 = jm.jc_coefficients(21960, 360.0, nfilter, 3600.0)
    assert c2.size == 62 and c2[30] > 0.5


def test_jcdfi_refusals():
    with pytest.raises(ValueError, match="jcdfi_diag must also = 1"):
        jm.JcDFI(use=True, diag=0)
    with pytest.raises(NotImplementedError, match="rhofil"):
        jm.JcDFI(nfilter=8)
    with pytest.raises(ValueError, match="dfi_nfilter"):
        jm.JcDFI(nfilter=9)
    with pytest.raises(ValueError, match="jcdfi_penalty"):
        jm.JcDFI(penalty=-1.0)
    with pytest.raises(ValueError, match="region"):
        jm.JcDFI(region="halo")
    assert not jm.JcDFI(diag=0).active and jm.JcDFI(diag=1).active
    with pytest.raises(ValueError, match="whole number"):
        jm.jc_coefficients(21600, 7.0)
    with pytest.raises(ValueError, match="at least two time steps"):
        jm.jc_coefficients(360, 360.0, 4)
    with pytest.raises(ValueError, match="overflows"):
        jm.jc_coefficients(21600, 60.0, 7, 140.0)


def test_weights():
    nx, ny, nz = 5, 4, 3
    area = np.arange(1.0, 1.0 + nx * ny).reshape(nx, ny)
    xb = {"grid_box_area": area, "dnw": np.array([-0.1, -0.2, -0.3])}
    shapes = {"u_2": (nx + 1, ny, nz), "v_2": (nx, ny + 1, nz), "t_2": (nx, ny, nz), "p": (nx, ny, nz)}
    dom = jm.jc_weights(xb, shapes, region="domain")
    w = jm.jc_weights(xb, shapes, region="wrfda")
    whole = area.sum()
    assert dom["t_2"][2, 1, 1] == pytest.approx(area[2, 1] / whole * 0.2 * (9.81 / 3) ** 2)
    assert dom["u_2"][nx, 1, 0] == pytest.approx(area[nx - 1, 1] / whole * 0.1)   # the east face: the edge's area
    assert dom["p"][0, 0, 2] == pytest.approx(area[0, 0] / whole * 0.3 / 300.0 ** 2)
    # WRFDA's memory dimensions: edges 4x, corners 7x, interior 1x; u's east face 3x (no y copies)
    r = np.round(w["t_2"] / dom["t_2"], 9)
    assert r[2, 1, 0] == 1 and r[0, 1, 0] == 4 and r[0, 0, 0] == 7 and r[nx - 1, ny - 1, 2] == 7
    ru = np.round(w["u_2"] / dom["u_2"], 9)
    assert ru[nx, 1, 0] == 3 and ru[nx, 0, 0] == 3 and ru[0, 0, 0] == 7 and ru[nx - 1, 0, 0] == 4
    rv = np.round(w["v_2"] / dom["v_2"], 9)
    assert rv[1, ny, 0] == 3 and rv[0, ny, 0] == 3


@pytest.mark.parametrize("halo,moist", [(False, False), (True, True)])
def test_window_model_accumulation_and_its_adjoint(halo, moist):
    model, dims = _fake(halo=halo, moist=moist)
    nsteps = model.window.nsteps
    rng = np.random.default_rng(4)
    coef = rng.normal(size=nsteps + 1)
    g0 = _tl_state(rng, *dims)
    gs, acc = model.tl_jcdfi(g0, 3, coef)
    for a, b in zip(gs, model.tl(g0, 3)):
        assert all(np.array_equal(a[k], b[k]) for k in a)
    # acc is sum_k coef[k] (state k), every step's state (not only the slots')
    win = model.window
    every = win.tl(win.last_dx0, save_at=range(nsteps + 1), partial=True)
    names = {"u_2": "u", "v_2": "v", "t_2": "thp", "p": "p_pert"}
    for k, n in names.items():
        want = sum(coef[s] * every[s][n] for s in range(nsteps + 1))
        np.testing.assert_allclose(acc[k], w4.from_window(want), rtol=1e-13, atol=1e-13)
    # the adjoint: slots plus the accumulation, against the TL
    fs = [_tl_state(rng, *dims) for _ in range(3)]
    aj = {k: rng.normal(size=v.shape) for k, v in acc.items()}
    lhs = sum(_dot(g, f) for g, f in zip(gs, fs)) + sum(float(np.sum(acc[k] * aj[k])) for k in acc)
    rhs = _dot(g0, model.ad(fs, jcdfi=(coef, aj)))
    assert abs(lhs) > 1.0
    assert lhs == pytest.approx(rhs, rel=1e-12)


def _jc_case():
    """test_var_fourd's case with a grid-box area (``xb`` carries one in
    ``analyse``: woof/da/var/analysis.py's ``_XBU``)."""
    iv, slots, start = _case()
    nx, ny, _ = start[0]["t"].shape
    area = 1.0 + np.random.default_rng(7).random((nx, ny))
    return iv, slots, (dict(start[0], grid_box_area=area), start[1])


def _term(jcdfi, coef=None, nsteps=3):
    iv, slots, start = _jc_case()
    nx, ny, nz = start[0]["t"].shape
    win = FakeWindow(nx, ny, nz, nsteps)
    model = w4.WindowModel(win, nsteps, to_device=np.asarray, to_host=np.asarray)
    if coef is None:
        coef = np.random.default_rng(1).normal(size=nsteps + 1)
    return f4.FourDObsTerm(iv, slots, start, model=model, jcdfi=jcdfi, jc_coef=coef), start


@pytest.mark.parametrize("region", ["wrfda", "domain"])
def test_fourd_term_with_jc_is_its_transpose(region):
    term, start = _term(jm.JcDFI(use=True, penalty=1000.0, region=region))
    plain, _ = _term(None)
    assert term.obs_size == plain.size and term.size > plain.size
    assert term.jo_split()[-1][0] == "jcdfi"
    rng = np.random.default_rng(3)
    x = _x(rng, start[0]["t"].shape)
    y = rng.normal(size=term.size)
    yt = term.tl(x)
    np.testing.assert_array_equal(yt[:term.obs_size], plain.tl(x))   # the observations' part is unchanged
    assert np.any(yt[term.obs_size:])
    lhs = float(np.dot(yt, y))
    ax = term.ad(y)
    rhs = sum(float(np.sum(x[k] * ax[k])) for k in ("u", "v", "t", "q", "psfc"))
    assert lhs == pytest.approx(rhs, rel=1e-12)
    # diag only: the same Jc entries, and no adjoint forcing from them
    diag, _ = _term(jm.JcDFI(use=False, penalty=1000.0, region=region))
    np.testing.assert_array_equal(diag.tl(x), yt)
    y0 = y.copy()
    y0[term.obs_size:] = 0.0
    a_diag, a_obs = diag.ad(y), term.ad(y0)
    assert all(np.array_equal(a_diag[k], a_obs[k]) for k in a_diag)


def test_identity_model_jc_is_the_coefficient_sum():
    iv, slots, start = _jc_case()
    coef = np.array([0.25, -1.0, 0.5])
    term = f4.FourDObsTerm(iv, slots, start, jcdfi=jm.JcDFI(use=True, region="domain"), jc_coef=coef)
    rng = np.random.default_rng(2)
    x = _x(rng, start[0]["t"].shape)
    y = rng.normal(size=term.size)
    lhs = float(np.dot(term.tl(x), y))
    ax = term.ad(y)
    assert lhs == pytest.approx(sum(float(np.sum(x[k] * ax[k])) for k in ("u", "v", "t", "q", "psfc")), rel=1e-12)


class _U:
    """``xa = s cv`` on u, v, t, q and psfc (a stand-in for ``U``)."""

    precision = "reference"
    dtype = np.float64
    cv_mz = (1, 0, 0, 0, 0)
    S = {"u": 1.0, "v": 1.0, "t": 0.5, "q": 1e-4, "psfc": 50.0}

    def __init__(self, nx, ny, nz):
        self.nx, self.ny, self.nz = nx, ny, nz
        self.sizes = {k: nx * ny * (1 if k == "psfc" else nz) for k in self.S}
        self.cv_size = sum(self.sizes.values())

    def apply(self, cv):
        cv = np.asarray(cv, dtype=np.float64)
        out, o = {}, 0
        for k, s in self.S.items():
            shape = (self.nx, self.ny) if k == "psfc" else (self.nx, self.ny, self.nz)
            out[k] = s * cv[o:o + self.sizes[k]].reshape(shape)
            o += self.sizes[k]
        return {"xa": out}

    def adjoint(self, xa):
        return {"cv": np.concatenate([self.S[k] * np.asarray(xa[k], dtype=np.float64).ravel() for k in self.S])}


@pytest.mark.parametrize("use", [True, False])
def test_cost_reports_jc_apart_and_uses_it_only_with_jcdfi_use(use):
    term, start = _term(jm.JcDFI(use=use, penalty=1000.0))
    plain, _ = _term(None)
    u = _U(*start[0]["t"].shape)
    cost, ref = VarCost(u, [term]), VarCost(u, [plain])
    rng = np.random.default_rng(6)
    cv = 0.01 * rng.normal(size=u.cv_size)
    j, jr = cost.calculate_j(cv, None, 1), ref.calculate_j(cv, None, 1)
    y = term.tl(u.apply(cv)["xa"])
    jc = 0.5 * float(np.sum(y[term.obs_size:] ** 2))
    assert j.jc == pytest.approx(jc, rel=1e-12) and j.jc > 0.0 and jr.jc is None
    assert j.jo == pytest.approx(jr.jo, rel=1e-14) and j.jb == jr.jb
    assert j.total == pytest.approx(jr.total + (jc if use else 0.0), rel=1e-14)
    # iter 0 (zero y): Jc is zero (da_calculate_j: only for iter > 0)
    assert cost.calculate_j(np.zeros(u.cv_size), None, 0).jc == 0.0
    # the gradient from the residual drops Jc (jcdf_flag = .false.)
    cost.calculate_j(cv, None, 1)
    ref.calculate_j(cv, None, 1)
    np.testing.assert_allclose(cost.calculate_gradj(cv, re=cost.re), ref.calculate_gradj(cv, re=ref.re),
                               rtol=1e-12, atol=1e-12)
    # the Hessian product (no residual) carries Jc's with jcdfi_use, not without
    hv, hr = cost.calculate_gradj(cv), ref.calculate_gradj(cv)
    if use:
        # J is quadratic in cv with Jc's Hessian on top: its gradient is (J(cv + e d) - J(cv - e d)) / 2e
        d = rng.normal(size=u.cv_size)
        e = 1e-3
        zero_d = [np.zeros_like(t) for t in cost.d]
        cost.set_innovations(zero_d)
        jp = cost.calculate_j(cv + e * d, None, 1).total
        jn = cost.calculate_j(cv - e * d, None, 1).total
        assert float(np.dot(hv, d)) == pytest.approx((jp - jn) / (2 * e), rel=1e-7)
        assert not np.allclose(hv, hr)
    else:
        np.testing.assert_allclose(hv, hr, rtol=1e-12, atol=1e-12)


def test_minimise_logs_final_jc():
    from woof.da.var.minimise import minimise_cg

    term, start = _term(jm.JcDFI(use=True, penalty=1000.0))
    u = _U(*start[0]["t"].shape)
    r = minimise_cg(VarCost(u, [term]), 1, ntmax=5)
    assert r.jc_final is not None and r.jc_final > 0.0
    assert any(ln.startswith("   Final value of Jc           = ") for ln in r.lines)
    plain, _ = _term(None)
    assert minimise_cg(VarCost(u, [plain]), 1, ntmax=5).jc_final is None


def test_cost_sums_jc_over_terms_and_adds_only_the_used():
    use, start = _term(jm.JcDFI(use=True, penalty=1000.0))
    diag, _ = _term(jm.JcDFI(use=False, penalty=10.0))
    plain, _ = _term(None)
    u = _U(*start[0]["t"].shape)
    cv = 0.01 * np.random.default_rng(11).normal(size=u.cv_size)
    j_use = VarCost(u, [use]).calculate_j(cv, None, 1)
    j_diag = VarCost(u, [diag]).calculate_j(cv, None, 1)
    j = VarCost(u, [use, diag]).calculate_j(cv, None, 1)
    jr = VarCost(u, [plain, plain]).calculate_j(cv, None, 1)
    assert j.jc == pytest.approx(j_use.jc + j_diag.jc, rel=1e-13)
    assert j.total == pytest.approx(jr.total + j_use.jc, rel=1e-13)


def test_value_and_gradient_keeps_jc():
    """``da_check_gradient`` (``test_gradient``) keeps Jc's forcing: the gradient is J's."""
    term, start = _term(jm.JcDFI(use=True, penalty=1000.0))
    u = _U(*start[0]["t"].shape)
    cost = VarCost(u, [term])
    rng = np.random.default_rng(12)
    cv, d = 0.01 * rng.normal(size=u.cv_size), rng.normal(size=u.cv_size)
    _, g = cost.value_and_gradient(cv)
    e = 1e-4
    jp = cost.calculate_j(cv + e * d, None, 1).total
    jn = cost.calculate_j(cv - e * d, None, 1).total
    assert float(np.dot(g, d)) == pytest.approx((jp - jn) / (2 * e), rel=1e-7)


def test_minimise_zero_cost_still_reports_jc():
    from woof.da.var.minimise import minimise_cg

    term, start = _term(jm.JcDFI(use=True, penalty=1000.0))
    u = _U(*start[0]["t"].shape)
    cost = VarCost(u, [term])
    cost.set_innovations([np.zeros_like(t) for t in cost.d])
    r = minimise_cg(cost, 1, ntmax=5)
    assert r.j_final == 0.0 and r.jc_final == 0.0
    assert any(ln.startswith("   Final value of Jc           = ") for ln in r.lines)


def _radiance(shape, rng, with_varbc=True):
    """Two slots' radiance batches on ``shape`` (tests/test_var_fgat_radiance.py's ``_fourd``)."""
    from woof.da.var import radiance as rad
    from woof.da.var import varbc as vbc
    from test_var_radiance import _batch
    from test_var_varbc import _extras

    nx, ny, nz = shape
    b1 = _extras(_batch(rng, nx, ny, nz, n=25, nchan=3), rng, nz)
    b2 = _extras(_batch(rng, nx, ny, nz, n=15, nchan=3), rng, nz)
    b2.slot = 1
    vb = vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17))}) if with_varbc else None
    if vb is not None:
        for b, bc in zip((b1, b2), vb.bias_all([b1, b2])):
            b.inv = b.inv - bc
    term = rad.RadianceTerm([b1, b2], shape)
    return vb.attach(term) if vb is not None else term


@pytest.mark.parametrize("with_varbc", [False, True])
def test_fourd_term_with_radiances_and_jc_is_its_transpose(with_varbc):
    """Radiances with ``jcdfi_use`` (plan 4D.6.R-b): WRFDA's ``y`` holds the
    conventional slots, the radiances, then ``Jc``'s entries
    (``da_transform_vtoy.inc``; ``da_varbc_tl`` after the slot loop), and the
    adjoint adds the radiances' slot forcings and ``Jc``'s DFI forcing in one
    model adjoint.  Each part is the term without the other's, word for word,
    and the whole is its own transpose (VarBC's block included)."""
    iv, slots, start = _jc_case()
    shape = start[0]["t"].shape
    nsteps = 3
    coef = np.random.default_rng(1).normal(size=nsteps + 1)

    def term(jcdfi, radiance):
        model = w4.WindowModel(FakeWindow(*shape, nsteps), nsteps, to_device=np.asarray, to_host=np.asarray)
        return f4.FourDObsTerm(iv, slots, start, model=model, jcdfi=jcdfi, jc_coef=coef,
                               **({} if radiance is None else {"radiance": radiance}))

    jc = jm.JcDFI(use=True, penalty=1000.0)
    rterm = _radiance(shape, np.random.default_rng(5), with_varbc)
    both, rad_only, jc_only = term(jc, rterm), term(None, rterm), term(jc, None)
    assert both.nconv == jc_only.nconv and both.obs_size == rad_only.size
    assert both.size == rad_only.size + (jc_only.size - jc_only.obs_size)
    assert [k for k, _ in both.jo_split()][-2:] == ["radiance", "jcdfi"]
    assert both.control_size == (rterm.control_size if with_varbc else 0)
    rng = np.random.default_rng(3)
    x = _x(rng, shape)
    if with_varbc:
        x["varbc"] = rng.standard_normal(both.control_size)
    yt = both.tl(x)
    np.testing.assert_array_equal(yt[:both.obs_size], rad_only.tl(x))
    np.testing.assert_array_equal(yt[both.obs_size:], jc_only.tl({k: v for k, v in x.items() if k != "varbc"})
                                  [jc_only.obs_size:])
    y = rng.normal(size=both.size)
    ax = both.ad(y)
    rhs = sum(float(np.sum(x[k] * ax[k])) for k in ("u", "v", "t", "q", "psfc"))
    if with_varbc:
        rhs += float(np.dot(x["varbc"], ax["varbc"]))
    assert float(np.dot(yt, y)) == pytest.approx(rhs, rel=1e-12)


def test_radiances_with_jcdfi_are_not_refused(monkeypatch):
    """The radiance and ``jcdfi`` checks pass: ``_fgat_refusals`` reaches the window
    (the first guess's time, after every argument-only refusal) with both set."""
    from woof.da.var import analysis, fgat

    class _R:
        sensor = "seviri_m10"

    class _Reached(Exception):
        pass

    def _reached(*args, **kwargs):
        raise _Reached

    monkeypatch.setattr(analysis, "_var4d_refusals", lambda *args, **kwargs: None)   # reads the headers
    monkeypatch.setattr(fgat, "first_guess_time", _reached)
    var4d = f4.Var4D(jcdfi=jm.JcDFI(use=True, penalty=1000.0), time_step=360)
    assert var4d.jcdfi.active
    with pytest.raises(_Reached):
        analysis._fgat_refusals([], [], None, window_minutes=None, time_window=None, max_ext_its=1,
                                radiances=[_R()], xb_override=None, ensemble=None, hybrid=None, var4d=var4d)
