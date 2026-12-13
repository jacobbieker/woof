"""Hybrid 4D-Var: WRFDA's ``var4d`` with ``ensdim_alpha > 0`` (``analyse(var4d=..., ensemble=..., hybrid=...)``;
docs/dev/WRFDA-4DVAR-PLAN.md 4D.6.H4).

Breakage this prevents:

- the alpha control variable missing from the 4D-Var cost, or the TL model
  started from the static increment alone (WRFDA starts it from the static
  plus the ensemble increment, ``da_transform_vtoy.inc:45-50``): loop 1's
  minimisation must be the same words whichever analysis is written;
- ``Var4D.hybrid_increment`` not doing what it says: ``"add"`` (the default,
  a correction) writes and reruns from the background plus both increments,
  ``"wrfda"`` (WRFDA's ``da_solve.inc:1030-1033``) from the background plus the
  static increment only, while ``Je`` keeps the alphas in ``cvt`` either way;
- ``"wrfda"``'s increment not being 3D-Var's static ``U`` on the static block
  (``da_transform_vtox`` on ``xhat(1:size_jb)``, then ``xtoxa``), or ``"add"``'s
  not being the hybrid ``U``'s;
- the hybrid accepted with what WRFDA does not run under ``var4d``
  (``use_4denvar``, an ensemble per slot) or with ``var4d_lbc`` (not ported),
  or an unknown ``hybrid_increment``, and the CLI's refusals and flag;
- the next loop's boundary tables not from the hybrid TL start, or
  ``write_increments`` (exact mode) not mixing them as WRFDA does: values from
  the static analysis, tendencies from the hybrid start.

Against WRFDA itself: tests/test_var_outer4d.py ``test_l1_hybrid_against_wrfda``
(lane L1 with ``run_4dvar.sh`` ``ENS=10``, CUDA).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from woof.da.var import fourd as f4
from woof.da.var import hybrid as hy
from woof.da.var import outer4d as o4
from woof.da.var.cost import VarCost

from test_var_outer4d import NX, NY, NZ, SIGMA_B, SIGMA_O, SpyIdentity, _fake_pieces, h

NE = 3
JB_FACTOR = JE_FACTOR = 2.0


class ToyHybridU:
    """A hybrid ``U``: the static ``SIGMA_B v_s`` plus ``sum_n alpha_n ep_n`` (one alpha per point and member),
    ``[v_s, alpha]`` as WRFDA's ``[jb, je]``."""

    precision = "reference"
    dtype = np.float64
    nx, ny, nz = NX, NY, NZ
    cv_mz = (NZ, 0, 0, 0, 0)
    cv_size_jb = NX * NY * NZ
    cv_size = NX * NY * NZ * (1 + NE)

    def __init__(self, ep):
        self.ep = ep
        self.xb = {"c1h": None, "c2h": None}

    def split(self, cv):
        cv = np.asarray(cv, dtype=np.float64)
        return ({"t": SIGMA_B * cv[:self.cv_size_jb].reshape(NX, NY, NZ)},
                cv[self.cv_size_jb:].reshape(NX, NY, NZ, NE), None)

    def apply(self, cv):
        static, vp, _ = self.split(cv)
        return {"xa": {"t": static["t"] + np.sum(vp * self.ep, axis=-1)}}

    def adjoint(self, xa):
        t = np.asarray(xa["t"], dtype=np.float64)
        return {"cv": np.concatenate([SIGMA_B * t.ravel(), (t[..., None] * self.ep).ravel()])}


def _hybrid_pieces(monkeypatch):
    from woof.da.var import reference as ref

    A, bg, y, fg, stamps = _fake_pieces(monkeypatch)
    ep = np.random.default_rng(12).normal(0.0, 0.6, (NX, NY, NZ, NE))
    built = []

    def hybrid_cost(b, xb, obs, ens, cfg, vertloc=None):
        built.append((ens, cfg, vertloc))
        return VarCost(ToyHybridU(ens), obs[0], jb_factor=JB_FACTOR, je_factor=JE_FACTOR)

    toy_xb = A.wrftoxb
    monkeypatch.setattr(A, "wrftoxb", lambda f, landuse_table=None: (
        dict(toy_xb(f)[0], ds=3000.0, znw=None, ptop=5000.0), toy_xb(f)[1]))
    monkeypatch.setattr(hy, "hybrid_cost", hybrid_cost)
    monkeypatch.setattr(ref, "xtoxa", lambda xa, xb, c1h, c2h: dict(xa))   # the toy has no pressure
    return A, bg, y, fg, stamps, ep, built


def _run(A, bg, fg, stamps, ep, how, calls):
    def nl_model(it, state):
        calls.append(state.fields["t"].copy())
        return o4.Trajectory(slots=[fg(state.fields["t"], s) for s in stamps])

    first = [fg(bg, s) for s in stamps]
    xb, grid = A.wrftoxb(first[0])
    cfg = hy.HybridConfig(je_factor=JE_FACTOR)
    return A._analyse_var4d(None, first[0], xb, grid, ["o"] * 3, first, "proj",
                            {"time_window_min": stamps[0], "time_window_max": stamps[-1]},
                            f4.Var4D(model=SpyIdentity(), nl_model=nl_model, hybrid_increment=how),
                            max_ext_its=2, ntmax=30, eps=1e-8, check_rh=0, landuse_table=None, write=None,
                            timings={}, t0=time.perf_counter(), ensemble=ep, hybrid=cfg, vertloc="vl")


def test_hybrid_increment_add_and_wrfda_through_the_pieces(monkeypatch):
    """Two outer loops on the toy: loop 1 is the same minimisation either way;
    ``"add"`` reruns from (and writes) the background plus both increments,
    ``"wrfda"`` plus the static one; loop 2's ``J0`` carries ``Jb + Je`` of
    loop 1's ``xhat``, and the corrected start fits the observations better."""
    A, bg, y, fg, stamps, ep, built = _hybrid_pieces(monkeypatch)
    runs, starts = {}, {}
    for how in ("add", "wrfda"):
        starts[how] = []
        runs[how] = _run(A, bg, fg, stamps, ep, how, starts[how])
    assert all(b[0] is ep and b[2] == "vl" for b in built) and len(built) == 4   # one cost per loop
    add, wrf = runs["add"], runs["wrfda"]
    assert add.cg[0].j == wrf.cg[0].j and np.array_equal(add.cg[0].xhat, wrf.cg[0].xhat)
    u = ToyHybridU(ep)
    x1 = np.asarray(add.cg[0].xhat)
    static1, full1 = u.split(x1)[0]["t"], u.apply(x1)["xa"]["t"]
    ens1 = full1 - static1
    assert np.max(np.abs(ens1)) > 0.05 * np.max(np.abs(static1))   # the ensemble part is not negligible
    np.testing.assert_array_equal(starts["add"][0], bg + full1)
    np.testing.assert_array_equal(starts["wrfda"][0], bg + static1)
    for how, r in runs.items():
        x2 = np.asarray(r.cg[1].xhat)
        want = u.apply(x2)["xa"]["t"] if how == "add" else u.split(x2)[0]["t"]
        np.testing.assert_array_equal(r.xa["t"], want)
        np.testing.assert_array_equal(r.wrf["T"], starts[how][0] + want)
        np.testing.assert_array_equal(r.cvt, x1 + x2)
    # loop 2 starts at Jb + Je of loop 1's xhat (from the first guess) plus Jo at the rerun's start
    nb = ToyHybridU.cv_size_jb
    jbe = 0.5 * JB_FACTOR * float(x1[:nb] @ x1[:nb]) + 0.5 * JE_FACTOR * float(x1[nb:] @ x1[nb:])
    jo = {how: 0.5 * float(np.sum(((y - np.concatenate([h(starts[how][0])] * 3)) / SIGMA_O) ** 2))
          for how in runs}
    for how, r in runs.items():
        assert r.cg[1].j[0] == pytest.approx(jbe + jo[how], rel=1e-12)
    assert jo["add"] < jo["wrfda"]


class ToyHybridU5(ToyHybridU):
    """:class:`ToyHybridU` with the zero ``u``, ``v``, ``q``, ``psfc`` the boundary tables read."""

    def split(self, cv):
        static, vp, rest = super().split(cv)
        return dict(static, **{k: np.zeros_like(static["t"]) for k in ("u", "v", "q", "psfc")}), vp, rest

    def apply(self, cv):
        xa = super().apply(cv)["xa"]
        return {"xa": dict(xa, **{k: np.zeros_like(xa["t"]) for k in ("u", "v", "q", "psfc")})}


class TableModel(SpyIdentity):
    """The identity TL with one boundary table: its value the TL start's ``t``, its tendency minus that
    over an hour (``lbc_{f}_{side}`` / ``lbc_{f}_{side}_t``, as WindowModel's)."""

    def __init__(self):
        super().__init__()
        self.added = []

    def boundary_increment(self, g0):
        return {"lbc_t_xs": g0["t"].copy(), "lbc_t_xs_t": -g0["t"] / 3600.0}

    def add_boundary_increment(self, inc):
        self.added.append(inc)


@pytest.mark.parametrize(("how", "write_increments"),
                         [("add", False), ("add", True), ("wrfda", False), ("wrfda", True)])
def test_hybrid4d_boundary_tables_and_write_increments(monkeypatch, how, write_increments):
    """Loop 1's tables for loop 2 come from the last TL start, the hybrid increment
    (``da_transfer_xatowrf.inc:665-727``), whichever analysis is written; only ``"wrfda"``
    with ``write_increments`` mixes them as WRFDA's ``da_transfer_xatoanalysis`` does:
    values from the static analysis, tendencies from the hybrid start."""
    from woof.da.var import transfer4d as t4

    A, bg, y, fg, stamps, ep, _ = _hybrid_pieces(monkeypatch)
    monkeypatch.setattr(hy, "hybrid_cost", lambda b, xb, obs, ens, cfg, vertloc=None: VarCost(
        ToyHybridU5(ens), obs[0], jb_factor=JB_FACTOR, je_factor=JE_FACTOR))
    monkeypatch.setattr(t4, "xa_to_tl", lambda x, xb, grid, press=None, ph=None: {"t": np.array(x["t"])})
    model = TableModel()

    def nl_model(it, state):
        return o4.Trajectory(slots=[fg(state.fields["t"], s) for s in stamps])

    first = [fg(bg, s) for s in stamps]
    xb, grid = A.wrftoxb(first[0])
    r = A._analyse_var4d(None, first[0], xb, grid, ["o"] * 3, first, "proj",
                         {"time_window_min": stamps[0], "time_window_max": stamps[-1]},
                         f4.Var4D(model=model, nl_model=nl_model, hybrid_increment=how,
                                  write_increments=write_increments),
                         max_ext_its=2, ntmax=30, eps=1e-8, check_rh=0, landuse_table=None, write=None,
                         timings={}, t0=time.perf_counter(), ensemble=ep, hybrid=hy.HybridConfig(je_factor=JE_FACTOR),
                         vertloc="vl")
    assert len(model.added) == 1   # after loop 1 only: the last loop's analysis is not rerun
    u = ToyHybridU(ep)
    x1 = np.asarray(r.cg[0].xhat)
    static1, full1 = u.split(x1)[0]["t"], u.apply(x1)["xa"]["t"]
    inc = model.added[0]
    np.testing.assert_array_equal(inc["lbc_t_xs_t"], -full1 / 3600.0)
    mixed = how == "wrfda" and write_increments
    np.testing.assert_array_equal(inc["lbc_t_xs"], static1 if mixed else full1)


def test_hybrid4d_increment_is_the_hybrid_u_or_its_static_part():
    """On a real :class:`~woof.da.var.hybrid.HybridReferenceU`: ``"wrfda"`` is
    3D-Var's ``U`` (``xa_from_cv``) on the static block word for word, and
    ``"add"`` is the hybrid ``U`` (static plus ``xtoxa`` of the ensemble part)."""
    from test_var_hybrid import _setup

    from woof.da.var import reference as ref
    from woof.da.var.analysis import _XBU, _hybrid4d_increment, xa_from_cv

    b, xb, ep, cfg, obs = _setup()
    u = hy.hybrid_cost(b, xb, obs, ep, cfg).u
    cv = np.random.default_rng(3).standard_normal(u.cv_size)
    static = _hybrid4d_increment(u, cv, "wrfda")
    full = _hybrid4d_increment(u, cv, "add")
    want = xa_from_cv(b, {k: xb[k] for k in _XBU}, cv[:u.cv_size_jb])
    for k in ("u", "v", "t", "q", "psfc", "p", "rho"):
        np.testing.assert_array_equal(static[k], want[k], err_msg=k)
        np.testing.assert_array_equal(full[k], u.apply(cv)["xa"][k], err_msg=k)
    _, vp, _ = u.split(cv)
    ens = ref.xtoxa(hy.flow_xa(vp, u.ep), u.xb, u.xb["c1h"], u.xb["c2h"])   # xtoxa is linear
    for k in ("u", "v", "t", "q", "psfc", "p", "rho"):
        d = full[k] - static[k]
        assert float(np.max(np.abs(d))) > 0.0, k
        np.testing.assert_allclose(d, ens[k], rtol=0, atol=1e-12 * float(np.max(np.abs(full[k]))), err_msg=k)


def _headers(tmp_path):
    from test_var_fourd import _wrf_file

    fgs = [_wrf_file(tmp_path / f"fg0{n}", f"2008-02-05_{11 + n}:00:00") for n in range(1, 8)]
    obs = []
    for n in range(1, 8):
        (tmp_path / f"ob0{n}.ascii").write_text(f"slot {n}\n")
        obs.append(tmp_path / f"ob0{n}.ascii")
    return fgs, obs


def test_analyse_hybrid4d_refusals_before_reading_anything(tmp_path):
    """Refused from the arguments and the headers (no fields, no ``be.dat``):
    ``use_4denvar`` or an ensemble per slot under ``var4d``, ``var4d_lbc``, an
    unknown ``hybrid_increment``.  The hybrid itself is no longer refused: the
    run gets past every refusal and fails reading the header-only files."""
    from woof.da.var.analysis import analyse

    fgs, obs = _headers(tmp_path)
    be = tmp_path / "missing-be.dat"
    rng = np.random.default_rng(5)
    ens = hy.Ensemble.from_members({k: rng.standard_normal((2, 3, 3) if k == "ps" else (2, 3, 3, 2))
                                    for k in hy.FIELDS})
    kw = dict(fgat=fgs, time_window=("2008-02-05_12:00:00", "2008-02-05_18:00:00"))
    cfg = hy.HybridConfig(je_factor=2.0)
    with pytest.raises(ValueError, match="one ensemble at the window's start"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(), ensemble=ens, hybrid=hy.HybridConfig(je_factor=2.0,
                                                                                         use_4denvar=True), **kw)
    with pytest.raises(ValueError, match="one ensemble at the window's start"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(), ensemble=[ens] * 7, hybrid=cfg, **kw)
    with pytest.raises(ValueError, match="hybrid_increment must be one of"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(hybrid_increment="total"), ensemble=ens, hybrid=cfg, **kw)
    with pytest.raises(NotImplementedError, match="hybrid 4D-Var with var4d_lbc"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(lbc=True, lbc_first_guess=fgs[-1]), ensemble=ens, hybrid=cfg,
                **kw)
    with pytest.raises(ValueError, match="je_factor must be given"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(), ensemble=ens, hybrid=hy.HybridConfig(), **kw)
    with pytest.raises(ValueError, match="needs both an ensemble and a HybridConfig"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(), ensemble=ens, **kw)
    with pytest.raises(Exception) as exc:
        analyse(be, obs, fgs[0], var4d=f4.Var4D(), ensemble=ens, hybrid=cfg, **kw)
    assert not isinstance(exc.value, NotImplementedError) and "hybrid" not in str(exc.value)


def test_cli_hybrid4d_flag_and_refusals(tmp_path, capsys):
    from test_var_4dvar_cli import _argv, _files

    from woof.cli import build_parser, main
    from woof.var_cli import _var4d_kwargs

    obs, fgs = _files(tmp_path)
    ep = tmp_path / "ep"
    ep.mkdir()
    base = ("--4dvar", "--tl", "identity")
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, *base, "--ep-dir", str(ep))))
    assert kw["var4d"].hybrid_increment == "add" and recipe["hybrid_increment"] == "add"
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, *base, "--ep-dir", str(ep),
                                                               "--var4d-hybrid-increment", "wrfda")))
    assert kw["var4d"].hybrid_increment == "wrfda" and recipe["hybrid_increment"] == "wrfda"
    kw, recipe = _var4d_kwargs(build_parser().parse_args(_argv(tmp_path, obs, fgs, *base)))
    assert "hybrid_increment" not in recipe
    for extra, match in (
            (("--var4d-hybrid-increment", "wrfda"), "--var4d-hybrid-increment need --4dvar"),
            ((*base, "--var4d-hybrid-increment", "wrfda"), "--var4d-hybrid-increment needs an ensemble"),
            ((*base, "--ep-dir", str(ep), "--4denvar"), "--4denvar and --fgat-ep-dir are 4DEnVar's"),
            ((*base, "--fgat-ep-dir", str(ep)), "--4denvar and --fgat-ep-dir are 4DEnVar's"),
            ((*base, "--ep-dir", str(ep), "--var4d-lbc", "--var4d-lbc-first-guess", str(fgs[-1]),
              "--var4d-lbc-out", str(tmp_path / "lbc")), "with the hybrid and --var4d-lbc is not ported")):
        assert main(_argv(tmp_path, obs, fgs, *extra)) == 2, extra
        assert match in capsys.readouterr().err, extra
    assert not (tmp_path / "out").exists()
