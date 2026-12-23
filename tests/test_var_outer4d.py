"""WRFDA 4D-Var's outer loops (woof.da.var.outer4d, ``analyse(var4d=..., max_ext_its=...)``; PR 4D.4).

Breakage this prevents:

- an outer loop that does not follow ``da_solve``: ``cvt`` not the sum of
  every loop's ``xhat``, ``Jb`` measured from the previous analysis rather
  than the first guess (loop 2's starting ``J`` must be the nonlinear ``J``
  at loop 1's analysis), an increment added twice or not carried, the
  rerun not started from the analysis, or the TL model not relinearised
  about the rerun (a toy with the identity TL model, and the real window);
- an outer loop run without a nonlinear model, a rerun that is not a
  :class:`~woof.da.var.outer4d.Trajectory`, a TL model that cannot be
  relinearised, or a rerun whose slots are off the window, accepted;
- WRFDA's ``var4d_bin``/``time_step`` rules not enforced, or the window
  model's slot spacing not matching them;
- the window model run on Metal (no binary64 there);
- on P3a's real window (dry, periodic, binary64): two outer loops not
  lowering ``J``, the relinearised window not its own transpose, or its TL
  not the finite-difference limit of the nonlinear rerun (the L2-style
  OSSE, ``tests/_var4d_osse.py``; host backend here, ``cuda`` on pb with
  ``WOOF_TEST_VAR4D_BACKEND=cuda``).

Against WRFDA itself: the 4D.4 L1 gate, lane L1 with ``max_ext_its`` 1 or 2
(``WOOF_WRFDA471_4DVAR_L1_DIR``, CUDA; tests/_var4d_l1.py).
The 4D.5 L0 gate, the tutorial as shipped with full physics, WRFPLUS's
simplified physics in the TL/AD (``WOOF_WRFDA471_4DVAR_L0_DIR``, CUDA;
tests/_var4d_l0.py).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from woof.da.var import fourd as f4
from woof.da.var import outer4d as o4
from woof.da.var import window4d as w4
from woof.da.var.cost import VarCost
from woof.da.var.minimise import minimise

ROOT = Path(__file__).resolve().parents[1]
NX, NY, NZ = 4, 3, 2
SIGMA_B, SIGMA_O = 0.7, 0.3


# ------------------------------------------------------------ a toy with WRFDA's loop structure


class ToyU:
    precision = "reference"
    dtype = np.float64
    nx, ny, nz = NX, NY, NZ
    cv_mz = (NZ, 0, 0, 0, 0)
    cv_size = NX * NY * NZ

    def apply(self, cv):
        return {"xa": {"t": SIGMA_B * np.asarray(cv, dtype=np.float64).reshape(NX, NY, NZ)}}

    def adjoint(self, xa):
        return {"cv": SIGMA_B * np.asarray(xa["t"], dtype=np.float64).ravel()}


IDX = np.array([0, 3, 7, 11, 13, 18, 22])


def h(s):
    """The nonlinear observation operator: ``s + 0.05 s^2`` at ``IDX``."""
    s = s.ravel()[IDX]
    return s + 0.05 * s * s


class ToyTerm:
    """``H'_n M'`` over the slots, ``M`` the TL model (the identity here), ``H'_n`` about slot ``n``'s state."""

    def __init__(self, model, slots, d):
        self.model, self.slots = model, slots
        self.d = np.asarray(d, dtype=np.float64)
        self.err = np.full(self.d.size, SIGMA_O)
        self.mask = np.ones(self.d.size, bool)

    def jo_split(self):
        return [("sound", [("t", np.arange(self.d.size))])]

    def tl(self, x):
        gs = self.model.tl({"t_2": np.asarray(x["t"], dtype=np.float64)}, len(self.slots))
        return np.concatenate([(1.0 + 0.1 * s.ravel()[IDX]) * g["t_2"].ravel()[IDX] for g, s in zip(gs, self.slots)])

    def ad(self, y):
        m = IDX.size
        forcings = []
        for n, s in enumerate(self.slots):
            flat = np.zeros(NX * NY * NZ)
            np.add.at(flat, IDX, (1.0 + 0.1 * s.ravel()[IDX]) * y[n * m:(n + 1) * m])
            forcings.append({"t_2": flat.reshape(NX, NY, NZ)})
        return {"t": self.model.ad(forcings)["t_2"]}


class SpyIdentity(f4.IdentityModel):
    def __init__(self):
        self.relinearised = []

    def relinearise(self, trajectory):
        self.relinearised.append(trajectory)


def _toy(nslots=3, model=None):
    """A persistence nonlinear model (every slot is the start) with the identity TL: the pair WRFPLUS's
    ``enable_identity`` makes when the trajectory does not move."""
    rng = np.random.default_rng(4)
    bg = rng.normal(0.0, 1.0, (NX, NY, NZ))
    truth = bg + rng.normal(0.0, 1.5, (NX, NY, NZ))
    y = np.concatenate([h(truth)] * nslots)
    model = model or SpyIdentity()
    calls = []

    def run(x0):
        return o4.Trajectory(slots=[x0] * nslots)

    def nl_model(it, x0):
        calls.append((it, x0.copy()))
        return run(x0)

    def jo_nl(x0):
        d = y - np.concatenate([h(x0)] * nslots)
        return 0.5 * float(np.sum((d / SIGMA_O) ** 2)), d

    def setup(it, trajectory):
        _, d = jo_nl(trajectory.slots[0])
        return VarCost(ToyU(), ToyTerm(model, trajectory.slots, d)), trajectory.slots[0]

    def update(it, x0, xhat):
        return x0 + SIGMA_B * np.asarray(xhat).reshape(NX, NY, NZ)

    return dict(bg=bg, run=run, nl_model=nl_model, setup=setup, update=update, jo_nl=jo_nl, calls=calls,
                model=model)


def test_two_outer_loops_follow_da_solve():
    t = _toy()
    results, cvt, final, x_last = o4.outer_loops(t["setup"], t["update"], t["run"](t["bg"]), max_ext_its=2,
                                                 nl_model=t["nl_model"], model=t["model"], ntmax=[30, 20], eps=1e-8)
    x1, x2 = (np.asarray(r.xhat) for r in results)
    # cvt is every loop's xhat summed (da_solve.inc line 995)
    np.testing.assert_array_equal(cvt, x1 + x2)
    # the rerun starts from loop 1's analysis, the model is relinearised about it, loop 2 is about it
    a1 = t["bg"] + SIGMA_B * x1.reshape(NX, NY, NZ)
    assert [c[0] for c in t["calls"]] == [2]
    np.testing.assert_array_equal(t["calls"][0][1], a1)
    assert len(t["model"].relinearised) == 1 and t["model"].relinearised[0].slots[0] is not None
    np.testing.assert_array_equal(x_last, a1)
    # each loop's xa is its own xhat's, added to the state the loop was about (da_solve.inc line 1032)
    np.testing.assert_allclose(final, t["bg"] + SIGMA_B * (x1 + x2).reshape(NX, NY, NZ), rtol=0, atol=1e-14)
    # Jb from the FIRST guess: loop 2 starts at 0.5 |cvt_1|^2 + Jo at loop 1's analysis (nonlinear)
    jo1, _ = t["jo_nl"](a1)
    assert results[1].j[0] == pytest.approx(0.5 * float(x1 @ x1) + jo1, rel=1e-13)
    jo2, _ = t["jo_nl"](final)
    j_nl = [t["jo_nl"](t["bg"])[0], 0.5 * float(x1 @ x1) + jo1, 0.5 * float(cvt @ cvt) + jo2]
    assert j_nl[1] < 0.5 * j_nl[0] and j_nl[2] < j_nl[1]
    assert results[1].j_final <= results[1].j[0]
    assert results[0].iterations <= 30 and results[1].iterations <= 20
    assert [r.it for r in results] == [1, 2]


def test_one_loop_is_minimise_word_for_word():
    t = _toy(model=f4.IdentityModel())
    first = t["run"](t["bg"])
    results, cvt, _, _ = o4.outer_loops(t["setup"], t["update"], first, max_ext_its=1, ntmax=10, eps=1e-3)
    cost, _ = t["setup"](1, first)
    ref, cvt_ref = minimise(cost, max_ext_its=1, ntmax=10, eps=1e-3)
    assert results[0].lines == ref[0].lines
    np.testing.assert_array_equal(cvt, cvt_ref)


def test_outer_loop_refusals():
    t = _toy()
    first = t["run"](t["bg"])
    with pytest.raises(NotImplementedError, match="needs nl_model"):
        o4.outer_loops(t["setup"], t["update"], first, max_ext_its=2, model=t["model"])
    with pytest.raises(ValueError, match="max_ext_its"):
        o4.outer_loops(t["setup"], t["update"], first, max_ext_its=0)
    with pytest.raises(TypeError, match="not a Trajectory"):
        o4.outer_loops(t["setup"], t["update"], first, max_ext_its=2, nl_model=lambda it, x: [x] * 3,
                       model=t["model"], ntmax=2)
    with pytest.raises(TypeError, match="no relinearise"):
        o4.outer_loops(t["setup"], t["update"], first, max_ext_its=2, nl_model=t["nl_model"], model=object(),
                       ntmax=2)

    def shrinking(it, trajectory):
        cost, ctx = t["setup"](it, trajectory)
        if it > 1:
            cost.cv_size -= 1
        return cost, ctx

    with pytest.raises(ValueError, match="outer loop 2: the control vector"):
        o4.outer_loops(shrinking, t["update"], first, max_ext_its=2, nl_model=t["nl_model"], model=t["model"],
                       ntmax=2)


# ------------------------------------------------------------ the window model's relinearisation


def _fake_window(**kw):
    from test_var_window4d import FakeWindow

    return FakeWindow(3, 2, 2, 4, **kw)


def test_window_model_relinearises_about_the_rerun():
    from test_var_window4d import HALO, _tl_state

    win = _fake_window()
    model = w4.WindowModel(win, 2, to_device=np.asarray, to_host=np.asarray)
    states = [{n: v + 10.0 * k for n, v in win._start.items()} for k in range(5)]
    end = model.relinearise(o4.Trajectory(slots=[], states=states))
    assert win._external and win._checkpoints[3]["u"][0, 0, 0] == 31.0 and end is states[4]
    # the base check reads the stored end for the last slot
    grids = [(None, {g: w4.from_window(states[2 * n][w]) for g, w in w4._BASE.items()}) for n in range(3)]
    assert max(model.check_base(grids).values()) == 0.0
    # still its own transpose after the switch
    rng = np.random.default_rng(1)
    g0, fs = _tl_state(rng, 3, 2, 2), [_tl_state(rng, 3, 2, 2) for _ in range(3)]
    from woof.da.var import transfer4d as t4

    dot = lambda a, b: sum(float(np.sum(a[k] * b[k])) for k in t4.TL_KEYS)  # noqa: E731
    assert sum(dot(g, f) for g, f in zip(model.tl(g0, 3), fs)) == pytest.approx(dot(g0, model.ad(fs)), rel=1e-12)
    with pytest.raises(ValueError, match="per-step states"):
        model.relinearise(o4.Trajectory(slots=[]))
    # a specified window under halo_start="wrfplus": the rerun's state 0 must carry the reset halo
    win = _fake_window(halo=True)
    model = w4.WindowModel(win, 2, to_device=np.asarray, to_host=np.asarray)
    bad = [{n: v + k for n, v in win._start.items()} for k in range(5)]
    bad[0] = dict(bad[0], **{HALO: bad[0][HALO] + 1.0})
    with pytest.raises(ValueError, match="halo"):
        model.relinearise(o4.Trajectory(slots=[], states=bad))
    assert not getattr(win, "_external", False)   # refused before the base moved
    f4.IdentityModel().relinearise(o4.Trajectory(slots=[]))   # nothing to relinearise


def test_window_model_is_refused_on_metal(monkeypatch):
    from woof import backend

    win = _fake_window()
    monkeypatch.setattr(backend, "active", lambda: "mlx")
    with pytest.raises(NotImplementedError, match="Metal"):
        w4.WindowModel(win, 2)
    w4.WindowModel(win, 2, to_device=np.asarray, to_host=np.asarray)   # host arrays: no device, no refusal
    monkeypatch.setattr(backend, "active", lambda: "host")
    w4._refuse_metal()


@pytest.mark.skipif(os.environ.get("WOOF_BACKEND", "").lower() not in ("mlx", "metal"),
                    reason="the Metal arm (WOOF_BACKEND=mlx)")
def test_window_model_on_the_metal_backend_is_refused():
    from woof import backend

    assert backend.active() == "mlx"
    with pytest.raises(NotImplementedError, match="binary64"):
        w4.WindowModel(_fake_window(), 2)


# ------------------------------------------------------------ WRFDA's window rules


def test_check_var4d_bins():
    w = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
    assert f4.check_var4d_bins(*w, 7, var4d_bin=3600, time_step=360) == {
        "var4d_bin": 3600, "num_fgat_time": 7, "steps_per_bin": 10}
    assert f4.check_var4d_bins(*w, 7) == {"var4d_bin": 3600, "num_fgat_time": 7, "steps_per_bin": None}
    # var4d_bin below time_step becomes time_step (WRFDA's nl_set_var4d_bin)
    assert f4.check_var4d_bins(*w, 61, var4d_bin=60, time_step=360)["var4d_bin"] == 360
    # the window in whole minutes, as da_get_julian_time reads it
    assert f4.check_var4d_bins("2008-02-05_12:00:30", "2008-02-05_18:00:00", 7)["var4d_bin"] == 3600
    for kw, match in ((dict(var4d_bin=5000), "evenly divisible by var4d_bin"),
                      (dict(var4d_bin=3600, time_step=7), "var4d_bin must be evenly divisible by time_step"),
                      (dict(var4d_bin=1800), "makes 13 slots"),
                      (dict(time_step=0), "time_step"),
                      (dict(var4d_bin=3600.5), "whole number of seconds")):
        with pytest.raises(ValueError, match=match):
            f4.check_var4d_bins(*w, 7, **kw)
    with pytest.raises(ValueError, match="give var4d_bin"):
        f4.check_var4d_bins("2008-02-05_12:00:00", "2008-02-05_12:10:00", 8)   # 600 s in 7 bins
    with pytest.raises(ValueError, match="empty"):
        f4.check_var4d_bins(w[1], w[0], 7)


def test_analyse_refuses_outer_loop_setups_before_reading_anything(tmp_path):
    """The outer-loop and window refusals fire on the arguments and the files'
    headers: the first guesses hold no fields and ``be.dat`` does not exist."""
    from test_var_fourd import _wrf_file

    from woof.da.var.analysis import analyse

    fgs = [_wrf_file(tmp_path / f"fg0{n}", f"2008-02-05_{11 + n}:00:00") for n in range(1, 8)]
    obs = []
    for n in range(1, 8):
        (tmp_path / f"ob0{n}.ascii").write_text(f"slot {n}\n")
        obs.append(tmp_path / f"ob0{n}.ascii")
    be = tmp_path / "missing-be.dat"
    kw = dict(fgat=fgs, time_window=("2008-02-05_12:00:00", "2008-02-05_18:00:00"))
    with pytest.raises(NotImplementedError, match="max_ext_its = 2 needs var4d.nl_model"):
        analyse(be, obs, fgs[0], max_ext_its=2, var4d=f4.Var4D(), **kw)
    with pytest.raises(ValueError, match="max_ext_its must be >= 1"):
        analyse(be, obs, fgs[0], max_ext_its=0, var4d=f4.Var4D(), **kw)

    class Frozen:
        def tl(self, g0, n):
            return [g0] * n

        def ad(self, fs):
            return fs[0]

    with pytest.raises(TypeError, match="Frozen has no relinearise"):
        analyse(be, obs, fgs[0], max_ext_its=2, var4d=f4.Var4D(model=Frozen(), nl_model=print), **kw)
    for v4, match in ((f4.Var4D(var4d_bin=5000), "evenly divisible by var4d_bin"),
                      (f4.Var4D(var4d_bin=3600, time_step=7), "divisible by time_step"),
                      (f4.Var4D(var4d_bin=1800), "makes 13 slots")):
        with pytest.raises(ValueError, match=match):
            analyse(be, obs, fgs[0], var4d=v4, **kw)
    spaced = Frozen()
    spaced.sps = 12
    with pytest.raises(ValueError, match="every 12 steps, but var4d_bin / time_step = 3600 / 360 = 10"):
        analyse(be, obs, fgs[0], var4d=f4.Var4D(model=spaced, var4d_bin=3600, time_step=360), **kw)


# ------------------------------------------------------------ analyse's outer loop with WRFDA's pieces faked


def _fake_pieces(monkeypatch, nslots=3):
    """``_analyse_var4d`` with its file, ``U``, transfer and observation pieces replaced by the toy's: a
    first guess is ``{"t": field}``, the observations are ``h`` of each slot's state, ``U`` is ``ToyU``."""
    from woof.da.var import analysis as A
    from woof.da.var import cost as C
    from woof.da.var import fgat as fm
    from woof.da.var import obs_wrfda as ow

    rng = np.random.default_rng(9)
    bg = rng.normal(0.0, 1.0, (NX, NY, NZ))
    y = np.concatenate([h(bg + rng.normal(0.0, 1.5, (NX, NY, NZ)))] * nslots)

    def fg(t, stamp):
        return A.FirstGuess(path=Path(f"fg_{stamp}"), fields={"t": t}, attrs={}, times=stamp)

    def wrftoxb(f, landuse_table=None):
        return {k: f.fields["t"] for k in A._XBU}, {"start": f.times}

    def term(iv, states, base, model, press, ph):
        slots = [x["t"] for x, _ in states]
        return ToyTerm(model, slots, y - np.concatenate([h(s) for s in slots]))

    monkeypatch.setattr(A, "wrftoxb", wrftoxb)
    monkeypatch.setattr(A, "xa_from_cv", lambda b, xbu, cv: {"t": SIGMA_B * cv.reshape(NX, NY, NZ)})
    monkeypatch.setattr(A, "xatowrf", lambda grid, xb, xa, check_rh=0, var4d=False: {"T": xb["t"] + xa["t"]})
    monkeypatch.setattr(A, "_analysis_state", lambda start, wrf: fg(wrf["T"], start.times))
    monkeypatch.setattr(ow, "LambertWRFDA", type("P", (), {"from_attributes": staticmethod(lambda a: "proj")}))
    monkeypatch.setattr(fm, "read_obs_ascii_fgat", lambda paths, proj, **w: "obs")
    monkeypatch.setattr(fm, "innovations_fgat", lambda wobs, xbs: "iv")
    monkeypatch.setattr(fm, "first_guess_time", lambda f: f.times)
    monkeypatch.setattr(fm, "check_fgat", lambda n, times, **w: None)
    monkeypatch.setattr(f4, "FourDObsTerm", term)
    monkeypatch.setattr(C.VarCost, "reference", staticmethod(lambda b, xbu, terms: VarCost(ToyU(), terms[0])))
    stamps = [f"2008-02-05_{12 + n}:00:00" for n in range(nslots)]
    return A, bg, y, fg, stamps


def test_analyse_runs_two_outer_loops_through_its_pieces(monkeypatch):
    """``analyse``'s 4D-Var outer loop (``_analyse_var4d``) on the toy: loop 2
    reruns from loop 1's analysis, the base check sees the rerun's slots, the
    result is the last loop's increment about the rerun's start, the fit and
    the timings are reported."""
    import time

    A, bg, y, fg, stamps = _fake_pieces(monkeypatch)
    calls, checked = [], []

    class Spy(SpyIdentity):
        def check_base(self, states, rtol):
            checked.append(([x["t"] for x, _ in states], rtol))

    def nl_model(it, state):
        calls.append((it, state))
        return o4.Trajectory(slots=[fg(state.fields["t"], s) for s in stamps])

    model = Spy()
    first = [fg(bg, s) for s in stamps]
    xb, grid = A.wrftoxb(first[0])

    def run(nl=nl_model, **kw):
        return A._analyse_var4d(None, first[0], xb, grid, ["o"] * 3, first, "proj", {"time_window_min": stamps[0],
                                "time_window_max": stamps[-1]}, f4.Var4D(model=model, nl_model=nl, base_rtol=1e-6),
                                max_ext_its=2, ntmax=30, eps=1e-8, check_rh=0, landuse_table=None, write=None,
                                timings={}, t0=time.perf_counter(), **kw)

    r = run(report_fit=True)
    x1, x2 = (np.asarray(c.xhat) for c in r.cg)
    a1 = bg + SIGMA_B * x1.reshape(NX, NY, NZ)
    assert [c[0] for c in calls] == [2] and len(model.relinearised) == 1
    np.testing.assert_array_equal(calls[0][1].fields["t"], a1)
    assert len(checked) == 1 and checked[0][1] == 1e-6
    assert all(np.array_equal(s, a1) for s in checked[0][0])
    np.testing.assert_array_equal(r.cvt, x1 + x2)
    np.testing.assert_array_equal(r.xb["t"], a1)
    assert r.grid == {"start": stamps[0]}
    np.testing.assert_array_equal(r.xa["t"], SIGMA_B * x2.reshape(NX, NY, NZ))
    np.testing.assert_array_equal(r.wrf["T"], a1 + SIGMA_B * x2.reshape(NX, NY, NZ))
    # Jb from the first guess: loop 2 starts at 0.5 |xhat1|^2 + Jo at loop 1's analysis
    jo1 = 0.5 * float(np.sum(((y - np.concatenate([h(a1)] * 3)) / SIGMA_O) ** 2))
    assert r.cg[1].j[0] == pytest.approx(0.5 * float(x1 @ x1) + jo1, rel=1e-13)
    assert {"setup_s", "minimise_s", "transfer_s", "outer_setup_s", "nl_model_s"} <= set(r.timings)
    assert r.fit["conventional"]["n"] == y.size and r.fit["conventional"]["oma_rms"] < r.fit["conventional"]["omb_rms"]
    assert r.nobs == y.size and run().fit == {}
    # a rerun with the wrong slot count, or on another grid, is refused in loop 2
    with pytest.raises(ValueError, match="outer loop 2: the rerun has 2 slot states, the window 3"):
        run(nl=lambda it, s: o4.Trajectory(slots=[fg(s.fields["t"], t) for t in stamps[:2]]))
    with pytest.raises(ValueError, match="outer loop 2: slot 1"):
        run(nl=lambda it, s: o4.Trajectory(slots=[fg(np.zeros((NX + 1, NY, NZ)), t) for t in stamps]))


def test_analyse_carries_the_boundary_increment_to_the_next_loop(monkeypatch):
    """A TL model with boundary tables (``WindowModel(lbc="wrfda")``): after
    loop 1, ``analyse`` asks it for the table perturbation of loop 1's
    ``xhat`` (transferred about loop 1's start), adds it to the model's
    tables and hands it to the rerun on the analysis state
    (da_transfer_xatowrf.inc:665-727); the last loop makes none."""
    import time

    from woof.da.var import transfer4d as t4

    A, bg, y, fg, stamps = _fake_pieces(monkeypatch)
    def toy_xa(b, xbu, cv):
        return {k: SIGMA_B * cv.reshape(NX, NY, NZ) for k in ("t", "u", "v", "q", "psfc")}

    monkeypatch.setattr(A, "xa_from_cv", toy_xa)
    monkeypatch.setattr(t4, "xa_to_tl", lambda x0, xb0, grid0, press, ph: {"t_2": 2.0 * x0["t"], "start": grid0})
    asked, added, seen = [], [], []

    class Tables(SpyIdentity):
        def boundary_increment(self, g0):
            asked.append(g0)
            return {"lbc_theta_west": g0["t_2"][:1]}

        def add_boundary_increment(self, inc):
            added.append(inc)

    def nl_model(it, state):
        seen.append(state)
        return o4.Trajectory(slots=[fg(state.fields["t"], s) for s in stamps])

    first = [fg(bg, s) for s in stamps]
    xb, grid = A.wrftoxb(first[0])
    r = A._analyse_var4d(None, first[0], xb, grid, ["o"] * 3, first, "proj",
                         {"time_window_min": stamps[0], "time_window_max": stamps[-1]},
                         f4.Var4D(model=Tables(), nl_model=nl_model), max_ext_its=2, ntmax=30, eps=1e-8, check_rh=0,
                         landuse_table=None, write=None, timings={}, t0=time.perf_counter())
    x1 = np.asarray(r.cg[0].xhat)
    assert len(asked) == 1 and asked[0]["start"] == {"start": stamps[0]}
    np.testing.assert_array_equal(asked[0]["t_2"], 2.0 * SIGMA_B * x1.reshape(NX, NY, NZ))
    assert len(added) == 1 and added[0] is seen[0].lbc_increment
    np.testing.assert_array_equal(seen[0].lbc_increment["lbc_theta_west"], asked[0]["t_2"][:1])


class ToyLbcTerm(ToyTerm):
    """:class:`ToyTerm` with ``var4d_lbc``'s end-of-window control: slot ``n`` of the TL sees
    ``g0 + n/(N-1) (g_end - g0)`` (the boundary's tendency toward the end), ``g_end`` from ``Jl``'s
    block through ``ToyU`` about the end."""

    control_key, control_term = "var4d_lbc", "jl"
    control_size = NX * NY * NZ

    def jp(self, v):
        return 0.5 * float(v @ v)

    def jp_grad(self, v):
        return np.asarray(v, dtype=np.float64)

    def end_increment(self, v):
        return ToyU().apply(v)["xa"]

    def end_tl(self, v):
        return {"t_2": 2.0 * self.end_increment(v)["t"]}

    def _w(self, n):
        return n / (len(self.slots) - 1)

    def tl(self, x):
        g0 = np.asarray(x["t"], dtype=np.float64)
        ge = self.end_increment(x.get("var4d_lbc", np.zeros(self.control_size)))["t"]
        out = []
        for n, s in enumerate(self.slots):
            g = g0 + self._w(n) * (ge - g0)
            out.append((1.0 + 0.1 * s.ravel()[IDX]) * g.ravel()[IDX])
        return np.concatenate(out)

    def ad(self, y):
        m = IDX.size
        a0, ae = np.zeros(NX * NY * NZ), np.zeros(NX * NY * NZ)
        for n, s in enumerate(self.slots):
            a = np.zeros(NX * NY * NZ)
            np.add.at(a, IDX, (1.0 + 0.1 * s.ravel()[IDX]) * y[n * m:(n + 1) * m])
            a0 += (1.0 - self._w(n)) * a
            ae += self._w(n) * a
        return {"t": a0.reshape(NX, NY, NZ), "var4d_lbc": SIGMA_B * ae}


@pytest.mark.parametrize("increment", ["total", "last", "wrfda"])
def test_analyse_var4d_lbc_through_its_pieces(monkeypatch, increment):
    """``Var4D(lbc=True)``: the control grows ``Jl``'s block about ``fg02`` (read once, every loop's),
    loop 1's boundary increment runs toward its own end (``g_end`` from ``xhat``'s ``Jl`` part), and
    the end-of-window analysis is ``fg02`` plus ``U_end`` of ``cvt``'s ``Jl`` part (the default), of
    the last loop's (da_solve's ``x6a``) or of none (the ``ana02`` WRFDA writes)."""
    import time

    from woof.da.var import cost as C

    A, bg, y, fg, stamps = _fake_pieces(monkeypatch)
    ends = []

    def term(iv, states, base, model, press, ph, lbc_end=None):
        ends.append(lbc_end)
        slots = [x["t"] for x, _ in states]
        return ToyLbcTerm(model, slots, y - np.concatenate([h(sl) for sl in slots]))

    monkeypatch.setattr(f4, "FourDObsTerm", term)
    monkeypatch.setattr(C, "ReferenceU", lambda b, xbu: ToyU())
    asked = []

    class Tables(SpyIdentity):
        def boundary_increment(self, g0, g_end=None):
            asked.append((g0, g_end))
            return {}

        def add_boundary_increment(self, inc):
            pass

    first = [fg(bg, s) for s in stamps]
    fg02 = fg(bg + 0.25, stamps[-1])
    xb, grid = A.wrftoxb(first[0])
    monkeypatch.setattr(A, "xa_from_cv", lambda b, xbu, cv: {k: SIGMA_B * cv.reshape(NX, NY, NZ)
                                                             for k in ("t", "u", "v", "q", "psfc")})
    from woof.da.var import transfer4d as t4

    monkeypatch.setattr(t4, "xa_to_tl", lambda x0, xb0, grid0, press, ph: {"t_2": x0["t"]})
    r = A._analyse_var4d(None, first[0], xb, grid, ["o"] * 3, first, "proj",
                         {"time_window_min": stamps[0], "time_window_max": stamps[-1]},
                         f4.Var4D(model=Tables(), lbc=True, lbc_first_guess=fg02, lbc_end_increment=increment,
                                  nl_model=lambda it, st: o4.Trajectory(slots=[fg(st.fields["t"], t) for t in stamps])),
                         max_ext_its=2, ntmax=40, eps=1e-10, check_rh=0, landuse_table=None, write=None,
                         timings={}, t0=time.perf_counter())
    n = NX * NY * NZ
    x1, x2 = (np.asarray(c.xhat) for c in r.cg)
    assert x1.size == 2 * n and r.cvt.size == 2 * n
    # fg02 is held for every loop: both loops' terms are about it
    assert len(ends) == 2 and all(e is ends[0] for e in ends)
    np.testing.assert_array_equal(ends[0][0]["t"], fg02.fields["t"])
    # loop 1's boundary increment runs toward loop 1's own end
    assert len(asked) == 1
    np.testing.assert_allclose(asked[0][1]["t_2"], 2.0 * SIGMA_B * x1[n:].reshape(NX, NY, NZ))
    v = {"total": r.cvt[n:], "last": x2[n:], "wrfda": np.zeros(n)}[increment]
    np.testing.assert_array_equal(r.lbc["cv"], v)
    assert r.lbc["increment"] == increment and r.lbc["first_guess"] is fg02
    if increment == "wrfda":   # fg02's own fields, untransferred (the toy's carry no WRF names)
        assert r.lbc["wrf"] == {}
    else:
        np.testing.assert_allclose(r.lbc["wrf"]["T"], fg02.fields["t"] + SIGMA_B * v.reshape(NX, NY, NZ))
    # Jl is in the cost: loop 1's minimisation moved the end (the observations at the last slot see it)
    assert np.max(np.abs(x1[n:])) > 0.0


def test_var4d_lbc_refusals(tmp_path):
    from woof.da.var.analysis import _var4d_refusals

    with pytest.raises(ValueError, match="needs var4d.lbc_first_guess"):
        _var4d_refusals(f4.Var4D(lbc=True), "reference", [])
    with pytest.raises(ValueError, match="lbc_end_increment must be one of"):
        _var4d_refusals(f4.Var4D(lbc=True, lbc_first_guess="x", lbc_end_increment="sum"), "reference", [])
    with pytest.raises(ValueError, match="lbc is False"):
        _var4d_refusals(f4.Var4D(lbc_first_guess="x"), "reference", [])

    class NoEnd:
        def tl(self, g0, nslots, g_end=None):
            return [g0] * nslots

    with pytest.raises(TypeError, match="has no set_lbc_end"):
        _var4d_refusals(f4.Var4D(model=NoEnd(), lbc=True, lbc_first_guess="x"), "reference", [])


# ------------------------------------------------------------ the tutorial (identity TL, persistence NL)


def _relabel(fg, stamp):
    from woof.da.var.analysis import FirstGuess

    return FirstGuess(path=fg.path, fields=fg.fields, attrs=fg.attrs, times=stamp)


def test_two_outer_loops_on_the_tutorial_with_a_persistence_model():
    """``analyse(var4d=..., max_ext_its=2)`` end to end on the FGAT lane's files
    (``WOOF_WRFDA471_FGAT_DIR``): the 12Z state persisted over the window is
    the trajectory and the identity the TL model (a consistent pair), so
    loop 2 starts below loop 1 and the rerun starts from loop 1's analysis.
    No WRFDA comparison: that is the L1 lane's."""
    d = os.environ.get("WOOF_WRFDA471_FGAT_DIR")
    if not d:
        pytest.skip("WOOF_WRFDA471_FGAT_DIR is not set")
    from woof.da.var import fgat as fm
    from woof.da.var.analysis import WRF_FIELDS, analyse, read_first_guess

    d = Path(d)
    window = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
    times = [f"2008-02-05_{h}:00:00" for h in range(12, 19)]
    fg = read_first_guess(d / "fg01")
    obs = [d / f"ob0{n}.ascii" for n in range(1, 8)]
    seen = []

    def persistence(it, state):
        seen.append((it, state))
        return o4.Trajectory(slots=[_relabel(state, t) for t in times])

    lines = []
    r = analyse(d / "be.dat", obs, fg, fgat=[_relabel(fg, t) for t in times], time_window=window, ntmax=4,
                max_ext_its=2, var4d=f4.Var4D(nl_model=persistence, var4d_bin=3600, time_step=360),
                write=lines.append)
    assert [s[0] for s in seen] == [2] and len(r.cg) == 2
    assert sum(ln.startswith("Starting outer iteration :   2") for ln in lines) == 1
    j1, j2 = r.cg
    assert j2.j[0] < j1.j[0] and j2.j_final < j2.j[0]
    # the rerun started from loop 1's analysis: every WRF field differs from the first guess's somewhere
    state = seen[0][1]
    assert state.times == fg.times and any(np.any(state.fields[k] != fg.fields[k]) for k in WRF_FIELDS)
    np.testing.assert_array_equal(state.fields["P"], fg.fields["P"])   # var4d: no pressure increment
    # the final analysis is loop 2's increment on top of loop 1's analysis
    assert np.any(r.wrf["T"] != state.fields["T"])
    np.testing.assert_array_equal(r.grid["t_2"], state.fields["T"])
    assert r.timings["nl_model_s"] >= 0.0 and r.nobs > 0
    # a rerun off the slot times is refused
    with pytest.raises(ValueError, match="outer loop 2: the rerun's slots"):
        analyse(d / "be.dat", obs, fg, fgat=[_relabel(fg, t) for t in times], time_window=window, ntmax=1,
                max_ext_its=2, var4d=f4.Var4D(nl_model=lambda it, s: o4.Trajectory(
                    slots=[_relabel(s, times[0])] * 7)))
    assert fm.first_guess_time(state) == times[0]


def test_var4d_lbc_on_the_tutorial_with_the_identity(tmp_path):
    """``Var4D(lbc=True)`` end to end on the FGAT lane's files with the identity TL (no boundary):
    the control doubles, ``Jl`` starts at zero so ``J0`` is the plain run's, the end's control gets
    no observation gradient and stays zero, so ana02 is ``fg02`` transferred unchanged; the files
    are written.  The boundary itself is the L1 lane's (the window model)."""
    d = os.environ.get("WOOF_WRFDA471_FGAT_DIR")
    if not d:
        pytest.skip("WOOF_WRFDA471_FGAT_DIR is not set")
    from conftest import cpu_preprocess_gap, netcdf_writer_gap

    from woof.da.var.analysis import analyse, read_first_guess, write_var4d_lbc

    d = Path(d)
    window = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
    fg = read_first_guess(d / "fg01")
    obs = [d / f"ob0{n}.ascii" for n in range(1, 8)]
    slots = [d / f"fg0{n}" for n in range(1, 8)]
    kw = dict(fgat=slots, time_window=window, ntmax=2, max_ext_its=1)
    plain = analyse(d / "be.dat", obs, fg, var4d=f4.Var4D(var4d_bin=3600, time_step=360), **kw)
    r = analyse(d / "be.dat", obs, fg, var4d=f4.Var4D(var4d_bin=3600, time_step=360, lbc=True,
                                                     lbc_first_guess=d / "fg07"), **kw)
    assert r.cvt.size == 2 * plain.cvt.size
    assert r.cg[0].j[0] == pytest.approx(plain.cg[0].j[0], rel=1e-12)
    np.testing.assert_array_equal(r.lbc["cv"], 0.0)
    fg07 = read_first_guess(d / "fg07")
    for k in ("U", "V", "T", "MU"):
        np.testing.assert_allclose(r.lbc["wrf"][k], fg07.fields[k], rtol=0, atol=1e-6 * float(
            np.max(np.abs(fg07.fields[k])) or 1.0))
    with pytest.raises(ValueError, match="not at the window's end"):
        analyse(d / "be.dat", obs, fg, var4d=f4.Var4D(var4d_bin=3600, time_step=360, lbc=True,
                                                      lbc_first_guess=d / "fg06"), **kw)
    if netcdf_writer_gap() or cpu_preprocess_gap("gpuwm_analysis_binary_f64"):
        return
    paths = write_var4d_lbc(r, d / "fg01", tmp_path / "lbc")
    assert paths["ana02"].is_file() and paths["wrfvar_output"].is_file() and "wrfbdy_d01" not in paths


#: The 4D-Var lanes' (WRFDA oracle, woof generation) pairs.  WRFDA 4.8.1 + WRFPLUS 4.8.1 at
#: ``wrf_481`` is the gate of record; the WRFDA 4.7.1 lanes stay selectable (``wrf_471``, and
#: ``wrf_481`` against 4.7.1, the 2026-12-03 receipt).  Each oracle's run directory comes from
#: ``WOOF_WRFDA481_4DVAR_<LANE>_DIR`` / ``WOOF_WRFDA471_4DVAR_<LANE>_DIR``
#: (``tools/wrfda_oracle/run_4dvar.sh`` with ``VER=4.8.1`` / ``VER=4.7.1``).
L1_LANES = [("4.8.1", "wrf_481"), ("4.7.1", "wrf_471"), ("4.7.1", "wrf_481")]
L0_LANES = [("4.8.1", "wrf_481"), ("4.7.1", "wrf_471")]


def _lane_dir(lane: str, oracle: str) -> Path:
    env = f"WOOF_WRFDA{oracle.replace('.', '')}_4DVAR_{lane}_DIR"
    d = os.environ.get(env)
    if not d:
        pytest.skip(f"{env} is not set")
    if os.environ.get("WOOF_TEST_VAR4D_BACKEND") != "cuda":
        pytest.skip(f"the {lane} gate runs the lane's window on CUDA (WOOF_TEST_VAR4D_BACKEND=cuda)")
    return Path(d)


@pytest.mark.parametrize(("oracle", "generation"), L1_LANES)
def test_l1_two_outer_loops_against_wrfda(tmp_path, oracle, generation):
    """The 4D.4 L1 gate (plan section 4): ``analyse(var4d=..., max_ext_its=N)``
    against WRFDA + WRFPLUS (``oracle``: 4.8.1, the gate of record, or 4.7.1) on lane L1
    (adiabatic, ``diff_opt 0``, WRF's default dynamics ``damp_opt 3``, ``emdiv 0.01``,
    ``moist_adv_opt 1``, ``mp_zero_out 0``; ``var4d_lbc`` off).  The 4D.4 lane
    (``L1_NARROW=1``: ``damp_opt``, ``emdiv`` and ``moist_adv_opt`` 0) passes the same
    tolerances.

    ``WOOF_WRFDA481_4DVAR_L1_DIR`` (``WOOF_WRFDA471_4DVAR_L1_DIR``) is
    ``tools/wrfda_oracle/run_4dvar.sh l1``'s run directory with ``VER=4.8.1`` (4.7.1) and
    ``MAX_EXT_ITS`` 1 or 2 (``namelist.input``, ``fg``,
    ``wrfbdy_d01``, ``be.dat``, ``ob01.ascii`` .. ``ob07.ascii``, ``wrfda.out``,
    ``wrfvar_output`` and, for two loops, ``wrfvar_output_01``).  CUDA only
    (``WOOF_TEST_VAR4D_BACKEND=cuda``): tests/_var4d_l1.py runs P3a's binary64
    window as both models.  WRFPLUS's trajectory is not readable from this
    WRFDA build, so woof runs its own: the gate is tolerance-level, not word
    for word (tests/_var4d_l1.py's docstring), and checks per loop the
    iteration count, ``J0``, the final ``J`` and the gradient norms, the
    increments, and the window's dot product with the boundary tables.  The window
    follows ``generation`` (``mu_relax_generation`` / ``diffusion_generation``).

    A lane run with ``var4d_lbc = .true.`` (``run_4dvar.sh`` ``VAR4D_LBC=1``: ``fg02``,
    ``ana02``, ``wrfbdy_d01_updated``) runs woof's ``Var4D(lbc=True)`` and checks too the
    end-of-window analysis against ``ana02`` and the updated boundary's first-record
    increments (``B`` and ``BT``, every core table) against ``da_update_bc``'s, to the
    same correlation and rms tolerances."""
    d = _lane_dir("L1", oracle)
    loops, lbc = _lane_loops(d), _lane_lbc(d)
    out = _l1_child(d, tmp_path, generation, loops, WOOF_L1_VAR4D_LBC="1" if lbc else "0")
    _assert_l1(out, oracle, loops)
    assert lbc == ("ana02" in out["increments"])
    assert "boundary_error" not in out, out["boundary_error"]
    assert lbc == ("boundary" in out)
    for table, stats in (out.get("boundary") or {}).items():
        assert stats["corr"] > L1_INC_CORR, (table, stats)
        assert abs(stats["rms_ratio"] - 1.0) < 0.01, (table, stats)


def _lane_loops(d: Path) -> int:
    m = re.search(r"max_ext_its\s*=\s*(\d+)", (d / "namelist.input").read_text(), re.I)
    return int(m.group(1)) if m else 1


def _lane_lbc(d: Path) -> bool:
    return re.search(r"var4d_lbc\s*=\s*\.true\.", (d / "namelist.input").read_text(), re.I) is not None


def _l1_child(d: Path, tmp_path, generation: str, loops: int, **env_extra) -> dict:
    """tests/_var4d_l1.py on lane ``d`` in a CUDA child process: its RESULT."""
    env = dict(os.environ, WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), WOOF_VAR4D_GENERATION=generation,
               **STRICT, **env_extra)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path),
                           str(loops)], capture_output=True, text=True, env=env, timeout=7200)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert out["generation"] == generation
    assert out["dot"]["rel"] < 1e-10
    return out


def _assert_l1(out: dict, oracle: str, loops: int, *, j0=None, g0=None, jf=None, slack=None,
               increments: bool = True) -> None:
    """Per loop ``J0``, ``|grad J0|``, the final ``J`` and the iteration count against WRFDA's log,
    and (``increments``) every analysis's increment against WRFDA's (L1's tolerances by default)."""
    j0, g0, jf = (j0 or L1_J0_RTOL)[oracle], (g0 or L1_G0_RTOL)[oracle], (jf or L1_JF_RTOL)[oracle]
    slack = L1_ITER_SLACK if slack is None else slack
    woof, wrfda = out["woof_cg"], out["wrfda_cg"]
    for it in range(1, loops + 1):
        w = [r for r in woof if r[0] == it]
        f = [r for r in wrfda if r[0] == it]
        assert w and f, f"loop {it}: no minimize_cg lines"
        # J0 and |grad J0| (the innovations through woof's trajectory, L1_J0_RTOL), the final J
        assert w[0][2] == pytest.approx(f[0][2], rel=j0[it - 1])
        assert w[0][3] == pytest.approx(f[0][3], rel=g0[it - 1])
        assert w[-1][2] == pytest.approx(f[-1][2], rel=jf[it - 1])
        assert abs(len(w) - len(f)) <= slack
    if not increments:
        return
    for name, fields in out["increments"].items():
        for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
            if "corr" not in fields[k]:   # WRFDA's increment is zero (its ana02 is fg02): so is woof's
                assert fields[k]["woof_max"] == 0.0, (name, k, fields[k])
                continue
            assert fields[k]["corr"] > L1_INC_CORR, (name, k, fields[k])
            assert abs(fields[k]["rms_ratio"] - 1.0) < 0.01, (name, k, fields[k])


#: L1 tolerances (two models from one start, not word-exact: the test's docstring),
#: from the pb runs docs/var.md records.  Default dynamics (2026-11-28): loop 1 J0 2.3e-4,
#: |grad J0| 7.0e-4, final J 7.7e-4; loop 2 J0 2.2e-4, |grad J0| 4.3e-3, final J 1.5e-4
#: (loop 2 starts from loop 1's analysis, so it inherits loop 1's gap).  The narrowed
#: lane (L1_NARROW=1, 2026-11-27): loop 1 4.2e-4, 1.8e-3, 1.1e-3; loop 2 5.7e-6, 9.7e-3,
#: 6.8e-6.  35 iterations in each loop on both sides; increments correlate to >= 0.99947.
#: wrf_481 (2026-12-03, docs/dev/WRFDA-4DVAR-PLAN.md): loop 1 J0 1.2e-4, |grad J0| 1.8e-4, final J 1.3e-3;
#: loop 2 J0 1.3e-5, |grad J0| 1.1e-2, final J 1.5e-4; 36 iterations; increments >= 0.99931.
#: var4d_lbc lanes (2026-12-09, plan "4D.6.A5"): J0 <= 4.5e-4, |grad J0| <= 5.0e-3, final J <= 2.5e-4,
#: 37 iterations each, increments >= 0.99954, wrfbdy B/BT increments >= 0.99939, 4.7.1 and 4.8.1.
#: Against WRFDA 4.8.1 + WRFPLUS 4.8.1 at wrf_481 (default dynamics, 2026-12-08): loop 1 J0
#: 2.2e-4, |grad J0| 1.2e-3, final J 1.0e-3; loop 2 J0 8.9e-4, |grad J0| 7.2e-3, final J
#: 2.8e-4; 35 iterations in each loop on both sides; increments correlate to >= 0.99949.
L1_J0_RTOL = {"4.7.1": (1e-3, 1e-3), "4.8.1": (1e-3, 2e-3)}
L1_G0_RTOL = {"4.7.1": (5e-3, 2e-2), "4.8.1": (5e-3, 2e-2)}
L1_JF_RTOL = {"4.7.1": (3e-3, 1e-3), "4.8.1": (3e-3, 1e-3)}
L1_ITER_SLACK = 2
L1_INC_CORR = 0.999

#: Hybrid L1 tolerances (plan 4D.6.H4): L1's.  Against WRFDA 4.8.1 (write_increments .false., 2026-12-13):
#: loop 1 J0 2.2e-4, |grad J0| 8.4e-4, final J 5.2e-4; loop 2 J0 1.4e-4, final J 4.5e-4; 50 and 67
#: iterations on both sides.
L1HYB_J0_RTOL = L1_J0_RTOL
L1HYB_G0_RTOL = L1_G0_RTOL
L1HYB_JF_RTOL = L1_JF_RTOL
#: write_increments .true. (WRFDA's mixed tables, Var4D.write_increments): loop 2 J0 1.2e-4, |grad J0|
#: 3.2e-3, final J 1.5e-3 (4.8.1, 2026-12-13); loop 1 is the .false. lane's.
L1HYBWI_JF_RTOL = {"4.8.1": (L1_JF_RTOL["4.8.1"][0], 2e-3)}
#: The corrected default against WRFDA's lane: loop 1's analysis correlates with WRFDA's static-only one
#: below this, and loop 2's J0 is at least this fraction below WRFDA's.
L1HYB_ADD_CORR_MAX = 0.999
L1HYB_ADD_J0_GAIN = 0.0


@pytest.mark.parametrize(("oracle", "generation"), L0_LANES)
def test_l1_hybrid_against_wrfda(tmp_path, oracle, generation):
    """Hybrid 4D-Var (plan 4D.6.H4) on lane L1 against WRFDA + WRFPLUS in exact mode
    (``Var4D.hybrid_increment = "wrfda"``: the analysis without the ensemble increment,
    as WRFDA writes it): L1's checks for every loop and analysis.

    ``WOOF_WRFDA481_4DVAR_L1HYB_DIR`` (``..471..``) is ``run_4dvar.sh l1`` with ``ENS=10``
    (the gen_be sample forecasts 1..10 as ``ep/``, ``je_factor`` 2, ``alpha_corr_scale``
    200, ``alpha_vertloc_opt`` 2; ``be.vertloc.dat`` WRFDA's) and ``MAX_EXT_ITS`` 1 or 2."""
    d = _lane_dir("L1HYB", oracle)
    loops = _lane_loops(d)
    out = _l1_child(d, tmp_path, generation, loops, WOOF_L1_HYBRID_INCREMENT="wrfda")
    assert out["hybrid"] == {"ne": 10, "je_factor": 2.0, "increment": "wrfda", "write_increments": False}, \
        "the lane sets write_increments: that is the L1HYBWI gate's lane"
    _assert_l1(out, oracle, loops, j0=L1HYB_J0_RTOL, g0=L1HYB_G0_RTOL, jf=L1HYB_JF_RTOL)


def test_l1_hybrid_write_increments_against_wrfda(tmp_path):
    """Exact mode with ``write_increments = .true.`` (``Var4D.write_increments``, read from the
    lane's namelist): WRFDA's ``da_transfer_xatoanalysis`` rewrites loop 2's boundary values
    from the static-only analysis while its tendencies keep the hybrid TL start's, and woof
    reproduces those mixed tables.  ``WOOF_WRFDA481_4DVAR_L1HYBWI_DIR`` is the two-loop
    hybrid lane run with ``NL_SET=wrfvar1.write_increments=.true.``."""
    d = _lane_dir("L1HYBWI", "4.8.1")
    if _lane_loops(d) < 2:
        pytest.skip("write_increments acts from loop 2: the lane needs MAX_EXT_ITS=2")
    out = _l1_child(d, tmp_path, "wrf_481", 2, WOOF_L1_HYBRID_INCREMENT="wrfda")
    assert out["hybrid"]["write_increments"] is True, "the lane does not set write_increments"
    _assert_l1(out, "4.8.1", 2, j0=L1HYB_J0_RTOL, g0=L1HYB_G0_RTOL, jf=L1HYBWI_JF_RTOL)


def test_l1_hybrid_corrected_default_against_wrfda(tmp_path):
    """woof's default (``hybrid_increment = "add"``) on the two-loop 4.8.1 hybrid lane:
    loop 1's minimisation is WRFDA's (the same log to L1's tolerances); its analysis is
    not WRFDA's (it holds the ensemble increment WRFDA drops), and loop 2 starts from it
    with a lower ``J0`` than WRFDA's loop 2: the same ``Jb + Je`` (``cvt``), and the
    nonlinear rerun from the corrected analysis fits the observations better."""
    d = _lane_dir("L1HYB", "4.8.1")
    if _lane_loops(d) < 2:
        pytest.skip("the corrected-default check needs the two-loop hybrid lane (MAX_EXT_ITS=2)")
    out = _l1_child(d, tmp_path, "wrf_481", 2, WOOF_L1_HYBRID_INCREMENT="add")
    assert out["hybrid"]["increment"] == "add"
    _assert_l1(out, "4.8.1", 1, j0=L1HYB_J0_RTOL, g0=L1HYB_G0_RTOL, jf=L1HYB_JF_RTOL, increments=False)
    assert "loop1" in out["increments"], f"no loop-1 increments: is {d}/wrfvar_output_01 there? {out['increments']}"
    loop1 = out["increments"]["loop1"]
    # the ensemble increment moves the analysis off WRFDA's static-only one
    assert min(loop1[k]["corr"] for k in ("U", "V", "T")) < L1HYB_ADD_CORR_MAX, loop1
    w2 = [r for r in out["woof_cg"] if r[0] == 2][0][2]
    f2 = [r for r in out["wrfda_cg"] if r[0] == 2][0][2]
    assert w2 < f2 * (1.0 - L1HYB_ADD_J0_GAIN), (w2, f2)


@pytest.mark.parametrize(("oracle", "generation"), L0_LANES)
def test_l1_jcdfi_against_wrfda(tmp_path, oracle, generation):
    """The 4D.6.A6 gate: WRFDA's weak digital-filter constraint ``Jc``
    (``jcdfi_use``, woof/da/var/jcdfi.py) on lane L1 against compiled WRFDA + WRFPLUS.

    ``WOOF_WRFDA481_4DVAR_L1_JCDFI_DIR`` (``WOOF_WRFDA471_4DVAR_L1_JCDFI_DIR``) is
    ``tools/wrfda_oracle/run_4dvar.sh l1``'s run directory with ``VER=4.8.1`` (4.7.1) and
    ``JCDFI_USE=1`` (``jcdfi_use = .true.``, ``jcdfi_penalty = 1000``, the default filter)
    and ``MAX_EXT_ITS`` 1 or 2.  CUDA only, as the L1 gate.  Per
    loop: ``J0``, the final ``J`` and its ``Jc`` (``Final value of Jc``), the
    iteration count and the increments, to L1's tolerances (``Jc``: ``L1_JC_RTOL``);
    the window's dot product with the boundary tables, and with the DFI accumulation
    (``tl_jcdfi`` / ``ad(jcdfi=)``)."""
    d = _lane_dir("L1_JCDFI", oracle)
    nml = (d / "namelist.input").read_text()
    assert re.search(r"jcdfi_use\s*=\s*\.true\.", nml, re.I), "the run directory is not a jcdfi_use run"
    m = re.search(r"max_ext_its\s*=\s*(\d+)", nml, re.I)
    loops = int(m.group(1)) if m else 1
    env = dict(os.environ, WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), WOOF_VAR4D_GENERATION=generation,
               WOOF_L1_JCDFI="use", **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path),
                           str(loops)], capture_output=True, text=True, env=env, timeout=7200)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert out["dot"]["rel"] < 1e-10
    assert out["dot_jcdfi"]["rel"] < 1e-10
    woof, wrfda = out["woof_cg"], out["wrfda_cg"]
    assert len(out["woof_jc"]) == len(out["wrfda_jc"]) == loops
    for it in range(1, loops + 1):
        w = [r for r in woof if r[0] == it]
        f = [r for r in wrfda if r[0] == it]
        assert w and f, f"loop {it}: no minimize_cg lines"
        assert w[0][2] == pytest.approx(f[0][2], rel=L1_J0_RTOL[oracle][it - 1])
        assert w[-1][2] == pytest.approx(f[-1][2], rel=L1_JF_RTOL[oracle][it - 1])
        assert abs(len(w) - len(f)) <= L1_ITER_SLACK
        assert out["woof_jc"][it - 1] == pytest.approx(out["wrfda_jc"][it - 1], rel=L1_JC_RTOL[it - 1])
    for name, fields in out["increments"].items():
        for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
            assert fields[k]["corr"] > L1_INC_CORR, (name, k, fields[k])
            assert abs(fields[k]["rms_ratio"] - 1.0) < 0.01, (name, k, fields[k])


#: Jc's tolerance per loop (both oracles), from the pb runs docs/dev/WRFDA-4DVAR-PLAN.md 4D.6.A6 records
#: (2026-12-08, jcdfi_use, penalty 1000): wrf_471 loop 1 1.3e-3, loop 2 2.1e-3; wrf_481 loop 1 5.1e-3.
L1_JC_RTOL = (1e-2, 1e-2)


@pytest.mark.parametrize(("oracle", "generation"), L0_LANES)
def test_l0_tutorial_against_wrfda(tmp_path, oracle, generation):
    """The 4D.5 L0 gate (docs/dev/WRFDA-4DVAR-PLAN.md, "4D.5 (L0)"): ``analyse(var4d=...)``
    against WRFDA + WRFPLUS (``oracle``: 4.8.1, the gate of record, or 4.7.1) on lane L0,
    the tutorial as shipped (full physics in the nonlinear model, WRFPLUS's simplified
    physics in the TL/AD: ``mp_physics_ad`` 99, surface drag, DUCU, ``mp_zero_out 2``;
    one outer loop).

    ``WOOF_WRFDA481_4DVAR_L0_DIR`` (``WOOF_WRFDA471_4DVAR_L0_DIR``) is
    ``tools/wrfda_oracle/run_4dvar.sh l0``'s run directory.  CUDA only
    (``WOOF_TEST_VAR4D_BACKEND=cuda``): tests/_var4d_l0.py runs
    woof's full-physics forecast of the lane and P3a's binary64 window
    (``physics="wrfplus"``) linearised about it, both following ``generation``.
    Tolerance-level like L1, and looser: the slots are woof's physics, not WRF's (L0_* below)."""
    _l0_gate(_lane_dir("L0", oracle), tmp_path, oracle, generation)


@pytest.mark.parametrize("lane", ["L0HYB", "L0RADAR", "L0HYBRADAR"])
def test_l0_with_ensemble_hydrometeors_and_radar_against_wrfda(tmp_path, lane):
    """L0 with ``cloud_cv_options = 3`` and, by lane (``WOOF_WRFDA481_4DVAR_<lane>_DIR``), the hybrid with
    ``alpha_hydrometeors`` (``run_4dvar.sh`` with ``ENS=10``), radar (``run_radar.sh`` on the plain lane: radial
    velocity, retrieved hydrometeors and humidity) or both.  The bounds are the plain lane's."""
    out = _l0_gate(_lane_dir(lane, "4.8.1"), tmp_path, "4.8.1", "wrf_481")
    assert out["cloud_cv_options"] == 3
    if "HYB" in lane:
        assert out["hybrid"] == {"ne": 10, "alpha_hydrometeors": True}
    if "RADAR" in lane:
        assert all(out["radar"][k]["used"] > 0 for k in ("rv", "rrn", "rqv"))


def _l0_gate(d, tmp_path, oracle, generation) -> dict:
    env = dict(os.environ, WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), WOOF_VAR4D_GENERATION=generation, **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l0.py"), str(d), str(tmp_path)],
                          capture_output=True, text=True, env=env, timeout=7200)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert out["generation"] == generation
    assert out["dot"]["rel"] < 1e-10
    w, f = out["woof_cg"], out["wrfda_cg"]
    assert w and f, "no minimize_cg lines"
    assert w[0][2] == pytest.approx(f[0][2], rel=L0_J0_RTOL[oracle])
    assert w[0][3] == pytest.approx(f[0][3], rel=L0_G0_RTOL[oracle])
    assert w[-1][2] == pytest.approx(f[-1][2], rel=L0_JF_RTOL[oracle])
    assert abs(len(w) - len(f)) <= L0_ITER_SLACK
    fields = out["increments"]["final"]
    for k in ("U", "V", "T", "MU", "PH"):
        assert fields[k]["corr"] > L0_INC_CORR, (k, fields[k])
        assert abs(fields[k]["rms_ratio"] - 1.0) < L0_INC_RMS, (k, fields[k])
    assert fields["QVAPOR"]["corr"] > L0_QV_CORR, fields["QVAPOR"]
    if out["cloud_cv_options"]:   # a lane made with NL_SET=wrfvar7.cloud_cv_options=3
        for k in ("QCLOUD", "QRAIN"):
            assert fields[k]["corr"] > L0_HYDRO_CORR, (k, fields[k])
            assert abs(fields[k]["rms_ratio"] - 1.0) < L0_HYDRO_RMS, (k, fields[k])
    return out


#: L0 tolerances (woof's physics forecast against WRF's, then the two TL/ADs), measured on
#: pb CUDA after A0-J0gap (2026-12-10, docs/dev/WRFDA-4DVAR-PLAN.md "4D.6.J0gap": WSM3's cold
#: cloud re-phased in the radiation as WRF does).  Against WRFDA 4.8.1 at wrf_481: J0
#: 3.9e-4, |grad J0| 8.6e-2, final J 3.2e-4, 41 iterations against 35.  Against WRFDA 4.7.1
#: at wrf_471: J0 4.8e-4, |grad J0| 5.3e-2, final J 2.2e-3, 41 against 36.  Increments
#: correlate 0.9986-0.9993 (U, V, T, MU, PH; rms within 1.1%) and 0.956 for QVAPOR; dot
#: 3e-15.  The |grad J0| gap is the TL/AD's (WRFPLUS's simplified physics), not the slots'.
#: The final J now carries the iteration-count difference, not the J0 gap: woof's extra CG
#: iterations take 4.7.1's J below WRFDA's (at WRFDA's last iteration, 1.5e-3).  Each bound
#: is about twice its measurement.
L0_J0_RTOL = {"4.7.1": 1e-3, "4.8.1": 1e-3}
L0_G0_RTOL = {"4.7.1": 1e-1, "4.8.1": 1.5e-1}
L0_JF_RTOL = {"4.7.1": 5e-3, "4.8.1": 1e-3}
L0_ITER_SLACK = 10
L0_INC_CORR = 0.985
L0_INC_RMS = 0.05
L0_QV_CORR = 0.9
#: With cloud_cv_options = 3 against 4.8.1 (2026-12-22): correlation 0.990, rms 3.2% low; the other bounds hold as they are.
#: Radar without the ensemble (2026-12-23): J0 3.2e-4, |grad J0| 9.7e-2, final J 3.0e-4, 42 iterations against 35, QCLOUD rms 2.5% low;
#: with the ensemble too J0 3.2e-4, |grad J0| 1.3e-1, final J 2.8e-4, 47 against 43.
L0_HYDRO_CORR = 0.98
L0_HYDRO_RMS = 0.07


def test_multi_inc_against_wrfda(tmp_path):
    """The 4D.6.A7 gate (docs/dev/WRFDA-4DVAR-PLAN.md): multi-incremental 4D-Var
    (``multi_inc`` 1 then 2) against WRFDA + WRFPLUS on lane L1, the tutorial cropped to
    88x58 and thinned by 3 to 30x20.

    ``WOOF_WRFDA_MULTI_INC_RUN`` is ``tools/wrfda_oracle/run_multi_inc.sh NAME``'s
    ``$W/run/NAME`` (``NAME-prep``, ``NAME-s1``, ``NAME-s2``).  CUDA only
    (``WOOF_TEST_VAR4D_BACKEND=cuda``); the window follows ``WOOF_VAR4D_GENERATION``
    (wrf_471 by default; wrf_481 for a 4.8.1 lane).  tests/_var4d_mi.py runs the three
    stages: stage 1's ``gts_omb`` files (the same reports, the QC flags, the first slot's
    O-B word for word, later slots through two models from one start), stage 2's
    ``minimize_cg`` lines and low-resolution increment, and the high-resolution increment
    after ``bilin``."""
    d = os.environ.get("WOOF_WRFDA_MULTI_INC_RUN")
    if not d:
        pytest.skip("WOOF_WRFDA_MULTI_INC_RUN is not set")
    if os.environ.get("WOOF_TEST_VAR4D_BACKEND") != "cuda":
        pytest.skip("the multi_inc gate runs the lane's window on CUDA (WOOF_TEST_VAR4D_BACKEND=cuda)")
    env = dict(os.environ, WOOF_BACKEND="cuda", PYTHONPATH=str(ROOT), **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_mi.py"), d, str(tmp_path)],
                          capture_output=True, text=True, env=env, timeout=7200)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    omb = out["stage1"]["omb"]
    assert omb, "no gts_omb files compared"
    for name, r in omb.items():
        assert r["reports_same"], name
        assert r["qc_agree"] > MI_QC_AGREE, (name, r)
        tol = MI_SLOT1_ATOL if name.startswith("gts_omb.001.") else MI_OMB_REL
        assert r["inv_rms_diff"] <= tol * max(1.0, r["inv_rms"]), (name, r)
    w, f = out["stage2"]["woof_cg"], out["stage2"]["wrfda_cg"]
    assert w and f, "no minimize_cg lines"
    assert w[0][2] == pytest.approx(f[0][2], rel=MI_J0_RTOL)
    assert w[0][3] == pytest.approx(f[0][3], rel=MI_G0_RTOL)
    assert w[-1][2] == pytest.approx(f[-1][2], rel=MI_JF_RTOL)
    assert abs(len(w) - len(f)) <= MI_ITER_SLACK
    mass = MI_MASS_CORR[out["generation"]]
    for stage in ("stage2", "stage3"):
        for k, r in out[stage]["increment"].items():
            assert r["corr"] > (mass if k in ("MU", "PH", "PSFC") else MI_INC_CORR), (stage, k, r)
            assert abs(r["rms_ratio"] - 1.0) < MI_INC_RMS, (stage, k, r)
    if out["generation"] == "wrf_481":   # with WRFPLUS 4.8.1's own TL the mass fields meet 4.7.1's bound
        for k, r in out["stage2_wrfplus_tl"]["increment"].items():
            assert r["corr"] > MI_INC_CORR and abs(r["rms_ratio"] - 1.0) < MI_INC_RMS, (k, r)


#: multi_inc tolerances, from the pb run against WRFDA 4.7.1 (2026-12-08, docs/var.md):
#: stage 1 46 files, the same reports in each, QC agreeing to >= 0.99973 (two metar
#: files), slot 1's O-B within 5e-12, later slots' O-B rms differences up to 6% of the O-B
#: rms (a 3-report buoy file; 1% or less in files of more than 10 reports); stage 2 J0
#: 5.2e-4, |grad J0| 1.7e-2, final J 6.6e-4, 27 minimize_cg lines against 28; increments
#: correlate to >= 0.99928 (rms within 0.77%) at both resolutions.  Against WRFDA 4.8.1
#: (wrf_481, the same day): QC >= 0.99920, slot 1 within 1.1e-11, later slots up to 5% (1.2%
#: with more than 10 reports); J0 5.4e-4, |grad J0| 1.9e-2, final J 7.1e-4, 27 lines against
#: 28; U, V, T, QVAPOR correlate to >= 0.99923, the mass fields (MU, PH, PSFC) to 0.99722 (rms
#: within 1.43%).  That gap is WRFPLUS 4.8.1's TL/AD, which keep 4.7.1's lateral MU relaxation
#: about the 4.8.1 forward: with that TL (stage2_wrfplus_tl) MU, PH and PSFC reach 0.99933,
#: 0.99929 and 0.99935 (2026-12-21), 4.7.1's level.
MI_QC_AGREE = 0.999
MI_SLOT1_ATOL = 1e-9
MI_OMB_REL = 0.1
MI_J0_RTOL = 2e-3
MI_G0_RTOL = 4e-2
MI_JF_RTOL = 3e-3
MI_ITER_SLACK = 2
MI_INC_CORR = 0.999
MI_MASS_CORR = {"wrf_471": 0.999, "wrf_481": 0.995}
MI_INC_RMS = 0.02


# ------------------------------------------------------------ the L2-style OSSE on the real window

STRICT = dict(GPUWM_WRF_EXACT="1", WOOF_WRF_EXACT_DIAGNOSTICS="1", WOOF_WRF_EXACT_ADVECTION="1",
              GPUWM_WRF_EXACT_DIFFUSION="1", GPUWM_WRF_EXACT_BIGSTEP="1")


@pytest.mark.skipif(os.environ.get("WOOF_TEST_VAR4D_BACKEND", "host") == "host"
                    and not any(shutil.which(c) for c in ("clang++", "g++", "c++")), reason="no C++ compiler")
@pytest.mark.parametrize("generation", ["wrf_471", "wrf_481"])
def test_osse_two_outer_loops_on_the_real_window(tmp_path, generation):
    """The dry periodic OSSE (``tests/_var4d_osse.py``): two outer loops with
    the nonlinear rerun and the window relinearised about it, with the window
    following the ``mu_relax_generation`` / ``diffusion_generation`` ``generation``."""
    backend = os.environ.get("WOOF_TEST_VAR4D_BACKEND", "host")
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT), WOOF_HOST_CACHE=str(tmp_path / "hostcache"),
               WOOF_HOST_THREADS="4", WOOF_VAR4D_GENERATION=generation, **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_osse.py")], capture_output=True, text=True,
                          env=env, timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    (j0_1, jf_1, it_1), (j0_2, jf_2, it_2) = out["j"]
    jb, ja1, ja2 = out["j_nl"]
    assert out["generation"] == generation
    assert out["calls"] == [2]
    # loop 1 starts at the background's J; loop 2 at the nonlinear J of loop 1's analysis (Jb from the first guess)
    assert j0_1 == pytest.approx(jb, rel=1e-12)
    assert j0_2 == pytest.approx(ja1, rel=1e-12)
    # two outer loops lower J: the nonlinear J after each loop, and each loop's own minimisation
    assert ja1 < 0.2 * jb and ja2 < ja1
    assert jf_1 < j0_1 and jf_2 < j0_2 and it_1 >= 1 and it_2 >= 1
    # the increments accumulate (cvt = xhat1 + xhat2; the start is the background plus both)
    assert out["cvt_sum"] and out["acc"] < 1e-12
    # the gradient is consistent: WRFDA's Taylor test, and the relinearised window is its transpose
    for digits, best in out["taylor"]:
        assert digits >= 4 and best == pytest.approx(1.0, abs=1e-3)
    for lhs, rhs in out["dots"]:
        assert abs(lhs) > 1.0 and lhs == pytest.approx(rhs, rel=1e-12)
    # TL against finite differences of the nonlinear rerun about loop 1's analysis: first order in eps
    fd_big, fd_small = out["fd"]
    assert fd_small < 1e-5 and fd_small < fd_big / 50.0
