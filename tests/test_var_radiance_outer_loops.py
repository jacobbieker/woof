"""4D-Var with radiances and outer loops (``max_ext_its > 1``; plan 4D.6.R-c).

WRFDA 4.8.1 (the same as 4.7.1) per outer loop ``it``:

- ``da_get_innov_vector`` recomputes each slot's ``H(x_b)``, K-matrix and
  VarBC predictors about the rerun, then ``da_varbc_coldstart`` (channels
  whose predictors are all warm are skipped; the predictors' mean and spread
  only while no predictor is warm), ``da_varbc_direct`` with the coefficients
  so far, and ``da_qc_rad`` (``da_get_innov_vector.inc:200-219``);
- ``da_varbc_precond`` runs in loop 1 only (224): ``vtox``, ``bgerr`` and
  ``nobs`` stay loop 1's;
- after the loop, ``da_varbc_update(it, cv_size, xhat, iv)`` adds ``vtox`` of
  that loop's ``xhat`` (not ``cvt``) to the coefficients, turns ``pred_use``
  0 into 1 where ``nobs >= varbc_nobsmin``, and writes ``VARBC.out_NN``
  (``VARBC.out`` after the last) (``da_solve.inc:1090``);
- a pixel whose pressure was not monotonic keeps ``tb_inv = missing_r``
  (``da_get_innov_vector_crtm.inc:474``; later loops only recompute
  ``tb_inv`` where it is not missing, 726-727), so it stays out of every
  later loop.

Asserted here (synthetic and the tutorial's FGAT files): the preconditioning
is loop 1's, the coefficients are updated after each loop with that loop's
``xhat``, the missing pixels are carried, and the operator may be one per
loop.  Against WRFDA: tests/test_var_fgat_radiance_wrfda.py's two-loop L1 lane.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.da.var import fourd as f4
from woof.da.var import outer4d as o4
from woof.da.var import radiance as rad
from woof.da.var import varbc as vbc

from test_var_fgat_radiance import SEVIRI, W, _fgat_dir, _seviri_scenes
from test_var_outer4d import _relabel
from test_var_radiance import _LinearCRTM, _batch
from test_var_varbc import _extras


def _attached(rng, precondition=True, vb=None):
    nx, ny, nz = 12, 10, 8
    b = _extras(_batch(rng, nx, ny, nz, n=40, nchan=3), rng, nz)
    vb = vb or vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17))})
    b.inv = b.inv - vb.bias_all([b])[0]
    term = rad.RadianceTerm([b], (nx, ny, nz))
    return vb, vb.attach(term, precondition=precondition)


def test_attach_without_preconditioning_keeps_loop_ones():
    rng = np.random.default_rng(3)
    vb, t1 = _attached(rng)
    chans = [c for c in vb.instruments["abi_g16"].channels if c.vtox is not None]
    assert chans
    before = [(c.nobs, c.vtox.copy(), c.bgerr.copy()) for c in chans]
    # loop 2: other pixels, other errors; the block's vtox, bgerr and nobs are loop 1's
    _, t2 = _attached(np.random.default_rng(4), precondition=False, vb=vb)
    after = [(c.nobs, c.vtox, c.bgerr) for c in chans]
    for (n0, v0, g0), (n1, v1, g1) in zip(before, after):
        assert n0 == n1 and np.array_equal(v0, v1) and np.array_equal(g0, g1)
    assert t2.control_size == t1.control_size
    v = rng.standard_normal(t1.control_size)
    assert t2.jp(v) == t1.jp(v)
    # a precondition-free attach needs an earlier one
    with pytest.raises(ValueError, match="before any preconditioning"):
        _attached(np.random.default_rng(5), precondition=False)


def test_missing_pixels_stay_missing():
    """``radiance_term_slots(missing=)``: the marked pixels' innovations are missing and the QC
    rejects them; the rest are unchanged."""
    d = _fgat_dir()
    from woof.da.var.analysis import wrftoxb

    recs, _, proj, fgs = _seviri_scenes(d)
    slots, _ = rad.bin_slots(recs, 7, *W)
    xbs = [wrftoxb(f)[0] for f in fgs]
    surf = [rad.read_surface(f.path) for f in fgs]
    qc = rad.RadianceQC(thinning=False, error_k={c: 0.3 for c in SEVIRI})
    t1, _ = rad.radiance_term_slots(slots, xbs, surf, proj, _LinearCRTM(), settings=qc)
    assert all(not b.extra["not_monotonic"].any() for b in t1.batches)
    missing = [np.zeros(b.n, bool) for b in t1.batches]
    missing[2][[0, 5, 7]] = True
    t2, rep = rad.radiance_term_slots(slots, xbs, surf, proj, _LinearCRTM(), settings=qc, missing=missing)
    for b1, b2, m in zip(t1.batches, t2.batches, missing):
        assert np.isnan(b2.inv[m]).all() and (b2.qc[m] < 0).all()
        np.testing.assert_array_equal(b2.inv[~m], b1.inv[~m])
        np.testing.assert_array_equal(b2.qc[~m], b1.qc[~m])
    assert int(t1.mask.sum()) - int(t2.mask.sum()) == 3 * len(SEVIRI)
    assert rep["slots"][2]["sensors"]["seviri_m10"]["missing_from_earlier_loop"] == 3
    with pytest.raises(ValueError, match="an earlier loop's"):
        rad.radiance_term_slots(slots, xbs, surf, proj, _LinearCRTM(), settings=qc, missing=missing[:-1])


def _two_loops(monkeypatch=None, crtm=None, max_ext_its=2):
    from woof.da.var.analysis import analyse, read_first_guess

    d = _fgat_dir()
    recs, _, _, _ = _seviri_scenes(d)
    times = [f"2008-02-05_{h}:00:00" for h in range(12, 19)]
    fg = read_first_guess(d / "fg01")
    vb = vbc.VarBC({"seviri_m10": vbc.template("seviri_m10", range(4, 12))})
    qc = rad.RadianceQC(thinning=False, error_k={c: 0.3 for c in SEVIRI})

    def persistence(it, state):
        return o4.Trajectory(slots=[_relabel(state, t) for t in times])

    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], fg,
                fgat=[_relabel(fg, t) for t in times], time_window=W, ntmax=10, eps=0.01, max_ext_its=max_ext_its,
                var4d=f4.Var4D(nl_model=persistence, var4d_bin=3600, time_step=360), radiances=recs,
                crtm=crtm if crtm is not None else _LinearCRTM(), radiance_qc=qc, varbc=vb, report_fit=False)
    return r, vb


def test_varbc_is_updated_after_every_outer_loop(monkeypatch):
    """Two loops on the tutorial's FGAT files (a persistence nonlinear model, the identity TL):
    one preconditioning, the coefficients updated after each loop with that loop's ``xhat``,
    the predictors' statistics loop 1's, and loop 2's bias from loop 1's coefficients."""
    calls = []
    attach, update = vbc.VarBC.attach, vbc.VarBC.update

    def spy_attach(self, term, precondition=True):
        calls.append(("attach", precondition))
        return attach(self, term, precondition=precondition)

    def spy_update(self, term, v):
        calls.append(("update", np.array(v)))
        return update(self, term, v)

    monkeypatch.setattr(vbc.VarBC, "attach", spy_attach)
    monkeypatch.setattr(vbc.VarBC, "update", spy_update)
    r, vb = _two_loops()
    assert [c[0] for c in calls] == ["attach", "update", "attach", "update"]
    assert calls[0][1] is True and calls[2][1] is False
    loops = r.radiance["varbc_loops"]
    assert len(loops) == 2 and len(r.cg) == 2
    # each loop's update is that loop's own xhat (not cvt): the two differ and sum to r.cvt's block
    v1, v2 = calls[1][1], calls[3][1]
    assert v1.size == v2.size == r.radiance["varbc_controls"] and not np.array_equal(v1, v2)
    inst = vb.instruments["seviri_m10"]
    p1 = {ch: np.array(p) for ch, use, p in loops[0]["seviri_m10"]}
    p2 = {ch: np.array(p) for ch, use, p in loops[1]["seviri_m10"]}
    off = 0
    used = [c for c in inst.channels if c.vtox is not None]   # the scene's channels (the block's layout)
    assert sum(c.npred for c in used) == v1.size
    for c in used:
        assert c.pred_use.tolist() == [u for ch, u, _ in loops[0]["seviri_m10"] if ch == c.channel][0]
        assert (c.pred_use >= 0).sum() == c.npred and not (c.pred_use == 0).any()   # warm after loop 1
        seg = v2[off:off + c.npred]
        np.testing.assert_allclose(p2[c.channel] - p1[c.channel], c.vtox @ seg, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(c.param, p2[c.channel])
        off += c.npred


def test_crtm_per_loop_and_its_refusal():
    seen = []

    class Tagged(_LinearCRTM):
        def __init__(self, tag):
            self.tag = tag

        def simulate(self, *a, **k):
            seen.append(self.tag)
            return super().simulate(*a, **k)

    r, _ = _two_loops(crtm=[Tagged(1), Tagged(2)])
    assert len(seen) == 14 and seen[:7] == [1] * 7 and seen[7:] == [2] * 7 and len(r.cg) == 2
    with pytest.raises(ValueError, match="one per 4D-Var outer loop"):
        _two_loops(crtm=[_LinearCRTM()] * 3)
