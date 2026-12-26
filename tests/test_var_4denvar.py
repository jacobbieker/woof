"""woof.da.var.envar4d: WRFDA's 4DEnVar (use_4denvar), the hybrid's ensemble by time slot.

Synthetic (everywhere): three slots of random linear observation stencils
on test_var_cost's grid, each slot with its own smooth random ensemble.

- **Adjoint (O3) and gradient (O4):** ``<H' U v, y> = <v, U^T H'^T y>``
  over the slot loop to 1e-13, and ``da_check_gradient``'s Taylor ratio
  within 1e-6 of 1 (hybrid and full-ensemble weights).
- **Slot binning:** slot ``n``'s ``y`` is ``H'_n`` of the static increment
  plus slot ``n``'s ensemble increment, word for word against
  :class:`~woof.da.var.hybrid.HybridReferenceU` built on that slot's
  ensemble; changing one slot's ensemble moves only that slot's ``y``.
- **One ensemble for all slots** is 3DEnVar on the slots' observations
  together: the same ``y`` words, and the same ``J`` and minimisation to
  1e-12 (the adjoint sums the slots' ``U^T`` in WRFDA's order, so the
  gradient's last bits differ).
- **Refusals:** a list of ensembles without ``use_4denvar``, ``use_4denvar``
  with one ensemble, a count or size mismatch.
- **Device tiers (CUDA and Metal):** the oracle tier's slot loop (``y =
  H' U v`` per slot, ``U^T H'^T g``, J, grad J, the analysis-slot ``xa``
  and a 5-iteration minimisation's ``cvt``) is the reference's words; the
  production tier is within binary32 and, under strict numerics, one
  digest on CUDA and Metal; both in fast and strict child processes.

The WRFDA 4.8.1 gate is tests/test_var_4denvar_oracle.py.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof.da.var import envar4d as e4
from woof.da.var import hybrid as hy
from woof.da.var.cost import check_gradient
from woof.da.var.minimise import minimise_cg

from test_var_cost import synthetic_obs
from test_var_hybrid import NE, _serial, _setup, _ensemble, _static_scale

NSLOTS = 3


def _slots(b, xb):
    return [synthetic_obs(b, xb, nobs=90, seed=31 + n) for n in range(NSLOTS)]


def _ensembles(b, xb, seeds=(21, 22, 23)):
    scale = _static_scale(b, xb)
    return [hy.Ensemble.from_members(_ensemble(scale, seed=s)) for s in seeds]


def _cost(je_factor=2.0, opt=2, seeds=(21, 22, 23)):
    b, xb, _, cfg, _ = _setup(je_factor, opt)
    cfg = dataclasses.replace(cfg, use_4denvar=True)
    eps = _ensembles(b, xb, seeds)
    terms = _slots(b, xb)
    return e4.envar_cost(b, xb, e4.SlotObsTerm(terms), eps, cfg), b, xb, eps, terms, cfg


@pytest.mark.parametrize("je_factor,opt", [(2.0, 2), (1.0, 0)])
def test_slot_loop_adjoint(je_factor, opt):
    cost, *_ = _cost(je_factor, opt)
    rng = np.random.default_rng(4)
    v = rng.standard_normal(cost.cv_size)
    y = rng.standard_normal(cost.term.size)
    (hv,) = cost.vtoy(v)
    lhs = _serial(hv, y)
    rhs = _serial(v, cost.vtoy_adj([y]))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)


@pytest.mark.parametrize("je_factor,opt", [(2.0, 2), (1.0, 0)])
def test_check_gradient(je_factor, opt):
    cost, *_ = _cost(je_factor, opt)
    v = np.random.default_rng(7).uniform(size=cost.cv_size) - 0.5
    j = cost.calculate_j(v, None, iter_=1)
    assert j.total == j.jb + j.jo + j.je
    out = check_gradient(cost, v)
    assert abs(out["best"] - 1.0) <= 1e-6, out


def test_each_slot_sees_its_own_ensemble():
    cost, b, xb, eps, terms, cfg = _cost()
    v = np.random.default_rng(2).standard_normal(cost.cv_size)
    (y,) = cost.vtoy(v)
    o = cost.term.offsets
    for n in range(NSLOTS):
        u = hy.HybridReferenceU(b, cost.u.alpha, eps[n], cost.u.xb, cost.u.jb_factor)
        want = terms[n].tl(u.apply(v)["xa"])
        assert np.array_equal(y[o[n]:o[n + 1]], np.asarray(want).ravel()), n
        assert all(np.array_equal(cost.slot_xa(v, n)[k], u.apply(v)["xa"][k]) for k in ("u", "t", "p", "rho"))
    other, *_ = _cost(seeds=(21, 99, 23))
    (y2,) = other.vtoy(v)
    moved = [not np.array_equal(y[o[n]:o[n + 1]], y2[o[n]:o[n + 1]]) for n in range(NSLOTS)]
    assert moved == [False, True, False]


def test_one_ensemble_for_every_slot_is_3denvar():
    from woof.da.var.cost import SparseObsTerm

    cost, b, xb, eps, terms, cfg = _cost(seeds=(21, 21, 21))
    # the slots' stencils as one term, in slot order
    cat = lambda name: np.concatenate([np.asarray(getattr(t, name)) for t in terms])  # noqa: E731
    one = SparseObsTerm(terms[0].shapes, np.concatenate([t.field for t in terms]),
                        np.concatenate([t.index for t in terms]), np.concatenate([t.weight for t in terms]),
                        cat("d"), cat("err"), qc=np.where(cat("mask"), 0, -5), groups=cost.term.jo_split())
    flat = hy.hybrid_cost(b, xb, one, eps[0], dataclasses.replace(cfg, use_4denvar=False))
    v = np.random.default_rng(5).standard_normal(cost.cv_size)
    assert np.array_equal(cost.vtoy(v)[0], flat.vtoy(v)[0])
    np.testing.assert_allclose(cost.vtoy_adj([cost.d[0]]), flat.vtoy_adj([flat.d[0]]), rtol=0,
                               atol=1e-12 * np.abs(flat.vtoy_adj([flat.d[0]])).max())
    # five iterations: CG amplifies the gradients' last-bit differences on this synthetic case (3.6e-7 by ten)
    a = minimise_cg(cost, ntmax=5, eps=1e-6)
    f = minimise_cg(flat, ntmax=5, eps=1e-6)
    assert a.iterations == f.iterations
    assert a.j_final == pytest.approx(f.j_final, rel=1e-12)


def test_refusals():
    cost, b, xb, eps, terms, cfg = _cost()
    with pytest.raises(ValueError, match="3 ensembles for 2 time slots"):
        e4.check_ensembles(eps, 2)
    small = hy.Ensemble.from_members(_ensemble(_static_scale(b, xb), seed=5, ne=NE - 1))
    with pytest.raises(ValueError, match="different sizes"):
        e4.check_ensembles([eps[0], small, eps[2]], 3)
    with pytest.raises(TypeError, match="own increment"):
        cost.term.tl({})
    from woof.da.var.analysis import _ensemble_slots

    with pytest.raises(ValueError, match="one ensemble per time slot"):
        _ensemble_slots(eps[0], cfg, 3)
    with pytest.raises(ValueError, match="use_4denvar=True"):
        _ensemble_slots(eps, dataclasses.replace(cfg, use_4denvar=False), 3)
    assert _ensemble_slots(eps[0], dataclasses.replace(cfg, use_4denvar=False), 3) is None
    assert _ensemble_slots(eps[0], cfg, None) is None  # 4DEnVar with one slot is 3DEnVar
    hy.HybridConfig(je_factor=2.0, use_4denvar=True).check()


def test_analyse_refuses_4denvar_setups_before_reading(tmp_path):
    """On the files' times alone: the ``be.dat`` here does not exist and is never opened."""
    from woof.da.var.analysis import analyse

    from test_var_fgat import _slot_files

    obs, fgs = _slot_files(tmp_path)
    be, fg = tmp_path / "missing-be.dat", fgs[3]
    b, xb, _, cfg, _ = _setup()
    scale = _static_scale(b, xb)
    eps = [hy.Ensemble.from_members(_ensemble(scale, seed=s)) for s in range(7)]
    c4 = dataclasses.replace(cfg, use_4denvar=True)
    kw = dict(fgat=fgs, window_minutes=180.0)
    with pytest.raises(ValueError, match="6 ensembles for 7 time slots"):
        analyse(be, obs, fg, ensemble=eps[:6], hybrid=c4, **kw)
    with pytest.raises(ValueError, match="one ensemble per time slot"):
        analyse(be, obs, fg, ensemble=eps[0], hybrid=c4, **kw)
    with pytest.raises(ValueError, match="use_4denvar=True"):
        analyse(be, obs, fg, ensemble=eps, hybrid=cfg, **kw)
    with pytest.raises(ValueError, match="both an ensemble and a HybridConfig"):
        analyse(be, obs, fg, ensemble=eps[0], **kw)


# ------------------------------------------------------------ woof var's flags

SLOT_TIMES = ("2008-02-05_12:00:00", "2008-02-05_13:00:00", "2008-02-05_14:00:00")


@pytest.fixture()
def slots(tmp_path):
    """Three slot first guesses (12, 13, 14Z; the analysis at 13Z), their ob files and
    two members with a record at every slot time, all tiny."""
    from test_var_hybrid_cli import _member_fields, _wrf

    fgs = [_wrf(tmp_path / f"fg0{n}", [{}], [t]) for n, t in enumerate(SLOT_TIMES, start=1)]
    obs = []
    for n in range(1, 4):
        (tmp_path / f"ob0{n}.ascii").write_text(f"slot {n}\n")
        obs.append(tmp_path / f"ob0{n}.ascii")
    for m, base in (("m1", 0.0), ("m2", 3.0)):
        _wrf(tmp_path / m, [_member_fields(base + n, 2.0 + n * base, 0.5, 90000.0 + n) for n in range(3)],
             list(SLOT_TIMES))
    for n in range(1, 4):
        perts = {k: np.zeros((2, 4, 3, 2) if k != "ps" else (2, 4, 3)) for k in hy.FIELDS}
        for k in perts:
            perts[k][0] += float(n)
            perts[k][1] -= float(n)
        hy.write_ep(tmp_path / f"ep0{n}", perts)
    return tmp_path, fgs, obs


def _door(tmp_path, fgs, obs, *extra):
    from woof.cli import build_parser
    from woof.var_cli import _fgat_kwargs, _hybrid_kwargs

    argv = ["var", "--be", str(tmp_path / "be.dat"), "--first-guess", str(fgs[1]), "--out", str(tmp_path / "b")]
    for o, f in zip(obs, fgs):
        argv += ["--fgat-obs", str(o), "--fgat-first-guess", str(f)]
    args = build_parser().parse_args(argv + [str(x) for x in extra])
    fgat_kw, _ = _fgat_kwargs(args)
    return _hybrid_kwargs(args, slots=fgat_kw.get("fgat"))


def test_cli_4denvar_from_members_reads_each_slot_at_its_time(slots):
    tmp_path, fgs, obs = slots
    m = ("--ensemble-member", tmp_path / "m1", "--ensemble-member", tmp_path / "m2", "--je-factor", "2")
    kw, recipe = _door(tmp_path, fgs, obs, "--4denvar", *m)
    assert kw["hybrid"].use_4denvar and len(kw["ensemble"]) == 3
    assert recipe["member_times"] == list(SLOT_TIMES) and recipe["members"] == [["m1", "m2"]] * 3
    for n in range(3):
        want = hy.ep_from_wrf([tmp_path / "m1", tmp_path / "m2"], time_index=[n, n])
        assert recipe["perturbations_sha256"][n] == hy.perturbations_sha256(want)
    assert len(set(recipe["perturbations_sha256"])) == 3
    # without --4denvar: WRFDA's FGAT hybrid, one ensemble at the analysis time (13Z)
    kw1, recipe1 = _door(tmp_path, fgs, obs, *m)
    assert not kw1["hybrid"].use_4denvar and isinstance(kw1["ensemble"], hy.Ensemble)
    assert recipe1["perturbations_sha256"] == recipe["perturbations_sha256"][1]


def test_cli_4denvar_from_ep_dirs(slots):
    tmp_path, fgs, obs = slots
    dirs = [x for n in range(1, 4) for x in ("--fgat-ep-dir", tmp_path / f"ep0{n}")]
    kw, recipe = _door(tmp_path, fgs, obs, "--4denvar", *dirs, "--ensdim-alpha", "2", "--je-factor", "2")
    assert recipe["ep_dirs"] == ["ep01", "ep02", "ep03"] and recipe["use_4denvar"]
    assert [float(e.t[0, 0, 0, 0]) for e in kw["ensemble"]] == [n * np.sqrt(1.0) for n in (1.0, 2.0, 3.0)]


@pytest.mark.parametrize("extra, message", [
    (("--fgat-ep-dir", "{ep01}", "--ensdim-alpha", "2", "--je-factor", "2"), "add --4denvar"),
    (("--4denvar", "--ep-dir", "{ep01}", "--ensdim-alpha", "2", "--je-factor", "2"), "not --ep-dir"),
    (("--4denvar", "--fgat-ep-dir", "{ep01}", "--ensdim-alpha", "2", "--je-factor", "2"), "1 --fgat-ep-dir for 3"),
    (("--4denvar", "--fgat-ep-dir", "{ep01}", "--fgat-ep-dir", "{ep02}", "--fgat-ep-dir", "{ep03}",
      "--je-factor", "2"), "--fgat-ep-dir needs --ensdim-alpha"),
    (("--4denvar", "--je-factor", "2"), "--4denvar, --je-factor need an ensemble"),
    (("--4denvar", "--ensemble-member", "{m1}", "--ensemble-member", "{fg01}", "--je-factor", "2"),
     r"slot 2 \(2008-02-05_13:00:00\) has 1 --ensemble-member record"),
    (("--4denvar", "--ensemble-member", "{m1}", "--fgat-ep-dir", "{ep01}", "--je-factor", "2"), "not both"),
])
def test_cli_4denvar_refusals(slots, extra, message):
    tmp_path, fgs, obs = slots
    names = {k: str(tmp_path / k) for k in ("ep01", "ep02", "ep03", "m1", "fg01")}
    with pytest.raises(ValueError, match=message):
        _door(tmp_path, fgs, obs, *(x.format(**names) for x in extra))


def test_cli_4denvar_needs_the_slots(slots):
    from woof.cli import build_parser
    from woof.var_cli import _hybrid_kwargs

    tmp_path, fgs, obs = slots
    args = build_parser().parse_args(["var", "--be", "be.dat", "--obs", str(obs[0]), "--first-guess", str(fgs[1]),
                                      "--out", "b", "--4denvar", "--ensemble-member", str(tmp_path / "m1"),
                                      "--je-factor", "2"])
    with pytest.raises(ValueError, match="FGAT's time slots"):
        _hybrid_kwargs(args)


# ------------------------------------------------------------ device tiers

#: SHA-256 of the production tier's y (vtoy) and cv (vtoy_adj) words for
#: (je_factor, opt) = (2.0, 2) and (1.0, 0): CUDA's, and Metal's under
#: strict numerics.
PRODUCTION_DIGESTS = {
    "production2": "aded5cd153ff802db98d9090bc7be2087aa5d283dd5e3401200a598582ddb783",
    "production1": "02fe1645865b33022a0be316015c82e3c41354029f697f299e73ccb9c6b19635",
}


def _device_words(je_factor, opt, precision):
    """The device slot loop against the reference: (max rel diffs, sha of the production words)."""
    rc, b, xb, eps, terms, cfg = _cost(je_factor, opt)
    dc = e4.envar_cost(b, xb, e4.SlotObsTerm(terms), eps, cfg, tier=precision)
    rng = np.random.default_rng(7)
    v = rng.standard_normal(rc.cv_size)
    g = rng.standard_normal(rc.term.size)
    pairs = [("y", dc.vtoy(dc.asarray(v))[0], rc.vtoy(v)[0]),
             ("UT", dc.vtoy_adj([g.astype(dc.dtype)]), rc.vtoy_adj([g]))]
    words = hashlib.sha256()
    for _, a, _ in pairs:
        a = np.asarray(a.get() if hasattr(a, "get") else a)
        words.update(np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).tobytes())
    jr, gr = rc.value_and_gradient(v)
    jd, gd = dc.value_and_gradient(dc.asarray(v))
    pairs.append(("grad", gd, gr))
    pairs.append(("xa", dc.slot_xa(v, 1)["t"], rc.slot_xa(v, 1)["t"]))
    report = {}
    for name, a, want in pairs:
        a = np.asarray(a.get() if hasattr(a, "get") else a, dtype=np.float64)
        d = np.abs(a.reshape(np.shape(want)) - want)
        report[name] = float(d.max()) / max(float(np.abs(want).max()), 1e-300)
    report["J"] = abs(jd.total - jr.total) / abs(jr.total)
    if precision == "oracle":
        a, f = minimise_cg(rc, ntmax=5, eps=1e-12), minimise_cg(dc, ntmax=5, eps=1e-12)
        report["cvt"] = float(np.abs(np.asarray(f.xhat.get()) - a.xhat).max())
        report["j_cg"] = max(abs(x - y) for x, y in zip(a.j, f.j))
    return report, words.hexdigest()


@requires_gpu
@pytest.mark.parametrize("je_factor,opt", [(2.0, 2), (1.0, 0)])
def test_oracle_tier_slot_loop_is_the_reference_word_for_word(je_factor, opt):
    report, _ = _device_words(je_factor, opt, "oracle")
    bad = {k: v for k, v in report.items() if v != 0.0}
    assert not bad, bad


@requires_gpu
@pytest.mark.parametrize("je_factor,opt", [(2.0, 2), (1.0, 0)])
def test_production_tier_slot_loop_is_within_binary32(je_factor, opt):
    report, _ = _device_words(je_factor, opt, "production")
    bad = {k: v for k, v in report.items() if not v <= 1e-5}
    assert not bad, bad


_CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from test_var_4denvar import _device_words
os.environ["GPUWM_NUMERICS"] = sys.argv[2]  # tests/conftest.py (imported above) names strict
from woof import numerics
assert numerics.mode() == sys.argv[2], (numerics.mode(), sys.argv[2])
out = {}
for je, opt in ((2.0, 2), (1.0, 0)):
    r, _ = _device_words(je, opt, "oracle")
    out[f"oracle{int(je)}"] = max(r.values())
    _, d = _device_words(je, opt, "production")
    out[f"production{int(je)}"] = d
print("RESULT " + json.dumps(out))
"""


@requires_gpu
@pytest.mark.parametrize("mode", ["fast", "strict"])
def test_slot_loop_words_in_fast_and_strict_child_processes(mode):
    env = dict(os.environ, GPUWM_NUMERICS=mode)
    here = Path(__file__).resolve().parent
    proc = subprocess.run([sys.executable, "-c", _CHILD, str(here), mode], env=env, capture_output=True, text=True,
                          timeout=1800, cwd=here.parent)
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = [s for s in proc.stdout.splitlines() if s.startswith("RESULT ")][-1]
    got = json.loads(line[len("RESULT "):])
    print(f"{mode}: {got}")
    assert got["oracle2"] == 0.0 and got["oracle1"] == 0.0, got
    from woof import backend

    if mode == "strict" or backend.active() == "cuda":
        assert {k: got[k] for k in PRODUCTION_DIGESTS} == PRODUCTION_DIGESTS, got


# ------------------------------------------------------------ lightning per slot (M2)


def _lightning_case(tier="reference"):
    """4DEnVar with WRFDA lightning in slots 1 and 3 (none in slot 2) on the lightning tests' grid
    (8 x 7 x 40): per slot the conventional term then that slot's :class:`LightningTerm`."""
    import _var_wrfda_synthetic as syn
    from test_var_be_dat import _synthetic
    from test_var_cost import synthetic_obs as sobs
    from test_var_lightning import POINTS, _file, _Proj
    from test_var_lightning import _xb as lxb
    from test_var_transforms_reference import _xb as uxb

    from woof.da.var import be_dat as bd
    from woof.da.var import fgat as fm
    from woof.da.var import lightning_wrfda as lw
    from woof.da.var.fourd import _SlotTerm

    nx, ny, nz = syn.NX, syn.NY, syn.NZ
    be = _synthetic(ni=nx, nj=ny, nk=nz, nb2d=2, cv_options=5)
    b = bd.setup_be_regional(be, ix=nx, jy=ny, kz=nz, ds=12000.0, config=bd.BeConfig(cv_options=5))
    xb = dict(uxb(np.random.default_rng(5), nx, ny, nz), ds=12000.0)
    xl = lxb()
    files = [_file(xl, POINTS[:3]), _file(xl, []), _file(xl, POINTS[3:])]
    liv = lw.innovations_fgat(lw.lightning_obs_fgat(files, _Proj(nx, ny), xl), [xl] * 3)
    lterms = [lw.LightningTerm(fm.slot(liv, n), xl) for n in range(3)]
    terms = [_SlotTerm([sobs(b, xb, nobs=60, seed=41 + n), lterms[n]]) for n in range(3)]
    rng = np.random.default_rng(9)
    eps = []
    for _ in range(3):
        m = {k: 0.3 * rng.standard_normal((NE, nx, ny) if k == "ps" else (NE, nx, ny, nz)) for k in hy.FIELDS}
        eps.append(hy.Ensemble.from_members(m))
    cfg = hy.HybridConfig(je_factor=2.0, alpha_vertloc_opt=0, alpha_corr_scale=30.0, use_4denvar=True)
    return e4.envar_cost(b, xb, e4.SlotObsTerm(terms), eps, cfg, tier=tier), lterms


def test_lightning_per_slot_adjoint_and_gradient():
    cost, _ = _lightning_case()
    rng = np.random.default_rng(3)
    v = rng.standard_normal(cost.cv_size)
    y = rng.standard_normal(cost.term.size)
    lhs = float(np.dot(cost.vtoy(v)[0], y))
    rhs = float(np.dot(v, cost.vtoy_adj([y])))
    assert lhs == pytest.approx(rhs, rel=1e-12)
    r = check_gradient(cost, 0.1 * rng.standard_normal(cost.cv_size), pdx=1e-16)
    assert abs(r["best"] - 1.0) <= 1e-6, r


def test_lightning_rows_are_the_fgat_term_of_each_slots_increment():
    """Slot ``n``'s lightning rows are FGAT's lightning term of slot ``n``'s increment, word for word."""
    cost, lterms = _lightning_case()
    v = np.random.default_rng(4).standard_normal(cost.cv_size)
    y = cost.vtoy(v)[0]
    o = cost.term.offsets
    assert [t.m for t in lterms] == [lterms[0].m, 0, lterms[2].m] and lterms[0].m and lterms[2].m
    for n, t in enumerate(cost.term.terms):
        rows = y[o[n] + t.offsets[1]:o[n] + t.offsets[2]]
        want = np.asarray(lterms[n].tl(cost.slot_xa(v, n)), dtype=np.float64)
        assert np.array_equal(rows, want), n
    kinds = [k for k, _ in cost.term.jo_split() if k == "lightning"]
    assert kinds == ["lightning"]


@requires_gpu
def test_lightning_oracle_tier_is_the_reference_word_for_word():
    rc, _ = _lightning_case()
    dc, _ = _lightning_case("oracle")
    rng = np.random.default_rng(7)
    v = rng.standard_normal(rc.cv_size)
    g = rng.standard_normal(rc.term.size)
    assert np.array_equal(dc.vtoy(dc.asarray(v))[0], rc.vtoy(v)[0])
    assert np.array_equal(np.asarray(dc.vtoy_adj([g]).get()), rc.vtoy_adj([g]))
    a, f = minimise_cg(rc, ntmax=5, eps=1e-12), minimise_cg(dc, ntmax=5, eps=1e-12)
    assert list(a.j) == list(f.j) and np.array_equal(np.asarray(f.xhat.get()), a.xhat)
