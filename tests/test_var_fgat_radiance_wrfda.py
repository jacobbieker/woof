"""4D.6.A2's WRFDA gate: per-slot SEVIRI-like radiances in FGAT and 4D-Var against compiled WRFDA.

The lanes are ``bash tools/wrfda_oracle/run_fgat.sh da NAME`` (either runner finds
``seviri_setup.sh`` beside itself, from any directory) with ``SEVIRI`` set
(``seviri_setup.sh``) on a WRFDA build whose ``woof_dump.inc`` writes the
radiances (``woof_dump_rad``):

- ``WOOF_WRFDA481_FGAT_RAD_DIR``: VarBC off;
- ``WOOF_WRFDA481_FGAT_RADBC_DIR``: VarBC on from a cold ``VARBC.in``;
- ``WOOF_WRFDA481_4DVAR_RAD_DIR``: ``run_4dvar.sh l1`` with ``SEVIRI`` (and VarBC), the
  4D-Var lane (:func:`test_4dvar_l1_with_radiances_against_wrfda`; CUDA, the host, or a
  Metal Mac's host-backend child: ``WOOF_TEST_VAR4D_BACKEND``, 4D.6.R-d);
- ``WOOF_WRFDA481_4DVAR_RAD_JCDFI_DIR``: the same with ``NL_SET=perturbation.jcdfi_use=.true.``
  (4D.6.R-b, :func:`test_4dvar_l1_radiances_with_jcdfi_against_wrfda`).
- ``WOOF_WRFDA481_4DVAR_RAD_X2_DIR``: the same with ``MAX_EXT_ITS=2`` on a build that
  also dumps loop 2 (``woof_iv_02.bin``; 4D.6.R-c,
  :func:`test_4dvar_l1_radiances_two_outer_loops_against_wrfda`).

``WOOF_WRFDA471_*`` name the same lanes on WRFDA 4.7.1 (same ``var/`` code, 4.7.1 first guesses
and WRFPLUS trajectory).

Each directory holds the FGAT lane's files (``be.dat``, ``fg``, ``fg01`` ..
``fg07``, ``ob01.ascii`` .. ``ob07.ascii``, ``wrfda.out``,
``wrfvar_output``, ``woof_iv.bin``) and the scene: ``seviri01.bufr`` ..
``seviri07.bufr`` and ``scenes.npz``, the same pixels for woof
(``tools/wrfda_oracle/seviri_scene.py``: synthetic, clear sky, on the
tutorial's grid; two of its scenes fall outside the window, one sits in a
file of another hour, and a few pixels fail the reader's zenith and
cloud-mask screens).

WRFDA's CRTM (4.7.1 and 4.8.1) is 2.3.0 and woof's 2.4.1, so ``H(x_b)`` and the K-matrix
are replayed from WRFDA's dump (``tests/_var_seviri_replay.py``'s ``ReplayCRTM``, matched pixel by pixel on
latitude and longitude): everything else is woof's own: the time binning,
the screens, the per-slot thinning, each slot's background columns, VarBC's
predictors, cold start and bias over the window, the QC, the minimisation,
the TL/AD with the surface-pressure Jacobian, and the increments.  Checked:

- the binning: per slot the pixels WRFDA kept (``plocal``), in its order;
- each slot's background columns against the profiles WRFDA gave CRTM;
- the innovations (after VarBC) and the QC flags and errors, per slot;
- VarBC's predictors and cold-start coefficients, and the final ones (``VARBC.out``);
- ``J`` at the first iteration, the iteration count, the final ``J``;
- the increments against ``wrfvar_output`` (GV5's criteria).

Measured values and tolerances are in :data:`TOL` and docs/dev/WRFDA-4DVAR-PLAN.md (4D.6.A2).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import _var_seviri_replay as sv

#: The lanes, 4.8.1 (the gate of record) and 4.7.1: WRFDA's var/ is the same code in both; the
#: first guesses are not (the 4.8.1 forecast and trajectory hold the lateral MU relaxation).
LANES = {f"{lane}-{v}": f"WOOF_WRFDA{v.replace('.', '')}_FGAT_{key}_DIR"
         for v in ("4.8.1", "4.7.1") for lane, key in (("fgat", "RAD"), ("fgat_varbc", "RADBC"))}
VARBC_LANES = [n for n in LANES if n.startswith("fgat_varbc")]
NEED = ["be.dat", "fg", "woof_iv.bin", "wrfvar_output", "wrfda.out", "scenes.npz"] + \
    [f"fg0{n}" for n in range(1, 8)] + [f"ob0{n}.ascii" for n in range(1, 8)]
WINDOW = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
ANALYSIS = "2008-02-05_15:00:00"
_CG = re.compile(r"^\s*minimize_cg\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)")

#: Tolerances.  Measured on pb (2026-12-08/10, WRFDA 4.8.1 and 4.7.1, the same to the digits
#: shown; every radiance, VarBC and minimisation routine is the same file in both): columns 8.8e-15 (t), 4.1e-13 (q), 3.0e-14 (p) relative; inv 5.7e-14 K;
#: predictors 2.5e-13; J0 5e-16 and final J 1.5e-15 relative, 33 log lines on both sides;
#: increments max|d|/rms <= 8.4e-5 (PSFC), corr >= 0.9999999987; VARBC.out to its 3 decimals.
#: J and the increments are GV5's tolerances (tests/test_var_fgat.py).
TOL = {"profile_rtol": 1e-12, "inv_atol": 1e-12, "pred_rtol": 1e-11, "param_rtol": 1e-8, "j0_rtol": 1e-13,
       "jf_rtol": 1e-12, "inc_max_over_rms": 0.01, "inc_corr": 0.9999}


def _lane(name: str) -> Path:
    d = os.environ.get(LANES[name])
    if not d:
        pytest.skip(f"{LANES[name]} (run_fgat.sh da with SEVIRI, a radiance-dump build) is not set")
    d = Path(d)
    need = NEED + (["VARBC.in", "VARBC.out"] if name in VARBC_LANES else [])
    missing = [n for n in need if not (d / n).is_file()]
    if missing:
        pytest.fail(f"{LANES[name]}={d} is incomplete: no {missing}")
    # each lane runs the VarBC mode its name says (varbc_from_lane switches on VARBC.in)
    assert (d / "VARBC.in").is_file() == (name in VARBC_LANES), (name, d)
    return d


@lru_cache(maxsize=None)
def _dump(d: Path) -> dict:
    from woof.da.var.oracle import read_dump

    dump = read_dump(d / "woof_iv.bin")
    if "rad%num_inst" not in dump:
        pytest.fail(f"{d}/woof_iv.bin has no radiances: run the lane on a build with woof_dump_rad")
    assert int(dump["rad%num_inst"][()]) == 1
    return dump


def _cg(lines) -> list:
    out = []
    for ln in lines:
        m = _CG.match(ln)
        if m:
            out.append((int(m.group(1)), int(m.group(2)), float(m.group(3).replace("D", "e")),
                        float(m.group(4).replace("D", "e"))))
    return out


@lru_cache(maxsize=None)
def innovations(name: str):
    """The radiance term at the background, woof's side, with the replay."""
    from woof.da.var import analysis as an
    from woof.da.var import radiance as rad
    from woof.da.var.analysis import read_first_guess, wrftoxb
    from woof.da.var.obs_wrfda import LambertWRFDA

    d = _lane(name)
    fgs = [d / f"fg0{n}" for n in range(1, 8)]
    states = [wrftoxb(read_first_guess(p)) for p in fgs]
    proj = LambertWRFDA.from_attributes(read_first_guess(d / "fg").attrs)
    replay = sv.ReplayCRTM(_dump(d))
    vb = sv.varbc_from_lane(d)
    window = {"time_window_min": WINDOW[0], "time_window_max": WINDOW[1], "analysis_date": ANALYSIS}
    term, report = an._radiance_term_slots(rad, sv.records(d), fgs, states, proj, window, replay, sv.qc_settings(d), vb)
    return term, report, replay, vb


def _cat(term, attr):
    return np.concatenate([getattr(b, attr) for b in term.batches])


@pytest.mark.parametrize("name", list(LANES))
def test_binning_screens_and_thinning_per_slot(name):
    term, report, replay, _ = innovations(name)
    dump = _dump(_lane(name))
    plocal = dump["rad1%plocal"]
    per = np.bincount([b.slot for b in term.batches for _ in range(b.n)], minlength=7)
    assert per.tolist() == np.diff(plocal).tolist()
    np.testing.assert_array_equal(dump["rad1%ifgat"], np.repeat(np.arange(1, 8), np.diff(plocal)))
    # every pixel WRFDA kept, in its order (slot by slot, then read order)
    lat = np.concatenate([b.extra["record"].lat for b in term.batches])
    lon = np.concatenate([b.extra["record"].lon for b in term.batches])
    np.testing.assert_array_equal(replay.index(lat, lon), np.arange(plocal[-1]))
    assert len(report["dropped_outside_window"]) == 2


@pytest.mark.parametrize("name", list(LANES))
def test_background_columns_are_wrfdas(name):
    """Each slot's columns (its own first guess) are the profiles WRFDA gave CRTM."""
    term, _, replay, _ = innovations(name)
    dump = _dump(_lane(name))
    nz = next(iter(replay.seen.values()))[0].size   # the dump's nlevels is kme, one more than CRTM's layers
    tm, qm, pm = (dump[f"rad1%{v}"].T[:, :nz] for v in ("tm", "qm", "pm"))
    worst = {"t": 0.0, "q": 0.0, "p": 0.0}
    for k, (t, q, p) in replay.seen.items():
        assert np.all(np.isfinite(t)) and np.all(np.isfinite(q)) and np.all(np.isfinite(p)), k
        assert np.all(np.isfinite(tm[k])) and np.all(np.isfinite(qm[k])) and np.all(np.isfinite(pm[k])), k
        err = {"t": np.abs(t - tm[k]) / tm[k], "p": np.abs(p - pm[k]) / pm[k],
               "q": np.abs(q - qm[k]) / np.maximum(np.abs(qm[k]), 1e-12)}
        for v, e in err.items():   # a 0/0 would be NaN, and max() would pass over it
            assert np.all(np.isfinite(e)), (k, v)
            worst[v] = max(worst[v], float(np.max(e)))
    assert len(replay.seen) == dump["rad1%num_rad"][()]
    # the surface type (da_detsurtyp on the slot's LANDMASK, SEAICE and SNOWC)
    np.testing.assert_array_equal(np.concatenate([b.extra["columns"].isflg for b in term.batches]),
                                  dump["rad1%isflg"])
    print(f"{name}: columns' worst relative difference {worst}")
    assert max(worst.values()) <= TOL["profile_rtol"], worst


@pytest.mark.parametrize("name", list(LANES))
def test_innovations_and_qc_per_slot(name):
    term, _, _, _ = innovations(name)
    dump = _dump(_lane(name))
    inv, qc, err = dump["rad1%tb_inv"].T, dump["rad1%tb_qc"].T, dump["rad1%tb_error"].T
    got_qc = _cat(term, "qc")
    assert np.array_equal(got_qc >= 0, qc >= 0), np.argwhere((got_qc >= 0) != (qc >= 0))[:5]
    np.testing.assert_array_equal(_cat(term, "error"), err)
    used = qc >= 0
    assert used.sum() > 1000
    d = np.abs(_cat(term, "inv")[used] - inv[used])
    print(f"{name}: {int(used.sum())} used of {used.size}; |inv - WRFDA's| max {d.max():.2e} K")
    assert d.max() <= TOL["inv_atol"]
    plocal = dump["rad1%plocal"]
    for n in range(7):
        sl = slice(plocal[n], plocal[n + 1])
        b = [x for x in term.batches if x.slot == n]
        if b:
            assert np.array_equal(np.concatenate([x.qc for x in b]) >= 0, qc[sl] >= 0), n


@pytest.mark.parametrize("name", VARBC_LANES)
def test_varbc_cold_start_over_the_window(name):
    term, _, _, vb = innovations(name)
    from woof.da.var import varbc as vbc

    dump = _dump(_lane(name))
    pred = dump["rad1%pred"].T          # normalised by the window's mean and spread (da_varbc_coldstart)
    inst = vb.instruments[sv.SENSOR]
    got = vb._normalise(inst, np.concatenate([vbc.predictors(b) for b in term.batches]))
    print(f"predictors: max |woof - WRFDA| {np.abs(got[:, :5] - pred[:, :5]).max():.2e}")
    np.testing.assert_allclose(got[:, :5], pred[:, :5], rtol=TOL["pred_rtol"], atol=TOL["pred_rtol"])
    param = dump["rad1%param"]
    for k, ch in enumerate(int(c) for c in dump["rad1%ichan"]):
        c = inst.channel(ch)
        np.testing.assert_allclose(c.param, param[c.ipred, k], rtol=TOL["param_rtol"], atol=1e-12)


@lru_cache(maxsize=None)
def analysis(name: str):
    from woof.da.var.analysis import analyse

    d = _lane(name)
    replay = sv.ReplayCRTM(_dump(d))
    vb = sv.varbc_from_lane(d)
    lines = []
    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                fgat=[d / f"fg0{n}" for n in range(1, 8)], time_window=WINDOW, write=lines.append,
                radiances=sv.records(d), crtm=replay, radiance_qc=sv.qc_settings(d), varbc=vb, report_fit=False)
    return r, lines, vb


@pytest.mark.parametrize("name", list(LANES))
def test_minimisation_follows_wrfda(name):
    d = _lane(name)
    r, lines, _ = analysis(name)
    ours, theirs = _cg(lines), _cg((d / "wrfda.out").read_text(errors="replace").splitlines())
    assert ours and theirs
    print(f"{name}: J0 {ours[0][2]:.15e} vs {theirs[0][2]:.15e}; final {ours[-1][2]:.15e} vs {theirs[-1][2]:.15e}; "
          f"{len(ours)} vs {len(theirs)} lines")
    assert ours[0][2] == pytest.approx(theirs[0][2], rel=TOL["j0_rtol"])
    assert len(ours) == len(theirs)
    assert ours[-1][2] == pytest.approx(theirs[-1][2], rel=TOL["jf_rtol"])


@pytest.mark.parametrize("name", list(LANES))
def test_increments_against_wrfvar_output(name):
    import netCDF4

    from woof.da.var.analysis import increment_stats

    d = _lane(name)
    r, _, _ = analysis(name)

    def field(path, v):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc.variables[v][0]).T.astype(np.float64)

    rows = []
    for v in ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC"):
        first = field(d / "fg", v)
        s = increment_stats(r.wrf[v] - first, field(d / "wrfvar_output", v) - first)
        rows.append(f"{v:7s} max|d|/rms {s['max_over_rms']:.2e}  corr {s['corr']:.12f}")
        assert s["max_over_rms"] < TOL["inc_max_over_rms"], (v, s)
        assert s["corr"] >= TOL["inc_corr"], (v, s)
    print("\n".join([f"{name} (analysis - fg vs wrfvar_output - fg):"] + rows))


@pytest.mark.parametrize("name", VARBC_LANES)
def test_oracle_tier_is_the_reference_words(name):
    """FGAT radiances with VarBC on the ``oracle`` tier (the device's binary64: CUDA, or Metal's
    soft binary64, 4D.6.R-d) give the reference tier's words: every ``minimize_cg`` line, each
    analysis field and the VarBC coefficients."""
    from woof import backend
    from woof.da.var.analysis import analyse

    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the oracle tier runs on a CUDA or Metal device")
    d = _lane(name)
    r0, lines0, vb0 = analysis(name)
    vb = sv.varbc_from_lane(d)
    lines = []
    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                fgat=[d / f"fg0{n}" for n in range(1, 8)], time_window=WINDOW, write=lines.append,
                radiances=sv.records(d), crtm=sv.ReplayCRTM(_dump(d)), radiance_qc=sv.qc_settings(d), varbc=vb,
                report_fit=False, tier="oracle")
    assert [ln for ln in lines if _CG.match(ln)] == [ln for ln in lines0 if _CG.match(ln)]
    assert r.radiance["used"] == r0.radiance["used"]
    for v, a in r0.wrf.items():
        assert np.array_equal(_bytes(r.wrf[v]), _bytes(a)), v
    for c0, c in zip(vb0.instruments[sv.SENSOR].channels, vb.instruments[sv.SENSOR].channels):
        assert np.array_equal(c.param.view(np.uint64), c0.param.view(np.uint64)), c.channel


@pytest.mark.parametrize("name", VARBC_LANES)
def test_varbc_final_coefficients_are_wrfdas(name):
    from woof.da.var import varbc as vbc

    d = _lane(name)
    _, _, vb = analysis(name)
    want = vbc.read_varbc(d / "VARBC.out")
    inst = vb.instruments[sv.SENSOR]
    ref = want[vbc.VARBC_IDS[sv.SENSOR]]
    worst = 0.0
    for c in inst.channels:
        w = ref.channel(c.channel)
        assert np.array_equal(c.pred_use, w.pred_use), (c.channel, c.pred_use, w.pred_use)
        assert np.all(np.isfinite(c.param)), (c.channel, c.param)
        worst = max(worst, float(np.max(np.abs(c.param - w.param))))
    # the window's predictor statistics (one decimal in the file)
    assert np.all(np.abs(inst.pred_mean[:5] - ref.pred_mean[:5]) <= 0.05 + 1e-9)
    assert np.all(np.abs(inst.pred_std[:5] - ref.pred_std[:5]) <= 0.05 + 1e-9)
    print(f"VARBC.out: worst coefficient difference {worst:.2e} (the file has 3 decimals)")
    assert worst <= 5e-4 + 1e-9   # VARBC.out's f8.3 (da_varbc_update)


def _l1_backend() -> str:
    """The backend the L1 lane's child runs on, from ``WOOF_TEST_VAR4D_BACKEND``: ``cuda``, the
    ``host``, or ``mlx`` (a Metal Mac: the binary64 window runs in a host-backend child, as
    ``woof var --4dvar`` reruns itself there, plan 4D.6.M4 step 1 and 4D.6.R-d).  Skips otherwise."""
    backend = os.environ.get("WOOF_TEST_VAR4D_BACKEND")
    if backend not in ("cuda", "host", "mlx"):
        pytest.skip("the L1 lane's window runs on CUDA, the host or a Metal Mac's host child "
                    "(WOOF_TEST_VAR4D_BACKEND=cuda|host|mlx)")
    return "host" if backend == "mlx" else backend


@pytest.mark.parametrize("version", ["4.8.1", "4.7.1"])
def test_4dvar_l1_with_radiances_against_wrfda(tmp_path, version):
    """4D-Var with the scene's radiances on lane L1 (``run_4dvar.sh l1`` with ``SEVIRI``,
    ``WOOF_WRFDA481_4DVAR_RAD_DIR``, woof's window at ``wrf_481``), through tests/_var4d_l1.py: P3a's window as
    the TL/AD model, each slot's radiances through ``H'`` at its own slot (``M'`` then
    ``H'``) and the adjoint back.  WRFDA's ``H(x_b)`` and K-matrix are about WRFPLUS's
    trajectory and replayed, woof's trajectory is its own window's, so this is
    tolerance-level as the L1 gate is (tests/test_var_outer4d.py's ``L1_*``).  On a Metal Mac
    (``WOOF_TEST_VAR4D_BACKEND=mlx``) the lane runs in a host-backend child (:func:`_l1_backend`)."""
    import json
    import subprocess
    import sys

    key = f"WOOF_WRFDA{version.replace('.', '')}_4DVAR_RAD_DIR"
    d = os.environ.get(key)
    if not d:
        pytest.skip(f"{key} is not set")
    backend = _l1_backend()
    from test_var_outer4d import L1_INC_CORR, L1_J0_RTOL, L1_JF_RTOL, L1_ITER_SLACK, ROOT, STRICT

    d = Path(d)
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT), WOOF_VAR4D_GENERATION="wrf_" + version.replace(".", ""), **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path), "1"],
                          capture_output=True, text=True, env=env, timeout=6 * 3600)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    w, f = out["woof_cg"], out["wrfda_cg"]
    print(f"4D L1 + SEVIRI: J0 {w[0][2]:.10e} vs {f[0][2]:.10e}; final {w[-1][2]:.10e} vs {f[-1][2]:.10e}; "
          f"{len(w)} vs {len(f)} lines; radiances used {out['radiance_used']}; "
          f"increments {json.dumps({k: round(v['corr'], 6) for k, v in out['increments']['final'].items()})}")
    assert out["radiance_used"] and out["dot"]["rel"] < 1e-10
    assert w[0][2] == pytest.approx(f[0][2], rel=L1_J0_RTOL[version][0])
    assert w[-1][2] == pytest.approx(f[-1][2], rel=L1_JF_RTOL[version][0])
    assert abs(len(w) - len(f)) <= L1_ITER_SLACK
    for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
        fields = out["increments"]["final"][k]
        assert fields["corr"] > L1_INC_CORR, (k, fields)
        assert abs(fields["rms_ratio"] - 1.0) < 0.01, (k, fields)


#: VarBC after the L1 lane's loop against VARBC.out (4D.6.R-b): woof runs its own
#: trajectory (the L1 gate's), so the coefficients follow it, not WRFDA's words; the
#: measured values are in the plan (4D.6.R-b): worst 9.1e-4 (4.8.1) and 8.8e-4 (4.7.1),
#: the final ``J``'s 1e-3 carried into the coefficients plus VARBC.out's 3-decimal rounding.
L1_VARBC_ATOL = 2e-3


@pytest.mark.parametrize("version", ["4.8.1", "4.7.1"])
def test_4dvar_l1_radiances_with_jcdfi_against_wrfda(tmp_path, version):
    """4D-Var with the scene's radiances, VarBC and ``jcdfi_use`` (penalty 1000, the default
    filter) on lane L1: ``J0``, the final ``J`` and its ``Jc``, the iteration count and the
    increments to L1's tolerances, the window's dot products (with the DFI accumulation),
    and ``VARBC.out``: ``pred_use`` equal, ``param`` to :data:`L1_VARBC_ATOL`."""
    import json
    import subprocess
    import sys

    from woof.da.var import varbc as vbc

    key = f"WOOF_WRFDA{version.replace('.', '')}_4DVAR_RAD_JCDFI_DIR"
    d = os.environ.get(key)
    if not d:
        pytest.skip(f"{key} is not set")
    backend = _l1_backend()
    from test_var_outer4d import (L1_INC_CORR, L1_ITER_SLACK, L1_J0_RTOL, L1_JC_RTOL, L1_JF_RTOL, ROOT,
                                  STRICT)

    d = Path(d)
    assert re.search(r"jcdfi_use\s*=\s*\.true\.", (d / "namelist.input").read_text(), re.I), \
        f"{d} is not a jcdfi_use run"
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT),
               WOOF_VAR4D_GENERATION="wrf_" + version.replace(".", ""), WOOF_L1_JCDFI="use", **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path), "1"],
                          capture_output=True, text=True, env=env, timeout=6 * 3600)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    w, f = out["woof_cg"], out["wrfda_cg"]
    ref = vbc.read_varbc(d / "VARBC.out")[vbc.VARBC_IDS[sv.SENSOR]]
    worst = 0.0
    for ch, use, param in out["varbc"][sv.SENSOR]:
        wc = ref.channel(ch)
        assert use == wc.pred_use.tolist(), (ch, use, wc.pred_use)
        worst = max(worst, float(np.max(np.abs(np.asarray(param) - wc.param))))
    print(f"4D L1 + SEVIRI + jcdfi ({version}): J0 {w[0][2]:.10e} vs {f[0][2]:.10e} "
          f"({abs(w[0][2] / f[0][2] - 1):.1e}); final {w[-1][2]:.10e} vs {f[-1][2]:.10e} "
          f"({abs(w[-1][2] / f[-1][2] - 1):.1e}); {len(w)} vs {len(f)} lines; Jc {out['woof_jc']} vs "
          f"{out['wrfda_jc']}; radiances used {out['radiance_used']}; VARBC.out worst {worst:.2e}; increments "
          f"{json.dumps({k: round(v['corr'], 6) for k, v in out['increments']['final'].items()})}")
    assert out["radiance_used"] and out["dot"]["rel"] < 1e-10 and out["dot_jcdfi"]["rel"] < 1e-10
    assert w[0][2] == pytest.approx(f[0][2], rel=L1_J0_RTOL[version][0])
    assert w[-1][2] == pytest.approx(f[-1][2], rel=L1_JF_RTOL[version][0])
    assert abs(len(w) - len(f)) <= L1_ITER_SLACK
    assert len(out["woof_jc"]) == len(out["wrfda_jc"]) == 1
    assert out["woof_jc"][0] == pytest.approx(out["wrfda_jc"][0], rel=L1_JC_RTOL[0])
    for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
        fields = out["increments"]["final"][k]
        assert fields["corr"] > L1_INC_CORR, (k, fields)
        assert abs(fields["rms_ratio"] - 1.0) < 0.01, (k, fields)
    assert worst <= L1_VARBC_ATOL, worst


@pytest.mark.parametrize("version", ["4.8.1", "4.7.1"])
def test_4dvar_l1_radiances_two_outer_loops_against_wrfda(tmp_path, version):
    """4D-Var with the scene's radiances and VarBC over two outer loops (WRFDA's
    ``da_varbc_update`` after each, loop 1's preconditioning, each loop's ``H(x_b)``
    and K-matrix replayed from that loop's dump): per loop ``J0``, the final ``J`` and
    the iteration count to L1's tolerances, the increments after each loop
    (``wrfvar_output_01``, ``wrfvar_output``), and the coefficients after each loop
    (``VARBC.out_01``, ``VARBC.out``): ``pred_use`` equal, ``param`` to
    :data:`L1_VARBC_ATOL` (measured: 8.4e-4 and 6.4e-4 at 4.8.1, 9.3e-4 and 1.0e-3 at
    4.7.1)."""
    import json
    import subprocess
    import sys

    from woof.da.var import varbc as vbc

    key = f"WOOF_WRFDA{version.replace('.', '')}_4DVAR_RAD_X2_DIR"
    d = os.environ.get(key)
    if not d:
        pytest.skip(f"{key} is not set")
    backend = _l1_backend()
    from test_var_outer4d import L1_INC_CORR, L1_J0_RTOL, L1_JF_RTOL, L1_ITER_SLACK, ROOT, STRICT

    d = Path(d)
    for n in ("woof_iv_02.bin", "VARBC.out_01", "VARBC.out", "wrfvar_output_01"):
        assert (d / n).is_file(), f"{d}: no {n} (MAX_EXT_ITS=2 on a build that dumps every loop)"
    env = dict(os.environ, WOOF_BACKEND=backend, PYTHONPATH=str(ROOT),
               WOOF_VAR4D_GENERATION="wrf_" + version.replace(".", ""), **STRICT)
    done = subprocess.run([sys.executable, str(ROOT / "tests" / "_var4d_l1.py"), str(d), str(tmp_path), "2"],
                          capture_output=True, text=True, env=env, timeout=6 * 3600)
    assert done.returncode == 0, done.stderr[-4000:]
    out = json.loads([ln for ln in done.stdout.splitlines() if ln.startswith("RESULT ")][-1][7:])
    assert out["radiance_used"] and out["dot"]["rel"] < 1e-10
    rows = []
    for it in (1, 2):
        w = [r for r in out["woof_cg"] if r[0] == it]
        f = [r for r in out["wrfda_cg"] if r[0] == it]
        assert w and f, f"loop {it}: no minimize_cg lines"
        rows.append(f"loop {it}: J0 {w[0][2]:.10e} vs {f[0][2]:.10e} ({abs(w[0][2] / f[0][2] - 1):.1e}); final "
                    f"{w[-1][2]:.10e} vs {f[-1][2]:.10e} ({abs(w[-1][2] / f[-1][2] - 1):.1e}); {len(w)} vs {len(f)}")
    inc = {name: {k: round(v["corr"], 6) for k, v in fields.items() if "corr" in v}
           for name, fields in out["increments"].items()}
    ref = [vbc.read_varbc(d / n)[vbc.VARBC_IDS[sv.SENSOR]] for n in ("VARBC.out_01", "VARBC.out")]
    worst = []
    for it, (loop, r) in enumerate(zip(out["varbc_loops"], ref), start=1):
        dw = 0.0
        for ch, use, param in loop[sv.SENSOR]:
            wc = r.channel(ch)
            assert use == wc.pred_use.tolist(), (it, ch, use, wc.pred_use)
            dw = max(dw, float(np.max(np.abs(np.asarray(param) - wc.param))))
        worst.append(dw)
    print("\n".join(f"4D L1 + SEVIRI, two loops ({version}); {row}" for row in
                     [f"radiances used {out['radiance_used']}"] + rows +
                     [f"increments {json.dumps(inc)}", f"VARBC.out_01, VARBC.out: worst {worst}"]))
    assert len(out["varbc_loops"]) == 2
    for it in (1, 2):
        w = [r for r in out["woof_cg"] if r[0] == it]
        f = [r for r in out["wrfda_cg"] if r[0] == it]
        assert w[0][2] == pytest.approx(f[0][2], rel=L1_J0_RTOL[version][it - 1])
        assert w[-1][2] == pytest.approx(f[-1][2], rel=L1_JF_RTOL[version][it - 1])
        assert abs(len(w) - len(f)) <= L1_ITER_SLACK
    assert set(out["increments"]) >= {"final", "loop1"}
    for name, fields in out["increments"].items():
        for k in ("U", "V", "T", "QVAPOR", "MU", "PH"):
            assert fields[k]["corr"] > L1_INC_CORR, (name, k, fields[k])
            assert abs(fields[k]["rms_ratio"] - 1.0) < 0.01, (name, k, fields[k])
    assert max(worst) <= L1_VARBC_ATOL, worst


def _bytes(a) -> np.ndarray:
    """An array's bytes on the host (a device array is copied back)."""
    a = a.get() if hasattr(a, "get") and not isinstance(a, np.ndarray) else a
    return np.ascontiguousarray(a).view(np.uint8)
