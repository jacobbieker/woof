"""The multi_inc (MRI-4DVar) gate's woof side, run as a child process by
tests/test_var_outer4d.py (``test_multi_inc_against_wrfda``), on its ``_lane_backend``.

``python tests/_var4d_mi.py RUN WORK`` with ``RUN`` = ``tools/wrfda_oracle/run_multi_inc.sh
NAME``'s ``$W/run/NAME`` (its ``-prep``, ``-s1`` and ``-s2`` directories) runs the three
stages with P3a's binary64 window (:mod:`tests._var4d_l1_case`, lane L1) as the nonlinear
and the TL/AD model, and prints ``RESULT {json}``:

- ``stage1``: ``analyse(multi_inc=1)`` on the 88x58 grid (the window every 10 steps of
  360 s); woof's ``gts_omb`` files against WRFDA's stage 1, per type: the reports (the
  record lines) identical, the QC flags' agreement, the O-B differences.  Two models from
  one start, as the L1 gate.
- ``stage2``: ``analyse(multi_inc=2)`` on the thinned 30x20 grid (every 4 steps of 900 s,
  the low-resolution ``be.dat``), the innovations WRFDA's stage 1 wrote (so stage 2 is
  compared alone); woof's and WRFDA's ``minimize_cg`` lines and the low-resolution
  increment against WRFDA's ``wrfvar_output``.
- ``stage2_wrfplus_tl`` (``wrf_481``): stage 2 again with WRFPLUS 4.8.1's TL
  (:func:`tests._var4d_l1_case.wrfplus_tl_window`).
- ``stage3``: woof's low-resolution analysis through :func:`woof.da.var.multi_inc.bilin`
  (``missing="wrfda"``, as WRFDA's tool) against WRFDA's ``wrfvar_output_hires``: the
  high-resolution increments.
- ``timings``: each stage's wall time.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import woof  # noqa: F401  (installs the backend's cupy)
import cupy as cp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._var4d_l1 import SLOT, cg_lines, increment_agreement  # noqa: E402
from tests._var4d_l1_case import GENERATION, build_window, prepare_case, wrfplus_tl_window  # noqa: E402
from woof.da.var import fourd as f4  # noqa: E402
from woof.da.var import multi_inc as mi  # noqa: E402
from woof.da.var import window4d as w4  # noqa: E402
from woof.da.var.analysis import WRF_FIELDS, FirstGuess, _to_file_order, analyse, read_first_guess  # noqa: E402

NSLOTS, VAR4D_BIN = 7, 3600
WINDOW = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")


def _slots(base: FirstGuess, win, sps: int) -> list:
    states = {k: win._checkpoints[k] for k in range(0, win.nsteps, win.every)}
    states[win.nsteps] = win.forward(win._checkpoints[0])
    out = []
    for n in range(NSLOTS):
        fields = dict(base.fields)
        for k, w in SLOT.items():
            fields[k] = w4.from_window(cp.asnumpy(states[n * sps][w]))
        stamp = f"{base.times[:11]}{12 + n:02d}{base.times[13:]}"
        out.append(FirstGuess(path=base.path, fields=fields, attrs=dict(base.attrs), times=stamp))
    return out


def _window(lane: Path, work: Path, time_step: int):
    sps = VAR4D_BIN // time_step
    case = prepare_case(lane, work)
    c = build_window(case, NSLOTS * sps - sps, checkpoint_every=1)
    return c.window, sps


def _obs(lane: Path) -> list:
    return [lane / f"ob{n:02d}.ascii" for n in range(1, NSLOTS + 1)]


def compare_omb(ours: Path, wrfda: Path) -> dict:
    """Per file: identical report lines, the QC agreement and the O-B differences."""
    out = {}
    for f in sorted(wrfda.glob("gts_omb.*")):
        name = f.name.split(".", 2)[2]
        multi, cnames, fnames = mi.OMB_TYPES[name]
        g = ours / f.name
        if not g.exists():
            out[f.name] = {"missing": True}
            continue
        a, b = mi._records(f, name, multi), mi._records(g, name, multi)
        heads = [(r[0], r[1], r[2], r[3]) for r in a] == [(r[0], r[1], r[2], r[3]) for r in b]
        qc_same = qc_n = 0
        dinv, ref = [], []
        for ra, rb in zip(a, b):
            for la, lb in zip(ra[4], rb[4]):
                _, fa = mi._parse_fields(la, len(cnames), len(fnames))
                _, fb = mi._parse_fields(lb, len(cnames), len(fnames))
                for (ia, qa, _), (ib, qb, _) in zip(fa, fb):
                    qc_n += 1
                    qc_same += qa == qb
                    if qa >= 0 and qb >= 0 and abs(ia) < 8e5 and abs(ib) < 8e5:
                        dinv.append(ib - ia)
                        ref.append(ia)
        d, r = np.asarray(dinv), np.asarray(ref)
        out[f.name] = {"reports_same": heads, "n": len(a), "qc_agree": qc_same / max(qc_n, 1),
                       "inv_rms_diff": float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0,
                       "inv_rms": float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0}
    return out


def _write_lores(fg: Path, wrf: dict, out: Path) -> Path:
    """``fg`` with :data:`WRF_FIELDS` replaced by the analysis's, rounded to the file's type
    (what da_update_firstguess writes; netCDF4 here, no native bridge)."""
    import shutil

    import netCDF4

    shutil.copyfile(fg, out)
    with netCDF4.Dataset(out, "a") as nc:
        nc.set_auto_maskandscale(False)
        for k in WRF_FIELDS:
            v = nc.variables[k]
            v[0] = _to_file_order(np.asarray(wrf[k], dtype=np.float64)).astype(v.dtype)
    return out


def main(run: Path, work: Path) -> dict:
    prep, s1, s2 = (run.parent / f"{run.name}-{x}" for x in ("prep", "s1", "s2"))
    res, timings = {}, {}
    # stage 1: high resolution, innovations only
    t = time.perf_counter()
    win1, sps1 = _window(s1, work / "case1", 360)
    w4.WindowModel(win1, sps1, lbc="wrfda")   # runs the window (its checkpoints are the slots)
    fg1 = read_first_guess(s1 / "fg")
    slots1 = _slots(fg1, win1, sps1)
    r1 = analyse(None, _obs(s1), fg1, fgat=slots1, time_window=WINDOW, check_rh=0, multi_inc=1,
                 omb_dir=work / "omb", var4d=f4.Var4D(var4d_bin=VAR4D_BIN, time_step=360))
    timings["stage1_s"] = time.perf_counter() - t
    res["stage1"] = {"nobs": r1.nobs, "files": len(r1.omb), "omb": compare_omb(work / "omb", s1)}
    del win1, slots1
    cp.get_default_memory_pool().free_all_blocks()
    # stage 2: low resolution, WRFDA's stage-1 innovations
    t = time.perf_counter()
    win2, sps2 = _window(s2, work / "case2", 900)
    model = w4.WindowModel(win2, sps2, lbc="wrfda")
    fg2 = read_first_guess(s2 / "fg")
    slots2 = _slots(fg2, win2, sps2)
    lines = []
    r2 = analyse(s2 / "be.dat", _obs(s2), fg2, fgat=slots2, time_window=WINDOW, ntmax=50, eps=0.01, check_rh=0,
                 multi_inc=2, omb_dir=s1,
                 var4d=f4.Var4D(model=model, var4d_bin=VAR4D_BIN, time_step=900), write=lines.append)
    timings["stage2_s"] = time.perf_counter() - t
    timings["stage2_minimise_s"] = r2.timings.get("minimise_s")
    log = (s2 / "wrfda.out").read_text(errors="replace").splitlines()
    keep = ("U", "V", "T", "QVAPOR", "MU", "PH", "PSFC", "P")
    final = {k: r2.wrf[k] for k in keep if k in r2.wrf}
    res["stage2"] = {"woof_cg": cg_lines(lines), "wrfda_cg": cg_lines(log), "nobs": r2.nobs,
                     "increment": increment_agreement(fg2, final, s2 / "wrfvar_output")}
    if GENERATION == "wrf_481":
        # WRFPLUS 4.8.1's TL/AD keep 4.7.1's lateral MU relaxation about its 4.8.1 forward: the same
        # stage with that TL (woof's own is the derivative of the 4.8.1 step)
        model = w4.WindowModel(wrfplus_tl_window(work / "case2", win2), sps2, lbc="wrfda")
        lines = []
        rp = analyse(s2 / "be.dat", _obs(s2), fg2, fgat=slots2, time_window=WINDOW, ntmax=50, eps=0.01, check_rh=0,
                     multi_inc=2, omb_dir=s1, var4d=f4.Var4D(model=model, var4d_bin=VAR4D_BIN, time_step=900),
                     write=lines.append)
        res["stage2_wrfplus_tl"] = {"woof_cg": cg_lines(lines), "increment": increment_agreement(
            fg2, {k: rp.wrf[k] for k in keep if k in rp.wrf}, s2 / "wrfvar_output")}
    print("PARTIAL " + json.dumps(res), flush=True)
    # stage 3: woof's analysis onto the high-resolution grid
    t = time.perf_counter()
    an = _write_lores(s2 / "fg", r2.wrf, work / "wrfvar_output_lores")
    hires = mi.bilin(prep / "fg_lores", an, prep / "fg_hires", work / "wrfvar_output_hires", 3, missing="wrfda")
    timings["stage3_s"] = time.perf_counter() - t
    fgh = read_first_guess(prep / "fg_hires")
    got = read_first_guess(hires).fields
    res["stage3"] = {"increment": increment_agreement(fgh, got, prep / "wrfvar_output_hires")}
    res["timings"] = timings
    return res


if __name__ == "__main__":
    out = main(Path(sys.argv[1]), Path(sys.argv[2]))
    out["generation"] = GENERATION
    print("RESULT " + json.dumps(out))
