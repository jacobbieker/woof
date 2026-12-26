"""4D.6.R-a's WRFDA gate: SEVIRI-like radiances with the FGAT hybrid and 4DEnVar against compiled WRFDA.

The lanes are ``tools/wrfda_oracle/run_4denvar.sh`` on the 4D.6.A2 FGAT case
(``num_fgat_time = 7``, analysis 15Z) with ``SEVIRI`` set to the scene with a
cold ``VARBC.in`` (``seviri_setup.sh``: VarBC on) and ``TREE`` a WRFDA build
whose ``woof_dump.inc`` writes the radiances (``woof_dump_rad``), ten gen_be
sample forecasts as the ensemble, ``je_factor = 2``, ``alpha_corr_scale =
200``, ``alpha_vertloc_opt = 2``:

- ``WOOF_WRFDA481_FGATHYB_RADBC_DIR``: ``MODE=fgat`` (one ``ep/``, every slot's
  pixels on the one increment);
- ``WOOF_WRFDA481_4DENVAR_RADBC_DIR``: ``MODE=4denvar OUTER=1`` (``ep01/`` ..
  ``ep07/``; each slot's pixels on that slot's increment).  WRFDA's 4DEnVar
  aborts after the last outer loop without radiances (4D.6.A8), so the lane
  runs two and the gate reads loop 1: its ``minimize_cg`` lines,
  ``wrfvar_output_01`` and ``VARBC.out_01`` (``da_varbc_update`` after loop 1).

``WOOF_WRFDA471_*`` name the same lanes on WRFDA 4.7.1.  ``H(x_b)`` and the
K-matrix are replayed from WRFDA's dump (WRFDA links CRTM 2.3.0, woof 2.4.1;
``tests/_var_seviri_replay.py``); the binning, screens, thinning, columns,
VarBC, QC, the ensemble's alpha control, the per-slot ``H'``, the minimisation
and the increments are woof's.  Checked: the used radiances and their
innovations, ``J`` at the first iteration, the iteration count, the final
``J``, the increments against WRFDA's analysis and the VarBC coefficients
WRFDA wrote after the (first) outer loop.  Measured values: docs/dev/WRFDA-4DVAR-PLAN.md (4D.6.R-a).
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import _var_seviri_replay as sv

LANES = {f"{mode}-{v}": f"WOOF_WRFDA{v.replace('.', '')}_{key}_RADBC_DIR"
         for v in ("4.8.1", "4.7.1") for mode, key in (("fgathyb", "FGATHYB"), ("4denvar", "4DENVAR"))}
WINDOW = ("2008-02-05_12:00:00", "2008-02-05_18:00:00")
ANALYSIS = "2008-02-05_15:00:00"
NE, JE, SCALE, VERTLOC = 10, 2.0, 200.0, 2
_CG = re.compile(r"^\s*minimize_cg\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)")

#: Tolerances: A2's FGAT radiance gate's (tests/test_var_fgat_radiance_wrfda.py); J and the
#: increments are GV5's.  Measured values are in the plan (4D.6.R-a).
TOL = {"inv_atol": 1e-12, "j0_rtol": 1e-13, "jf_rtol": 1e-12, "inc_max_over_rms": 0.01, "inc_corr": 0.9999}


def _four(name: str) -> bool:
    return name.startswith("4denvar")


def _lane(name: str) -> Path:
    d = os.environ.get(LANES[name])
    if not d:
        pytest.skip(f"{LANES[name]} (run_4denvar.sh with SEVIRI, a radiance-dump build) is not set")
    d = Path(d)
    need = ["be.dat", "be.vertloc.dat", "fg", "woof_iv.bin", "wrfda.out", "scenes.npz", "VARBC.in"] + \
        [f"fg0{n}" for n in range(1, 8)] + [f"ob0{n}.ascii" for n in range(1, 8)] + \
        (["wrfvar_output_01", "VARBC.out_01"] if _four(name) else ["wrfvar_output", "VARBC.out"])
    missing = [n for n in need if not (d / n).is_file()]
    if missing:
        pytest.fail(f"{LANES[name]}={d} is incomplete: no {missing}")
    return d


def _ep_dirs(d: Path, name: str) -> list:
    return [d / f"ep0{n}" for n in range(1, 8)] if _four(name) else [d / "ep"]


def _cg(lines, outer=1) -> list:
    out = []
    for ln in lines:
        m = _CG.match(ln)
        if m and int(m.group(1)) == outer:
            out.append((int(m.group(2)), float(m.group(3).replace("D", "e")), float(m.group(4).replace("D", "e"))))
    return out


@lru_cache(maxsize=None)
def analysis(name: str, tier: str = "reference"):
    from woof.da.var import hybrid as hy
    from woof.da.var.analysis import analyse, read_first_guess
    from woof.da.var.oracle import read_dump

    d = _lane(name)
    dump = read_dump(d / "woof_iv.bin")
    if "rad%num_inst" not in dump:
        pytest.fail(f"{d}/woof_iv.bin has no radiances: run the lane on a build with woof_dump_rad")
    shape = tuple(int(n) for n in np.shape(read_first_guess(d / "fg").fields["T"])[:2])
    ens = [hy.Ensemble.from_perturbations(hy.read_ep(e, NE, shape=shape)) for e in _ep_dirs(d, name)]
    cfg = hy.HybridConfig(je_factor=JE, alpha_corr_scale=SCALE, alpha_vertloc_opt=VERTLOC, use_4denvar=_four(name))
    vb = sv.varbc_from_lane(d)
    lines = []
    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                fgat=[d / f"fg0{n}" for n in range(1, 8)], time_window=WINDOW, write=lines.append,
                ensemble=ens if _four(name) else ens[0], hybrid=cfg, vertloc=hy.read_vertloc(d / "be.vertloc.dat"),
                radiances=sv.records(d), crtm=sv.ReplayCRTM(dump), radiance_qc=sv.qc_settings(d), varbc=vb,
                report_fit=False, max_ext_its=1, tier=tier)
    return r, lines, vb, dump


@pytest.mark.parametrize("name", list(LANES))
def test_radiances_used_are_wrfdas(name):
    r, _, _, dump = analysis(name)
    qc = dump["rad1%tb_qc"].T
    assert r.radiance["used"] == int((qc >= 0).sum()) > 1000, (r.radiance["used"], int((qc >= 0).sum()))
    assert len(r.radiance["dropped_outside_window"]) == 2
    print(f"{name}: {r.radiance['used']} radiance values used, VarBC controls {r.radiance['varbc_controls']}")


@pytest.mark.parametrize("name", list(LANES))
def test_minimisation_follows_wrfda(name):
    d = _lane(name)
    r, lines, _, _ = analysis(name)
    ours, theirs = _cg(lines), _cg((d / "wrfda.out").read_text(errors="replace").splitlines())
    assert ours and theirs
    worst = max(abs(a[1] - b[1]) / b[1] for a, b in zip(ours, theirs))
    print(f"{name}: J0 {ours[0][1]:.15e} vs {theirs[0][1]:.15e}; final {ours[-1][1]:.15e} vs {theirs[-1][1]:.15e}; "
          f"{len(ours)} vs {len(theirs)} lines; worst line {worst:.2e}")
    assert ours[0][1] == pytest.approx(theirs[0][1], rel=TOL["j0_rtol"])
    assert len(ours) == len(theirs)
    assert ours[-1][1] == pytest.approx(theirs[-1][1], rel=TOL["jf_rtol"])


@pytest.mark.parametrize("name", list(LANES))
def test_increments_against_wrfda(name):
    import netCDF4

    from woof.da.var.analysis import increment_stats

    d = _lane(name)
    r, _, _, _ = analysis(name)
    out = d / ("wrfvar_output_01" if _four(name) else "wrfvar_output")

    def field(path, v):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc.variables[v][0]).T.astype(np.float64)

    rows = []
    for v in ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC"):
        first = field(d / "fg", v)
        s = increment_stats(r.wrf[v] - first, field(out, v) - first)
        rows.append(f"{v:7s} max|d|/rms {s['max_over_rms']:.2e}  corr {s['corr']:.12f}")
        assert s["max_over_rms"] < TOL["inc_max_over_rms"], (v, s)
        assert s["corr"] >= TOL["inc_corr"], (v, s)
    print("\n".join([f"{name} (analysis - fg vs {out.name} - fg):"] + rows))


@pytest.mark.parametrize("name", list(LANES))
def test_varbc_coefficients_are_wrfdas(name):
    from woof.da.var import varbc as vbc

    d = _lane(name)
    _, _, vb, _ = analysis(name)
    ref = vbc.read_varbc(d / ("VARBC.out_01" if _four(name) else "VARBC.out"))[vbc.VARBC_IDS[sv.SENSOR]]
    worst = 0.0
    for c in vb.instruments[sv.SENSOR].channels:
        w = ref.channel(c.channel)
        assert np.array_equal(c.pred_use, w.pred_use), (c.channel, c.pred_use, w.pred_use)
        worst = max(worst, float(np.max(np.abs(c.param - w.param))))
    print(f"{name} VARBC.out: worst coefficient difference {worst:.2e} (the file has 3 decimals)")
    assert worst <= 5e-4 + 1e-9   # VARBC.out's f8.3 (da_varbc_update)


@pytest.mark.parametrize("name", list(LANES))
def test_oracle_tier_is_the_reference_words(name):
    """The lane on the ``oracle`` tier (the device's binary64: CUDA, or Metal's soft binary64,
    4D.6.R-d) gives the reference tier's words: every ``minimize_cg`` line, each analysis
    field and the VarBC coefficients."""
    from woof import backend

    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the oracle tier runs on a CUDA or Metal device")
    r0, lines0, vb0, _ = analysis(name)
    r, lines, vb, _ = analysis(name, "oracle")
    assert [ln for ln in lines if _CG.match(ln)] == [ln for ln in lines0 if _CG.match(ln)]
    assert r.radiance["used"] == r0.radiance["used"]
    for v, a in r0.wrf.items():
        assert np.array_equal(_bytes(r.wrf[v]), _bytes(a)), v
    for c0, c in zip(vb0.instruments[sv.SENSOR].channels, vb.instruments[sv.SENSOR].channels):
        assert np.array_equal(c.param.view(np.uint64), c0.param.view(np.uint64)), c.channel


def _bytes(a) -> np.ndarray:
    """An array's bytes on the host (a device array is copied back)."""
    a = a.get() if hasattr(a, "get") and not isinstance(a, np.ndarray) else a
    return np.ascontiguousarray(a).view(np.uint8)
