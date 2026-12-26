"""4DEnVar and the FGAT hybrid against WRFDA 4.8.1 (plan section 4D.6.A8).

Inputs: the run directories of ``tools/wrfda_oracle/run_4denvar.sh`` on
``run_fgat.sh``'s case (num_fgat_time = 7, 2008-02-05 12-18Z, analysis at
15Z; NE = 10 gen_be sample forecasts per slot, ``je_factor = 2``,
``alpha_corr_scale = 200`` km, ``alpha_vertloc_opt = 2``):

- ``WOOF_WRFDA_4DENVAR_DIR``: ``OUTER=1 run_4denvar.sh`` with WRFDA 4.8.1
  (``use_4denvar = .true.``, ``ep01/`` .. ``ep07/``).  WRFDA 4.8.1 aborts in
  ``da_deallocate_y`` after the minimisation, before writing
  ``wrfvar_output``; ``OUTER=1`` has it write the first outer loop's analysis
  to ``wrfvar_output_01`` first, and the gate reads outer loop 1.
- ``WOOF_WRFDA_FGATHYB_DIR``: ``MODE=fgat run_4denvar.sh`` (one ``ep/``,
  slot 4's members, on every slot; ``use_4denvar = .false.``).
- ``WOOF_WRFDA_4DENVAR_DUMP_DIR`` (optional): the 4DEnVar case run by the
  4.7.1 dump build, whose ``woof_final.bin`` holds WRFDA's ``xhat`` and so
  the alpha control variable.  WRFDA 4.8.1's ``var/da`` is 4.7.1's, and the
  two runs' minimiser logs are the same words (pinned below).

Inputs are checked against ``tests/data/wrfda471/manifest.json``
(``envar4d``, ``fgat_hybrid``).  Asserted, with the hybrid O6 gate's
tolerances (``test_var_hybrid_o6``): ``J_0`` and ``|g|_0`` to 1e-12, the
first ten iterations' ``J`` and ``|g|`` to 1e-8, the final ``J`` to 1e-6, the
same iteration count; the analysis increments (``analysis - fg``) against
WRFDA's to O7's ``max|d|/rms < 0.01`` and correlation >= 0.9999; and the
alpha fields against WRFDA's ``xhat``.

Device tiers (CUDA, Metal): the oracle tier's 4DEnVar is the reference
tier's words (every logged ``J`` and ``|g|``, ``cvt``); the production tier
(binary32) meets the hybrid O6 gate's production tolerances against
WRFDA 4.8.1 (final ``J`` to 1e-6, the same iteration count) and the
increments' O7 tolerances above.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

MANIFEST = Path(__file__).parent / "data" / "wrfda471" / "manifest.json"
FIELDS = ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC")


def _d(s: str) -> float:
    return float(s.replace("D", "E"))


def _man(key: str) -> dict:
    return json.loads(MANIFEST.read_text())[key]


def _sha(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def _ep_dirs(d: Path, key: str) -> list[Path]:
    return [d / "ep"] if key == "fgat_hybrid" else [d / f"ep0{n}" for n in range(1, 8)]


@lru_cache(maxsize=None)
def _dir(key: str, env: str) -> Path:
    man = _man(key)
    d = os.environ.get(env)
    if not d or not all((Path(d) / n).is_file() for n in list(man["files_sha256"]) + [man["output"], "wrfda.out"]):
        pytest.skip(f"{env} (tools/wrfda_oracle/run_4denvar.sh's run directory) is not set")
    d = Path(d)
    for name, want in man["files_sha256"].items():
        got = hashlib.sha256((d / name).read_bytes()).hexdigest()
        assert got == want, f"{d / name} has sha256 {got[:12]}..., not the manifest's {want[:12]}...: another run"
    eps = _ep_dirs(d, key)
    assert _sha(sorted(f for e in eps for f in e.iterdir())) == man["ep_sha256"], "ep files differ from the manifest's"
    return d


def _log(d: Path) -> list[list[str]]:
    """The first outer loop's ``minimize_cg`` lines of ``wrfda.out``."""
    rows = [s.split() for s in (d / "wrfda.out").read_text().splitlines() if s.lstrip().startswith("minimize_cg")]
    return [r for r in rows if r[1] == "1"]


def _inputs(key: str, env: str):
    from woof.da.var import hybrid as hy

    d = _dir(key, env)
    man = _man(key)
    nl = man["namelist"]
    with_slots = key == "envar4d"
    from woof.da.var.analysis import read_first_guess

    fg = read_first_guess(d / "fg")
    shape = tuple(int(n) for n in np.shape(fg.fields["T"])[:2])
    ens = [hy.Ensemble.from_perturbations(hy.read_ep(e, nl["ensdim_alpha"], shape=shape)) for e in _ep_dirs(d, key)]
    cfg = hy.HybridConfig(je_factor=nl["je_factor"], alpha_corr_scale=nl["alpha_corr_scale"],
                          alpha_vertloc_opt=nl["alpha_vertloc_opt"], use_4denvar=with_slots)
    return d, (ens if with_slots else ens[0]), cfg, hy.read_vertloc(d / "be.vertloc.dat")


@lru_cache(maxsize=None)
def _analysis(key: str, env: str, tier: str = "reference"):
    from woof.da.var.analysis import analyse

    d, ens, cfg, vertloc = _inputs(key, env)
    w = _man("fgat")["window"]
    lines = []
    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                fgat=[d / f"fg0{n}" for n in range(1, 8)], time_window=(w["time_window_min"], w["time_window_max"]),
                ensemble=ens, hybrid=cfg, vertloc=vertloc, write=lines.append, tier=tier)
    return d, r


def _check_log(key: str, env: str):
    d, r = _analysis(key, env)
    man = _man(key)
    rows = [s.split() for s in man["log"]]
    assert [r_[:5] for r_ in _log(d)] == [r_[:5] for r_ in rows], f"{d}/wrfda.out is not the pinned run's log"
    cg = r.cg[0]
    for k, tol in ((0, 1e-12),) + tuple((k, 1e-8) for k in range(1, 11)):
        jw, gw = _d(rows[k][3]), _d(rows[k][4])
        assert abs(cg.j[k] - jw) <= tol * jw, (k, cg.j[k], jw)
        assert abs(cg.g[k] - gw) <= tol * gw, (k, cg.g[k], gw)
    jf = _d(rows[-1][3])
    assert abs(cg.j_final - jf) <= 1e-6 * jf, (cg.j_final, jf)
    assert cg.iterations == man["iterations"]
    worst = max(max(abs(cg.j[k] - _d(w[3])) / _d(w[3]), abs(cg.g[k] - _d(w[4])) / _d(w[4]))
                for k, w in enumerate(rows) if k < len(cg.j))
    print(f"{key}: {cg.iterations} iterations, J_0 {cg.j[0]:.15e}, final J {cg.j_final:.15e}; "
          f"worst minimize_cg line {worst:.2e}")
    return worst


def _check_increments(key: str, env: str, tier: str = "reference"):
    import netCDF4

    from woof.da.var.analysis import increment_stats

    d, r = _analysis(key, env, tier)

    def field(path, name):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc.variables[name][0]).T.astype(np.float64)

    rows = []
    for name in FIELDS:
        first = field(d / "fg", name)
        s = increment_stats(r.wrf[name] - first, field(d / _man(key)["output"], name) - first)
        rows.append(f"{name:7s} rms {s['rms']:.4e}  max|d|/rms {s['max_over_rms']:.2e}  corr {s['corr']:.12f}")
        assert s["max_over_rms"] < 0.01, (name, s)
        assert s["corr"] >= 0.9999, (name, s)
    print("\n".join([f"{key} {tier} (analysis - fg vs WRFDA's - fg):"] + rows))


ENVAR = ("envar4d", "WOOF_WRFDA_4DENVAR_DIR")
FGATHYB = ("fgat_hybrid", "WOOF_WRFDA_FGATHYB_DIR")


def test_4denvar_minimisation_follows_wrfda_481():
    assert _check_log(*ENVAR) <= 1e-12  # measured 1.9e-13


def test_4denvar_increments_against_wrfda_481():
    _check_increments(*ENVAR)


def test_4denvar_alpha_against_wrfdas_xhat():
    from woof.da.var.oracle import read_dump

    man = _man("envar4d")
    p = os.environ.get("WOOF_WRFDA_4DENVAR_DUMP_DIR")
    if not p or not (Path(p) / "woof_final.bin").is_file():
        pytest.skip("WOOF_WRFDA_4DENVAR_DUMP_DIR (the 4.7.1 dump build's 4DEnVar run) is not set")
    p = Path(p)
    # the dump run aborts in da_deallocate_y with its output buffered: its log may lack the last lines
    dump = [r_[:5] for r_ in _log(p)]
    assert len(dump) >= 10 and dump == [s.split()[:5] for s in man["log"]][:len(dump)], \
        "the 4.7.1 dump run's minimiser log is not 4.8.1's"
    _, r = _analysis(*ENVAR)
    o = np.asarray(read_dump(p / "woof_final.bin")["xhat"], dtype=np.float64)
    x = np.asarray(r.cvt, dtype=np.float64)
    assert x.shape == o.shape
    nb = x.size - man["alpha_size"]
    rel_all = float(np.max(np.abs(x - o))) / float(np.max(np.abs(o)))
    rel_alpha = float(np.max(np.abs(x[nb:] - o[nb:]))) / float(np.max(np.abs(o[nb:])))
    print(f"4DEnVar xhat: max |ours - WRFDA| / max |WRFDA| = {rel_all:.2e}; alpha section ({man['alpha_size']}) "
          f"{rel_alpha:.2e}")
    assert rel_alpha <= man["alpha_rtol"] and rel_all <= man["alpha_rtol"]


def test_fgat_hybrid_minimisation_follows_wrfda_481():
    assert _check_log(*FGATHYB) <= 1e-12  # measured 2.2e-14


def test_fgat_hybrid_increments_against_wrfda_481():
    _check_increments(*FGATHYB)


@requires_gpu
def test_4denvar_oracle_tier_is_the_reference_word_for_word():
    _, ref = _analysis(*ENVAR)
    _, dev = _analysis(*ENVAR, "oracle")
    a, b = ref.cg[0], dev.cg[0]
    assert (list(a.j), list(a.g), a.iterations) == (list(b.j), list(b.g), b.iterations)
    assert np.array_equal(ref.cvt, dev.cvt)
    print(f"4DEnVar oracle tier: {b.iterations} iterations, J and |g| and cvt the reference's words")


@requires_gpu
def test_4denvar_production_tier_against_wrfda_481():
    d, r = _analysis(*ENVAR, "production")
    rows = [s.split() for s in _man("envar4d")["log"]]
    cg = r.cg[0]
    jf = _d(rows[-1][3])
    print(f"4DEnVar production tier: {cg.iterations} iterations, final J {cg.j_final:.9e} vs WRFDA {jf:.9e} "
          f"({abs(cg.j_final - jf) / jf:.1e})")
    assert abs(cg.j_final - jf) <= 1e-6 * jf
    assert cg.iterations == _man("envar4d")["iterations"]
    _check_increments(*ENVAR, "production")


# ------------------------------------------------------------ 4DEnVar with lightning (M2)
#
# ``WOOF_WRFDA_4DENVAR_LIGHTNING_DIR``: the 4DEnVar run above (``WOOF_WRFDA_4DENVAR_DIR``'s directory)
# rerun by ``tools/wrfda_oracle/run_lightning.sh`` with ``tests/_var_lightning_case.py``'s ``slots``
# files (reports in slots 1, 4 and 7) on WRFDA 4.8.1 patched by ``apply_lightning_patch.sh``.  WRFDA's
# 4DEnVar ``vtoy`` takes every type's slot ``nobwin`` reports, lightning included
# (``da_transform_vtoy.inc`` 205-209).  The run aborts as the 4DEnVar run does; loop 1 is gated.


def _lightning_dir() -> Path:
    d = os.environ.get("WOOF_WRFDA_4DENVAR_LIGHTNING_DIR")
    if not d or not (Path(d) / "wrfda.out").is_file():
        pytest.skip("WOOF_WRFDA_4DENVAR_LIGHTNING_DIR (run_lightning.sh on the 4DEnVar run) is not set")
    return Path(d)


@lru_cache(maxsize=None)
def _lightning_analysis(tier: str = "reference"):
    with pytest.MonkeyPatch.context() as m:   # WRFDA's words: its Magnus factor on kelvin
        m.setenv("GPUWM_WRF_EXACT", "1")
        return _lightning_analysis_exact(tier)


def _lightning_analysis_exact(tier):
    from woof.da.var.analysis import analyse

    d = _lightning_dir()
    _, ens, cfg, vertloc = _inputs(*ENVAR)
    w = _man("fgat")["window"]
    lines = []
    r = analyse(d / "be.dat", [d / f"ob0{n}.ascii" for n in range(1, 8)], d / "fg",
                fgat=[d / f"fg0{n}" for n in range(1, 8)], time_window=(w["time_window_min"], w["time_window_max"]),
                ensemble=ens, hybrid=cfg, vertloc=vertloc, write=lines.append, tier=tier,
                lightning=[d / f"ob0{n}.lightning" for n in range(1, 8)])
    return d, r


def test_4denvar_lightning_files_are_the_synthetic_case(tmp_path):
    import _var_lightning_case as case

    d = _lightning_dir()
    case.write_fgat(d / "fg", tmp_path, "slots")
    for n in range(1, 8):
        assert (tmp_path / f"ob0{n}.lightning").read_bytes() == (d / f"ob0{n}.lightning").read_bytes(), n


def _check_lightning_log(r, d, early_rtol=1e-8):
    rows = _log(d)
    cg = r.cg[0]
    for k, tol in ((0, 1e-12),) + tuple((k, early_rtol) for k in range(1, 11)):
        jw, gw = _d(rows[k][3]), _d(rows[k][4])
        assert abs(cg.j[k] - jw) <= tol * jw, (k, cg.j[k], jw)
        assert abs(cg.g[k] - gw) <= tol * gw, (k, cg.g[k], gw)
    jf = _d(rows[-1][3])
    assert abs(cg.j_final - jf) <= 1e-6 * jf, (cg.j_final, jf)
    assert cg.iterations == int(rows[-1][2])
    worst = max(max(abs(cg.j[k] - _d(w[3])) / _d(w[3]), abs(cg.g[k] - _d(w[4])) / _d(w[4]))
                for k, w in enumerate(rows) if k < len(cg.j))
    return worst


def test_4denvar_lightning_minimisation_follows_wrfda_481():
    d, r = _lightning_analysis()
    worst = _check_lightning_log(r, d)
    print(f"4DEnVar + lightning: {r.cg[0].iterations} iterations, J_0 {r.cg[0].j[0]:.15e}, final J "
          f"{r.cg[0].j_final:.15e}; worst minimize_cg line {worst:.2e}; lightning {r.lightning}")
    assert worst <= 1e-12


def test_4denvar_lightning_increments_against_wrfda_481():
    import netCDF4

    from woof.da.var.analysis import increment_stats

    d, r = _lightning_analysis()

    def field(path, name):
        with netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            return np.asarray(nc.variables[name][0]).T.astype(np.float64)

    rows = []
    for name in FIELDS:
        first = field(d / "fg", name)
        s = increment_stats(r.wrf[name] - first, field(d / "wrfvar_output_01", name) - first)
        rows.append(f"{name:7s} max|d|/rms {s['max_over_rms']:.2e}  corr {s['corr']:.12f}")
        assert s["max_over_rms"] < 0.01, (name, s)
        assert s["corr"] >= 0.9999, (name, s)
    print("\n".join(["4DEnVar + lightning (analysis - fg vs WRFDA's - fg):"] + rows))


@requires_gpu
def test_4denvar_lightning_oracle_tier_is_the_reference_word_for_word():
    _, ref = _lightning_analysis()
    _, dev = _lightning_analysis("oracle")
    a, b = ref.cg[0], dev.cg[0]
    assert (list(a.j), list(a.g), a.iterations) == (list(b.j), list(b.g), b.iterations)
    assert np.array_equal(ref.cvt, dev.cvt)


@requires_gpu
def test_4denvar_lightning_production_tier_against_wrfda_481():
    d, r = _lightning_analysis("production")
    rows = _log(d)
    jf = _d(rows[-1][3])
    print(f"4DEnVar + lightning, production: {r.cg[0].iterations} iterations, final J {r.cg[0].j_final:.9e} "
          f"vs {jf:.9e} ({abs(r.cg[0].j_final - jf) / jf:.1e})")
    assert abs(r.cg[0].j_final - jf) <= 1e-6 * jf and r.cg[0].iterations == int(rows[-1][2])
