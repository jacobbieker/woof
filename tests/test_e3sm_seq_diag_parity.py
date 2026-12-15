"""E3SM v3.2.0's coupler budget diagnostics (seq_diag_mct), word for word, and the X1 checks.

The reference is E3SM v3.2.0's own ``seq_diag_zero_mct``,
``seq_diag_accum_mct``, ``seq_diag_sum0_mct``, ``seq_diag_atm_mct``,
``seq_diag_ocn_mct``, ``seq_diag_ice_mct`` and ``seq_diag_print_mct`` (cut
verbatim out of ``driver-mct/main/seq_diag_mct.F90``) over the pinned MCT on
one task, built with gfortran -O0 -ffp-contract=off and driven by
``tools/e3sm_coupler_oracle/run_seq_diag.F90``. The outputs are committed
(tests/data/oracles/e3sm_seq_diag, PROVENANCE.md): the three tables after
every call and the log's text of every print. When ``GFORTRAN`` (or gfortran
on PATH), ``WOOF_E3SM_V320_SOURCE`` and ``WOOF_MCT_SOURCE`` are set, the
fixture itself is rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with E3SM only to a tolerance, or only under strict
   numerics: every word of budg_dataL, budg_dataG and budg_ns after every
   call, and every byte of every print, in fast and strict child processes.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: the X1 shape over a day, month and year
   boundary and the stop alarm at every print level; fractional sea ice in
   both hemispheres with latitudes 0, -0 and NaN, lfrin, the polar fields,
   max(0, x) over NaN, -0 and negatives, areas over four decades; zeroing by
   every mode, a print before any accumulation (NaN, Infinity); E3SM's stops.
4. A gate that cannot fail: mutated kernels (max, the ocean-and-ice area, the
   hemisphere test) and mutated bookkeeping (no latent rows, no sum0 in the
   print, the wrong land fraction) are caught.
5. The X1 checks drifting: a copy mapper's exchange is exact and a changed
   word is found; a conserving synthetic window passes at 1e-12 and a
   non-conserving one fails; the double-double sums are pinned word for word
   (the same on CUDA, Metal and the host).
6. The default changed: nothing in woof/ calls this.

QUIRKS (E3SM v3.2.0, seq_diag_mct.F90)
--------------------------------------
- ``do_*`` arguments are presence flags; each routine looks its bundles up on
  its first call only (sea ice's i2x on every call).
- ``lfrin`` must exist in fractions_a even when the land fraction used is
  ``lfrac``.
- No salt budget: ``Fioi_salt`` is looked up and never used.
- ``hlatfus``/``hiroff`` are set from the running snow/frozen-runoff sums.
- A print with nothing accumulated divides by a count of 0 (NaN, Infinity).
None is a physical error in the budgets themselves, so no corrected option.
"""
from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.coupled import seq_diag_e3sm as sde
from woof.verify import e3sm_seq_diag_oracle as so

ROOT = Path(__file__).resolve().parents[1]


def _case(name):
    return next(c for c in so.cases() if c["name"] == name)


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (so.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {case["name"]: so.input_digest(case) for case in so.cases()}


def test_fixture_covers_the_branches():
    outputs, aborts = so.load_fixture()
    assert set(aborts) == {c["name"] for c in so.cases() if c["aborts"]}
    assert set(outputs) == {c["name"] for c in so.cases() if not c["aborts"]}
    text = "".join(v.tobytes().decode() for o in outputs.values() for k, v in o.items() if k.startswith("print"))
    for label in ("ATM_to_CPL", "CPL_TO_ATM", "LND HEAT", "OCN WATER", "ICE_NH", "ICE_SH", "NET AREA",
                  "period =     inst", "period =    daily", "period =  monthly", "period =   annual",
                  "period = all_time", "NaN", "Infinity", "-0.00000000"):
        assert label in text, label
    x1 = outputs["x1_atm_ocean"]
    last = x1[f"call{len(_case('x1_atm_ocean')['calls']) - 1}"]
    # the long-term table kept every step's samples; the sea ice columns stayed zero
    assert last[2][sde.P_INF, sde.C_OCN_OR, sde.F_AREA] == 3.0
    assert not last[1][:, [sde.C_INH_IS, sde.C_INH_IR, sde.C_ISH_IS, sde.C_ISH_IR]].any()
    ice = outputs["ice_hemispheres_fractions"]["call4"][0]
    assert ice[sde.P_INST, sde.C_INH_IR, sde.F_AREA] > 0 and ice[sde.P_INST, sde.C_ISH_IR, sde.F_AREA] > 0
    assert ice[sde.P_INST, sde.C_OCN_OR, sde.F_HPOLAR] != 0


def test_the_default_path_does_not_call_the_diagnostics():
    # x1_budgets: the opt-in --ocean-mode mpas-ocean books (hex_atmosphere imports it only when the mode
    # runs; tests/test_hex_mpas_ocean_coupled.py checks no default-path import loads it)
    users = [p for p in (ROOT / "woof").rglob("*.py")
             if "seq_diag_e3sm" in p.read_text(encoding="utf-8")
             and p.name not in ("seq_diag_e3sm.py", "e3sm_seq_diag_oracle.py", "x1_budgets.py")]
    assert users == []


@requires_gpu
def test_gpu_matches_the_e3sm_oracle_word_for_word():
    report = so.measure()
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_e3sm_oracle_word_for_word"], numerics, exact)


@requires_gpu
@pytest.mark.parametrize("name, error", [("abort_x2o_without_bergh", sde.CouplingAbort),
                                         ("abort_ocn_without_a_bundle", sde.DiagAbort),
                                         ("abort_zero_unknown_mode", sde.DiagAbort)])
def test_the_port_stops_where_e3sm_stops(name, error):
    _, aborts = so.load_fixture()
    with pytest.raises(error) as stop:
        so.run_gpu(_case(name))
    assert str(stop.value) == aborts[name]


@requires_gpu
def test_what_is_not_ported_is_refused():
    c = _case("x1_atm_ocean")
    w, lists = c["words"], c["lists"]
    dom_o = dict(dom=w["dom_o"], dom_fields=so.DOM_COORDS + so.DOM_OTHER, frac=w["fractions_o"],
                 frac_fields=so.FO_FIELDS)
    dom_a = dict(dom=w["dom_a"], dom_fields=so.DOM_COORDS + so.DOM_OTHER, frac=w["fractions_a"],
                 frac_fields=so.FA_FIELDS)
    with pytest.raises(sde.NotPorted, match="isotopes"):
        sde.SeqDiag().ocn(**dom_o, xao=np.zeros((w["xao"].shape[0], 7)),
                          xao_fields=lists["xao"] + ("Faox_evap_16O",))
    d = sde.SeqDiag()
    d.atm(**dom_a, a2x=w["a2x"], a2x_fields=lists["a2x"])
    with pytest.raises(sde.NotPorted, match="never looked up"):
        d.atm(**dom_a, x2a=w["x2a"], x2a_fields=lists["x2a"])
    with pytest.raises(sde.NotPorted, match="flds_polar"):
        sde.SeqDiag().ocn(**dom_o, o2x=np.zeros((w["o2x"].shape[0], 7)),
                          o2x_fields=lists["o2x"] + ("Foxo_ismw",))
    with pytest.raises(sde.NotPorted, match="bgc"):
        sde.SeqDiag().print((2000, 1, 1, 0), inst=1, do_bgc_budg=True)


def _caught(case_name, case=None):
    outputs, _ = so.load_fixture()
    got, want = so.run_gpu(case or _case(case_name)), outputs[case_name]
    return any(got[k].tobytes() != want[k].tobytes() if k.startswith("print")
               else so.word_mismatches(got[k], want[k]) for k in want)


@requires_gpu
@pytest.mark.parametrize("original, mutated, case", [
    ("if (p[6] != 0) x1 = (x1 > 0.0) ? x1 : 0.0;",
     "if (p[6] != 0) x1 = (x1 > 0.0 || x1 != x1) ? x1 : 0.0;", "ice_hemispheres_fractions"),
    ("else if (p[1] == 2) ca = A(M(area, f[p[2]]), M(area, f[p[3]]));",
     "else if (p[1] == 2) ca = M(area, A(f[p[2]], f[p[3]]));", "ice_hemispheres_fractions"),
    ("const int north = dom[(size_t)i * ndom + klat] > 0.0;",
     "const int north = dom[(size_t)i * ndom + klat] >= 0.0;", "ice_hemispheres_fractions"),
    ("ns[(size_t)ip * fc + w] = A(ns[(size_t)ip * fc + w], 1.0);",
     "ns[(size_t)ip * fc + w] = A(ns[(size_t)ip * fc + w], (ip == 0) ? 1.0 : 1.0000000000000002);",
     "x1_atm_ocean"),
])
def test_a_mutated_kernel_is_caught(monkeypatch, original, mutated, case):
    real = sde.module_source
    assert real().count(original) == 1, original
    monkeypatch.setattr(sde, "module_source", lambda: real().replace(original, mutated))
    sde._module_on.cache_clear()
    try:
        assert _caught(case)
    finally:
        sde._module_on.cache_clear()


@requires_gpu
def test_mutated_bookkeeping_is_caught(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sde.SeqDiag, "_latent", lambda self, pairs: None)
        assert _caught("x1_atm_ocean")
    with monkeypatch.context() as m:
        m.setattr(sde.SeqDiag, "sum0", lambda self: None)
        assert _caught("x1_atm_ocean")
    # the land fraction from the wrong field (lfrac where the grids differ)
    c = copy.deepcopy(_case("ice_hemispheres_fractions"))
    c["spec"]["samegrid"] = True
    assert _caught("ice_hemispheres_fractions", c)
    # sea ice's i2x looked up once, like the others: the same here (no field moved), so not caught;
    # the zero by clock ignoring the hour is
    with monkeypatch.context() as m:
        real_zero = sde.SeqDiag.zero

        def zero_daily_always(self, *, clock=None, mode=None):
            real_zero(self, clock=clock, mode=mode)
            if clock is not None:
                for t in (self.budg_dataL, self.budg_dataG, self.budg_ns):
                    t[sde.P_DAY] = 0.0
        m.setattr(sde.SeqDiag, "zero", zero_daily_always)
        assert _caught("x1_atm_ocean")


# ------------------------------------------------------------------ the X1 checks

def _exchange_case(seed=11, n_atm=60, n_ocn=37):
    rng = np.random.default_rng(seed)
    atm_area = rng.random(n_atm) * 1.0e8 + 1.0e6
    cells = rng.permutation(n_atm)[:n_ocn].astype(np.int32)
    export = {name: (rng.random(n_atm) - 0.4) * (300.0 if not name.startswith(("Faxa_r", "Faxa_s", "Foxx_e"))
                                                  else 1.0e-4)
              for name in sde.EXCHANGE_FIELDS}
    x2o_fields = tuple(sde.EXCHANGE_FIELDS) + ("Foxx_rofl",)
    x2o = np.zeros((n_ocn, len(x2o_fields)))
    for k, name in enumerate(sde.EXCHANGE_FIELDS):
        x2o[:, k] = export[name][cells]
    return export, x2o, x2o_fields, atm_area, atm_area[cells].copy(), cells


@requires_gpu
def test_a_copy_mappers_exchange_is_exact_and_a_changed_word_is_found():
    export, x2o, fields, atm_area, ocn_area, cells = _exchange_case()
    rep = sde.check_exchange(export, x2o, fields, atm_area=atm_area, ocn_area=ocn_area, atm_cells=cells)
    assert rep.exact and set(rep.atm) == set(sde.EXCHANGE_FIELDS)
    assert all(v == 0.0 for v in rep.rel.values())
    x2o[5, fields.index("Foxx_lat")] = np.nextafter(x2o[5, fields.index("Foxx_lat")], np.inf)
    rep = sde.check_exchange(export, x2o, fields, atm_area=atm_area, ocn_area=ocn_area, atm_cells=cells)
    assert not rep.exact and rep.words_differ["Foxx_lat"] == 1
    assert sum(rep.words_differ.values()) == 1


def _exact_integral(q, area):
    return float(sum((Fraction(float(a)) * Fraction(float(x)) for a, x in zip(area, q)), Fraction(0)))


@requires_gpu
def test_the_integrals_are_double_double_and_pinned():
    rng = np.random.default_rng(12)
    n = 4000
    area = rng.random(n) * 1.0e9
    q = (rng.random(n) - 0.5) * 400.0
    q[::2] = -q[1::2] * (area[1::2] / area[::2])       # heavy cancellation
    got = sde.area_integral(q, area)
    exact = _exact_integral(q, area)
    # a double-double's sum: the result's rounding plus ~2^-100 of the terms' sizes
    assert abs(got - exact) <= abs(exact) * 2.0 ** -52 + float(np.sum(np.abs(area * q))) * 2.0 ** -98
    # the words, identical on CUDA, Metal and the host (one thread, fixed order)
    assert got.hex() == PINNED["area_integral"], got.hex()
    h0 = rng.random((50, 8)) * 20.0 + 1.0
    h1 = h0 * (1.0 + (rng.random((50, 8)) - 0.5) * 1e-6)
    t0 = rng.random((50, 8)) * 30.0
    t1 = t0 + (rng.random((50, 8)) - 0.5) * 1e-3
    lev = rng.integers(0, 9, 50)
    a = rng.random(50) * 1e10
    got_t = sde.column_change(h0, h1, lev, a, x0=t0, x1=t1)
    exact_t = float(sum((Fraction(float(a[i])) * sum((Fraction(float(t1[i, k])) * Fraction(float(h1[i, k]))
                                                       - Fraction(float(t0[i, k])) * Fraction(float(h0[i, k]))
                                                       for k in range(lev[i])), Fraction(0))
                         for i in range(50)), Fraction(0)))
    assert abs(got_t - exact_t) <= 4.0 * abs(exact_t) * 2.0 ** -52
    assert got_t.hex() == PINNED["column_change"], got_t.hex()


@requires_gpu
def test_x2o_window_imports_sum_the_fields_in_order():
    rng = np.random.default_rng(13)
    fields = ("Foxx_taux",) + sde.X2O_HEAT_FIELDS + ("Faxa_rain", "Faxa_snow", "Foxx_evap", "Foxx_rofl",
                                                     "Foxx_rofi", "Fioi_meltw")      # no PFioi_bergw
    x = (rng.random((9, len(fields))) - 0.3) * 100.0
    heat, water = sde.x2o_window_imports(x, fields, 1800.0)
    import cupy as cp
    heat, water = cp.asnumpy(heat).astype(np.float64), cp.asnumpy(water).astype(np.float64)
    col = {f: x[:, fields.index(f)] for f in fields}
    h = np.zeros(9)
    for f in sde.X2O_HEAT_FIELDS:
        h = h + col[f]
    fus = (np.zeros(9) + col["Faxa_snow"]) + col["Foxx_rofi"]
    w = np.zeros(9)
    for f in sde.X2O_WATER_FIELDS:
        if f in col:
            w = w + col[f]
    assert heat.tobytes() == ((h - fus * sde.SHR_CONST_LATICE) * 1800.0).tobytes()
    assert water.tobytes() == (w * 1800.0).tobytes()


def _window(seed=14, n=40, nv=6):
    """A synthetic window that conserves: the top layer changes and the
    imports are its exact changes, each rounded once (so the check's 1e-12
    measures the check, not the generator: see the notes on r8 rounding)."""
    rng = np.random.default_rng(seed)
    rho, cp_sw, dt = 1026.0, 3.996e3, 3600.0
    area = rng.random(n) * 1e9 + 1e7
    lev = rng.integers(1, nv + 1, n)
    h0 = rng.random((n, nv)) * 50.0 + 5.0
    t0 = rng.random((n, nv)) * 25.0 - 1.0
    s0 = rng.random((n, nv)) * 5.0 + 32.0
    h1, t1, s1 = h0.copy(), t0.copy(), s0.copy()
    h1[:, 0] = h0[:, 0] + (rng.random(n) - 0.6) * 1e-4 * dt / rho
    t1[:, 0] = t0[:, 0] + (rng.random(n) - 0.5) * 400.0 * dt / (rho * cp_sw * h0[:, 0])
    s1[:, 0] = s0[:, 0] * h0[:, 0] / h1[:, 0]
    F = Fraction
    rc = F(rho * cp_sw)
    heat = np.array([float(rc * (F(t1[i, 0]) * F(h1[i, 0]) - F(t0[i, 0]) * F(h0[i, 0]))) for i in range(n)])
    water = np.array([float(F(rho) * (F(h1[i, 0]) - F(h0[i, 0]))) for i in range(n)])
    return sde.OceanWindow(seconds=dt, area=area, max_level_cell=lev, thickness_start=h0, thickness_end=h1,
                           temperature_start=t0, temperature_end=t1, salinity_start=s0, salinity_end=s1,
                           imported_heat=heat, imported_water=water, rho_sw=rho, cp_sw=cp_sw)


@requires_gpu
def test_a_conserving_window_passes_and_a_leak_fails():
    rep = sde.check_ocean_window(_window())
    assert rep.ok, rep
    assert rep.heat_rel_error <= 1e-13 and rep.volume_rel_error <= 1e-13 and rep.salt_rel_error <= 1e-13
    assert rep.heat_rel_to_content <= rep.heat_rel_error and rep.volume_rel_to_content <= rep.volume_rel_error
    assert rep.heat_content > abs(rep.heat_change) > 0 and rep.volume > abs(rep.volume_change) > 0
    leaky = _window()
    leaky.imported_heat = leaky.imported_heat * (1.0 + 1e-9)
    assert not sde.check_ocean_window(leaky).ok
    wet = _window()
    wet.imported_water = wet.imported_water + 1e-9
    assert sde.check_ocean_window(wet).volume_rel_error > 1e-12
    salty = _window()
    salty.salinity_end = salty.salinity_end * (1.0 + 1e-10)
    assert sde.check_ocean_window(salty).salt_rel_error > 1e-12
    # the heat the ocean attaches to its water counts as imported
    extra = _window()
    extra.water_heat = np.full(40, 1.0e3)
    assert not sde.check_ocean_window(extra).ok


#: the X1 sums' words (float.hex), the same on every backend
PINNED = {
    "area_integral": "-0x1.1e03efb49afb4p-17",
    "column_change": "0x1.42f9f22733972p+28",
}


def _oracle_toolchain():
    return _oracle_toolchains.e3sm_v320("driver-mct", "main", "seq_diag_mct.F90")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the E3SM coupler oracle build needs gfortran (pixi -e mpas-oracle), "
                           "WOOF_E3SM_V320_SOURCE (an E3SM v3.2.0 tree with driver-mct) and "
                           "WOOF_MCT_SOURCE (MCT at 82b0071)")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, e3sm, mct = _oracle_toolchain()
    env = dict(os.environ, GFORTRAN=gfortran)
    tools = ROOT / "tools" / "e3sm_coupler_oracle"
    subprocess.run(["bash", str(tools / "build.sh"), str(e3sm), str(mct), str(tmp_path / "build")], check=True,
                   env=env, capture_output=True)
    subprocess.run([sys.executable, str(tools / "make_fixture.py"), str(tmp_path / "build"), "--oracle", "diag",
                    "--out", str(tmp_path / "out")], check=True, cwd=ROOT)
    with np.load(tmp_path / "out" / "oracle-r8.npz") as got, np.load(so.FIXTURE_DIR / "oracle-r8.npz") as want:
        assert sorted(got.files) == sorted(want.files)
        for k in want.files:
            assert got[k].tobytes() == want[k].tobytes(), k
    for name in ("aborts.json", "inputs.sha256"):
        assert (tmp_path / "out" / name).read_bytes() == (so.FIXTURE_DIR / name).read_bytes(), name
