"""E3SM v3.2.0's atmosphere-ocean flux (seq_flux_atmocn_mct), word for word:
the E3SMv1 scheme (0), COARE (1), UA (2) and the diurnal cycle
(flux_diurnal, over 0 and 1).

The reference is E3SM v3.2.0's own ``seq_flux_init_mct`` and
``seq_flux_atmocn_mct`` (cut verbatim out of
``driver-mct/main/seq_flux_mct.F90``) over ``shr_flux_mod`` (compiled
verbatim) and the pinned MCT on one task, built with gfortran -O0
-ffp-contract=off and driven by ``tools/e3sm_coupler_oracle/run_flux_atmocn.F90``.
The outputs are committed (tests/data/oracles/e3sm_flux_atmocn,
PROVENANCE.md). When ``GFORTRAN`` (or gfortran on PATH),
``WOOF_E3SM_V320_SOURCE`` and ``WOOF_MCT_SOURCE`` are set, the fixture
itself is rebuilt and compared.

``psimhu`` calls glibc's binary64 ``atan`` (LGPL): the port is word-exact
with the opt-in transcription (``WOOF_GLIBC239_LIBM64=1``, the ``glibc239``
fixture here); without it corrected mode takes the correctly rounded atan
(within 1 ulp per call; measured here) and exact mode is refused by name.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with E3SM only to a tolerance, or only under strict
   numerics: the word-exact gate also runs in fast and strict child
   processes, over every xao field.
2. A case generator whose bytes drift. The input digests are pinned.
3. A fixture that misses a branch: the explicit and implicit stress,
   gustiness, the cold-air outbreak, a convergence tolerance, one
   iteration, the minimum wind, dead models, the mask and emask on both
   sides of their bounds, calm, stable, unstable and neutral points, and
   every stop (E3SM's and MCT's).
4. Exact mode giving another operand than the compiled Fortran's MAX or
   MIN, or the other modes' words moving with it: the cases ``TIE_CASES`` grade
   the first, the earlier cases in both modes the second.
5. The default path running LGPL code: without the opt-in exact mode
   refuses by name, the mask's source holds no flux kernel and corrected
   mode's holds no glibc text; corrected mode's words are pinned.
6. A gate that cannot fail: mutated kernels, constants and switches must
   mismatch or change the outcome.
7. The default changed: nothing in woof/ calls this.

QUIRKS (E3SM v3.2.0, seq_flux_mct.F90 / shr_flux_mod.F90)
---------------------------------------------------------
- emask compares the density with the default-real literal ``1.0e-12``:
  float32(1e-12) widened (kept; the case's point 51 sits between that and
  a double 1e-12).
- With dead models seq_flux_atmocn_mct sets the module's mask to 1 but
  passes emask as it was: points the flux grid's mask dropped are written
  with shr_const_spval (kept).
- A ``flux_convergence`` of 1 or more stops the coupler: the iteration's
  first test, |(u* - 2u*)/u*| = 1, is not above it, so no point iterates
  and shr_flux_atmOcn stops with "No iterations performed" (kept; the
  diurnal cycle's at its line 1930 likewise, and where u* is NaN).
- COARE with the explicit stress passes wsresp(n) and tau_est(n) of
  unallocated (absent) arrays to cor30a: undefined, it segfaults in the
  oracle (refused). UA with the implicit stress, and the diurnal cycle's
  scheme 0 with it, multiply by vscl, set only for a cold-air point
  (refused).
- Which operand gfortran 16 -O0's MAX/MIN give on a NaN depends on the
  call (x86 maxsd/minsd give their source operand). In the E3SMv1 scheme
  MAX(seq_flux_atmocn_minwind, vmag) gives vmag, MIN(abs(hol), 10.0) gives
  10.0 and MAX(1.0 + ..., 1.e-3) gives 1.e-3; the port takes those in exact
  mode alone (``FluxOptions.physics_mode``) and keeps its earlier order
  otherwise. Every other call of the scheme agrees in both modes.
- In the other schemes, gfortran 16 -O0's MIN/MAX give the second argument on a tie or NaN, and
  the non-constant one where an argument is a constant (measured; COARE's
  zoq = MIN(1.15e-4, NaN) is NaN, so a density of 1e-12 gives NaN u* and
  the diurnal cycle stops). The ``tie_`` cases' few NaN words are the
  quiet NaN put in, carried through, except in ``tie_nan_sst``: there the
  arithmetic makes a NaN, whose sign is the hardware's (x86 0xfff8..., CUDA
  0x7ff8...), so that case alone is compared with every NaN as one word.
- The diurnal cycle leaves the outputs at emask-dropped points as its
  module arrays hold them: 0 on the first call (the fixture), then what the
  last call wrote into xao (kept).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.coupled import flux_atmocn_e3sm as fxe
from woof.verify import e3sm_flux_atmocn_oracle as fx

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def glibc239(monkeypatch):
    """The opt-in glibc 2.39 binary64 atan transcription (LGPL, source checkout only)."""
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    fxe._module_on.cache_clear()
    yield
    fxe._module_on.cache_clear()


def _case(name):
    return next(c for c in fx.cases() if c["name"] == name)


def _col(case, field):
    return case["xao_fields"].index(field)


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (fx.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {case["name"]: fx.input_digest(case) for case in fx.cases()}


def test_fixture_covers_the_branches():
    outputs, aborts = fx.load_fixture()
    cases = {c["name"]: c for c in fx.cases()}
    assert set(outputs) | set(aborts) == set(cases)
    assert set(aborts) == {n for n, c in cases.items() if c["aborts"]}
    run = [c["spec"] for c in cases.values() if not c["aborts"]]
    for key in ("dead", "implicit", "gust", "coldair", "diurnal"):
        assert {s[key] for s in run} == {True, False}, key
    assert {s["scheme"] for s in run} == {0, 1, 2}
    assert {s["scheme"] for s in run if s["diurnal"]} == {0, 1}
    cycles = [s["cycle"] for s in run if s["diurnal"]]
    assert {c[2] for c in cycles} == {0, 1} and {c[3] for c in cycles} == {0, 1}
    assert {s["maxit"] for s in run} >= {-1, 1, 3, 10} and {s["tol"] > 0 for s in run} == {True, False}
    d = outputs["explicit_default"]["xao"]
    c = cases["explicit_default"]
    sen = _col(c, "Faox_sen")
    # the mask: the domain's below 0.5, no ocean or ice (+0 + -0 too) leave xao as it was
    for k in (3, 17, 22, 5, 30, 31):
        assert d[k].tobytes() == c["xao"][k].tobytes(), k
    # kept: a domain mask of exactly 0.5 and a tiny fraction
    for k in (21, 32):
        assert d[k, sen] != c["xao"][k, sen] and d[k, sen] != fxe.SHR_CONST_SPVAL, k
    # emask: a density of 0 and an ocean below 1 K get spval; float32(1e-12) < 51's density, 1 K kept
    for k in (50, 52):
        assert d[k, sen] == fxe.SHR_CONST_SPVAL, k
    for k in (51, 53):
        assert d[k, sen] != fxe.SHR_CONST_SPVAL, k
    assert fx.DENS_LIMIT < fx.DENS_BETWEEN < 1.0e-12
    # dead models: every point written, the diurnal fields 0, the dropped ones spval
    dead, cd = outputs["dead_models"]["xao"], cases["dead_models"]
    assert (dead[:, _col(cd, "So_warm_diurn")] == 0).all()
    assert dead[3, _col(cd, "Faox_sen")] == fxe.SHR_CONST_SPVAL
    # the stops: E3SM's (each) and MCT's
    assert {line for line in aborts.values() if "FATAL" not in line} == {
        "No iterations performed ERROR in shr_flux_mod.F90 at line 476",
        "(seq_flux_atmocn_mct) ERROR nloc sizes do not match",
        "(shr_flux_atmOcn)  subroutine shr_flux_atmOcn requires ocn_surface_flux_scheme = 0 or 1",
        "(seq_flux_atmocn_mct) ERROR cannot use flux_diurnal with UA flux scheme",
        "No iterations performed ERROR in shr_flux_mod.F90 at line 1930",
        "(shr_flux_atmOcn_diurnal)  shr_flux_atmOcn_diurnal requires ocn_surface_flux_scheme = 0 or 1"}
    assert sum("FATAL" in line for line in aborts.values()) == 3


def test_the_constants_are_e3sms():
    assert fxe.folded_al2() == 1.6094379124341003
    # log(1e5), 2 atan(1), sqrt(3), 4 atan(1)/sqrt(3), 1.574**(1/3), 0.465**(-1/3), pexp, swpen, ocnsal
    assert fxe.folded() == (11.512925464970229, 1.5707963267948966, 1.7320508075688772, 1.8137993642342178,
                            1.1632370937226377, 1.2907704538434486, 1.0910804693473324, 0.3099710685060588,
                            0.0347)
    assert fxe.SHR_CONST_STEBOL == 5.670374419e-8
    assert fxe.FluxOptions().max_iteration() == 2
    assert fxe.FluxOptions(atm_flux_method="implicit_stress").max_iteration() == 30


def test_the_default_path_does_not_call_the_flux():
    users = [p for p in (ROOT / "woof").rglob("*.py")
             if "flux_atmocn_e3sm" in p.read_text(encoding="utf-8")
             and p.name not in ("flux_atmocn_e3sm.py", "e3sm_flux_atmocn_oracle.py")
             and p.relative_to(ROOT).as_posix() not in ("woof/hex/coupled/interval_e3sm.py",
                                                    "woof/verify/e3sm_coupler_interval_oracle.py",
                                                    # the opt-in --ocean-mode mpas-ocean (X1): flux path B
                                                    # builds the interval with the flux's options, never calls it
                                                    "woof/hex/coupled/hex_atmosphere.py")]
    assert users == []
    siblings = sorted(p.stem for p in (ROOT / "woof" / "hex" / "coupled").glob("*.py")
                      if p.stem not in ("__init__", "flux_atmocn_e3sm"))
    code = ("import sys, importlib, woof, woof.hex, woof.hex.coupled\n"
            f"for m in {siblings!r}: importlib.import_module('woof.hex.coupled.' + m)\n"
            "assert 'woof.hex.coupled.flux_atmocn_e3sm' not in sys.modules, 'loaded'\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_without_the_opt_in_no_lgpl_code_is_compiled(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    src = fxe.module_source()
    assert "g239_atan(" not in src.split("#ifdef WOOF_GLIBC239_TRIG64")[0]
    assert "#define WOOF_GLIBC239_TRIG64" not in src
    assert fxe.trig_route(fxe.FluxOptions()) == "cr"
    cr = fxe.module_source("cr")
    assert "#define WOOF_TRIG64_CR 1" in cr and "return wcr_atan(x);" in cr
    assert "SINCOSTAB" not in cr and "branred" not in cr


@requires_gpu
def test_exact_mode_refuses_without_the_opt_in(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    fxe._module_on.cache_clear()
    with pytest.raises(fxe.FluxRefusal, match="exact mode.*atan.*WOOF_GLIBC239_LIBM64=1"):
        fx.run_gpu(_case("explicit_default"), physics_mode="exact")
    with pytest.raises(ValueError, match="physics_mode"):
        fxe.FluxOptions(physics_mode="strict").check()


#: corrected mode without the opt-in (woof's correctly rounded atan): per case, xao words that differ from
#: E3SM's glibc words and the largest ulp distance. Measured on the Mac host and Metal, 2026-12-21: the
#: fixture's atan arguments land where glibc's atan is correctly rounded (it is not on ~0.02 % of
#: arguments in [-50, 50], always by 1 ulp), except in the diurnal COARE cold start: 6 words, at most
#: 4 ulp (measured on the Mac host).
CORRECTED_ULPS = {name: (0, 0.0) for name in (
    "explicit_default", "implicit_stress", "gustiness", "coldair_outbreak", "implicit_gust_coldair",
    "converges_early", "dead_models", "dead_implicit_gust", "high_minwind", "one_iteration", "coare_implicit",
    "coare_implicit_coldair_gust", "coare_dead_implicit", "ua_explicit", "ua_coldair_gust", "ua_dead",
    "diurnal_cold_start", "diurnal_restart", "diurnal_restart_coldair", "diurnal_daily",
    "diurnal_not_prognostic", "diurnal_converges", "diurnal_one_iteration", "diurnal_dead",
    "diurnal_coare_implicit", "diurnal_coare_cold_start")}
CORRECTED_ULPS["diurnal_coare_cold_start"] = (6, 4.0)


@requires_gpu
def test_corrected_mode_takes_the_correctly_rounded_atan(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    fxe._module_on.cache_clear()
    try:
        assert fx.measure_ulps("correct") == CORRECTED_ULPS
    finally:
        fxe._module_on.cache_clear()


@requires_gpu
def test_the_mask_needs_no_opt_in(monkeypatch):
    import cupy as cp
    case = _case("explicit_default")
    kw = dict(dom=cp.asarray(case["dom"]), dom_fields=case["dom_fields"], fractions=cp.asarray(case["fractions"]),
              fractions_fields=fx.FR_FIELDS)
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    fxe._module_on.cache_clear()
    try:
        mask = cp.asnumpy(fxe.flux_mask(**kw))
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
        fxe._module_on.cache_clear()
        assert (mask == cp.asnumpy(fxe.flux_mask(**kw))).all()
    finally:
        fxe._module_on.cache_clear()
    assert mask[[3, 17, 22, 5, 30, 31]].tolist() == [0] * 6 and mask[[21, 32]].tolist() == [1, 1]


def test_the_options_are_typed():
    for name in ("dead_comps", "flux_diurnal", "coldair_outbreak_mod", "atm_gustiness", "read_restart",
                 "ocn_prognostic"):
        with pytest.raises(TypeError, match=f"{name} must be a bool"):
            fxe.FluxOptions(**{name: 1}).check()
    with pytest.raises(TypeError, match="integer"):
        fxe.FluxOptions(flux_max_iteration=2.0).check()
    # E3SM's defaults (seq_infodata_mod.F90; drv's namelist_definition_drv.xml)
    assert fxe.FluxOptions().flux_convergence == 0.0 and fxe.FluxOptions().flux_max_iteration == -1


@requires_gpu
@pytest.mark.usefixtures("glibc239")
def test_gpu_matches_the_e3sm_oracle_word_for_word():
    ran = {c["name"] for c in fx.cases() if not c["aborts"]}
    for mode, names in (("exact", ran), ("correct", ran - set(fx.TIE_CASES))):
        report = fx.measure(mode)
        assert set(report) == names, mode
        bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
        assert not any(bad.values()), (mode, bad)


@requires_gpu
@pytest.mark.usefixtures("glibc239")
@pytest.mark.parametrize("name", fx.TIE_CASES)
def test_outside_exact_mode_the_earlier_order_is_kept(name):
    """A NaN minimum wind is kept (no point iterates), a NaN wind is replaced
    by the minimum wind (the call runs on), and a NaN humidity or height
    leaves no friction velocity: none of them E3SM's."""
    case = _case(name)
    if case["aborts"]:
        assert not isinstance(_outcome(case, "correct"), str)
    elif "minwind" in name:
        with pytest.raises(fxe.FluxAbort, match="No iterations performed"):
            fx.run_gpu(case, "correct")
    else:
        ustar = _col(case, "So_ustar")
        got = fx.run_gpu(case, "correct")["xao"]
        assert np.isnan(got[10, ustar])
        if name == "tie_nan_height":  # the first height MAX's order alone moves this one
            assert np.isnan(got[10, _col(case, "So_duu10n")])
        assert np.isfinite(fx.load_fixture()[0][name]["xao"][10, ustar])


def test_the_physics_mode_is_checked():
    assert fxe.FluxOptions().physics_mode == "correct"
    with pytest.raises(ValueError, match="physics_mode"):
        fxe.FluxOptions(physics_mode="strict").check()


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_e3sm_oracle_word_for_word"], numerics, exact,
              env={"WOOF_GLIBC239_LIBM64": "1"})


_QUOTED = re.compile(r'"([^"]+)"')


def _same_stop(port: str, oracle: str) -> bool:
    """E3SM's line as it is; MCT's: the same missing attribute."""
    if "FATAL" in oracle:
        return "FATAL--attribute not found" in port and _QUOTED.findall(port) == _QUOTED.findall(oracle)
    return port == oracle


@requires_gpu
def test_the_port_stops_where_e3sm_does(glibc239):
    import cupy as cp
    _, aborts = fx.load_fixture()
    for case in fx.cases():
        if not case["aborts"]:
            continue
        for mode in ("exact",) if case["name"] in fx.TIE_CASES else ("exact", "correct"):
            with pytest.raises((fxe.FluxAbort, fxe.CouplingAbort)) as stopped:
                fx.run_gpu(case, mode)
            assert _same_stop(str(stopped.value), aborts[case["name"]]), (case["name"], mode, str(stopped.value))
    # a stop leaves xao and the mask as they were
    case = _case("abort_no_iteration")
    dev = {k: cp.asarray(case[k]) for k in ("dom", "fractions", "a2x", "o2x", "xao")}
    mask = fxe.flux_mask(dom=dev["dom"], dom_fields=case["dom_fields"], fractions=dev["fractions"],
                         fractions_fields=fx.FR_FIELDS)
    before = mask.copy()
    with pytest.raises(fxe.FluxAbort):
        fxe.seq_flux_atmocn(a2x=dev["a2x"], a2x_fields=case["a2x_fields"], o2x=dev["o2x"],
                            o2x_fields=case["o2x_fields"], xao=dev["xao"], xao_fields=case["xao_fields"], mask=mask,
                            options=fx.options_for(case))
    assert cp.asnumpy(dev["xao"]).tobytes() == case["xao"].tobytes()
    assert (mask == before).all()


def _with(case, **spec):
    return dict(case, spec=dict(case["spec"], **spec))


@requires_gpu
@pytest.mark.parametrize("change, match", [
    (dict(scheme=1), "absent optional"),
    (dict(scheme=1, diurnal=True), "absent optional"),
    (dict(scheme=2, implicit=True), "shr_flux_atmOcn_UA.*vscl"),
    (dict(diurnal=True, implicit=True), "shr_flux_atmOcn_diurnal.*vscl"),
])
def test_what_is_not_ported_is_refused(glibc239, change, match):
    with pytest.raises(fxe.FluxRefusal, match=match):
        fx.run_gpu(_with(_case("explicit_default"), **change))


@requires_gpu
def test_the_diurnal_cycle_needs_its_clock(glibc239):
    import cupy as cp
    case = _case("diurnal_restart")
    dev = {k: cp.asarray(case[k]) for k in ("dom", "fractions", "a2x", "o2x", "xao")}
    mask = fxe.flux_mask(dom=dev["dom"], dom_fields=case["dom_fields"], fractions=dev["fractions"],
                         fractions_fields=fx.FR_FIELDS)
    kw = dict(a2x=dev["a2x"], a2x_fields=case["a2x_fields"], o2x=dev["o2x"], o2x_fields=case["o2x_fields"],
              xao=dev["xao"], xao_fields=case["xao_fields"], mask=mask, options=fx.options_for(case))
    cycle = fx.cycle_for(case, dev["dom"])
    with pytest.raises(ValueError, match="lons"):
        fxe.seq_flux_atmocn(**kw, **dict(cycle, lons=None))
    with pytest.raises(TypeError, match="tod and dt"):
        fxe.seq_flux_atmocn(**kw, **dict(cycle, tod=1.5))
    with pytest.raises(TypeError, match="first_call"):
        fxe.seq_flux_atmocn(**kw, **dict(cycle, first_call=1))
    assert cp.asnumpy(dev["xao"]).tobytes() == case["xao"].tobytes()


@requires_gpu
def test_a_later_call_keeps_the_dropped_points_outputs(glibc239):
    """After the first call E3SM's module arrays at emask-dropped points hold
    what it last wrote into xao: the port reads them back."""
    import cupy as cp
    case = dict(_case("diurnal_restart"))
    sen, duu, u10 = (_col(case, f) for f in ("Faox_sen", "So_duu10n", "So_u10"))
    case["xao"] = case["xao"].copy()
    case["xao"][[50, 52], duu] = 4.0
    first = fx.run_gpu(case)["xao"]
    dev = {k: cp.asarray(case[k]) for k in ("dom", "fractions", "a2x", "o2x", "xao")}
    mask = fxe.flux_mask(dom=dev["dom"], dom_fields=case["dom_fields"], fractions=dev["fractions"],
                         fractions_fields=fx.FR_FIELDS)
    fxe.seq_flux_atmocn(a2x=dev["a2x"], a2x_fields=case["a2x_fields"], o2x=dev["o2x"],
                        o2x_fields=case["o2x_fields"], xao=dev["xao"], xao_fields=case["xao_fields"], mask=mask,
                        options=fx.options_for(case), **dict(fx.cycle_for(case, dev["dom"]), first_call=False))
    later = cp.asnumpy(dev["xao"])
    for k in (50, 52):   # dropped by emask, kept by the mask
        assert first[k, sen] == 0.0 and later[k, sen] == case["xao"][k, sen], k
        assert later[k, u10] == 2.0, k
    live = [k for k in range(case["spec"]["n"]) if k not in (50, 52)]
    assert later[live].tobytes() == first[live].tobytes()


@requires_gpu
def test_waves_isotopes_and_bad_arrays_are_refused(glibc239, monkeypatch):
    import cupy as cp
    case = _case("explicit_default")
    real = fx.options_for
    monkeypatch.setattr(fx, "options_for", lambda c, *m: fxe.FluxOptions(**{**real(c, *m).__dict__,
                                                                              "wav_atm_coup": "twoway"}))
    with pytest.raises(fxe.FluxRefusal, match="wave"):
        fx.run_gpu(case)
    monkeypatch.setattr(fx, "options_for", real)
    iso = dict(case, xao_fields=case["xao_fields"] + ("Faox_evap_HDO",),
               xao=np.column_stack([case["xao"], np.zeros(case["spec"]["n"])]))
    with pytest.raises(fxe.FluxRefusal, match="isotopes"):
        fx.run_gpu(iso)
    a2x = cp.asarray(case["a2x"])
    mask = cp.ones(case["spec"]["n"], dtype=np.int32)
    kw = dict(a2x=a2x, a2x_fields=case["a2x_fields"], o2x=cp.asarray(case["o2x"]), o2x_fields=case["o2x_fields"],
              xao=cp.asarray(case["xao"]), xao_fields=case["xao_fields"], mask=mask, options=fxe.FluxOptions())
    with pytest.raises(TypeError, match="cupy"):
        fxe.seq_flux_atmocn(**dict(kw, xao=case["xao"]))
    with pytest.raises(ValueError, match="C-contiguous"):
        fxe.seq_flux_atmocn(**dict(kw, a2x=cp.asfortranarray(a2x)))
    with pytest.raises(ValueError, match="share memory"):
        fxe.seq_flux_atmocn(**dict(kw, xao=a2x, xao_fields=case["a2x_fields"]))
    with pytest.raises(ValueError, match="int32"):
        fxe.seq_flux_atmocn(**dict(kw, mask=mask.astype(np.int64)))
    with pytest.raises(ValueError, match="atm_flux_method"):
        fxe.seq_flux_atmocn(**dict(kw, options=fxe.FluxOptions(atm_flux_method="implicit")))
    monkeypatch.setattr(fxe, "_device_of", lambda a: 99)
    with pytest.raises(ValueError, match="device 99"):
        fx.run_gpu(case)


def _outcome(case, mode="correct"):
    try:
        return fx.run_gpu(case, mode)
    except (fxe.FluxAbort, fxe.CouplingAbort) as stop:
        return str(stop)


def _caught(case_name):
    outputs, aborts = fx.load_fixture()
    got = _outcome(_case(case_name), "exact" if case_name in fx.TIE_CASES else "correct")
    if case_name in aborts:
        return not isinstance(got, str)
    if isinstance(got, str):
        return True
    return fx.word_mismatches(got["xao"], outputs[case_name]["xao"]) > 0


@requires_gpu
@pytest.mark.parametrize("original, mutated, case", [
    # emask's density limit a double
    ("rbot < (r8)1.0e-12f", "rbot < 1.0e-12", "explicit_default"),
    # emask's temperature inclusive
    ("ts < 1.0) emask = 0", "ts <= 1.0) emask = 0", "explicit_default"),
    # the domain's mask inclusive, the fractions' strict
    ("dom[(size_t)i * ndom + kmask] < 0.5", "dom[(size_t)i * ndom + kmask] <= 0.5", "explicit_default"),
    ("fr[(size_t)i * nfr + ki]) <= 0.0", "fr[(size_t)i * nfr + ki]) < 0.0", "explicit_default"),
    # psimhu's pi/2 exact
    ("M(2.0, g239::g239_atan(xd))), 1.571)", "M(2.0, g239::g239_atan(xd))), 1.5707963267948966)",
     "explicit_default"),
    # |z/L| clamped at 20
    ("min_first(ahol, 10.0)", "min_first(ahol, 20.0)", "explicit_default"),
    # one iteration more
    ("&& iter < c.max_iter)", "&& iter <= c.max_iter)", "converges_early"),
    # the stress's damping
    ("? 0.6 : 0.95", "? 0.95 : 0.95", "implicit_stress"),
    # the gust not added
    ("sqrt(A(M(v, v), M(ugust, ugust)))", "v", "gustiness"),
    # the cold-air scaling
    ("#define ALPHA 1.4", "#define ALPHA 1.5", "coldair_outbreak"),
    # the dead models' diurnal fields kept
    ("x[kdiurnal[k]] = 0.0;", ";", "dead_models"),
    # the dead models' mask not set
    ("        mask[i] = 1;\n", "", "dead_models"),
    # u10withgusts from u10
    ("x[kx[X_U10G]] = sqrt(w[W_DUU10N]);", "x[kx[X_U10G]] = w[W_U10RES];", "gustiness"),
    # the minimum wind not applied
    (": max_first(minwind, v);", ": v;", "high_minwind"),
    # exact mode's order of MAX(minwind, vmag), MIN(abs(hol), 10.0) and both MAX(..., 1.e-3) undone
    ("max_first(v, minwind) :", "max_first(minwind, v) :", "tie_nan_minwind"),
    ("max_first(v, minwind) :", "max_first(minwind, v) :", "tie_nan_minwind_implicit_gust"),
    ("max_first(v, minwind) :", "max_first(minwind, v) :", "abort_tie_nan_wind"),
    ("min_first(10.0, ahol) :", "min_first(ahol, 10.0) :", "tie_nan_humidity"),
    ("max_first(1.e-3, den) :", "max_first(den, 1.e-3) :", "tie_nan_height"),
    ("max_first(1.e-3, den10) :", "max_first(den10, 1.e-3) :", "tie_nan_height"),
    # gfortran's MIN keeping its first argument on a NaN (COARE's zoq): the NaN u* runs on
    ("return __longlong_as_double(a < b ? __double_as_longlong(a) : __double_as_longlong(b));",
     "return __longlong_as_double(b < a ? __double_as_longlong(b) : __double_as_longlong(a));",
     "abort_diurnal_coare_nan"),
    # COARE's gustiness parameter, Charnock's high-wind slope
    ("const r8 Beta = 1.2, von = 0.4", "const r8 Beta = 1.25, von = 0.4", "coare_implicit"),
    ("M(D(S(ut, 10.0), 8.0), 0.0069999999999999993)", "M(D(S(ut, 10.0), 8.0), 0.007)", "coare_implicit"),
    # UA's unstable cut-off
    ("#define ZETAM (-1.574)", "#define ZETAM (-1.5)", "ua_explicit"),
    # the diurnal cycle: the cool skin's default-real literal, the midnight reset, the cold start, the
    # ocean's salinity without a prognostic ocean, the daily averages
    ("M(D((r8)6.6e-5f, dcool)", "M(D(6.6e-5, dcool)", "diurnal_restart"),
    ("        st[D_REGIME] = 1.0;\n", "", "diurnal_daily"),
    ("        st[D_WARM] = 0.0;\n        st[D_SALT] = 0.0;\n", "", "diurnal_restart"),
    ("st[D_TSKIN_DAY] = p.ts; st[D_TSKIN_NIGHT] = p.ts;", ";", "diurnal_cold_start"),
    ("{ swpen = f.swpen; ocnsal = f.ocnsal; }", "{ swpen = f.swpen; }", "diurnal_not_prognostic"),
    ("st[D_QSOLAVG] = D(st[D_QSOLINC], __int2double_rn(nsum + 1));",
     "st[D_QSOLAVG] = D(st[D_QSOLINC], __int2double_rn(nsum));", "diurnal_daily"),
    # the 1:30 pm window
    ("lsecs >= 48600 && lsecs < 48600 + dt", "lsecs >= 48600 && lsecs < 48600 + 1", "diurnal_restart"),
])
def test_a_mutated_kernel_is_caught(glibc239, monkeypatch, original, mutated, case):
    real = fxe.module_source
    assert real("glibc239").count(original) == 1, original
    monkeypatch.setattr(fxe, "module_source", lambda trig=None: real(trig).replace(original, mutated))
    fxe._module_on.cache_clear()
    try:
        assert _caught(case)
    finally:
        fxe._module_on.cache_clear()


@requires_gpu
@pytest.mark.parametrize("name, value, case", [
    ("SHR_CONST_TKFRZ", 273.16, "ua_explicit"),
    ("SHR_CONST_STEBOL", 5.67e-8, "explicit_default"),
    ("SHR_CONST_KARMAN", 0.41, "explicit_default"),
    ("SHR_CONST_ZVIR", 0.61, "explicit_default"),
])
def test_a_mutated_constant_is_caught(glibc239, monkeypatch, name, value, case):
    monkeypatch.setattr(fxe, name, value)
    assert _caught(case)


@requires_gpu
@pytest.mark.parametrize("k, case", [(0, "coare_implicit"), (1, "coare_implicit"), (2, "coare_implicit"),
                                     (3, "coare_implicit"), (4, "ua_explicit"), (5, "ua_explicit"),
                                     (6, "diurnal_not_prognostic"), (7, "diurnal_not_prognostic"),
                                     (8, "diurnal_not_prognostic")])
def test_a_mutated_folded_constant_is_caught(glibc239, monkeypatch, k, case):
    real = fxe.folded()
    monkeypatch.setattr(fxe, "folded", lambda: real[:k] + (np.nextafter(real[k], np.inf),) + real[k + 1:])
    assert _caught(case)


@requires_gpu
def test_the_iteration_count_default_is_caught(glibc239, monkeypatch):
    monkeypatch.setattr(fxe.FluxOptions, "max_iteration", lambda self: 30)
    assert _caught("explicit_default")


def _oracle_toolchain():
    return _oracle_toolchains.e3sm_v320("share", "util", "shr_flux_mod.F90")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the E3SM coupler oracle build needs gfortran (pixi -e mpas-oracle), "
                           "WOOF_E3SM_V320_SOURCE (an E3SM v3.2.0 tree with driver-mct and share/util) and "
                           "WOOF_MCT_SOURCE (MCT at 82b0071)")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, e3sm, mct = _oracle_toolchain()
    env = dict(os.environ, GFORTRAN=gfortran)
    tools = ROOT / "tools" / "e3sm_coupler_oracle"
    subprocess.run(["bash", str(tools / "build.sh"), str(e3sm), str(mct), str(tmp_path / "build")], check=True,
                   env=env, capture_output=True)
    subprocess.run([sys.executable, str(tools / "make_fixture.py"), str(tmp_path / "build"), "--oracle", "flux",
                    "--out", str(tmp_path / "out")], check=True, cwd=ROOT)
    for name in ("oracle-r8.npz", "aborts.json", "inputs.sha256"):
        if name == "oracle-r8.npz":
            with np.load(tmp_path / "out" / name) as got, np.load(fx.FIXTURE_DIR / name) as want:
                assert sorted(got.files) == sorted(want.files)
                for k in want.files:
                    assert got[k].tobytes() == want[k].tobytes(), k
        else:
            assert (tmp_path / "out" / name).read_bytes() == (fx.FIXTURE_DIR / name).read_bytes(), name
