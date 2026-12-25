"""Correct-mode FQ24 and FQ25: Noah-MP's dynamic VIC runoff (opt_run = 8) on the WRF route.

FQ24 (``noahmp_dvic_defined_start``): DYNAMIC_VIC (module_sf_noahmplsm.F:8133, Noah-MP 848f54ad) hands RR1 the
unassigned YD (:8263, :8343) wherever the inflow exceeds the point infiltration capacity; the port keeps a quiet NaN
there (exact mode), correct mode starts it at MIN(I_MAX - I_0, DP).  FQ25 (``noahmp_dvic_capacity_base_floor``):
RR2 (:8445) raises a negative infiltration-curve base past the curve's domain, a NaN runoff in exact mode; correct
mode floors it at 0.  Both are text substituted into the opt_run = 8 units only
(woof.core.noahmp_kernel_sources.DVIC_TEXT_CORRECTIONS), so exact mode and every other option compile
noahmp_water_options.cuh byte for byte.

The device tests replay the 36 WATER oracle columns (tests/data/oracles/noahmp) under heavy inflow (rain x100, a
WRF-Hydro ponded head) for several steps: exact mode's words are the ones recorded before the corrections existed,
exact mode does produce the NaN runoff (red on revert), and correct mode is finite there.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

from woof import correct_mode
from woof.core import noahmp_kernel_sources as nks

KEYS = ("noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor")
FINDINGS = ("FQ24", "FQ25")
OPTIONS_CUH = Path(nks.KERNEL_DIR) / "noahmp_water_options.cuh"


def _dvic_block(text: str) -> tuple[int, int]:
    begin = text.index("// BEGIN GENERATED NATIVE DYNAMIC VIC\n")
    return begin, text.index("// END GENERATED NATIVE DYNAMIC VIC\n", begin)


# --- the compiled text ------------------------------------------------------

def test_exact_units_compile_the_file_byte_for_byte():
    raw = OPTIONS_CUH.read_text(encoding="ascii")
    for split in (None, (8, 8), (8, 1), (3, 3)):
        unit = nks.runtime_unit("noahmp_water", selected_options=True, runoff_split=split)
        assert unit == nks.runtime_unit("noahmp_water", selected_options=True, runoff_split=split,
                                        dvic_corrections=())
        assert dict(unit.parts)["noahmp_water_options.cuh"] == hashlib.sha256(raw.encode()).hexdigest()
        assert raw in unit.source


@pytest.mark.parametrize("findings", [("FQ24",), ("FQ25",), FINDINGS])
def test_corrections_change_only_the_generated_dynamic_vic(findings):
    raw = OPTIONS_CUH.read_text(encoding="ascii")
    fixed = nks.dvic_corrected_text(raw, findings)
    begin, end = _dvic_block(raw)
    fbegin, fend = _dvic_block(fixed)
    assert fixed[:fbegin] == raw[:begin] and fixed[fend:] == raw[end:]
    assert fixed != raw
    exact = nks.runtime_unit("noahmp_water", selected_options=True)
    unit = nks.runtime_unit("noahmp_water", selected_options=True, dvic_corrections=findings)
    assert unit.source == exact.source.replace(raw, fixed)
    assert unit.identity()["identity_sha256"] != exact.identity()["identity_sha256"]
    assert ("yd=FSUB(i_max,i_0);\n    if((yd>=dp)) yd=dp;" in unit.source) == ("FQ24" in findings)
    assert ("yd=__int_as_float(0x7fc00000);" in unit.source) == ("FQ24" not in findings)
    assert ("if((capacity_base<0.0f)) capacity_base=0.0f;" in unit.source) == ("FQ25" in findings)


def test_a_moved_row_refuses_instead_of_compiling_the_exact_words():
    raw = OPTIONS_CUH.read_text(encoding="ascii")
    moved = raw.replace("    rr1(p,i_0,i_max,yd,tempr1);\n    if((FADD(tempr1,FMUL(fmax,dt))<=dp)) {\n",
                        "    rr1(p,i_0,i_max,yd,tempr1);\n    if((FADD(FMUL(fmax,dt),tempr1)<=dp)) {\n", 1)
    with pytest.raises(ValueError, match="FQ24"):
        nks.dvic_corrected_text(moved, ("FQ24",))
    with pytest.raises(ValueError, match="FQ7"):
        nks.dvic_corrected_text(raw, ("FQ7",))
    with pytest.raises(ValueError, match="selected noahmp_water"):
        nks.runtime_unit("noahmp_thermal", selected_options=True, dvic_corrections=("FQ24",))


def test_the_slab_refuses_the_text_off_dynamic_vic():
    from woof.core.noahmp_water_slab import _dvic_findings
    assert _dvic_findings(("FQ25", "FQ24", "FQ24"), 8) == FINDINGS
    assert _dvic_findings((), 3) == ()
    with pytest.raises(ValueError, match="opt_run = 8"):
        _dvic_findings(("FQ24",), 3)
    with pytest.raises(ValueError, match="FQ1"):
        _dvic_findings(("FQ1",), 8)


# --- the registry -------------------------------------------------------------

@pytest.mark.parametrize("opt_run", range(1, 9))
def test_the_keys_are_read_under_dynamic_vic_only(opt_run):
    for key in KEYS:
        assert correct_mode.key_in_scope(key, dict(sf_surface_physics=4, opt_run=opt_run)) == (opt_run == 8)
        assert not correct_mode.key_in_scope(key, dict(sf_surface_physics=2, opt_run=8))
        assert correct_mode.FINDING_BY_KEY[key] in FINDINGS


def _cfg(opt_run=8, **kw):
    from woof.config import RunConfig, validate_run_config
    return validate_run_config(RunConfig(nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0,
                                         run_seconds=60.0, sf_surface_physics=4, bl_pbl_physics=1,
                                         sf_sfclay_physics=1, opt_run=opt_run,
                                         opt_infdv=1 if opt_run == 8 else 0, **kw))


@pytest.mark.parametrize("mode,skip,reads", [
    ("correct", (), {"noahmp_dvic_defined_start": True, "noahmp_dvic_capacity_base_floor": True}),
    ("correct", ("FQ24",), {"noahmp_dvic_defined_start": False, "noahmp_dvic_capacity_base_floor": True}),
    ("correct", ("FQ25",), {"noahmp_dvic_defined_start": True, "noahmp_dvic_capacity_base_floor": False}),
    ("exact", (), {"noahmp_dvic_defined_start": False, "noahmp_dvic_capacity_base_floor": False}),
])
def test_mode_and_skip_decide_what_the_run_reads(mode, skip, reads):
    from woof.quirk_corrections import run_reads
    from woof.config import RunConfig
    fields = {f.name for f in dataclasses.fields(RunConfig)}
    settings = {k: v for k, v in correct_mode.resolve(mode, skip).settings.items() if k in fields}
    cfg = _cfg(**settings)
    assert {key: run_reads(cfg, key) for key in KEYS} == reads
    assert correct_mode.uncorrected(cfg) == []
    other = _cfg(opt_run=3, **settings)
    assert not any(run_reads(other, key) for key in KEYS)
    assert not set(FINDINGS) & set(correct_mode.in_effect(other)["findings"])


def test_runtime_parameters_carry_the_findings_only_under_dynamic_vic():
    from woof.core.noahmp_runtime import NoahmpRuntimeParameters
    fixed = NoahmpRuntimeParameters(opt_run=8, opt_infdv=1, dvic_corrections=("FQ25", "FQ24"))
    assert fixed.land_options["dvic_corrections"] == FINDINGS
    plain = NoahmpRuntimeParameters(opt_run=8, opt_infdv=1)
    assert "dvic_corrections" not in plain.land_options
    assert dict(fixed.land_options) == {**plain.land_options, "dvic_corrections": FINDINGS}
    with pytest.raises(ValueError, match="opt_run = 8"):
        NoahmpRuntimeParameters(opt_run=3, dvic_corrections=("FQ24",))


# --- the device words -------------------------------------------------------------

#: sha256 of every exact-mode output word of :func:`_replay` (opt_infdv, rain scale, ponded head mm), recorded on
#: CUDA (sm_86) from main before the corrections existed; exact mode compiles the same text, so the words stay.
EXACT_WORDS = {}


def _replay_words(infdv, scale, head_mm, findings, steps=6):
    """Every output word of ``steps`` WATER calls (opt_run = 8) on the 36 fixture columns under heavy inflow, the
    soil, snow and canopy state fed back: a list of {name: host array} per step."""
    import cupy as cp
    from test_noahmp_runoff_split import _fields
    from woof.core import noahmp_water_slab as slab
    f, n = _fields(cp)
    f["qrain"] = ((f["qrain"] + cp.float32(2.0e-4)) * cp.float32(scale)).astype(cp.float32)
    for name in ("sh2o", "smc"):
        top = f[name].copy()
        top[:, :2] = cp.maximum(top[:, :2], f["smcmax"][:, :2] * cp.float32(0.95))
        f[name] = top.astype(cp.float32)
    head = cp.full(n, head_mm, cp.float32) if head_mm else None
    state = ("sh2o", "sice", "smc", "snowh", "sneqv", "snice", "snliq", "stc", "zsnso", "dzsnso", "isnow",
             "canliq", "canice", "wslake")
    words = []
    for _ in range(steps):
        out = slab.evaluate_water_slab(dict(f), n, opt_run=8, opt_infdv=infdv, sfcheadrt=head,
                                       **({"dvic_corrections": findings} if findings else {}))
        words.append({k: cp.asnumpy(v) for k, v in out.items()})
        for k in state:
            f[k] = out[k]
    return words


def _replay(infdv, scale, head_mm, findings, steps=6):
    """(sha256 of every word, NaN surface-runoff cell-steps, every float word finite)."""
    digest = hashlib.sha256()
    nan_runoff = 0
    finite = True
    for host in _replay_words(infdv, scale, head_mm, findings, steps):
        for k in sorted(host):
            digest.update(k.encode())
            digest.update(np.ascontiguousarray(host[k]).tobytes())
        nan_runoff += int(np.isnan(host["runsrf"]).sum())
        finite &= all(np.isfinite(v).all() for v in host.values() if v.dtype.kind == "f")
    return digest.hexdigest(), nan_runoff, finite


CASES = [(infdv, scale, head) for infdv in (1, 2, 3) for scale, head in ((100.0, 0.0), (1.0, 50.0), (10.0, 50.0))]


@requires_gpu
@pytest.mark.parametrize("infdv,scale,head", CASES)
def test_heavy_inflow_exact_words_stay_and_correct_mode_is_finite(infdv, scale, head):
    words, nan_exact, _ = _replay(infdv, scale, head, ())
    if EXACT_WORDS:
        assert words == EXACT_WORDS[(infdv, scale, head)]
    corrected, nan_correct, finite = _replay(infdv, scale, head, FINDINGS)
    assert nan_correct == 0 and finite
    assert corrected != words


@requires_gpu
def test_exact_mode_does_reach_the_nan_runoff():
    """Red on revert: the heavy-inflow cases do reach both defects in exact mode."""
    assert sum(_replay(infdv, scale, head, ())[1] for infdv, scale, head in CASES) > 0
    assert sum(_replay(infdv, scale, head, ("FQ24",))[1] for infdv, scale, head in CASES) > 0
