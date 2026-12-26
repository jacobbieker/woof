"""Noah-MP's dynamic VIC runoff (opt_run = 8) on the WRF route: exact mode's gfortran words, correct-mode FQ28, FQ29 and FQ31.

Exact mode gives the pinned gfortran build's words (module_sf_noahmplsm.F:8133-8682 at -O0): its MIN and MAX are
x86 minss/maxss selects with the operand order the build's assembly shows (generate_dynamic_vic.GFORTRAN_MINMAX_DEST),
so the final MIN(RUNSRF, QINSUR) turns a NaN runoff into QINSUR, and ``**`` is glibc's powf on a negative base too
(|x|**y for an integral y, e.g. RR2's BB+1 = 2 at BBVIC = 1.0).  The leaf test pins 46 constructed columns against
gfortran's words (tests/data/noahmp_dvic_gfortran_words.json), in exact and correct mode.

FQ28 (``noahmp_dvic_defined_start``): DYNAMIC_VIC (module_sf_noahmplsm.F:8133, Noah-MP 848f54ad) hands RR1 the
unassigned YD (:8263, :8343) wherever the inflow exceeds the point infiltration capacity; the port keeps a quiet NaN
there (exact mode), correct mode starts it at MIN(I_MAX - I_0, DP).  FQ29 (``noahmp_dvic_capacity_base_floor``):
RR2 (:8445) raises a negative infiltration-curve base past the curve's domain; correct mode floors it at 0.  FQ31
(``noahmp_dvic_i0_moisture_floor``): I_0 (:8205, :8233) raises a negative top-layer moisture (a soil substep's
overdraw) to a fractional power; correct mode floors that moisture at 0.  All three are text substituted into the opt_run = 8 units only
(woof.core.noahmp_kernel_sources.DVIC_TEXT_CORRECTIONS), so exact mode and every other option compile
noahmp_water_options.cuh byte for byte.

The device tests replay the 36 WATER oracle columns (tests/data/oracles/noahmp) under heavy inflow (rain x100, a
WRF-Hydro ponded head) for several steps: exact mode's words are the ones recorded before the corrections existed,
and every word is finite in both modes.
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

KEYS = ("noahmp_dvic_defined_start", "noahmp_dvic_capacity_base_floor", "noahmp_dvic_i0_moisture_floor")
FINDINGS = ("FQ28", "FQ29", "FQ31")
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


@pytest.mark.parametrize("findings", [("FQ28",), ("FQ29",), ("FQ31",), FINDINGS])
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
    assert ("yd=FSUB(i_max,i_0);\n    if((yd>=dp)) yd=dp;" in unit.source) == ("FQ28" in findings)
    assert ("yd=__int_as_float(0x7fc00000);" in unit.source) == ("FQ28" not in findings)
    assert ("if((capacity_base<0.0f)) capacity_base=0.0f;" in unit.source) == ("FQ29" in findings)
    assert unit.source.count("runoff_powf(FDIV(f_max(top_moist,0.0f),top_max_moist)") == 0
    assert unit.source.count("dvic_powf(FDIV(f_max(top_moist,0.0f),top_max_moist)") == (4 if "FQ31" in findings else 0)


def test_a_moved_row_refuses_instead_of_compiling_the_exact_words():
    raw = OPTIONS_CUH.read_text(encoding="ascii")
    moved = raw.replace("    rr1(p,i_0,i_max,yd,tempr1);\n    if((FADD(tempr1,FMUL(fmax,dt))<=dp)) {\n",
                        "    rr1(p,i_0,i_max,yd,tempr1);\n    if((FADD(FMUL(fmax,dt),tempr1)<=dp)) {\n", 1)
    with pytest.raises(ValueError, match="FQ28"):
        nks.dvic_corrected_text(moved, ("FQ28",))
    with pytest.raises(ValueError, match="FQ7"):
        nks.dvic_corrected_text(raw, ("FQ7",))
    with pytest.raises(ValueError, match="selected noahmp_water"):
        nks.runtime_unit("noahmp_thermal", selected_options=True, dvic_corrections=("FQ28",))


def test_the_slab_refuses_the_text_off_dynamic_vic():
    from woof.core.noahmp_water_slab import _dvic_findings
    assert _dvic_findings(("FQ31", "FQ29", "FQ28", "FQ28"), 8) == FINDINGS
    assert _dvic_findings((), 3) == ()
    with pytest.raises(ValueError, match="opt_run = 8"):
        _dvic_findings(("FQ28",), 3)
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
    ("correct", (), dict(zip(KEYS, (True, True, True)))),
    ("correct", ("FQ28",), dict(zip(KEYS, (False, True, True)))),
    ("correct", ("FQ29",), dict(zip(KEYS, (True, False, True)))),
    ("correct", ("FQ31",), dict(zip(KEYS, (True, True, False)))),
    ("exact", (), dict(zip(KEYS, (False, False, False)))),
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
    fixed = NoahmpRuntimeParameters(opt_run=8, opt_infdv=1, dvic_corrections=("FQ31", "FQ29", "FQ28"))
    assert fixed.land_options["dvic_corrections"] == FINDINGS
    plain = NoahmpRuntimeParameters(opt_run=8, opt_infdv=1)
    assert "dvic_corrections" not in plain.land_options
    assert dict(fixed.land_options) == {**plain.land_options, "dvic_corrections": FINDINGS}
    with pytest.raises(ValueError, match="opt_run = 8"):
        NoahmpRuntimeParameters(opt_run=3, dvic_corrections=("FQ28",))


# --- the device words -------------------------------------------------------------

#: sha256 of every exact-mode output word of :func:`_replay` (opt_infdv, rain scale, ponded head mm; a NaN as one
#: canonical word), recorded on CUDA (sm_86) and the host backend, the same on both: gfortran's MIN/MAX and
#: negative-base powf (no NaN runoff left; the words before them, NaN runoff and all, were 1491577a... for the
#: first case).
EXACT_WORDS = {
    (1, 100.0, 0.0): "f75abd5861f30ea73788f4ef7a0fe584b7b476bc68efd60a154d8e26ae6e86bc",
    (1, 1.0, 50.0): "1a33c3b59bc9778a1d4a24257f47f0b21c788565ebd11571816634616f89c0d0",
    (1, 10.0, 50.0): "fe731a262e7c279a819b9ea546e2749bd983eee71003457cf51409c27f5922a4",
    (2, 100.0, 0.0): "ce961de496d403dfe3d362ec731bba266af7b332dc7d99a8d496cf02fe89da55",
    (2, 1.0, 50.0): "9982124da3ff79d1b1b87114254b809d087696fb86b0c86169dd79bf32341dcc",
    (2, 10.0, 50.0): "e577064eddc7beec15229a6b24d0e2ffb406690cf5b38f1d0b2206b1ff7de274",
    (3, 100.0, 0.0): "86a383df80075f77bde274eeb2c1cbb461161c6ea87a3f9c44051da5d8db29da",
    (3, 1.0, 50.0): "a3cc68f9bae4906471d06f61462828750fcf1b9ed0eab1f3c89d53b365888743",
    (3, 10.0, 50.0): "eb1e082d3a989b03a8f8bdbe5eea9b87eb09388b93a268f46b3914d0af805f22",
}
#: The same with FQ28, FQ29 and FQ31, recorded on CUDA (sm_86); the host backend gives the same words.  These
#: heavy-inflow replays never leave a top layer negative, so FQ31 changes none of them (FQ28 + FQ29 alone give the
#: same digests).
CORRECT_WORDS = {
    (1, 100.0, 0.0): "5e1f9a233c0d1a9d8be643b864635127752231a066c1018025748ff23c9ed88f",
    (1, 1.0, 50.0): "e5da823b7689afdb4dcc5443fda19ecbba653cd731eea1f335b15c10ad62f171",
    (1, 10.0, 50.0): "7f1d66f95c16d060f6ba8dc359a62558d6be123a7f4d862d10831492bfb29fbd",
    (2, 100.0, 0.0): "da4d9639f76a57d3b42339fa79c4c458105aca8c45c03447c6d397deb07aff37",
    (2, 1.0, 50.0): "a5d4eebe0c7866baf6566085e5196c3e5a547e62d023e82329d5629bb73e6c64",
    (2, 10.0, 50.0): "d5a8217e716277ef495eab6c66972ebd3a01cf46c081ebd916bb90571b3c2b7e",
    (3, 100.0, 0.0): "22bdb24389ad5c86cf8316992bd176def4ba34b2b8939d42eb6589291dba3fe8",
    (3, 1.0, 50.0): "e24cc89bd11231a5a115721686758f94aecb8b058e5a9516affb405ea209e582",
    (3, 10.0, 50.0): "9fd007e2cfeaa08316c7161b5fbe0bccf788e0d45538f39cb2104994fec7344a",
}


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


def _digest_step(digest, host):
    """Every word of one step, a NaN as one canonical word (backends differ only in NaN payloads)."""
    for k in sorted(host):
        v = np.ascontiguousarray(host[k])
        if v.dtype.kind == "f":
            v = np.where(np.isnan(v), np.float32(np.nan), v).astype(v.dtype)
        digest.update(k.encode())
        digest.update(v.tobytes())


def _replay(infdv, scale, head_mm, findings, steps=6):
    """(sha256 of every word, NaN surface-runoff cell-steps, every float word finite)."""
    digest = hashlib.sha256()
    nan_runoff = 0
    finite = True
    for host in _replay_words(infdv, scale, head_mm, findings, steps):
        _digest_step(digest, host)
        nan_runoff += int(np.isnan(host["runsrf"]).sum())
        finite &= all(np.isfinite(v).all() for v in host.values() if v.dtype.kind == "f")
    return digest.hexdigest(), nan_runoff, finite


CASES = [(infdv, scale, head) for infdv in (1, 2, 3) for scale, head in ((100.0, 0.0), (1.0, 50.0), (10.0, 50.0))]


@requires_gpu
@pytest.mark.parametrize("infdv,scale,head", CASES)
def test_heavy_inflow_words_are_pinned_and_finite(infdv, scale, head):
    # exact mode reaches the unset depth and RR2's negative base here and, as gfortran, keeps a finite runoff
    # (red on revert to the port's f_min/f_max and NaN-only powf: NaN runoff cell-steps)
    words, nan_exact, finite_exact = _replay(infdv, scale, head, ())
    assert nan_exact == 0 and finite_exact
    assert words == EXACT_WORDS[(infdv, scale, head)]
    corrected, nan_correct, finite = _replay(infdv, scale, head, FINDINGS)
    assert nan_correct == 0 and finite
    assert corrected == CORRECT_WORDS[(infdv, scale, head)]


# --- the gfortran words -------------------------------------------------------------

GFORTRAN_WORDS = Path(__file__).parent / "data" / "noahmp_dvic_gfortran_words.json"

_LEAF = r"""
extern "C" __global__ void k_dvic_leaf(const float* in, float* out, int n) {
  int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return;
  const float* r = in + (size_t)i*44;
  float p[W_P_STRIDE+3];
  for (int k = 0; k < W_P_STRIDE+3; ++k) p[k] = 0.0f;
  for (int k = 0; k < 20; ++k) p[k] = r[k];
  p[W_P_STRIDE+0] = r[20]; p[W_P_STRIDE+1] = r[21]; p[W_P_STRIDE+2] = r[22];
  float smc[4], sh2o[4], sice[4], zsoil[4];
  for (int k = 0; k < 4; ++k) { smc[k] = r[24+k]; sh2o[k] = r[28+k]; sice[k] = r[32+k]; zsoil[k] = r[37+k]; }
  float facc = r[42], pddum = 0.0f, runsrf = 0.0f;
  noahmp_water_options::dynamic_vic(p, r[23], smc, sh2o, sice, r[36], zsoil, r[41], facc, pddum, runsrf, (int) r[43]);
  out[3*i] = facc; out[3*i+1] = pddum; out[3*i+2] = runsrf;
}
"""


@requires_gpu
@pytest.mark.parametrize("mode", ["exact", "correct"])
def test_dynamic_vic_gives_gfortrans_words(mode):
    """DYNAMIC_VIC alone on 46 constructed columns: every FACC, PDDUM and RUNSRF word is the pinned gfortran
    build's (exact: the verbatim routines; correct: with the FQ28, FQ29 and FQ31 edits), including the 36 columns
    whose runoff the port used to give as NaN."""
    import json
    import cupy as cp
    columns = json.loads(GFORTRAN_WORDS.read_text())["columns"]

    def words(key):
        return np.array([[int(w, 16) for w in c[key]] for c in columns], np.uint32)
    records = words("inputs").view(np.float32)
    findings = FINDINGS if mode == "correct" else ()
    source = nks.runtime_unit("noahmp_water", selected_options=True, dvic_corrections=findings).source + _LEAF
    module = nks.compile_runtime_unit("noahmp_water", module_key=f"test_dvic_gfortran_words:{mode}",
                                      selected_options=True, source=source, fast_libm=False)
    n = len(records)
    out = cp.zeros(3 * n, cp.float32)
    module.get_function("k_dvic_leaf")(((n + 63) // 64,), (64,), (cp.asarray(records.ravel()), out, np.int32(n)))
    got = cp.asnumpy(out).view(np.uint32).reshape(n, 3)
    want = words(mode)
    assert np.isfinite(want.view(np.float32)).all()
    assert (got == want).all(), [(i, list(map(hex, got[i])), list(map(hex, want[i])))
                                 for i in np.where((got != want).any(1))[0][:5]]
