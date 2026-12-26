"""Kain-Fritsch's convective snow reaches Noah as snow (quirk pass, correct-mode FQ27).

THE QUIRK
---------
WRF 4.7.1's Kain-Fritsch (module_cu_kfeta.F, and KF-CuP and MSKF after it)
makes frozen precipitation in its updraft (PPTICE, :1313-1316) and books its
melting in the downdraft only where cloud base is below the melting level,
LC < ML (DTMELT, :1705-1724).  Otherwise the ice reaches the ground frozen in
KF's own heat budget, yet PRATEC and RAINCV carry it as liquid (:2504-2505),
and Noah types the whole of RAINBL = RAINNCV + RAINCV with the microphysics'
snow ratio alone (FFROZP = SR, module_sf_noahdrv.F:858-866), so a cold
column's convective snow lands on the land surface as rain.

THE CORRECTION (user decision: KF's own frozen fraction, rate-weighted)
---------------------------------------------------------------------
RunConfig.kf_convective_snow_ratio: each convecting column's frozen share
f_cu = 0 where KF melts it (LC < ML), else PPTMLT/TRPPT over KLCL..LTOP, held
with PRATEC over the NCA window; Noah reads
SR = (SR*(RAINBL - RAINCV) + f_cu*RAINCV) / RAINBL where KF rain arrived
since its last call, the microphysics' SR unchanged elsewhere.  The SR
history field stays the microphysics'.

WHAT THIS FILE HOLDS
--------------------
* The key is correct-mode finding FQ27: on by default, off in exact mode,
  read only under cu_physics = 1, 10, 11 with Noah (sf_surface_physics = 2).
* Exact mode is WRF's program word for word: kf.cu, mskf.cu and kfcup.cu
  carry the correction only inside ``#ifdef KF_CONVECTIVE_SNOW_RATIO`` blocks
  (KF-CuP's one call site as an ``#else`` pair whose else arm is the call as
  it was), and each unit with them removed is byte-identical to the source
  before the correction (the digests are the files at 040db3a03).
* The launchers compile the define and pass the extra output exactly when
  asked; the blend leaves the microphysics' SR alone where no KF rain fell.
* On the device, the frozen share is a fraction, zero where the column did
  not convect or its melting level is above cloud base, and turning the key
  on moves no other KF output word.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig, validate_run_config

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "woof" / "core" / "kernels"
KEY = "kf_convective_snow_ratio"
DEFINE = "KF_CONVECTIVE_SNOW_RATIO"

#: Each unit: (blocks, sha256 of the unit with them removed, which is the
#: unit's source before the correction).
UNITS = {
    "kf.cu": (4, "bedefac784e103ddff8f628849c0ebe6b5c26632f0c046f20a8b5f993aaae029"),
    "mskf.cu": (4, "2e94484cb6d5512a15fb36e8b723bfd85b22056e396f4cafae0f9cae0d571c7d"),
    "kfcup.cu": (16, "80c24ef18066efb664b4a699d668f7b4caea64da4cdee8078a3cb60668faf112"),
}


def strip_snow_ratio(text, define=DEFINE):
    """(``#ifdef define`` arms, ``text`` as it compiles without the define):
    each arm dropped with its directives, an ``#else`` arm kept in place.
    The arms hold no preprocessor arm of their own."""
    bodies, kept, current, in_else = [], [], None, False
    for line in text.splitlines(keepends=True):
        word = line.strip()
        if current is None:
            if word == f"#ifdef {define}":
                current = []
            else:
                kept.append(line)
            continue
        if in_else:
            if word.startswith("#endif"):
                current, in_else = None, False
            else:
                assert not word.startswith("#"), "the else arm holds no preprocessor arm"
                kept.append(line)
            continue
        if word.startswith("#else"):
            bodies.append("".join(current))
            in_else = True
            continue
        if word.startswith("#endif"):
            bodies.append("".join(current))
            current = None
            continue
        assert not word.startswith("#"), "the block holds no preprocessor arm"
        current.append(line)
    assert current is None, "unterminated block"
    return bodies, "".join(kept)


def _run(**kw):
    kw.setdefault("moist", True)
    kw.setdefault("sf_surface_physics", 2)
    kw.setdefault("bl_pbl_physics", 1)
    kw.setdefault("sf_sfclay_physics", 1)
    return validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0,
        run_seconds=60.0, **kw))


def test_the_key_is_correct_mode_finding_fq27():
    assert correct_mode.FINDING_BY_KEY[KEY] == "FQ27"
    assert correct_mode.KEY_SCOPE[KEY] == ("cu_physics", (1, 10, 11))
    assert RunConfig.__dataclass_fields__[KEY].default is correct_mode.CORRECT_KEYS_DEFAULT
    assert correct_mode.resolve("exact").settings[KEY] is False
    assert correct_mode.resolve("correct").settings[KEY] is True


@pytest.mark.parametrize("cu", [1, 10, 11])
def test_the_launchers_read_it_where_kf_runs_under_noah(cu):
    from woof.core.kf import convective_snow_ratio_due
    assert convective_snow_ratio_due(_run(cu_physics=cu)) is correct_mode.CORRECT_KEYS_DEFAULT
    assert convective_snow_ratio_due(_run(cu_physics=cu, **{KEY: True})) is True
    assert convective_snow_ratio_due(_run(cu_physics=cu, **{KEY: False})) is False
    exact = _run(cu_physics=cu, **correct_mode.resolve("exact").settings)
    assert convective_snow_ratio_due(exact) is False


@pytest.mark.parametrize("extra", [dict(cu_physics=0), dict(cu_physics=99),
                                   dict(cu_physics=1, sf_surface_physics=4),
                                   dict(cu_physics=1, sf_surface_physics=3, num_soil_layers=6)])
def test_it_is_inert_where_no_kf_rain_meets_a_snow_ratio(extra):
    """The old KF (99) is not carried; Noah-MP and RUC type convective
    precipitation by their own rules."""
    from woof.core.kf import convective_snow_ratio_due
    assert convective_snow_ratio_due(_run(**{**extra, KEY: True})) is False


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_without_the_define_every_unit_is_the_program_before_the_correction(unit):
    text = (KERNELS / unit).read_text(encoding="utf-8")
    blocks, digest = UNITS[unit]
    bodies, stripped = strip_snow_ratio(text)
    assert len(bodies) == blocks, (unit, len(bodies))
    assert hashlib.sha256(stripped.encode("utf-8")).hexdigest() == digest, unit


def test_kfcups_one_else_arm_is_the_call_it_was_plus_the_output():
    text = (KERNELS / "kfcup.cu").read_text(encoding="utf-8")
    start = text.index("#ifdef " + DEFINE + "\n    kc_column(")
    on, rest = text[start:].split("#else\n", 1)
    off = rest.split("#endif", 1)[0]
    on = on.split("\n", 1)[1]
    assert " ".join(on.replace("frzfrac_out,", "").split()) == " ".join(off.split())


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_the_frozen_share_is_kfs_own_melt_test(unit):
    """0 where the downdraft melts it (LC < ML, the same test as DTMELT),
    else PPTICE over KLCL..LTOP over TRPPT, clipped to [0, 1]."""
    bodies, _ = strip_snow_ratio((KERNELS / unit).read_text(encoding="utf-8"))
    joined = " ".join("".join(bodies).split())
    assert "pptice(nk)" in joined.lower()
    lower = joined.lower()
    assert "lc < ml" in lower and "/ trppt" in lower
    assert "fminf(fmaxf(" in lower


def test_the_defines_and_launcher_defaults():
    from woof.core import kf, mskf
    assert kf.CONVECTIVE_SNOW_RATIO_DEFINES == ((DEFINE, 1),)
    assert inspect.signature(kf.launch_kf).parameters["snow_ratio"].default is False
    assert inspect.signature(kf.launch_kfcup_columns).parameters["frzfrac"].default is None
    assert inspect.signature(mskf.launch_mskf).parameters["frzfrac"].default is None


def test_every_production_adapter_reads_the_key():
    from woof.core import column_cumulus, kf
    for source in (inspect.getsource(kf.KainFritsch.__call__),
                   inspect.getsource(kf.KFCumulusPotential.__call__),
                   inspect.getsource(column_cumulus.MskfColumnCumulus.__call__)):
        assert "convective_snow_ratio_due(cfg)" in source


def test_the_blend_is_the_frozen_share_of_rainbl():
    from woof.core.kf import convective_snow_ratio_blend
    f32 = np.float32
    sr = np.array([0.0, 1.0, 0.5, 0.2, 0.7, 0.0], f32)
    total = np.array([2.0, 2.0, 4.0, 0.0, 3.0, 1.0], f32)
    conv = np.array([1.0, 1.0, 0.0, 0.0, 5.0, 1.0], f32)
    frozen = np.array([1.0, 0.0, 0.0, 0.0, 3.0, 0.25], f32)
    got = convective_snow_ratio_blend(np, sr, total, conv, frozen)
    assert got.dtype == f32
    # half the rain KF's and all frozen; half liquid KF rain under snow;
    # no KF rain: the microphysics' word; nothing fell: its word; KF rain
    # more than RAINBL holds is all of it; a KF-only column is KF's share.
    np.testing.assert_array_equal(got, np.array([0.5, 0.5, 0.5, 0.2, 1.0, 0.25], f32))
    # bit for bit the microphysics' word wherever no KF rain arrived
    assert got[2].tobytes() == sr[2].tobytes() and got[3].tobytes() == sr[3].tobytes()


def test_the_sr_history_field_is_not_the_blend():
    """The driver writes fields["sr"] (what Noah reads), never the
    microphysics diagnostic the SR history field is taken from."""
    from woof.core import physics
    source = inspect.getsource(physics.PhysicsDriver._blend_convective_snow_ratio)
    assert 'f["sr"][...] =' in source
    assert "self.microphysics" not in source.split('"""')[-1]


# --- the device -----------------------------------------------------------

def _kf_batch(copies):
    import json
    import sys
    sys.path.insert(0, str(ROOT))
    from tools.kf_wrf461_oracle import kf_columns
    fixture = ROOT / "tests" / "data" / "oracles" / "kf"
    cols = kf_columns.read_columns(fixture / "columns-structured.bin")
    meta = json.loads((fixture / "columns-structured.json").read_text(encoding="utf-8"))
    base = [c for c, m in zip(cols, meta) if m["nz"] == 50]
    pick = [base[i % len(base)] for i in range(copies)]
    names = {"temperature": "t", "pressure": "p", "exner": "pi"}
    return {name: np.ascontiguousarray(np.stack(
        [c[names.get(name, name)] for c in pick], axis=1)[:, None], dtype=np.float32)
        for name in ("u", "v", "temperature", "qv", "pressure", "rho", "exner", "dz", "w0avg")}


@pytest.mark.gpu
@pytest.mark.parametrize("cold", [False, True])
def test_kf_etas_frozen_share_on_the_oracle_columns(cold):
    """The WRF oracle's nz = 50 columns, as given and 30 K colder: with the
    key the frozen share is a fraction, 0 where the column did not convect
    or a level above cloud base and below its top is above freezing (ML >
    LCL >= LC: the downdraft melts it), positive in a convecting column with no
    level above freezing below its top; and no other output word moves."""
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("device verification needs CUDA")
    from woof.core.kf import KFPhaseMode, launch_kf
    host = _kf_batch(96)
    if cold:
        host["temperature"] = host["temperature"] - np.float32(30.0)
    dev = {n: cp.asarray(v) for n, v in host.items()}
    order = ("u", "v", "temperature", "qv", "pressure", "rho", "exner", "dz", "w0avg")
    kw = dict(dx=12000.0, dt=60.0, cudt_minutes=5.0,
              phase_mode=KFPhaseMode.SEPARATE_ICE_SNOW)
    off = launch_kf(*(dev[n] for n in order), **kw)
    on = launch_kf(*(dev[n] for n in order), snow_ratio=True, **kw)
    cp.cuda.Stream.null.synchronize()
    for name, value in off.items():
        a = np.ascontiguousarray(cp.asnumpy(value)).view(np.uint8)
        b = np.ascontiguousarray(cp.asnumpy(on[name])).view(np.uint8)
        assert np.array_equal(a, b), name
    frz = cp.asnumpy(on["frzfrac"])[0]
    convected = cp.asnumpy(on["triggered"])[0] == 1
    pratec = cp.asnumpy(on["pratec"])[0]
    assert ((frz >= 0.0) & (frz <= 1.0)).all()
    assert (frz[~convected] == 0.0).all()
    t = host["temperature"][:, 0, :]
    cubot = cp.asnumpy(on["cubot"])[0].astype(int)
    cutop = cp.asnumpy(on["cutop"])[0].astype(int)
    warm_in_cloud = np.array([convected[c] and (t[cubot[c]:cutop[c], c] > 273.16).any()
                              for c in range(t.shape[1])])
    all_cold = np.array([convected[c] and not (t[:cutop[c], c] > 273.16).any()
                         for c in range(t.shape[1])])
    assert (frz[warm_in_cloud] == 0.0).all()
    if cold:
        raining = all_cold & (pratec > 0.0)
        assert raining.any(), "no cold column rained"
        assert (frz[raining] > 0.0).any()
    else:
        assert warm_in_cloud.any(), "no warm-based column convected"
