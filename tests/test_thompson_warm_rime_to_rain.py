"""Thompson's warm riming goes to rain (quirk pass, correct-mode FQ26).

THE QUIRK
---------
WRF 4.7.1's Thompson (module_mp_thompson.F) lets snow and graupel collect
cloud water at every temperature (prs_scw, prg_gcw, :2403-2439).  At or
above 0 C the collected water stays liquid, but it is booked as snow and
graupel, and the warm branch of the temperature tendency (:3176-3180) has
no riming term, so no freezing heat is released.  The snow and graupel then
melt with Lf cooling for their whole mass: the melting layer is cooled by Lf
times the collected water with nothing to balance it.  WRF's own long-step
branch (:2836-2844, dt > 120 s) moves the collected water to rain (prr_rcw)
with no heat.  RunConfig.thompson_warm_rime_to_rain makes that move at every
dt (the branch then adds two zeros); the hail-aware scheme also drops the
rime volume pbg_gcw that went with the mass.

WHAT THIS FILE HOLDS
--------------------
* The key is correct-mode finding FQ26: on by default, off in exact mode,
  read only under mp_physics = 8, 28 or 38.
* Exact mode is WRF's program word for word: every unit carries the
  correction only inside ``#ifdef THOMPSON_WARM_RIME_TO_RAIN`` blocks that
  add statements, and each unit with them removed is byte-identical to the
  source before the correction (the digests are the files at 040db3a03).
* Every launcher compiles the define exactly when the key reaches the run.
* On the device, at a melting level with snow and cloud water, the
  corrected column holds the collected water as rain, not snow; past
  dt = 120 s, where WRF makes the move itself, key on and off give the same
  words.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig, validate_run_config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_thompson_rain_snow_closure import _split_blocks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ROOT / "woof" / "core" / "kernels"
KEY = "thompson_warm_rime_to_rain"
DEFINE = "THOMPSON_WARM_RIME_TO_RAIN"

#: Each unit: (blocks, sha256 of the unit with them removed, which is the
#: unit's source before the correction).
UNITS = {
    "thompson.cu": (1, "3b730dafb0a2263503249f7b3fc2c9cce8954b6750adc0d601a02e4f91f610b5"),
    # Two: the WRF 3.9 / hail-aware network's, and the v4.6.1 level body's
    # (after the shared header's frozen block: the header is assembled ahead
    # of the module's defines, so it carries none).
    "thompson_aerosol_warm.cu": (2, "895587b36437fcbbd8d636a4576579b84931789147ef38e4111ffd0a45c21d6a"),
    "thompson_classic.cu": (1, "fb2b28c86cbda0092a0dfb63b0de363de3e1da5a22c53dbba7aab1a967790582"),
    "thompson_fork.cu": (1, "3f3c7f12faa3f42d125b442c6ee72906c70baf642e55c66ca9a7c1f3f2fed4be"),
    "thompson_column_generated.cuh": (1, "bcb032d479c11c0b6f090f1643130605f8fcf0b433c1b1f571c9d5e7adbcc295"),
}


def _run(**kw):
    return validate_run_config(RunConfig(
        nx=8, ny=8, nz=12, dx=3000.0, dy=3000.0, ztop=12000.0, dt=10.0,
        run_seconds=60.0, moist=True, **kw))


def test_the_key_is_correct_mode_finding_fq26():
    assert correct_mode.FINDING_BY_KEY[KEY] == "FQ26"
    assert correct_mode.KEY_SCOPE[KEY] == ("mp_physics", (8, 28, 29, 38))
    assert RunConfig.__dataclass_fields__[KEY].default is correct_mode.CORRECT_KEYS_DEFAULT
    assert correct_mode.resolve("exact").settings[KEY] is False
    assert correct_mode.resolve("correct").settings[KEY] is True


@pytest.mark.parametrize("mp", [8, 28, 38])
def test_the_launchers_read_it_where_thompson_runs(mp):
    from woof.core.thompson import warm_rime_to_rain_due
    assert warm_rime_to_rain_due(_run(mp_physics=mp)) is correct_mode.CORRECT_KEYS_DEFAULT
    assert warm_rime_to_rain_due(_run(mp_physics=mp, **{KEY: True})) is True
    assert warm_rime_to_rain_due(_run(mp_physics=mp, **{KEY: False})) is False
    exact = _run(mp_physics=mp, **correct_mode.resolve("exact").settings)
    assert warm_rime_to_rain_due(exact) is False


@pytest.mark.parametrize("mp", [6, 10])
def test_it_is_inert_where_thompson_does_not_run(mp):
    """WSM6 and Morrison never read the key.  RCON (29) reads it to switch its
    own twin repair (tests/test_rcon_warm_rime_twin.py)."""
    from woof.core.thompson import warm_rime_to_rain_due
    assert warm_rime_to_rain_due(_run(mp_physics=mp, **{KEY: True})) is False


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_without_the_define_every_unit_is_the_program_before_the_correction(unit):
    text = (KERNELS / unit).read_text(encoding="utf-8")
    blocks, digest = UNITS[unit]
    found, stripped = _split_blocks(text, DEFINE)
    assert len(found) == blocks, unit
    for body in found:
        # A pure addition: no #else/#elif arm at the block's own level.
        depth = 0
        for line in body.splitlines():
            word = line.strip()
            if word.startswith("#if"):
                depth += 1
            elif word.startswith("#endif"):
                depth -= 1
            elif word.startswith(("#else", "#elif")):
                assert depth > 0, unit
    assert hashlib.sha256(stripped.encode("utf-8")).hexdigest() == digest, unit


@pytest.mark.parametrize("unit", sorted(UNITS))
def test_every_block_is_the_long_step_move_next_to_the_long_step_branch(unit):
    """Each block makes WRF's dt > 120 s move (riming into rain's collection
    of cloud, the riming rates zeroed) next to the stock branch: just before
    it, or (the aerosol v4.6.1 body) just after the shared frozen block whose
    last statement it is, so with the define on the branch moves only zeros."""
    text = (KERNELS / unit).read_text(encoding="utf-8")
    bodies, _ = _split_blocks(text, DEFINE)
    rain = r"(L(->|\.)prr_rcw|prr_rcw(\[[^;=]*\])?|rain_cloud_rate)"
    snow = r"(L(->|\.)prs_scw|prs_scw(\[[^;=]*\])?|snow_cloud_rate)"
    graupel = r"(L(->|\.)prg_gcw|prg_gcw(\[[^;=]*\])?|graupel_cloud_rate)"
    for body in bodies:
        compact = re.sub(r"\s+", "", "\n".join(
            line for line in body.splitlines() if not line.strip().startswith("//")))
        assert re.search(rain + r"(\+=|=)", compact), (unit, body)
        assert re.search(snow + r"=0\.(0f?|f|);", compact), (unit, body)
        assert re.search(graupel + r"=0\.(0f?|f|);", compact), (unit, body)
    starts = [m.start() for m in re.finditer("#ifdef " + DEFINE, text)]
    for start in starts:
        before = text[:start].rstrip().splitlines()[-1]
        after = text[start:]
        after = after[after.index("#endif"):]
        branch = re.search(r"if\s*\(\(?dt\s*>\s*120\.(0f|f)\)?\)", after)
        between = after[:branch.start()] if branch else ""
        follows_branch = all(line.strip() in ("", "#endif") or line.startswith("// source:")
                             for line in between.splitlines())
        follows_block = before.strip() == "thompson_aa_wrf_frozen_block(&L, dt, odts, T);"
        assert follows_branch or follows_block, (unit, before, between[:200])


def test_the_hail_image_drops_the_rime_volume_with_the_mass():
    text = (KERNELS / "thompson_aerosol_warm.cu").read_text(encoding="utf-8")
    bodies, _ = _split_blocks(text, DEFINE)
    hail = [body for body in bodies if "#if defined(THOMPSON_AA_HAIL)" in body]
    assert len(hail) == 1 and "hail_collect.pbg_gcw = 0.0;" in hail[0]


def test_the_generated_column_block_is_the_translator_s():
    sys.path.insert(0, str(ROOT / "tools" / "thompson_generation_oracle"))
    try:
        import translate
    finally:
        sys.path.pop(0)
    text = (KERNELS / "thompson_column_generated.cuh").read_text(encoding="utf-8")
    assert "// woof RunConfig.thompson_warm_rime_to_rain (FQ26)\n" in text
    assert translate.WARM_RIME_BRANCH == "if (dt .gt. 120.) then"
    assert translate.WARM_RIME_TO_RAIN.startswith("prr_rcw(k)=prr_rcw(k)+prs_scw(k)+prg_gcw(k)")


@pytest.mark.parametrize("closure,rime", [(False, False), (True, False),
                                          (False, True), (True, True)])
def test_thompson_py_compiles_the_defines_only_when_asked(monkeypatch, closure, rime):
    from woof.core import kernels, thompson
    calls = []
    monkeypatch.setattr(thompson, "get_kernel",
                        lambda module, func: calls.append((module, func, ())))
    monkeypatch.setattr(kernels, "get_kernel_int_defines",
                        lambda module, func, defines: calls.append((module, func, defines)))
    thompson._closure_kernel("thompson_warm_frozen_source_network", closure, rime)
    want = ((thompson.RAIN_SNOW_CLOSURE_DEFINES if closure else ())
            + (thompson.WARM_RIME_TO_RAIN_DEFINES if rime else ()))
    assert calls == [("thompson", "thompson_warm_frozen_source_network", want)]


def test_the_aerosol_launcher_adds_the_define_to_the_warm_unit_only(monkeypatch):
    from woof.core import thompson_aerosol_launch as launch
    calls = []
    monkeypatch.setattr(launch, "get_kernel_int_defines",
                        lambda module, func, defines: calls.append((module, defines)))
    monkeypatch.setattr(launch, "get_kernel",
                        lambda module, func: calls.append((module, ())))
    monkeypatch.delenv("WOOF_THOMPSON_F32", raising=False)
    with launch.rain_snow_closure_scope(False), launch.lamc_updated_rc_scope(False), \
            launch.warm_rime_to_rain_scope(True):
        launch.aerosol_kernel("thompson_aerosol_warm", "thompson_aa_warm_source_network")
        launch.aerosol_kernel("thompson_aerosol_cold", "thompson_aa_cold_network")
    assert calls == [("thompson_aerosol_warm", (("THOMPSON_WARM_RIME_TO_RAIN", 1),)),
                     ("thompson_aerosol_cold", ())]
    assert "THOMPSON_WARM_RIME_TO_RAIN=1" in launch.hail_variant_tag(False, False, True)
    assert launch.hail_variant_tag(True, True) == \
        "[THOMPSON_AA_HAIL=1,THOMPSON_RAIN_SNOW_CLOSURE=1,THOMPSON_LAMC_UPDATED_RC=1]"


# --- the device: no Lf cooling for water that never froze -------------------

def _melting_column(cp, rime: bool, mp: int = 8,
                    temps=(276.0, 275.0, 274.0, 273.5), calls: int = 1,
                    dt: float = 10.0):
    """A saturated melting-layer column (273.5-276 K) holding cloud water and
    snow, so snow collects cloud water above 0 C and rain does not
    evaporate; ``calls`` Thompson calls at dt = 10 s with the key ``rime``
    (every other correction at its correct-mode default).  Returns the
    species, theta and the last call's surface precipitation.  ``dt`` is the
    microphysics step."""
    from woof.core import constants
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.physics import initialize_physics
    from woof.core.state import init_theta_perturbation

    cfg = RunConfig(nx=16, ny=12, nz=4, dx=1000., dy=1000., ztop=4000.,
                    dt=dt, run_seconds=12 * dt, time_step_sound=4,
                    moist=True, mp_physics=mp, **{KEY: rime})
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: np.full_like(z, 300.),
                           p_surf=cfg.p_surf, ztop=cfg.ztop)
    state = init_theta_perturbation(
        cfg, coord, base, lambda x, z: np.zeros((cfg.nz, 1, 1)))
    p = np.asarray([90000., 88000., 86000., 84000.], np.float32)
    t = np.asarray(temps, np.float32)
    exner = (1.0e5 / p) ** np.float32(constants.RD / constants.CP)
    theta = t * exner
    state.thb.fill(0.)
    state.thp[...] = cp.asarray(theta)[:, None, None]
    state.p[...] = cp.asarray(p)[:, None, None]
    state.php.fill(0.)
    state.w.fill(0.)
    z = np.arange(cfg.nz + 1, dtype=np.float32) * np.float32(1000.)
    state.phb[...] = cp.asarray(z * np.float32(constants.G)).reshape(state.phb.shape)
    values = {"qc": 1.0e-3, "qr": 1.0e-5, "qi": 0.0, "qs": 2.0e-3,
              "qg": 0.0, "nr": 2.0e3, "ni": 0.0}
    for name, value in values.items():
        getattr(state, name)[...] = np.float32(value)
    # Saturated over water (Bolton), so the rain the correction adds does
    # not evaporate and the only heat difference is the melting.
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    state.qv[...] = cp.asarray((0.622 * es / (p - es)).astype(np.float32))[:, None, None]
    initialize_physics(state, cfg, landmask=1.)
    if mp in (28, 38):
        # Droplets as mp=8's fixed population (1e8 m-3 at about 1 kg m-3),
        # large enough (mvd > D0c) that snow collects them.
        state.nc[...] = np.float32(1.0e8)
    from woof.core import microphysics
    for _ in range(calls):
        if mp in (28, 38):
            from woof.core.microphysics_aerosol import _apply_thompson_aerosol
            result = _apply_thompson_aerosol(state, cfg, cfg.dt)
        else:
            result = microphysics._apply_thompson(state, cfg, cfg.dt)
    cp.cuda.Stream.null.synchronize()
    out = {n: cp.asnumpy(getattr(state, n))[:, 0, 0].astype(np.float64)
           for n in ("qv", "qc", "qr", "qi", "qs", "qg")}
    # thb was zeroed above, so the full theta is thp.
    out["theta"] = cp.asnumpy(state.thp)[:, 0, 0].astype(np.float64)
    out["precip_mm"] = sum(float(cp.asnumpy(getattr(result, f))[0, 0])
                           for f in ("rainncv", "snowncv", "graupelncv"))
    return out


@pytest.mark.gpu
@pytest.mark.parametrize("mp", [8, 28])
def test_the_collected_water_is_rain_not_snow(mp):
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("device verification needs CUDA")
    stock = _melting_column(cp, False, mp=mp)
    fixed = _melting_column(cp, True, mp=mp)
    # What snow collected above 0 C is rain (in the column or at the
    # ground), not snow; cloud water is collected alike.
    assert (fixed["qs"] <= stock["qs"]).all()
    assert fixed["qs"].sum() < stock["qs"].sum(), "snow never collected cloud water"
    assert np.array_equal(fixed["qc"], stock["qc"])
    assert fixed["qr"].sum() + fixed["precip_mm"] > stock["qr"].sum() + stock["precip_mm"]


@pytest.mark.gpu
@pytest.mark.parametrize("mp", [8, 28])
def test_past_120_s_the_correction_is_wrf_s_own_branch_word_for_word(mp):
    """WRF takes the same move itself when dt > 120 s, so there the key
    moves zeros: on and off give the same words."""
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("device verification needs CUDA")
    stock = _melting_column(cp, False, mp=mp, dt=150.0)
    fixed = _melting_column(cp, True, mp=mp, dt=150.0)
    for name in stock:
        assert np.array_equal(np.asarray(stock[name]), np.asarray(fixed[name])), name
