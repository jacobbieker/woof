"""Finding FQ26 (RunConfig.thompson_warm_rime_to_rain) on RCON (mp_physics = 29).

RCON carries Thompson's warm-rime branch (module_mp_rcon.F:2879-2883) and repairs the same fault with its own twin: its
closed water charges cloud water rimed at or above 0 C its heat of fusion, so the melting that follows is balanced.  The
key switches that twin: on in correct mode (RCON's default words, unchanged), left out where FQ26 is skipped, as exact
mode leaves it out.

THE BREAKAGE THIS PREVENTS: ``--physics-correct-skip FQ26`` said it ran WRF's warm rime, but RCON kept its repair; and an
RCON nest under a Thompson parent had the key written false, which would have dropped the repair by default.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
HEAT = "#if defined(RCON_CLOSED_WATER) && !defined(RCON_WARM_RIME_AS_WRF)"


def _cfg(**options):
    from woof.config import RunConfig
    return RunConfig(nx=4, ny=4, nz=10, dx=3000.0, dy=3000.0, dt=18.0, ztop=20000.0, run_seconds=60.0,
                     moist=True, mp_physics=29, **options)


def test_fq26_lists_rcon_as_repaired_by_its_twin():
    from woof import correct_mode, quirk_corrections
    (fq26,) = [c for c in correct_mode.CORRECTIONS if c.finding == "FQ26"]
    assert 29 in dict(fq26.carriers)["mp_physics"]
    assert "RCON" in fq26.summary
    assert 29 in correct_mode.KEY_SCOPE["thompson_warm_rime_to_rain"][1]
    assert "29" in quirk_corrections.BY_KEY["thompson_warm_rime_to_rain"].scheme


def test_the_skip_and_exact_mode_leave_rcons_twin_out(monkeypatch):
    from woof import physics_repairs
    from woof.core import rcon
    from woof.quirk_corrections import run_reads
    monkeypatch.setattr(physics_repairs, "repairs_on", lambda: True)
    on, skipped = _cfg(), _cfg(thompson_warm_rime_to_rain=False)
    assert run_reads(on, "thompson_warm_rime_to_rain") and not rcon.warm_rime_as_wrf(on)
    assert rcon.warm_rime_as_wrf(skipped)
    # exact mode: RCON_CLOSED_WATER is not compiled at all, so no second define
    monkeypatch.setattr(physics_repairs, "repairs_on", lambda: False)
    assert not rcon.warm_rime_as_wrf(skipped)


def test_the_twin_is_the_one_statement_the_define_removes():
    from tools.rcon_wrf471_oracle import translate
    from woof.core.kernels import module_source_int_defines
    from woof.core.rcon import WARM_RIME_AS_WRF_DEFINES
    header = (ROOT / "woof/core/kernels/rcon_generated.cuh").read_text()
    assert header.count(HEAT) == 1 and translate.WARM_RIME_AS_WRF == WARM_RIME_AS_WRF_DEFINES[0][0]
    body = header.split(HEAT, 1)[1].split("#endif", 1)[0]
    assert body.count("tten[0+(k-(kts))*(1)] = ") == 1 and "(prs_scw+prg_gcw)" in body
    assert "#define RCON_WARM_RIME_AS_WRF 1" in module_source_int_defines("rcon", WARM_RIME_AS_WRF_DEFINES)


def warm_rime_columns(monkeypatch, **options):
    """One 18 s RCON call on the built columns with cloud water, snow and graupel together above 0 C (the warm rime
    FQ26 is about): every array it leaves, in float64."""
    import cupy as cp
    from test_microphysics_fast_columns_gpu import start
    from woof.core import microphysics
    state, cfg, held = start(29, **options)
    warm = (state.thp + 300.0) * (state.p / 1e5) ** (287.0 / 1004.0) > 275.0
    for name, value in (("qc", 1e-3), ("qs", 5e-4), ("qg", 5e-4)):
        getattr(state, name)[...] = cp.where(warm, cp.float32(value), getattr(state, name))
    microphysics.apply(state, cfg, 18.0)
    return {name: cp.asnumpy(getattr(state, name)).astype(np.float64) for name in held}


@requires_gpu
def test_on_cuda_the_skip_changes_only_rcons_warm_rime_heat(monkeypatch):
    """Default (correct mode) against FQ26 skipped: the skip leaves the heat of fusion out, so the warm rimed levels
    are colder."""
    from fast_form_columns import forget_compiled
    from test_microphysics_fast_columns_gpu import _rcon_table
    from woof import numerics
    _rcon_table()
    # the repairs compile outside strict numerics only (the suite's conftest runs strict)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    forget_compiled()
    on = warm_rime_columns(monkeypatch)
    skipped = warm_rime_columns(monkeypatch, thompson_warm_rime_to_rain=False)
    differ = on["thp"] != skipped["thp"]
    assert differ.any(), "no warm rime in the columns"
    assert (skipped["thp"][differ] < on["thp"][differ]).mean() > 0.9
