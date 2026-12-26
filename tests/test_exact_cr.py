"""exact-cr (``WOOF_EXACT_CR=1``): exact-mode physics with correctly rounded binary64 trig, opt-in.

THE BREAKAGES THESE PREVENT
---------------------------
1. exact-cr refusing something the glibc opt-in allows: every gate reads the trig through
   ``glibc239_gpu.route`` (no module reads the opt-in's variable itself), and the named refusals lift.
2. exact-cr passing for exact mode: a receipt says ``exact: False`` with its label; both opt-ins at once
   are refused by name.
3. exact-cr carrying LGPL text: what it prepends is the correctly rounded stand-ins.
4. exact-cr drifting from exact mode: every gated RKIND 8 fixture family runs under both, one process
   each, and the distance is held to ``tests/data/exact_cr_ulps.json``.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "tests/data/exact_cr_ulps.json"


@pytest.fixture
def exact_cr(monkeypatch):
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    monkeypatch.setenv("WOOF_EXACT_CR", "1")


def test_route_and_text(exact_cr):
    from woof.core import glibc239_gpu
    from woof.hex.mpas_ice import rkind
    assert glibc239_gpu.route() == glibc239_gpu.route(corrected=True) == rkind.trig64() == "cr"
    assert glibc239_gpu.header_text() == glibc239_gpu.cr_header_text() == rkind.r8_trig_prelude()
    assert "SINCOSTAB" not in glibc239_gpu.header_text()


@pytest.mark.parametrize("value, on", [("", False), ("0", False), ("1", True), ("on", True)])
def test_the_variable(monkeypatch, value, on):
    from woof.core import glibc239_gpu
    monkeypatch.setenv("WOOF_EXACT_CR", value)
    assert glibc239_gpu.cr_requested() is on


def test_a_bad_value_is_refused(monkeypatch):
    from woof.core import glibc239_gpu
    monkeypatch.setenv("WOOF_EXACT_CR", "yes please")
    with pytest.raises(ValueError, match="WOOF_EXACT_CR"):
        glibc239_gpu.cr_requested()


def test_both_opt_ins_are_refused_by_name(exact_cr, monkeypatch):
    from woof.core import glibc239_gpu
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    with pytest.raises(ValueError, match="WOOF_GLIBC239_LIBM64=1 and WOOF_EXACT_CR=1"):
        glibc239_gpu.route()


def test_receipts_say_not_word_exact(exact_cr):
    from woof import correct_mode
    from woof.core import glibc239_gpu
    from woof.hex import numerics
    block = {"variable": "WOOF_EXACT_CR", "label": glibc239_gpu.CR_LABEL, "exact": False}
    assert glibc239_gpu.receipt() == block
    assert "not word-exact" in glibc239_gpu.CR_LABEL
    assert correct_mode.run_receipt({})["exact_cr"] == block
    assert numerics.receipt_block()["exact_cr"] == block


def test_receipts_are_unchanged_without_it(monkeypatch):
    from woof import correct_mode
    from woof.core import glibc239_gpu
    from woof.hex import numerics
    monkeypatch.delenv("WOOF_EXACT_CR", raising=False)
    assert glibc239_gpu.receipt() is None
    assert "exact_cr" not in correct_mode.run_receipt({}) and "exact_cr" not in numerics.receipt_block()


def test_refusals_name_it(monkeypatch):
    from woof.hex.mpas_ice import rkind
    monkeypatch.delenv("WOOF_EXACT_CR", raising=False)
    assert "WOOF_EXACT_CR=1 (exact-cr)" in rkind.trig_refusal("x calls glibc's double sin")


def test_no_module_reads_the_opt_in_itself():
    """Every gate goes through route(), so exact-cr lifts exactly what the glibc opt-in lifts."""
    offenders = []
    for path in (ROOT / "woof").rglob("*.py"):
        if path.name == "glibc239_gpu.py":
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"glibc239_gpu\.enabled\(|environ[^\n]*GLIBC239_LIBM64|getenv\([^\n]*GLIBC239_LIBM64", text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_the_named_refusals_lift(exact_cr):
    from woof.hex.coupled import flux_atmocn_e3sm as flux, ocnalb_e3sm as alb
    from woof.hex.mpas_ocean import mesh_init_v842 as mi
    from woof.verify import mpas_ocean_deriv_two_oracle as d2, mpas_ocean_split_step_oracle as ss
    assert flux.trig_route(flux.FluxOptions(physics_mode="exact")) == "cr"
    assert alb.trig_route("exact") == "cr"
    assert mi.trig({"mesh:on_a_sphere": True, "config_physics_mode": "exact"}, "r8") == "glibc"
    assert all(d2.runs(case) for case in d2.cases("r8"))
    assert all(ss.runs(case) for case in ss.cases("r8"))


def _record(family, env, out):
    env = {**os.environ, **env, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"}
    env = {k: v for k, v in env.items() if v != ""}           # "" unsets
    run = subprocess.run([sys.executable, "-m", "woof.verify.exact_cr_gate", family, str(out)], env=env,
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]


def _families():
    return sorted(json.loads(PINS.read_text(encoding="utf-8"))["families"])


def test_every_family_is_pinned():
    from woof.verify import exact_cr_gate
    assert _families() == sorted(exact_cr_gate.FAMILIES)


@pytest.mark.gpu
@pytest.mark.slow
@requires_gpu
@pytest.mark.parametrize("family", _families())
def test_exact_cr_is_within_its_pinned_distance_of_exact_mode(family, tmp_path):
    from woof.core import glibc239_gpu
    from woof.verify import exact_cr_gate
    if not glibc239_gpu.header_path().is_file():
        pytest.skip("exact mode's words need the opt-in transcription, which this checkout lacks")
    _record(family, {"WOOF_GLIBC239_LIBM64": "1", "WOOF_EXACT_CR": ""}, tmp_path / "exact.npz")
    _record(family, {"WOOF_GLIBC239_LIBM64": "", "WOOF_EXACT_CR": "1"}, tmp_path / "cr.npz")
    got = exact_cr_gate.compare(exact_cr_gate.load(tmp_path / "exact.npz"), exact_cr_gate.load(tmp_path / "cr.npz"))
    pin = json.loads(PINS.read_text(encoding="utf-8"))["families"][family]
    assert got["words"] == pin["words"] > 0, got
    assert got["differing"] <= pin["differing"], got
    assert got["max_ulp"] <= pin["max_ulp"], got
    assert got["max_rel"] <= pin["max_rel"], got
    assert got.get("other_differing", 0) == 0, got
