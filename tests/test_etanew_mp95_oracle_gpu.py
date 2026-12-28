"""Eta Ferrier (mp_physics=95) graded against WRF v4.6.1's own Fortran.

The reference is ``tools/etanew_wrf461_oracle``: byte-unmodified
``phys/module_mp_etanew.F`` built three ways on the oracle host (-O0, the
WRF scalar referee's flags, and WRF's own compiled object), all three
bitwise equal, run over 80 columns x 50 levels for 10 carried steps.  The
committed fixtures keep steps 1, 2 and 10 of every level, every surface
row, the restart vector and the digests of both saturation tables.

* strict (``GPUWM_WRF_EXACT=1``): every output field 0 ULP;
* default arithmetic: inside the stated per-field tolerance below, except in
  a counted few cells where strict arithmetic leaves it as well when the
  input moves by one rounding step;
* a one-bit change to one kernel constant (the air-density reference
  RHO0 of the rain fall-speed correction) must fail the comparison.

Each arm runs the port in a child process, because the arithmetic mode is
fixed when ``woof.wrf_exact`` is imported.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import cupy  # noqa: F401  -- device test module (tests/conftest.py)
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "data" / "oracles" / "etanew"
TOOL = ROOT / "tools" / "etanew_wrf461_oracle"

#: Default-arithmetic tolerance (NVRTC contracts multiply-adds; the
#: Fortran does not).  Measured on the oracle columns; see REPORT.
DEFAULT_MAX_REL = {
    "th": 1e-5, "qv": 1e-2, "qt": 1e-2, "qc": 1e-2, "qr": 1e-2,
    "qs": 1e-2, "f_ice": 1e-2, "f_rain": 1e-2, "f_rimef": 1e-2,
    "rainnc": 1e-2, "rainncv": 1e-2, "sr": 1e-2, "value": 1e-6,
}


def _compare_module():
    spec = importlib.util.spec_from_file_location(
        "compare_etanew", TOOL / "compare_etanew.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_port(out: Path, *extra: str, strict: bool = True, tool: str = "run_port.py") -> None:
    env = dict(os.environ)
    env["GPUWM_WRF_EXACT"] = env["WOOF_WRF_EXACT"] = "1" if strict else "0"
    # The battery pins strict numerics; what a user runs is fast.
    env["GPUWM_NUMERICS"] = env["WOOF_NUMERICS"] = "strict" if strict else "fast"
    for name in ("GPUWM_FMAD_OFF", "WOOF_FMAD_OFF"):
        env.pop(name, None)
    # WRF's words in either arithmetic: since 1.2.13 a correct run repairs the heat of melting ice (FERRIER_WET_ICE_HEAT).
    env["WOOF_PHYSICS_EXACT"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                       if p])
    subprocess.run(
        [sys.executable, str(TOOL / tool),
         str(FIXTURES / "columns_inputs.csv"), str(out), *extra],
        check=True, env=env, cwd=ROOT)


@requires_gpu
def test_strict_port_is_bitwise_equal_to_wrf(tmp_path):
    _run_port(tmp_path)
    ok, table = _compare_module().compare(
        FIXTURES, tmp_path, FIXTURES / "columns_inputs.csv", subset=True)
    bad = [row for row in table if row["differ"]]
    assert ok and not bad, bad


#: Values over their tolerance that the test below may excuse, of 110,400.
#: Measured in fast numerics on CUDA: 55, all of them trace condensate or
#: theta in 8 of the 80 columns.
MAX_EXCUSED = 60


def _outside_tolerance(tmp_path, *extra):
    """Fast numerics' values outside their tolerance: those strict arithmetic keeps inside it, and the number of the
    others (where strict leaves the tolerance too when the input moves by one rounding step)."""
    import numpy as np
    _run_port(tmp_path, *extra, strict=False)
    _run_port(tmp_path / "spread.npz", strict=True, tool="strict_spread.py")
    with np.load(tmp_path / "spread.npz") as z:
        spread = {n: z[n] for n in z.files}
    column = {int(c): j for j, c in enumerate(spread.pop("columns"))}
    load = _compare_module()._load
    excused, over, values = 0, [], 0
    for name in ("levels.csv", "surface.csv", "init.csv"):
        fields, ref = load(FIXTURES / name)
        got = load(tmp_path / name)[1]
        keys = sorted(ref)
        a, b = (np.stack([d[k] for k in keys]).view(np.float32).astype(np.float64) for d in (ref, got))
        assert np.isfinite(b[np.isfinite(a)]).all(), name
        top = np.maximum(np.abs(a), np.abs(b))
        rel = np.abs(a - b) / np.where(top > 0, top, 1.0)
        values += rel.size if name != "init.csv" else 0
        for i, j in np.argwhere(rel > np.array([DEFAULT_MAX_REL[f] for f in fields])):
            key, field = keys[i], fields[j]
            if name == "levels.csv" and spread[field][key[1] - 1, column[key[0]], key[2] - 1] > DEFAULT_MAX_REL[field]:
                excused += 1
            else:
                over.append((name, field, key, float(rel[i, j])))
    assert values == 110400
    return over, excused


@requires_gpu
def test_default_arithmetic_is_inside_the_stated_tolerance(tmp_path):
    """The excused cells sit on one of the scheme's thresholds: a fused multiply-add changes the branch taken there,
    and no formula is less accurate."""
    over, excused = _outside_tolerance(tmp_path)
    assert not over, over
    assert excused <= MAX_EXCUSED, excused


@requires_gpu
def test_a_wrong_constant_leaves_the_tolerance_in_default_arithmetic(tmp_path):
    """The excuse does not hide an error: RHO0 off by 5% is caught in the level values, the only ones that can be excused."""
    over, _ = _outside_tolerance(tmp_path, "--plant", "#define ETA_RHO0 1.194f=#define ETA_RHO0 1.254f")
    assert any(row[0] == "levels.csv" for row in over), over[:5]


@requires_gpu
def test_a_one_bit_constant_change_is_caught(tmp_path):
    _run_port(tmp_path, "--plant",
              "#define ETA_RHO0 1.194f=#define ETA_RHO0 0x1.31a9fep+0f")
    ok, table = _compare_module().compare(
        FIXTURES, tmp_path, FIXTURES / "columns_inputs.csv", subset=True)
    assert not ok
    assert any(row["differ"] for row in table if row["field"] == "qr")
