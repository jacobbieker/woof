"""ecRad's RRTMG-IFS gas optics (woof.core.ecrad.rrtm_gas_optics) word for word against ecRad 1.8.0.

The tables are built from ecRad's own sources on first use (woof.core.ecrad_tables) and must match, array
by array, the words ecRad's setup gives them (woof/core/ecrad_tables.json, from
tools/ecrad_oracle/dump_rrtm_tables.F90).  The gas optics then must land on every word ecRad hands its
solvers (tests/data/ecrad_oracle): in full on ten columns, and by sha256 per column on all thirty.  The
tables need ecRad's sources (fetched once, pinned): these tests run when they are cached or with
WOOF_NETWORK_TESTS=1.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import ecrad, ecrad_data, ecrad_tables

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "ecrad_oracle"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
OUT = ("od_lw", "planck_hl", "lw_emission", "od_sw", "ssa_sw", "incoming_sw")
_CACHED = all(ecrad_data.is_cached(p) for p in ecrad_tables.SOURCES + ("data/RADRRTM", "data/RADSRTM"))


def _load(name):
    with np.load(DATA / name, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _inputs():
    inp = _load("inputs.npz")
    opt = _load("optics.npz")
    i = {k[3:]: v for k, v in inp.items()}
    ncol, nlev = i["q"].shape
    gases = {"h2o": i["q"], "o3": i["o3_mmr"]}
    units = {"h2o": "mmr", "o3": "mmr"}
    for g in ("co2", "ch4", "n2o", "cfc11", "cfc12", "hcfc22", "ccl4"):
        gases[g] = np.full((ncol, nlev), i[f"{g}_vmr"][0])
        units[g] = "vmr"
    # ecRad's longwave albedo is 1 - the emissivity of the g-point's nearest interval: which of the two
    # intervals each g-point takes, read from the saved optics of the ten full columns
    e = i["lw_emissivity"]
    cols = opt["columns"]
    pick = np.stack([(1.0 - (1.0 - e[cols, j]))[:, None] == opt["opt_lw_emissivity"] for j in range(2)])
    index = np.argmax(pick, axis=0)
    assert (pick.any(axis=0)).all() and (index == index[0]).all()
    albedo = 1.0 - e[:, index[0]]
    return i, gases, units, albedo, opt


def _run(i, gases, units, albedo):
    return ecrad.rrtm_gas_optics(i["pressure_hl"], i["temperature_hl"], gases, units, i["skin_temperature"],
                                 i["cos_solar_zenith_angle"], albedo, solar_irradiance=float(i["solar_irradiance"][0]))


def test_gas_scale_factors_are_set_units():
    f = ecrad.gas_scale_factors({"h2o": "mmr", "co2": "vmr", "o3": "mmr"})
    assert f[ecrad.GASES.index("h2o")] == 1.0 and f[ecrad.GASES.index("o3")] == 1.0
    assert f[ecrad.GASES.index("co2")] == 1.0 * 44.011 / 28.970


def test_the_layout_names_every_table_the_kernel_binds():
    layout = json.loads(ecrad.RRTM_LAYOUT.read_text())
    pins = json.loads(ecrad_tables.MANIFEST.read_text())["arrays"]
    for e in layout:
        key = ecrad._table_key(e["name"])
        assert key in pins, (e["name"], key)
        assert int(np.prod(pins[key]["shape"] or [1])) == e["size"], key


@pytest.mark.network
@pytest.mark.skipif(not _CACHED and os.environ.get("WOOF_NETWORK_TESTS") != "1",
                    reason="needs ecRad 1.8.0's ifsrrtm sources (set WOOF_NETWORK_TESTS=1)")
def test_tables_built_from_the_sources_are_ecrads():
    built = ecrad_tables.build(lambda p: ecrad_data.path(p).read_bytes())
    assert ecrad_tables.check(built) == {}


def test_a_table_that_differs_is_named():
    pins = json.loads(ecrad_tables.MANIFEST.read_text())["arrays"]
    fake = {k: np.zeros(v["shape"] or (), np.float64 if v["kind"] == "real" else np.int32) for k, v in pins.items()}
    bad = ecrad_tables.check(fake)
    assert "YOERRTA1%ABSA" in bad and len(bad) > 200


@requires_gpu
@pytest.mark.network
@pytest.mark.skipif(not _CACHED and os.environ.get("WOOF_NETWORK_TESTS") != "1",
                    reason="needs ecRad 1.8.0's ifsrrtm sources (set WOOF_NETWORK_TESTS=1)")
def test_rrtm_gas_optics_word_for_word_against_ecrad():
    import cupy as cp
    i, gases, units, albedo, opt = _inputs()
    got = {k: cp.asnumpy(v) for k, v in _run(i, gases, units, albedo).items()}
    cols = opt["columns"]
    bad = {}
    for k in OUT:
        ref = opt["opt_" + k]
        n = int((got[k][cols].view(np.uint64) != ref.view(np.uint64)).sum())
        if n:
            bad[k] = n
    # every column, by sha256
    sha = MANIFEST["optics"]["sha256_per_column"]
    names = {"od_lw": "od_lw", "planck_hl": "planck_hl", "lw_emission": "lw_emission", "od_sw": "od_sw",
             "ssa_sw": "ssa_sw", "incoming_sw": "incoming_sw"}
    for k, key in names.items():
        for c in range(got[k].shape[0]):
            if hashlib.sha256(np.ascontiguousarray(got[k][c]).tobytes()).hexdigest() != sha[key][c]:
                bad.setdefault(k + "@columns", []).append(c)
    assert not bad, bad


def test_the_kernel_carries_the_aer_and_ecmwf_notices():
    head = "\n".join(ecrad.RRTM_KERNEL.read_text().splitlines()[:6])
    assert "AER" in head and "ECMWF" in head and "BSD" in head and "Apache" in head


def test_the_translation_regenerates_byte_for_byte():
    src = os.environ.get("WOOF_ECRAD_SOURCE")
    if not src:
        pytest.skip("set WOOF_ECRAD_SOURCE to an ecRad 1.8.0 tree to regenerate ecrad_rrtm.cu")
    r = subprocess.run([sys.executable, str(ROOT / "tools/ecrad_rrtm/transcribe_rrtm.py"), src, "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
