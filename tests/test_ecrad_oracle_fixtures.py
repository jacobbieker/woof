"""The ecRad 1.8.0 oracle fixtures (tools/ecrad_oracle): provenance, shape and the recorded sha256.

The fixtures are the words WOOF's ecRad port is graded against: the standalone ecRad driver on 30 columns
(the OpenIFS SCM states of tests/data/openifs_scm_oracle in five cloud variants) with McICA, Tripleclouds,
SPARTACUS and ecCKD/Tripleclouds, and the gas and cloud optics ecRad hands its solvers.  This file checks
what holds before any port exists.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "ecrad_oracle"
DATA = ROOT / "tests" / "data" / "ecrad_oracle"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
CONFIGS = sorted(MANIFEST["configs"])
NCOL, NLEV = 30, 137


def _load(name):
    with np.load(DATA / name, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def test_the_manifest_pins_the_oracle_and_its_licences():
    commit = "16cdc96755b0c303b7fe8b76b647ee772314e4b6"
    assert commit in MANIFEST["oracle"] and commit in (TOOL / "build.sh").read_text()
    assert commit in (TOOL / "generate.py").read_text()
    licenses = ROOT / "licenses"
    assert "Apache License" in (licenses / "LICENSE-ecRad-Apache-2.0.txt").read_text()
    assert "ECMWF" in (licenses / "NOTICE-ECMWF-ecRad.txt").read_text()
    assert "Atmospheric" in (licenses / "LICENSE-AER-RRTMG-BSD-3-Clause-ecRad.txt").read_text()
    assert CONFIGS == ["ecckd_tripleclouds", "mcica", "spartacus", "tripleclouds"]
    assert MANIFEST["ported"] == ["mcica", "tripleclouds"]
    assert len(MANIFEST["columns"]) == NCOL


@pytest.mark.parametrize("name", sorted(MANIFEST["sha256"]))
def test_each_file_matches_its_recorded_sha256(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == MANIFEST["sha256"][name]


def test_inputs_are_finite_binary64_columns():
    d = _load("inputs.npz")
    assert d["in_pressure_hl"].shape == (NCOL, NLEV + 1) and d["in_q"].shape == (NCOL, NLEV)
    for k, a in d.items():
        assert a.dtype == np.float64 and np.all(np.isfinite(a)), k
    assert np.all(np.diff(d["in_pressure_hl"], axis=1) > 0)
    variants = [c["variant"] for c in MANIFEST["columns"]]
    clear = np.array([v == "clear" for v in variants])
    made = np.array([v in ("liquid", "ice", "mixed") for v in variants])
    assert not d["in_cloud_fraction"][clear].any() and d["in_cloud_fraction"][made].any(axis=1).all()


@pytest.mark.parametrize("config", CONFIGS)
def test_fluxes_are_finite_and_conserve_sense(config):
    d = _load(f"{config}.npz")
    i = _load("inputs.npz")
    for k in ("flux_up_lw", "flux_dn_lw", "flux_up_sw", "flux_dn_sw", "flux_dn_direct_sw"):
        a = d["out_" + k]
        assert a.dtype == np.float64 and a.shape == (NCOL, NLEV + 1) and np.all(np.isfinite(a)), k
        assert np.all(a >= 0.0), k
    night = i["in_cos_solar_zenith_angle"] == 0.0
    assert night.any() and not d["out_flux_dn_sw"][night].any()
    day = ~night
    toa = i["in_solar_irradiance"][0] * i["in_cos_solar_zenith_angle"][day]
    assert np.allclose(d["out_flux_dn_sw"][day, 0], toa, rtol=1e-12, atol=0.0)
    assert np.all(d["out_flux_dn_direct_sw"] <= d["out_flux_dn_sw"])
    # clouds cut the outgoing longwave of the cloudy variants relative to their clear twin
    variants = [c["variant"] for c in MANIFEST["columns"]]
    olr = d["out_flux_up_lw"][:, 0]
    for s in range(NCOL // 5):
        clear, mixed = 5 * s + variants[5 * s:5 * s + 5].index("clear"), 5 * s + 4
        assert olr[mixed] < olr[clear]


def test_optics_are_shared_by_the_ported_solvers_and_pinned_per_column():
    d = _load("optics.npz")
    cols = d["columns"]
    assert cols.tolist() == MANIFEST["optics"]["full_columns"] and cols.size == 10
    sha = MANIFEST["optics"]["sha256_per_column"]
    shapes = {"od_lw": (NLEV, 140), "planck_hl": (NLEV + 1, 140), "od_sw": (NLEV, 112), "ssa_sw": (NLEV, 112),
              "od_lw_cloud": (NLEV, 16), "od_sw_cloud": (NLEV, 14), "incoming_sw": (112,), "lw_emission": (140,)}
    for k, shape in shapes.items():
        a = d["opt_" + k]
        assert a.shape == (cols.size, *shape), k
    for k in sha:
        a = d["opt_" + k]
        assert len(sha[k]) == NCOL
        for j, c in enumerate(cols):
            assert hashlib.sha256(np.ascontiguousarray(a[j]).tobytes()).hexdigest() == sha[k][c], (k, c)
