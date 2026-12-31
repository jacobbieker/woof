"""The OpenIFS SCM oracle fixtures (tools/openifs_scm_oracle): provenance, shape and the recorded sha256.

The fixtures are the words WOOF's IFS column-physics lanes (GWD, SPP, ecRad, EDMF, HTESSEL/ECLand,
CLOUDSC, convection) will be graded against.  This file checks what holds before any port exists:
each case's .npz matches the sha256 recorded in the manifest, every array the manifest names is
there with the column's shape and finite binary64 words, and the per-process budgets are live
(radiation everywhere, convection in TWPICE).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "openifs_scm_oracle"
DATA = ROOT / "tests" / "data" / "openifs_scm_oracle"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
CASES = sorted(MANIFEST["cases"].items())


def test_the_manifest_pins_the_oracle_and_the_case_package():
    assert "91bac08fda7c75d984332f480a5f3babf5d47299" in MANIFEST["oracle"]
    assert "91bac08fda7c75d984332f480a5f3babf5d47299" in (TOOL / "build.sh").read_text()
    sha = MANIFEST["cases_source"]["sha256"]
    assert sha in (TOOL / "run_cases.sh").read_text()
    assert MANIFEST["cases_source"]["redistributed"] is False
    assert dict(CASES) == {"BOMEX": "bomex.npz", "TWPICE": "twpice.npz"}
    licenses = ROOT / "licenses"
    assert "Apache License" in (licenses / "LICENSE-OpenIFS-Apache-2.0.txt").read_text()
    assert "DDH and FULLPOS" in (licenses / "NOTICE-ECMWF-OpenIFS.txt").read_text()


@pytest.mark.parametrize("case,name", CASES)
def test_each_case_matches_its_recorded_sha256(case, name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == MANIFEST["sha256"][name]


@pytest.mark.parametrize("case,name", CASES)
def test_each_case_carries_every_named_array_on_the_column(case, name):
    records = len(MANIFEST["run"]["records"])
    levels = MANIFEST["run"]["levels"]
    with np.load(DATA / name, allow_pickle=False) as d:
        names = set(MANIFEST["state"]) | set(MANIFEST["budget"]) | set(MANIFEST["diagnostics"]) | {"time_s"}
        assert set(d.files) == names
        assert np.array_equal(d["time_s"], 450.0 * np.array(MANIFEST["run"]["records"]))
        for key in d.files:
            a = d[key]
            assert a.dtype == np.float64 and a.shape[0] == records and np.all(np.isfinite(a)), key
            if a.ndim == 2:
                assert a.shape[1] in (levels, levels + 1), key
        # IFS ordering: index 0 is the model top.
        p = d["pressure_f"]
        assert np.all(np.diff(p, axis=1) > 0) and 9.0e4 < p[0, -1] < 1.1e5
        # The budgets accumulate: radiation heats or cools every record, and more after two calls.
        rad = np.abs(d["budget_radiation_t"])
        assert rad[0].max() > 0 and rad[1].max() > rad[0].max()


def test_twpice_convects():
    with np.load(DATA / "twpice.npz", allow_pickle=False) as d:
        assert np.abs(d["budget_convection_t"][-1]).max() > 1.0
        assert d["conv_rain"][-1] > 0
