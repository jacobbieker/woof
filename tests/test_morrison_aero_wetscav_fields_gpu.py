"""Morrison two-moment with prescribed aerosol (mp_physics = 40): WRF-Chem's wet-scavenging outputs.

``launch_morrison_aero(..., wet=planes)`` runs the MA_WETSCAV variant of its three kernels, which also writes what the
wrapper fills when a WRF-Chem build passes QLSINK, PRECR, PRECI, PRECS and PRECG (:1147-1157 of
phys/module_mp_morr_two_moment_aero.F: C2PREC over the updated cloud water, the substeps' fallout on all but the top
level); the chem_opt 9 wet scavenging reads them.  The fixture is tools/morrison_aero_wrf481_wetscav_oracle
(byte-unmodified WRF v4.8.1, gfortran -O0, glibc 2.39) on the v4.6.1 oracle's 84 columns in its six configurations,
whose every other word v4.8.1 reproduces.  Two claims:

* with or without the planes, every other output word is the same (the variant only adds outputs);
* under ``GPUWM_WRF_EXACT=1`` every word of the five arrays, and every other output, is WRF's.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "morrison_aero_wrf461_oracle"))
import validate_morrison_aero_oracle as validator  # noqa: E402

FIXTURE = ROOT / "tests" / "data" / "oracles" / "morrison" / "aero-wrf481-wetscav.npz"
WET = ("qlsink", "precr", "preci", "precs", "precg")
TAGS = [tag for variant, tag in validator.FIXTURES if variant == "pinned"]
STRICT = os.environ.get("GPUWM_WRF_EXACT") == "1"


def test_the_fixture_exercises_every_array():
    fx = np.load(FIXTURE)
    for name in WET:
        assert sum(int((fx[f"{tag}_{name}"] > 0).sum()) for tag in TAGS) > 200, name


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("tag", TAGS)
def test_the_planes_change_no_other_word(tag):
    meta, inputs, _expected = validator.load_fixture("pinned", tag)
    plain = validator.run_port(meta, inputs)
    with_wet = validator.run_port(meta, inputs, wet=True)
    for name, value in plain.items():
        assert value.tobytes() == with_wet[name].tobytes(), name


@pytest.mark.gpu
@requires_gpu
@pytest.mark.skipif(not STRICT, reason="bitwise claims run under GPUWM_WRF_EXACT=1, as the mp40 oracle gate")
@pytest.mark.parametrize("tag", TAGS)
def test_the_planes_are_wrfs(tag):
    meta, inputs, expected = validator.load_fixture("pinned", tag)
    got = validator.run_port(meta, inputs, wet=True)
    fx = np.load(FIXTURE)
    for name in WET:
        want = fx[f"{tag}_{name}"]
        bad = np.argwhere(got[name].view(np.uint32) != want.view(np.uint32))
        assert bad.size == 0, (name, bad[:6].tolist(), got[name][tuple(bad[:6].T)], want[tuple(bad[:6].T)])
    report = validator.compare(expected, {k: v for k, v in got.items() if k not in WET})
    assert all(r["differ"] == 0 for r in report.values()), {k: r for k, r in report.items() if r["differ"]}
