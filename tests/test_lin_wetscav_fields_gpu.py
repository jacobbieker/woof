"""Purdue Lin's WRF-Chem wet-scavenging outputs (qlsink, precr, preci, precs, precg), against WRF v4.8.1.

``launch_lin(..., wet=planes)`` also writes the five arrays lin_et_al fills when a WRF-Chem build passes them
(phys/module_mp_lin.F); the chem_opt 9 wet scavenging reads them.  The fixture is
tools/lin_wrf481_wetscav_oracle (byte-unmodified WRF v4.8.1, gfortran -O0, glibc 2.39) on the 72 columns of the
v4.6.1 Lin oracle, whose state outputs v4.8.1 reproduces word for word.  Two claims:

* with or without the planes, every state and surface word is the same (the planes are outputs only);
* under ``GPUWM_WRF_EXACT=1`` every word of the five arrays is WRF's, as the Lin parity gate holds the state.

The fixture also holds WRF's words for the same columns with every zero input -0.0: amax1(0.0, q) keeps a -0.0
(gfortran returns the variable on equality), which WOOF's clamps now do too (lin_maxc), so the state and the fluxes
are WRF's there as well.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from test_lin_wrf461_parity import STATE_FIELDS, STRICT, SURFACE_FIELDS, WET_FIELDS, run_fixture_columns

FIXTURE = Path(__file__).parent / "data" / "oracles" / "lin" / "lin-wrf481-wetscav.npz"


def _fixture():
    return np.load(FIXTURE, allow_pickle=False)


def test_the_fixture_exercises_every_array():
    fx = _fixture()
    for name in WET_FIELDS:
        assert (fx[f"wet_{name}"] > 0).sum() > 500, name


@pytest.mark.gpu
@requires_gpu
def test_the_planes_change_no_other_word():
    fx = _fixture()
    plain = run_fixture_columns(fx)
    with_wet = run_fixture_columns(fx, wet=True)
    for name in STATE_FIELDS + SURFACE_FIELDS:
        assert plain[name].tobytes() == with_wet[name].tobytes(), name


@pytest.mark.gpu
@requires_gpu
@pytest.mark.skipif(not STRICT, reason="bitwise claims run under GPUWM_WRF_EXACT=1, as the Lin parity gate")
def test_the_planes_are_wrfs():
    fx = _fixture()
    got = run_fixture_columns(fx, wet=True)
    for name in WET_FIELDS:
        want = fx[f"wet_{name}"]
        bad = np.argwhere(got[name].view(np.uint32) != want.view(np.uint32))
        assert bad.size == 0, (name, bad[:6].tolist(), got[name][tuple(bad[:6].T)], want[tuple(bad[:6].T)])
    for name in STATE_FIELDS + SURFACE_FIELDS:
        assert got[name].tobytes() == fx[f"out_{name}"].tobytes(), name


def _signed_zero(fx):
    out = {k: fx[k] for k in fx.files}
    for k in fx.files:
        if k.startswith("in_") and fx[k].dtype == np.float32:
            out[k] = np.where(fx[k] == 0, np.float32(-0.0), fx[k])
    return out


@pytest.mark.gpu
@requires_gpu
@pytest.mark.skipif(not STRICT, reason="bitwise claims run under GPUWM_WRF_EXACT=1, as the Lin parity gate")
def test_signed_zero_inputs_are_wrfs():
    fx = _fixture()
    got = run_fixture_columns(_signed_zero(fx), wet=True)
    for name in STATE_FIELDS + SURFACE_FIELDS:
        assert got[name].tobytes() == fx[f"z_out_{name}"].tobytes(), name
    for name in WET_FIELDS:
        assert got[name].tobytes() == fx[f"z_wet_{name}"].tobytes(), name


@pytest.mark.gpu
@requires_gpu
@pytest.mark.skipif(not STRICT, reason="bitwise claims run under GPUWM_WRF_EXACT=1, as the Lin parity gate")
def test_the_default_lin_keeps_wrfs_zero_signs_in_exact_mode():
    """GPUWM_WRF_EXACT=1: the default Lin's clamps keep a -0.0 as WRF's do (woof.core.kernels._lin_clamps)."""
    fx = _fixture()
    got = run_fixture_columns(_signed_zero(fx))
    for name in STATE_FIELDS + SURFACE_FIELDS:
        assert got[name].tobytes() == fx[f"z_out_{name}"].tobytes(), name
