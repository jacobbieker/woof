"""woof.hex.flood.local_inertial on CUDA and Metal: the NumPy reference's words in both modes and precisions.

The same fixture and comparison as tests/test_hex_flood_local_inertial_parity.py (the host lane).  The unit
compiles with one rounding per operation on every backend (``-DGPUWM_PREPARATION_IDENTITY=1``,
``--fmad=false``, ``--ftz=false``: binary64 soft-float on Metal in both numerics modes), so the words hold under
the production fast numerics as well as the battery's strict (one child process each).
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

import _numerics_child  # noqa: E402
from test_hex_flood_local_inertial_parity import (CASES, DTYPES, MODES, kwargs, load_case,  # noqa: E402
                                                  mismatches, run_device)

from woof.hex.flood import local_inertial as li  # noqa: E402


def _device():
    from woof import backend
    if backend.active() == "host":
        pytest.skip("a device backend (CUDA or Metal); the host lane: tests/test_hex_flood_local_inertial_parity.py")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CASES)
def test_kernel_is_the_reference_word_for_word_on_the_device(name, mode, dtype):
    _device()
    got, diag, case = run_device(name, mode, dtype)
    assert not mismatches(got, case, mode, dtype)
    assert diag == {"substeps": int(case[f"{mode}/{dtype}/substeps"]), "substep_limit_hit": 0}


def test_volume_and_outflow_are_deterministic_on_the_device():
    _device()
    case = load_case("draining_mound")
    words = []
    for _ in range(2):
        model = li.LocalInertial(case["dem"], **kwargs(case, "correct", "float32"))
        start = float(model.volume())
        for _ in range(int(case["steps"])):
            model.step(cp.asarray(case["source"].astype(np.float32)), float(case["dt"]))
        volume, outflow = model.volume(), model.outflow_volume()
        assert float(volume) + float(outflow) == pytest.approx(start, rel=1e-6)
        words.append((volume.get().view(np.uint64), outflow.get().view(np.uint64)))
    assert words[0] == words[1]


def test_the_substep_limit_stops_and_flags_the_step_on_the_device():
    _device()
    model = li.LocalInertial(np.zeros((2, 2)), initial_depth=np.full((2, 2), 1.0), dx=1.0, dy=1.0, manning_n=0.03,
                             max_substeps=3)
    model.step(None, 100.0)
    assert model.diagnostics() == {"substeps": 3, "substep_limit_hit": 1}


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_words_hold_under_each_numerics(numerics, exact):
    _device()
    _numerics_child.run(__file__, ["test_kernel_is_the_reference_word_for_word_on_the_device"], numerics, exact)
