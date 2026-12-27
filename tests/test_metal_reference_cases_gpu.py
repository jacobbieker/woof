"""NextGen CFE, SNICAR snow impurities, the vortex initialiser and hex potential intensity give CUDA's answers.

No other test compares these four between backends; their sources did not even translate to Metal until
tools/metal_translation_gate.py found them.  Inputs and CUDA's strict answers: data/metal_reference/cases.npz, written by
``GPUWM_NUMERICS=strict python -m tools.metal_reference_cases tests/data/metal_reference/cases.npz`` on CUDA.
"""
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from tools import metal_reference_cases as cases  # noqa: E402

REFERENCE = Path(__file__).parent / "data" / "metal_reference" / "cases.npz"
#: Largest difference allowed, relative to the field's own largest value.
TOLERANCE = {"cfe": 1.0e-12, "snicar": 5.0e-6, "vortex": 1.0e-11, "intensity": 1.0e-5}


def _device():
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 -- CuPy without a driver
        return False


@pytest.mark.skipif(not _device(), reason="no device")
@pytest.mark.parametrize("case", list(cases.CASES))
def test_the_backend_gives_the_cuda_answer(case):
    if case == "snicar":
        from woof.static.rust_bridge import unavailable_reason
        if reason := unavailable_reason():      # the snow tables come through this Rust library
            pytest.skip(reason)
    stored = np.load(REFERENCE)
    want = cases.split(stored, case, "out")
    have = cases.CASES[case][1](cases.split(stored, case, "in"))
    assert set(have) == set(want)
    for name, answer in want.items():
        got = have[name]
        if answer.dtype.kind in "iu":
            np.testing.assert_array_equal(got, answer, err_msg=name)
            continue
        np.testing.assert_array_equal(np.isfinite(got), np.isfinite(answer), err_msg=name)
        good = np.isfinite(answer)
        worst = np.abs(got[good].astype(np.float64) - answer[good]).max() / np.abs(answer[good]).max()
        assert worst <= TOLERANCE[case], (name, worst)
