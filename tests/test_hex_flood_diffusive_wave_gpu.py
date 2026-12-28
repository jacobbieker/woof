"""woof.hex.flood.diffusive_wave on CUDA and Metal: the gfortran oracle's binary64 words at every node and step.

The same fixture and comparison as tests/test_hex_flood_diffusive_wave_parity.py (the host lane).  The unit
compiles with one rounding per operation on every backend (``-DGPUWM_PREPARATION_IDENTITY=1``,
``--fmad=false``: binary64 soft-float on Metal in both numerics modes), so the words hold under the
production fast numerics as well as the battery's strict (one child process each).
"""
from __future__ import annotations

import pytest

cp = pytest.importorskip("cupy")

import _numerics_child  # noqa: E402
from test_hex_flood_diffusive_wave_parity import CASES, mismatches, run_case  # noqa: E402


def _device():
    from woof import backend
    if backend.active() == "host":
        pytest.skip("a device backend (CUDA or Metal); the host lane: tests/test_hex_flood_diffusive_wave_parity.py")


@pytest.mark.parametrize("name", CASES)
def test_exact_mode_is_the_oracle_word_for_word_on_the_device(name):
    _device()
    got, case = run_case(name)
    assert not mismatches(got, case)


def test_correct_mode_equals_exact_where_no_correction_applies_on_the_device():
    _device()
    got, case = run_case("single", mode="correct")
    assert not mismatches(got, case)


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_words_hold_under_each_numerics(numerics, exact):
    _device()
    _numerics_child.run(__file__, ["test_exact_mode_is_the_oracle_word_for_word_on_the_device"], numerics, exact)
