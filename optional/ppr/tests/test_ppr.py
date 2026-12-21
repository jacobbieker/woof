"""The PPR add-on against PPR's own code and against E3SM steps built on it.

Run from a WOOF checkout, with WOOF_ENABLE_PPR=1 and WOOF_PPR_DIR naming this
add-on's directory: python -m pytest "$WOOF_PPR_DIR/tests"
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import columns  # noqa: E402
import steps  # noqa: E402

DIGESTS = dict(reversed(line.split()) for line in (HERE / "data" / "inputs.sha256").read_text().splitlines())


def _mismatches(got, want):
    """Words that differ; two NaNs agree whatever their bits."""
    got, want = np.ascontiguousarray(got), np.ascontiguousarray(want)
    return int(((got.view("u8") != want.view("u8")) & ~(np.isnan(got) & np.isnan(want))).sum())


def _remap(case):
    import cupy as cp
    import woof_ppr
    field = cp.asarray(case["data"].copy())
    woof_ppr.remap([field], *(cp.asarray(case[k]) for k in ("now", "new", "top", "bottom")), order=case["order"],
                   limiter=case["limiter"])
    return cp.asnumpy(field)


@pytest.mark.parametrize("name", columns.cases())
def test_columns_match_ppr_word_for_word(name):
    pytest.importorskip("cupy")
    case = columns.cases()[name]
    assert columns.input_digest(case) == DIGESTS[name]
    want = np.load(HERE / "data" / "columns.npz")[name]
    # PPR itself makes NaNs, and only in columns with a layer of no thickness
    empty = [(np.diff(x[t - 1:b + 1]) == 0).any() for x, t, b in zip(case["now"], case["top"], case["bottom"])]
    assert np.isfinite(want[~np.array(empty)]).all()
    assert _mismatches(_remap(case), want) == 0


def test_a_field_without_a_value_axis_and_the_levels_outside():
    pytest.importorskip("cupy")
    case = columns.cases()["order3_weno"]
    one = _remap({**case, "data": case["data"][:, :, 0].copy()})
    assert _mismatches(one, _remap(case)[:, :, 0]) == 0
    level = np.arange(1, columns.LEVELS + 1)
    outside = (level < case["top"][:, None]) | (level > case["bottom"][:, None])
    assert (one[outside] == case["data"][:, :, 0][outside]).all()


def test_what_ppr_does_not_offer_is_refused():
    cp = pytest.importorskip("cupy")
    import woof_ppr
    x, k = cp.zeros((2, 4)), cp.ones(2, cp.int32)
    for order, limiter in ((4, "weno"), (3, "other")):
        with pytest.raises(ValueError, match="not PPR's"):
            woof_ppr.remap([cp.zeros((2, 3))], x, x, k, k, order=order, limiter=limiter)
    with pytest.raises(ValueError, match="wrong shape"):
        woof_ppr.remap([cp.zeros((2, 4))], x, x, k, k, order=3, limiter="weno")


@pytest.mark.parametrize("case", steps.cases(), ids=lambda c: c["name"])
def test_e3sm_steps_match_word_for_word(case):
    pytest.importorskip("cupy")
    from woof.hex.mpas_ocean_e3sm import split_step
    from woof.verify import e3sm_ocean_split_step_oracle as oo
    assert oo.input_digest(case) == DIGESTS[case["name"]]
    data = np.load(HERE / "data" / "steps.npz")
    want = {k.split("/", 1)[1]: data[k] for k in data.files if k.startswith(case["name"] + "/")}
    assert len(want) > 15
    out = split_step.run_case(case)
    assert {k: oo.word_mismatches(out[k], v) for k, v in want.items() if oo.word_mismatches(out[k], v)} == {}
    # the remap moved the layers
    assert (out["state/layerThickness@2"] != out["state/layerThicknessLag@2"]).any()
