"""The run-to-run determinism switch (woof/determinism.py; user decision 2026-12-13).

Unordered (fastest) routes are the default; ``WOOF_DETERMINISTIC=1`` selects
the ordered ones; exact and strict modes force it on; receipts record it; the battery
sets it.
"""

import pytest

from woof import determinism


def test_default_is_unordered_and_the_switch_selects_ordered():
    assert determinism.enabled({}) is False
    assert determinism.enabled({"WOOF_DETERMINISTIC": "0"}) is False
    assert determinism.enabled({"WOOF_DETERMINISTIC": "1"}) is True


@pytest.mark.parametrize("name,value", [("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
                                        ("WOOF_HEX_NUMERICS", "strict")])
def test_exact_and_strict_modes_imply_determinism(name, value):
    assert determinism.enabled({name: value}) is True
    assert determinism.enabled({name: value, "WOOF_DETERMINISTIC": "0"}) is True
    r = determinism.receipt({name: value, "WOOF_DETERMINISTIC": "0"})
    assert r == {"deterministic": True, "env": "WOOF_DETERMINISTIC", "forced_by": f"{name}={value}"}
    assert determinism.receipt({name: value, "WOOF_DETERMINISTIC": "1"})["forced_by"] is None
    assert determinism.enabled({"GPUWM_NUMERICS": "fast", "WOOF_HEX_NUMERICS": "fast"}) is False


def test_a_bad_value_is_refused_but_a_receipt_records_it():
    with pytest.raises(ValueError):
        determinism.enabled({"WOOF_DETERMINISTIC": "yes"})
    assert determinism.receipt({"WOOF_DETERMINISTIC": "yes"}) == {
        "deterministic": False, "env": "WOOF_DETERMINISTIC", "forced_by": None, "invalid_value": "yes"}


def test_receipts_record_it():
    # The numerics modes are read once per process, so this reads the battery's settings rather than
    # changing them (strict numerics and WOOF_DETERMINISTIC=1 here).
    from woof import numerics
    from woof.hex import numerics as hex_numerics
    expected = determinism.receipt()
    assert expected["deterministic"] is True
    assert numerics.receipt()["determinism"] == expected
    assert hex_numerics.receipt_block()["determinism"] == expected


def test_the_battery_sets_it():
    import os
    assert os.environ.get("WOOF_DETERMINISTIC") == "1"
