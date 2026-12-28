"""0.7.4: chemistry on a limited-area mesh runs.  The boundary series carries the weather scalars only, so the rows past
them (chemistry tracers) are specified and relaxed toward zero (clean-air inflow).  It was refused."""
from types import SimpleNamespace

import numpy as np

from woof.hex import chem_transport


class _Driving:
    def __init__(self):
        self.calls = 0

    def state_at(self, name, step_start, delta_t, out=None):
        self.calls += 1
        rows = 3 if name == "scalars" else 1
        return np.ones((rows, 2, 5), dtype=np.float32)

    def state_at_support(self, name, step_start, delta_t):
        raise AssertionError("the ring path must not run for zero-inflow rows")


def _driver(rows=5):
    regional = SimpleNamespace(driving=_Driving(), driven_scalars=3)
    atmosphere = SimpleNamespace(state=SimpleNamespace(scalars=np.zeros((rows, 2, 5), dtype=np.float32)))
    return SimpleNamespace(regional_v841=regional, atmosphere=atmosphere)


def test_rows_past_the_boundary_series_are_driven_by_zeros():
    """The rows get zeros and their own place among the runs the scalar kernels launch (FQ49)."""
    driver = _driver(rows=8)                # three driven, three the stream lacks, two tracers
    chem_transport.mark_zero_inflow(driver, count=2)
    regional = driver.regional_v841
    assert regional.driven_scalars == 5 and regional.scalar_segments == ((0, 0, 3), (6, 3, 2))
    values = regional.driving.state_at("scalars", None, 1.0)
    assert values.shape == (5, 2, 5) and np.all(values[:3] == 1.0) and np.all(values[3:] == 0.0)
    assert regional.driving.state_at("theta_m", None, 1.0).shape == (1, 2, 5)


def test_the_go_back_key_keeps_the_earlier_wrapper(capsys, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_CHEM_ROW_BOUNDARY", "0")
    driver = _driver()
    chem_transport.mark_zero_inflow(driver)
    regional = driver.regional_v841
    assert regional.driven_scalars == 5
    assert not hasattr(regional.driving, "state_at_support")   # the full-extent kernels run every row
    values = regional.driving.state_at("scalars", 0.0, 1.0)
    assert values.shape == (5, 2, 5) and np.all(values[:3] == 1.0) and np.all(values[3:] == 0.0)
    assert regional.driving.state_at("theta_m", 0.0, 1.0).shape == (1, 2, 5)   # other fields untouched
    out = np.empty((5, 2, 5), dtype=np.float32)
    assert regional.driving.state_at("scalars", 0.0, 1.0, out=out) is out and np.all(out[3:] == 0.0)
    assert "rows 4 to 5" in capsys.readouterr().out
    chem_transport.mark_zero_inflow(driver)   # twice is once
    assert regional.driving.state_at("scalars", 0.0, 1.0).shape == (5, 2, 5)


def test_a_run_with_no_rows_past_the_series_is_unchanged():
    driver = _driver(rows=3)
    inner = driver.regional_v841.driving
    chem_transport.mark_zero_inflow(driver)
    assert driver.regional_v841.driving is inner and driver.regional_v841.driven_scalars == 3
