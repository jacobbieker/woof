"""The per-second sixth-order filter (correct-mode finding FQ20).

WRF's filter removes the fraction ``diff_6th_factor`` of a 2dx mode every
step (``diff_6th_coef = factor*0.015625/(2*dt)``), so its damping per second
goes as 1/dt.  ``RunConfig.diff_6th_rate_per_second`` (on in correct mode)
composes the factor over WRF's step guideline, 6 s per km
(woof.core.dycore.diff6_reference_dt), so the 2dx retention per second is
the same at every dt; off, the factor is WRF's word for word.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig


def _cfg(**kw):
    values = dict(nx=8, ny=8, nz=6, dx=10.0, dy=10.0, ztop=4000.0, dt=0.075,
                  run_seconds=0.0, diff_6th_opt=2, diff_6th_factor=0.06,
                  diff_6th_rate_per_second=True)
    values.update(kw)
    return RunConfig(**values)


def _factor(cfg):
    from woof.core.dycore import _clock_scaled_diff6_factor
    return _clock_scaled_diff6_factor(cfg)


def test_the_key_is_a_correct_mode_finding_on_by_default():
    assert RunConfig.__dataclass_fields__["diff_6th_rate_per_second"].default is \
        correct_mode.CORRECT_KEYS_DEFAULT
    finding = {c.finding: c for c in correct_mode.CORRECTIONS}["FQ20"]
    assert finding.keys == ("diff_6th_rate_per_second",)
    assert correct_mode.KEY_SCOPE["diff_6th_rate_per_second"] == ("diff_6th_opt", (1, 2))
    assert correct_mode.key_in_scope("diff_6th_rate_per_second", dict(diff_6th_opt=2))
    assert not correct_mode.key_in_scope("diff_6th_rate_per_second", dict(diff_6th_opt=0))


def test_off_is_wrfs_per_step_factor():
    for dt in (0.03, 0.075, 0.15, 7.5):
        assert _factor(_cfg(dt=dt, diff_6th_rate_per_second=False)) == 0.06


def test_on_holds_the_retention_per_second_at_the_guideline_steps():
    from woof.core.dycore import diff6_reference_dt
    ref = diff6_reference_dt(_cfg())
    assert ref == pytest.approx(0.06)
    # At the guideline step the factor is WRF's.
    assert _factor(_cfg(dt=float(np.float32(0.06)))) == pytest.approx(0.06, rel=1e-6)
    per_second = None
    for dt in (0.03, 0.075, 0.1, 0.15, 0.3):
        f = _factor(_cfg(dt=dt))
        rate = math.log1p(-f) / dt
        if per_second is None:
            per_second = rate
        assert rate == pytest.approx(per_second, rel=1e-12)
        # WRF's per-step factor damps as 1/dt; the corrected one does not.
        assert f == pytest.approx(1.0 - (1.0 - 0.06) ** (dt / ref), rel=1e-12)
    # A doubled step composes two guideline-like steps.
    f1, f2 = _factor(_cfg(dt=0.075)), _factor(_cfg(dt=0.15))
    assert (1.0 - f1) ** 2 == pytest.approx(1.0 - f2, rel=1e-12)


def test_the_reference_is_the_finer_spacing_and_overrides_the_clock_step():
    from woof.core.dycore import diff6_reference_dt
    assert diff6_reference_dt(_cfg(dx=3000.0, dy=2000.0)) == pytest.approx(12.0)
    # The compatibility integrator's clock step gives way to the per-second
    # rate: 8 x 7.5 s steps at 1 km compose six seconds' worth each.
    cfg = _cfg(dx=1000.0, dy=1000.0, dt=7.5, clock_dt=60.0)
    assert _factor(cfg) == pytest.approx(1.0 - 0.94 ** (7.5 / 6.0), rel=1e-12)
    wrf = replace(cfg, diff_6th_rate_per_second=False)
    assert _factor(wrf) == pytest.approx(1.0 - 0.94 ** (7.5 / 60.0), rel=1e-12)


def test_the_fork_forms_second_factor_and_the_numpy_mirror_follow():
    from woof.core.dycore import _diff6_factor
    from woof.verify.npref import np_clock_scaled_diff6_factor
    cfg = _cfg(dt=0.15, diff_6th_form="noaa_wrf39", diff_6th_factor2=0.12)
    assert _diff6_factor(cfg, "smag_rqv") == pytest.approx(1.0 - 0.88 ** 2.5, rel=1e-12)
    for dt in (0.075, 0.15):
        c = _cfg(dt=dt)
        assert np_clock_scaled_diff6_factor(c) == pytest.approx(_factor(c), rel=0, abs=1e-16)


def test_exact_mode_authors_it_off():
    assert correct_mode.resolve("exact").settings["diff_6th_rate_per_second"] is False
    correct = correct_mode.resolve("correct")
    assert "FQ20" in correct.applied
    assert correct.settings["diff_6th_rate_per_second"] is True
    assert correct_mode.resolve("correct", ("FQ20",)).settings["diff_6th_rate_per_second"] is False
