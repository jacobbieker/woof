"""The idealised JU2003-style case on the anelastic leaf
(woof.verify.cases.anelastic_ju2003).  IDEALISED: not checked against the
JU2003 field data, which this repository does not carry.

Device: a small version keeps the walls shut, the tracer out of the
buildings and the tracer's mass equal to the release.  The full case
(``WOOF_ANELASTIC_BENCHMARKS=1``) also asks that the buildings widen and
dilute the plume against the same case without them.
"""
import json
import os

import pytest

from conftest import requires_gpu


@requires_gpu
@pytest.mark.gpu
def test_a_small_city_keeps_its_budgets():
    from woof.verify.cases import anelastic_ju2003 as ju
    r = ju.run(nx=32, ny=32, nz=20, dx=10.0, dt=0.25, spinup_s=10.0, release_s=20.0)
    for case in (r["city"], r["open"]):
        assert not case["nan"]
        assert abs(case["mass_ratio"] - 1.0) < 1e-4, case
    assert r["city"]["wall_flux_max"] == 0.0 and r["city"]["tracer_in_buildings"] == 0.0
    assert r["idealised"] and not r["field_data_checked"]
    print("JU2003SMALL", r["city"]["mass_ratio"], r["open"]["mass_ratio"])


@requires_gpu
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("WOOF_ANELASTIC_BENCHMARKS"),
                    reason="set WOOF_ANELASTIC_BENCHMARKS=1 for the idealised JU2003-style case")
def test_the_buildings_widen_and_dilute_the_plume():
    from woof.verify.cases import anelastic_ju2003 as ju
    r = ju.run()
    print("JU2003", json.dumps(r, default=float))
    city, open_ = r["city"], r["open"]
    assert abs(city["mass_ratio"] - 1.0) < 1e-3 and abs(open_["mass_ratio"] - 1.0) < 1e-3
    assert city["wall_flux_max"] == 0.0 and city["tracer_in_buildings"] == 0.0
    for d in ("100", "200"):
        c, o = city["arcs"][int(d)], open_["arcs"][int(d)]
        assert c["spread_m"] > o["spread_m"], (d, c, o)
