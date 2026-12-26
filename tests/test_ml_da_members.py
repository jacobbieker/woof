"""woof.ml_da_members: deterministic, opt-in ML-DA ensemble member construction (CPU, numpy and pandas)."""
import numpy as np
import pandas as pd
import pytest

from woof import ml_da_members as m


def _frame(n=400, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"time": pd.Timestamp("2026-11-05T07:00") + pd.to_timedelta(rng.integers(0, 3000, n), "s"),
                         "lat": rng.uniform(-60, 60, n), "lon": rng.uniform(0, 360, n),
                         "station": [f"S{i}" for i in range(n)], "class": "ADPSFC", "type": 181.0,
                         "pres": np.full(n, 100000.0, dtype="float32"),
                         "observation_t": rng.normal(285, 5, n).astype("float32")})


def test_plan_deterministic_and_independent_of_other_members():
    assert m.plan(7, [0, 1, 2]) == m.plan(7, [0, 1, 2])
    assert m.plan(7, [0, 2])[1]["seed"] == m.plan(7, [0, 1, 2])[2]["seed"]
    assert m.plan(7, [1])[0]["seed"] != m.plan(8, [1])[0]["seed"]
    with pytest.raises(ValueError):
        m.plan(-1, [1])


def test_member_observations_same_seed_same_members():
    f = _frame()
    a, ra = m.member_observations([f], ["adpsfc"], 2, base_seed=5, thin=0.5, perturb=1.0)
    b, rb = m.member_observations([f.sample(frac=1, random_state=0)], ["adpsfc"], 2, base_seed=5, thin=0.5,
                                  perturb=1.0)
    assert ra["counts"] == rb["counts"] and 0 < len(a[0]) < len(f)
    pd.testing.assert_frame_equal(a[0].sort_values("station").reset_index(drop=True),
                                  b[0].sort_values("station").reset_index(drop=True))
    c, _ = m.member_observations([f], ["adpsfc"], 3, base_seed=5, thin=0.5, perturb=1.0)
    assert len(c[0]) != len(a[0]) or not np.array_equal(c[0]["station"].values, a[0]["station"].values)


def test_control_member_unchanged():
    f = _frame()
    out, _ = m.member_observations([f], ["adpsfc"], 0, base_seed=5, thin=0.5, perturb=1.0)
    assert out[0] is f


def test_aida_background_member():
    assert [m.aida_background_member(k) for k in (0, 1, 49)] == [1, 2, 50]
    with pytest.raises(ValueError):
        m.aida_background_member(50)


def test_inflate_about_control():
    x0 = np.arange(6, dtype="float32").reshape(2, 3)
    x = x0 + 1
    np.testing.assert_array_equal(m.inflate(x, x0, 2.0, 1), x0 + np.float32(2.0) * (x - x0))
    assert m.inflate(x0, x0, 2.0, 0) is x0
    for bad in (1.0, 0.0, float("nan")):
        with pytest.raises(ValueError):
            m.inflate(x, x0, bad, 1)
