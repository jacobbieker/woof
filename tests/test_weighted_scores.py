import numpy as np
import pytest

from woof.ensemble import weighted_scores as ws


def _case(n=7, shape=(5, 4), seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n,) + shape), rng.normal(size=shape)


def _brute_crps(x, y, w, fair):
    w = np.asarray(w) / np.sum(w)
    a = np.sum(w * np.abs(x - y))
    pair = np.sum(w[:, None] * w[None, :] * np.abs(x[:, None] - x[None, :]))
    return a - 0.5 * pair / ((1 - np.sum(w * w)) if fair else 1.0)


@pytest.mark.parametrize("fair", [False, True])
def test_weighted_crps_matches_the_double_sum(fair):
    x, y = _case()
    w = np.array([1, 2, 3, 1, 5, 2, 4.0])
    got = ws.crps(x, y, w, fair=fair)
    for idx in np.ndindex(y.shape):
        assert got[idx] == pytest.approx(_brute_crps(x[(slice(None),) + idx], y[idx], w, fair), rel=1e-12)


@pytest.mark.parametrize("fair", [False, True])
def test_equal_weights_reproduce_the_unweighted_words_exactly(fair):
    x, y = _case()
    base = ws.crps(x, y, None, fair=fair)
    assert np.array_equal(ws.crps(x, y, np.full(7, 3.0), fair=fair), base)
    n = 7
    pair = np.abs(x[:, None] - x[None]).sum((0, 1))
    assert base == pytest.approx(np.abs(x - y[None]).mean(0) - pair / (2 * n * ((n - 1) if fair else n)), rel=1e-12)
    assert np.array_equal(ws.variance(x, np.ones(7)), x.var(0, ddof=1))
    assert ws.consistency_factor(np.ones(7), 7) == np.sqrt(8 / 7)


def test_weighted_forms_collapse_to_equal_weights_in_the_limit():
    x, y = _case()
    near = np.full(7, 1.0) * (1 + 1e-13 * np.arange(7))
    assert ws.crps(x, y, near, fair=True) == pytest.approx(ws.crps(x, y, None, fair=True), rel=1e-9)
    assert ws.variance(x, near) == pytest.approx(x.var(0, ddof=1), rel=1e-9)


def test_pit_counts_mass_below_and_randomizes_ties():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    w = np.array([1.0, 1.0, 1.0, 5.0])
    assert ws.pit(x, np.array([3.5]), w)[0] == pytest.approx(3 / 8)
    assert ws.pit(x, np.array([0.0]), w)[0] == 0.0 and ws.pit(x, np.array([9.0]), w)[0] == 1.0
    tied = ws.pit(x, np.array([4.0]), w, seed=3)[0]
    assert 3 / 8 <= tied <= 1.0 and tied == ws.pit(x, np.array([4.0]), w, seed=3)[0]
    assert ws.pit(x, np.array([2.5]), None)[0] == 0.5


def test_a_calibrated_weighted_ensemble_has_a_flat_pit_and_unit_spread_skill():
    rng = np.random.default_rng(0)
    n, points = 12, 40000
    w = rng.uniform(0.2, 3.0, n)
    p = w / w.sum()
    # draw each truth and member from the same distribution; members carry masses p
    members = rng.normal(size=(n, points))
    obs = rng.normal(size=points)
    # resample: members are exchangeable draws, so the weighted PIT is not flat, but the weighted
    # one over a reweighted draw is: draw the truth from the weighted empirical law of fresh members
    index = rng.choice(n, size=points, p=p)
    obs = members[index, np.arange(points)]
    u = ws.pit(members, obs, w, seed=1)
    assert np.histogram(u, bins=10, range=(0, 1))[0].min() > 0.8 * points / 10
    mean = ws.weighted_mean(members, w)
    spread = np.sqrt(ws.variance(members, w).mean())
    rmse = np.sqrt(((obs - mean) ** 2).mean())
    assert spread * ws.consistency_factor(w, n) / rmse == pytest.approx(1.0, abs=0.2)


def test_refusals_and_receipt():
    x, y = _case()
    for bad in ([1.0] * 6, [1.0] * 6 + [0.0], [1.0] * 6 + [np.nan]):
        with pytest.raises(ValueError, match="one finite positive mass per member"):
            ws.crps(x, y, bad)
    equal = ws.receipt(None, 7)
    assert equal["weighting"] == "equal members" and equal["effective_members"] == 7
    unequal = ws.receipt([1, 1, 1, 1, 1, 1, 4], 7)
    assert unequal["weighting"] == "declared member masses" and unequal["effective_members"] < 7
