"""woof.hex.var.desroziers: Desroziers diagnostics on hex obs terms (host numpy)."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from woof.da.var import desroziers as wd
from woof.hex.var import desroziers as hd
from woof.hex.var.obs import HexObsTerm
from tests.test_hex_var_h2c import _threedvar


class _Obs:
    def __init__(self, name, meta):
        self.name, self.meta = name, meta

    def has(self, group, variable):
        return group == "MetaData" and variable in self.meta

    def get(self, group, variable):
        return self.meta[variable]


def _toy(n, rng, *, simulated=("a", "b"), meta=None, sigma=0.5, name="toy"):
    """A HexObsTerm stand-in with n locations x len(simulated) variables (interleaved like the real one)."""

    nv = len(simulated)
    t = object.__new__(HexObsTerm)
    space = SimpleNamespace(name=name, simulated=tuple(simulated), size=n * nv, obs=_Obs(name, meta or {}),
                            yo=rng.standard_normal(n * nv))
    t.spaces, t.names, t.offsets = [space], [name], np.array([0, n * nv])
    t.d = rng.standard_normal(n * nv)
    t.err_obs = np.full(n * nv, sigma)
    t.err = t.err_obs
    t.mask = rng.uniform(size=n * nv) > 0.1
    return t


def test_classic_equals_flat_term():
    rng = np.random.default_rng(0)
    n = 50
    t = _toy(n, rng)
    t.err_obs = rng.uniform(0.3, 1.0, t.d.size)
    y = rng.standard_normal(t.d.size)
    rows = hd.classic(t, y)
    slots, mask, d, err, yy = [], [], [], [], []
    for j, v in enumerate(("a", "b")):
        idx = np.arange(j, n * 2, 2)
        slots.append(("toy", v, j * n, (j + 1) * n))
        mask.append(t.mask[idx]), d.append(t.d[idx]), err.append(t.err_obs[idx]), yy.append(y[idx])
    flat = SimpleNamespace(slots=slots, mask=np.concatenate(mask), d=np.concatenate(d), err=np.concatenate(err))
    ref = wd.classic(flat, np.concatenate(yy))
    assert set(rows) == {("toy", "a"), ("toy", "b")} == set(ref)
    for k, r in rows.items():
        for f, v in r.items():
            assert v == pytest.approx(ref[k][f], rel=1e-13, abs=1e-13) or (math.isnan(v) and math.isnan(ref[k][f]))


def test_grouping_by_station_and_channel():
    rng = np.random.default_rng(1)
    n = 60
    st = np.array([f"S{i % 3}" for i in range(n)])
    ch = np.arange(n) % 4 + 1
    t = _toy(n, rng, meta={"stationIdentification": st, "sensorChannelNumber": ch})
    y = rng.standard_normal(t.d.size)
    base = hd.classic(t, y)
    by_station = hd.classic(t, y, by="station")
    by_channel = hd.classic(t, y, by="channel")
    by_meta = hd.classic(t, y, by="MetaData/sensorChannelNumber")
    assert {k[2] for k in by_station} == {"S0", "S1", "S2"} and {k[2] for k in by_channel} == {1, 2, 3, 4}
    assert by_channel == by_meta
    for rows in (by_station, by_channel):
        for v in ("a", "b"):
            assert sum(r["n"] for k, r in rows.items() if k[1] == v) == base[("toy", v)]["n"]
    k = ("toy", "a", "S1")
    sel = (np.arange(n) % 3 == 1) & t.mask[0::2]
    omb = t.d[0::2][sel]
    assert by_station[k]["n"] == int(sel.sum())
    assert by_station[k]["omb2"] == pytest.approx(np.mean(omb * omb), rel=1e-13)
    assert by_station[k]["hbht_est"] == pytest.approx(np.mean(y[0::2][sel] * omb), rel=1e-13)


def test_refusals():
    rng = np.random.default_rng(2)
    t = _toy(8, rng)
    y = np.zeros(t.d.size)
    for by in ("channel", "station", "MetaData/nothing"):
        with pytest.raises(hd.DesroziersRefusal, match="toy"):
            hd.classic(t, y, by=by)
    with pytest.raises(hd.DesroziersRefusal, match="by="):
        hd.classic(t, y, by="level")
    with pytest.raises(hd.DesroziersRefusal, match="entries"):
        hd.classic(t, y[:-1])
    with pytest.raises(hd.DesroziersRefusal):
        hd.classic([], y)


def test_randomised_trace_matches_definition():
    rng = np.random.default_rng(3)
    n = 40
    t = _toy(n, rng, meta={"sensorChannelNumber": np.arange(n) % 2})
    z, yp_obs = hd.perturbation(t, seed=7)
    assert np.array_equal(np.isnan(z), ~t.mask)
    assert np.array_equal(yp_obs[t.mask], (t.spaces[0].yo + t.err_obs * z)[t.mask])
    assert np.array_equal(yp_obs[~t.mask], t.spaces[0].yo[~t.mask])
    assert np.array_equal(z, hd.perturbation(t, seed=7)[0], equal_nan=True)
    y = rng.standard_normal(t.d.size)
    y_pert = y + 0.3 * np.nan_to_num(z) * t.err_obs + 0.1 * rng.standard_normal(t.d.size)
    res = hd.randomised(t, y, y_pert, z, jb=2.5)
    for v, sl in (("a", slice(0, None, 2)), ("b", slice(1, None, 2))):
        m = t.mask[sl]
        tr = float(np.sum(((y_pert - y)[sl] * z[sl] / t.err_obs[sl])[m]))
        r = res.rows[("toy", v)]
        jo = 0.5 * float(np.sum(((t.d - y)[sl] ** 2 / t.err_obs[sl] ** 2)[m]))
        assert r["n"] == int(m.sum()) and r["trace"] == pytest.approx(tr, rel=1e-13)
        assert r["jo_expected"] == pytest.approx(0.5 * (m.sum() - tr), rel=1e-13)
        assert r["jo_actual"] == pytest.approx(jo, rel=1e-13)
        assert r["factor"] == pytest.approx(math.sqrt(jo / (0.5 * (m.sum() - tr))), rel=1e-13)
    tt = res.totals
    assert tt["total_obs"] == int(t.mask.sum()) and tt["j_actual"] == pytest.approx(tt["jo_actual"] + 2.5)
    assert tt["jo_expected"] == pytest.approx(sum(r["jo_expected"] for r in res.rows.values()))
    fine = hd.randomised(t, y, y_pert, z, by="channel")
    assert fine.totals["trace_total"] == pytest.approx(tt["trace_total"], rel=1e-13)
    assert "Total Jo factor" in hd.format_report(res) and "toy/a" in hd.format_report(fine).replace("[", "/")


def test_osse_toy_recovers_the_specified_errors():
    # H = I, x ~ N(0, B), y = x + eps, eps ~ N(0, R): the analysis is xa = K d, K = B / (B + R)
    rng = np.random.default_rng(11)
    n, B, R = 40000, 1.5, 0.5
    t = _toy(n, rng, simulated=("a",), sigma=math.sqrt(R))
    t.mask[:] = True
    t.d = rng.normal(0.0, math.sqrt(B), n) + rng.normal(0.0, math.sqrt(R), n)
    K = B / (B + R)
    y = K * t.d
    row = hd.classic(t, y)[("toy", "a")]
    assert row["ratio_o"] == pytest.approx(1.0, abs=0.03)
    assert row["ratio_b"] == pytest.approx(1.0, abs=0.03)
    # the perturbed analysis responds with K sigma z: the trace is K sum z^2 and the factor ~ 1
    z, yp = hd.perturbation(t, seed=5)
    y_pert = K * (t.d + (yp - t.spaces[0].yo))
    res = hd.randomised(t, y, y_pert, z)
    r = res.rows[("toy", "a")]
    assert r["trace"] == pytest.approx(K * float(np.sum(z * z)), rel=1e-9)
    assert r["factor"] == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------------------------------------
# on the hex 3-D-Var
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    import tests.test_hex_var_h2a as h2a

    geom = h2a.geom.__wrapped__()
    state = h2a.state.__wrapped__(geom)
    spaces = h2a.spaces.__wrapped__()
    return geom, state, spaces


def test_driver_randomised_run(setup):
    geom, state, spaces = setup
    son = spaces[0]
    n = son.obs.n_locs
    groups = {g: dict(v) for g, v in son.obs.groups.items()}
    groups["MetaData"]["stationIdentification"] = np.array([f"S{i % 5}" for i in range(n)])
    son = replace(son, obs=replace(son.obs, groups=groups))
    driver = _threedvar(geom, state, [son])
    out = hd.run_randomised(driver, (3,), seed=4, tolerance=1e-8)
    term = hd.background_term(driver)
    y = term.tl(hd.total_increment(out["result"]))
    ref = hd.classic(term, y)
    assert ref.keys() == out["classic"].keys()
    for k, row in ref.items():
        assert row == pytest.approx(out["classic"][k], nan_ok=True)
    nu = int(term.mask.sum())
    r = out["randomised"]
    assert r.totals["total_obs"] == nu and set(r.rows) == {("sondes", v) for v in son.simulated}
    assert np.isfinite(r.totals["jo_factor"]) and 0.0 < r.totals["trace_total"] < nu
    assert np.array_equal(np.isnan(out["z"]), ~term.mask)
    # the perturbed run really used sigma z: its first-loop departures differ by sigma z
    tp = hd.background_term(
        _threedvar(geom, state, hd.perturbed_spaces(term, [son], hd.perturbation(term, 4)[1])))
    assert np.allclose((term.d - tp.d)[term.mask], -(term.err_obs * out["z"])[term.mask], atol=1e-3 * np.abs(term.d).max())
    fine = hd.randomised(term, y, term.tl(hd.total_increment(out["perturbed"])), out["z"], by="station")
    assert {k[2] for k in fine.rows} == {f"S{i}" for i in range(5)}
    assert fine.totals["trace_total"] == pytest.approx(r.totals["trace_total"], rel=1e-9)
    with pytest.raises(hd.DesroziersRefusal, match="sensorChannelNumber"):
        hd.classic(term, y, by="channel")


def test_refusal_for_bad_key_shape():
    rng = np.random.default_rng(5)
    t = _toy(6, rng, meta={"sensorChannelNumber": np.ones((6, 2))})
    with pytest.raises(hd.DesroziersRefusal, match="1-D"):
        hd.classic(t, np.zeros(t.d.size), by="channel")
