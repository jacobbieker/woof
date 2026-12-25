"""woof.hex.var VarQC families beside Huber: Andersson-Jarvinen and Student-t (opt-in)."""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from woof.hex.var import filters as fl
from woof.hex.var.obs import HexObsTerm
from tests.test_hex_var_h2c import _threedvar

Z = np.linspace(-9.0, 9.0, 73)


def _aj(a=0.05, d=4.0):
    return fl.varqc_options({"andersson_jarvinen": {"gross_error_probability": a, "half_width": d}})


def test_andersson_jarvinen_closed_forms():
    a, d = 0.05, 4.0
    q = _aj(a, d)
    gamma = a / (1 - a) * math.sqrt(2 * math.pi) / (2 * d)
    g = np.exp(-0.5 * Z * Z)
    assert np.max(np.abs(q.rho(Z) - (-np.log((g + gamma) / (1 + gamma))))) < 1e-13
    assert np.max(np.abs(q.weight(Z) - g / (g + gamma))) < 1e-13
    e = q.error(np.full(Z.size, 0.7), 0.7 * Z)
    assert np.max(np.abs(e - 0.7 / np.sqrt(g / (g + gamma)))) < 1e-10 * np.max(e)


def test_student_t_closed_forms():
    nu = 5.0
    q = fl.varqc_options({"student_t": {"nu": nu}})
    assert np.max(np.abs(q.rho(Z) - 0.5 * (nu + 1) * np.log(1 + Z * Z / nu))) < 1e-13
    assert np.max(np.abs(q.weight(Z) - (nu + 1) / (nu + Z * Z))) < 1e-13
    assert np.allclose(q.error(np.full(Z.size, 2.0), 2.0 * Z), 2.0 / np.sqrt((nu + 1) / (nu + Z * Z)), rtol=1e-14)


@pytest.mark.parametrize("opts", [{"andersson_jarvinen": {"gross_error_probability": 0.1, "half_width": 3.0}},
                                  {"student_t": {"nu": 3.0}}, {"huber": 1.5}])
def test_gradient_is_weight_times_z(opts):
    q = fl.varqc_options(opts)
    z = np.linspace(-6.0, 6.0, 41) + 0.013
    h = 1e-6
    fd = (q.rho(z + h) - q.rho(z - h)) / (2 * h)
    assert np.max(np.abs(fd - q.weight(z) * z)) < 1e-8
    # the reweighted quadratic about the state has this gradient: (z sigma / e^2) sigma = w z
    err = np.full(z.size, 0.4)
    e = q.error(err, err * z)
    assert np.max(np.abs(z * err * err / (e * e) - q.weight(z) * z)) < 1e-12


def test_zero_gross_error_probability_is_gaussian():
    q = _aj(0.0, 3.0)
    assert q.is_gaussian
    assert np.array_equal(q.rho(Z), 0.5 * Z * Z)
    assert np.array_equal(q.weight(Z), np.ones_like(Z))
    assert np.array_equal(q.error(np.full(Z.size, 0.3), 0.3 * Z), np.full(Z.size, 0.3))


def test_weight_floor_keeps_error_finite():
    q = _aj(0.5, 1.0)
    e = q.error(np.ones(1), np.array([1e4]))
    assert np.isfinite(e).all() and e[0] == pytest.approx(1.0 / math.sqrt(fl.VARQC_WEIGHT_FLOOR))


def test_large_nu_approaches_gaussian():
    q = fl.varqc_options({"student_t": {"nu": 1e9}})
    assert np.max(np.abs(q.rho(Z) - 0.5 * Z * Z)) < 1e-5
    assert np.max(np.abs(q.weight(Z) - 1.0)) < 1e-6


@pytest.mark.parametrize("bad", [
    {"huber": 1.0, "student_t": {"nu": 3}}, {"student_t": {"nu": 0}}, {"student_t": {"nu": -1}}, {"student_t": 3},
    {"student_t": {"nu": 3, "x": 1}}, {"student_t": {"nu": float("nan")}}, {"gauss": 1},
    {"andersson_jarvinen": {"gross_error_probability": 0.1}}, {"andersson_jarvinen": {"half_width": 2}},
    {"andersson_jarvinen": {"gross_error_probability": 1.0, "half_width": 2}},
    {"andersson_jarvinen": {"gross_error_probability": -0.1, "half_width": 2}},
    {"andersson_jarvinen": {"gross_error_probability": 0.1, "half_width": 0}},
    {"andersson_jarvinen": {"gross_error_probability": 0.1, "half_width": "x"}}, {}, 3.0,
])
def test_refusals(bad):
    with pytest.raises(fl.FilterRefusal):
        fl.varqc_options(bad)


def test_huber_parse_unchanged():
    assert fl.varqc_options({"huber": 2.0}).delta == 2.0 == fl.huber_options({"huber": 2.0})
    assert fl.varqc_options(None) is None
    with pytest.raises(fl.FilterRefusal):
        fl.varqc_options({"huber": -1})


# ---------------------------------------------------------------------------------------------
# in the obs term and the 3D-Var
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setup():
    import tests.test_hex_var_h2a as h2a

    geom = h2a.geom.__wrapped__()
    state = h2a.state.__wrapped__(geom)
    spaces = h2a.spaces.__wrapped__()
    return geom, state, spaces


def _with_gross_error(son, size=40.0):
    obs = copy.copy(son.obs)
    obs.groups = {g: dict(v) for g, v in son.obs.groups.items()}
    var = son.simulated[0]
    y = np.array(obs.groups["ObsValue"][var])
    y[0] = y[0] + size * np.asarray(obs.groups["ObsError"][var])[0]
    obs.groups["ObsValue"][var] = y
    return replace(son, obs=obs)


FAMILIES = {"andersson_jarvinen": {"andersson_jarvinen": {"gross_error_probability": 0.05, "half_width": 5.0}},
            "student_t": {"student_t": {"nu": 3.0}}}


def test_default_term_unchanged_and_gaussian_equivalent(setup):
    geom, state, spaces = setup
    son = spaces[0]
    plain = HexObsTerm(geom, state, [son])
    zero = HexObsTerm(geom, state, [replace(son, varqc=FAMILIES["andersson_jarvinen"])])
    gauss = HexObsTerm(geom, state, [replace(son, varqc={"andersson_jarvinen": {
        "gross_error_probability": 0.0, "half_width": 1.0}})])
    assert np.array_equal(plain.err, gauss.err) and plain.jo_nonlinear() == gauss.jo_nonlinear()
    assert zero.spaces[0].huber is None and zero.spaces[0].varqc is not None
    assert plain.spaces[0].varqc is None


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_threedvar_with_family_downweights_gross_error(setup, family):
    geom, state, spaces = setup
    son = _with_gross_error(spaces[0])
    ninner = (4, 4, 4)
    gauss = _threedvar(geom, state, [son]).run(ninner, tolerance=1e-8)
    robust = _threedvar(geom, state, [replace(son, varqc=FAMILIES[family])]).run(ninner, tolerance=1e-8)
    assert np.isfinite(robust.final.j) and all(np.isfinite(lp.evaluation.j) for lp in robust.loops)
    assert robust.final.j <= robust.loops[1].evaluation.j * (1 + 1e-9)    # the outer loops converge
    # the term about the final states: the injected observation carries less weight than Gaussian
    tg = HexObsTerm(geom, gauss.state, [son])
    tr = HexObsTerm(geom, robust.state, [replace(son, varqc=FAMILIES[family])])
    assert tr.err[0] > 5.0 * tr.err_obs[0] and tg.err[0] == tg.err_obs[0]
    # the analysis moved less toward the bad observation than the Gaussian one
    dg = abs(float(tg.d[0])) / tg.err_obs[0]
    dr = abs(float(tr.d[0])) / tr.err_obs[0]
    assert dr > dg
    # and the nonlinear Jo is below the Gaussian cost of the same departures
    assert robust.loops[0].evaluation.jo["sondes"] < gauss.loops[0].evaluation.jo["sondes"]
