"""WRFDA's hydrometeor control variables, ``cloud_cv_options`` 2 and 3 (``woof/da/var``).

Synthetic: the control vector's layout, the dot-product test of ``U`` and of the hybrid's ``U``, the
gradient's Taylor test with observations of all five hydrometeors, the device tiers against the reference,
``da_transfer_xatowrf``'s update rule, the refusals, and that the option off (the default) leaves ``U`` alone.

Against WRFDA 4.8.1 (``WOOF_WRFDA481_CLOUD_DIR``, the oracle's run directory with ``cv3-*/`` from
``tools/wrfda_oracle/run_tutorial.sh``, see ``docs/dev/WRFDA-3DVAR-PLAN.md``): one pseudo observation of each
hydrometeor on a first guess with all five, a negative one with ``var_scaling8`` and ``len_scaling8``, and one
on the tutorial's own first guess (QCLOUD and QRAIN only); with option 2 (``cv2-*/``) the same on a
``be.dat`` with hydrometeor records; and the hybrid with ``alpha_hydrometeors`` (``ah3-*/``, ``run_hybrid.sh``
and ``run_4denvar.sh``).  ``J_0``, ``|g_0|`` and the final ``J`` to 1e-12
relative (binary32: 1e-6), every field of the analysis to one binary32 ulp of the largest first-guess or
analysed value.
"""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

from woof.da.var import be_dat as bd
from woof.da.var import reference as ref
from woof.da.var.be_dat import HYDRO_KEYS, BeConfig
from woof.da.var.cost import SparseObsTerm, VarCost, check_gradient

from test_var_be_dat import _synthetic
from test_var_transforms_reference import _xb

NX, NY, NZ = 13, 11, 6
KEYS = ("u", "v", "t", "q", "psfc", "p", "rho") + HYDRO_KEYS
CONFIG = BeConfig(cloud_cv_options=3, cloud_var_scaling=(1.0, 2.0, 0.5, 1.0, 3.0),
                  cloud_len_scaling=(1.0, 2.0, 1.5, 4.0, 1.0))


CONFIG2 = dataclasses.replace(CONFIG, cloud_cv_options=2, cloud_max_vert_var=(99.0, 60.0, 99.0, 90.0, 99.0))
both_options = pytest.mark.parametrize("config", [CONFIG, CONFIG2], ids=["option3", "option2"])


def _be(cloud=True):
    be = _synthetic(ni=NX, nj=NY, nk=NZ, nb2d=2, cv_options=5)
    if not cloud:
        return be
    other = [_synthetic(ni=NX, nj=NY, nk=NZ, nb2d=2, cv_options=5, seed=s) for s in (11, 12)]
    eigen = [dataclasses.replace(e, name=n, eval_glo=1e-7 * e.eval_glo, eval_loc=1e-7 * e.eval_loc)
             for n, e in zip(bd._HYDRO_NAMES, other[0].eigen + other[1].eigen)]
    return dataclasses.replace(be, hydro=tuple(eigen), rf_lengthscale_hydro=(
        other[0].rf_lengthscale + other[1].rf_lengthscale)[:5])


def _b(config=CONFIG):
    be = _be(config.cloud_cv_options == 2)
    return bd.setup_be_regional(be, ix=NX, jy=NY, kz=NZ, ds=60000.0, config=config)


def _background():
    return _xb(np.random.default_rng(5), NX, NY, NZ)


def _shape(k):
    return (NX, NY) if k == "psfc" else (NX, NY, NZ)


def _obs(b, xb, nobs=200, seed=3):
    """Random stencils on every increment, errors scaled to what ``U`` makes."""
    rng = np.random.default_rng(seed)
    kinds = np.array(("u", "t", "q") + HYDRO_KEYS)
    kind = rng.choice(kinds, nobs)
    shapes = {k: _shape(k) for k in KEYS}
    index = rng.integers(0, NX * NY * NZ, (nobs, 3))
    fields = np.repeat(kind[:, None], 3, axis=1).astype(object)
    w = rng.uniform(0.1, 1.0, (nobs, 3))
    u = VarCost.reference(b, xb, SparseObsTerm(shapes, fields, index, w, np.zeros(nobs), np.ones(nobs))).u
    y = SparseObsTerm(shapes, fields, index, w, np.zeros(nobs), np.ones(nobs)).tl(
        u.apply(rng.standard_normal(u.cv_size))["xa"])
    err = np.array([np.std(y[kind == k]) for k in kind])
    return SparseObsTerm(shapes, fields, index, w, y + err * rng.standard_normal(nobs), err)


def _dot(a, b):
    return sum(float(np.sum(a[k] * b[k])) for k in a)


# --------------------------------------------------------------- synthetic


def test_statistics_are_wrfdas_constants():
    b = _b()
    assert b.hydro_mz == (NZ,) * 5 and b.hydro_keys == HYDRO_KEYS and b.cloud_cv_options == 3
    assert [s.name for s in b.hydro] == ["qcloud", "qrain", "qice", "qsnow", "qgraup"]
    for s, var, length in zip(b.hydro, CONFIG.cloud_var_scaling, CONFIG.cloud_len_scaling):
        alpha, factor = ref.calculate_rf_factors(np.full(NZ, length * 60000.0 / 60000.0), b.rf_passes)
        np.testing.assert_array_equal(s.rf_alpha, alpha)
        np.testing.assert_allclose(s.val, np.broadcast_to(1.0e-3 * var * factor, (NY, NZ)), rtol=1e-15)


def test_option_off_leaves_u_alone():
    off, on = _b(BeConfig()), _b()
    assert off.hydro == () and off.hydro_keys == () and off.cloud_cv_options == 0
    xb = _background()
    n5 = NX * NY * sum(off.cv_mz)
    cv = np.random.default_rng(1).standard_normal(n5 + NX * NY * NZ * 5)
    a, c = ref.transform_u(cv[:n5], off, xb)["xa"], ref.transform_u(cv, on, xb)["xa"]
    assert set(c) - set(a) == set(HYDRO_KEYS)
    for k in a:   # and the hydrometeors have no balance with the rest
        np.testing.assert_array_equal(a[k], c[k])


@both_options
def test_u_adjoint(config):
    b, xb = _b(config), _background()
    rng = np.random.default_rng(5)
    u = VarCost.reference(b, xb, []).u
    v = rng.standard_normal(u.cv_size)
    xa = u.apply(v)["xa"]
    x = {k: rng.standard_normal(_shape(k)) / max(np.std(xa[k]), 1e-300) for k in KEYS}
    lhs, rhs = _dot(xa, x), float(v @ u.adjoint(x)["cv"])
    assert abs(lhs - rhs) <= 1e-13 * np.sqrt(_dot(xa, xa) * _dot(x, x))
    # each hydrometeor reaches its own block only
    start = NX * NY * np.cumsum((sum(b.cv_mz),) + tuple(b.hydro_mz))
    for i, k in enumerate(HYDRO_KEYS):
        g = u.adjoint({j: x[j] if j == k else np.zeros(_shape(j)) for j in KEYS})["cv"]
        assert np.any(g[start[i]: start[i + 1]])
        g[start[i]: start[i + 1]] = 0.0
        assert not np.any(g)


@both_options
def test_gradient_and_preconditioner(config):
    b, xb = _b(config), _background()
    cost = VarCost.reference(b, xb, _obs(b, xb))
    r = check_gradient(cost, np.random.default_rng(8).uniform(-0.5, 0.5, cost.cv_size))
    assert abs(r["best"] - 1.0) <= 1e-6
    assert sum(m * n for m, n in cost.u.precon_blocks) == cost.cv_size
    assert len(cost.u.precon_blocks) == 10


def _hybrid(je_factor, tier="reference", b=None, hydro=False):
    from woof.da.var import hybrid as hy

    b, xb = b or _b(), dict(_background(), ds=60000.0)
    rng = np.random.default_rng(4)
    scale = {k: float(f"{np.std(v):.3g}") for k, v in _increment(b, xb).items()}
    ep = hy.Ensemble.from_members({k: scale["psfc" if k == "ps" else k]
                                   * rng.standard_normal((3, NX, NY) if k == "ps" else (3, NX, NY, NZ))
                                   for k in hy.FIELDS + (HYDRO_KEYS if hydro else ())})
    config = hy.HybridConfig(je_factor=je_factor, alpha_corr_scale=300.0, alpha_vertloc_opt=0,
                             alpha_hydrometeors=hydro)
    return hy.hybrid_cost(b, xb, _obs(b, xb), ep, config, tier=tier)


def _increment(b, xb):
    u = VarCost.reference(b, xb, []).u
    return u.apply(np.random.default_rng(1).standard_normal(u.cv_size))["xa"]


@pytest.mark.parametrize("hydro", [False, True])
@pytest.mark.parametrize("je_factor", [2.0, 1.0])
def test_hybrid_u_adjoint(je_factor, hydro):
    cost = _hybrid(je_factor, hydro=hydro)
    u, rng = cost.u, np.random.default_rng(6)
    v = rng.standard_normal(u.cv_size)
    xa = u.apply(v)["xa"]
    x = {k: rng.standard_normal(_shape(k)) / max(np.std(xa[k]), 1.0e-6) for k in KEYS}
    lhs, rhs = _dot(xa, x), float(v @ u.adjoint(x)["cv"])
    assert abs(lhs - rhs) <= 1e-13 * np.sqrt(_dot(xa, xa) * _dot(x, x))
    # je_factor = 1 drops the static control variables, the hydrometeors' with them: alpha_hydrometeors' are left
    assert np.any(xa["qcw"]) == (je_factor > 1.0 or hydro)
    assert u.cv_size_jb == (NX * NY * (sum(u.b.cv_mz) + 5 * NZ) if je_factor > 1.0 else 0)


@requires_gpu
@both_options
@pytest.mark.parametrize("hybrid", ["", "hybrid", "alpha_hydrometeors"])
def test_oracle_tier_is_the_reference_word_for_word(hybrid, config):
    b, xb = _b(config), _background()
    if hybrid:
        hydro = hybrid == "alpha_hydrometeors"
        r, d = _hybrid(2.0, b=b, hydro=hydro), _hybrid(2.0, "oracle", b=b, hydro=hydro)
    else:
        r, d = VarCost.reference(b, xb, _obs(b, xb)), VarCost.device(b, xb, _obs(b, xb))
    v = np.random.default_rng(9).standard_normal(r.cv_size)
    (jr, gr), (jd, gd) = r.value_and_gradient(v), d.value_and_gradient(d.asarray(v))
    assert (jr.total, jr.jb, jr.jo) == (jd.total, jd.jb, jd.jo)
    np.testing.assert_array_equal(gr, gd.get())


@requires_gpu
@both_options
def test_production_tier_is_close(config):
    b, xb = _b(config), _background()
    r, d = VarCost.reference(b, xb, _obs(b, xb)), VarCost.device(b, xb, _obs(b, xb), "production")
    v = np.random.default_rng(9).standard_normal(r.cv_size)
    (jr, gr), (jd, gd) = r.value_and_gradient(v), d.value_and_gradient(d.asarray(v))
    assert abs(jd.total - jr.total) <= 1e-5 * jr.total
    assert np.linalg.norm(gd.get() - gr) <= 1e-5 * np.linalg.norm(gr)


def test_alpha_hydrometeors_increment_and_gradient():
    from woof.da.var import hybrid as hy

    cost, plain = _hybrid(2.0, hydro=True), _hybrid(2.0)
    v = np.random.default_rng(6).standard_normal(cost.cv_size)
    stages = cost.u.apply(v, stages=True)
    got, without = stages["xa"], plain.u.apply(v)["xa"]
    for k in KEYS[:7]:
        np.testing.assert_array_equal(got[k], without[k])
    alpha = stages["alpha_vp"]
    for k, e in zip(HYDRO_KEYS, cost.u.ep.hydro):
        want = without[k] + sum(alpha[..., n] * e[..., n] for n in range(3))
        np.testing.assert_allclose(got[k], want, rtol=1e-13, atol=1e-13 * np.abs(want).max())
    r = check_gradient(cost, np.random.default_rng(8).uniform(-0.5, 0.5, cost.cv_size))
    assert abs(r["best"] - 1.0) <= 1e-6
    # an ensemble with hydrometeors, the switch off: WRFDA does not read them
    ep = hy.Ensemble.from_perturbations({k: np.zeros((2, 3, 3) + ((4,) if k != "ps" else ()))
                                         for k in hy.FIELDS + HYDRO_KEYS})
    assert hy.HybridConfig(je_factor=2.0).ensemble(ep).hydro == () and len(ep.hydro) == 5


def test_ensemble_hydrometeor_files_round_trip(tmp_path):
    from woof.da.var import hybrid as hy

    rng = np.random.default_rng(3)
    perts = {k: rng.standard_normal((3, NX, NY) if k == "ps" else (3, NX, NY, NZ)) for k in hy.FIELDS + HYDRO_KEYS}
    for fmt, name, cast in ((1, "qgraup.e003", np.float64), (11, "QGRAUP.e003", np.float32)):
        hy.write_ep(tmp_path / str(fmt), perts, ep_format=fmt)
        assert (tmp_path / str(fmt) / name).is_file()
        back = hy.read_ep(tmp_path / str(fmt), 3, ep_format=fmt, shape=(NX, NY, NZ), hydrometeors=True)
        assert tuple(back) == hy.FIELDS + HYDRO_KEYS
        for k in perts:
            np.testing.assert_array_equal(back[k], perts[k].astype(cast))
        assert set(hy.read_ep(tmp_path / str(fmt), 3, ep_format=fmt)) == set(hy.FIELDS)
    (tmp_path / "1" / "qice.e002").unlink()
    with pytest.raises(FileNotFoundError, match="qice.e002"):
        hy.read_ep(tmp_path / "1", 3, hydrometeors=True)
    del perts["qci"]
    with pytest.raises(ValueError, match="needs all of"):
        hy.Ensemble.from_perturbations(perts)


def _envar(tier="reference", hydro=True):
    """4DEnVar with two slots, each its own ensemble, with hydrometeors (``alpha_hydrometeors``) or without."""
    from woof.da.var import envar4d as e4
    from woof.da.var import hybrid as hy

    b, xb = _b(), dict(_background(), ds=60000.0)
    scale = {k: float(f"{np.std(v):.3g}") for k, v in _increment(b, xb).items()}
    eps = []
    for seed in (4, 5):
        rng = np.random.default_rng(seed)
        eps.append(hy.Ensemble.from_members({k: scale["psfc" if k == "ps" else k] * rng.standard_normal(
            (3, NX, NY) if k == "ps" else (3, NX, NY, NZ)) for k in hy.FIELDS + (HYDRO_KEYS if hydro else ())}))
    config = hy.HybridConfig(je_factor=2.0, alpha_corr_scale=300.0, alpha_vertloc_opt=0,
                             alpha_hydrometeors=hydro, use_4denvar=True)
    term = e4.SlotObsTerm([_obs(b, xb, nobs=100, seed=s) for s in (3, 7)])
    return e4.envar_cost(b, xb, term, eps, config, tier=tier)


@pytest.mark.parametrize("hydro", [True, False])
def test_4denvar_slots_have_their_own_hydrometeors(hydro):
    cost, rng = _envar(hydro=hydro), np.random.default_rng(6)
    v, y = rng.standard_normal(cost.cv_size), rng.standard_normal(cost.term.size)
    (hv,) = cost.vtoy(v)
    lhs, rhs = float(hv @ y), float(v @ cost.vtoy_adj([y]))
    assert abs(lhs - rhs) <= 1e-12 * np.linalg.norm(hv) * np.linalg.norm(y)
    assert np.any(cost.slot_xa(v, 0)["qsn"]) and np.any(cost.slot_xa(v, 0)["t"] != cost.slot_xa(v, 1)["t"])
    assert np.any(cost.slot_xa(v, 0)["qsn"] != cost.slot_xa(v, 1)["qsn"]) == hydro
    r = check_gradient(cost, rng.uniform(-0.5, 0.5, cost.cv_size))
    assert abs(r["best"] - 1.0) <= 1e-6


@requires_gpu
def test_4denvar_oracle_tier_is_the_reference_word_for_word():
    r, d = _envar(), _envar("oracle")
    v = np.random.default_rng(9).standard_normal(r.cv_size)
    (jr, gr), (jd, gd) = r.value_and_gradient(v), d.value_and_gradient(d.asarray(v))
    assert (jr.total, jr.jb, jr.jo) == (jd.total, jd.jb, jd.jo)
    np.testing.assert_array_equal(gr, gd.get())


def test_option_2_reads_its_records_and_truncates(tmp_path):
    be = _be()
    bd.write_be_dat(tmp_path / "be.dat", be)
    with pytest.raises(bd.BeDatError):   # as WRFDA: the namelist, not the file, says what is there
        bd.read_be_dat(tmp_path / "be.dat")
    got = bd.read_be_dat(tmp_path / "be.dat", cloud_cv_options=2)
    for a, b in zip(got.hydro + got.eigen, be.hydro + be.eigen, strict=True):
        assert a.name == b.name
        for f in ("evec_glo", "eval_glo", "evec_loc", "eval_loc"):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))
    np.testing.assert_array_equal(got.rf_lengthscale_hydro, be.rf_lengthscale_hydro)
    bd.write_be_dat(tmp_path / "plain.dat", _be(False))
    with pytest.raises(bd.BeDatError, match="needs eigenvectors"):
        bd.read_be_dat(tmp_path / "plain.dat", cloud_cv_options=2)
    b = _b(CONFIG2)
    assert 0 < b.hydro_mz[1] < NZ and b.hydro_mz[2] == NZ
    e = be.hydro[2]   # vert_evalue = 1: the domain's eigenvalues
    s = b.hydro[2]
    factor = ref.calculate_rf_factors(be.rf_lengthscale_hydro[2] * 1.5, b.rf_passes)[1]
    np.testing.assert_allclose(s.val[0], np.sqrt(e.eval_glo) * 0.5 * factor, rtol=1e-12)


def test_analysis_update_goes_by_the_species_the_first_guess_has():
    from woof.da.var.analysis import HYDRO_FIELDS, FirstGuess, add_hydrometeors

    fields = {n: np.full((2, 2, 2), 1.0e-4) for n in HYDRO_FIELDS}
    xa = {k: np.full((2, 2, 2), s) for k, s in zip(HYDRO_KEYS, (1e-4, -2e-4, 3e-4, -4e-4, 5e-4))}

    def update(names):
        return add_hydrometeors(FirstGuess(Path("fg"), {n: fields[n] for n in names}, {}, ""), xa)

    out = update(HYDRO_FIELDS)
    assert [float(out[n][0, 0, 0]) for n in HYDRO_FIELDS] == [2e-4, 0.0, 1e-4 + 3e-4, 0.0, 1e-4 + 5e-4]
    assert set(update(HYDRO_FIELDS[:2])) == set(HYDRO_FIELDS[:2])
    assert set(update(HYDRO_FIELDS[:3])) == set(HYDRO_FIELDS[:2])   # qi without qs: num_moist < 6


def test_refusals():
    from woof.da.var.analysis import analyse
    from woof.da.var.hybrid import HybridConfig, HybridReferenceU
    from woof.da.var.pseudo_wrfda import pseudo_obs

    with pytest.raises(NotImplementedError, match="cloud_cv_options"):
        _b(BeConfig(cloud_cv_options=1))
    with pytest.raises(ValueError, match="needs a be.dat"):
        bd.setup_be_regional(_be(False), ix=NX, jy=NY, kz=NZ, ds=60000.0, config=CONFIG2)
    with pytest.raises(ValueError, match="vert_evalue"):
        _b(BeConfig(cloud_cv_options=3, vert_evalue=2))
    for bad in (dict(cloud_len_scaling=(0.0,) * 5), dict(cloud_var_scaling=(1.0,) * 4)):
        with pytest.raises(ValueError, match="five positive"):
            _b(BeConfig(cloud_cv_options=3, **bad))
    ob = pseudo_obs("qcw", 2.0, 2.0, 2.0, 1e-3, 1e-3)
    with pytest.raises(ValueError, match="cloud_cv_options"):
        analyse("be.dat", ob, "fg")
    with pytest.raises(NotImplementedError, match="multi_inc"):
        analyse("be.dat", ob, "fg", be_config=BeConfig(cloud_cv_options=3), multi_inc=2, omb_dir=".")
    with pytest.raises(ValueError, match="alpha_hydrometeors needs"):
        analyse("be.dat", ob, "fg", ensemble=object(), hybrid=HybridConfig(je_factor=2.0, alpha_hydrometeors=True))
    with pytest.raises(ValueError, match="alpha_hydrometeors needs"):
        u = _hybrid(2.0, hydro=True).u
        HybridReferenceU(_b(BeConfig()), u.alpha, u.ep, u.xb, u.jb_factor)
    with pytest.raises(ValueError, match="alpha_hydrometeors needs the ensemble"):
        HybridConfig(je_factor=2.0, alpha_hydrometeors=True).ensemble(_hybrid(2.0).u.ep)


# --------------------------------------------------------------- WRFDA 4.8.1

FIELDS = ("U", "V", "T", "QVAPOR", "MU", "P", "PH", "PSFC", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")
CASES = {"qcw": ("qcw", 1e-3, {}), "qrn": ("qrn", 1e-3, {}), "qci": ("qci", 1e-3, {}), "qsn": ("qsn", 1e-3, {}),
         "qgr": ("qgr", 1e-3, {}), "qcw-mp3": ("qcw", 1e-3, {}),
         "qci-neg": ("qci", -1e-3, dict(cloud_var_scaling=(1.0, 1.0, 4.0, 1.0, 1.0),
                                        cloud_len_scaling=(1.0, 1.0, 2.5, 1.0, 1.0)))}
#: option 2's: each where the ensemble's statistics have spread (the level is the last number)
CASES2 = {"qcw": ("qcw", 5e-5, {}, 5.3), "qrn": ("qrn", 5e-5, {}, 7.3), "qci": ("qci", 5e-5, {}, 16.3),
          "qsn": ("qsn", 5e-5, {}, 13.3), "qgr": ("qgr", 5e-5, {}, 13.3),
          "qci-neg": ("qci", -5e-5, dict(CASES["qci-neg"][2], cloud_max_vert_var=(99.0, 99.0, 70.0, 99.0, 99.0)),
                      16.3)}


def _case(name, option) -> Path:
    d = os.environ.get("WOOF_WRFDA481_CLOUD_DIR")
    if not d or not (Path(d) / f"cv{option}-pseudo-{name}" / "wrfvar_output").is_file():
        pytest.skip("WOOF_WRFDA481_CLOUD_DIR is not set, or lacks the case")
    return Path(d) / f"cv{option}-pseudo-{name}"


def _log(path: Path) -> dict:
    text = path.read_text()
    f = lambda s: float(s.replace("D", "E"))  # noqa: E731
    m = re.search(r"Starting cost function:\s*(\S+), Gradient=\s*(\S+)", text)
    e = re.search(r"Final:\s+(\d+) iter, J=\s*(\S+), g=", text)
    return {"j0": f(m.group(1)), "g0": f(m.group(2)), "iterations": int(e.group(1)), "j_final": f(e.group(2))}


def _fields(path: Path) -> dict:
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        return {n: np.asarray(nc.variables[n][0]).T.astype(np.float64) for n in FIELDS if n in nc.variables}


def _check(name, option, tier, rtol):
    from woof.da.var.analysis import analyse
    from woof.da.var.pseudo_wrfda import pseudo_obs

    d = _case(name, option)
    var, val, settings, z, err = (*CASES[name], 15.3, 5e-4) if option == 3 else (*CASES2[name], 2e-5)
    o = _log(d / "wrfda.out")
    r = analyse(d / "be.dat", pseudo_obs(var, 40.4, 30.6, z, val, err), d / "fg", tier=tier,
                be_config=BeConfig(cloud_cv_options=option, **settings))
    c = r.cg[-1]
    assert c.iterations == o["iterations"]
    for got, want in ((c.j[0], o["j0"]), (c.g[0], o["g0"]), (c.j_final, o["j_final"])):
        assert abs(got - want) <= rtol * want
    first, theirs = _fields(d / "fg"), _fields(d / "wrfvar_output")
    changed = []
    for n, want in theirs.items():
        ulp = float(np.finfo(np.float32).eps) * float(max(np.max(np.abs(first[n])), np.max(np.abs(want))))
        got = r.wrf[n]
        assert np.max(np.abs(got - want)) <= ulp, (n, np.max(np.abs(got - want)) / ulp)
        if n.startswith("Q") and n != "QVAPOR" and np.any(want != first[n]):
            changed.append(n)
            corr = np.corrcoef((got - first[n]).ravel(), (want - first[n]).ravel())[0, 1]
            assert corr >= 0.999999, (n, corr)
    want = dict(zip(HYDRO_KEYS, FIELDS[8:]))[var]
    assert changed == [want]
    print(f"option {option} {name} ({tier}): J0 {c.j[0]:.15e} |g0| {c.g[0]:.15e} J {c.j_final:.15e}; {want} max|d| "
          f"{np.max(np.abs(r.wrf[want] - theirs[want])):.2e} of {np.max(np.abs(theirs[want])):.2e}")


@pytest.mark.parametrize("option, name", [(3, n) for n in sorted(CASES)] + [(2, n) for n in sorted(CASES2)])
def test_pseudo_reference_tier_against_wrfda(option, name):
    _check(name, option, "reference", 1e-12)


#: alpha_hydrometeors (``ah3-*/``): name -> (je_factor, pseudo observation or None for the conventional ones)
CASES_AH = {"pseudo-qcw": (2.0, ("qcw", 5.3)), "pseudo-qsn": (2.0, ("qsn", 13.3)),
            "pseudo-qsn-full": (1.0, ("qsn", 13.3)), "conv": (2.0, None), "4denvar": (2.0, None)}


def _check_alpha(name, tier, rtol, max_ulp):
    """Hybrid 3DEnVar and 4DEnVar with the members' hydrometeors, ``cloud_cv_options = 3``."""
    from woof.da.var import hybrid as hy
    from woof.da.var.analysis import analyse, increment_stats
    from woof.da.var.pseudo_wrfda import pseudo_obs

    four = name == "4denvar"
    root = os.environ.get("WOOF_WRFDA481_CLOUD_DIR")
    d = Path(root or ".") / f"ah3-{name}"
    out = d / ("wrfvar_output_01" if four else "wrfvar_output")   # 4DEnVar: outer loop 1, see run_4denvar.sh
    if not root or not out.is_file():
        pytest.skip("WOOF_WRFDA481_CLOUD_DIR is not set, or lacks the case")
    je, pseudo = CASES_AH[name]
    ens = [hy.Ensemble.from_perturbations(hy.read_ep(d / e, 10, hydrometeors=True))
           for e in ([f"ep0{n}" for n in range(1, 8)] if four else ["ep"])]
    config = hy.HybridConfig(je_factor=je, alpha_corr_scale=200.0, alpha_vertloc_opt=2, alpha_hydrometeors=True,
                             use_4denvar=four)
    kw = dict(fgat=[d / f"fg0{n}" for n in range(1, 8)],
              time_window=("2008-02-05_12:00:00.0000", "2008-02-05_18:00:00.0000")) if four else {}
    obs = ([d / f"ob0{n}.ascii" for n in range(1, 8)] if four else
           d / "ob.ascii" if pseudo is None else pseudo_obs(pseudo[0], 40.4, 30.6, pseudo[1], 5e-5, 2e-5))
    r = analyse(d / "be.dat", obs, d / "fg", tier=tier, be_config=BeConfig(cloud_cv_options=3),
                ensemble=ens if four else ens[0], hybrid=config, vertloc=hy.read_vertloc(d / "be.vertloc.dat"), **kw)
    o, c = _log(d / "wrfda.out"), r.cg[0]
    assert c.iterations == o["iterations"]
    for got, want, tol in ((c.j[0], o["j0"], rtol), (c.g[0], o["g0"], rtol),
                           (c.j_final, o["j_final"], max(rtol, 1e-10 if pseudo is None else rtol))):
        assert abs(got - want) <= tol * want, (got, want)
    first, theirs, lines = _fields(d / "fg"), _fields(out), []
    for n, want in theirs.items():
        ulp = float(np.finfo(np.float32).eps) * float(max(np.max(np.abs(first[n])), np.max(np.abs(want))))
        got = r.wrf[n].astype(np.float32).astype(np.float64)   # as the file: PSFC moves by a few ulps only
        worst = np.max(np.abs(got - want)) / ulp
        s = increment_stats(got - first[n], want - first[n])
        lines.append(f"{n:8s} {worst:.3f} ulp of the largest value, {np.sum(got != want)} words differ; corr {s['corr']:.12f}")
        # no member has cloud water where that observation is: only the static part moves, QCLOUD
        assert np.any(want != first[n]) == (name != "pseudo-qcw" or n == "QCLOUD"), n
        if name == "pseudo-qcw" and n != "QCLOUD":
            assert np.array_equal(got, want), n
            continue
        assert worst <= max_ulp and s["corr"] >= 0.9999, lines[-1]
    print(f"alpha_hydrometeors {name} ({tier}): {c.iterations} iterations, J0 {c.j[0]:.15e} |g0| {c.g[0]:.15e} "
          f"J {c.j_final:.15e}\n" + "\n".join(lines))


@pytest.mark.parametrize("name", sorted(CASES_AH))
def test_alpha_hydrometeors_reference_tier_against_wrfda(name):
    _check_alpha(name, "reference", 1e-12, 1.0)


@requires_gpu
@pytest.mark.parametrize("tier,rtol,max_ulp", [("oracle", 1e-12, 1.0), ("production", 1e-6, 50.0)])
@pytest.mark.parametrize("name", ["pseudo-qsn", "4denvar"])
def test_alpha_hydrometeors_device_tiers_against_wrfda(name, tier, rtol, max_ulp):
    _check_alpha(name, tier, rtol, max_ulp)


@requires_gpu
@pytest.mark.parametrize("option", [3, 2])
@pytest.mark.parametrize("tier,rtol", [("oracle", 1e-12), ("production", 1e-6)])
def test_pseudo_device_tiers_against_wrfda(tier, rtol, option):
    for name in ("qci-neg", "qrn"):
        _check(name, option, tier, rtol)
