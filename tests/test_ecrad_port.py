"""ecRad's Tripleclouds solvers (woof.core.ecrad) word for word against ecRad 1.8.0 itself.

The fixtures (tests/data/ecrad_oracle, tools/ecrad_oracle) are the standalone ecRad driver's output on
30 columns made from the OpenIFS SCM states; the optics ecRad hands its solvers are kept in full for ten
of them (clear, liquid, ice, mixed and the SCM's own clouds, in BOMEX and TWPICE, day and night).  On those
columns ``tripleclouds_lw`` and ``tripleclouds_sw`` must land on every output word of ecRad's
``tripleclouds`` run on whichever backend runs them (CUDA, the host backend, Metal), in exact mode.  The
correction (cloud-free longwave derivatives from the surface spectrum) changes only those derivatives.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import ecrad
from woof.core.ecrad_data import is_cached as ecrad_data_cached

DATA = ecrad.KERNEL.parents[3] / "tests" / "data" / "ecrad_oracle"
LW_OUT = ("flux_up", "flux_dn", "flux_up_clear", "flux_dn_clear", "lw_derivative")
SW_OUT = ("flux_up", "flux_dn", "flux_dn_direct", "flux_up_clear", "flux_dn_clear", "flux_dn_direct_clear")


def _load(name):
    with np.load(DATA / name, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _cases():
    opt = _load("optics.npz")
    inp = _load("inputs.npz")
    cols = opt["columns"]
    i = {k[3:]: v[cols] for k, v in inp.items() if v.ndim >= 1 and v.shape[0] == 30}
    o = {k[4:]: v for k, v in opt.items() if k.startswith("opt_")}
    # ecRad saves 1 - lw_albedo; its albedo is 1 - the input emissivity of the band's nearest interval
    e = i["lw_emissivity"]
    pick = np.stack([(1.0 - (1.0 - e[:, j]))[:, None] == o["lw_emissivity"] for j in range(2)])
    assert pick.any(axis=0).all()
    albedo = np.where(pick[0], 1.0 - e[:, :1], 1.0 - e[:, 1:2])
    return i, o, albedo


def _words(got, ref):
    import cupy as cp
    got = cp.asnumpy(got)
    assert got.shape == ref.shape
    return int((got.view(np.uint64) != ref.view(np.uint64)).sum())


def _lw(i, o, albedo, exact):
    return ecrad.tripleclouds_lw(o.get("cloud_fraction", i["cloud_fraction"]), i["fractional_std"],
                                 i["overlap_param"], o["od_lw"], o["od_lw_cloud"], o["ssa_lw_cloud"],
                                 o["asymmetry_lw_cloud"], o["planck_hl"], o["lw_emission"], albedo, exact=exact)


def test_band_tables_are_rrtmg_ifs():
    assert ecrad.RRTMG_LW_BAND_OF_G.size == 140 and ecrad.RRTMG_SW_BAND_OF_G.size == 112
    assert np.all(np.diff(ecrad.RRTMG_LW_BAND_OF_G) >= 0) and ecrad.RRTMG_LW_BAND_OF_G[-1] == 15
    assert ecrad.RRTMG_SW_BAND_OF_G[-1] == 13


def test_the_kernel_carries_the_ecrad_notice():
    head = ecrad.KERNEL.read_text().splitlines()[:4]
    assert any("Apache" in line for line in head) and any("ECMWF" in line for line in head)


@requires_gpu
def test_tripleclouds_lw_word_for_word_against_ecrad():
    i, o, albedo = _cases()
    ref = _load("tripleclouds.npz")
    cols = _load("optics.npz")["columns"]
    got = _lw(i, o, albedo, exact=True)
    bad = {k: n for k in LW_OUT if (n := _words(got[k], _ref_lw(ref, k)[cols]))}
    if n := _words(got["cloud_cover"], ref["out_cloud_cover_lw"][cols]):
        bad["cloud_cover"] = n
    assert not bad, bad


def _ref_lw(ref, k):
    if k == "lw_derivative":
        return ref["out_lw_derivative"]
    return ref["out_" + k.replace("flux_up", "flux_up_lw").replace("flux_dn", "flux_dn_lw")]


def _ref_sw(ref, k):
    return ref["out_" + k.replace("_clear", "") + "_sw" + ("_clear" if k.endswith("_clear") else "")]


@requires_gpu
def test_the_correction_moves_only_cloud_free_derivatives():
    import cupy as cp
    i, o, albedo = _cases()
    exact = _lw(i, o, albedo, exact=True)
    fixed = _lw(i, o, albedo, exact=False)
    clear = ~(i["cloud_fraction"] > 0).any(axis=1)
    assert clear.any() and (~clear).any()
    for k in LW_OUT:
        a, b = cp.asnumpy(exact[k]), cp.asnumpy(fixed[k])
        if k == "lw_derivative":
            assert np.array_equal(a[~clear], b[~clear])
            assert not np.array_equal(a[clear], b[clear])
        else:
            assert np.array_equal(a, b), k
    # corrected, a cloud-free column's derivatives match the McICA solver's (which uses the surface spectrum)
    mcica = _load("mcica.npz")["out_lw_derivative"][_load("optics.npz")["columns"]]
    d = cp.asnumpy(fixed["lw_derivative"])
    assert np.allclose(d[clear], mcica[clear], rtol=1e-12, atol=0.0)


@requires_gpu
def test_tripleclouds_sw_word_for_word_against_ecrad():
    i, o, _ = _cases()
    ref = _load("tripleclouds.npz")
    cols = _load("optics.npz")["columns"]
    got = ecrad.tripleclouds_sw(o.get("cloud_fraction", i["cloud_fraction"]), i["fractional_std"],
                                i["overlap_param"], i["cos_solar_zenith_angle"], o["od_sw"], o["ssa_sw"],
                                o["asymmetry_sw"], o["od_sw_cloud"], o["ssa_sw_cloud"], o["asymmetry_sw_cloud"],
                                o["sw_albedo_direct"], o["sw_albedo"], o["incoming_sw"])
    bad = {k: n for k in SW_OUT if (n := _words(got[k], _ref_sw(ref, k)[cols]))}
    if n := _words(got["cloud_cover"], ref["out_cloud_cover_sw"][cols]):
        bad["cloud_cover"] = n
    assert not bad, bad


@requires_gpu
def test_shapes_are_refused_by_name():
    i, o, albedo = _cases()
    with pytest.raises(ValueError, match="overlap_param must be"):
        ecrad.tripleclouds_lw(i["cloud_fraction"], i["fractional_std"], i["overlap_param"][:, :-1], o["od_lw"],
                              o["od_lw_cloud"], o["ssa_lw_cloud"], o["asymmetry_lw_cloud"], o["planck_hl"],
                              o["lw_emission"], albedo)
    with pytest.raises(ValueError, match="planck_hl must be"):
        ecrad.tripleclouds_lw(i["cloud_fraction"], i["fractional_std"], i["overlap_param"], o["od_lw"],
                              o["od_lw_cloud"], o["ssa_lw_cloud"], o["asymmetry_lw_cloud"], o["planck_hl"][:, 1:],
                              o["lw_emission"], albedo)


_TABLES = pytest.mark.skipif(not ecrad_data_cached("mcica_gamma.nc") and os.environ.get("WOOF_NETWORK_TESTS") != "1",
                             reason="needs ecRad's mcica_gamma.nc (fetched once; set WOOF_NETWORK_TESTS=1)")


@requires_gpu
@pytest.mark.network
@_TABLES
def test_mcica_lw_word_for_word_against_ecrad():
    i, o, albedo = _cases()
    ref = _load("mcica.npz")
    cols = _load("optics.npz")["columns"]
    got = ecrad.mcica_lw(o.get("cloud_fraction", i["cloud_fraction"]), i["fractional_std"], i["overlap_param"],
                         i["iseed"].astype(np.int32), o["od_lw"], o["od_lw_cloud"], o["ssa_lw_cloud"],
                         o["asymmetry_lw_cloud"], o["planck_hl"], o["lw_emission"], albedo)
    bad = {k: n for k in LW_OUT if (n := _words(got[k], _ref_lw(ref, k)[cols]))}
    if n := _words(got["cloud_cover"], ref["out_cloud_cover_lw"][cols]):
        bad["cloud_cover"] = n
    assert not bad, bad


@requires_gpu
@pytest.mark.network
@_TABLES
def test_mcica_sw_word_for_word_against_ecrad():
    i, o, _ = _cases()
    ref = _load("mcica.npz")
    cols = _load("optics.npz")["columns"]
    got = ecrad.mcica_sw(o.get("cloud_fraction", i["cloud_fraction"]), i["fractional_std"], i["overlap_param"],
                         i["iseed"].astype(np.int32), i["cos_solar_zenith_angle"], o["od_sw"], o["ssa_sw"],
                         o["asymmetry_sw"], o["od_sw_cloud"], o["ssa_sw_cloud"], o["asymmetry_sw_cloud"],
                         o["sw_albedo_direct"], o["sw_albedo"], o["incoming_sw"])
    bad = {k: n for k in SW_OUT if (n := _words(got[k], _ref_sw(ref, k)[cols]))}
    if n := _words(got["cloud_cover"], ref["out_cloud_cover_sw"][cols]):
        bad["cloud_cover"] = n
    assert not bad, bad


def test_a_data_file_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch):
    from woof.core import ecrad_data
    monkeypatch.setenv(ecrad_data.ENV, str(tmp_path))
    (tmp_path / "data__mcica_gamma.nc").write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="refusing a different file"):
        ecrad_data.path("mcica_gamma.nc")
    with pytest.raises(KeyError):
        ecrad_data.path("not_an_ecrad_file.nc")


_CLOUD_TABLES = pytest.mark.skipif(
    not (ecrad_data_cached(ecrad.LIQUID_OPTICS_FILE) and ecrad_data_cached(ecrad.ICE_OPTICS_FILE))
    and os.environ.get("WOOF_NETWORK_TESTS") != "1",
    reason="needs ecRad's cloud-optics coefficient files (fetched once; set WOOF_NETWORK_TESTS=1)")


@requires_gpu
@pytest.mark.network
@_CLOUD_TABLES
def test_cloud_optics_word_for_word_against_ecrad():
    import cupy as cp
    import hashlib
    import json
    inp = _load("inputs.npz")
    i = {k[3:]: v for k, v in inp.items()}
    got = ecrad.cloud_optics(i["pressure_hl"], i["cloud_fraction"], i["q_liquid"], i["q_ice"], i["re_liquid"],
                             i["re_ice"])
    got = {k: cp.asnumpy(v) for k, v in got.items()}
    opt = _load("optics.npz")
    cols = opt["columns"]
    names = {"cloud_fraction": "cloud_fraction", "od_lw_cloud": "od_lw_cloud", "ssa_lw_cloud": "ssa_lw_cloud",
             "g_lw_cloud": "asymmetry_lw_cloud", "od_sw_cloud": "od_sw_cloud", "ssa_sw_cloud": "ssa_sw_cloud",
             "g_sw_cloud": "asymmetry_sw_cloud"}
    bad = {}
    for k, saved in names.items():
        n = int((got[k][cols].view(np.uint64) != opt["opt_" + saved].view(np.uint64)).sum())
        if n:
            bad[k] = n
    sha = json.loads((DATA / "manifest.json").read_text())["optics"]["sha256_per_column"]
    for k, saved in names.items():
        for c in range(got[k].shape[0]):
            if hashlib.sha256(np.ascontiguousarray(got[k][c]).tobytes()).hexdigest() != sha[saved][c]:
                bad.setdefault(k + "@columns", []).append(c)
    assert not bad, bad


def _band_index(inputs, saved, columns):
    """Which input band each g-point takes (ecRad's nearest-wavelength mapping), read from saved optics."""
    pick = np.stack([inputs[columns, j][:, None] == saved for j in range(inputs.shape[1])])
    index = np.argmax(pick, axis=0)
    assert pick.any(axis=0).all() and (index == index[0]).all()
    return index[0]


@requires_gpu
@pytest.mark.network
@_TABLES
@_CLOUD_TABLES
@pytest.mark.parametrize("solver", ["mcica", "tripleclouds"])
def test_the_whole_scheme_word_for_word_against_ecrad(solver):
    """From the oracle's inputs to its fluxes on all thirty columns (ecRad's gas and cloud optics, then the
    solver); the Tripleclouds longwave derivatives in exact mode."""
    import cupy as cp
    inp = _load("inputs.npz")
    i = {k[3:]: v for k, v in inp.items()}
    opt = _load("optics.npz")
    cols = opt["columns"]
    ncol, nlev = i["q"].shape
    gases = {"h2o": i["q"], "o3": i["o3_mmr"]}
    units = {"h2o": "mmr", "o3": "mmr"}
    for g in ("co2", "ch4", "n2o", "cfc11", "cfc12", "hcfc22", "ccl4"):
        gases[g] = np.full((ncol, nlev), i[f"{g}_vmr"][0])
        units[g] = "vmr"
    e = i["lw_emissivity"]
    lw_index = _band_index(1.0 - (1.0 - e), opt["opt_lw_emissivity"], cols)
    sw_index = _band_index(i["sw_albedo"], opt["opt_sw_albedo"], cols)
    got = ecrad.radiation(i["pressure_hl"], i["temperature_hl"], gases, units, i["cloud_fraction"], i["q_liquid"],
                          i["q_ice"], i["re_liquid"], i["re_ice"], i["fractional_std"], i["overlap_param"],
                          i["skin_temperature"], i["cos_solar_zenith_angle"], i["sw_albedo_direct"][:, sw_index],
                          i["sw_albedo"][:, sw_index], 1.0 - e[:, lw_index], solver=solver,
                          iseed=i["iseed"].astype(np.int32), solar_irradiance=float(i["solar_irradiance"][0]),
                          exact=True)
    ref = _load(f"{solver}.npz")
    bad = {}
    for k, v in got.items():
        r = ref["out_" + k]
        n = int((cp.asnumpy(v).view(np.uint64) != r.view(np.uint64)).sum())
        if n:
            bad[k] = n
    assert not bad, bad
