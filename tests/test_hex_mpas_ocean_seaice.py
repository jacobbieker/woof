"""The coupled sea ice under the hex atmosphere and MPAS-Ocean (X3-a step 2, stepping stone A).

A cold aquaplanet (``WOOF_X1_AQUA_MESH``, the ocean at its freezing point) under a scripted atmosphere whose
polar caps hold sea ice: the sea ice (MPAS-Seaice v8.4.2 under E3SM's cap) starts from the atmosphere's
``xice`` and runs in the coupler's sea-ice phase each window; every window's books close (the exchange word
for word against E3SM's merge recomputed, heat and volume, the ocean's salt against the sea ice's salt flux),
the atmosphere's ``xice`` is the sea ice's fraction, and a restart continues word for word.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

WINDOW_S = 1800.0
ATM_DT = 600.0
WINDOWS = 3
LEVELS = 3


def _mesh() -> Path:
    raw = os.environ.get("WOOF_X1_AQUA_MESH")
    if not raw or not Path(raw).is_file():
        pytest.skip("WOOF_X1_AQUA_MESH names no mesh file")
    return Path(raw)


@pytest.fixture(scope="module")
def cold(tmp_path_factory):
    from woof.hex.coupled import aquaplanet_ocean
    out = tmp_path_factory.mktemp("x3a") / "cold.nc"
    aquaplanet_ocean.build(_mesh(), out, t_surface=-1.6, t_bottom=0.5, salinity=34.0)
    return out


class IcyAtmosphere:
    """MPAS pools as the OML slot sees them in the sea-ice mode (with the driver's prepared columns): polar
    caps (|lat| > 60) under 90 % ice, cold air, every step a function of the cell, the step and the SST
    (products and quotients only)."""

    def __init__(self, ocean, xp):
        m = ocean.pools["mesh"]
        n = int(m["nCellsSolve"])
        self.n, self.xp = n, xp
        x, y, zc = (xp.asarray(m[k][:n], dtype=xp.float64) for k in ("xCell", "yCell", "zCell"))
        r = xp.sqrt(x * x + y * y + zc * zc)
        rxy = xp.sqrt(x * x + y * y)
        self.coslat = rxy / r
        self.sinlat2 = (zc / r) * (zc / r)
        self.coslon = x / rxy
        self.sinlon = y / rxy
        z = xp.zeros(n, dtype=xp.float64)
        self.polar = self.sinlat2 > 0.75
        xice = xp.where(self.polar, 0.9, 0.0)
        self.pools = {
            "mesh": {"nCellsSolve": n, "areaCell": xp.array(m["areaCell"][:n], dtype=xp.float64)},
            "sfc_input": {"xland": z + 2.0, "xice": xice, "sst": z + 271.6, "skintemp": z + 271.6,
                          "snowh": xp.where(self.polar, 0.1, 0.0)},
            "diag_physics": {k: z.copy() for k in ("hfx", "lh", "qfx", "gsw", "glw", "ust", "t2m", "sfc_emiss",
                                                   "swdown", "raincv", "rainncv", "sr")},
            "diag": {"uReconstructZonal": xp.zeros((1, n)), "uReconstructMeridional": xp.zeros((1, n)),
                     "surface_pressure": z + 101325.0},
            "prepared": {"t_p": xp.zeros((LEVELS, n)), "th_p": xp.zeros((LEVELS, n)), "qv_p": xp.zeros((LEVELS, n)),
                         "dz_p": xp.zeros((LEVELS, n)) + 40.0, "hfx_sea": z.copy(), "lh_sea": z.copy(),
                         "qfx_sea": z.copy()},
        }
        self.k = 0

    def physics(self, dt: float) -> None:
        xp, p = self.xp, self.pools
        k = float(self.k)
        sst = p["sfc_input"]["sst"]
        d, pr = p["diag_physics"], p["prepared"]
        wave = (self.coslon * (1.0 - k / 97.0) + self.sinlon * (k / 97.0))
        t2m = 285.0 - 40.0 * self.sinlat2 + 0.5 * wave
        u = 6.0 + 3.0 * self.coslon + 0.01 * k
        v = 2.0 * self.sinlon - 0.005 * k
        speed2 = u * u + v * v
        dT = sst - t2m
        d["t2m"][...] = t2m
        d["hfx"][...] = 1.2 * 1004.0 * 1.1e-3 * 0.1 * speed2 * dT
        d["qfx"][...] = xp.maximum(1.2e-6 * speed2 * (1.0 + 0.1 * dT), 0.0) * 1.0e-1
        d["lh"][...] = 2.5e6 * d["qfx"]
        pr["hfx_sea"][...] = 1.3 * d["hfx"]
        pr["qfx_sea"][...] = 1.1 * d["qfx"]
        pr["lh_sea"][...] = 2.5e6 * pr["qfx_sea"]
        d["gsw"][...] = xp.maximum(600.0 * self.coslat * wave, 0.0)
        d["swdown"][...] = d["gsw"] / 0.94
        d["glw"][...] = 250.0 + 60.0 * self.coslat
        d["ust"][...] = 0.03 * xp.sqrt(speed2)
        d["sfc_emiss"][...] = 0.98
        d["raincv"][...] = xp.maximum(2.0e-4 * dt * (self.coslat * wave - 0.2), 0.0)
        d["rainncv"][...] = 1.0e-5 * dt * (1.0 + self.sinlat2)
        d["sr"][...] = xp.where(t2m < 273.15, 1.0, 0.0)
        pr["t_p"][0] = t2m - 0.3
        pr["th_p"][0] = t2m + 0.2
        pr["qv_p"][0] = 1.0e-3 * (1.0 + self.coslat)
        p["diag"]["uReconstructZonal"][0] = u
        p["diag"]["uReconstructMeridional"][0] = v
        p["diag"]["surface_pressure"][...] = 101325.0 - 500.0 * self.sinlat2
        self.k += 1


def _coupled(init, **extra):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    ocean = ha.build_ocean(init, window_s=WINDOW_S, physics_mode="correct")
    run = ha.MpasOceanCoupled({"init": str(init), "coupling_seconds": WINDOW_S, "physics_mode": "correct",
                               "sea_ice": "mpas-seaice", **extra}, ocean=ocean)
    return run, IcyAtmosphere(ocean, cp)


def _run(run, atm, steps: int) -> None:
    for _ in range(steps):
        atm.physics(ATM_DT)
        run.step(atm.pools, ATM_DT)


def _digest(run, atm) -> str:
    import cupy as cp
    h = hashlib.sha256()
    for pool, name in (("state", "layerThickness"), ("tracers", "activeTracers")):
        h.update(np.ascontiguousarray(cp.asnumpy(run.ocean.pools[pool][name])).tobytes())
    for pool, name in (("tracers", "iceAreaCategory"), ("tracers", "iceVolumeCategory"),
                       ("tracers", "snowVolumeCategory"), ("tracers", "surfaceTemperature")):
        h.update(np.ascontiguousarray(cp.asnumpy(run.ice.pools[pool][name])).tobytes())
    for k in ("x2o", "i2x", "x2i", "fractions_o"):
        h.update(np.ascontiguousarray(cp.asnumpy(run.interval.vector(k))).tobytes())
    h.update(np.ascontiguousarray(cp.asnumpy(atm.pools["sfc_input"]["xice"])).tobytes())
    return h.hexdigest()


def test_the_sea_ice_runs_coupled_and_the_books_close(cold):
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    run, atm = _coupled(cold)
    steps = int(WINDOW_S / ATM_DT)
    _run(run, atm, WINDOWS * steps)
    assert run.windows == WINDOWS and run.ice.windows == WINDOWS
    receipt = run.receipt()["sea_ice"]
    assert receipt["iced_cells"] == int(cp.asnumpy(atm.polar).sum()) and receipt["thermodynamics"] == "BL99"
    for book in run.books:
        assert book["exchange_exact"], book["exchange_words_differ"]
        assert book["gate"] in ("change", "content")
        assert "seaIceSalinityFlux" in book["forcing_fields"]
    # the ice reached the ocean: its fluxes are in x2o, and the fractions are the ice's
    x2o, fo = run.x2o_sent, run.interval.vector("fractions_o")
    names, fon = ha.LISTS["x2o"], ha.LISTS["fractions_o"]
    ifrac = cp.asnumpy(fo[:, fon.index("ifrac")])
    polar = cp.asnumpy(atm.polar)
    assert ifrac[polar].min() > 0.5 and ifrac[~polar].max() < 0.05
    assert float(cp.abs(x2o[:, names.index("Fioi_melth")]).max()) > 0.0
    # the radiative fractions are the fractions the atmosphere imported; its xice is the ice's fraction
    np.testing.assert_array_equal(cp.asnumpy(fo[:, fon.index("ifrad")]), ifrac)
    np.testing.assert_array_equal(cp.asnumpy(atm.pools["sfc_input"]["xice"]),
                                  cp.asnumpy(run.interval.vector("fractions_a")[:, ha.LISTS["fractions_a"].index("ifrac")]))


def test_a_restart_continues_word_for_word(cold):
    from woof.hex.coupled import hex_atmosphere as ha
    steps = int(WINDOW_S / ATM_DT)
    ref, atm = _coupled(cold)
    _run(ref, atm, WINDOWS * steps)
    want = _digest(ref, atm)

    first, atm1 = _coupled(cold)
    _run(first, atm1, steps + 1)
    saved = first.restart_state()
    import copy
    saved_atm = {pool: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in fields.items()}
                 for pool, fields in atm1.pools.items()}
    again, atm2 = _coupled(cold)
    again.restore_state(copy.deepcopy(saved))
    atm2.pools = saved_atm
    atm2.k = atm1.k
    # a refused restore (another clock step) writes nothing
    from woof.hex.coupled.seaice_coupled import ice_restore, ice_snapshot
    before = ice_snapshot(first.ice)
    bad = copy.deepcopy(saved["ice"])
    bad["clock"] = (bad["clock"][0], bad["clock"][1], bad["clock"][2] + 1, bad["clock"][3])
    with pytest.raises(ValueError, match="clock"):
        ice_restore(first.ice, bad)
    after = ice_snapshot(first.ice)
    assert after["clock"] == before["clock"]
    for pool, fields in before["pools"].items():
        for k, v in fields.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(after["pools"][pool][k], v)
    _run(again, atm2, WINDOWS * steps - (steps + 1))
    assert again.windows == WINDOWS
    assert _digest(again, atm2) == want
    assert isinstance(ha.SEA_ICE, str)


def test_an_unknown_sea_ice_is_refused():
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.errors import ConfigurationRefusal
    with pytest.raises(ConfigurationRefusal):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice": "cice"})
    with pytest.raises(ConfigurationRefusal):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice_dt": 900.0})


def test_the_merge_recomputed_is_the_kernel():
    """expected_exchange against the merge kernel on random vectors and fractions (word for word)."""
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled import prep_ocn_merge_e3sm as pm
    from woof.hex.coupled.seaice_coupled import expected_exchange
    from woof.hex.coupled.seq_diag_e3sm import EXCHANGE_FIELDS as ATM_FIELDS
    from woof.hex.coupled.x1_budgets import ICE_EXCHANGE_FIELDS
    EXCHANGE_FIELDS = ATM_FIELDS + ICE_EXCHANGE_FIELDS
    rng = np.random.default_rng(7)
    n = 257
    L = ha.LISTS
    vec = {k: cp.asarray(rng.uniform(-50.0, 300.0, (n, len(L[k])))) for k in ("a2x", "i2x", "xao")}
    vec["xao"][:, [L["xao"].index(a) for a in ("So_avsdr", "So_anidr", "So_avsdf", "So_anidf")]] = cp.asarray(
        rng.uniform(0.0, 0.3, (n, 4)))
    ifrac = rng.uniform(0.0, 1.0, n)
    ifrac[:20] = 0.0
    fr = np.zeros((n, len(L["fractions_o"])))
    for name, v in (("afrac", 1.0), ("ifrac", ifrac), ("ofrac", 1.0 - ifrac), ("ifrad", ifrac[::-1]),
                    ("ofrad", 1.0 - ifrac[::-1])):
        fr[:, L["fractions_o"].index(name)] = v
    fr = cp.asarray(fr)
    zeros = {k: cp.zeros((n, max(len(L[k]), 1))) for k in ("r2x_o", "w2x_o", "g2x_o")}
    plan = pm.plan({"a2x": L["a2x"], "i2x": L["i2x"], "r2x": L["r2x_o"], "w2x": L["w2x_o"], "g2x": L["g2x_o"],
                    "xao": L["xao"], "fractions": L["fractions_o"], "x2o": L["x2o"]})
    x2o = cp.zeros((n, len(L["x2o"])))
    pm.merge(plan, {"a2x": vec["a2x"], "i2x": vec["i2x"], "r2x": zeros["r2x_o"][:, :len(L["r2x_o"])],
                    "w2x": zeros["w2x_o"][:, :0], "g2x": zeros["g2x_o"][:, :len(L["g2x_o"])], "xao": vec["xao"],
                    "fractions": fr}, x2o, flux_epbalfact=1.0)
    want = expected_exchange(plan, a2x=vec["a2x"], i2x=vec["i2x"], xao=vec["xao"],
                             r2x=zeros["r2x_o"][:, :len(L["r2x_o"])], fractions=fr, lists=L, flux_epbalfact=1.0,
                             fields=EXCHANGE_FIELDS)
    for name in EXCHANGE_FIELDS:
        np.testing.assert_array_equal(cp.asnumpy(want[name]), cp.asnumpy(x2o[:, L["x2o"].index(name)]), err_msg=name)


def test_the_door_environment():
    import argparse
    from woof.hex import ocean_pwp
    from woof.hex.coupled import hex_atmosphere as ha
    base = dict(ocean_mode="mpas-ocean", pwp_options=None, pwp_profile=None, ice_owner=None, pwp_analysis=None,
                out=None, mpas_ocean_init=Path(__file__), mpas_ocean_namelist=None, mpas_ocean_sea_ice=None,
                mpas_ocean_sea_ice_dt=None, physics_mode="correct")
    base.update({"coupled_ocean_" + k: None for k in ("grid", "init", "seconds", "device", "sst_match", "subcells",
                                                      "cache_dir", "books", "sea_ice", "start_currents")})
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice": "mpas-seaice",
                                                              "mpas_ocean_sea_ice_dt": 900.0})):
        value = ha.options()
        assert value["sea_ice"] == ha.SEA_ICE and value["sea_ice_dt"] == 900.0
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice": "none"})):
        assert ha.options()["sea_ice"] is None
    with pytest.raises(ValueError, match="sea-ice-dt"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice_dt": 900.0})):
            pass
    # the default spelled out is no request
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": None, "mpas_ocean_init": None,
                                                              "mpas_ocean_sea_ice": "none"})):
        pass
    with pytest.raises(ValueError, match="--ocean-mode mpas-ocean"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": None,
                                                                  "mpas_ocean_sea_ice": "mpas-seaice"})):
            pass
