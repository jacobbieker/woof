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
    # the prior start unless a test names an analysis (the corrected mode's default fetches one)
    run = ha.MpasOceanCoupled({"init": str(init), "coupling_seconds": WINDOW_S, "physics_mode": "correct",
                               "sea_ice": "mpas-seaice", "sea_ice_obs": "prior", **extra}, ocean=ocean)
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
    from woof.hex.coupled import x1_budgets
    run, atm = _coupled(cold)
    steps = int(WINDOW_S / ATM_DT)
    _run(run, atm, WINDOWS * steps)
    assert run.windows == WINDOWS and run.ice.windows == WINDOWS
    assert run.ice.conservation is not None and run.ice.conservation.summation == "dd"
    receipt = run.receipt()["sea_ice"]
    assert receipt["iced_cells"] == int(cp.asnumpy(atm.polar).sum()) and receipt["thermodynamics"] == "BL99"
    for book in run.books:
        assert book["exchange_exact"], book["exchange_words_differ"]
        assert book["gate"] in ("change", "content")
        assert "seaIceSalinityFlux" in book["forcing_fields"]
        # the ice's own books (v8.4.2's conservation-check member) ride along and passed the gate
        assert set(book["ice_conservation"]) == {"energy", "mass", "salt"}
        assert abs(book["ice_mass_rel"]) <= x1_budgets.TOLERANCE and abs(book["ice_salt_rel"]) <= x1_budgets.TOLERANCE
        assert abs(book["ice_energy_rel_content"]) <= x1_budgets.ICE_ENERGY_CONTENT_TOLERANCE
        assert book["ice_mass"] > 0.0 and book["ice_energy"] < 0.0
        # the corrected mode's books: with the energy BL99 leaves unclosed counted, the energy closes as the
        # ocean's heat (to the change, or to the content's rounding)
        assert book["ice_energy_gate"] in ("change", "content")
        assert abs(book["ice_energy_closed_rel_content"]) <= x1_budgets.CONTENT_TOLERANCE
    # the member's own error is BL99's unclosed energy: counting it leaves rounding
    member = sum(abs(b["ice_conservation"]["energy"]["absoluteEnergyError"]) for b in run.books)
    closed = sum(abs(b["ice_conservation"]["energy"]["woofAbsoluteEnergyError"]) for b in run.books)
    assert all(b["ice_energy_unclosed"] != 0.0 for b in run.books) and closed <= 1.0e-2 * member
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
    # the atmosphere's Noah sea ice takes the ice's thickness, snow and albedo (D3(a)) from its last export
    i2x = cp.asnumpy(run._i2x)
    col = lambda name: i2x[:, ha.LISTS["i2x"].index(name)]  # noqa: E731
    surface = {k: cp.asnumpy(v) for k, v in run.ice_surface.items() if k != "cells"}
    np.testing.assert_array_equal(surface["icedepth"], col("Si_ithick").astype(np.float32))
    np.testing.assert_array_equal(surface["snowsi"], col("Si_snowh").astype(np.float32))
    albedo = (col("Si_avsdr") * 0.28 + col("Si_anidr") * 0.31) + col("Si_avsdf") * 0.24 + col("Si_anidf") * 0.17
    albedo = np.where(albedo > 0.0, albedo, 0.65)
    np.testing.assert_array_equal(surface["albsi"], albedo.astype(np.float32))
    assert surface["icedepth"][polar].min() > 0.1 and receipt["atmosphere_takes_thickness_snow_albedo"] is False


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
    # a checkpoint whose ice books sum otherwise is refused before the ocean is written
    ocean_before = _digest(first, atm1)
    other = copy.deepcopy(saved)
    other["ice"]["conservation"]["summation"] = "serial"
    with pytest.raises(ValueError, match="sums 'serial'"):
        first.restore_state(other)
    assert _digest(first, atm1) == ocean_before
    _run(again, atm2, WINDOWS * steps - (steps + 1))
    assert again.windows == WINDOWS
    assert _digest(again, atm2) == want
    # the ice's books continue across the restart: the member's accumulators came back with it
    assert saved["ice"]["conservation"] is not None
    assert again.books[-1]["ice_conservation"] == ref.books[-1]["ice_conservation"]
    assert isinstance(ha.SEA_ICE, str)


class _HookedSlot:
    """MPAS's sea-ice slot, hooked as the driver hooks it (``seaice_slot``), on Noah pools over the scripted
    atmosphere's cells (:func:`_noah_pools`) whose ``xice`` is the atmosphere's each step (MPAS's float32)."""

    def __init__(self, run, n: int):
        from woof.hex.mpasphys import seaice_v842 as s
        self.launch = run.seaice_slot(s.launch_slot, {"module": "seaice_v842"})
        self.pools = _noah_pools(n)

    def step(self, atm) -> None:
        from types import SimpleNamespace
        self.pools["sfc_input"]["xice"][...] = atm.pools["sfc_input"]["xice"].astype(np.float32)
        opts = {"config_frac_seaice": True, "config_microp_scheme": "mp_wsm6", "config_convection_scheme": "off"}
        self.launch(SimpleNamespace(dt=ATM_DT, options=opts, scheme="sf_noah", pools=self.pools))


def _run_hooked(run, atm, slot, steps: int) -> None:
    for _ in range(steps):
        atm.physics(ATM_DT)
        run.step(atm.pools, ATM_DT)
        slot.step(atm)


def test_the_ice_fluxes_reach_the_atmosphere_and_their_books_close(cold):
    """Step B: the hooked sea-ice slot takes the ice's Faii_sen/lat/evap, Si_t and emissivity over the ice; each
    window's books hold what the atmosphere took against what the ice sent (float32 rounding), E3SM's atmosphere
    table takes the merged Faxx_*, and a restart mid-window carries the books' accumulators word for word."""
    import copy

    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled.seaice_coupled import ICE_TO_ATM_TOLERANCE
    steps = int(WINDOW_S / ATM_DT)
    run, atm = _coupled(cold)
    slot = _HookedSlot(run, atm.n)
    _run_hooked(run, atm, slot, WINDOWS * steps)
    assert run.receipt()["sea_ice"]["atmosphere_takes_ice_fluxes"] is True
    # the ice's start sends no fluxes (ice_init_mct); its first window's do reach the atmosphere
    first, later = run.books[0], run.books[1:]
    assert first["ice_to_atm_seconds"] == WINDOW_S - ATM_DT and first["ice_sent_sen"] == 0.0
    for book in run.books:
        assert book["ice_to_atm_hooked"] and book["gate"] in ("change", "content")
        for q in ("sen", "lat", "evap"):
            assert abs(book[f"ice_to_atm_{q}_rel"]) <= ICE_TO_ATM_TOLERANCE
    for book in later:
        assert book["ice_to_atm_seconds"] == WINDOW_S
        assert book["ice_sent_sen"] != 0.0 and book["ice_sent_evap"] != 0.0
    # the atmosphere's ice part is the ice's last export: the blend MPAS's PBL reads holds it
    surface = run.ice_surface
    x = cp.asnumpy(slot.pools["sfc_input"]["xice"])
    on = (x >= np.float32(0.02)) & cp.asnumpy(surface["has_ice"])
    assert on.sum() == int(cp.asnumpy(atm.polar).sum())
    i2x = cp.asnumpy(run._i2x)
    np.testing.assert_array_equal(cp.asnumpy(surface["hfx"])[on],
                                  (-i2x[:, ha.LISTS["i2x"].index("Faii_sen")]).astype(np.float32)[on])
    np.testing.assert_array_equal(cp.asnumpy(surface["tsk"])[on],
                                  i2x[:, ha.LISTS["i2x"].index("Si_t")].astype(np.float32)[on])
    assert 230.0 < cp.asnumpy(surface["tsk"])[on].min() and cp.asnumpy(surface["tsk"])[on].max() <= 273.15

    # a restart mid-window carries the books' accumulators
    first_run, atm1 = _coupled(cold)
    slot1 = _HookedSlot(first_run, atm1.n)
    _run_hooked(first_run, atm1, slot1, steps + 1)
    saved = first_run.restart_state()
    assert saved["ice_to_atm"]["seconds"] == 2 * ATM_DT
    saved_atm = {pool: {k: (v.copy() if hasattr(v, "copy") else v) for k, v in fields.items()}
                 for pool, fields in atm1.pools.items()}
    saved_slot = _copy_pools(slot1.pools)
    again, atm2 = _coupled(cold)
    slot2 = _HookedSlot(again, atm2.n)
    again.restore_state(copy.deepcopy(saved))
    atm2.pools, atm2.k, slot2.pools = saved_atm, atm1.k, saved_slot
    _run_hooked(again, atm2, slot2, WINDOWS * steps - (steps + 1))
    assert again.windows == WINDOWS
    skip = ("seq_diag",)
    assert ({k: v for k, v in again.books[-1].items() if k not in skip}
            == {k: v for k, v in run.books[-1].items() if k not in skip})
    # a checkpoint without the accumulators is refused when this run keeps them, before anything is written
    third, atm3 = _coupled(cold)
    _HookedSlot(third, atm3.n)
    bad = copy.deepcopy(saved)
    bad["ice_to_atm"] = None
    third.restore_state(bad)
    from woof.hex.errors import ConfigurationRefusal
    with pytest.raises(ConfigurationRefusal, match="ice's fluxes into the atmosphere"):
        third.step(atm3.pools, ATM_DT)
    # so is one whose accumulators hold another mesh's atmosphere cells
    fourth, atm4 = _coupled(cold)
    _HookedSlot(fourth, atm4.n)
    bad = copy.deepcopy(saved)
    bad["ice_to_atm"]["sen_applied"] = bad["ice_to_atm"]["sen_applied"][:-1]
    fourth.restore_state(bad)
    with pytest.raises(ConfigurationRefusal, match="differ in keys or atmosphere cells"):
        fourth.step(atm4.pools, ATM_DT)

    # at the start the ice's export already carries its skin temperature: the slot never writes 0 K over the ice
    start, atm5 = _coupled(cold)
    slot5 = _HookedSlot(start, atm5.n)
    _run_hooked(start, atm5, slot5, 1)
    surface = start.ice_surface
    on = cp.asnumpy(surface["has_ice"])
    assert on.any() and cp.asnumpy(surface["tsk"])[on].min() > 200.0


def test_the_atmosphere_table_takes_the_merged_ice_fluxes():
    """BudgetTables._x2a with the coupled sea ice is prep_atm_merge's: x2a zeroed, ``+ Faii * ifrac`` where
    ifrac > 0, then ``+ Faox * ofrac`` where ofrac > 0; without it xao's own words."""
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled import x1_budgets
    L = ha.LISTS
    n = 7
    rng = np.random.default_rng(3)
    xao = cp.asarray(rng.normal(size=(n, len(L["xao"]))))
    o2x = cp.asarray(rng.normal(size=(n, len(L["o2x"]))))
    i2x = cp.asarray(rng.normal(size=(n, len(L["i2x"]))))
    ifrac = np.array([0.0, 0.3, 1.0, 0.7, 0.0, 0.05, 0.5])
    frac = np.zeros((n, len(L["fractions_a"])))
    frac[:, L["fractions_a"].index("ifrac")] = ifrac
    frac[:, L["fractions_a"].index("ofrac")] = 1.0 - ifrac
    tables = x1_budgets.BudgetTables(L)
    plain = cp.asnumpy(tables._x2a(xao, o2x))
    merged = cp.asnumpy(tables._x2a(xao, o2x, (i2x, cp.asarray(frac))))
    X, I = cp.asnumpy(xao), cp.asnumpy(i2x)
    for k, name in enumerate(("lwup", "lat", "sen", "evap")):
        np.testing.assert_array_equal(plain[:, k], X[:, L["xao"].index(f"Faox_{name}")])
        m = np.where(ifrac > 0, 0.0 + I[:, L["i2x"].index(f"Faii_{name}")] * ifrac, 0.0)
        m = np.where(1.0 - ifrac > 0, m + X[:, L["xao"].index(f"Faox_{name}")] * (1.0 - ifrac), m)
        np.testing.assert_array_equal(merged[:, k], m)
    np.testing.assert_array_equal(merged[:, 4], cp.asnumpy(o2x)[:, L["o2x"].index("Faoo_h2otemp")])


@pytest.fixture(scope="module")
def supercooled(tmp_path_factory):
    """The aquaplanet's surface below the open ocean's freezing point (-1.8 C), and a namelist with the ocean's
    frazil on."""
    from woof.hex.coupled import aquaplanet_ocean
    d = tmp_path_factory.mktemp("x3frazil")
    out = d / "supercooled.nc"
    aquaplanet_ocean.build(_mesh(), out, t_surface=-2.4, t_bottom=0.5, salinity=34.0)
    nml = d / "namelist.ocean"
    nml.write_text("&frazil_ice\n config_use_frazil_ice_formation = .true.\n/\n")
    return out, nml


def test_frazil_from_a_supercooled_start_reaches_the_ice_and_the_books_close(supercooled):
    """The ocean's frazil (X3): a supercooled start freezes; the ocean's books hold its heat, water and salt;
    the export hands the sea ice what it made (Fioo_frazil, and Fioo_q its latent heat); the ice grows it
    (BL99, where the member books no frazil: WOOF's frazil rows) and its books close."""
    import cupy as cp
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled import seq_diag_e3sm as sd
    from woof.hex.coupled import x1_budgets
    init, nml = supercooled
    with pytest.raises(ha.MpasOceanRefusal, match="sea ice"):
        ha.build_ocean(init, window_s=WINDOW_S, physics_mode="correct", namelist=nml)
    ocean = ha.build_ocean(init, window_s=WINDOW_S, physics_mode="correct", namelist=nml, sea_ice=True)
    assert ocean.opts.frazil_ice_active
    with pytest.raises(ha.MpasOceanRefusal, match="frazil makes sea ice"):
        ha.MpasOceanCoupled({"init": str(init), "coupling_seconds": WINDOW_S, "physics_mode": "correct"},
                            ocean=ocean).step(IcyAtmosphere(ocean, cp).pools, ATM_DT)
    # a prebuilt ocean whose frazil runs at another specific heat than the books' is refused at the start
    cp_key = "config_specific_heat_sea_water"
    kept = ocean.configs[cp_key]
    ocean.configs[cp_key] = 3985.0
    try:
        with pytest.raises(ha.MpasOceanRefusal, match=cp_key):
            ha.MpasOceanCoupled({"init": str(init), "namelist": str(nml), "coupling_seconds": WINDOW_S,
                                 "physics_mode": "correct", "sea_ice": "mpas-seaice", "sea_ice_obs": "prior"},
                                ocean=ocean).step(IcyAtmosphere(ocean, cp).pools, ATM_DT)
    finally:
        ocean.configs[cp_key] = kept
    run = ha.MpasOceanCoupled({"init": str(init), "namelist": str(nml), "coupling_seconds": WINDOW_S,
                               "physics_mode": "correct", "sea_ice": "mpas-seaice", "sea_ice_obs": "prior"},
                              ocean=ocean)
    atm = IcyAtmosphere(ocean, cp)
    steps = int(WINDOW_S / ATM_DT)
    area = ocean.pools["mesh"]["areaCell"][: ocean.n_cells_solve]
    o2x_names = ha.LISTS["o2x"]
    latent = float(ocean.configs["config_frazil_heat_of_fusion"])
    for w in range(WINDOWS):
        _run(run, atm, steps)
        book = run.books[-1]
        assert book["gate"] in ("change", "content") and book["exchange_exact"]
        assert run.ice.conservation.woof_frazil
        # the ocean froze: its heat rose, its water and salt fell by what it made
        assert book["ocean_frazil_j"] > 0.0 and book["ocean_frazil_m3"] < 0.0 and book["ocean_frazil_salt"] < 0.0
        # the export hands the ice the frazil's mass, and its latent heat is the heat the ocean kept
        o2x = run.interval.vector("o2x")
        sent = sd.area_integral(o2x[:, o2x_names.index("Fioo_frazil")], area) * WINDOW_S
        assert sent > 0.0
        assert sd.relative_error(book["ocean_frazil_j"], latent * sent) < 1.0e-12
        if w:
            # the ice grows what the ocean made a window before (its import lags one window): BL99's new ice,
            # which the member books no water or salt for; WOOF's frazil rows close its books
            assert book["ice_frazil_mass"] > 0.0 and book["ice_frazil_salt"] > 0.0
            member = book["ice_conservation"]["mass"]
            assert abs(member["absoluteMassError"] + book["ice_frazil_mass"]) <= 1.0e-9 * book["ice_frazil_mass"]
            assert (abs(book["ice_mass_rel"]) <= x1_budgets.TOLERANCE
                    or abs(book["ice_mass_rel_content"]) <= x1_budgets.CONTENT_TOLERANCE)
        # the energy, with what BL99 and its profile resets leave unclosed counted (the corrected mode's books),
        # is gated as the cold start's: the deposition onto thin snow the supercooled run makes included
        assert book["ice_energy_gate"] in ("change", "content")
        assert abs(book["ice_energy_closed_rel_content"]) <= x1_budgets.CONTENT_TOLERANCE
    assert run.windows == WINDOWS


def test_a_frazil_specific_heat_other_than_the_books_is_refused(tmp_path):
    """The ocean's frazil hands the sea ice heat at config_specific_heat_sea_water and the books count the ocean's
    heat at E3SM's 3.996e3: a namelist naming another value under the coupled frazil is refused by name; one naming
    none (or the same value) gets the books' value."""
    from woof.hex.coupled import hex_atmosphere as ha
    on = "&frazil_ice\n config_use_frazil_ice_formation = .true.\n"
    other = tmp_path / "other.ocean"
    other.write_text(on + " config_specific_heat_sea_water = 3985.0\n/\n")
    with pytest.raises(ha.MpasOceanRefusal, match="config_specific_heat_sea_water"):
        ha.ocean_config(namelist=other, sea_ice=True)
    same = tmp_path / "same.ocean"
    same.write_text(on + " config_specific_heat_sea_water = 3996.0\n/\n")
    assert ha.ocean_config(namelist=same, sea_ice=True)["config_specific_heat_sea_water"] == 3.996e3
    unnamed = tmp_path / "unnamed.ocean"
    unnamed.write_text(on + "/\n")
    assert ha.ocean_config(namelist=unnamed, sea_ice=True)["config_specific_heat_sea_water"] == 3.996e3
    # without the frazil the books never see the frazil's specific heat, so any value runs
    off = tmp_path / "off.ocean"
    off.write_text("&frazil_ice\n config_specific_heat_sea_water = 3985.0\n/\n")
    assert ha.ocean_config(namelist=off)["config_specific_heat_sea_water"] == 3985.0


def test_the_slot_threshold_is_mpas_fractional_threshold():
    """The step-B blend and the open-water override test MPAS's own fractional threshold (config_frac_seaice,
    which the coupled sea ice requires)."""
    from woof.hex.coupled import seaice_coupled
    from woof.hex.mpasphys import seaice_v842
    options = seaice_v842.options_from_MPAS(600.0, config_frac_seaice=True)
    assert np.float32(options.xice_threshold) == np.float32(seaice_coupled.XICE_THRESHOLD)


def test_the_woof_frazil_rows_come_from_one_flux_pass(monkeypatch):
    """With WOOF's frazil rows the member's step sums come from one pass (rows 9 and 11 hold only the frazil's
    terms): the member's own rows 9 and 11 stay zero and WOOF's take that pass's."""
    from woof.hex.mpas_seaice import conservation_check_v842 as cc
    calls = []

    def fake(pools, configs, summation, *, frazil=None):
        calls.append(frazil)
        return np.arange(1.0, 13.0) if frazil else np.where(np.isin(np.arange(12), (9, 11)), 0.0,
                                                            np.arange(1.0, 13.0))
    monkeypatch.setattr(cc, "flux_sums", fake)
    configs = {"config_update_ocean_fluxes": True, "config_thermodynamics_type": "BL99", "config_dt": 1800.0}
    check = cc.ConservationCheck(configs, summation="serial", woof_frazil=True)
    assert check.woof_frazil
    check.compute({}, configs, ringing=False)
    assert calls == [True]
    rows = (*cc.ACCUMULATED["energy"], *cc.ACCUMULATED["mass"], *cc.ACCUMULATED["salt"])
    plain = cc.ConservationCheck(configs, summation="serial")
    plain.compute({}, configs, ringing=False)
    assert [check.values[r] for r in rows] == [plain.values[r] for r in rows]
    assert [check.values[r] for r in cc.WOOF_FRAZIL] == [10.0, 12.0]


def test_the_ice_books_gate_can_fail():
    from woof.hex.coupled import x1_budgets
    report = {q: dict.fromkeys(names, 0.0) for q, names in x1_budgets.ICE_BOOK_WORDS.items()}
    for q in report:
        report[q][x1_budgets.ICE_BOOK_WORDS[q][0]] = 1.0e6
        report[q][x1_budgets.ICE_BOOK_WORDS[q][1]] = 1.0
    good = x1_budgets.ice_books(report)
    x1_budgets._ice_gate(good, x1_budgets.TOLERANCE, x1_budgets.CONTENT_TOLERANCE)
    for q, error in (("mass", 1.0e-3), ("salt", 1.0e-3), ("energy", 1.0e-2)):
        bad = {k: dict(v) for k, v in report.items()}
        bad[q][x1_budgets.ICE_BOOK_WORDS[q][3]] = error
        with pytest.raises(AssertionError, match=f"sea ice's {q}"):
            x1_budgets._ice_gate(x1_budgets.ice_books(bad), x1_budgets.TOLERANCE, x1_budgets.CONTENT_TOLERANCE)
    assert good["ice_energy_gate"] == "member"
    # the corrected mode's books: the energy with its unclosed energy counted, to the change or the content
    for closed, gate in ((0.0, "change"), (1.0e-10, "content"), (1.0e-8, None)):
        woof = {k: dict(v) for k, v in report.items()}
        woof["energy"]["absoluteEnergyError"] = 1.0e-2  # past the exact mode's bound: not what is gated here
        woof["energy"].update(woofUnclosedEnergy=-1.0e-2, woofInitialEnergyLow=0.0, woofAbsoluteEnergyError=closed)
        book = x1_budgets.ice_books(woof)
        if gate is None:
            with pytest.raises(AssertionError, match="unclosed energy counted"):
                x1_budgets._ice_gate(book, x1_budgets.TOLERANCE, x1_budgets.CONTENT_TOLERANCE)
        else:
            x1_budgets._ice_gate(book, x1_budgets.TOLERANCE, x1_budgets.CONTENT_TOLERANCE)
            assert book["ice_energy_gate"] == gate
    # the exact mode's books with the ocean's frazil: the energy is reported, not gated; mass and salt still are
    exact = {k: dict(v) for k, v in report.items()}
    exact["energy"]["absoluteEnergyError"] = 1.0e-2
    frazil = {**x1_budgets.ice_books(exact), "ocean_frazil_j": 1.0}
    x1_budgets._ice_gate(frazil, x1_budgets.TOLERANCE, x1_budgets.CONTENT_TOLERANCE)
    assert frazil["ice_energy_gate"] == "reported"
    bad = {k: dict(v) for k, v in report.items()}
    bad["mass"][x1_budgets.ICE_BOOK_WORDS["mass"][3]] = 1.0e-3
    with pytest.raises(AssertionError, match="sea ice's mass"):
        x1_budgets._ice_gate({**x1_budgets.ice_books(bad), "ocean_frazil_j": 1.0}, x1_budgets.TOLERANCE,
                             x1_budgets.CONTENT_TOLERANCE)


def test_an_unknown_sea_ice_is_refused():
    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.errors import ConfigurationRefusal
    with pytest.raises(ConfigurationRefusal):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice": "cice"})
    with pytest.raises(ConfigurationRefusal):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice_dt": 900.0})
    with pytest.raises(ConfigurationRefusal, match="without the coupled sea ice"):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice_obs": "osisaf"})
    with pytest.raises(ConfigurationRefusal, match="OSI SAF or NSIDC"):
        ha.MpasOceanCoupled({"init": "x.nc", "sea_ice": "mpas-seaice", "sea_ice_obs": "amsr2"})
    ha.MpasOceanCoupled({"init": "x.nc", "sea_ice": "mpas-seaice", "sea_ice_obs": "off"})


def test_the_observed_start_reaches_the_ice_and_the_atmosphere(cold, monkeypatch):
    """--mpas-ocean-sea-ice-obs: a stand-in analysis covers the north (60 % ice poleward of 50N, none below) and
    not the south, so the south keeps the atmosphere's 90 % caps; the ice starts from it, the atmosphere's xice
    takes it before the first window, the thickness is the ladder's and the books close."""
    import cupy as cp
    from woof.hex.coupled import x1_budgets
    from woof.ingest import sea_ice_obs as sio
    calls = []

    def observe(when, lat, lon, *, cell_width_m, source, source_thickness_m=None, **_):
        calls.append((when, source, np.asarray(cell_width_m)))
        fraction = np.where(lat >= 0.0, np.where(lat > 50.0, 0.6, 0.0), np.nan)
        thickness, code = sio.thickness_ladder(lat, source_thickness_m)
        return sio.SeaIceStart(fraction=fraction, thickness_m=thickness, thickness_source=code,
                               receipt={"analysis": source, "stand_in": True})

    monkeypatch.setattr(sio, "observed_sea_ice", observe)
    run, atm = _coupled(cold, sea_ice_obs="nsidc")
    xice0 = cp.asnumpy(atm.pools["sfc_input"]["xice"]).copy()
    _run(run, atm, 1)
    assert len(calls) == 1 and calls[0][1] == "nsidc"
    assert calls[0][0].strftime("%Y-%m-%d_%H:%M:%S") == str(run.ocean.configs["config_start_time"])
    assert np.all(calls[0][2] > 1.0e5)  # the x1.2562 mesh: ~480 km cells
    lat = np.degrees(cp.asnumpy(run.ocean.pools["mesh"]["latCell"][:atm.n]))
    want = np.where(lat >= 0.0, np.where(lat > 50.0, 0.6, 0.0), xice0)
    np.testing.assert_allclose(cp.asnumpy(atm.pools["sfc_input"]["xice"]), want, rtol=1e-6, atol=0.0)
    receipt = run.receipt()["sea_ice"]
    observed = receipt["observed_start"]
    assert observed["analysis"] == "nsidc" and observed["observed"] == {"analysis": "nsidc", "stand_in": True}
    assert observed["cells_covered"] == int((lat >= 0.0).sum())
    assert observed["iced_cells_after"] == int((want > 0.0).sum()) == receipt["iced_cells"]
    assert receipt["thickness_source"].startswith("nsidc start: thickness_ladder")
    # no icedepth in these pools: the hemisphere prior, 1 m north and 0.5 m south, on the iced cells
    vol = cp.asnumpy(run.ice.pools["tracers"]["iceVolumeCategory"]).sum(axis=(1, 2))[:atm.n]
    area = cp.asnumpy(run.ice.pools["tracers"]["iceAreaCategory"]).sum(axis=(1, 2))[:atm.n]
    iced = want > 0.0
    assert iced.any() and (iced & (lat < 0.0)).any()
    np.testing.assert_allclose(vol[iced] / area[iced], np.where(lat[iced] >= 0.0, 1.0, 0.5), rtol=1e-12)
    _run(run, atm, int(WINDOW_S / ATM_DT) - 1)
    assert run.windows == 1
    book = run.books[-1]
    assert book["exchange_exact"], book["exchange_words_differ"]
    assert abs(book["ice_mass_rel"]) <= x1_budgets.TOLERANCE and abs(book["ice_salt_rel"]) <= x1_budgets.TOLERANCE


def test_the_default_start_takes_the_chain_and_falls_back_to_the_prior(capsys):
    """--mpas-ocean-sea-ice-obs unset (user decision 2026-12-17): ``default`` in the corrected mode, ``prior`` in
    the exact mode; ``default`` takes OSI SAF, then NSIDC where OSI SAF covers nothing, and a start neither covers
    keeps the prior start (inputs untouched) with a logged note."""
    import cupy as cp

    from woof.hex.coupled import seaice_start
    from woof.hex.coupled.seaice_coupled import observed_choice, observed_inputs
    from woof.ingest import sea_ice_obs as sio
    assert observed_choice(None) == observed_choice(None, "correct") == "default"
    assert observed_choice(None, "exact") == "prior" and observed_choice("nsidc", "exact") == "nsidc"
    assert seaice_start.DEFAULT_THICKNESS == (sio.NORTH_PRIOR_M, sio.SOUTH_PRIOR_M) == (1.0, 0.5)
    lat = np.array([80.0, 60.0, -70.0, 10.0])
    mesh = {"latCell": cp.asarray(np.radians(lat)), "lonCell": cp.zeros(4),
            "areaCell": cp.full(4, 1.0e10)}
    inputs = seaice_start.SeaIceStartInputs(fraction=np.array([0.9, 0.0, 0.9, 0.0]), air_temperature=np.zeros(4),
                                            thickness=seaice_start.ThicknessSource(given=np.zeros(4)))

    def observe_with(covering):
        calls = []

        def observe(when, la, lo, *, cell_width_m, source, source_thickness_m=None, **_):
            calls.append(source)
            frac = np.where(la >= 0.0, 0.5, np.nan) if source in covering else np.full(la.shape, np.nan)
            thickness, code = sio.thickness_ladder(la, source_thickness_m)
            return sio.SeaIceStart(fraction=frac, thickness_m=thickness, thickness_source=code,
                                   receipt={"analysis": source})
        return observe, calls

    observe, calls = observe_with({"nsidc"})
    got, covered, receipt = observed_inputs(inputs, mesh, "2026-01-01_00:00:00", "default", observe=observe)
    assert calls == list(sio.DEFAULT_CHAIN) == ["osisaf", "nsidc"]
    assert receipt["analysis"] == "nsidc" and receipt["by_default"]
    assert [r["analysis"] for r in receipt["fell_back_from"]] == ["osisaf"]
    np.testing.assert_array_equal(covered, lat >= 0.0)
    np.testing.assert_array_equal(got.fraction, [0.5, 0.5, 0.9, 0.5])
    observe, calls = observe_with({"osisaf", "nsidc"})
    assert observed_inputs(inputs, mesh, "2026-01-01_00:00:00", "default", observe=observe)[2]["analysis"] \
        == "osisaf" and calls == ["osisaf"]
    observe, calls = observe_with(set())
    got, covered, receipt = observed_inputs(inputs, mesh, "2026-01-01_00:00:00", "default", observe=observe)
    assert got is inputs and not covered.any() and calls == ["osisaf", "nsidc"]
    assert receipt["analysis"].startswith("none (default)") and receipt["cells_covered"] == 0
    assert receipt["iced_cells_after"] == receipt["iced_cells_before"] == 2
    assert "--mpas-ocean-sea-ice-obs prior" in capsys.readouterr().err
    # no ocean cell where ice can be: nothing is fetched
    observe, calls = observe_with({"osisaf"})
    tropics = {**mesh, "latCell": cp.asarray(np.radians(np.array([10.0, -20.0, 0.0, 30.0])))}
    receipt = observed_inputs(inputs, tropics, "2026-01-01_00:00:00", "default", observe=observe)[2]
    assert calls == [] and receipt["analysis"].startswith("none (default)")
    # a named analysis is that analysis only, covered or not
    observe, calls = observe_with(set())
    assert observed_inputs(inputs, mesh, "2026-01-01_00:00:00", "osisaf", observe=observe)[2]["analysis"] == "osisaf"
    assert calls == ["osisaf"]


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
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice": "mpas-seaice",
                                                              "mpas_ocean_sea_ice_obs": "osisaf"})):
        assert ha.options()["sea_ice_obs"] == "osisaf"
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice_obs": "off"})):
        assert ha.options()["sea_ice_obs"] is None
    for given, want in ((None, None), ("off", "prior"), ("prior", "prior"), ("default", "default")):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice": "mpas-seaice",
                                                                  "mpas_ocean_sea_ice_obs": given})):
            assert ha.options().get("sea_ice_obs") == want
    with pytest.raises(ValueError, match="sea-ice-obs requires"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "mpas_ocean_sea_ice_obs": "nsidc"})):
            pass
    # the default spelled out is no request
    with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": None, "mpas_ocean_init": None,
                                                              "mpas_ocean_sea_ice": "none"})):
        pass
    with pytest.raises(ValueError, match="--ocean-mode mpas-ocean"):
        with ocean_pwp.forecast_environment(argparse.Namespace(**{**base, "ocean_mode": None,
                                                                  "mpas_ocean_sea_ice": "mpas-seaice"})):
            pass


def _noah_pools(n: int, nsoil: int = 4, levels: int = 3):
    """MPAS's pools as the sea-ice slot sees them (float32 on the device): a mix of open water, partial and full
    ice, snow on some of it, every value a smooth function of the cell."""
    import cupy as cp
    i = np.arange(n, dtype=np.float64)
    w = np.sin(0.37 * i)
    f = lambda v: cp.asarray(np.asarray(v, dtype=np.float32))  # noqa: E731
    xice = np.where(i % 4 == 0, 0.0, np.where(i % 4 == 1, 0.5 + 0.3 * w, 1.0))
    diag = {"acsnom": f(0 * i), "acsnow": f(0 * i), "br": f(0.05 + 0.02 * w), "chs": f(0.012 + 0.002 * w),
            "chs2": f(0.01 + 0 * i), "cpm": f(1004.5 + 0 * i), "cqs2": f(0.01 + 0 * i), "qgh": f(1.5e-3 + 1e-4 * w),
            "qsfc": f(1.2e-3 + 0 * i), "glw": f(240.0 + 20.0 * w), "gsw": f(np.maximum(150.0 * w, 0.0)),
            "grdflx": f(0 * i), "hfx": f(10.0 * w), "qfx": f(1e-5 + 0 * i), "lh": f(25.0 + 0 * i),
            "sfc_albedo": f(0.08 * (1 - xice) + 0.65 * xice), "sfc_emiss": f(0.98 + 0 * i), "sfcrunoff": f(0 * i),
            "z0": f(1e-3 + 0 * i), "znt": f(1e-3 + 0 * i), "sr": f(0.5 + 0.5 * w), "rainncv": f(0.01 + 0.01 * w),
            "raincv": f(0 * i), "potevp": f(0 * i), "snopcx": f(0 * i), "noahres": f(0 * i)}
    sfc = {"snoalb": f(0.75 + 0 * i), "snow": f(30.0 + 10.0 * w), "snowc": f(np.where(w > 0, 1.0, 0.4)),
           "snowh": f(0.1 + 0.05 * w), "skintemp": f(262.0 + 5.0 * w),
           "tslb": f(np.stack([262.0 + 2.0 * k + 3.0 * w for k in range(nsoil)])), "xice": f(xice)}
    shared = {"t3d": f(np.stack([263.0 + 4.0 * w - k for k in range(levels)])),
              "qv3d": f(np.stack([1.2e-3 + 2e-4 * w for _ in range(levels)])),
              "p8w3d": f(np.stack([101000.0 - 480.0 * k + 0 * i for k in range(levels + 1)])),
              "dz8w": f(np.stack([40.0 + 0 * i for _ in range(levels)]))}
    for k, v in (("cpm_sea", 1004.5), ("chs_sea", 0.013), ("chs2_sea", 0.011), ("cqs2_sea", 0.011), ("hfx_sea", 30.0),
                 ("lh_sea", 60.0), ("qfx_sea", 2.4e-5), ("qgh_sea", 3.0e-3), ("qsfc_sea", 3.0e-3)):
        shared[k] = f(v + 0 * i)
    return {"diag_physics": diag, "sfc_input": sfc, "seaice_shared": shared,
            "seaice_module_state": cp.zeros(2, dtype=cp.int32)}


def _copy_pools(pools):
    return {k: ({n: v.copy() for n, v in p.items()} if isinstance(p, dict) else p.copy()) for k, p in pools.items()}


def _ice_flux_surface(n: int, cells) -> dict:
    """Step B's arrays of an ice surface (:func:`.seaice_coupled.ice_surface`): the ice on most coupled cells,
    its fluxes and skin temperature smooth functions of the cell (zero off the ice, as the mapper leaves them)."""
    import cupy as cp
    k = np.arange(n, dtype=np.float64)
    has = np.zeros(n, dtype=bool)
    has[cells] = True
    has &= (k % 7) != 3
    f = lambda v: cp.asarray(np.where(has, v, 0.0).astype(np.float32))  # noqa: E731
    sent = lambda v: cp.asarray(np.where(has, v, 0.0))  # noqa: E731
    return {"has_ice": cp.asarray(has), "hfx": f(-8.0 + 3.0 * np.cos(0.21 * k)), "lh": f(12.0 + 2.0 * np.sin(0.4 * k)),
            "qfx": f(4.0e-6 + 1.0e-6 * np.sin(0.4 * k)), "tsk": f(255.0 + 6.0 * np.cos(0.3 * k)),
            "sent_sen": sent(7.0 + 0.1 * k), "sent_lat": sent(-11.0 - 0.1 * k), "sent_evap": sent(-4.0e-6 + 0 * k)}


def _apply_ice_fluxes(work, surface) -> None:
    """Step B as the slot must apply it, restated: the ice's words on the cells MPAS blends as iced that hold ice."""
    import cupy as cp
    on = (work["xice"] >= np.float32(0.02)) & (work["xice"] <= np.float32(1.0)) & surface["has_ice"]
    for key in ("hfx", "lh", "qfx", "tsk"):
        work[key][...] = cp.where(on, surface[key], work[key])
    work["emiss"][...] = cp.where(on, np.float32(0.95), work["emiss"])


def test_the_atmospheres_noah_sea_ice_takes_the_ices_state():
    """launch_seaice_slot: on the coupled cells MPAS's Noah sea ice with thickness/snow/albedo options 1/1/2 and
    the ice's values, on the others the run's own slot, word for word; the hook leaves the slot alone without ice."""
    import cupy as cp
    from dataclasses import replace
    from types import SimpleNamespace

    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.coupled.seaice_coupled import launch_seaice_slot
    from woof.hex.mpasphys import seaice_v842 as s
    n = 96
    base = _noah_pools(n)
    opts = {"config_frac_seaice": True, "config_microp_scheme": "mp_wsm6", "config_convection_scheme": "off"}
    call = lambda pools: SimpleNamespace(dt=600.0, options=opts, scheme="sf_noah", pools=pools)  # noqa: E731
    cells = np.arange(n)[np.arange(n) % 3 != 2]
    k = np.arange(n, dtype=np.float64)
    surface = {"icedepth": cp.asarray((0.5 + 2.0 * (k % 5)).astype(np.float32)),
               "snowsi": cp.asarray((0.05 * (k % 3)).astype(np.float32)),
               "albsi": cp.asarray((0.55 + 0.01 * (k % 7)).astype(np.float32)), "cells": cp.asarray(cells),
               "rest": cp.asarray(np.setdiff1d(np.arange(n), cells)), **_ice_flux_surface(n, cells)}
    got = _copy_pools(base)
    launch_seaice_slot(call(got), surface)
    own = _copy_pools(base)
    s.launch_slot(call(own))
    ice = _copy_pools(base)
    options = s.options_from_MPAS(600.0, config_frac_seaice=True)
    work = s.seaice_from_MPAS(ice["diag_physics"], ice["sfc_input"], ice["seaice_shared"], options,
                              lsm_scheme="sf_noah", microp_scheme="mp_wsm6", convection_scheme="off")
    for key in ("icedepth", "snowsi", "albsi"):
        work[key][...] = surface[key]
    s.launch_seaice_noah(work, replace(options, seaice_albedo_opt=2, seaice_thickness_opt=1, seaice_snowdepth_opt=1))
    _apply_ice_fluxes(work, surface)
    s.seaice_to_MPAS(work, ice["diag_physics"], ice["sfc_input"], options, lsm_scheme="sf_noah",
                     shared=ice["seaice_shared"])
    rest = np.setdiff1d(np.arange(n), cells)
    changed = 0
    for pool in ("diag_physics", "sfc_input"):
        for name, v in got[pool].items():
            g = cp.asnumpy(v)
            for want, where in ((ice, cells), (own, rest)):
                np.testing.assert_array_equal(g[..., where], cp.asnumpy(want[pool][name])[..., where],
                                              err_msg=f"{pool}/{name}")
            changed += int(np.any(cp.asnumpy(ice[pool][name]) != cp.asnumpy(own[pool][name])))
    assert changed > 0
    assert cp.asnumpy(got["seaice_module_state"]).tolist() == cp.asnumpy(own["seaice_module_state"]).tolist()
    # identity: every cell coupled
    every = _copy_pools(base)
    launch_seaice_slot(call(every), {**surface, "cells": None, "rest": None})
    for pool in ("diag_physics", "sfc_input"):
        for name, v in every[pool].items():
            np.testing.assert_array_equal(cp.asnumpy(v), cp.asnumpy(ice[pool][name]), err_msg=f"{pool}/{name}")
    # step B: the blend MPAS's PBL reads is the ice's fluxes and the open water's, by xice (float32, one IEEE
    # operation each: seaice_to_MPAS)
    x = cp.asnumpy(base["sfc_input"]["xice"])
    on = (x >= np.float32(0.02)) & (x <= 1.0) & cp.asnumpy(surface["has_ice"])
    assert on.sum() > 10 and (~on & (x >= np.float32(0.02))).sum() > 0
    for key, sea in (("hfx", "hfx_sea"), ("lh", "lh_sea"), ("qfx", "qfx_sea")):
        ice_part = cp.asnumpy(surface[key])
        want = x * ice_part + (np.float32(1.0) - x) * cp.asnumpy(base["seaice_shared"][sea])
        np.testing.assert_array_equal(cp.asnumpy(got["diag_physics"][key])[on], want[on], err_msg=key)
    sea_tsk = np.maximum(cp.asnumpy(base["sfc_input"]["skintemp"]), np.float32(271.4))
    want = x * cp.asnumpy(surface["tsk"]) + (np.float32(1.0) - x) * sea_tsk
    np.testing.assert_array_equal(cp.asnumpy(got["sfc_input"]["skintemp"])[on], want[on])
    want = x * np.float32(0.95) + (np.float32(1.0) - x) * np.float32(0.98)
    np.testing.assert_array_equal(cp.asnumpy(got["diag_physics"]["sfc_emiss"])[on], want[on])
    # the books: what the slot applied over the ice, what the ice sent there, what it sent where MPAS sees water
    from woof.hex.coupled.seaice_coupled import new_ice_to_atmosphere
    books = new_ice_to_atmosphere(n)
    launch_seaice_slot(call(_copy_pools(base)), surface, books=books)
    launch_seaice_slot(call(_copy_pools(base)), surface, books=books)
    assert books["seconds"] == 1200.0
    xf = x.astype(np.float64)
    for key, q in (("hfx", "sen"), ("lh", "lat"), ("qfx", "evap")):
        part = cp.asnumpy(surface[key]).astype(np.float64)
        sent = cp.asnumpy(surface[f"sent_{q}"])
        np.testing.assert_array_equal(cp.asnumpy(books[f"{q}_applied"]), np.where(on, (xf * -part) * 600.0, 0.0) * 2.0)
        np.testing.assert_array_equal(cp.asnumpy(books[f"{q}_sent"]), np.where(on, sent * 600.0, 0.0) * 2.0)
        np.testing.assert_array_equal(cp.asnumpy(books[f"{q}_unseen"]), np.where(on, 0.0, sent * 600.0) * 2.0)
    # the hook: no sea ice, the callback itself; with it, the callback until the ice starts
    off = ha.MpasOceanCoupled({"init": "x.nc"})
    assert off.seaice_slot(s.launch_slot, {"module": "seaice_v842"}) is s.launch_slot
    on = ha.MpasOceanCoupled({"init": "x.nc", "sea_ice": "mpas-seaice"})
    seen = []
    hooked = on.seaice_slot(lambda c: seen.append(c), {"module": "seaice_v842"})
    hooked("first")
    assert seen == ["first"] and on.seaice_slot_hooked
    from woof.hex.errors import ConfigurationRefusal
    with pytest.raises(ConfigurationRefusal):
        on.seaice_slot(s.launch_slot, {"module": "rrfs.noah_seaice"})
