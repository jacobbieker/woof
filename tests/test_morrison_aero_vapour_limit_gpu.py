"""RunConfig.morrison_aero_vapour_limit (FQ25): aerosol-aware Morrison never takes more vapour than a cell holds."""
import numpy as np
import pytest

SPECIES = "th qv qc qr qi qs qg ni ns nr ng nc".split()
NZ, NCOL, DZ = 32, 4096, 500.0


def _saturation(temperature, pressure):
    """Goff-Gratch mixing ratios over water and ice; ice capped at water, as the scheme does."""
    log10 = np.log10
    water = 100 * 10 ** (-7.90298 * (373.16 / temperature - 1) + 5.02808 * log10(373.16 / temperature)
                         - 1.3816e-7 * (10 ** (11.344 * (1 - temperature / 373.16)) - 1)
                         + 8.1328e-3 * (10 ** (-3.49149 * (373.16 / temperature - 1)) - 1) + log10(1013.246))
    ice = 100 * 10 ** (-9.09718 * (273.16 / temperature - 1) - 3.56654 * log10(273.16 / temperature)
                       + 0.876793 * (1 - temperature / 273.16) + log10(6.1071))
    water = np.minimum(water, 0.5 * pressure)
    ice = np.minimum(np.where(temperature < 273.16, ice, water), water)
    return tuple(0.622 * e / (pressure - e) for e in (water, ice))


def _columns():
    """Cold air near saturation above a mixed-phase and warm layer; column 0's top cell is the reported failure."""
    rng = np.random.default_rng(1)
    shape = (NZ, 1, NCOL)
    pressure = np.geomspace(90000, 2000, NZ)[:, None, None] * np.ones(shape)
    temperature = rng.uniform(140, 235, shape)
    temperature[:12] = rng.uniform(235, 300, (12, 1, NCOL))
    water, ice = _saturation(temperature, pressure)
    near = np.where(rng.random(shape) < 0.4, rng.uniform(0.997, 1.003, shape), rng.uniform(0.2, 1.6, shape))

    def some(low, high, share):
        return np.where(rng.random(shape) < share, 10 ** rng.uniform(low, high, shape), 0.0)
    a = {"qv": np.where(rng.random(shape) < 0.5, water, ice) * near,
         "qc": np.where(temperature > 233, some(-9, -3, 0.4), some(-13, -6, 0.1)),
         "qr": np.where(temperature > 250, some(-9, -3, 0.3), 0.0),
         "qi": some(-13, -4, 0.6), "qs": some(-13, -4, 0.4), "qg": some(-13, -4, 0.3),
         "nc": np.full(shape, 2.5e8)}
    for number, mass, low, high in (("ni", "qi", 2, 7), ("ns", "qs", 1, 5), ("nr", "qr", 1, 5), ("ng", "qg", 1, 4)):
        a[number] = np.where(a[mass] > 0, 10 ** rng.uniform(low, high, shape), 0.0)
    a["pres"], a["pii"], a["dz"] = pressure, (pressure / 1e5) ** (287 / 1004.5), np.full(shape, DZ)
    a["th"] = temperature / a["pii"]
    cell = (NZ - 1, 0, 0)
    for name in ("qc", "qr", "qs", "qg", "nr", "ns", "ng"):
        a[name][cell] = 0.0
    for name, value in (("th", 379.0826110839844), ("pii", 0.41714218258857727), ("pres", 4688.0732421875),
                        ("qv", 5.928347590611338e-09), ("qi", 5.827779659739463e-06), ("ni", 2904201.25)):
        a[name][cell] = value
    return {name: value.astype(np.float32) for name, value in a.items()}


def _run(columns, limit, dt, **inputs):
    import cupy as cp
    from woof.core.morrison_aero import launch_morrison_aero
    fields = {name: cp.asarray(value) for name, value in columns.items()}
    surface = [cp.zeros((1, NCOL), cp.float32) for _ in range(7)]
    launch_morrison_aero(*(fields[n] for n in SPECIES + ["pii", "pres", "dz"]), *surface, dt,
                         positive_sedimentation=True, vapour_limit=limit, **inputs)
    out = {name: cp.asnumpy(fields[name]) for name in SPECIES}
    out["rain"] = cp.asnumpy(surface[0])
    return out


def _air_mass(columns):
    """kg m-2 of each cell, by the density the scheme turns fallen water into rain with: the dry air's in a plain run."""
    from woof.core.kernels import fast_fix_text
    given = {name: value.astype(np.float64) for name, value in columns.items()}
    moist = 1 + 461.6 / 287 * given["qv"] if fast_fix_text("morrison_aero") else 1.0
    return given["pres"] / (287 * given["th"] * given["pii"] * moist) * DZ


@pytest.mark.gpu
@pytest.mark.parametrize("dt", [5.0, 20.0, 60.0])
def test_vapour_stays_non_negative_and_only_columns_that_went_negative_move(dt):
    columns = _columns()
    wrf, limited = _run(columns, False, dt), _run(columns, True, dt)
    negative = wrf["qv"] < 0
    assert negative.sum() > 500
    # native WRF 4.6.1 gives -4.049e-06 in this cell
    assert wrf["qv"][NZ - 1, 0, 0] == pytest.approx(-4.049e-6, rel=1e-3)
    assert (limited["qv"] >= 0).all()
    untouched = ~negative.any(axis=0)
    assert untouched.sum() > 2000
    for name in SPECIES + ["rain"]:
        assert np.isfinite(limited[name]).all(), name
        assert np.array_equal(limited[name][..., untouched].view(np.uint32),
                              wrf[name][..., untouched].view(np.uint32)), name

    # water: the column's total and the rain it lost add up as well as they do in WRF
    mass = _air_mass(columns)

    def water(state):
        return sum(state[n].astype(np.float64) for n in ("qv", "qc", "qr", "qi", "qs", "qg")) * mass
    start = water(columns).sum(0)

    def water_error(state):
        return np.abs((water(state).sum(0) + state["rain"] - start) / start).max()
    assert water_error(limited) < 1.05 * water_error(wrf) < 1e-6

    # energy: in a cell of ice and vapour only, warming is the latent heat of the vapour lost
    dry = negative & (columns["qc"] == 0) & (columns["qr"] == 0)
    before = columns["th"].astype(np.float64) * columns["pii"]

    def energy_error(state):
        warming = state["th"].astype(np.float64) * columns["pii"] - before
        latent = 3.15e6 - 2370 * before + 0.3337e6
        return np.abs(1004.5 * (1 + 0.887 * columns["qv"]) * warming
                      + latent * (state["qv"].astype(np.float64) - columns["qv"]))[dry].max()
    assert energy_error(limited) < 1.2 * energy_error(wrf)


def _inputs(case):
    """What the scheme reads with a cumulus scheme's detrainment, or with prescribed aerosol (aercu_opt = 2)."""
    import cupy as cp
    shape = (NZ, 1, NCOL)
    if case == "cumulus":
        rate = np.random.default_rng(2).uniform(0, 2e-8, (3,) + shape).astype(np.float32)
        return dict(zip(("qrcuten", "qscuten", "qicuten"), map(cp.asarray, rate)))
    full = {"w": 0.5, "kzh_up": 5.0, "efcg": 0.0, "efig": 0.0, "efsg": 0.0, "wact": 0.0}
    return dict({name: cp.full(shape, value, cp.float32) for name, value in full.items()}, aercu_opt=2,
                aerocu=cp.full((10,) + shape, 0.3, cp.float32), ccn=cp.zeros((7,) + shape, cp.float32))


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["cumulus", "aerosol"])
def test_the_other_inputs_keep_vapour_non_negative_too(case):
    columns = _columns()
    wrf, limited = (_run(columns, limit, 20.0, **_inputs(case)) for limit in (False, True))
    negative = wrf["qv"] < 0
    assert negative.any() and (limited["qv"] >= 0).all()
    untouched = ~negative.any(axis=0)
    assert untouched.sum() > 1000
    for name in SPECIES + ["rain"]:
        assert np.isfinite(limited[name]).all(), name
        assert np.array_equal(limited[name][..., untouched].view(np.uint32),
                              wrf[name][..., untouched].view(np.uint32)), name


@pytest.mark.gpu
def test_vapour_that_arrives_negative_is_filled_by_the_largest_condensate():
    """Transport can hand the scheme negative vapour: one species that holds enough gives it back, with its heat."""
    columns = _columns()
    top, filled, empty = NZ - 1, slice(10, 40), slice(40, 70)     # nothing falls into the top level
    for cells in (filled, empty):
        for name in ("qc", "qr", "qi", "qs", "qg", "ni", "nr", "ns", "ng"):
            columns[name][top, 0, cells] = 0.0
        columns["th"][top, 0, cells] = 170.0 / columns["pii"][top, 0, cells]
        columns["qv"][top, 0, cells] = -1e-6
    for mass, number, part in (("qi", "ni", slice(10, 25)), ("qs", "ns", slice(25, 40))):
        columns[mass][top, 0, part], columns[number][top, 0, part] = 1e-4, 1e4
    wrf, limited = _run(columns, False, 20.0), _run(columns, True, 20.0)
    assert (wrf["qv"][top, 0, filled] < 0).all()
    assert (limited["qv"][top, 0, filled] >= 0).all()
    # with no condensate there is nothing to give: WRF's words
    assert (limited["qv"][top, 0, empty] < 0).all()
    for name in SPECIES:
        assert np.array_equal(limited[name][top, 0, empty].view(np.uint32), wrf[name][top, 0, empty].view(np.uint32)), name

    def cell(state, name):
        return state[name][top, 0, filled].astype(np.float64)
    pii, before = cell(columns, "pii"), cell(columns, "th") * cell(columns, "pii")
    warming = cell(limited, "th") * pii - before
    latent = 3.15e6 - 2370 * before + 0.3337e6
    given = cell(limited, "qv") - cell(columns, "qv")
    assert (given >= 0.99e-6).all()
    assert np.abs(1004.5 * warming + latent * given).max() < 0.03 * (latent * given).min()
    mass = _air_mass(columns)

    def water(state, rain=0.0):
        return ((sum(state[n].astype(np.float64) for n in ("qv", "qc", "qr", "qi", "qs", "qg")) * mass).sum(0)
                + rain)[0, filled]
    start = water(columns)
    assert np.abs(water(limited, limited["rain"]) / start - 1).max() < 1e-6


@pytest.mark.gpu
@pytest.mark.parametrize("on", [True, False])
def test_a_run_hands_the_correction_to_the_kernel(on, monkeypatch):
    """The limit is a launch argument; the run's setting must reach it."""
    import cupy as cp
    from types import SimpleNamespace
    from woof.config import RunConfig
    from woof.core import microphysics, morrison, morrison_aero

    class Launched(Exception):
        pass

    def launch(*args, **kwargs):
        raise Launched(kwargs["vapour_limit"])
    monkeypatch.setattr(morrison_aero, "launch_morrison_aero", launch)
    monkeypatch.setattr(morrison, "_prepare_fields", lambda *a: None)
    monkeypatch.setattr(morrison, "launch_exner", lambda *a: None)
    monkeypatch.setattr(microphysics, "save_pre_mp_theta", lambda state: None)
    field = cp.zeros((4, 1, 4), cp.float32)
    names = ("p thb phb thp php qv qc qr qi qs qg ni ns nr ng nc effc effi effs effr").split()
    state = SimpleNamespace(scratch=lambda shape, name: cp.zeros(shape, cp.float32),
                            w=cp.zeros((5, 1, 4), cp.float32), **dict.fromkeys(names, field))
    cfg = RunConfig(nx=4, ny=1, nz=4, dx=3000.0, dy=3000.0, ztop=8000.0, dt=5.0, run_seconds=0.0,
                    moist=True, mp_physics=40, morrison_aero_vapour_limit=on)
    with pytest.raises(Launched) as seen:
        morrison_aero.apply(state, cfg, 5.0)
    assert seen.value.args == (on,)


@pytest.mark.gpu
def test_the_same_holds_in_fast_numerics():
    """The production default: the battery pins strict, and fast lets the two variants contract differently."""
    from _numerics_child import run
    run(__file__, ["test_vapour_stays_non_negative_and_only_columns_that_went_negative_move",
                   "test_the_other_inputs_keep_vapour_non_negative_too",
                   "test_vapour_that_arrives_negative_is_filled_by_the_largest_condensate"], "fast", "0")
