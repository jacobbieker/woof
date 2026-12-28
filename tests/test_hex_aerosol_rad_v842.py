"""WRF's aer_opt 1 and 2 in the MPAS v8.4.2 suite route's RRTMG shortwave (woof.hex.mpasphys.aerosol_rad_v842).

* the keys are the WRF route's; off is the route as before; what the route cannot serve is refused by name;
* the auxinput15 records are staged on the cells by the WRF cut, from the straight run's start after a resume;
* on the device the per-band optics are the WRF kernels' words on the call's sounding, handed to the shortwave
  where Thompson's enter, and the call without the keys hands it none.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import requires_gpu
from tests.test_hex_swint_v842 import _route
from woof.hex.mpasphys import aerosol_rad_v842 as ar

F = np.float32
GRID = ["aer_opt=2", "aer_aod550_opt=2", "aer_auxinput15=aux_<date>.nc", "aer_auxinput15_interval=3600"]


def test_the_keys_select_the_aerosol():
    plain = _route([])
    assert _route(["aer_opt=0"]).receipt() == plain.receipt() and plain.aerosol_radiation is None
    assert "aerosol_radiation" not in plain.receipt()
    assert _route(["aer_opt=1"]).receipt()["aerosol_radiation"] == {"aer_opt": 1}
    fixed = _route(["aer_opt=2", "aer_aod550_val=0.3", "aer_type=3"]).aerosol_radiation
    assert fixed.option == 2 and not fixed.gridded and fixed.wrf().aer_aod550_val == 0.3
    assert _route(GRID).aerosol_radiation.gridded


@pytest.mark.parametrize("physics, message", [
    (["aer_opt=3"], "mp_thompson_aerosols"),
    (["aer_opt=1", "aer_type=2"], "read only under aer_opt=2"),
    (["aer_aod550_val=0.3"], "read only under aer_opt=2"),
    (["aer_opt=2", "aer_type=4"], "aer_type must be"),
    (["aer_opt=2", "aer_ssa_val=1.5"], "fixed-value bounds"),
    (["aer_opt=2", "aer_aod550_opt=2"], "needs aer_auxinput15"),
    (["aer_opt=2", "aer_auxinput15=x.nc"], "would do nothing"),
    (["aer_opt=one"], "an integer"),
    (["aer_opt=1", "swint_opt=2"], "FARMS takes no"),
    (["aer_opt=1", "config_radt_sw_scheme=off"], "RRTMG shortwave"),
    (["aer_opt=1", "config_radt_sw_backend=native-cpu"], "needs radiation_sw on hex-cuda"),
    (["aer_opt=2", "config_radt_sw_backend=native-cpu"], "needs radiation_sw on hex-cuda"),
    (["aer_opt=1", "config_microp_scheme=mp_thompson_aerosols"], "hands its own aerosol"),
])
def test_what_the_route_cannot_serve_is_refused(physics, message):
    with pytest.raises(ValueError, match=message):
        _route(physics)


def test_gridded_fields_need_one_card_and_a_fixed_mesh():
    gridded, fixed = _route(GRID), _route(["aer_opt=2"])
    refusal = lambda config, **kw: ar.runtime_refusal(config, **{**dict(execution=None, moving=None), **kw})
    assert refusal(gridded) is None and refusal(gridded, moving=SimpleNamespace(fixed_mesh=True)) is None
    assert "moving region" in refusal(gridded, moving=SimpleNamespace())
    assert "same-host rank" in refusal(gridded, execution=object())
    # a checkpointed or resumed run of one card (features_v842.CyclingExecution)
    assert refusal(gridded, execution=SimpleNamespace(single_card=True), moving=SimpleNamespace(fixed_mesh=True)) is None
    assert refusal(fixed, execution=object(), moving=SimpleNamespace()) is None
    assert refusal(_route([])) is None


def _session(config, start="2026-06-21_00:00:00"):
    clock = SimpleNamespace(start_time=SimpleNamespace(stamp=lambda: start), elapsed=0)
    return SimpleNamespace(config=config, native=SimpleNamespace(
        clock_state=clock, get_table=lambda name: (np.array(F(171.25)), ())))


def test_a_resumed_run_reads_the_straight_runs_records(monkeypatch):
    from woof.hex import aerosol_inputs
    asked = []

    def stage(cfg, start, *, mesh, run_seconds, cells):
        asked.append((start, run_seconds))
        offsets = np.array(aerosol_inputs.run_offsets(cfg, run_seconds))
        return np.stack([np.full((1, 4), k, F) for k in range(offsets.size)]), offsets
    monkeypatch.setattr(aerosol_inputs, "stage_user_aerosol", stage)
    monkeypatch.setattr(aerosol_inputs, "file_cells", lambda grid, mesh: None)
    config = _route(GRID)
    origin = datetime(2026, 6, 21)
    # the straight run, and one resumed 90 minutes in
    for start, begun in (("2026-06-21_00:00:00", 0.0), ("2026-06-21_01:30:00", 5400.0)):
        session = _session(config, start)
        receipt = ar.attach(session, mesh=None, grid=None, origin=origin, run_seconds=4 * 3600.0)
        assert asked[-1] == (origin, 4 * 3600.0) and receipt["offsets_seconds"] == [0.0, 3600.0, 7200.0, 10800.0]
        for model, record in ((5400.0, 1), (7199.0, 1), (7200.0, 2), (12000.0, 3)):
            session.native.clock_state.elapsed = model - begun      # the MPAS clock starts at the checkpoint
            got = ar._user_inputs(session, config.aerosol_radiation.wrf(), 4)
            assert (got["AOD5502D"] == record).all(), (start, model)
    with pytest.raises(ValueError, match="ported framework's clock"):
        ar.attach(SimpleNamespace(config=config, native=SimpleNamespace()), mesh=None, grid=None, origin=origin,
                  run_seconds=1.0)
    assert ar.attach(_session(_route(["aer_opt=2"])), mesh=None, grid=None, origin=origin, run_seconds=1.0) is None


@pytest.mark.parametrize("carried, seconds", [(None, 7200.0), ("2026-06-20_22:30:00", 12600.0)])
def test_the_runtime_stages_from_the_straight_runs_start(monkeypatch, carried, seconds):
    asked = {}
    monkeypatch.setattr(ar, "attach", lambda session, **kw: asked.update(kw) or "receipt")
    run = dict(arguments=SimpleNamespace(grid=None, init="init.nc"), mesh="mesh", steps=24, dt=300.0, execution=None,
               layout=SimpleNamespace(configs={"config_start_time": "2026-06-21_00:00:00"}),
               moving=carried and SimpleNamespace(fixed_mesh=True, origin_time=carried))
    session = SimpleNamespace(config=_route(GRID))
    assert ar.attach_run(session, **run) == "receipt"
    assert asked == dict(mesh="mesh", grid="init.nc", run_seconds=seconds,
                         origin=datetime(2026, 6, 20, 22, 30) if carried else datetime(2026, 6, 21))
    with pytest.raises(ValueError, match="moving region"):
        ar.attach_run(session, **{**run, "moving": SimpleNamespace(origin_time=None)})


@pytest.mark.parametrize("physics", [[], ["aer_opt=2"]])
def test_the_bound_call_hands_the_engine_the_source(physics):
    """bind_native_pools and shortwave_slot on stand-in pools: the engine gets this module's source, the unmodified
    qv and the terrain with the keys, and none of them without."""
    from woof.hex.mpasphys.rrtmg_sw_v842 import SCALAR_OUTPUTS, bind_native_pools, shortwave_slot
    n, nl = 4, 3
    zeros = lambda *shape: np.zeros(shape, F)
    seen = {}

    def engine_call(fields, surface, p8w, t8w, **options):
        seen.update(options)
        return dict({name: zeros(n) for name in SCALAR_OUTPUTS}, rthratensw=zeros(nl, n))
    prepared = {name: zeros(nl + 1, n) for name in (
        "pres_hyd_p", "t_p", "dz_p", "pi_p", "qvrad_p", "qcrad_p", "qirad_p", "qsrad_p", "pres2_hyd_p", "t2_p")}
    prepared["qv_p"] = np.arange((nl + 1) * n, dtype=F).reshape(nl + 1, n)
    height = np.arange(4 * n, dtype=F).reshape(4, n)

    class Provider(dict):
        pass
    provider = Provider(
        prepared=prepared, diag_physics=dict({name: zeros(n) for name in SCALAR_OUTPUTS}, cldfrac=zeros(nl, n),
                                             sfc_albedo=zeros(n), o3clim=zeros(nl, n)),
        scalar_state=dict(dt_radtsw=F(1800.0), has_reqc=0, has_reqi=0, has_reqs=0), constants=dict(degrad=1.0, dpd=1.0),
        mesh=dict(zgrid=height, latCell=zeros(n), lonCell=zeros(n), indexToCellID=np.arange(n)),
        sfc_input={name: zeros(n) for name in ("skintemp", "snow", "xice", "xland")},
        atm_input=dict(pin=zeros(59)), tend_physics=dict(rthratensw=zeros(nl, n)))
    provider.session = _session(_route(physics))
    provider.session.layout = SimpleNamespace(dimensions=dict(nVertLevels=nl, nCellsSolve=n))
    provider.native = SimpleNamespace(get_table=lambda name: (np.array(1.0, F),))
    provider.values = {}
    provider.rrtmg_sw_v842_resources = SimpleNamespace(driver_controls=lambda options, **kw: dict(o3input=0),
                                                       radiation_sw_from_MPAS=engine_call)
    call = SimpleNamespace(time_seconds=0.0, itimestep=1, options=dict(config_microp_re=False,
                                                                       config_microp_scheme="mp_wsm6"))
    bind_native_pools(provider, call)
    call.pools = {**provider, **provider.values}
    shortwave_slot(call)
    if not physics:
        assert not {"aerosol_source", "aerosol_qv", "ht"} & set(seen)
        return
    assert seen["aerosol_source"].__module__ == ar.__name__
    assert np.array_equal(seen["aerosol_qv"], prepared["qv_p"][:nl]) and np.array_equal(seen["ht"], height[0])


NC, NZ = 24, 30


def _sounding(cp):
    rng = np.random.default_rng(9)
    faces = np.linspace(1.0e5, 2.0e3, NZ + 1)[None] * rng.uniform(0.97, 1.0, (NC, 1))
    levels = lambda lo, hi: np.linspace(lo, hi, NZ)[None] * rng.uniform(0.99, 1.0, (NC, 1))
    device = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=F))
    return dict(p=device(0.5 * (faces[:, 1:] + faces[:, :-1])), t=device(levels(295, 215)), qv=device(levels(0.012, 1e-6)),
                dz=device(levels(150, 900)), ht=device(rng.uniform(0, 1500, NC)), p8w=device(faces),
                latitude=device(rng.uniform(-80, 80, NC)), longitude=device(rng.uniform(0, 359.9, NC)))


@requires_gpu
@pytest.mark.gpu
def test_the_user_optics_are_the_wrf_kernels():
    import cupy as cp
    from woof.core.aer_opt2 import UserAerosolFrames, optics_device
    column, session = _sounding(cp), _session(_route(GRID))
    depth = np.linspace(0.02, 1.4, NC, dtype=F)
    session.user_aerosol = (UserAerosolFrames([0.0], depth[None, None], ["AOD5502D"]), datetime(2026, 6, 21))
    provider = SimpleNamespace(session=session, native=session.native)
    got = ar.source(provider, SimpleNamespace(time_seconds=600.0))(cp, **column)
    tau, ssa, asy, *_ = optics_device(*(column[n] for n in ("p", "t", "qv", "dz", "ht")), options=(2, 1, 1, 1),
                                      inputs={"AOD5502D": depth}, nlayers=NZ + 1)
    for name, want in dict(tauaer=tau, ssaaer=ssa, asyaer=asy).items():
        assert np.array_equal(cp.asnumpy(got[name]), cp.asnumpy(want)), name
    assert float(got["tauaer"].max()) > 0 and got["tauaer"].shape == (NC, 14, NZ + 1)


@requires_gpu
@pytest.mark.gpu
def test_the_climatology_is_the_wrf_kernels_at_wrfs_longitudes():
    import cupy as cp
    from woof.core import rrtmg_aerosol_optics as optics
    from woof.core.rrtmg_sw import load_sw_tables
    column, session = _sounding(cp), _session(_route(["aer_opt=1"]))
    provider = SimpleNamespace(session=session, native=session.native)
    got = ar.source(provider, SimpleNamespace(time_seconds=0.0))(cp, **column)
    tables = load_sw_tables(aer_opt=1)
    east = cp.asnumpy(column["longitude"])
    monthly = optics.aer1_climatology_device(
        column["latitude"], cp.asarray(np.where(east > 180, east - F(360), east).astype(F)), tables.aer1_climatology)
    aerod, *_ = optics.aer1_time_pressure_device(monthly, F(171.25), column["p"], column["p8w"], tables.aer1_climatology)
    for name, want in zip(("tauaer", "asyaer", "ssaaer"), optics.aer1_sw_optics_device(aerod, NZ + 1, tables)):
        assert np.array_equal(cp.asnumpy(got[name]), cp.asnumpy(want)), name
    assert float(got["tauaer"].max()) > 0


@requires_gpu
@pytest.mark.gpu
def test_the_shortwave_takes_the_optics_only_when_given():
    import cupy as cp
    from woof.hex.mpasphys.rrtmg_sw_v842 import MPASShortwave, PROFILE_OUTPUTS
    column = _sounding(cp)
    seen = []

    def swrad(fields, surface, p8w, t8w, **options):
        seen.append(options)
        return dict.fromkeys((*PROFILE_OUTPUTS, "rthratensw"), cp.zeros((NC, NZ), dtype=cp.float32))
    engine = SimpleNamespace(cp=cp, rrtmg_swrad=swrad)
    fields = dict(p3d=column["p"].T, t3d=column["t"].T, dz8w=column["dz"].T)
    asked = {}

    def source(cp_, **sounding):
        asked.update(sounding)
        return "optics"
    common = dict(lat_cell=column["latitude"] * F(0.017453292), lon_cell=column["longitude"] * F(0.017453292),
                  microp_scheme="mp_thompson", config_microp_re=False, degrad=0.017453292)
    call = lambda **more: MPASShortwave.radiation_sw_from_MPAS(
        engine, fields, {}, column["p8w"].T, column["p8w"].T, **common, **more)
    call()
    call(aerosol_source=source, aerosol_qv=column["qv"].T, ht=column["ht"])
    assert seen[0]["aer_opt"] == 0 and "aerosol" not in seen[0]
    assert seen[1]["aer_opt"] == 2 and seen[1]["aerosol"] == "optics"
    for name in ("p", "t", "qv", "dz", "ht", "p8w"):
        assert np.array_equal(cp.asnumpy(asked[name]), cp.asnumpy(column[name])), name
        assert asked[name].flags.c_contiguous
    assert np.abs(cp.asnumpy(asked["longitude"] - column["longitude"])).max() < 1e-3
