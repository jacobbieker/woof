"""The coupled WRF/WRF-Hydro forecast route (woof.wrf_hydro_route and the opt-in's
woof_wrf_hydro.coupled).

The door (``--wrf-hydro``, ``[wrf_hydro]``) and its refusals run in the
default build; with no hydro configuration nothing is attached and the LSM
calls are the default ones.  The coupled pieces need the opt-in
(``WOOF_ENABLE_WRF_HYDRO=1``) and a GPU: HYDRO_ini's network on a synthetic
Fulldom, the water budget across each coupling cycle, the output files, and
a short forecast through the real driver with Noah.  The coupling cycles are
graded against WRF-Hydro's own HYDRO_ini and HYDRO_exe compiled whole in
tests/test_wrf_hydro_coupled_parity.py.
"""

from __future__ import annotations

import datetime
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof import optin

import wrf_hydro_synthetic as synthetic

REASON = optin.unavailable_reason("wrf_hydro")
needs_optin = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")


@pytest.fixture
def no_hydro_env(monkeypatch):
    from woof import wrf_hydro_route as route

    monkeypatch.delenv(route.ENV_NAMELIST, raising=False)
    monkeypatch.delenv(route.ENV_OUTPUT, raising=False)


# -- the door, default build ------------------------------------------------
def test_without_a_hydro_configuration_nothing_is_attached(no_hydro_env):
    from woof.wrf_hydro_route import attach

    driver = SimpleNamespace(fields={})
    assert attach(driver, None, SimpleNamespace(sf_surface_physics=2)) is None
    assert vars(driver) == {"fields": {}}


def test_the_default_lsm_call_takes_no_hydro_keyword(no_hydro_env):
    from woof.core.physics import _wrf_hydro_lsm_kwargs

    assert _wrf_hydro_lsm_kwargs(SimpleNamespace()) == {}


def test_launch_scope_sets_and_restores_the_environment(no_hydro_env, tmp_path):
    import os

    from woof import wrf_hydro_route as route

    toml = tmp_path / "case.toml"
    toml.write_text('[wrf_hydro]\nnamelist = "nl/hydro.namelist"\noutput_dir = "out"\n')
    with route.launch_scope(config=toml):
        assert route.configured() == str((tmp_path / "nl/hydro.namelist").resolve())
        assert os.environ[route.ENV_OUTPUT] == str((tmp_path / "out").resolve())
    assert route.configured() is None
    with route.launch_scope(namelist=tmp_path / "cli.namelist", config=toml):
        assert route.configured() == str((tmp_path / "cli.namelist").resolve())
    assert route.configured() is None


@pytest.mark.parametrize("body,match", [
    ('[wrf_hydro]\nnamelist = "h"\nspeed = 2\n', "unknown"),
    ('[wrf_hydro]\noutput_dir = "o"\n', "namelist"),
])
def test_the_table_is_checked(tmp_path, body, match):
    from woof.wrf_hydro_route import read_table

    p = tmp_path / "c.toml"
    p.write_text(body)
    with pytest.raises(ValueError, match=match):
        read_table(p)


def test_an_ensemble_launch_is_refused(no_hydro_env, tmp_path):
    from woof import wrf_hydro_route as route

    with pytest.raises(NotImplementedError, match="ensemble members"):
        with route.launch_scope(namelist=tmp_path / "hydro.namelist", members=3):
            pass
    assert route.configured() is None
    with route.launch_scope(namelist=tmp_path / "hydro.namelist", members=1):
        assert route.configured()


def test_a_loader_without_the_launch_refuses_the_table(no_hydro_env):
    from woof.wrf_hydro_route import consume_table

    raw = {"grid": {}, "wrf_hydro": {"namelist": "hydro.namelist"}}
    with pytest.raises(ValueError, match="uncoupled"):
        consume_table(raw, "case.toml")
    assert consume_table({"grid": {}}, "case.toml") == {"grid": {}}


def test_a_launch_drops_the_table_for_the_run_config(monkeypatch):
    from woof import wrf_hydro_route as route

    monkeypatch.setenv(route.ENV_NAMELIST, "/x/hydro.namelist")
    raw = {"grid": {}, "wrf_hydro": {"namelist": "hydro.namelist"}}
    assert route.consume_table(raw, "case.toml") == {"grid": {}}


def test_more_than_one_domain_is_refused(monkeypatch):
    from woof import wrf_hydro_route as route

    route.refuse_multiple_domains(3)               # off: nothing to refuse
    monkeypatch.setenv(route.ENV_NAMELIST, "/x/hydro.namelist")
    route.refuse_multiple_domains(1)
    with pytest.raises(NotImplementedError, match="num_nests < 1"):
        route.refuse_multiple_domains(2)


@pytest.mark.parametrize("cfg,match", [
    (dict(sf_surface_physics=3), "Noah"),
    (dict(sf_surface_physics=2, grid_id=2), "nest"),
    (dict(sf_surface_physics=2, sf_urban_physics=1), "urban"),
    (dict(sf_surface_physics=2, sf_surface_mosaic=1), "mosaic"),
    (dict(sf_surface_physics=4, use_adaptive_time_step=True), "adaptive"),
])
def test_attach_refuses_by_name(monkeypatch, cfg, match):
    from woof import wrf_hydro_route as route

    monkeypatch.setenv(route.ENV_NAMELIST, "/x/hydro.namelist")
    with pytest.raises(NotImplementedError, match=match):
        route.attach(SimpleNamespace(fields={}), None, SimpleNamespace(**cfg),
                     start_time=datetime.datetime(2020, 1, 1), dzs=[0.1, 0.3, 0.6, 1.0])


def test_nextgen_and_wrf_hydro_are_not_combined(monkeypatch):
    from woof import wrf_hydro_route as route

    monkeypatch.setenv(route.ENV_NAMELIST, "/x/hydro.namelist")
    with pytest.raises(NotImplementedError, match="NextGen"):
        route.attach(SimpleNamespace(fields={}, hydro=object()), None,
                     SimpleNamespace(sf_surface_physics=4), start_time=None, dzs=None)


def test_the_routing_is_reached_only_through_its_opt_in(monkeypatch):
    from woof import wrf_hydro_route as route

    monkeypatch.setenv(route.ENV_NAMELIST, "/x/hydro.namelist")
    monkeypatch.delenv("WOOF_ENABLE_WRF_HYDRO", raising=False)
    with pytest.raises(optin.OptInUnavailable, match="WRF-Hydro"):
        route.attach(SimpleNamespace(fields={}), None, SimpleNamespace(sf_surface_physics=2),
                     start_time=datetime.datetime(2020, 1, 1), dzs=[0.1, 0.3, 0.6, 1.0])


def test_a_streamed_inventory_of_a_coupled_run_is_refused():
    from woof.io.restart import RestartManifestError, _driver_manifest

    with pytest.raises(RestartManifestError, match="WRF-Hydro"):
        _driver_manifest(SimpleNamespace(wrf_hydro=object()), streaming=True)


def test_wrf_zs_is_real_exe_s():
    from woof.wrf_hydro_route import soil_centres

    zs = soil_centres([0.1, 0.3, 0.6, 1.0])
    f = np.float32
    assert zs.dtype == f
    assert zs[0] == f(f(0.5) * f(0.1))
    assert zs[3] == f(f(zs[2] + f(f(0.5) * f(0.6))) + f(f(0.5) * f(1.0)))
    assert np.allclose(zs, [0.05, 0.25, 0.7, 1.5])


# -- the opt-in's HYDRO_ini and HYDRO_exe -----------------------------------
def _coupled(tmp_path, nx=8, ny=6, **nl):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    mod = optin.load("wrf_hydro")
    coupled = import_module(mod.__name__ + ".coupled")
    path = synthetic.write(tmp_path / "dom", nx=nx, ny=ny, **nl)
    veg = np.full((ny, nx), 10, np.int32)
    veg[:, -1] = 17
    sol = np.full((ny, nx), 6, np.int32)
    sol[:, -1] = 14
    return coupled, coupled.WrfHydroCoupled(
        path, ix=nx, jx=ny, zs=soil_centres([0.1, 0.3, 0.6, 1.0]), vegtyp=veg, soltyp=sol,
        hydro_dt=60.0, start=datetime.datetime(2020, 1, 1), output_dir=tmp_path / "out")


@needs_optin
@pytest.mark.parametrize("edit,match", [
    (dict(sub=0, ov=0, gw=0), "rtFlag"),
    (dict(extra="GWBASESWCRT = 3\n"), "AGGFACTRT"),
    (dict(sub=0, ov=0, extra="GWBASESWCRT = 3\ngwsoilcpl = 1\n"), "gwsoilcpl"),
])
def test_coupled_refusals_name_the_option(tmp_path, edit, match):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    coupled = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    d = tmp_path / "dom"
    synthetic.write(d, nx=8, ny=6)
    nl = synthetic.namelist(**edit)
    if "GWBASESWCRT = 3" in nl:
        nl = nl.replace("GWBASESWCRT = 1\n", "")
    (d / "hydro.namelist").write_text(nl)
    with pytest.raises(NotImplementedError, match=match):
        coupled.WrfHydroCoupled(d / "hydro.namelist", ix=8, jx=6,
                                zs=soil_centres([0.1, 0.3, 0.6, 1.0]),
                                vegtyp=np.full((6, 8), 10), soltyp=np.full((6, 8), 6),
                                hydro_dt=60.0, start=datetime.datetime(2020, 1, 1))


@needs_optin
def test_a_missing_input_is_refused_by_name(tmp_path):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    rd = import_module(optin.load("wrf_hydro").__name__ + ".routing_domain")
    coupled = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    d = tmp_path / "dom"
    synthetic.write(d, nx=8, ny=6)
    for name, word in (("GWBUCKPARM.nc", "GWBUCKPARM_file"), ("LAKEPARM.nc", "route_lake_f"),
                       ("CHANPARM.TBL", "CHANPARM.TBL"), ("Fulldom_hires.nc",
                                                          "GEO_FINEGRID_FLNM")):
        synthetic.write(d, nx=8, ny=6)
        (d / name).unlink()
        with pytest.raises(rd.MissingInput, match=word):
            coupled.WrfHydroCoupled(d / "hydro.namelist", ix=8, jx=6,
                                    zs=soil_centres([0.1, 0.3, 0.6, 1.0]),
                                    vegtyp=np.full((6, 8), 10), soltyp=np.full((6, 8), 6),
                                    hydro_dt=60.0, start=datetime.datetime(2020, 1, 1))


@needs_optin
def test_gw2d_reads_gwhires_and_the_channel_depth(tmp_path):
    from importlib import import_module

    rd = import_module(optin.load("wrf_hydro").__name__ + ".routing_domain")
    nm = import_module(optin.load("wrf_hydro").__name__ + ".namelist")
    d = tmp_path / "dom"
    synthetic.write(d, nx=8, ny=10, agg=1)
    synthetic.write_gw2d(d)
    groups = nm.parse((d / "hydro.namelist").read_text())
    cfg = nm.map_hydro_nlist(groups)
    veg = np.full((10, 8), 10)
    sol = np.full((10, 8), 6)
    veg[:, -1], sol[:, -1] = 17, 14
    kw = dict(base=d, ix=8, jx=10, zs=[0.05, 0.25, 0.7, 1.5], vegtyp=veg, soltyp=sol)
    dom = rd.build(cfg, groups, **kw)
    g = dom.gw2d
    # readGW2d: LTYPE 2 on the edge, no conductivity under LTYPE 0, IHEAD + gwIhShift
    assert (g["ltype"][0] == 2).all() and (g["ltype"][:, -1] == 2).all()
    assert g["ltype"][1, 2] == 0 and g["hycond"][1, 2] == 0
    assert g["ho"][2, 3] == np.float32(np.float32(dom.elrt[2, 3] - np.float32(3.0)
                                                   + np.float32(0.5) * np.float32(2))
                                        + np.float32(0.25))
    # ZELEV is the channel bed, CHAN_DEPTH below the terrain
    net = dom.network
    jj, ii = net["chanyj"] - 1, net["chanxi"] - 1
    assert np.array_equal(net["zelev"], dom.elrt[jj, ii] - np.float32(1.0))
    (d / "gwhires.nc").unlink()
    with pytest.raises(rd.MissingInput, match="gwhires"):
        rd.build(cfg, groups, **kw)


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_hydro_ini_builds_wrf_hydros_gridded_network(tmp_path):
    _, c = _coupled(tmp_path)
    net = c.dom.network
    agg, ixrt, jxrt = 4, 32, 24
    valley = jxrt // 2
    # one channel row from i = 2 to the east edge, broken by a 3-pixel lake
    assert len(net["chanxi"]) == (ixrt - 1) - 3
    # nodes are numbered in raster order (MPP_READ_ROUTEDIM on one process)
    assert (np.diff(net["chanxi"]) > 0).all() and (net["chanyj"] == valley + 1).all()
    typel = net["typel"].tolist()
    into_lake = typel.index(2)
    assert net["lakenode"][into_lake] == 1                      # drains into lake 1
    assert typel[-1] == 1 and typel.count(1) == 1               # the east-edge pour point
    assert net["to_node"][0] == 2 and net["to_node"][into_lake] == -9999
    outlet = net["chanxi"][into_lake]               # 0-based column of the next node
    assert c.dom.ch_netrt[valley, outlet + 3] == 1  # the lake's outlet node
    # channel pixels keep 5 mm retention; CHANPARM by order; CVOL from HLINK_INIT
    assert (c.dom.retention[c.dom.ch_netrt >= 0] == np.float32(5.0)).all()
    assert set(net["bw"].tolist()) == {np.float32(1.6), np.float32(2.4)}
    f = np.float32
    k = 0
    want = f(f(f(net["bw"][k] + f(f(1.0) / net["chsslp"][k]) * net["hlink"][k]) * net["hlink"][k])
             * net["chanlen"][k])
    assert net["cvol"][k] == want
    # north of the valley the steepest descent is south-east: 3.5 m over a
    # diagonal beats 2 m south and 1.5 m east
    assert tuple(c.dom.sdir[:, valley + 3, 5]) == (7, valley + 3, 4)
    assert c.lake_mask.get()[:, -agg:].max() < 0                # cleared under LSM water


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_water_is_conserved_across_each_coupling_cycle(tmp_path):
    import cupy as cp

    _, c = _coupled(tmp_path)
    c.budget_log = []
    ny, nx = c.shape
    smois = cp.full((4, ny, nx), 0.35, cp.float32)
    smois[3] = cp.float32(0.435)                  # saturated at depth: lateral flow
    smois[:, :, -1] = 1.0
    sh2o = smois.copy()
    infx = cp.full((ny, nx), 15.0, cp.float32)
    infx[:, -1] = 0
    sold = cp.full((ny, nx), 0.2, cp.float32)
    sold[:, -1] = 0
    head = cp.zeros((ny, nx), cp.float32)
    for _ in range(6):
        c.exchange(smois=smois, sh2o=sh2o, infxsrt=infx, soldrain=sold, sfcheadrt=head)
        t = c.budget_log[-1]
        # the LSM's soil water and ponded water against what came back plus
        # what left to the channel, the lakes and over the domain edges
        out = (t["lsm_out"] + t["to_channel"] + t["to_lake"] + t["boundary_ov"]
               + t["boundary_sub"])
        assert abs(t["lsm_in"] - out) <= 1e-6 * t["lsm_in"], t
        # the bucket: SOLDRAIN in, its storage change and its baseflow out
        assert abs(t["bucket_in"] - t["soldrain"]) <= 1e-5 * t["soldrain"]
        assert abs(t["bucket_in"] - t["bucket_out"] - t["bucket_change"]) <= 1e-4 * t["bucket_in"]
        # baseflow reaches the channel as QINFLOWBASE, volume for volume
        assert abs(t["qinflowbase"] - t["bucket_out"]) <= 1e-5 * max(t["bucket_out"], 1.0)
    assert float(head.max()) > 0                   # SFCHEADRT handed back to the LSM
    assert any(t["to_lake"] > 0 for t in c.budget_log)
    assert all(q > 0 for _, _, _, q, _ in c.streamflow())


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_streamflow_and_routing_output_files(tmp_path):
    import cupy as cp
    import netCDF4

    _, c = _coupled(tmp_path)
    ny, nx = c.shape
    smois = cp.full((4, ny, nx), 0.3, cp.float32)
    sh2o = smois.copy()
    z = cp.zeros((ny, nx), cp.float32)
    for _ in range(2):
        c.exchange(smois=smois, sh2o=sh2o, infxsrt=z + 1, soldrain=z + 0.1, sfcheadrt=z.copy())
    out = tmp_path / "out"
    lines = (out / "frxst_pts_out.txt").read_text().splitlines()
    assert len(lines) == 3 * 2                     # t0 and two 1-minute frames, 2 points
    first = lines[0].split(",")
    assert first[0] == "       0" and first[1] == "2020-01-01 00:00:00"
    assert first[2].strip() == "1" and len(first) == 7 + 1
    assert lines[-1].startswith("     120,2020-01-01 00:02:00")
    with netCDF4.Dataset(out / "202001010002.CHRTOUT_DOMAIN1") as ds:
        assert np.array_equal(ds["streamflow"][:], c.qlink1.get())
    with netCDF4.Dataset(out / "202001010002.RTOUT_DOMAIN1") as ds:
        assert ds["SOIL_M"].shape == (1, 4, 24, 32)
        assert np.array_equal(ds["sfcheadsubrt"][0][::-1], c.ostate.head.get())


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_short_coupled_noahmp_forecast(tmp_path, monkeypatch):
    """Noah-MP's WRF_HYDRO planes (QTILEDRAIN as well) through the driver."""
    import cupy as cp

    from test_physics_driver import _full_state
    from woof import wrf_hydro_route as route
    from woof.core.dycore import step

    path = synthetic.write(tmp_path / "dom", nx=8, ny=6, dxrt=500.0)
    monkeypatch.setenv(route.ENV_NAMELIST, str(path))
    monkeypatch.setenv(route.ENV_OUTPUT, str(tmp_path / "out"))
    state, cfg, driver = _full_state(
        nx=8, ny=6, sf_surface_physics=4,
        radiation_start_time=datetime.datetime(2020, 6, 1, 12),
        radiation_latitude=np.full((6, 8), 40.0), radiation_longitude=np.full((6, 8), -100.0))
    seam = driver.wrf_hydro
    assert set(seam.planes) == {"sfcheadrt", "infxsrt", "soldrain", "qtiledrain"}
    land = driver.fields["xland"].get() < 1.5
    seam.planes["sfcheadrt"][...] = cp.asarray(np.where(land, 20.0, 0.0).astype(np.float32))
    seam.routing.budget_log = []
    for _ in range(3):
        step(state, cfg)
    assert len(seam.routing.budget_log) == 3
    assert float(seam.planes["infxsrt"].max()) > 0
    for t in seam.routing.budget_log:
        out = (t["lsm_out"] + t["to_channel"] + t["to_lake"] + t["boundary_ov"]
               + t["boundary_sub"])
        assert abs(t["lsm_in"] - out) <= 1e-6 * t["lsm_in"]


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_short_coupled_forecast_through_the_driver(tmp_path, monkeypatch):
    import cupy as cp

    from test_physics_driver import _full_state
    from woof import wrf_hydro_route as route
    from woof.core import noah
    from woof.core.dycore import step
    from woof.io.restart import RestartManifestError, _driver_manifest

    path = synthetic.write(tmp_path / "dom", nx=8, ny=6, dxrt=500.0)
    monkeypatch.setenv(route.ENV_NAMELIST, str(path))
    monkeypatch.setenv(route.ENV_OUTPUT, str(tmp_path / "out"))
    seen = []
    real = noah.launch_noah

    def spy(*a, **k):
        seen.append(k.get("wrf_hydro"))
        return real(*a, **k)

    monkeypatch.setattr("woof.core.physics.launch_noah", spy)
    state, cfg, driver = _full_state(nx=8, ny=6,
                                     radiation_start_time=datetime.datetime(2020, 6, 1, 12))
    seam = driver.wrf_hydro
    land = driver.fields["xland"].get() < 1.5
    seam.planes["sfcheadrt"][...] = cp.asarray(np.where(land, 20.0, 0.0).astype(np.float32))
    seam.routing.budget_log = []
    for _ in range(4):
        step(state, cfg)
    assert len(seen) == 4 and all(p is seam.planes for p in seen)
    assert len(seam.routing.budget_log) == 4          # one exchange per LSM call
    assert float(seam.planes["infxsrt"].max()) > 0    # the LSM wrote INFXSRT from the head
    for t in seam.routing.budget_log:
        out = (t["lsm_out"] + t["to_channel"] + t["to_lake"] + t["boundary_ov"]
               + t["boundary_sub"])
        assert abs(t["lsm_in"] - out) <= 1e-6 * t["lsm_in"]
    history = driver.output_fields()
    assert {"SFCHEADRT", "INFXSRT", "SOLDRAIN"} <= set(history)
    assert (tmp_path / "out" / "frxst_pts_out.txt").is_file()
    manifest = _driver_manifest(driver, digest=True)
    assert "wrf_hydro" not in str(sorted(manifest))
    carried = {k for k in _driver_manifest(driver) if k.startswith("wrf_hydro/")}
    assert {"wrf_hydro/lsm/sfcheadrt", "wrf_hydro/routing/head_rt", "wrf_hydro/routing/cvol",
            "wrf_hydro/routing/z_gw", "wrf_hydro/routing/lake_resht"} <= carried
    with pytest.raises(RestartManifestError, match="WRF-Hydro"):
        _driver_manifest(driver, streaming=True)
    from woof.state_digest import canonical_state_digest
    assert "wrf_hydro/channel" not in seam.digest_arrays()
    clock = SimpleNamespace(dtbc_fp32=float(cfg.dt))
    before = canonical_state_digest(state, clock)
    seam.routing.cvol[0] += cp.float32(1.0)          # routing state enters the digest
    assert canonical_state_digest(state, clock) != before


@pytest.mark.gpu
@requires_gpu
def test_an_uncoupled_forecast_calls_the_lsm_as_before(no_hydro_env, monkeypatch):
    """No [wrf_hydro]: no plane, no attribute, the default Noah call."""
    from test_physics_driver import _full_state
    from woof.core import noah
    from woof.core.dycore import step

    calls = []
    real = noah.launch_noah

    def spy(*a, **k):
        calls.append(set(k))
        return real(*a, **k)

    monkeypatch.setattr("woof.core.physics.launch_noah", spy)
    state, cfg, driver = _full_state()
    assert not hasattr(driver, "wrf_hydro")
    for _ in range(2):
        step(state, cfg)
    assert calls and all("wrf_hydro" not in k for k in calls)
    assert not {"SFCHEADRT", "INFXSRT", "SOLDRAIN"} & set(driver.output_fields())


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_lake_option_3_forecast_runs_its_hybrid_reservoir(tmp_path, monkeypatch):
    """lake_option 3 through the driver: the lake is a USGS persistence /
    level-pool hybrid reading its timeslices (graded word for word in
    tests/test_wrf_hydro_coupled_parity.py)."""
    from test_physics_driver import _full_state
    from woof import wrf_hydro_route as route
    from woof.core.dycore import step

    start = datetime.datetime(2020, 6, 1, 12)
    path = synthetic.write(tmp_path / "dom", nx=8, ny=6, dxrt=500.0)
    synthetic.write_reservoir_da(tmp_path / "dom", start=start, update_seconds=20)
    monkeypatch.setenv(route.ENV_NAMELIST, str(path))
    monkeypatch.setenv(route.ENV_OUTPUT, str(tmp_path / "out"))
    state, cfg, driver = _full_state(nx=8, ny=6, radiation_start_time=start)
    routing = driver.wrf_hydro.routing
    assert routing.reservoir_da is not None
    for _ in range(4):
        step(state, cfg)
    ri = routing.reservoir_da.ri.get().reshape(1, -1)
    assert ri[0, 0] == 1 and ri[0, 6] >= 2          # a hybrid, with timeslice reads made
    assert np.isfinite(routing.channel.lakes.qlakeo.get()).all()


# -- woof checkpoints of the coupled routing ---------------------------------
def _oracle_case(tmp_path, variant, **edits):
    """gen_coupled_inputs' case ``variant`` (the coupled oracle's) in tmp_path,
    its hydro.namelist edited (``key=value``)."""
    from woof import optin as _optin

    oracle = _optin.optional_root() / "wrf_hydro" / "oracle"
    if str(oracle) not in sys.path:
        sys.path.insert(0, str(oracle))
    import gen_coupled_inputs as g
    import gen_restart_inputs as r

    case = WRF_481.get(variant, variant)
    g.write(tmp_path, case)
    nl = tmp_path / "hydro.namelist"
    nl.write_text(r._edit(nl.read_text(), **edits))
    return g, case


WRF_481 = {"reach481": "reach", "musk481": "musk", "reachda481": "reachda"}
COUPLED_VARIANTS = ("", "da", "gw2d", "reach", "musk", "compound", "reachda", "imperv",
                    "reach481", "musk481", "reachda481")


def _routing(g, case, directory, out, variant):
    from importlib import import_module

    from woof.wrf_hydro_route import soil_centres

    mod = import_module(optin.load("wrf_hydro").__name__ + ".coupled")
    veg, sol = g.vegsoil(case)
    nx, ny, _ = g.GRIDS[case]
    return mod.WrfHydroCoupled(directory / "hydro.namelist", ix=nx, jx=ny,
                               zs=soil_centres(g.DZS), vegtyp=veg, soltyp=sol,
                               hydro_dt=g.HYDRO_DT, start=datetime.datetime(2020, 1, 1),
                               output_dir=out,
                               version="wrf_481" if variant in WRF_481 else "wrf_471")


def _couple(c, g, case, n):
    import cupy as cp

    sm, sh, infx, sold = g.cycles(case)[n - 1]
    nx, ny, _ = g.GRIDS[case]
    c.exchange(smois=cp.asarray(sm), sh2o=cp.asarray(sh), infxsrt=cp.asarray(infx),
               soldrain=cp.asarray(sold), sfcheadrt=cp.zeros((ny, nx), cp.float32),
               tslb=cp.full((g.NSOIL, ny, nx), 285.0, cp.float32))


def _outputs(directory):
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())
            if not p.name.endswith((".CHRTOUT_DOMAIN1", ".RTOUT_DOMAIN1"))} | {
        p.name: _nc_words(p) for p in sorted(directory.iterdir())
        if p.name.endswith((".CHRTOUT_DOMAIN1", ".RTOUT_DOMAIN1"))}


def _nc_words(path):
    import netCDF4

    with netCDF4.Dataset(str(path)) as ds:
        ds.set_auto_maskandscale(False)
        return {k: np.asarray(v[...]).tobytes() for k, v in ds.variables.items()}


@needs_optin
@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("variant", COUPLED_VARIANTS)
def test_a_resumed_routing_takes_the_words_of_one_never_stopped(tmp_path, variant):
    """Four coupling cycles straight, against two, a checkpoint (host copies of
    checkpoint_arrays and the metadata) into a routing built afresh, and two
    more: every carried array, the clocks and counters, and every output
    file (frxst_pts_out.txt, CHRTOUT/RTOUT, the HYDRO_RST files rst_dt = 2
    writes) the same, word for word."""
    import cupy as cp

    g, case = _oracle_case(tmp_path / "dom", variant, rst_dt=2)
    straight = _routing(g, case, tmp_path / "dom", tmp_path / "straight", variant)
    for n in range(1, 5):
        _couple(straight, g, case, n)
    first = _routing(g, case, tmp_path / "dom", tmp_path / "split", variant)
    for n in (1, 2):
        _couple(first, g, case, n)
    arrays = {k: cp.asnumpy(v) for k, v in first.checkpoint_arrays().items()}
    meta = first.checkpoint_metadata()
    resumed = _routing(g, case, tmp_path / "dom", tmp_path / "split", variant)
    resumed.validate_checkpoint(meta, arrays)
    resumed.restore_checkpoint(meta, arrays, cp.asarray)
    for n in (3, 4):
        _couple(resumed, g, case, n)
    want, got = straight.checkpoint_arrays(), resumed.checkpoint_arrays()
    assert set(want) == set(got)
    for k in want:
        assert cp.asnumpy(want[k]).tobytes() == cp.asnumpy(got[k]).tobytes(), k
    assert straight.checkpoint_metadata() == resumed.checkpoint_metadata()
    assert _outputs(tmp_path / "straight") == _outputs(tmp_path / "split")
    assert any(p.name.startswith("HYDRO_RST.") for p in (tmp_path / "split").iterdir())


@needs_optin
@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("edit,match", [
    (dict(channel_option=2), "channel_option"),
    (dict(DTRT_CH=5), "dtrt_ch"),
    (dict(rt_option=2), "rt_option"),
])
def test_a_routing_checkpoint_into_another_setup_is_refused_by_name(tmp_path, edit, match):
    import cupy as cp

    g, case = _oracle_case(tmp_path / "a", "")
    c = _routing(g, case, tmp_path / "a", None, "")
    _couple(c, g, case, 1)
    arrays = {k: cp.asnumpy(v) for k, v in c.checkpoint_arrays().items()}
    meta = c.checkpoint_metadata()
    if "channel_option" in edit:
        g2, case2 = _oracle_case(tmp_path / "b", "reach")
    else:
        g2, case2 = _oracle_case(tmp_path / "b", "", **edit)
    other = _routing(g2, case2, tmp_path / "b", None, "")
    with pytest.raises(ValueError, match=match):
        other.validate_checkpoint(meta, arrays)
    newer = _routing(g, case, tmp_path / "a", None, "reach481")
    with pytest.raises(ValueError, match="version"):
        newer.validate_checkpoint(meta, arrays)


def _driver_run(tmp_path, monkeypatch, name, *, namelist=None, steps=0, version=None):
    """A short Noah forecast through the driver, coupled to the synthetic
    domain unless ``namelist`` is False."""
    from test_physics_driver import _full_state
    from woof import wrf_hydro_route as route
    from woof.core.dycore import run_steps

    if namelist is False:
        monkeypatch.delenv(route.ENV_NAMELIST, raising=False)
        monkeypatch.delenv(route.ENV_OUTPUT, raising=False)
    else:
        path = namelist or synthetic.write(tmp_path / f"dom-{name}", nx=8, ny=6, dxrt=500.0)
        monkeypatch.setenv(route.ENV_NAMELIST, str(path))
        monkeypatch.setenv(route.ENV_OUTPUT, str(tmp_path / f"out-{name}"))
    if version is None:
        monkeypatch.delenv(route.ENV_VERSION, raising=False)
    else:
        monkeypatch.setenv(route.ENV_VERSION, version)
    state, cfg, driver = _full_state(nx=8, ny=6,
                                     radiation_start_time=datetime.datetime(2020, 6, 1, 12))
    if namelist is not False:
        import cupy as cp

        land = driver.fields["xland"].get() < 1.5
        driver.wrf_hydro.planes["sfcheadrt"][...] = cp.asarray(
            np.where(land, 20.0, 0.0).astype(np.float32))
    if steps:
        run_steps(state, cfg, steps)
    return state, cfg, driver


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_coupled_forecast_resumed_from_a_checkpoint_is_word_for_word(tmp_path, monkeypatch):
    """Six steps straight against three, a checkpoint, a resume in a fresh
    process state and three more: the two final checkpoints are the same
    archive, every array (the routing's under wrf_hydro/) and the header."""
    from test_restart import _assert_restart_equal
    from woof.core.dycore import run_steps
    from woof.io import restart

    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "straight", steps=6)
    straight = restart.write_restart(tmp_path / "straight.npz", state, cfg)
    state2, cfg2, _ = _driver_run(tmp_path, monkeypatch, "split", steps=3)
    middle = restart.write_restart(tmp_path / "middle.npz", state2, cfg2)
    header = restart.read_restart_header(middle)
    assert header["driver"]["wrf_hydro"]["routing"]["elapsed"] > 0
    state3, cfg3, driver3 = _driver_run(tmp_path, monkeypatch, "split")
    restart.restore_restart(middle, state3, cfg3)
    run_steps(state3, cfg3, 3)
    resumed = restart.write_restart(tmp_path / "resumed.npz", state3, cfg3)
    _assert_restart_equal(resumed, straight)
    with np.load(resumed, allow_pickle=False) as data:
        assert any(k.startswith("wrf_hydro/routing/") for k in data.files)
    a = (tmp_path / "out-straight" / "frxst_pts_out.txt").read_text()
    b = (tmp_path / "out-split" / "frxst_pts_out.txt").read_text()
    assert a == b and a


@needs_optin
@pytest.mark.gpu
@requires_gpu
def test_a_mismatched_resume_is_refused_by_name(tmp_path, monkeypatch):
    from woof.io import restart

    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "a", steps=2)
    coupled = restart.write_restart(tmp_path / "coupled.npz", state, cfg)
    # the routing into a run without --wrf-hydro
    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "b", namelist=False)
    with pytest.raises(restart.RestartMismatchError, match="not coupled to WRF-Hydro"):
        restart.restore_restart(coupled, state, cfg)
    # another WRF-Hydro tree
    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "c", version="wrf_481")
    with pytest.raises(restart.RestartMismatchError, match="WRF-Hydro version"):
        restart.restore_restart(coupled, state, cfg)
    # another routing option
    path = synthetic.write(tmp_path / "dom-d", nx=8, ny=6, dxrt=500.0, rt_option=2)
    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "d", namelist=path)
    with pytest.raises(restart.RestartMismatchError, match="routing option rt_option"):
        restart.restore_restart(coupled, state, cfg)
    # an uncoupled checkpoint into a coupled run: refused, unless RESTART_FILE
    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "e", namelist=False, steps=2)
    uncoupled = restart.write_restart(tmp_path / "uncoupled.npz", state, cfg)
    state, cfg, _ = _driver_run(tmp_path, monkeypatch, "f")
    with pytest.raises(restart.RestartMismatchError, match="carries no routing state"):
        restart.restore_restart(uncoupled, state, cfg)
    # ... unless the hydro.namelist restarts the routing from a HYDRO_RST file,
    # as WRF restarts it
    from importlib import import_module

    restart_file = import_module(optin.load("wrf_hydro").__name__ + ".restart_file")
    path = synthetic.write(tmp_path / "dom-g", nx=8, ny=6, dxrt=500.0)
    _, _, driver = _driver_run(tmp_path, monkeypatch, "g", namelist=path)
    restart_file.write(driver.wrf_hydro.routing, tmp_path / "dom-g" / "HYDRO_RST.g")
    path.write_text(path.read_text().replace("RESTART_FILE = ''", "RESTART_FILE = 'HYDRO_RST.g'"))
    state, cfg, driver = _driver_run(tmp_path, monkeypatch, "h", namelist=path)
    assert driver.wrf_hydro.restarts_from_file()
    start = driver.wrf_hydro.routing.start
    restart.restore_restart(uncoupled, state, cfg)
    # WRF-Hydro's clock starts at the resume time, as a WRF restart's does
    elapsed = restart.read_restart_header(uncoupled)["elapsed_seconds"]
    assert driver.wrf_hydro.routing.now() == start + datetime.timedelta(seconds=round(elapsed))


@pytest.mark.gpu
@requires_gpu
def test_a_checkpoint_without_wrf_hydro_is_unchanged(no_hydro_env, tmp_path):
    """No --wrf-hydro: no wrf_hydro/ array and no header entry."""
    from test_physics_driver import _full_state
    from woof.core.dycore import run_steps
    from woof.io import restart

    state, cfg, driver = _full_state()
    run_steps(state, cfg, 1)
    path = restart.write_restart(tmp_path / "plain.npz", state, cfg)
    assert "wrf_hydro" not in restart.read_restart_header(path)["driver"]
    with np.load(path, allow_pickle=False) as data:
        assert not any(k.startswith("wrf_hydro") for k in data.files)
