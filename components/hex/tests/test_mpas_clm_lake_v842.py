"""WRF's CLM lake on the MPAS-A v8.4.2 path (woof.hex.mpasphys.clm_lake_v842).

* the physics driver runs ``clm_lake_init`` once, at the start of the first step
  before any surface scheme, and ``clm_lake`` on every land-surface step after the
  land surface, sea ice and surface diagnostics and before the PBL, only when
  ``config_clm_lake_backend = 'hex-cuda'``; without it nothing runs (the receipt's
  ``service_backends``, written only when a service leaves its default, lists
  ``clm_lake: off``);
* the configurations whose lake words the route does not carry are refused by name;
* the glue reads MPAS's own words on R2-shaped pools (owned cells first, halo
  after) and every lake call IS WRF's lake kernel on the same inputs: the
  service's columns are replayed through woof.core.lake (lakeini, then Lake) on a
  WRF-shaped (2, 4) grid from inputs formed here independently of the service
  (MPAS's lsm_from_MPAS SWDOWN and RAINBL), and the initial lake state, every
  step's lake state, every surface output and the lakeini water hand-back agree
  bit for bit; halo cells and non-lake cells are never written.
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys.driver_v842 import (PhysicsDriver, PhysicsManager,
                                           SlotRegistry, resolve_namelist)

ON = "\n&hex_mpasphys\nconfig_clm_lake_backend = 'hex-cuda'\n/\n"


def deck(suite='mesoscale_reference', **options):
    values = {'config_physics_suite': suite, **options}
    return '&physics\n' + '\n'.join(f'{k} = {v!r}' for k, v in values.items()) + '\n/'


def _driver(text):
    config = resolve_namelist(text)

    class Hooks:
        def __init__(self):
            self.operations = []

        def invoke(self, operation, call):
            self.operations.append(operation)

        def restart_state(self):
            return {}

        def restore_restart_state(self, payload):
            pass
    hooks = Hooks()
    registry = SlotRegistry()
    for slot in config.selectors:
        if config.active(slot):
            registry.register(slot, config.selectors[slot], config.backends[slot],
                              lambda call, h=hooks: h.operations.append(call.slot))
    driver = PhysicsDriver(config, PhysicsManager(config, 360), registry, hooks)
    driver.initialize(None)
    hooks.operations.clear()
    return config, driver, hooks


def test_driver_runs_the_lake_after_the_land_surface_and_before_the_pbl():
    config, driver, hooks = _driver(deck() + ON)
    for step, time in ((1, 0), (2, 360), (3, 720)):
        hooks.operations.clear()
        driver.begin_step(itimestep=step, time_seconds=time, pools=None)
        ops = hooks.operations
        assert ops.count("clm_lake_init") == (step == 1)
        if step == 1:
            assert ops.index("clm_lake_init") < ops.index("allocate_forall_physics")
            assert ops.index("clm_lake_init") < ops.index("surface_layer")
        assert ops.count("clm_lake") == 1
        at = ops.index("clm_lake")
        assert ops[at - 1] == "atmphys_sfc_diagnostics"
        assert ops[at + 1] == "allocate_pbl"
        assert ops.index("land_surface") < at
        for rk in (1, 2, 3):
            driver.physics_get_tend(rk_step=rk, dynamics_substep=1, pools=None)
        driver.finish_step(pools=None)
    call = next(c for c in driver.calls if c["operation"] == "clm_lake")
    assert call["backend"] == "hex-cuda"
    assert call["time_seconds"] == 720
    assert config.receipt()["service_backends"]["clm_lake"] == "hex-cuda"


def test_without_the_service_nothing_runs_and_the_receipt_is_unchanged():
    config, driver, hooks = _driver(deck())
    driver.begin_step(itimestep=1, time_seconds=0, pools=None)
    assert not {"clm_lake", "clm_lake_init"} & set(hooks.operations)
    assert "service_backends" not in config.receipt()
    with pytest.raises(ValueError, match="unsupported clm_lake service backend"):
        resolve_namelist(deck() + "\n&hex_mpasphys\nconfig_clm_lake_backend = 'native-cpu'\n/\n")


@pytest.mark.parametrize("options, match", [
    (dict(config_lsm_scheme='off'), "no land surface"),
    (dict(config_sst_update=True), "config_sst_update"),
    (dict(config_sstdiurn_update=True), "config_sstdiurn_update"),
    (dict(config_oml1d=True), "ocean mixed layer"),
    (dict(config_pbl_interval='00:30:00'), "config_pbl_interval"),
])
def test_configurations_the_lake_does_not_carry_are_refused_by_name(options, match):
    resolve_namelist(deck(**options))      # each runs without the lake
    with pytest.raises(ValueError, match=match):
        resolve_namelist(deck(**options) + ON)


def test_routes_without_a_lake_carrier_are_refused_by_name():
    from woof.hex.mpasphys.clm_lake_v842 import refusal
    config = resolve_namelist(deck() + ON)
    layout = SimpleNamespace(configs={"config_do_restart": False})
    plain = SimpleNamespace(samehost_devices=None)
    assert refusal(plain, config, layout, moving=None, execution=None) is None
    restart = SimpleNamespace(configs={"config_do_restart": True})
    assert "native-file restart" in refusal(plain, config, restart, moving=None, execution=None)
    assert "moving" in refusal(plain, config, layout, moving=object(), execution=None)
    assert "same-host" in refusal(plain, config, layout, moving=None, execution=object())
    assert "same-host" in refusal(SimpleNamespace(samehost_devices="0,1"), config, layout,
                                  moving=None, execution=None)


def _sidecar(path, lat, lon, mask, depth):
    import netCDF4
    from woof.hex import surface_inputs as si
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("nCells", lat.size)
        dataset.createVariable("LAKEMASK", "i4", ("nCells",))[:] = mask
        dataset.createVariable("LAKE_DEPTH", "f4", ("nCells",))[:] = depth
        dataset.setncattr("LAKE_DEPTH_FLAG", np.int32(1))
        dataset.setncattr("LAKEFLAG", np.int32(1))
        dataset.setncattr("schema", si.SCHEMA)
        dataset.createVariable("latCell", "f8", ("nCells",))[:] = lat
        dataset.createVariable("lonCell", "f8", ("nCells",))[:] = np.mod(lon, 2 * np.pi)
        dataset.setncattr("provenance_json", "{}")
    return path


def test_statics_come_from_the_mesh_sidecar_and_are_refused_without_it(tmp_path):
    pytest.importorskip("cupy")  # the plan imports the seam's GPU array module; a CPU-only runner has none
    from woof.hex.mpasphys.clm_lake_v842 import bind_statics
    lat = np.radians(np.linspace(40.0, 41.0, 6))
    lon = np.radians(np.linspace(-84.0, -83.0, 6))
    mesh = SimpleNamespace(arrays={"latCell": lat, "lonCell": lon})
    layout = SimpleNamespace(dimensions={"nCellsSolve": 5})
    native = SimpleNamespace()
    arguments = SimpleNamespace(surface_statics=None, grid=str(tmp_path / "m.grid.nc"), mesh="m",
                                static=None, init=None)
    with pytest.raises(ValueError, match="woof hex surface-statics"):
        bind_statics(native, mesh, layout, arguments)
    _sidecar(tmp_path / "m.surface_statics.nc", lat, lon, [1, 0, 1, 0, 0, 1], [12.5, 10, 3.25, 10, 10, 9])
    receipt = bind_statics(native, mesh, layout, arguments)
    assert receipt["lake_cells"] == 2           # owned cells only
    np.testing.assert_array_equal(native.clm_lake_statics["lakemask"], np.float32([1, 0, 1, 0, 0]))
    np.testing.assert_array_equal(native.clm_lake_statics["lake_depth"], np.float32([12.5, 10, 3.25, 10, 10]))
    assert native.clm_lake_statics["lake_depth_flag"] == 1
    other = SimpleNamespace(arrays={"latCell": lat + 0.01, "lonCell": lon})
    with pytest.raises(Exception, match="other cells"):
        bind_statics(native, other, layout, arguments)


# ---------------------------------------------------------------------------------------------------------------
# E1: every lake call on R2-shaped pools is WRF's lake kernel on the same inputs.
# ---------------------------------------------------------------------------------------------------------------
GRID = (2, 4)
NL, NC, HALO = 6, 8, 3
LAKES = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=np.float32)
DEPTH = np.array([12.5, 10.0, 10.0, 3.25, 10.0, 41.0, 160.0, 10.0], np.float32)
#: one frozen lake (MPAS's init made it land ice) that lakeini hands back to lake water.
FROZEN = 5
ISWATER, ISICE = 17, 15
OUTPUT_FIELDS = (("diag_physics", "hfx"), ("diag_physics", "lh"), ("diag_physics", "grdflx"),
                 ("sfc_input", "skintemp"), ("diag_physics", "qfx"), ("diag_physics", "t2m"),
                 ("diag_physics", "th2m"), ("diag_physics", "q2"), ("diag_physics", "sfc_albedo"))


class _Provider:
    """The device pool views' surface the lake glue reads: owned cells first, then halo (NaN, never read)."""

    def __init__(self, cp, rng):
        self.cp = cp
        n = NC + HALO

        def vec(lo, hi, dtype=np.float32):
            a = np.full(n, np.nan, np.float32) if dtype == np.float32 else np.full(n, -9, dtype)
            a[:NC] = rng.uniform(lo, hi, NC).astype(dtype) if dtype == np.float32 else rng.integers(lo, hi, NC)
            return cp.asarray(a.astype(dtype))
        self.sfc = {"skintemp": vec(275.0, 295.0), "sst": vec(275.0, 295.0), "snow": vec(0.0, 0.0), "xice": vec(0.0, 0.0),
                    "xland": vec(1.0, 1.0), "isltyp": vec(1, 15, np.int32), "ivgtyp": vec(1, 15, np.int32)}
        host = {k: cp.asnumpy(v) for k, v in self.sfc.items()}
        lake = LAKES == 1
        host["xland"][:NC][lake] = 2.0
        host["ivgtyp"][:NC][lake] = ISWATER
        host["isltyp"][:NC][lake] = 14
        # MPAS's own sea-ice initialization turns frozen water into land ice (xland = 1, ivgtyp = isice).
        host["xice"][FROZEN], host["xland"][FROZEN], host["ivgtyp"][FROZEN] = 0.9, 1.0, ISICE
        host["isltyp"][FROZEN] = 16
        host["snow"][FROZEN] = 3.0
        self.sfc = {k: cp.asarray(v) for k, v in host.items()}
        self.diag = {}
        self.mesh = {"latCell": cp.asarray(np.radians(rng.uniform(20.0, 60.0, n)).astype(np.float32)),
                     "lonCell": cp.asarray(np.radians(rng.uniform(-90.0, -70.0, n)).astype(np.float32))}
        self.rng = rng
        self.refresh()
        self.session = SimpleNamespace(
            config=SimpleNamespace(lake_state=None), start_time=datetime(2022, 11, 17, 12),
            layout=SimpleNamespace(dimensions={"nVertLevels": NL, "nCellsSolve": NC}),
            native=SimpleNamespace(clm_lake_statics=dict(lakemask=LAKES.copy(), lake_depth=DEPTH.copy(),
                                                         lake_depth_flag=1, lake_mask_flag=1)))
        self.native = SimpleNamespace(get_field=lambda pool, name: np.array(ISWATER, np.int32))
        self.scalar_state = {"xice_threshold": np.float32(0.5)}

    def refresh(self):
        """A new step's words: what MPAS's schemes left in the pools before the lake glue."""
        cp, rng, n = self.cp, self.rng, NC + HALO

        def vec(lo, hi):
            a = np.full(n, np.nan, np.float32)
            a[:NC] = rng.uniform(lo, hi, NC)
            return cp.asarray(a)

        def prof(lo, hi, levels=NL):
            a = np.full((levels, n), np.nan, np.float32)
            a[:, :NC] = rng.uniform(lo, hi, (levels, NC))
            return cp.asarray(a)
        p = np.full((NL + 1, n), np.nan, np.float32)
        p[:, :NC] = np.linspace(1.0e5, 2.0e4, NL + 1, dtype=np.float32)[:, None] - rng.uniform(0, 800, NC)
        self.prepared = {"t_p": prof(270.0, 300.0), "qv_p": prof(1e-3, 1.2e-2), "u_p": prof(-12.0, 12.0),
                         "v_p": prof(-12.0, 12.0), "dz_p": prof(40.0, 80.0), "pres2_hyd_p": cp.asarray(p)}
        self.diag.update(gsw=vec(0.0, 700.0), sfc_albedo=vec(0.06, 0.2), glw=vec(250.0, 400.0),
                         sfc_emiss=vec(0.95, 0.99), rainncv=vec(0.0, 2.0), raincv=vec(0.0, 1.0),
                         hfx=vec(-50.0, 200.0), lh=vec(0.0, 300.0), grdflx=vec(-50.0, 50.0),
                         qfx=vec(0.0, 1e-4), t2m=vec(270.0, 300.0), th2m=vec(270.0, 300.0),
                         q2=vec(1e-3, 1e-2))

    def __getitem__(self, key):
        return {"prepared": self.prepared, "diag_physics": self.diag, "sfc_input": self.sfc,
                "mesh": self.mesh, "scalar_state": self.scalar_state}[key]


def _host(cp, value):
    return np.array(cp.asnumpy(cp.asarray(value)), copy=True)


def _words(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


@pytest.mark.parametrize("micro, convection", [("mp_thompson", "cu_ntiedtke"), ("mp_wsm6", "off")])
def test_every_lake_call_is_wrf_lake_kernel_on_the_same_inputs(micro, convection):
    import cupy as cp
    from woof.core.lake import initialize_lake
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    provider = _Provider(cp, np.random.default_rng(7))
    pools = {"diag_physics": provider.diag, "sfc_input": provider.sfc}
    initial = {name: _host(cp, provider.sfc[name]) for name in provider.sfc}
    lat = _host(cp, provider.mesh["latCell"])
    call = SimpleNamespace(dt=60.0, options={"config_microp_scheme": micro,
                                             "config_convection_scheme": convection})
    columns = lake_init_step(provider, call)
    assert columns.column_count == int(LAKES.sum())

    # WRF: lakeini on a (2, 4) grid of the same owned cells, from MPAS's initial surface.
    def grid(values):
        values = np.asarray(values)
        return cp.asarray(np.ascontiguousarray(values[..., :NC]).reshape(values.shape[:-1] + GRID))
    wrf = {"tsk": grid(initial["skintemp"]), "isltyp": grid(initial["isltyp"]), "snow": grid(initial["snow"]),
           "xice": grid(initial["xice"]), "xland": grid(initial["xland"]), "ivgtyp": grid(initial["ivgtyp"]),
           "lakemask": grid(LAKES)}
    replay = initialize_lake(
        wrf, latitude=grid(np.degrees(lat.astype(np.float64)).astype(np.float32)), lake_depth=grid(DEPTH),
        lake_depth_flag=1, use_lakedepth=1, lakedepth_default=50.0, iswater=ISWATER, xice_threshold=0.5)
    for name in ("lake_columns", "lake_static", "lake_latitude"):
        got = _host(cp, columns.fields[name])
        np.testing.assert_array_equal(_words(_host(cp, wrf[name])),
                                      _words(got.reshape(got.shape[:-1] + GRID)), err_msg=name)
    # lakeini's hand-back of the frozen lake to water reaches MPAS's pools, owned cells only.
    for name in ("xice", "xland", "ivgtyp"):
        got = _host(cp, provider.sfc[name])
        np.testing.assert_array_equal(got[:NC], _host(cp, wrf[name]).reshape(-1), err_msg=name)
        np.testing.assert_array_equal(got[NC:], initial[name][NC:], err_msg=name)
    assert _host(cp, provider.sfc["xland"])[FROZEN] == 2.0
    assert _host(cp, provider.sfc["ivgtyp"])[FROZEN] == ISWATER

    for index in range(4):
        provider.refresh()
        before = {(pool, name): _host(cp, pools[pool][name]) for pool, name in OUTPUT_FIELDS}
        diag = {name: _host(cp, provider.diag[name]) for name in provider.diag}
        prepared = {name: _host(cp, provider.prepared[name]) for name in provider.prepared}
        columns.step(provider, call)
        after = {(pool, name): _host(cp, pools[pool][name]) for pool, name in OUTPUT_FIELDS}

        # MPAS's lsm_from_MPAS words, formed here: SWDOWN = gsw/(1-albedo), RAINBL = 0 + rainncv + raincv.
        swdown = (diag["gsw"] / (np.float32(1.0) - diag["sfc_albedo"])).astype(np.float32)
        rain = np.zeros(NC + HALO, np.float32)
        if micro != "off":
            rain = rain + diag["rainncv"]
        if convection != "off":
            rain = rain + diag["raincv"]
        for (pool, name), value in before.items():
            wrf[{"skintemp": "tsk", "t2m": "t2", "th2m": "th2", "sfc_albedo": "albedo"}.get(name, name)] = grid(value)
        wrf.update(glw=grid(diag["glw"]), emiss=grid(diag["sfc_emiss"]), swdown=grid(swdown))
        atmosphere = {"temperature": grid(prepared["t_p"][:1]), "p_interface": grid(prepared["pres2_hyd_p"][:2]),
                      "dz": grid(prepared["dz_p"][:1]), "qv": grid(prepared["qv_p"][:1]),
                      "u": grid(prepared["u_p"][:1]), "v": grid(prepared["v_p"][:1])}
        replay.step(wrf, atmosphere, dt=60.0, precipitation=grid(rain))
        np.testing.assert_array_equal(
            _words(_host(cp, wrf["lake_columns"])),
            _words(_host(cp, columns.fields["lake_columns"]).reshape(-1, *GRID)), err_msg=f"call {index}")
        lake = LAKES == 1
        for (pool, name), value in after.items():
            wrf_name = {"skintemp": "tsk", "t2m": "t2", "th2m": "th2", "sfc_albedo": "albedo"}.get(name, name)
            np.testing.assert_array_equal(_words(value[:NC]), _words(_host(cp, wrf[wrf_name]).reshape(-1)),
                                          err_msg=f"call {index}: {name}")
            # non-lake cells keep MPAS's words; halo cells are never written
            np.testing.assert_array_equal(_words(value[:NC][~lake]), _words(before[pool, name][:NC][~lake]))
            np.testing.assert_array_equal(_words(value[NC:]), _words(before[pool, name][NC:]))
            assert (_words(value[:NC][lake]) != _words(before[pool, name][:NC][lake])).any() or name == "sfc_albedo"


def test_the_lake_refuses_a_lake_cell_this_run_holds_as_land():
    import cupy as cp
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    provider = _Provider(cp, np.random.default_rng(3))
    provider.sfc["xland"][0] = 1.0
    provider.sfc["xice"][0] = 0.0
    with pytest.raises(ValueError, match="LAKEMASK marks 1 cells"):
        lake_init_step(provider, SimpleNamespace(dt=60.0, options={}))


# ---------------------------------------------------------------------------------------------------------------
# Review follow-ups: refusal causes, sidecar lookup, lakeini's threshold, the service receipt.
# ---------------------------------------------------------------------------------------------------------------
def test_a_checkpoint_route_refusal_names_what_built_the_route():
    from fractions import Fraction
    from woof.hex.mpasphys.checkpoint_v842 import CheckpointRoute
    from woof.hex.mpasphys.clm_lake_v842 import refusal
    config = resolve_namelist(deck() + ON)
    layout = SimpleNamespace(configs={"config_do_restart": False})
    plain = SimpleNamespace(samehost_devices=None)

    def route(**values):
        built = CheckpointRoute()
        built.fixed_mesh = True
        for name, value in values.items():
            setattr(built, name, value)
        return built
    # A correct-mode deck whose streams write a native restart: no checkpoint or moving flag was given.
    text = refusal(plain, config, layout, moving=route(restart_output=(Fraction(21600), "restart.$Y.nc")),
                   execution=None)
    assert "native restart output stream ('restart', every 21600 s)" in text
    assert "output_interval to 'none'" in text
    assert "--checkpoint-hours" not in text and "--restart-from" not in text and "moving" not in text.split("(")[0]
    text = refusal(plain, config, layout, moving=route(checkpoint_seconds=(Fraction(3600),)), execution=None)
    assert "--checkpoint-hours" in text and "restart output stream" not in text
    assert "--restart-from" in refusal(plain, config, layout, moving=route(cli_restart=True), execution=None)
    assert "correct-mode native restart" in refusal(plain, config, layout, moving=route(native_restart=True),
                                                    execution=None)
    # A moving region (a route that is not on the run's fixed mesh) is still named, and nothing runs.
    assert "moving region" in refusal(plain, config, layout, moving=SimpleNamespace(), execution=None)
    assert refusal(plain, config, layout, moving=None, execution=None) is None


def test_the_sidecar_lookup_is_the_doors(tmp_path):
    from woof.hex import surface_inputs as si
    from woof.hex.mpasphys.clm_lake_v842 import bind_statics, statics_candidates, statics_path
    static = tmp_path / "statics" / "m.static.nc"
    static.parent.mkdir()
    init = tmp_path / "init" / "m.init.nc"
    init.parent.mkdir()
    door = dict(surface_statics=None, static=str(static), init=str(init))
    # --grid given: the door's own candidates, in its order.
    grid = tmp_path / "m.grid.nc"
    named = SimpleNamespace(grid=str(grid), mesh="m", **door)
    assert statics_candidates(named) == si.default_candidates(grid, static, "m")
    # No --grid on the MPAS route: the init carries the grid, then --static's places.
    no_grid = SimpleNamespace(grid=None, mesh="m", **door)
    assert statics_candidates(no_grid) == si.default_candidates(init, static, "m")
    beside_static = si.default_path(static, "m")
    beside_static.write_bytes(b"")
    assert statics_path(no_grid) == beside_static
    beside_static.unlink()
    # No --mesh: the builder's own default beside --static still answers (it needs no mesh name).
    no_mesh = SimpleNamespace(grid=None, mesh=None, **door)
    assert statics_candidates(no_mesh) == (si.builder_default_path(static),)
    si.builder_default_path(static).write_bytes(b"")
    assert statics_path(no_mesh) == si.builder_default_path(static)
    si.builder_default_path(static).unlink()
    # Nothing found: the first candidate is refused, naming every place looked.
    assert statics_path(no_grid) == si.default_path(init, "m")
    with pytest.raises(ValueError, match="none exists at .*m.surface_statics.nc"):
        bind_statics(SimpleNamespace(), SimpleNamespace(arrays={}), SimpleNamespace(dimensions={}), no_grid)
    nowhere = SimpleNamespace(surface_statics=None, grid=None, mesh=None, static=None, init=str(init))
    assert statics_path(nowhere) is None
    with pytest.raises(ValueError, match="none was looked for"):
        bind_statics(SimpleNamespace(), SimpleNamespace(arrays={}), SimpleNamespace(dimensions={}), nowhere)


@pytest.mark.parametrize("xice, refused", [(0.5, True), (np.nextafter(np.float32(0.5), np.float32(1)), False)])
def test_the_land_check_is_lakeinis_own_comparison(xice, refused):
    """lakeini converts only xice > xice_threshold (woof.core.lake): a LAKEMASK land cell at the threshold stays
    MPAS sea ice, so it is refused; one float32 step above it is handed to lake water."""
    import cupy as cp
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    provider = _Provider(cp, np.random.default_rng(3))
    provider.sfc["xland"][0] = 1.0
    provider.sfc["xice"][0] = np.float32(xice)
    call = SimpleNamespace(dt=60.0, options={})
    if refused:
        with pytest.raises(ValueError, match="LAKEMASK marks 1 cells"):
            lake_init_step(provider, call)
    else:
        lake_init_step(provider, call)
        assert float(_host(cp, provider.sfc["xland"])[0]) == 2.0


def test_the_service_receipt_is_published():
    from woof.hex.mpasphys.clm_lake_v842 import ClmLakeService, LakeColumns
    from woof.hex.mpasphys.runtime_v842 import clm_lake_service_receipt
    assert clm_lake_service_receipt(SimpleNamespace()) is None          # the key off: nothing published
    service = ClmLakeService(SimpleNamespace())
    session = SimpleNamespace(clm_lake_service=service)
    assert clm_lake_service_receipt(session) is None                    # before clm_lake_init
    service.columns = LakeColumns(np, statics=dict(lakemask=np.float32([1, 0, 1, 1])), nc=4)
    service.columns.steps = 7
    receipt = clm_lake_service_receipt(session)
    assert receipt["service"] == "clm_lake" and receipt["lake_columns"] == 3 and receipt["steps"] == 7
    import inspect
    from woof.hex.mpasphys import runtime_v842
    assert "receipt['clm_lake_service'] = lake_receipt" in inspect.getsource(runtime_v842._run_native_dynamics)


def test_the_resident_lake_is_the_regathering_lake_word_for_word():
    """The service keeps the lake's work copy resident between calls; re-gathering it from the horizontal
    array every call (WRF's door, the earlier R2 service) gives the same words, and an external write to
    the array followed by invalidate_columns() is picked up by the resident copy."""
    import cupy as cp
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    call = SimpleNamespace(dt=60.0, options={"config_microp_scheme": "mp_thompson",
                                             "config_convection_scheme": "cu_ntiedtke"})
    runs = []
    for resident in (True, False):
        provider = _Provider(cp, np.random.default_rng(5))
        columns = lake_init_step(provider, call)
        assert columns.model.resident is True
        columns.model.resident = resident
        runs.append((provider, columns))
    for index in range(5):
        for provider, columns in runs:
            provider.refresh()
            columns.step(provider, call)
        if index == 2:
            for provider, columns in runs:
                pool = columns.fields["lake_columns"]
                pool[3, :NC] = pool[3, :NC] + cp.float32(0.25)
                columns.model.invalidate_columns()
        (a, ca), (b, cb) = runs
        np.testing.assert_array_equal(_words(_host(cp, ca.fields["lake_columns"])),
                                      _words(_host(cp, cb.fields["lake_columns"])), err_msg=f"call {index}")
        for pool, name in OUTPUT_FIELDS:
            np.testing.assert_array_equal(_words(_host(cp, getattr(a, {"diag_physics": "diag", "sfc_input": "sfc"}[pool])[name])),
                                          _words(_host(cp, getattr(b, {"diag_physics": "diag", "sfc_input": "sfc"}[pool])[name])),
                                          err_msg=f"call {index}: {name}")


def _two_lakes(resident_flags):
    import cupy as cp
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    call = SimpleNamespace(dt=60.0, options={"config_microp_scheme": "mp_thompson",
                                             "config_convection_scheme": "cu_ntiedtke"})
    runs = []
    for resident in resident_flags:
        provider = _Provider(cp, np.random.default_rng(5))
        columns = lake_init_step(provider, call)
        columns.model.resident = resident
        runs.append((provider, columns))
    return call, runs


def test_the_resident_lake_does_not_regather_but_is_told_when_it_must():
    import cupy as cp
    call, runs = _two_lakes((True, False))
    for provider, columns in runs:
        provider.refresh()
        columns.step(provider, call)
    # An external write the lake was NOT told about: the regathering lake sees it, the resident one does not.
    for provider, columns in runs:
        pool = columns.fields["lake_columns"]
        host = _host(cp, pool)
        row = int(np.flatnonzero(((host[:, :NC] > 270.0) & (host[:, :NC] < 300.0)).any(axis=1))[0])  # a temperature word
        pool[row, :NC] = pool[row, :NC] + cp.float32(1.0)
        provider.refresh()
        columns.step(provider, call)
    (_, resident), (_, regathering) = runs
    assert (_words(_host(cp, resident.fields["lake_columns"]))
            != _words(_host(cp, regathering.fields["lake_columns"]))).any()


def test_a_refused_lake_step_commits_nothing_and_the_next_step_restarts_from_the_committed_state():
    import cupy as cp
    call, runs = _two_lakes((True, True))
    (pa, a), (pb, b) = runs
    for provider, columns in runs:
        provider.refresh()
        columns.step(provider, call)
    committed = _words(_host(cp, a.fields["lake_columns"])).copy()
    real = a.model.check_errors

    def refuse():
        raise RuntimeError("WRF CLM lake rejected a column")
    a.model.check_errors = refuse
    pa.refresh()
    with pytest.raises(RuntimeError, match="rejected a column"):
        a.step(pa, call)
    np.testing.assert_array_equal(_words(_host(cp, a.fields["lake_columns"])), committed)
    # The twin never saw the refused step; both now take the same next step, so the refused one left nothing behind.
    a.model.check_errors = real
    pb.refresh()
    pb.refresh()   # the refused call drew one refresh on the first provider as well
    pa.refresh()
    a.step(pa, call)
    b.step(pb, call)
    np.testing.assert_array_equal(_words(_host(cp, a.fields["lake_columns"])),
                                  _words(_host(cp, b.fields["lake_columns"])))


# ---------------------------------------------------------------------------------------------------------------
# lake_state_source on R2: lakeini starts from the bound lake state.
# ---------------------------------------------------------------------------------------------------------------
def _fake_source(monkeypatch, asked):
    """A deterministic source row behind woof.ingest.lake_state.load_state (the R1 evidence test's)."""
    from woof.ingest import lake_state
    targets = int(LAKES.sum())
    icy = 1                                       # the second lake cell: forcing ice below xice_threshold
    ramp = np.arange(targets, dtype=np.float64)
    source = {"water_temperature": 279.25 + 1.25 * ramp, "bottom_temperature": 277.5 - 0.25 * ramp,
              "mixed_layer_depth": 8.0 + 2.5 * ramp, "temperature_shape_factor": 0.6 + 0.05 * ramp,
              "ice_thickness": np.where(ramp == icy, 0.25, 0.0), "ice_fraction": np.where(ramp == icy, 1.0, 0.0),
              "ice_temperature": np.where(ramp == icy, 270.5, 273.16)}

    def fake(name, valid_time, lat, lon, *, forcing_ice=None, **kwargs):
        asked.append((name, valid_time, np.asarray(lat).copy(), np.asarray(lon).copy(),
                      None if forcing_ice is None else np.asarray(forcing_ice).copy()))
        values = {k: v.copy() for k, v in source.items()}
        counts = lake_state.apply_ice_authority(values, forcing_ice)
        return values, dict(schema="gpuwm.lake-init.v1", status="bound", source=name,
                            ice_authority=dict(rule="forcing", **counts))
    monkeypatch.setattr(lake_state, "load_state", fake)
    return source, icy


def test_lakeini_from_the_bound_state_is_wrf_lakeini_from_the_same_source(monkeypatch, tmp_path):
    """lake_state_source on R2: the service binds the source through the WRF route's initialize_surface on the
    lake cells and lakeini starts from it; the columns, the lake skin and the ice are WRF's from the same bound
    state, bit for bit, and the bound skin reaches MPAS's skintemp and sst."""
    import cupy as cp
    from woof.core.lake import initialize_lake
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    from woof.ingest import lake_state
    monkeypatch.setenv("WOOF_LAKE_RECEIPT_DIR", str(tmp_path))
    asked = []
    source, icy = _fake_source(monkeypatch, asked)
    provider = _Provider(cp, np.random.default_rng(11))
    provider.session.config = SimpleNamespace(lake_state=dict(source="era5", path="", accept_licence=""))
    # the forcing ice on the second lake cell (MPAS's sfc xice, below the threshold)
    host = {name: _host(cp, provider.sfc[name]) for name in provider.sfc}
    lake_cells = np.flatnonzero(LAKES == 1)
    host["xice"][lake_cells[icy]] = 0.3
    host["xice"][FROZEN] = 0.0
    host["xland"][FROZEN], host["ivgtyp"][FROZEN], host["isltyp"][FROZEN], host["snow"][FROZEN] = 2.0, ISWATER, 14, 0.0
    provider.sfc = {k: cp.asarray(v) for k, v in host.items()}
    initial = {name: _host(cp, v) for name, v in provider.sfc.items()}
    lat = _host(cp, provider.mesh["latCell"])
    lon = _host(cp, provider.mesh["lonCell"])
    call = SimpleNamespace(dt=60.0, options={"config_microp_scheme": "off", "config_convection_scheme": "off"})
    columns = lake_init_step(provider, call)
    assert [(a[0], a[1]) for a in asked] == [("era5", datetime(2022, 11, 17, 12))]
    assert asked[0][2].size == int(LAKES.sum())
    assert columns.lake_state_receipt["status"] == "bound"

    def grid(values):
        values = np.asarray(values)
        return cp.asarray(np.ascontiguousarray(values[..., :NC]).reshape(values.shape[:-1] + GRID))
    wrf = {"tsk": grid(initial["skintemp"]), "sst": grid(initial["sst"]), "isltyp": grid(initial["isltyp"]),
           "snow": grid(initial["snow"]), "xice": grid(initial["xice"]), "xicem": grid(initial["xice"]),
           "xland": grid(initial["xland"]), "ivgtyp": grid(initial["ivgtyp"]), "lakemask": grid(LAKES)}
    degrees = np.degrees(lat.astype(np.float64)).astype(np.float32)
    state, _, _ = lake_state.initialize_surface(
        wrf, SimpleNamespace(lake_state_source="era5"), valid_time=datetime(2022, 11, 17, 12),
        latitude=grid(np.degrees(lat.astype(np.float64))), longitude=grid(np.degrees(lon.astype(np.float64))))
    assert state is not None
    initialize_lake(wrf, latitude=grid(degrees), lake_depth=grid(DEPTH), lake_depth_flag=1, use_lakedepth=1,
                    lakedepth_default=50.0, iswater=ISWATER, xice_threshold=0.5, initial_state=state)
    for name in ("lake_columns", "lake_static", "lake_latitude"):
        got = _host(cp, columns.fields[name])
        np.testing.assert_array_equal(_words(_host(cp, wrf[name])), _words(got.reshape(got.shape[:-1] + GRID)),
                                      err_msg=name)
    for name, pool in (("tsk", "skintemp"), ("sst", "sst"), ("xice", "xice")):
        np.testing.assert_array_equal(_words(_host(cp, provider.sfc[pool])[:NC]),
                                      _words(_host(cp, wrf[name]).reshape(-1)), err_msg=name)
        np.testing.assert_array_equal(_words(_host(cp, provider.sfc[pool])[NC:]), _words(initial[pool][NC:]))
    bound = _host(cp, provider.sfc["skintemp"])[:NC][lake_cells]
    ice = np.arange(lake_cells.size) == icy
    np.testing.assert_array_equal(bound[~ice], source["water_temperature"][~ice].astype(np.float32))
    # the skin differs from the skin start on the lake cells, and non-lake cells keep MPAS's words
    assert (bound != initial["skintemp"][:NC][lake_cells]).any()
    np.testing.assert_array_equal(_host(cp, provider.sfc["skintemp"])[:NC][LAKES == 0],
                                  initial["skintemp"][:NC][LAKES == 0])
    assert columns.receipt()["lake_state"]["status"] == "bound"


def test_without_a_source_lakeini_never_reads_one(monkeypatch):
    """The key not given: no loader call, no sst or skintemp write at init, no lake_state in the receipt."""
    import cupy as cp
    from woof.hex.mpasphys.clm_lake_v842 import lake_init_step
    from woof.ingest import lake_state

    def refuse(*args, **kwargs):
        raise AssertionError("lake state fetched with no lake_state_source")
    monkeypatch.setattr(lake_state, "load_state", refuse)
    monkeypatch.setattr(lake_state, "load_chain", refuse)
    provider = _Provider(cp, np.random.default_rng(13))
    before = {name: _host(cp, v) for name, v in provider.sfc.items()}
    columns = lake_init_step(provider, SimpleNamespace(dt=60.0, options={}))
    assert columns.lake_state_receipt is None and "lake_state" not in columns.receipt()
    for name in ("skintemp", "sst"):
        np.testing.assert_array_equal(_words(_host(cp, provider.sfc[name])), _words(before[name]))


def test_the_lake_state_keys_are_configured_by_name():
    from woof.hex.mpasphys.clm_lake_v842 import configure
    on = resolve_namelist(deck() + ON)
    off = resolve_namelist(deck())
    assert configure(on, {}) is on and configure(off, None) is off       # nothing named: the same object
    chosen = configure(on, {"lake_state_source": "auto+era5"})
    assert dict(chosen.lake_state) == dict(source="auto+era5", path="", accept_licence="")
    assert chosen.receipt()["lake_state"]["source"] == "auto+era5"
    assert "lake_state" not in on.receipt()
    assert configure(off, {"lake_state_source": "forcing"}) is off        # the skin start, as with no key
    for explicit, match in [({"lake_state_source": "era5"}, "has no lake"),
                            ({"lake_state_source": "forcing", "lake_state_path": "x"}, "has no lake"),
                            ({"lake_state_source": "nonsense"}, "is unknown"),
                            ({"lake_state_path": "x"}, "never read"),
                            ({"lake_state_bogus": "x"}, "unknown lake initial-state")]:
        with pytest.raises(ValueError, match=match):
            configure(off if "has no lake" in match else on, explicit)
    with pytest.raises(ValueError, match="no MPAS physics suite"):
        configure(None, {"lake_state_source": "era5"})
    from woof.ingest.lake_state import source_rows
    restricted = next((r for r in source_rows().values() if r.get("research_only")), None)
    if restricted is not None:
        with pytest.raises(ValueError, match="lake_state_accept_licence"):
            configure(on, {"lake_state_source": restricted["id"]})


def test_the_physics_flag_reaches_the_service_config_and_names_no_physics():
    from woof.hex.mpasphys.forecast_v842 import _native_route
    from woof.hex.physics_default import names_physics
    flags = ["--physics=config_clm_lake_backend=hex-cuda", "--physics=lake_state_source=era5"]
    assert not names_physics(flags)
    arguments = SimpleNamespace(physics=["config_clm_lake_backend=hex-cuda", "lake_state_source=era5"],
                                physics_suite="mesoscale_reference", physics_namelist=None, physics_mode=None,
                                physics_correct_skip=None, physics_backend=None, physics_default_backend=None,
                                physics_profile=None, physics_pin_set=None, init=None)
    config, _ = _native_route(arguments)
    assert config.lake_state["source"] == "era5" and config.service_backends["clm_lake"] == "hex-cuda"
    arguments.physics = ["lake_state_source=era5"]
    with pytest.raises(ValueError, match="has no lake"):
        _native_route(arguments)
