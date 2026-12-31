"""WRF's swint_opt and couple_farms on the MPAS v8.4.2 suite route (woof.hex.mpasphys.swint_v842).

* ``--physics swint_opt=1|2`` and ``couple_farms`` select WOOF services; 0 / .false. is the route as before;
* the driver calls ``swint_sw`` on every step right after the radiation slots, and brackets the land-surface and
  sea-ice slots alone with ``farms_couple`` / ``farms_uncouple``;
* the fit is package-gated diag_physics state in the restart stream, and a run without the service has none of it;
* on the device, the pool words are bitwise WRF's update_swinterp_parameters / interp_sw_radiation (the NumPy twins,
  held to compiled WRF in tests/test_swint_interpolation.py) at MPAS's cosine, a run restarted from the pool words
  continues bitwise, and cells the rank does not own are never written.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import requires_gpu
from woof.hex.mpasphys import swint_v842 as sw

F = np.float32
SUITE = "convection_permitting"


#: What main wrote for this run at 53d059943, before these services.
OLDER_FARMS_RECEIPT = {"surface_update": "native-cpu", "farms_sw": "hex-cuda", "shcu_deng": "off",
                       "cu_rad_feedback": "off", "clm_lake": "off"}


def _route(physics, *, suite=SUITE):
    from woof.hex.mpasphys.forecast_v842 import native_route
    return native_route(argparse.Namespace(physics_namelist=None, physics_suite=suite, physics=list(physics) or None,
                                           physics_mode=None, physics_correct_skip=None,
                                           physics_default_backend=None))[0]


def _services(config):
    return {name: str(backend) for name, backend in config.service_backends.items()
            if name in ("swint_sw", "farms_sw", "farms_couple")}


def test_wrf_options_select_the_services():
    plain = _route([])
    assert set(_services(plain).values()) == {"off"}
    for off in (["swint_opt=0"], ["couple_farms=.false."], ["swint_opt=0", "couple_farms=F"]):
        assert _route(off).receipt() == plain.receipt()
    assert _services(_route(["swint_opt=1"])) == dict(swint_sw="hex-cuda", farms_sw="off", farms_couple="off")
    assert _services(_route(["swint_opt=2"])) == dict(swint_sw="off", farms_sw="hex-cuda", farms_couple="off")
    coupled = _route(["swint_opt=2", "couple_farms=.true."])
    assert _services(coupled) == dict(swint_sw="off", farms_sw="hex-cuda", farms_couple="hex-cuda")
    assert coupled.receipt()["service_backends"]["farms_couple"] == "hex-cuda"


@pytest.mark.parametrize("physics, message", [
    (["swint_opt=3"], "swint_opt=3"),
    (["couple_farms=maybe"], "a logical"),
    (["couple_farms=.true."], "needs FARMS"),
    (["swint_opt=1", "couple_farms=.true."], "choose one"),
    (["swint_opt=1", "config_farms_sw_backend=hex-cuda"], "choose one"),
    (["swint_opt=2", "config_farms_sw_backend=off"], "give one of them"),
    (["config_couple_farms_backend=off", "swint_opt=2", "couple_farms=T"], "give one of them"),
    (["swint_opt=1", "config_radt_sw_scheme=off"], "RRTMG shortwave"),
])
def test_what_wrf_does_not_run_is_refused_by_name(physics, message):
    with pytest.raises(ValueError, match=message):
        _route(physics)


def test_a_checkpoint_carries_the_cloud_fraction_farms_reads():
    """FARMS reads the last radiation call's cldfrac every step, and the Registry restart stream lacks it."""
    from woof.hex.mpasphys.checkpoint_v842 import persistent_names
    cloud = ("diag_physics", "cldfrac")
    # a run without FARMS holds it for its history (HELD_OUTPUT_WORDS)
    for physics in (["swint_opt=2"], ["swint_opt=1"], []):
        assert cloud in persistent_names(_route(physics))


def _driver(services, **changes):
    from dataclasses import replace
    from woof.hex.mpasphys.driver_v842 import PhysicsDriver, PhysicsManager, SlotRegistry, resolve_namelist
    group = "".join(f" {key} = '{value}'\n" for key, value in services.items())
    config = resolve_namelist("&physics\n config_physics_suite='mesoscale_reference'\n/\n"
                              + (f"&hex_mpasphys\n{group}/\n" if group else ""))
    config = replace(config, **changes) if changes else config
    operations = []
    hooks = SimpleNamespace(invoke=lambda operation, call: operations.append(operation),
                            restart_state=dict, restore_restart_state=lambda payload: None)
    registry = SlotRegistry()
    for slot in config.selectors:
        if config.active(slot):
            registry.register(slot, config.selectors[slot], config.backends[slot],
                              lambda call: operations.append(call.slot))
    driver = PhysicsDriver(config, PhysicsManager(config, 360), registry, hooks)
    driver.initialize(None)

    def steps(n=2):
        out = []
        for step in range(1, n + 1):
            operations.clear()
            driver.begin_step(itimestep=step, time_seconds=(step - 1) * 360, pools=None)
            out.append(list(operations))
            for rk in (1, 2, 3):
                driver.physics_get_tend(rk_step=rk, dynamics_substep=1, pools=None)
            driver.finish_step(pools=None)
        return out
    return steps


def test_the_driver_calls_swint_every_step_after_the_radiation_slots():
    plain = _driver({})()
    on = _driver({"config_swint_backend": "hex-cuda"})()
    for step, (ops, before) in enumerate(zip(on, plain)):
        assert ("radiation_sw" in ops) == (step == 0)
        at = ops.index("swint_sw")
        assert ops[at - 1] == "deallocate_radiation_lw" and ops[at + 1] == "allocate_sfclayer"
        assert [op for op in ops if op != "swint_sw"] == before


def test_farms_reaches_the_land_and_sea_ice_slots_alone():
    farms = _driver({"config_farms_sw_backend": "hex-cuda"})()
    on = _driver({"config_farms_sw_backend": "hex-cuda", "config_couple_farms_backend": "hex-cuda"})()
    for ops, before in zip(on, farms):
        start, stop = ops.index("farms_couple"), ops.index("farms_uncouple")
        inside = ops[start + 1:stop]
        assert ops.index("farms_sw") < start and "land_surface" in inside
        assert ("seaice" in inside) == ("seaice" in before)
        assert not {"surface_layer", "pbl", "oml", "radiation_sw"} & set(inside)
        assert [op for op in ops if not op.startswith("farms_couple") and op != "farms_uncouple"] == before


def test_farms_reaches_the_lake_too():
    lake = {"config_farms_sw_backend": "hex-cuda", "config_clm_lake_backend": "hex-cuda"}
    for ops in _driver({**lake, "config_couple_farms_backend": "hex-cuda"})():
        at = ops.index("clm_lake")
        assert ops[at - 1:at + 2] == ["farms_couple", "clm_lake", "farms_uncouple"]
        assert ops.count("farms_couple") == ops.count("farms_uncouple") == 2


def test_a_receipt_with_another_service_on_is_the_one_older_checkpoints_hold():
    """The whole table is listed once any service moves: words written before swint_sw and farms_couple existed."""
    assert _route(["config_farms_sw_backend=hex-cuda"]).receipt()["service_backends"] == OLDER_FARMS_RECEIPT


def _layout(services=""):
    from woof.hex.mpasphys import resolve_namelist
    from woof.hex.mpasphys.framework_backend_v842 import registry_source
    from woof.hex.mpasphys.pool_v842 import RegistryLayout
    text = f"&physics\n config_physics_suite='{SUITE}'\n/\n{services}"
    dims = dict(nCells=10, nEdges=30, nVertices=20, nVertLevels=12, maxEdges=6, maxEdges2=12,
                vertexDegree=3, nSoilLevels=4, nOznLevels=59, nAerLevels=1, nMonths=12)
    return RegistryLayout(registry_source(), resolve_namelist(text, default_backend="hex-cuda"), text, dims)


def test_the_fit_is_restart_state_only_with_the_service():
    from woof.hex.mpasphys.moving_v842 import carried_rows
    from woof.hex.streams_v842 import _all_packages, field_definition
    off, on = _layout(), _layout("&hex_mpasphys\n config_swint_backend='hex-cuda'\n/\n")
    names = lambda layout: {(row["pool"], row["name"]) for row in layout.fields}
    assert names(on) - names(off) == {("diag_physics", name) for name in sw.STATE}
    assert not names(off) - names(on)
    carried = lambda layout: {row["name"] for row in carried_rows(layout)}
    assert carried(on) - carried(off) == set(sw.STATE)
    assert sw.PACKAGE in _all_packages()
    assert field_definition("swint_gg")["gates"] == [sw.PACKAGE]


def test_a_move_carries_the_cloud_fraction_and_leaves_the_ground_to_the_new_mesh():
    """The radiation alarm keeps its phase over a remapped move, so FARMS reads the carried cldfrac before the next
    radiation call; without it the moved run's surface sees a clear sky."""
    from woof.hex.mpasphys.checkpoint_v842 import persistent_names
    from woof.hex.mpasphys.moving_v842 import MovingRoute, carried_rows
    layout, cloud = _layout(), ("diag_physics", "cldfrac")
    names = lambda rows: {(row["pool"], row["name"]) for row in rows}
    move_set = names(carried_rows(layout))
    assert cloud not in move_set

    def rows(persistent, held, moving):
        route = object.__new__(MovingRoute)
        route.persistent, route._restoring, route._restoring_moving = persistent, True, moving
        route.carrier = {"physics": {"fields": held}}
        return names(route.carried_rows(layout))

    farms = persistent_names(_route(["swint_opt=2"])) | {("sfc_input", "sst")}
    held = {"diag_physics.cldfrac", "sfc_input.sst"}
    assert rows(farms, held, True) == move_set | {cloud}
    assert rows(farms, {"sfc_input.sst"}, True) == move_set          # a carrier sealed before it was carried
    # the history writes the held cloud fraction too, so every run carries it (checkpoint_v842.HELD_OUTPUT_WORDS)
    assert rows(persistent_names(_route([])), held, True) == move_set | {cloud}
    assert {cloud, ("sfc_input", "sst")} <= rows(farms, held, False)


# ---------------------------------------------------------------------------
# the device words
# ---------------------------------------------------------------------------
NC, HALO = 96, 5
JULIAN, GMT, DEGRAD, DPD = 171.5, 0.0, F(0.017453292), F(360.0 / 365.0)
FLUXES = ("swdnb", "swddir", "swddni", "swddif", "gsw")


class _Provider:
    """The device pool views' surface the services read."""

    def __init__(self, cp, rng):
        self.cp, n = cp, NC + HALO
        array = lambda lo, hi: cp.asarray(rng.uniform(lo, hi, n).astype(F))
        self.pools = {"mesh": {"latCell": array(-1.2, 1.2), "lonCell": array(0, 6.28)},
                      "constants": {"degrad": DEGRAD, "dpd": DPD},
                      "diag_physics": {name: cp.full(n, -7.0, dtype=cp.float32) for name in (*FLUXES, "coszr")}
                      | {name: cp.zeros(n, dtype=cp.float32) for name in sw.STATE}
                      | {"sfc_albedo": array(0.1, 0.3)}}
        for name in sw.STATE:
            self.pools["diag_physics"][name][NC:] = -7.0
        tables = {"curr_julday": JULIAN, "gmt": GMT}
        self.native = SimpleNamespace(get_table=lambda name: (np.array(F(tables[name.rsplit(".", 1)[1]])), ()))
        self.session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nCellsSolve": NC}))

    def __getitem__(self, key):
        return self.pools[key]

    def begin(self, call, host):
        pass

    def commit(self):
        pass

    def cosine(self, seconds):
        from woof.hex.mpasphys.farms_v842 import mpas_coszen
        mesh = self.pools["mesh"]
        return mpas_coszen(self.cp, lat_cell=mesh["latCell"][:NC], lon_cell=mesh["lonCell"][:NC], julian=F(JULIAN),
                           xtime_min=F(seconds) / F(60.0), gmt=F(GMT), degrad=DEGRAD, dpd=DPD)


def _radiation(provider, seconds, radt, rng):
    """A radiation call's words: its mid-interval cosine and a flux of it, cloudy at random."""
    diag, cp = provider.pools["diag_physics"], provider.cp
    cosine = cp.asnumpy(provider.cosine(seconds + radt / 2))
    clear = np.maximum(cosine, 0).astype(F)
    cloud = rng.uniform(0.2, 1.0, NC).astype(F)
    down, beam = F(1000) * clear * cloud, F(800) * clear * cloud * cloud
    for name, value in dict(coszr=cosine, swdnb=down, swddir=beam, swddni=beam, swddif=down - beam,
                            gsw=F(0.8) * down).items():
        diag[name][:NC] = cp.asarray(value.astype(F))
    return cosine, down.astype(F), beam.astype(F)


@requires_gpu
@pytest.mark.gpu
def test_the_pool_words_are_wrfs_and_survive_a_restart():
    import cupy as cp
    from woof.core import swint as wrf
    rng, clouds = np.random.default_rng(25), np.random.default_rng(7)
    provider = _Provider(cp, rng)
    diag = provider.pools["diag_physics"]
    session = SimpleNamespace(device_pools=provider)
    service = sw.SwintService(session).callbacks()["swint_sw"]
    twin = {name: np.zeros(NC, F) for name in sw.STATE}
    dt, every, lit = 300, 4, 0
    for step in range(3 * every):
        seconds, due = step * dt, step % every == 0
        # the land surface moves the albedo between radiation calls
        diag["sfc_albedo"][:NC] = cp.asarray(rng.uniform(0.1, 0.6, NC).astype(F))
        local = cp.asnumpy(provider.cosine(seconds))
        if due:
            cosine, down, beam = _radiation(provider, seconds, every * dt, clouds)
            wrf.update_swinterp_parameters(cosine, local, beam, down, twin["swddir_ref"], twin["swint_bb"],
                                           twin["swint_bx"], twin["swdown_ref"], twin["swint_gg"],
                                           twin["swint_gx"], twin["coszen_ref"])
        if step == 6:       # a restart between two radiation calls: only the pools survive
            service = sw.SwintService(session).callbacks()["swint_sw"]
        service(SimpleNamespace(time_seconds=float(seconds), flags=SimpleNamespace(radiation_sw=due)))
        want = dict(zip(FLUXES, wrf.interp_sw_radiation(
            twin["coszen_ref"], local, twin["swddir_ref"], twin["swint_bb"], twin["swint_bx"], twin["swdown_ref"],
            twin["swint_gg"], twin["swint_gx"], cp.asnumpy(diag["sfc_albedo"][:NC]))))
        for name, value in {**want, **twin}.items():
            got = cp.asnumpy(diag[name])
            assert np.array_equal(got[:NC].view(np.uint32), np.asarray(value, F).view(np.uint32)), (step, name)
            assert (got[NC:] == -7.0).all(), (step, name)
        lit += int((want["swdnb"] > 0).sum())
    assert lit > 200 and (want["swdnb"] == 0).any()


@requires_gpu
@pytest.mark.gpu
def test_couple_farms_hands_the_land_farms_shortwave_and_gives_gsw_back():
    import cupy as cp
    rng = np.random.default_rng(4)
    provider = _Provider(cp, rng)
    diag = provider.pools["diag_physics"]
    diag["swdnb"][:NC] = cp.asarray(rng.uniform(0, 1100, NC).astype(F))
    diag["swdnb"][:8] = 0.0
    diag["gsw"][:NC] = cp.asarray(rng.uniform(0, 900, NC).astype(F))
    before = {name: cp.asnumpy(diag[name]) for name in FLUXES}
    calls = sw.FarmsCoupling(SimpleNamespace(device_pools=provider)).callbacks()
    calls["farms_couple"](None)
    albedo, gsw = cp.asnumpy(diag["sfc_albedo"]), cp.asnumpy(diag["gsw"])
    assert np.array_equal(gsw[:NC], before["swdnb"][:NC] * (F(1) - albedo[:NC]))
    # Noah's own SWDOWN is FARMS's to the rounding of the product and the quotient
    land = gsw[:NC] / (F(1) - albedo[:NC])
    assert (np.abs(land - before["swdnb"][:NC]) <= 2 * np.spacing(before["swdnb"][:NC])).all()
    # the land surface moves the albedo inside the bracket: what comes back is the held word, not a product
    diag["sfc_albedo"][:NC] = 0.9
    calls["farms_uncouple"](None)
    for name in FLUXES:
        assert np.array_equal(cp.asnumpy(diag[name]), before[name]), name
