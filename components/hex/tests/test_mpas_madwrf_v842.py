"""WRF-Solar MAD-WRF's hydrometeor tracers on the MPAS-A v8.4.2 suite route (&madwrf, madwrf_opt = 2).

* the option is off by default and resolves on from &madwrf (or --physics overrides that land there); what the
  route does not run is refused by name: madwrf_opt = 1 (mp_physics = 96), madwrf_cldinit, tracer_pblmix = 1
  without a PBL, microphysics without qc/qi/qs, MAD-WRF keys outside the group, and the runs that cannot
  carry the tracer rows (several cards, a moving region or checkpoint, a limited-area fork-dycore row,
  chemistry, LES, a backend other than CUDA and Metal);
* on a limited-area mesh the tracer rows take WRF's flow_dep_bdy (tests/test_hex_undriven_species_boundary.py
  holds the rule word for word against WRF 4.8.1's statements), and the nudge leaves the specified rings' qc,
  qi and qs alone, as WRF's nudge skips its specified zone;
* the tracer rows are appended after the Registry scalars, start as the forecast's qc/qi/qs, stay out of the
  MPAS physics (the registry view, zero physics sources);
* on a card, the nudge is the WRF route's kernel on the Registry rows, word for word WRF's
  Cloud_tracer_nudge (woof.core.madwrf.cloud_tracer_nudge_np), inside the window only, tracers untouched;
* tracer_pblmix = 1 (WRF's default): on a card, the post-PBL mixing of the tracer rows is word for word the
  WRF route's tracer diff4d on the same column inputs (woof.core.tracer_pblmix) and WRF 4.6.1's own diff4d
  output words (tests/data/scalar_pblmix_wrf461.npz), and its rates enter the tracer rows' sources word for
  word as MPAS couples a PBL moisture rate (couple_mpas_physics_tendencies_v842).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import resolve_namelist
from woof.hex.mpasphys import madwrf_v842 as mad

ON = dict(config_madwrf_opt=2, config_tracer_pblmix=0)


def _namelist(madwrf=None, physics=None):
    lines = ["&physics", " config_physics_suite='convection_permitting'"]
    lines += [f" {k}={v!r}" for k, v in (physics or {}).items()]
    lines += ["/"]
    if madwrf is not None:
        lines += ["&madwrf"] + [f" {k}={v!r}" for k, v in madwrf.items()] + ["/"]
    return "\n".join(lines) + "\n"


def test_off_by_default_and_on_from_the_group():
    assert resolve_namelist(_namelist(), default_backend="hex-cuda").madwrf is None
    assert resolve_namelist(_namelist({"config_madwrf_opt": 0}), default_backend="hex-cuda").madwrf is None
    config = resolve_namelist(_namelist({**ON, "config_madwrf_dt_relax": 30.0, "config_madwrf_dt_nudge": 90}),
                              default_backend="hex-cuda")
    o = config.madwrf
    assert (o.madwrf_opt, o.dt_relax, o.dt_nudge) == (2, 30.0, 90.0)
    assert config.receipt()["madwrf"]["tracers"] == ["tr_qc", "tr_qi", "tr_qs"]
    assert not any("madwrf" in key or key == "config_tracer_pblmix" for key in config.options)
    assert o.tracer_pblmix == 0 and config.receipt()["madwrf"]["tracer_pblmix"] == 0
    default = resolve_namelist(_namelist({"config_madwrf_opt": 2}), default_backend="hex-cuda")
    assert default.madwrf.tracer_pblmix == 1 and default.receipt()["madwrf"]["tracer_pblmix"] == 1  # WRF's default


@pytest.mark.parametrize("group, physics, match", [
    (dict(config_madwrf_opt=2), dict(config_pbl_scheme="off"), "config_tracer_pblmix = 1 mixes"),
    (dict(ON, config_madwrf_cldinit=1), None, "CLDMASK/BRTEMP"),
    (dict(config_madwrf_opt=1, config_tracer_pblmix=0), None, "mp_physics = 96"),
    (dict(config_madwrf_opt=3), None, "must be one of"),
    (dict(ON, config_madwrf_dt_relax=0.0), None, "positive seconds"),
    (dict(ON, config_madwrf_dt_nudge=-1.0), None, "nonnegative minutes"),
    (dict(ON, config_madwrf_spinup=1), None, "has no option"),
    (ON, dict(config_microp_scheme="mp_kessler"), "carries all three"),
    (ON, dict(config_microp_scheme="off"), "carries all three"),
])
def test_refusals_name_the_breakage(group, physics, match):
    with pytest.raises(ValueError, match=match):
        resolve_namelist(_namelist(group, physics), default_backend="hex-cuda")


@pytest.mark.parametrize("group, key", [("physics", "config_madwrf_opt"), ("physics", "tracer_pblmix"),
                                        ("wrfsolar_eps", "config_madwrf_dt_nudge")])
def test_keys_outside_the_group_point_to_it(group, key):
    text = (_namelist(physics={key: 2}) if group == "physics"
            else _namelist() + f"&{group}\n {key}=2\n/\n")
    with pytest.raises(ValueError, match="WOOF's &madwrf group"):
        resolve_namelist(text, default_backend="hex-cuda")


def test_door_override_lands_in_the_group():
    from woof.hex.mpasphys.forecast_v842 import native_route
    arguments = SimpleNamespace(physics_namelist=None, physics_suite="convection_permitting",
                                physics=["config_madwrf_opt=2", "config_tracer_pblmix=0",
                                         "config_madwrf_dt_nudge=30.0"])
    config, text = native_route(arguments)
    assert config.madwrf.dt_nudge == 30.0
    assert "&madwrf" in text


def test_rrfs_fork_route_still_refuses():
    from woof.hex.mpasphys.rrfs.driver_rrfs import resolve_namelist as resolve_rrfs
    with pytest.raises(ValueError, match="MAD-WRF is not ported to the RRFS fork route"):
        resolve_rrfs("&physics\n config_physics_suite='hrrrv5'\n/\n&madwrf\n config_madwrf_opt=2\n/\n")


ADMITTED = dict(splits=False, moving=None, physics_map=None, cycles=False, native_restart=False,
                limited_area=False, chemistry=False, les=False, device="cuda")


@pytest.mark.parametrize("change, match", [
    (dict(splits=True), "one card"), (dict(moving=object()), "moving region"),
    (dict(moving=SimpleNamespace(fixed_mesh=True, native_restart=True)), "native restart"),
    (dict(physics_map={}), "one card"), (dict(native_restart=True), "native restart"),
    (dict(cycles=True), "analysis cycle"), (dict(limited_area=True, fork_dycore=True), "fork dycore"),
    (dict(chemistry=True), "chemistry"), (dict(les=True), "LES"), (dict(device="numpy"), "CUDA"),
])
def test_runs_that_cannot_carry_the_rows_are_refused(change, match):
    assert mad.admission_refusal(**ADMITTED) is None and mad.admission_refusal(**{**ADMITTED, "device": "mlx"}) is None
    assert match in mad.admission_refusal(**{**ADMITTED, **change})


def test_a_limited_area_mesh_carries_the_rows():
    assert mad.admission_refusal(**{**ADMITTED, "limited_area": True}) is None
    assert mad.admission_refusal(**{**ADMITTED, "fork_dycore": True}) is None     # global: no boundary to stage


def test_a_checkpoint_on_the_runs_own_mesh_carries_the_rows():
    assert mad.admission_refusal(**{**ADMITTED, "moving": SimpleNamespace(fixed_mesh=True)}) is None


def _sealed(options=mad.MadwrfOptions(dt_nudge=90.0), seconds=3600.0, rates=True):
    rows = mad.SuiteMadwrf(options, registry_names=NAMES, ncells=6)
    rows.nudged_steps, rows.mixed_steps = 12, 12
    if rates:
        rows.pbl_rates = np.random.default_rng(5).standard_normal((3, 4, 6)).astype(np.float32)
    return rows, rows.restart_state(seconds_since_start=seconds)


def test_the_carrier_entry_round_trips_and_a_resume_keeps_the_rows():
    sealed_rows, carried = _sealed()
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(dt_nudge=90.0), registry_names=NAMES, ncells=6)
    rows.restore(carried, offset_seconds=3600.0)
    assert (rows.nudged_steps, rows.mixed_steps) == (12, 12)
    state = _state()
    rows.extend_state(state)                                  # a fresh block gains the rows ...
    sealed_block = state.scalars.copy()
    assert rows.extend_state(state).scalars is state.scalars   # ... a sealed one already holds them
    assert np.array_equal(state.scalars, sealed_block)
    rows.restore_device(np)
    assert np.array_equal(rows.pbl_rates.view(np.uint32), sealed_rows.pbl_rates.view(np.uint32))
    _, without = _sealed(rates=False)
    fresh = mad.SuiteMadwrf(mad.MadwrfOptions(dt_nudge=90.0), registry_names=NAMES, ncells=6)
    fresh.restore(without, offset_seconds=3600.0)
    fresh.restore_device(np)
    assert fresh.pbl_rates is None


@pytest.mark.parametrize("live, carried, offset, match", [
    (mad.MadwrfOptions(dt_nudge=60.0), True, 3600.0, "config_madwrf_dt_nudge = 90.0"),
    (mad.MadwrfOptions(dt_nudge=90.0, tracer_pblmix=0), True, 3600.0, "config_tracer_pblmix = 1"),
    (mad.MadwrfOptions(dt_nudge=90.0, dt_relax=30.0), True, 3600.0, "config_madwrf_dt_relax"),
    (mad.MadwrfOptions(dt_nudge=90.0), True, 1800.0, "nudge clock"),
    (mad.MadwrfOptions(dt_nudge=90.0), False, 3600.0, "carries no MAD-WRF tracer rows"),
])
def test_a_mismatched_resume_is_refused_by_name(live, carried, offset, match):
    _, entry = _sealed()
    rows = mad.SuiteMadwrf(live, registry_names=NAMES, ncells=6)
    with pytest.raises(ValueError, match=match):
        rows.restore(entry if carried else None, offset_seconds=offset)


NAMES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")


def _state(nz=4, ncells=6, seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(scalars=rng.uniform(0, 1e-3, (len(NAMES), nz, ncells)).astype(np.float32))


def test_rows_are_appended_initialized_and_kept_from_the_physics():
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(), registry_names=NAMES, ncells=6)
    state = _state()
    registry = state.scalars.copy()
    rows.extend_state(state)
    assert state.scalars.shape[0] == len(NAMES) + 3 and state.scalars.flags.c_contiguous
    assert np.array_equal(state.scalars[:len(NAMES)], registry) and not state.scalars[len(NAMES):].any()
    rows.initialize(state.scalars)
    for water, tracer in mad.TRACER_PAIRS:
        assert np.array_equal(state.scalars[len(NAMES) + mad.TRACER_NAMES.index(tracer)],
                              registry[NAMES.index(water)])
    from dataclasses import dataclass

    @dataclass
    class _S:
        scalars: np.ndarray

    @dataclass
    class _A:
        state: _S

    view = rows.registry_view(_A(_S(state.scalars)))
    assert view.state.scalars.shape[0] == len(NAMES)
    padded = rows.pad_sources(np, registry)
    assert padded.shape[0] == len(NAMES) + 3 and not padded[len(NAMES):].any()
    with pytest.raises(ValueError, match="carry no qi, qs"):
        mad.SuiteMadwrf(mad.MadwrfOptions(), registry_names=("qv", "qc", "qr"), ncells=6)


@pytest.mark.parametrize("minutes, inside", [(0.0, True), (59.5, True), (60.0, False)])
def test_the_nudge_is_wrfs_cloud_tracer_nudge_on_the_card(minutes, inside):
    cp = pytest.importorskip("cupy")
    from woof.core.madwrf import cloud_tracer_nudge_np
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(dt_relax=45.0, dt_nudge=60.0), registry_names=NAMES, ncells=6)
    state = _state(seed=3)
    rows.extend_state(state)
    rng = np.random.default_rng(4)
    state.scalars[len(NAMES):] = rng.uniform(0, 1e-3, state.scalars[len(NAMES):].shape).astype(np.float32)
    state.scalars[NAMES.index("qc"), 0, 0] = np.float32(1e-40)       # a subnormal word survives, as in WRF
    expect = state.scalars.copy()
    q = [expect[NAMES.index(w)] for w, _ in mad.TRACER_PAIRS]
    tr = [expect[len(NAMES) + i] for i in range(3)]
    assert cloud_tracer_nudge_np(*q, *tr, 20.0, 45.0, 60.0, np.float32(minutes)) is inside
    device = cp.asarray(state.scalars)
    assert rows.nudge(device, dt=20.0, seconds_since_start=minutes * 60.0) is inside
    assert np.array_equal(cp.asnumpy(device).view(np.uint32), expect.view(np.uint32))
    assert rows.nudged_steps == int(inside)


def test_the_nudge_skips_the_specified_rings_as_wrfs_does():
    """WRF's nudge loops over the tile narrowed by sz = spec_zone (solve_em.F:3797-3818): on a limited-area
    mesh the specified cells keep their qc/qi/qs words; every other cell is nudged word for word as before."""
    cp = pytest.importorskip("cupy")
    from woof.core.madwrf import cloud_tracer_nudge_np
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(dt_relax=45.0, dt_nudge=60.0), registry_names=NAMES, ncells=6)
    state = _state(seed=8)
    rows.extend_state(state)
    rng = np.random.default_rng(9)
    state.scalars[len(NAMES):] = rng.uniform(0, 1e-3, state.scalars[len(NAMES):].shape).astype(np.float32)
    spec = np.array([0, 4], np.int64)
    expect = state.scalars.copy()
    q = [expect[NAMES.index(w)] for w, _ in mad.TRACER_PAIRS]
    tr = [expect[len(NAMES) + i] for i in range(3)]
    assert cloud_tracer_nudge_np(*q, *tr, 20.0, 45.0, 60.0, np.float32(10.0))
    expect[:, :, spec] = state.scalars[:, :, spec]
    rows.spec_cells = cp.asarray(spec)
    device = cp.asarray(state.scalars)
    assert rows.nudge(device, dt=20.0, seconds_since_start=600.0)
    assert np.array_equal(cp.asnumpy(device).view(np.uint32), expect.view(np.uint32))
    assert not np.array_equal(expect[NAMES.index("qc")], state.scalars[NAMES.index("qc")])
    # outside the window nothing moves, the specified cells included
    device = cp.asarray(state.scalars)
    assert not rows.nudge(device, dt=20.0, seconds_since_start=3600.0)
    assert np.array_equal(cp.asnumpy(device), state.scalars)


def _wrf_columns():
    """WRF 4.6.1's own diff4d inputs and output words (tests/data/scalar_pblmix_wrf461.npz): 32 columns of 50
    levels, grouped by their dt (WRF's dtbl), each group as (level, column)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[3] / "tests/data/scalar_pblmix_wrf461.npz"
    with np.load(root) as data:
        values = {k: np.ascontiguousarray(data[k][:, :4]).reshape(32, 50).T.copy()
                  for k in ("qn", "dz", "rho", "exch_h", "dt", "tendency")}
    for dt in np.unique(values["dt"][0]):
        cols = np.flatnonzero(values["dt"][0] == dt)
        yield float(dt), {k: np.ascontiguousarray(v[:, cols]) for k, v in values.items()}


def _mixing_case(cp, column, *, halo=2, seed=7):
    """A SuiteMadwrf bound to a dycore scalar block (Registry rows, then the tracers, with halo cells) and a
    session whose device pool views hold the PBL's prepared dz_p/rho_p (kme storage) and diag_physics.kzh."""
    nz, ncs = column["qn"].shape
    rng = np.random.default_rng(seed)
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(), registry_names=NAMES, ncells=ncs)
    scalars = rng.uniform(0, 1e-3, (len(NAMES) + 3, nz, ncs + halo)).astype(np.float32)
    tracers = [column["qn"], np.flipud(column["qn"]).copy(), column["qn"] * np.float32(0.5)]
    for row, values in zip(rows.tracer_rows, tracers):
        scalars[row][:, :ncs] = values
    device = cp.asarray(scalars)
    rows.bind(lambda: device)
    kme = lambda a: cp.asarray(np.concatenate([a, np.full((1, ncs), np.nan, np.float32)]))
    prepared = {"dz_p": kme(column["dz"]), "rho_p": kme(column["rho"])}
    views = SimpleNamespace(prepared=prepared.__getitem__,
                            field=lambda pool, name: {("diag_physics", "kzh"): cp.asarray(column["exch_h"])}[pool, name])
    return rows, SimpleNamespace(device_pools=views), device, tracers


def test_tracer_pblmix_is_the_wrf_routes_diff4d_word_for_word():
    """Evidence for config_tracer_pblmix = 1: the same column inputs through the WRF route's tracer diff4d
    (woof.core.tracer_pblmix, (level, y, x) layout) and through the suite hook give the same words, and both
    are WRF 4.6.1's diff4d output words for the column WRF mixed."""
    cp = pytest.importorskip("cupy")
    from woof.core.tracer_pblmix import tracer_pblmix_rates
    for dt, column in _wrf_columns():
        rows, pools, _, tracers = _mixing_case(cp, column)
        got = cp.asnumpy(rows.after_pbl(pools, dt=dt))
        nz, ncs = column["qn"].shape
        wrf = SimpleNamespace(**{name: cp.asarray(values.reshape(nz, 1, ncs))
                                 for name, values in zip(mad.TRACER_NAMES, tracers)})
        scratch = {}
        wrf.scratch = lambda shape, slot: scratch.setdefault(slot, cp.zeros(shape, cp.float32))
        rates = tracer_pblmix_rates(wrf, *(cp.asarray(column[k].reshape(nz, 1, ncs)) for k in ("dz", "rho", "exch_h")),
                                    dt)
        for i, name in enumerate(mad.TRACER_NAMES):
            assert np.array_equal(got[i].view(np.uint32), cp.asnumpy(rates[name]).reshape(nz, ncs).view(np.uint32))
        assert np.array_equal(got[0].view(np.uint32), column["tendency"].view(np.uint32))
        assert rows.mixed_steps == 1 and rows.receipt()["pbl_mixed_calls"] == 1


def test_tracer_pblmix_rates_enter_the_sources_as_mpas_couples_a_pbl_rate():
    cp = pytest.importorskip("cupy")
    from woof import backend
    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the MPAS coupling kernel (cuda_physics_v841) runs on a GPU device (CUDA or Metal)")
    from woof.hex.cuda_physics_v841 import couple_mpas_physics_tendencies_v842
    from woof.hex.mpasphys.compile_v842 import MpasPhysicsKernelCache
    dt, column = next(_wrf_columns())
    rows, pools, device, _ = _mixing_case(cp, column, halo=3)
    nz, nlocal = device.shape[1:]
    ncs = column["qn"].shape[1]
    sources = rows.pad_sources(cp, cp.zeros((len(NAMES), nz, nlocal), cp.float32))
    assert rows.add_pbl_sources(sources, mass=cp.ones((nz, nlocal), cp.float32)) is sources
    assert not cp.asnumpy(sources).any()                     # nothing to add before the first PBL call
    rates = rows.after_pbl(pools, dt=dt)
    rng = np.random.default_rng(11)
    mass = cp.asarray(rng.uniform(0.05, 1.3, (nz, nlocal)).astype(np.float32))
    rows.add_pbl_sources(sources, mass=mass)
    zero = cp.zeros((nz, nlocal), cp.float32)
    edges = cp.zeros((nz, 8), cp.float32)
    for i, row in enumerate(rows.tracer_rows):
        rate = zero.copy()
        rate[:, :ncs] = rates[i]
        out = couple_mpas_physics_tendencies_v842(
            mass=mass, mass_edge=edges, theta_m=cp.full((nz, nlocal), 300, cp.float32),
            scalars=cp.zeros((len(NAMES), nz, nlocal), cp.float32), scalar_names=NAMES,
            tendencies={"rthblten": zero, "rqvblten": zero, "rqcblten": rate, "rqiblten": zero},
            selectors={"config_pbl_scheme": "bl_ysu", "config_convection_scheme": "off",
                       "config_microp_scheme": "mp_wsm6", "config_radt_lw_scheme": "off",
                       "config_radt_sw_scheme": "off"},
            pbl_edge=edges, convection_edge=edges, tend_u_phys=edges.copy(), n_cells_solve=ncs, n_edges_solve=8,
            rk_step=1, dynamics_substep=1, kernel_cache=MpasPhysicsKernelCache())
        want = cp.asnumpy(out["scalars_tend"][NAMES.index("qc")])
        assert np.array_equal(cp.asnumpy(sources[row]).view(np.uint32), want.view(np.uint32))
    assert not cp.asnumpy(sources[:len(NAMES)]).any()          # the Registry rows are the physics' own


def test_tracer_pblmix_needs_a_pbl_call():
    """The driver runs the PBL slot only beside a surface layer: a PBL without one would leave the tracers unmixed."""
    config = SimpleNamespace(selectors={"microphysics": "mp_wsm6", "pbl": "bl_ysu", "surface_layer": "off"},
                             madwrf=mad.MadwrfOptions())
    with pytest.raises(ValueError, match="calls no PBL"):
        mad.check(config)
    mad.check(SimpleNamespace(selectors=config.selectors, madwrf=mad.MadwrfOptions(tracer_pblmix=0)))


@pytest.mark.parametrize("physics_offset", [0.0, 3600.0])     # exact mode restarts the physics clock; correct continues it
def test_a_resume_nudges_on_the_simulation_clock(monkeypatch, physics_offset):
    """The nudge window crosses config_madwrf_dt_nudge at the same step in a split run as in the straight one."""
    import woof.core.madwrf as core
    seen = []
    monkeypatch.setattr(core, "cloud_tracer_nudge_device",
                        lambda *args: seen.append(float(args[-1])) or float(args[-1]) < float(args[-2]))
    options, dt = mad.MadwrfOptions(dt_nudge=90.0), 300.0
    straight = mad.SuiteMadwrf(options, registry_names=NAMES, ncells=6)
    scalars = np.zeros((len(NAMES) + 3, 4, 6), np.float32)
    whole = [straight.nudge(scalars, dt=dt, seconds_since_start=(step - 1) * dt) for step in range(1, 25)]
    _, carried = _sealed(options, seconds=3600.0, rates=False)
    resumed = mad.SuiteMadwrf(options, registry_names=NAMES, ncells=6)
    resumed.restore(carried, offset_seconds=3600.0)
    resumed.clock_offset = 3600.0 - physics_offset
    split = [resumed.nudge(scalars, dt=dt, seconds_since_start=physics_offset + (step - 1) * dt)
             for step in range(1, 13)]
    assert split == whole[12:] and seen[24:] == seen[12:24]
    assert sum(whole) == 18 and resumed.nudged_steps == 12 + sum(split)


def test_the_checkpoint_identity_check_names_a_madwrf_change():
    live = mad.MadwrfOptions(dt_nudge=90.0).receipt()
    assert mad.resume_refusal(live, dict(live)) is None and mad.resume_refusal(None, None) is None
    assert "config_madwrf_dt_nudge = 90.0" in mad.resume_refusal(live, mad.MadwrfOptions(dt_nudge=60.0).receipt())
    assert "resume it with the &madwrf" in mad.resume_refusal(live, None)
    assert "carries no MAD-WRF tracer rows" in mad.resume_refusal(None, live)


def test_a_limited_area_run_clamps_the_tracer_rows_as_mpas_clamps_its_scalars():
    cp = pytest.importorskip("cupy")
    rows = mad.SuiteMadwrf(mad.MadwrfOptions(), registry_names=NAMES, ncells=6)
    state = _state(seed=2)
    rows.extend_state(state)
    state.scalars[NAMES.index("qc"), 0, 0] = -1.0e-5
    state.scalars[len(NAMES):, 1, :] = np.float32(-2.0e-6)
    state.scalars[len(NAMES), 2, 3] = np.float32(-0.0)
    state.scalars[len(NAMES) + 1, 2, 4] = np.float32(3.0e-4)
    device = cp.asarray(state.scalars)
    rows.clamp(device)                                    # global: untouched
    assert np.array_equal(cp.asnumpy(device).view(np.uint32), state.scalars.view(np.uint32))
    rows.spec_cells = cp.asarray(np.array([0], np.int64))
    rows.clamp(device)
    out = cp.asnumpy(device)
    expect = state.scalars.copy()
    tail = expect[len(NAMES):]
    tail[tail < 0] = 0.0
    assert np.array_equal(out.view(np.uint32), expect.view(np.uint32))  # -0.0 kept, Registry rows not touched
    assert out[NAMES.index("qc"), 0, 0] == np.float32(-1.0e-5) and rows.clamped_steps == 1
