"""WRF-Solar MAD-WRF's hydrometeor tracers on the MPAS-A v8.4.2 suite route (&madwrf, madwrf_opt = 2).

* the option is off by default and resolves on from &madwrf (or --physics overrides that land there); what the
  route does not run is refused by name: madwrf_opt = 1 (mp_physics = 96), madwrf_cldinit, WRF's default
  tracer_pblmix = 1, microphysics without qc/qi/qs, MAD-WRF keys outside the group, and the runs that cannot
  carry the tracer rows (several cards, a moving region or checkpoint, a limited-area mesh, chemistry, LES,
  a backend other than CUDA and Metal);
* the tracer rows are appended after the Registry scalars, start as the forecast's qc/qi/qs, stay out of the
  MPAS physics (the registry view, zero physics sources);
* on a card, the nudge is the WRF route's kernel on the Registry rows, word for word WRF's
  Cloud_tracer_nudge (woof.core.madwrf.cloud_tracer_nudge_np), inside the window only, tracers untouched.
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


@pytest.mark.parametrize("group, physics, match", [
    (dict(config_madwrf_opt=2), None, "config_tracer_pblmix = 1"),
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
    (dict(splits=True), "one card"), (dict(moving=object()), "checkpoints"),
    (dict(physics_map={}), "one card"), (dict(native_restart=True), "native restart"),
    (dict(cycles=True), "analysis cycle"), (dict(limited_area=True), "lateral boundary"),
    (dict(chemistry=True), "chemistry"), (dict(les=True), "LES"), (dict(device="numpy"), "CUDA"),
])
def test_runs_that_cannot_carry_the_rows_are_refused(change, match):
    assert mad.admission_refusal(**ADMITTED) is None and mad.admission_refusal(**{**ADMITTED, "device": "mlx"}) is None
    assert match in mad.admission_refusal(**{**ADMITTED, **change})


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
