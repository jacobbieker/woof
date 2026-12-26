"""The SFIRE step reads nothing back on a healthy step.

The guard band, the exchange-input check and the step diagnostics (CFL
bound, ignition counts) used to be blocking device reads inside every fire
step; each drained the whole queued atmosphere step.  The guard and the
input check now report through the resident health ledger (site
``sfire-``) and the diagnostics are read when something asks for them.
A failure still raises the same exception: immediately without a ledger,
at the step's drain with one.
"""
import json

import numpy as np
import pytest

from conftest import requires_gpu


def test_deferred_diagnostic_resolves_once_and_assignment_wins():
    from woof.core.sfire import FireOptions, FireState, _Deferred
    from woof.core.sfire_phys import FuelTable

    state = FireState({}, 1, 1, (1, 10, 1, 10), ((1, 10, 1, 10),), FireOptions(), FuelTable())
    assert state.last_cfl_bound == 0.0 and state.last_ignited_counts == ()
    reads = []
    state.last_cfl_bound = _Deferred(lambda: reads.append(1) or 2.5)
    assert state.last_cfl_bound == 2.5 and state.last_cfl_bound == 2.5
    assert reads == [1]
    state.last_cfl_bound = 4.0
    assert state.last_cfl_bound == 4.0


def _state(*, guard=8, radius=60.0, n=40):
    import cupy as cp
    from woof.core.sfire import FireOptions, FireState, registry_core_options
    from woof.core.sfire_core import IgnitionLine
    from woof.core.sfire_phys import FuelTable
    from dataclasses import replace

    fine = n + 2
    cat = cp.full((fine, fine), np.float32(3), cp.float32)
    zero = cp.zeros_like(cat)
    centre = n * 10.0 / 2
    options = FireOptions(core=replace(registry_core_options(), boundary_guard=guard))
    line = IgnitionLine(centre, centre, centre, centre, 0.0, 0.0, radius, 100.0)
    return FireState.from_static(cat, zero, zero, zero, 10.0, 10.0, halo=1, options=options,
                                 table=FuelTable(), ignitions=(line,), time_start=0.0)


def _advance(state, steps=3):
    import cupy as cp
    wind = cp.full(state.shape, np.float32(2.0), cp.float32)
    for _ in range(steps):
        state.advance(np.float32(0.5), vx=wind, vy=wind)


@requires_gpu
def test_step_diagnostics_equal_the_eager_reads(monkeypatch):
    from woof.core import sfire_core as core
    from woof.core.health_ledger import resident_step

    bounds, counts = [], []
    prop, ignite = core.prop_ls_rk3, core.ignite_fire_device

    def spy_prop(*args, **kwargs):
        out = prop(*args, **kwargs)
        bounds.append(out[2])
        return out

    def spy_ignite(*args, **kwargs):
        count = ignite(*args, **kwargs)
        counts.append(count)
        return count

    monkeypatch.setattr(core, "prop_ls_rk3", spy_prop)
    monkeypatch.setattr(core, "ignite_fire_device", spy_ignite)
    state = _state(guard=2)
    with resident_step():
        _advance(state)
    bound = float(bounds[-1].item())
    assert state.last_cfl_bound == bound
    assert state.last_cfl_exceeded == bool(np.float32(0.5) > np.float32(bound))
    assert state.last_ignited_counts == (int(counts[-1].item()),)
    assert sum(int(count.item()) for count in counts) > 0  # the ignition did land
    metadata = json.loads(json.dumps(state.metadata()))
    assert metadata["last_cfl_bound"] == bound
    assert metadata["last_ignited_counts"] == list(state.last_ignited_counts)


@requires_gpu
def test_guard_hit_raises_in_step_without_a_ledger():
    from woof.core.sfire_core import FireBoundaryReached

    state = _state(guard=8, radius=150.0)  # the ignition reaches the guard band
    with pytest.raises(FireBoundaryReached, match="boundary guard"):
        _advance(state, steps=5)  # ros 100 m/s: the ignition circle reaches the band in step 3


@requires_gpu
def test_guard_hit_raises_at_the_resident_drain(monkeypatch):
    from woof.core.health_ledger import RESIDENT_ENV, resident_mode, resident_step
    from woof.core.sfire_core import FireBoundaryReached

    monkeypatch.setenv(RESIDENT_ENV, "deferred")
    state = _state(guard=8, radius=150.0)
    assert resident_mode() == "deferred"
    finished = []
    with pytest.raises(FireBoundaryReached, match="boundary guard") as caught:
        with resident_step():
            _advance(state, steps=5)
            finished.append(True)  # the step body completes; the drain refuses
    assert finished == [True]
    assert getattr(caught.value, "_woof_deferred_health", False)


@requires_gpu
@pytest.mark.parametrize("guard,recorded", [(-1, False), (8, True)])
def test_guard_word_is_recorded_only_with_a_guard(guard, recorded, monkeypatch):
    from woof.core import health_ledger
    from woof.core.health_ledger import RESIDENT_ENV, resident_step

    monkeypatch.setenv(RESIDENT_ENV, "deferred")
    sites = []
    record = health_ledger.HealthLedger.record

    def spy(self, site, status, describe):
        sites.append(site)
        return record(self, site, status, describe)

    monkeypatch.setattr(health_ledger.HealthLedger, "record", spy)
    state = _state(guard=guard, radius=40.0)  # stays clear of the band: a healthy step
    with resident_step():
        _advance(state, steps=3)
    assert ("sfire-boundary-guard" in sites) is recorded


def _tendency(rho):
    import cupy as cp
    from woof.core.sfire_atm import fire_tendency

    nz, n = 4, 6
    z = cp.asarray(np.arange(nz + 1, dtype=np.float32) * 50, cp.float32)
    zw = cp.ascontiguousarray(cp.broadcast_to(z[:, None, None], (nz + 1, n, n)))
    plane = cp.full((n, n), np.float32(100.0), cp.float32)
    return fire_tendency(plane, plane * 0, plane * 0, plane * 0, terrain=plane * 0, z_at_w=zw,
                         dz8w=cp.ascontiguousarray(zw[1:] - zw[:-1]), mu=plane * 900,
                         c1h=cp.ones(nz, cp.float32), c2h=cp.zeros(nz, cp.float32), rho=rho,
                         fire_ext_grnd=50.0, fire_ext_crwn=50.0, crown_height=0.0,
                         domain=(1, n - 2, 1, n - 2))


@requires_gpu
@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_exchange_input_check_refuses_now_or_at_the_drain(bad):
    import cupy as cp
    from woof.core.health_ledger import resident_step

    rho = cp.full((4, 6, 6), np.float32(1.1), cp.float32)
    th, _ = _tendency(rho)
    assert bool(cp.isfinite(th).all())
    rho[2, 3, 3] = np.float32(bad)
    with pytest.raises(ValueError, match="finite positive density"):
        _tendency(rho)
    with pytest.raises(ValueError, match="finite positive density"):
        with resident_step():
            _tendency(rho)
