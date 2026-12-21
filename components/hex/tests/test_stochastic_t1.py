"""SPPT/SKEB on the simplified (T1) physics step: words against the full-physics StochasticPhysics.apply path."""
import math
import os
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.stochastic import StochasticConfig

NZ, NC, NE = 2, 4, 6


def gpu():
    if os.environ.get('HEX_STOCHASTIC_GPU_TESTS') != '1':
        pytest.skip('set HEX_STOCHASTIC_GPU_TESTS=1 only on a mutex-granted card')
    return pytest.importorskip('cupy')


def tetrahedron():
    radius = 6371220.
    cell = np.asarray([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float64)/math.sqrt(3)
    edges = np.asarray(list(combinations(range(4), 2)), np.int32)
    dual = np.asarray([sorted(set(range(4))-set(e)) for e in edges], np.int32)
    arrays = dict(cellsOnEdge=edges, verticesOnEdge=dual,
                  cellsOnVertex=np.asarray([sorted(set(range(4))-{i}) for i in range(4)], np.int32),
                  areaCell=np.full(4, math.pi*radius**2), dcEdge=np.full(6, radius*math.acos(-1/3)),
                  dvEdge=np.full(6, radius*math.acos(-1/3)))
    for kind, points in (('Cell', cell), ('Vertex', -cell)):
        arrays['lat'+kind] = np.arcsin(points[:, 2])
        arrays['lon'+kind] = np.arctan2(points[:, 1], points[:, 0])
        for i, axis in enumerate('xyz'):
            arrays[axis+kind] = points[:, i]*radius
    mesh = SimpleNamespace(arrays=arrays, attrs={'sphere_radius': radius}, n_cells=4, n_edges=6)
    vertical = SimpleNamespace(zgrid=np.broadcast_to(np.asarray([0, 1000, 3000])[:, None], (3, 4)),
                               n_vert_levels=2)
    return mesh, vertical


def fields(cp):
    """Padded (one garbage column) state and a physics increment; binary-exact tendencies at dt = 64."""
    rng = np.random.default_rng(3)
    f = lambda shape, lo, hi: cp.asarray(rng.uniform(lo, hi, shape).astype(np.float32))
    state = SimpleNamespace(rho=f((NZ, NC+1), .5, 1.5), rho_theta=f((NZ, NC+1), 280, 300),
                            scalars=f((1, NZ, NC+1), 1e-3, 5e-3), rho_u=f((NZ, NE+1), -5, 5))
    rho_edge = f((NZ, NE+1), .5, 1.5)
    new = dict(rho_theta=state.rho_theta+f((NZ, NC+1), -.5, .5), qv=state.scalars[0]+f((NZ, NC+1), -1e-4, 1e-4),
               rho_u=state.rho_u+f((NZ, NE+1), -1, 1))
    return state, rho_edge, new


@pytest.mark.parametrize('options', [dict(sppt=True), dict(skeb=True), dict(sppt=True, skeb=True, logit=True)])
def test_perturb_update_equals_the_full_physics_apply(options):
    cp = gpu()
    from woof.hex.stochastic import StochasticPhysics, perturb_update
    mesh, vertical = tetrahedron()
    config = StochasticConfig(degree=3, amplitude=4, seed=11, **options)
    state, rho_edge, new = fields(cp)
    wind = state.rho_u/rho_edge
    dt = 64.
    out = perturb_update(StochasticPhysics(mesh, vertical, config), state=state, rho_edge=rho_edge,
                         normal_velocity=wind, time_seconds=128., dt=dt,
                         rho_theta=(state.rho_theta, new['rho_theta']), qv=(state.scalars[0], new['qv']),
                         rho_u=(state.rho_u, new['rho_u']))
    # The x4 path: the increment as the held tendency, apply, then state + dt * held.
    held = SimpleNamespace(rho=cp.zeros_like(state.rho), rho_theta=(new['rho_theta']-state.rho_theta)/dt,
                           scalars=(state.rho*(new['qv']-state.scalars[0])/dt)[None],
                           rho_u=(new['rho_u']-state.rho_u)/dt)
    StochasticPhysics(mesh, vertical, config).apply(held, state=state, rho_edge=rho_edge, normal_velocity=wind,
                                                    time_seconds=128., dt=dt, names=('qv',))
    expect = (state.rho_theta+dt*held.rho_theta, state.scalars[0]+dt*held.scalars[0]/state.rho,
              state.rho_u+dt*held.rho_u)
    for got, want, old in zip(out, expect, (state.rho_theta, state.scalars[0], state.rho_u)):
        scale = float(cp.max(cp.abs(want-old)))
        assert scale > 0
        cp.testing.assert_allclose(got[:, :got.shape[1]-1], want[:, :got.shape[1]-1], rtol=1e-5,
                                   atol=2e-6*float(cp.max(cp.abs(want))))
    assert bool(cp.any(out[0][:, :NC] != new['rho_theta'][:, :NC]))
    # The garbage column is never forced.
    cp.testing.assert_array_equal(out[0][:, NC], new['rho_theta'][:, NC])
    cp.testing.assert_array_equal(out[2][:, NE], new['rho_u'][:, NE])


def test_a_zero_increment_is_returned_bit_for_bit():
    cp = gpu()
    from woof.hex.stochastic import StochasticPhysics, perturb_update
    mesh, vertical = tetrahedron()
    state, rho_edge, _ = fields(cp)
    out = perturb_update(StochasticPhysics(mesh, vertical, StochasticConfig(sppt=True, degree=3, amplitude=4)),
                         state=state, rho_edge=rho_edge, normal_velocity=state.rho_u/rho_edge, time_seconds=0.,
                         dt=64., rho_theta=(state.rho_theta, state.rho_theta), qv=(state.scalars[0], state.scalars[0]),
                         rho_u=(state.rho_u, state.rho_u))
    cp.testing.assert_array_equal(out[0], state.rho_theta)
    cp.testing.assert_array_equal(out[1], state.scalars[0])
    cp.testing.assert_array_equal(out[2], state.rho_u)


def _fake_model(state, new, dycore):
    from woof.hex.ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel as M
    model = SimpleNamespace(dycore=dycore, tskin=0, tsoil=0, dt=64., rho_edge0=None,
                            metrics={'physics_forward_s': 0.0})
    model.rho_edge0 = None
    model._physics_forward_arrays = lambda k, *a: ((new['rho_theta'], new['qv'], new['rho_u'], 1, 2), None)
    return model, M._physics_forward


def test_default_step_is_byte_identical_and_driver_has_no_stochastic_attribute():
    """No ``dycore.stochastic``: the state is the physics output word for word, and nothing is imported."""
    from woof.hex.cuda_driver import CudaDryDycoreDriver
    assert not hasattr(CudaDryDycoreDriver, 'stochastic')
    rng = np.random.default_rng(5)
    mk = lambda *s: rng.standard_normal(s).astype(np.float32)
    state = SimpleNamespace(rho=mk(NZ, NC+1), rho_theta=mk(NZ, NC+1), scalars=mk(1, NZ, NC+1), rho_u=mk(NZ, NE+1))
    new = dict(rho_theta=mk(NZ, NC+1), qv=mk(NZ, NC+1), rho_u=mk(NZ, NE+1))
    want = {k: v.copy() for k, v in new.items()}
    dycore = SimpleNamespace(atmosphere=SimpleNamespace(state=state))
    model, step = _fake_model(state, new, dycore)
    step(model, 0)
    assert state.rho_theta.tobytes() == want['rho_theta'].tobytes()
    assert state.scalars[0].tobytes() == want['qv'].tobytes()
    assert state.rho_u.tobytes() == want['rho_u'].tobytes()


def test_model_step_with_stochastic_equals_perturb_update():
    cp = gpu()
    from woof.hex.stochastic import StochasticPhysics, perturb_update
    mesh, vertical = tetrahedron()
    config = StochasticConfig(sppt=True, skeb=True, degree=3, amplitude=4, seed=2)
    state, rho_edge, new = fields(cp)
    want = perturb_update(StochasticPhysics(mesh, vertical, config), state=state, rho_edge=rho_edge,
                          normal_velocity=state.rho_u/rho_edge, time_seconds=3*64., dt=64.,
                          rho_theta=(state.rho_theta, new['rho_theta']), qv=(state.scalars[0], new['qv']),
                          rho_u=(state.rho_u, new['rho_u']))
    want = [w.copy() for w in want]
    dycore = SimpleNamespace(atmosphere=SimpleNamespace(state=state), stochastic=StochasticPhysics(mesh, vertical, config))
    model, step = _fake_model(state, new, dycore)
    model.rho_edge0 = rho_edge
    model._stoch_base = 2*64.
    step(model, 1)
    cp.testing.assert_array_equal(state.rho_theta, want[0])
    cp.testing.assert_array_equal(state.scalars[0], want[1])
    cp.testing.assert_array_equal(state.rho_u, want[2])


def test_second_window_continues_the_pattern_clock():
    cp = gpu()
    from woof.hex.stochastic import StochasticPhysics
    mesh, vertical = tetrahedron()
    state, rho_edge, new = fields(cp)
    dycore = SimpleNamespace(atmosphere=SimpleNamespace(state=state),
                             stochastic=StochasticPhysics(mesh, vertical, StochasticConfig(sppt=True, degree=3)))
    model, step = _fake_model(state, new, dycore)
    model.rho_edge0 = rho_edge
    from woof.hex.ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel as M
    M._begin_stochastic_window(model)
    step(model, 0)
    step(model, 1)
    M._begin_stochastic_window(model)               # the next forward_trajectory
    step(model, 0)                                  # k restarts at 0: no 'moved backwards'
    assert model._stoch_clock == 3*64.


def test_adjoint_refuses_with_stochastic():
    from woof.hex.ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel as M
    with pytest.raises(NotImplementedError, match='stochastic'):
        M.adjoint_trajectory(SimpleNamespace(stochastic_config=object()), {}, {})


def test_restore_then_forward_matches_an_uninterrupted_run():
    cp = gpu()
    from woof.hex.ad.compiled.simplified_model import SimplifiedPhysicsRegionalModel as M
    from woof.hex.stochastic import StochasticPhysics
    mesh, vertical = tetrahedron()
    config = StochasticConfig(sppt=True, skeb=True, degree=3, amplitude=4, seed=9)

    def build():
        state, rho_edge, new = fields(cp)
        dycore = SimpleNamespace(atmosphere=SimpleNamespace(state=state), stochastic=StochasticPhysics(mesh, vertical, config))
        model, step = _fake_model(state, new, dycore)
        model.rho_edge0 = rho_edge
        model.stochastic_snapshot = lambda: M.stochastic_snapshot(model)
        return model, step, state

    def window(model, step, steps):
        M._begin_stochastic_window(model)
        for k in range(steps):
            step(model, k)

    a, step_a, state_a = build()
    window(a, step_a, 2)
    saved = a.stochastic_snapshot()
    held = {k: getattr(state_a, k).copy() for k in ('rho_theta', 'rho_u', 'scalars')}
    window(a, step_a, 2)
    b, step_b, state_b = build()
    for k, v in held.items():
        getattr(state_b, k)[...] = v
    M.stochastic_restore(b, saved)
    window(b, step_b, 2)
    cp.testing.assert_array_equal(state_b.rho_theta, state_a.rho_theta)
    cp.testing.assert_array_equal(state_b.rho_u, state_a.rho_u)
    with pytest.raises(ValueError, match='both be present'):
        M.stochastic_restore(b, None)
    with pytest.raises(ValueError, match='lacks'):
        M.stochastic_restore(b, {'process': saved['process']})
