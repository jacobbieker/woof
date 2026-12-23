"""The slim rate-class state of a checkpoint: the full class carrier back, bit for bit (host only)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys import class_seal


def bits(a):
    return np.ascontiguousarray(a).tobytes()


def case(rng, cells=900, edges=2700, levels=40):
    def words(*shape, dtype=np.float32):
        return rng.standard_normal(shape).astype(dtype)
    reference = dict(state=dict(rho=words(levels, cells), rho_u=words(levels, edges), scalars=words(3, levels, cells)),
                     physics=dict(pools={'diag.tten.1': np.asfortranarray(words(levels, cells + 1)),
                                         'diag.uten.1': words(levels, edges + 1),
                                         'diag.count.1': rng.integers(0, 9, (levels, cells + 1), dtype=np.int32),
                                         'mesh.zs.1': words(4)}))
    part = NS(cell_l2g=rng.permutation(cells)[:500], edge_l2g=rng.permutation(edges)[:1600])
    held = dict(state={}, physics=dict(pools={}, isice=15), time_seconds=5400., mesh='local', vertical='local')
    for group, source in ((held['state'], reference['state']), (held['physics']['pools'], reference['physics']['pools'])):
        for name, whole in source.items():
            n = whole.shape[-1]
            take = part.cell_l2g if n in (cells, cells + 1) else part.edge_l2g
            if n < cells:
                group[name] = whole.copy()
                continue
            local = whole[..., take]
            if n in (cells + 1, edges + 1):
                local = np.concatenate((local, np.full(local.shape[:-1] + (1,), 7, local.dtype)), axis=-1)
            local[..., 400:420] += 1                       # halo columns this class advanced itself
            group[name] = np.asfortranarray(local) if whole.flags.f_contiguous else local
    held['state']['rho'][0, :3] = [np.nan, -0., 0.]        # compared as bits, never as numbers
    reference['state']['rho'][0, part.cell_l2g[:3]] = [np.nan, 0., -0.]
    return held, reference, part


def test_the_full_class_state_comes_back_bit_for_bit():
    held, reference, part = case(np.random.default_rng(3))
    small = class_seal.slim(held, reference, part)
    assert 'mesh' not in small and small['fields']['state', 'rho'].get('whole') is None
    size = lambda tree: sum(size(v) for v in tree.values()) if isinstance(tree, dict) else getattr(tree, 'nbytes', 0)
    assert size(small['fields']) < .2 * (size(held['state']) + size(held['physics']['pools']))
    back = class_seal.expand(small, reference, part)
    assert back['time_seconds'] == 5400. and back['physics']['isice'] == 15 and back['mesh'] is None
    for ours, theirs in ((back['state'], held['state']), (back['physics']['pools'], held['physics']['pools'])):
        assert list(ours) == list(theirs)
        for name, value in theirs.items():
            assert ours[name].dtype == value.dtype and ours[name].shape == value.shape
            assert ours[name].flags.f_contiguous == value.flags.f_contiguous, name
            assert bits(ours[name]) == bits(value), name


def test_another_global_carrier_is_refused_and_the_full_form_is_still_read():
    held, reference, part = case(np.random.default_rng(4))
    small = class_seal.slim(held, reference, part)
    assert class_seal.expand(held, reference, part) is held
    reference['state']['rho_u'][5, part.edge_l2g[9]] += 1
    with pytest.raises(ValueError, match='another global carrier: rho_u'):
        class_seal.expand(small, reference, part)
    with pytest.raises(ValueError, match='unknown LTS class state'):
        class_seal.expand(dict(small, class_delta='later'), reference, part)


def test_interface_arrays_keep_their_words():
    rng = np.random.default_rng(5)
    planes = np.zeros((6, 5, 40, 300), np.float32)
    planes[0] = rng.standard_normal(planes[0].shape)
    planes[3, 0, 0, :2] = [-0., np.nan]
    tree = dict(tick=36, lanes=[dict(G=planes, hold=np.zeros((40, 900))), dict(G=rng.standard_normal((90, 90)))])
    packed = class_seal.sparse(tree)
    assert packed['lanes'][0]['hold']['words'] is None and packed['lanes'][1]['G'] is tree['lanes'][1]['G']
    back = class_seal.dense(packed)
    assert back['tick'] == 36 and back['lanes'][0]['hold'].shape == (40, 900)
    assert bits(back['lanes'][0]['G']) == bits(planes) and not back['lanes'][0]['hold'].any()


def test_a_seal_without_class_state_resumes_and_says_so(tmp_path):
    """Recovery seals written before they kept class state: the global carrier and its receipt, nothing beside them."""
    from woof.hex.mpasphys import lts_v842
    seal = tmp_path / 'seal-00010800.pkl'
    seal.write_bytes(b'carrier')
    route = NS(carrier={}, carrier_path=str(seal), moving_resume=True, operator=None)
    state, line = lts_v842.sealed_class_state(route, False)
    assert state is None and str(seal) in line and 'does not match' in line and 'word for word' in line
    route.moving_resume = False
    assert lts_v842.sealed_class_state(route, True)[1] == line           # --restart-from
    assert lts_v842.sealed_class_state(route, False) == (None, None)
    route.moving_resume, route.operator = True, 'op.npz'                 # a move needs none
    assert lts_v842.sealed_class_state(route, False) == (None, None)
    route.carrier = None
    assert lts_v842.sealed_class_state(route, True) == (None, None)


@pytest.mark.parametrize('top, devices', [(1, None), (1, '0,1'), (2, None)])
def test_only_time_step_classes_reach_the_class_state(monkeypatch, tmp_path, capfd, top, devices):
    """A mesh with one rate leaves for the ordinary route, on one card or several, before anything writes or misses
    class files (ClassMoving alone writes them); a mesh with two says that this carrier has none."""
    from woof.hex import fullstep_lts_admission
    from woof.hex.mpasphys import features_v842, lts_v842, moving_mpi_v842, moving_resident_v842, runtime_v842, samehost_v842
    from woof.hex.mpasphys.checkpoint_v842 import CheckpointRoute
    from woof.hex.mpasphys.moving_v842 import MovingRoute

    class Classes(Exception):
        pass

    def built(*a, **k):
        raise Classes
    inputs = (NS(arrays={}), NS(vertical_grid=None)) + (None,) * 5
    monkeypatch.setattr(runtime_v842, 'keeps_initialized_deformation', lambda row: False)
    monkeypatch.setattr(moving_resident_v842, 'class_inputs', lambda *a: (inputs, None))
    monkeypatch.setattr(moving_mpi_v842, 'prepare_moving', lambda *a: (inputs, dict(route=NS())))
    monkeypatch.setattr(fullstep_lts_admission, 'admit_mesh_rates', lambda *a, **k: (np.array([1, top]), {}))
    monkeypatch.setattr(fullstep_lts_admission, 'resumed_interface_damping', built)     # the first step only classes take
    monkeypatch.setattr(features_v842, 'run_native_dynamics', lambda args, *a, moving: ('one step', args, moving))
    monkeypatch.setattr(samehost_v842, 'run_samehost_ranks', lambda args, *a, moving: ('ranks', args, moving))
    # a moving region on several cards never enters the class executor; a fixed mesh with checkpoints does
    route = CheckpointRoute(fixed_mesh=True, cli_restart=True) if devices else MovingRoute()
    route.carrier, route.carrier_path, route.moving_resume = {}, tmp_path / 'seal-00010800.pkl', True
    call = lambda: lts_v842.run_lts_classes(NS(fullstep_lts_mode='active', samehost_devices=devices), NS(), NS(dimensions={}, configs=dict(
        config_number_of_sub_steps=2)), tmp_path, [], '2025-05-19_12:00:00', None, 75., 10, tmp_path, moving=route)
    if top == 1:
        name, arguments, moving = call()
        assert name == ('ranks' if devices else 'one step') and moving is route
        assert devices or arguments.fullstep_lts_mode is None
        assert 'no class state' not in capfd.readouterr().err
    else:
        with pytest.raises(Classes):
            call()
        assert capfd.readouterr().err.count('seal-00010800.pkl has no class state') == 1
