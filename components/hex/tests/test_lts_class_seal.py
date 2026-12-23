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
