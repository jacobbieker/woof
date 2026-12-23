"""The rate classes' own state beside a checkpoint, as what the global carrier does not already hold.

A class's carrier words are mostly copies of the global carrier's: its owned columns are, and most halo words agree.
A slim class file keeps the words that differ (compared as bits) and leaves out the mesh and vertical grid, which the
resuming run has.  ``expand`` returns the class carrier the full form held, bit for bit, and refuses another global
carrier.  Interface arrays, mostly zeros, are kept as their non-zero words.
"""
from __future__ import annotations

import zlib

import numpy as np

SLIM = 'gpuwm-hex.mpas-lts-class-delta/v1'
_MIN_BYTES = 1 << 16
_WORD = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _bits(array):
    return array.view(_WORD[array.itemsize])


def _pack(values, base):
    """``values`` as its words that differ from ``base`` (None: zero), or None when that is not smaller."""
    if values.dtype.hasobject or values.itemsize not in _WORD:
        return None
    differs = _bits(values) != (0 if base is None else _bits(base))
    count = int(np.count_nonzero(differs))
    if count * values.itemsize + differs.size // 8 >= values.nbytes:
        return None
    return dict(mask=np.packbits(differs) if count else None, words=values[differs] if count else None)


def _unpack(packed, target):
    """Put the packed words into ``target`` (C-ordered)."""
    if packed['mask'] is not None:
        differs = np.unpackbits(packed['mask'], count=target.size).astype(bool).reshape(target.shape)
        target[differs] = packed['words']
    return target


def _arrays(payload):
    for name, value in payload['state'].items():
        yield ('state', name), value
    for name, value in payload['physics']['pools'].items():
        yield ('pools', name), value


def _ids(partition, reference):
    """(local count, global count, global id of each local entity) of the cells and the edges."""
    cells, edges = np.asarray(partition.cell_l2g), np.asarray(partition.edge_l2g)
    n_cells = reference['state']['rho'].shape[-1]
    n_edges = reference['state']['rho_u'].shape[-1]
    return (len(cells), n_cells, cells), (len(edges), n_edges, edges)


def _taken(whole, shape, dtype, ids):
    """The global array's words at this class's entities (last axis), or None when the field is not laid out so."""
    if whole is None or whole.dtype != dtype or not shape or whole.shape[:-1] != tuple(shape[:-1]):
        return None
    for count, total, take in ids:
        tail = shape[-1] - count
        if tail in (0, 1) and whole.shape[-1] == total + tail:    # one element of native garbage storage, or none
            return np.ascontiguousarray(whole[..., take]), tail
    return None


def slim(payload, reference, partition):
    """A class carrier against the global carrier of the same instant (``MovingRoute.carrier_payload`` of both)."""
    wholes, ids = dict(_arrays(reference)), _ids(partition, reference)
    fields = {}
    for key, value in _arrays(payload):
        value = np.asarray(value)
        entry = dict(whole=value)
        found = (_taken(np.asarray(wholes[key]), value.shape, value.dtype, ids)
                 if key in wholes and value.nbytes >= _MIN_BYTES else None)
        if found is not None:
            base, tail = found
            packed = _pack(value[..., :base.shape[-1]], base)
            if packed is not None:
                entry = dict(packed, shape=value.shape, dtype=value.dtype.str, base_crc=zlib.crc32(base),
                             tail=np.array(value[..., base.shape[-1]:]) if tail else None,
                             fortran=value.ndim > 1 and value.flags.f_contiguous)
        fields[key] = entry
    kept = {key: value for key, value in payload.items() if key not in ('state', 'mesh', 'vertical', 'physics')}
    physics = {key: value for key, value in payload['physics'].items() if key != 'pools'}
    return dict(kept, physics=physics, class_delta=SLIM, fields=fields)


def expand(payload, reference, partition):
    """The class carrier ``slim`` was given, without its mesh and vertical grid; the full form comes back as it is."""
    if 'class_delta' not in payload:
        return payload
    if payload['class_delta'] != SLIM:
        raise ValueError(f"unknown LTS class state form {payload['class_delta']!r}")
    wholes, ids = dict(_arrays(reference)), _ids(partition, reference)
    state, pools = {}, {}
    for (group, name), entry in payload['fields'].items():
        if 'whole' in entry:
            value = entry['whole']
        else:
            found = _taken(np.asarray(wholes[group, name]), entry['shape'], np.dtype(entry['dtype']), ids)
            if found is None or zlib.crc32(found[0]) != entry['base_crc']:
                raise ValueError(f'the LTS class state belongs to another global carrier: {name} differs')
            value = _unpack(entry, found[0])
            if entry['tail'] is not None:
                value = np.concatenate((value, entry['tail']), axis=-1)
            if entry['fortran']:
                value = np.asfortranarray(value)
        (state if group == 'state' else pools)[name] = value
    kept = {key: value for key, value in payload.items() if key not in ('class_delta', 'fields')}
    return dict(kept, state=state, physics=dict(payload['physics'], pools=pools), mesh=None, vertical=None)


def sparse(tree):
    """Nested dicts and lists with each large, mostly zero array as its non-zero words."""
    if isinstance(tree, dict):
        return {key: sparse(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(sparse(value) for value in tree)
    if isinstance(tree, np.ndarray) and tree.nbytes >= _MIN_BYTES:
        packed = _pack(tree, None)
        if packed is not None:
            return dict(packed, sparse_shape=tree.shape, dtype=tree.dtype.str)
    return tree


def dense(tree):
    if isinstance(tree, dict):
        if 'sparse_shape' in tree:
            return _unpack(tree, np.zeros(tree['sparse_shape'], np.dtype(tree['dtype'])))
        return {key: dense(value) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(dense(value) for value in tree)
    return tree
