"""Firebrand insertion: the parallel route gives the serial insert's words.

``generate_particles`` runs ``sfire_spotting_generate`` (one GPU thread over
the whole particle capacity) as parallel kernels.  For every case the
particles, identifiers, counters and consumed releases must be the serial
kernel's, byte for byte.

THE BREAKAGES THESE PREVENT
---------------------------
1. The identifier counter restarts from 0 once it is within 10 of INT_MAX,
   part way through an insert.
2. A refused release (an occupied slot past the active particles, or a zero
   release position inside the counted run) stops the serial insert there:
   the items before it are written, the releases are not consumed and the
   active count is not advanced.
3. No release, or more releases than free capacity: nothing is written.
4. Imported records (source and life) and NaN properties (written as the
   native helper's NaN word).
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

INT_MAX = 2147483647


def _case(rng, capacity, active, nrel, valid, start, *, imported=False, hole=None, occupied=None, nan=False):
    coords = rng.uniform(-5, 5, (3, capacity)).astype(np.float32)
    prop = rng.uniform(0, 1, (5, capacity)).astype(np.float32)
    ident = np.zeros((3, capacity), np.int32)
    ident[0, :active] = rng.integers(1, 1000, active)
    ident[1:, :active] = rng.integers(1, 1000, (2, active))
    if occupied is not None:
        ident[0, active + occupied] = -3
    release = np.zeros((3, nrel), np.float32)
    release[:2, :valid] = rng.uniform(1.0, 50.0, (2, valid)).astype(np.float32)
    release[2, :valid] = rng.uniform(0, 100, valid).astype(np.float32)
    if hole is not None:
        release[0, hole] = 0.5          # truncates to 0: refused, and not counted
        release[0, valid:valid + 1] = 7.0
        release[1, valid:valid + 1] = 7.0  # keeps the count at ``valid``
    rprop = rng.uniform(0, 1, (5, nrel)).astype(np.float32)
    if nan:
        rprop[1, ::3] = np.float32(np.nan)
        rprop[3, 1] = -np.float32(np.nan)
    control = np.array([start, 0, 0], np.int32)
    extra = {}
    if imported:
        extra = dict(release_life=rng.integers(0, 50, nrel).astype(np.int32),
                     release_source=rng.integers(1, 9999, nrel).astype(np.int32))
    return (coords, prop, ident, release, rprop, control), extra


def _cases():
    rng = np.random.default_rng(20261218)
    out = []
    for capacity, active, nrel, valid in ((64, 10, 20, 20), (1000, 0, 300, 250), (5000, 4000, 900, 900),
                                          (40, 30, 20, 10), (40, 30, 20, 11), (16, 0, 8, 0), (16, 3, 0, 0)):
        for start in (0, 12345, INT_MAX - 15, INT_MAX - 10, INT_MAX - 1, -7):
            out.append(_case(rng, capacity, active, nrel, valid, start))
    out.append(_case(rng, 200, 20, 60, 50, 5, imported=True))
    out.append(_case(rng, 200, 20, 60, 50, INT_MAX - 30, imported=True, nan=True))
    for refused in (0, 1, 17, 49):
        out.append(_case(rng, 200, 20, 60, 50, INT_MAX - 20, occupied=refused))
        out.append(_case(rng, 200, 20, 60, 49, 100, hole=refused))
    return out


def _serial(args, extra):
    import cupy as cp
    from woof.core import sfire_spotting as sp
    coords, prop, ident, release, rprop, control = (cp.asarray(a) for a in args)
    nrel, capacity = release.shape[1], coords.shape[1]
    imported = bool(extra)
    life = cp.asarray(extra["release_life"]) if imported else cp.zeros(nrel, cp.int32)
    source = cp.asarray(extra["release_source"]) if imported else cp.zeros(nrel, cp.int32)
    sp._launch("sfire_spotting_generate", 1, (coords, prop, ident, release, rprop, life, source, control,
               *map(np.int32, (capacity, nrel, imported, 1000000))))
    return coords, prop, ident, release, control


@requires_gpu
@pytest.mark.parametrize("k", range(len(_cases())))
def test_parallel_insert_matches_the_serial_words(k):
    import cupy as cp
    from woof.core import sfire_spotting as sp
    args, extra = _cases()[k]
    want = [cp.asnumpy(a) for a in _serial(args, extra)]
    refused = bool(want[4][2])
    if refused:
        with pytest.raises(ValueError, match="firebrand insertion"):
            sp.generate_particles(*(cp.asarray(a) for a in args), **extra)
    # the words, with the refusal read by hand
    from woof.core import health_ledger
    coords, prop, ident, release, rprop, control = (cp.asarray(a) for a in args)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(health_ledger, "read_status", lambda status, **kw: 0)
        got = sp.generate_particles(coords, prop, ident, release, rprop, control, **extra)
    for name, g, w in zip(("coordinates", "properties", "identifiers", "releases", "control"), got, want):
        g = cp.asnumpy(g)
        assert g.dtype == w.dtype and g.shape == w.shape, name
        assert (g.view(np.uint32 if g.dtype == np.float32 else g.dtype) ==
                w.view(np.uint32 if w.dtype == np.float32 else w.dtype)).all(), name
