"""The radiance term's device ``grady`` (woof/da/var/radiance.py): the host cost's words, so a device tier's
``(I + U^T H'^T R^-1 H' U) cv`` keeps TL, grady and AD on the device without changing a word.  A cost with a
VarBC control block keeps the host route (the device route's TL would leave the block out)."""

from __future__ import annotations

import numpy as np
import pytest

from woof.da.var import radiance as rad

from test_var_radiance import _batch


def _cp_or_skip():
    from woof import backend
    if backend.active() not in ("cuda", "mlx", "host"):
        pytest.skip("needs a woof backend")
    import cupy
    return cupy


def test_device_grady_is_the_host_costs_words():
    cp = _cp_or_skip()
    rng = np.random.default_rng(41)
    term = rad.RadianceTerm([_batch(rng, 9, 8, 7, n=300, nchan=4)], (9, 8, 7))
    y = rng.standard_normal(term.m)
    err = np.asarray(term.err, dtype=np.float64)
    mask = np.asarray(term.mask, dtype=bool)
    want = -np.where(mask, y, np.float64(0.0)) / (err * err)      # VarCost.grady
    got = term.grady(cp.asarray(y), cp.asarray(err), cp.asarray(mask.astype(np.int32)))
    assert np.array_equal(got.get().view(np.uint64), want.view(np.uint64))
    got = term.grady(y, cp.asarray(err), cp.asarray(mask.astype(np.int32)))   # a host TL (VarBC)
    assert np.array_equal(got.get().view(np.uint64), want.view(np.uint64))
