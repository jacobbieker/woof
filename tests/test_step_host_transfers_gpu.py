"""A forecast step's host<->device transfers, by name and count.

Each route may make only the transfers listed here in an ordinary step.  A new
one fails with the function that makes it.  Move it off the step, or, when the
step cannot do without it, add it here with the reason.
"""

from __future__ import annotations

import warnings

import pytest

cp = pytest.importorskip("cupy")

from conftest import requires_gpu
from _host_transfers import count_transfers
import test_tiled_two_boundary_intervals_gpu as case
from tilestream import test_join as join
from woof.core import streaming
from woof.ingest.lateral_bc import bind_lateral_boundary_clock

pytestmark = requires_gpu

#: The most transfers a step may make at each site: a resident step, and one tile of a streamed step.
RESIDENT = {
    # The health status words, which the ledger judges once a step (on Metal it polls).
    ("read", "core/health_ledger.py:_drain_own"): 1,
}
TILED = {
    # The tile's boundary tables, packed: a buffer that changes tiles refills them.
    ("upload", "ingest/lateral_bc.py:_upload_packed"): 1,
    ("read", "core/health_ledger.py:_drain_own"): 1,
}


def _count(stepper, state, cfg, clock):
    """Transfers of step 5, inside the second boundary interval."""
    join._drive(stepper, state, cfg, clock, case.INTERVAL_STEPS + 1)
    with count_transfers() as counts:
        join._drive(stepper, state, cfg, clock, 1)
    cp.cuda.runtime.deviceSynchronize()
    return counts


def _check(counts, allowed, times=1):
    over = {site: n for site, n in counts.items() if n > allowed.get(site, 0) * times}
    assert not over, f"host transfers beyond the listed ones: {over}"


@pytest.mark.parametrize("rung", ["dry", "mp10"])
def test_a_resident_step_makes_only_the_listed_transfers(rung):
    from woof.core.dycore import step
    cfg = case._cfg(rung)
    state, _ = join.build_domain(cfg, seed=join.SEED, boundaries=case._boundaries(cfg), warmup=0)
    clock = case._clock(cfg)
    bind_lateral_boundary_clock(state, clock)
    _check(_count(step, state, cfg, clock), RESIDENT)


@pytest.mark.parametrize("rung", ["dry", "mp10"])
def test_a_streamed_step_uploads_each_tiles_forcing_once(rung):
    cfg = case._cfg(rung)
    state, _ = join.build_domain(cfg, seed=join.SEED, boundaries=case._boundaries(cfg), warmup=0)
    clock = case._clock(cfg)
    bind_lateral_boundary_clock(state, clock)
    tile = case.GEOMETRIES["dividing"][2]
    options = streaming.StreamingOptions(mode="on", tile_nx=tile, tile_ny=tile, nbuffers=2, halo=None, store="host")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stepper = streaming.make_stepper(state, cfg, options,
                                         build=streaming.standalone_domain_builder(grid_id=int(cfg.grid_id)))
    assert streaming.is_streaming(stepper)
    counts = _count(stepper, state, cfg, clock)
    _check(counts, TILED, times=case.NTILES)
    assert counts["upload", "ingest/lateral_bc.py:_upload_packed"] > 0, "the recorder saw no forcing upload"


@pytest.mark.parametrize("limit", [0, 1 << 20])
def test_packed_forcing_follows_the_interval(limit):
    """Kept blocks and, past the memory limit, blocks packed on each reload give the same words."""
    import numpy as np
    from woof.ingest.lateral_bc import PackedIntervals
    tables = PackedIntervals(limit_bytes=limit)
    slot = cp.empty(10, dtype=cp.float32)
    for position in (0, 0, 1, 0):
        for tile in (0, 1):
            base = 100.0 * position + 10.0 * tile
            arrays = [np.full((2, 3), base), np.array([-0.0, base, np.nan, 0.1])]
            tables.upload(tile, position, arrays, slot)
            want = np.concatenate([a.ravel() for a in arrays]).astype(np.float32)
            assert cp.asnumpy(slot).tobytes() == want.tobytes()
    assert tables.nbytes == (80 if limit else 0)


def test_a_new_transfer_is_named():
    """The counter sees each kind of transfer (a guard that cannot fail proves nothing)."""
    import numpy as np
    with count_transfers() as counts:
        value = cp.asarray(np.ones(3, dtype=np.float32))
        float(value[0])
        cp.asnumpy(value)
        value.get()
    assert counts == {("upload", "outside woof"): 1, ("read", "outside woof"): 3}
    with pytest.raises(AssertionError, match="outside woof"):
        _check(counts, RESIDENT)
