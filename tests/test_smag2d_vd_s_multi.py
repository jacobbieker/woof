"""The multi-row vertical scalar diffusion deposits wrf_smag_vd_s's words.

``woof.core.dycore.launch_wrf_smag2d_vertical`` launches
``kernels/smag2d_vd_s_multi.cu`` wrf_smag_vd_s_multi for up to eight scalar
rows at a time, forming the row-independent K and density averages and rdz
once per point, where it launched ``wrf_smag_vd_s`` once per row.  These
cases hold the two routes (``WOOF_SMAG_VD_MULTI``) to the same tendency
words for ten rows (two launches; a theta row reconstructing t_2 from thb)
on a periodic and an open sloped, moist domain with stretched-level
weights, in a child process under the default (fast) numerics as well as
strict (run with ``GPUWM_WRF_EXACT=1`` as well), and pin the refusal of
row sets the per-row order would see differently.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = pytest.mark.gpu

ROWS = 10


def _tendencies(cfg, state, enabled, seed=11):
    import cupy as cp

    from woof.core import dycore

    nz, ny, nx = state.p.shape
    rng = np.random.default_rng(seed)
    khv = cp.asarray(0.5 + 40.0 * rng.random((nz, ny, nx)), dtype=cp.float32)
    km = cp.asarray(0.5 + 40.0 * rng.random((nz, ny, nx)), dtype=cp.float32)
    fields = [cp.asarray(rng.standard_normal((nz, ny, nx)) * (1e-3 if r else 2.0),
                         dtype=cp.float32) for r in range(ROWS)]
    tends = [cp.asarray(rng.standard_normal((nz, ny, nx)), dtype=cp.float32)
             for _ in range(ROWS)]
    rows = [(fields[r], tends[r], r == 0) for r in range(ROWS)]
    previous = dycore.SMAG_VD_MULTI_ENABLED
    dycore.SMAG_VD_MULTI_ENABLED = enabled
    try:
        assert dycore._smag_vd_s_multi_rows(rows, khv, nz, ny, nx) is enabled
        dycore.launch_wrf_smag2d_vertical(
            state, cfg, km, ru=None, rv=None, rw=None, rth=None, rqv=None,
            time_t=False, kmv=km, khv=khv, scalar_rows=rows, surface=False)
    finally:
        dycore.SMAG_VD_MULTI_ENABLED = previous
    return [cp.asnumpy(t).view(np.uint32) for t in tends]


def _identity(boundary):
    """Child-process body: both routes, the same words."""
    from test_smag2d_tke_faces import _state

    cfg, state = _state(boundary == "open", 0)
    assert state.thb.ndim == 3
    _check_identity(cfg, state)
    # Flat terrain carries a 1-D thb: the kernels' thb3d=0 branch.
    state.thb = state.thb[:, 0, 0].copy()
    _check_identity(cfg, state)
    print("IDENTICAL")


def _check_identity(cfg, state):
    per_row = _tendencies(cfg, state, False)
    multi = _tendencies(cfg, state, True)
    moved = 0
    for r in range(ROWS):
        assert np.array_equal(multi[r], per_row[r]), r
        moved += int(np.count_nonzero(multi[r] != _tendencies_seed_words(state, r)))
    assert moved > 0


def _tendencies_seed_words(state, r, seed=11):
    """The initial tendency words of row ``r`` (the launch must add to them)."""
    nz, ny, nx = state.p.shape
    rng = np.random.default_rng(seed)
    rng.random((nz, ny, nx))
    rng.random((nz, ny, nx))
    for _ in range(ROWS):
        rng.standard_normal((nz, ny, nx))
    words = [np.asarray(rng.standard_normal((nz, ny, nx)), dtype=np.float32)
             for _ in range(ROWS)]
    return words[r].view(np.uint32)


@requires_gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("boundary", ["periodic", "open"])
def test_multi_row_launch_deposits_the_words_wrf_smag_vd_s_deposits(boundary, numerics):
    if numerics == "fast" and os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        pytest.skip("GPUWM_WRF_EXACT=1 is strict numerics")
    here = Path(__file__).resolve().parent
    code = (f"import os, sys; sys.path.insert(0, {str(here)!r}); "
            "import test_smag2d_vd_s_multi as t; "
            f"os.environ['GPUWM_NUMERICS'] = {numerics!r}; "
            "from woof import numerics; "
            f"assert numerics.mode() == {numerics!r}, numerics.mode(); "
            f"t._identity({boundary!r})")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, env=dict(os.environ), timeout=900)
    assert result.returncode == 0 and "IDENTICAL" in result.stdout, (
        result.stdout[-4000:] + result.stderr[-4000:])


@requires_gpu
def test_row_sets_the_per_row_order_would_see_differently_take_the_per_row_launch():
    import cupy as cp

    from woof.core.dycore import _smag_vd_s_multi_rows

    shape = (4, 3, 5)
    a, b, c = (cp.zeros(shape, dtype=cp.float32) for _ in range(3))
    khv = cp.ones(shape, dtype=cp.float32)
    assert _smag_vd_s_multi_rows([(a, b, False), (c, a, False)], khv, *shape) is False
    assert _smag_vd_s_multi_rows([(a, b, False), (c, b, False)], khv, *shape) is False
    assert _smag_vd_s_multi_rows([(a, b, False)], b, *shape) is False
    assert _smag_vd_s_multi_rows([(a[:, :, :4], b[:, :, :4], False)], khv[:, :, :4],
                                 4, 3, 4) is False
    assert _smag_vd_s_multi_rows([(a, b, True), (b.copy(), c, False)], khv, *shape) is True
    # A field that is an offset view overlapping another row's tend.
    n = a.size
    big = cp.zeros(2 * n, dtype=cp.float32)
    tend, field = big[:n].reshape(shape), big[n // 2:n // 2 + n].reshape(shape)
    assert _smag_vd_s_multi_rows([(a, tend, False), (field, c, False)], khv, *shape) is False
