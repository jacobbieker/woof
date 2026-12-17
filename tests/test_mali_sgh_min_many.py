"""MALI subglacial hydrology: check_timestep's parallel minima give the one-thread fold's words.

``li_sgh_min_many_v842`` finds each limit's minimum with a parallel reduction so that a subcycle reads its
step with one short copy. It must return the word ``li_sgh_min_v842`` (the Fortran-order fold
``m = li_min(m, w)`` from ``words[0]``) returns, at RKIND 4 and 8.

THE BREAKAGES THESE PREVENT
---------------------------
1. A NaN in the limits. The fold restarts after it, and returns it when it is the last word.
2. A signed-zero tie. The fold keeps the later word, so the reduction must keep the word at the highest index.
3. The short lengths 0, 1 and 2, and lengths that are not a multiple of the block.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu


def _cases(real):
    rng = np.random.default_rng(20261217)
    nan, inf = real(np.nan), real(np.inf)
    out = []
    for n in (1, 2, 3, 255, 256, 257, 1000, 70001):
        out.append(rng.uniform(1.0, 9.0, n).astype(real))
    zeros = np.array([1.0, 0.0, -0.0, 2.0, 0.0, -0.0, 3.0], real)
    out += [zeros, zeros[::-1].copy(), np.array([-0.0, 0.0], real), np.array([0.0, -0.0], real)]
    tie = rng.uniform(1.0, 9.0, 5000).astype(real)
    tie[[17, 2600]] = 0.0
    tie[[300, 4999]] = -0.0
    out.append(tie)
    tie2 = tie.copy()
    tie2[4999], tie2[4000] = real(0.0), real(-0.0)
    out.append(tie2)
    after_nan = rng.uniform(1.0, 9.0, 5000).astype(real)
    after_nan[[10, 3000]] = real(0.0)
    after_nan[2000] = nan
    after_nan[[2500, 4500]] = [real(-0.0), real(0.0)]
    out.append(after_nan)
    for where in ((0,), (4999,), (100, 3000), (0, 4998), (2500,)):
        w = rng.uniform(1.0, 9.0, 5000).astype(real)
        w[list(where)] = nan
        w[[50, 3500]] = real(0.25)
        out.append(w)
    out += [np.array([nan], real), np.array([nan, real(3.0)], real), np.array([real(3.0), nan], real),
            np.array([inf, real(1.0e36), inf], real), np.full(300, nan, real)]
    return out


@requires_gpu
@pytest.mark.parametrize("precision", ["r4", "r8"])
def test_the_parallel_minima_are_the_fold_s_words(precision):
    import cupy as cp
    from woof.hex.mpas_ice import rkind
    from woof.hex.mpas_ice import subglacial_hydro_v842 as sgh

    real = rkind.PRECISIONS[precision]
    uint = np.uint32 if real == np.float32 else np.uint64
    serial = sgh._function(precision, "li_sgh_min_v842")
    many = sgh._function(precision, "li_sgh_min_many_v842")
    cases = _cases(real)
    by_length = {}
    for c in cases:
        by_length.setdefault(c.size, []).append(c)
    groups = [same[k:k + 5] for same in by_length.values() for k in range(0, len(same), 5)]
    assert max(len(g) for g in groups) == 5          # every block of the launch sees a full-length input
    for group in groups:
        group = [cp.asarray(c) for c in group]
        n = int(group[0].size)
        want = cp.empty(len(group), real)
        for k, g in enumerate(group):
            serial((1,), (1,), (want[k:k + 1], g, np.int32(n)))
        got = cp.full(5, real(7.0))
        many((len(group),), (sgh.MIN_THREADS,), (got, *group, *(group[0],) * (5 - len(group)), np.int32(n)))
        assert np.array_equal(cp.asnumpy(got[:len(group)]).view(uint), cp.asnumpy(want).view(uint)), n
    # each case at its own full length, one block each
    for c in cases:
        g = cp.asarray(c)
        want = cp.empty(1, real)
        serial((1,), (1,), (want, g, np.int32(g.size)))
        got = cp.empty(5, real)
        many((1,), (sgh.MIN_THREADS,), (got, g, g, g, g, g, np.int32(g.size)))
        assert cp.asnumpy(got[:1]).view(uint)[0] == cp.asnumpy(want).view(uint)[0], c.size


@requires_gpu
def test_a_zero_length_reads_the_first_word_like_the_fold():
    import cupy as cp
    from woof.hex.mpas_ice import subglacial_hydro_v842 as sgh

    words = cp.asarray(np.array([5.0, 1.0], np.float32))
    want, got = cp.empty(1, np.float32), cp.empty(5, np.float32)
    sgh._function("r4", "li_sgh_min_v842")((1,), (1,), (want, words, np.int32(0)))
    sgh._function("r4", "li_sgh_min_many_v842")((1,), (sgh.MIN_THREADS,), (got, words, words, words, words, words, np.int32(0)))
    assert float(cp.asnumpy(got)[0]) == float(cp.asnumpy(want)[0]) == 5.0
