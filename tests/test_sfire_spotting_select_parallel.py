"""Firebrand release selection: the parallel route gives the serial select's words.

``select_releases`` splits ``sfire_spotting_select`` (one GPU thread, an O(count x n) rank search) into
parallel kernels. For every case it must give the serial kernel's potential, point and count words, release
positions, release properties and landing generation counts, byte for byte.

THE BREAKAGES THESE PREVENT
---------------------------
1. Ties. Equal potentials share a rank, so a rank window can hold no candidate (a run spans it) and the pick
   falls back to the LAST candidate at the minimum error; the serial loop keeps the FIRST with error <= 2.
2. Few candidates (count - 1 <= 2): the serial loop stops after the first candidate.
3. The escalating lows (1e-6, 1e-5, 1e-4 in REAL words) and the limited branch's second count.
4. NaN and infinite potentials, negative zero, strided FGI rows and grids that are not a multiple of a chunk.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu


def _cases():
    rng = np.random.default_rng(20261217)
    out = []

    def case(ax, ay, sx, sy, limit, burn, fgi_pad=0, fgi=None):
        fy, fx = ay * sy, ax * sx
        if fgi is None:
            fgi = rng.uniform(0.0, 2.0, (fy, fx + fgi_pad)).astype(np.float32)
        out.append((ax, ay, sx, sy, limit, burn.astype(np.float32).reshape(fy, fx), fgi.astype(np.float32)))

    for ax, ay, sx, sy, frac, limit in ((4, 6, 2, 3, 0.3, 7), (10, 9, 3, 4, 0.2, 5), (30, 20, 4, 4, 0.1, 40),
                                        (17, 13, 5, 3, 0.5, 3), (25, 25, 10, 10, 0.05, 100), (7, 5, 1, 1, 1.0, 2)):
        fy, fx = ay * sy, ax * sx
        burn = np.where(rng.random((fy, fx)) < frac, rng.uniform(0.0, 1.0, (fy, fx)), 0.0)
        case(ax, ay, sx, sy, limit, burn, fgi_pad=3)
        # ties: a few distinct levels, so ranks repeat and windows fall inside runs
        levels = rng.integers(1, 6, (fy, fx)) * np.where(rng.random((fy, fx)) < frac, 1.0, 0.0)
        case(ax, ay, sx, sy, limit, levels, fgi=np.ones((fy, fx)))
        # one large run around the order statistic
        run = np.where(rng.random((fy, fx)) < frac, 3.0, 0.0)
        run.flat[:: 97] = 5.0
        run.flat[5:: 89] = 1.0
        case(ax, ay, sx, sy, limit, run, fgi=np.ones((fy, fx)))
    # the escalating lows: values straddle 1e-6, 1e-5 and 1e-4
    for limit in (1, 4, 20, 60, 200):
        burn = rng.choice(np.array([0.0, 5e-7, 1e-6, 2e-6, 1e-5, 2e-5, 1e-4, 2e-4, 3e-4]), (40, 30))
        case(10, 10, 3, 4, limit, burn, fgi=np.ones((40, 30)))
    # count - 1 <= 2, and no candidates at all
    for k in (0, 1, 2, 3, 4):
        burn = np.zeros((12, 12))
        burn.flat[rng.choice(144, k, replace=False)] = rng.uniform(0.1, 1.0, k)
        case(4, 4, 3, 3, 1, burn, fgi=np.ones((12, 12)))
    # NaN, infinity and negative zero
    burn = np.where(rng.random((40, 36)) < 0.3, rng.uniform(0.0, 1.0, (40, 36)), 0.0)
    burn[3, 4] = burn[10, 20] = np.nan
    burn[5, 5] = burn[30, 30] = np.inf
    burn[6, 6] = -0.0
    case(12, 10, 3, 4, 9, burn, fgi_pad=1)
    return out


def _order_paths(potential, limit):
    """The serial order statistic's exits on the host (NumPy float32), per call: "early" (count - 1 <= 2),
    "first" (the first candidate within error 2) or "last" (the last candidate at the minimum error)."""
    a = potential.ravel()
    paths = []

    def order_masked(lo, count, order):
        diff = count - 1
        cand = np.flatnonzero(a > lo)
        errors = [abs(order - int(np.count_nonzero(a > a[i]))) for i in cand]
        if diff <= 2:
            paths.append("early")
            return a[cand[0]] if errors[0] <= diff else np.float32(0)
        within = [i for i, e in zip(cand, errors) if e <= 2]
        if within:
            paths.append("first")
            return a[within[0]]
        paths.append("last")
        m = min(errors)
        return a[[i for i, e in zip(cand, errors) if e == m][-1]]

    low = np.float32(1.0e-6)
    count = int(np.count_nonzero(a > low))
    for _ in range(2):
        if count <= limit:
            break
        low = np.float32(10.0 * float(low))
        count = int(np.count_nonzero(a > low))
    if count > limit:
        low = order_masked(low, count, limit)
        count = int(np.count_nonzero(a > low))
        if count > 0:
            order_masked(low, count, int(np.float32(count) / np.float32(2.0)))
    elif count > 0:
        order_masked(low, count, int(np.float32(0.5) * np.float32(count)))
    return paths


def test_the_chunk_matches_the_kernel_s():
    from woof.core import sfire_spotting as sp
    assert f"#define SFIRE_SELECT_CHUNK {sp.SELECT_CHUNK}\n" in sp.module_source()


def _serial(ax, ay, sx, sy, limit, burn, fgi, levels):
    import cupy as cp
    from woof.core import sfire_spotting as sp
    fy, fx = burn.shape
    potential = cp.zeros((fy, fx), cp.float32)
    gen = cp.zeros((ay + 8, ax + 8), cp.int32)
    selection = cp.zeros(2, cp.int32)

    def run(release, prop):
        sp._launch("sfire_spotting_select", 1, (burn, fgi, potential, release, prop, gen, selection,
            *map(np.int32, (fx, fy, ax, ay, sx, sy, limit, levels, release.shape[1], fgi.strides[0] // 4)),
            *map(np.float32, (50.0, 10.0, 10.0, 900.0, 0.0, 513000.0))))
    run(cp.empty((3, 0), cp.float32), cp.empty((5, 0), cp.float32))
    points = int(selection[0].item())
    release = cp.zeros((3, points * levels), cp.float32)
    prop = cp.zeros((5, points * levels), cp.float32)
    if points:
        run(release, prop)
    return potential, selection, release, prop, gen


def _parallel(ax, ay, sx, sy, limit, burn, fgi, levels):
    import cupy as cp
    from woof.core import sfire_spotting as sp
    gen = cp.zeros((ay + 8, ax + 8), cp.int32)
    selected = sp.select_releases(burn, fgi, limit)
    release = cp.zeros((3, selected.points * levels), cp.float32)
    prop = cp.zeros((5, selected.points * levels), cp.float32)
    if selected.points:
        selected.emit(release, prop, gen, coarse_width=ax, sr_x=sx, sr_y=sy, maxheight=50.0, diam=10.0,
                      effd=10.0, temp=900.0, tvel=0.0, density=513000.0)
    return selected.potential, selected.selection, release, prop, gen


@requires_gpu
@pytest.mark.parametrize("levels", [1, 5])
def test_the_parallel_selection_is_the_serial_select_s_words(levels):
    import cupy as cp
    names = ("potential", "points and count", "release", "properties", "generation counts")
    picked, paths = set(), set()
    for k, (ax, ay, sx, sy, limit, burn, fgi) in enumerate(_cases()):
        burn_d = cp.asarray(burn)
        fgi_d = cp.asarray(fgi)[:, :burn.shape[1]]
        want = _serial(ax, ay, sx, sy, limit, burn_d, fgi_d, levels)
        got = _parallel(ax, ay, sx, sy, limit, burn_d, fgi_d, levels)
        for name, w, g in zip(names, want, got):
            w, g = cp.asnumpy(w), cp.asnumpy(g)
            assert w.shape == g.shape and w.tobytes() == g.tobytes(), (k, name)
        paths.update(_order_paths(cp.asnumpy(want[0]), limit))
        points, count = cp.asnumpy(want[1]).tolist()
        picked.add((points > 0, count > limit))
    assert picked == {(False, False), (True, False), (True, True)}
    assert paths == {"early", "first", "last"}, paths
