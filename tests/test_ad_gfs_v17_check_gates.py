# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 slot gates (woof.ad.gfs_v17.check.slot_gates) on toy slots with known answers, on a card.

THE BREAKAGE THIS PREVENTS: (1) a correct tangent of small sensitivity failed the 1e-6 bar on the centred
difference's own h^2 truncation (NSST and sea-ice pass 2 read 1.3e-6 and 1.6e-6 on real columns) because no size was
both resolved and free of truncation; (2) a correct held-branch tangent at an input sitting on a switch (a
non-negative field at exactly 0) failed as "below FD rounding and not pointwise", while (3) a tangent that misses a
term must still fail, at a switch and off it; (4) a tangent wrong on PART of the columns passed, because every point
where the difference and the tangent disagree was dropped from the ratio as a "switch point" (the rest agrees, the
pair reads 1.000000); (5) a tangent missing a weak dependence of a large output (1e-7 a unit on a 300 K field)
passed, because the smallest size is below the difference's rounding there and "within rounding at some size" was
enough, though four larger sizes resolve it; (6) an output with GFS HUGE filler words (a surface field over a
surface type the column does not have) had its rounding sized by the 1e36 words, so its pairs were never resolved
and, in the whole-step gate, the field dropped out of the worst ratio without a word; (7) a tangent wrong by 1e-5
passed on about half the random directions, because the pair took the estimate closest to 1: at one size the
centred difference's h^2 truncation cancelled the error on the words it kept (the rest dropped as switch points),
while the finer sizes, where the error drops every word, gave no ratio to contradict it; (8) a correct tangent failed
when a FINER step crossed a switch the coarser one did not (TEMPO's rain number tendency on real columns: 3 switch
points at h = 1e-5, none at 1e-4 or 1e-6), because the fix for (7) read the finer difference on the coarser
estimate's words, switch and all; (9) once (8) masked those words, a pair whose every finer check lay on a switch
fell to the rounding-limited pointwise acceptance and passed a tangent wrong by 1e-5.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _cupy():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA card")
    except Exception:
        pytest.skip("no CUDA card")
    return cp


class _Twin:
    slot = "toy"
    switches = "toy"
    reads = ("xin",)
    inputs = ("xin",)
    outputs = ("yout",)

    def __init__(self, deriv):
        self.deriv = deriv

    def inputs_for(self, f):
        return self.inputs

    def outputs_for(self, f):
        return self.outputs

    def tl(self, f, d):
        d("yout")[...] = self.deriv(f["xin"]) * d("xin")

    def ad(self, f, a):
        a("xin")[...] += self.deriv(f["xin"]) * a("yout")
        a("yout")[...] = 0.0


#: random directions the draw-dependent cases are judged on (7 is the one the single-draw cases use)
DIRECTIONS = tuple(range(12))


def _gates(cp, forward, deriv, x, seed=7):
    from woof.ad.gfs_v17.check import slot_gates
    n = x.size
    pool = {"xin": cp.asarray(x, dtype=cp.float64), "yout": cp.zeros(n),
            "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

    def binding(state, ctx):
        f = state.fields
        f["yout"][...] = forward(f["xin"])

    return slot_gates(binding, _Twin(deriv), pool, SimpleNamespace(iteration=0), seed=seed)


def _passes(r):
    # the row's own gates only: the toy is no installed step, so no record of the step is expected of it
    from woof.ad.gfs_v17.columns import verdict
    return not verdict({"slots": [r]}, expected={"rows": (), "composed": False})


def test_truncation_alone_does_not_fail_a_correct_tangent():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a), x)
    assert _passes(r), r["pairs"][0]
    assert r["pairs"][0]["best"]["estimate"] == "richardson"


def test_a_tangent_wrong_by_1e_5_still_fails():
    # for every direction, and a larger error too: 1e-4 sets so many words aside that for some directions no size is
    # resolved on the rest, and the pair passed as "within rounding" at the smallest sizes
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    fwd = lambda a: 2e10 + cp.exp(10 * a)
    for seed in DIRECTIONS:
        for err in (1e-5, -1e-5, 1e-4):
            r = _gates(cp, fwd, lambda a: 10 * cp.exp(10 * a) * (1 + err), x, seed)
            assert not _passes(r), (seed, err, r["pairs"][0].get("best"))
            # the size of the error is reported, not what is left of it on the words that hide it
            assert abs(r["tl_vs_fd_worst_dev"] - abs(err)) < 0.1 * abs(err), (seed, err, r["pairs"][0].get("best"))
        r = _gates(cp, fwd, lambda a: 10 * cp.exp(10 * a), x, seed)
        assert _passes(r) and "pairs_contradicted_over_all_words" not in r, (seed, r["pairs"][0].get("best"))


def _read_over_all_words(fwd, slope, x, seed, wrong):
    """woof.ad.gfs_v17.check.contradiction on host arrays: the finding for a tangent ``wrong`` (relative) too large."""
    from woof.ad.gfs_v17.check import contradiction
    sizes = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
    v = np.random.default_rng(seed).standard_normal(x.shape) * x
    y0, per_size = fwd(x), {}
    for h in sizes:
        yp, ym = fwd(x + h * v), fwd(x - h * v)
        per_size[h] = ((yp - ym) / (2 * h), np.maximum(abs(yp), abs(ym)), yp - y0, y0 - ym,
                       np.maximum(np.maximum(abs(yp), abs(ym)), abs(y0)), np.ones(x.shape, dtype=bool), None)
    ref = np.median([per_size[h][0] for h in sizes[-3:]], axis=0)
    rnd = np.max([abs(2 * h * (per_size[h][0] - ref)) for h in sizes[-3:]], axis=0)
    return contradiction(slope(x) * v * (1 + wrong), sizes, per_size, rnd, out_cols=np.zeros(x.size, dtype=bool))


@pytest.mark.parametrize("carried", [1e6, 1e7, 1e8, 1e9])
def test_an_error_of_1e_5_shows_where_the_forward_cancels_inside(carried):
    # y = (Y + f) - Y rounds like Y, not like y.  With 8 eps |y| as its rounding every word read as a switch and was left
    # out, and at Y = 1e9 a tangent 1e-5 too large passed for 11 of 12 directions
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    fwd, slope = (lambda a: (carried + np.exp(10 * a)) - carried), (lambda a: 10 * np.exp(10 * a))
    for seed in DIRECTIONS:
        for err in (1e-5, -1e-5, 1e-4):
            found = _read_over_all_words(fwd, slope, x, seed, err)
            assert found is not None and abs(found["dev"] - abs(err)) < 0.5 * abs(err), (seed, err, found)
        assert _read_over_all_words(fwd, slope, x, seed, 0.0) is None, seed


def test_a_kink_close_by_is_not_taken_for_the_rounding_of_a_forward_that_cancels():
    # the rounding is read from the second difference at the smallest sizes, where a kink 1e-8 to 1e-5 away shows too
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    c = x * (1 + 10 ** np.random.default_rng(9).uniform(-8, -5, 256))
    for carried in (0.0, 1e6, 1e9):
        fwd = lambda a: (carried + np.exp(3 * a) + np.maximum(a - c, 0.0)) - carried
        for seed in DIRECTIONS:
            assert _read_over_all_words(fwd, lambda a: 3 * np.exp(3 * a) + (a > c), x, seed, 0.0) is None, (carried, seed)


def test_a_tangent_wrong_by_1e_5_fails_where_the_forward_cancels_inside():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    fwd = lambda a: (1e9 + cp.exp(10 * a)) - 1e9
    for seed in DIRECTIONS:
        assert not _passes(_gates(cp, fwd, lambda a: 10 * cp.exp(10 * a) * (1 + 1e-5), x, seed)), seed
        assert _passes(_gates(cp, fwd, lambda a: 10 * cp.exp(10 * a), x, seed)), seed


def test_the_reading_over_all_words_names_what_it_overrules():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a) * (1 + 1e-5), x)
    b = r["pairs"][0]["best"]
    assert b["words_left_out"] == 0 and b["words_kept"] == 256 and "unexplained words set aside" in b["overrules"], b
    assert b["confirmed_at"] < b["h"] and abs(b["confirmed_ratio"] - b["ratio"]) < 0.25 * b["dev"], b
    assert len(r["pairs_contradicted_over_all_words"]) == 1


@pytest.mark.parametrize("distance", [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, -1e-2, -1e-4, -1e-5, -1e-6])
def test_a_correct_tangent_beside_switches_is_not_contradicted_for_any_direction(distance):
    # every word has a kink or a jump somewhere within ``distance`` of it (relative; above or below), so words cross at
    # some sizes and not at others; the held branch's slope is right.  The weak kinks are hidden under the curvature,
    # so the words that carry them are not seen to sit on a switch: the bound on what they can carry must hold them
    cp = _cupy()
    z = np.random.default_rng(3).uniform(0.5, 1.0, 256)
    c = cp.asarray(z * (1 + distance * np.random.default_rng(9).uniform(0, 1, 256)))
    for seed in DIRECTIONS:
        for fwd, der in (
                (lambda a: cp.maximum(a - c, 0.0) + a, lambda a: 1.0 + (a > c)),
                (lambda a: 1e-3 * cp.maximum(a - c, 0.0) + cp.exp(3 * a), lambda a: 1e-3 * (a > c) + 3 * cp.exp(3 * a)),
                (lambda a: 1e-3 * (a > c) + a * a, lambda a: 2 * a),
                (lambda a: 300 + 1e-2 * cp.maximum(a - c, 0.0) + cp.sin(4 * a),
                 lambda a: 1e-2 * (a > c) + 4 * cp.cos(4 * a))):
            r = _gates(cp, fwd, der, z, seed)
            assert _passes(r) and "pairs_contradicted_over_all_words" not in r, (seed, r["pairs"][0].get("best"))


def test_a_kink_nearer_than_the_smallest_sizes_does_not_hide_as_rounding():
    # a kink 1e-7 to 1e-6 from every word: it leaves the straight-line fit that measures the forward's rounding, so it
    # raised the rounding it was compared with, stayed among the kept words unseen, and a right tangent failed at 2e-6
    # for 9 of these 12 directions
    cp = _cupy()
    z = np.random.default_rng(3).uniform(0.5, 1.0, 256)
    c = cp.asarray(z * (1 + 10 ** np.random.default_rng(9).uniform(-7, -6, 256)))
    for seed in DIRECTIONS:
        r = _gates(cp, lambda a: 1e5 + cp.exp(10 * a) + cp.maximum(a - c, 0.0),
                   lambda a: 10 * cp.exp(10 * a) + (a > c), z, seed)
        assert _passes(r) and "pairs_contradicted_over_all_words" not in r, (seed, r["pairs"][0].get("best"))


def test_truncation_at_two_sizes_does_not_confirm_itself():
    # sin(k x): near k = 45 the Richardson value at 1e-3 and the centred difference at 1e-4 are off by the same few parts
    # in 1e6 a word, both truncation, and the offset hides the smaller sizes; the reading over all words says nothing
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    for off in (1e6, 3e6, 1e7):
        for k in (27.0, 45.0):
            for seed in DIRECTIONS[:4]:
                r = _gates(cp, lambda a: off + cp.sin(k * a), lambda a: k * cp.cos(k * a), x, seed)
                assert "pairs_contradicted_over_all_words" not in r, (off, k, seed, r["pairs"][0].get("best"))


def test_held_branch_kink_and_truncation_pass_for_any_direction():
    cp = _cupy()
    y = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    y[::4] = 0.0
    for seed in DIRECTIONS:
        r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0), lambda a: 3 * (a > 0), y, seed)
        assert _passes(r) and r["switch_columns"] == 64, (seed, r["pairs"][0])
        r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0) + 2 * a, lambda a: 3 * (a > 0), y, seed)
        assert not _passes(r), seed


#: the directions of the seed-robust tests: every seed of 0..SEEDS-1 must give the same verdict
SEEDS = 32

# (forward, derivative): a large offset, where only the two largest sizes resolve the pair and their truncation can
# cancel the error on the words each keeps; and no offset, where every size resolves and the error drops every word
# at the small ones
_TOYS = {
    "offset": (lambda cp: (lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a))),
    "plain": (lambda cp: (lambda a: cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a))),
}


@pytest.mark.parametrize("toy", sorted(_TOYS))
@pytest.mark.parametrize("error", [1e-5, -1e-5, 2e-6])
def test_a_wrong_tangent_fails_along_every_direction(toy, error):
    # the truncation of a coarse size can cancel the error on some words; the finer estimates read it on the same words
    cp = _cupy()
    fw, dv = _TOYS[toy](cp)
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    passed = [s for s in range(SEEDS)
              if _passes(_gates(cp, fw, lambda a: dv(a) * (1 + error), x, seed=s))]
    assert passed == [], f"a tangent wrong by {error:g} passed along directions {passed}"


@pytest.mark.parametrize("toy", sorted(_TOYS))
def test_a_correct_tangent_passes_along_every_direction(toy):
    cp = _cupy()
    fw, dv = _TOYS[toy](cp)
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    failed = [s for s in range(SEEDS) if not _passes(_gates(cp, fw, dv, x, seed=s))]
    assert failed == [], f"a correct tangent failed along directions {failed}"


def test_a_coarse_estimate_is_believed_no_closer_than_the_finer_ones_allow():
    # host arrays: the rule itself needs no card
    from woof.ad.gfs_v17.check import credible_deviations
    t = np.ones((1, 4))
    every = np.ones((1, 4), dtype=bool)
    few = np.asarray([[True, False, False, False]])

    def est(h, r, val, good=every, resolved=True, nz=0.0, kind="central", span=None):
        return {"h": h, "span": span or h, "estimate": kind, "r": r, "val": np.full((1, 4), val),
                "nz": np.full((1, 4), nz), "good": good, "resolved": resolved}
    # the coarse size kept one word and reads 1; the finer one, on that word and on all four, reads the error
    got = credible_deviations(t, [est(1e-2, 1.0, 1.0, good=few), est(1e-3, 1.0 - 1e-5, 1.0 - 1e-5)])
    assert got[0] == pytest.approx(1e-5) and got[1] == pytest.approx(1e-5)
    # the order of the list does not matter: finer means a smaller size
    got = credible_deviations(t, [est(1e-3, 1.0 - 1e-5, 1.0 - 1e-5), est(1e-2, 1.0, 1.0, good=few)])
    assert got[1] == pytest.approx(1e-5) and got[0] == pytest.approx(1e-5)
    # a finer estimate within its own rounding does not contradict it (k = 4 times that rounding, over the words)
    got = credible_deviations(t, [est(1e-2, 1.0, 1.0), est(1e-3, None, 1.0 - 4e-5, resolved=False, nz=2e-5)])
    assert got == [0.0, None]
    # a finer estimate with no ratio of its own (it dropped every word) still reads on the coarse one's words
    got = credible_deviations(t, [est(1e-2, 1.0, 1.0), est(1e-3, None, 1.0 - 1e-5, good=~every)])
    assert got[0] == pytest.approx(1e-5) and got[1] is None
    # the Richardson value beside a centred one also reads the larger step: on the centred one's words it is asked
    # only where the forward shows that step crosses no switch of its own, and on its own words
    rich = est(1e-3, None, 1.0 - 1e-3, good=~every, kind="richardson", span=1e-2)
    rich["smooth_over_span"] = ~every
    assert credible_deviations(t, [est(1e-3, 1.0, 1.0), rich]) == [0.0, None]
    rich["smooth_over_span"] = every
    assert credible_deviations(t, [est(1e-3, 1.0, 1.0), rich])[0] == pytest.approx(1e-3)
    rich = est(1e-3, 1.0 - 1e-5, 1.0 - 1e-5, kind="richardson", span=1e-2)
    assert credible_deviations(t, [est(1e-3, 1.0, 1.0), rich])[0] == pytest.approx(1e-5)


def _band_toy(cp, x):
    """(forward, derivative): the large-offset toy (only the largest sizes resolve) with a jump on a band of the
    perturbation, 0.5e-4 to 2e-4 of the direction's size on the + side: it holds no x, so the derivative is that of
    the smooth part, and on most words the step h = 1e-4 lands in it while h = 1e-3 and h = 1e-5 step past or short
    of it: a switch a finer step crosses and a coarser one does not."""
    x0 = cp.asarray(x, dtype=cp.float64)
    d0 = cp.abs(x0) + 1e-3 * float(cp.sqrt(cp.mean(x0 * x0)))        # check._dir, the size of the direction
    lo = 0.5e-4

    def fw(a):
        u = (a - x0) / d0
        return 2e10 + cp.exp(10 * a) + 1.0 * ((u > lo) & (u < 4 * lo))
    return fw, lambda a: 10 * cp.exp(10 * a)


def test_a_switch_crossed_by_a_finer_step_alone_does_not_fail_a_correct_tangent():
    # without the forward's own switch mask on the finer estimates, 21 of these 32 directions failed (CUDA)
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    fw, dv = _band_toy(cp, x)
    failed = [s for s in range(SEEDS) if not _passes(_gates(cp, fw, dv, x, seed=s))]
    assert failed == [], f"a correct tangent failed along directions {failed}"


@pytest.mark.parametrize("error", [1e-5, -1e-5, 5e-6])
def test_a_wrong_tangent_still_fails_where_a_finer_step_alone_crosses_a_switch(error):
    # the mask is read from the forward alone, so it drops no word a wrong tangent could hide on
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    fw, dv = _band_toy(cp, x)
    passed = [s for s in range(SEEDS)
              if _passes(_gates(cp, fw, lambda a: dv(a) * (1 + error), x, seed=s))]
    assert passed == [], f"a tangent wrong by {error:g} passed along directions {passed}"


def test_a_pair_whose_finer_checks_all_lie_on_switches_is_not_accepted_pointwise():
    # one word, switch bands that the 1e-4 and 1e-7 steps land in: on some directions every finer check of the
    # resolved estimate is masked.  Such a pair must not fall to the rounding-limited pointwise acceptance (it passed
    # a tangent wrong by 1e-5 there); only higher precision may judge it
    cp = _cupy()
    x = np.full(1, 0.75)
    x0 = cp.asarray(x)
    d0 = cp.abs(x0) + 1e-3 * float(cp.sqrt(cp.mean(x0 * x0)))

    def fw(a):
        z = a - x0
        u = z / d0
        return z + 100 * z * z + 10 * z ** 3 + 1.0 * ((u > 5e-5) & (u < 2e-4)) + 1.0 * ((u > 5e-8) & (u < 2e-7))

    hit = []
    for s in range(SEEDS):
        r = _gates(cp, fw, lambda a: 1.00001 + 200 * (a - x0), x, seed=s)
        row = r["pairs"][0]
        if row.get("resolved_but_unchecked_on_switches"):
            hit.append(s)
            assert not row.get("pointwise_within_rounding") and not _passes(r), f"direction {s} passed"
    assert hit, "no direction masked every finer check"


@pytest.mark.parametrize("nwords", [1, 4])
@pytest.mark.parametrize("error", [1e-5, -1e-5, 5e-6, 2e-6])
def test_a_wrong_tangent_on_few_words_is_not_accepted_pointwise_beside_switch_bands(nwords, error):
    # (10) the rounding-limited pointwise acceptance passed a tangent wrong by 1e-5 on 20 of 32 directions at one word
    # and 3 of 32 at four (CodeRabbit's toy of #1089: |y| ~ 0 beside jump bands the 1e-4 and 1e-7 steps land in).  Two
    # causes: the forward's measured rounding of the three smallest sizes took the 1.0 jump of a band-hit size as
    # rounding (2^20 eps * 1 / h at every size), and a size whose differing word was "explained as a switch" (by the
    # neighbouring band-hit size) counted as a pass.  A correct tangent is not asserted to pass here: with every finer
    # check on a switch the pair is unjudged in binary64.
    cp = _cupy()
    x = np.full(1, 0.75) if nwords == 1 else np.linspace(0.6, 0.9, nwords)
    x0 = cp.asarray(x)
    d0 = cp.abs(x0) + 1e-3 * float(cp.sqrt(cp.mean(x0 * x0)))

    def fw(a):
        z = a - x0
        u = z / d0
        return z + 100 * z * z + 10 * z ** 3 + 1.0 * ((u > 5e-5) & (u < 2e-4)) + 1.0 * ((u > 5e-8) & (u < 2e-7))

    passed = [s for s in range(SEEDS)
              if _passes(_gates(cp, fw, lambda a: (1.0 + error) + 200 * (a - x0), x, seed=s))]
    assert passed == [], f"a tangent wrong by {error:g} on {nwords} word(s) passed along directions {passed}"


def test_a_correct_tangent_still_passes_on_many_words_beside_switch_bands():
    # the tightening must not turn a correct tangent away where the band-hit sizes leave sizes that read it
    cp = _cupy()
    nwords = 16
    x = np.linspace(0.6, 0.9, nwords)
    x0 = cp.asarray(x)
    d0 = cp.abs(x0) + 1e-3 * float(cp.sqrt(cp.mean(x0 * x0)))

    def fw(a):
        z = a - x0
        u = z / d0
        return z + 100 * z * z + 10 * z ** 3 + 1.0 * ((u > 5e-5) & (u < 2e-4)) + 1.0 * ((u > 5e-8) & (u < 2e-7))

    failed = [s for s in range(SEEDS) if not _passes(_gates(cp, fw, lambda a: 1.0 + 200 * (a - x0), x, seed=s))]
    assert failed == [], f"a correct tangent failed along directions {failed}"


def test_a_band_hit_size_does_not_lift_the_rounding_allowance_of_the_others():
    cp = _cupy()
    from woof.ad.gfs_v17.check import _measured_rounding
    hs = (1e-5, 1e-6, 1e-7)
    z = cp.zeros((1, 1))
    tl = 1.0 + z

    def tup(h, jump):
        y_ = 1e-5 + jump
        fd = (y_ * 0 + tl * 2 * h + jump) / (2 * h)               # the centred difference of a line with a jump
        return (fd, cp.abs(z + y_), z + h + jump, z + h, cp.abs(z + y_), None, None)
    per = {hs[0]: tup(hs[0], 0.0), hs[1]: tup(hs[1], 0.0), hs[2]: tup(hs[2], 1.0)}
    hits = {h: cp.asarray([[h == hs[2]]]) for h in hs}
    plain, _ = _measured_rounding(list(hs), per)
    masked, _ = _measured_rounding(list(hs), per, hits)
    assert float(plain.max()) > 1e-10 and float(masked.max()) == 0.0


def test_a_finer_estimate_is_not_read_where_the_forward_shows_its_step_crosses_a_switch():
    # host arrays: E clean at 1e-4 reads 1 + 3e-7; F at 1e-5 crossed a switch on one of E's words, which the forward
    # alone shows (smooth_over_span False there); F's other words agree with E
    from woof.ad.gfs_v17.check import _smooth_steps, credible_deviations
    t = np.ones((1, 4))
    every = np.ones((1, 4), dtype=bool)
    f_val = np.asarray([[1.0 + 1e3, 1.0, 1.0, 1.0]])
    e = {"h": 1e-4, "span": 1e-4, "estimate": "central", "r": 1.0 + 3e-7, "val": np.full((1, 4), 1.0 + 3e-7),
         "nz": np.zeros((1, 4)), "good": every, "resolved": True}
    f = {"h": 1e-5, "span": 1e-5, "estimate": "central", "r": None, "val": f_val, "nz": np.full((1, 4), 1e-9),
         "good": ~every, "resolved": False}
    assert credible_deviations(t, [e, f])[0] > 1.0                  # read on every word of E: the switch is "wrong"
    f["smooth_over_span"] = np.asarray([[False, True, True, True]])
    assert credible_deviations(t, [e, f])[0] == pytest.approx(3e-7)
    # where the mask takes every word F would read on E's, and F has no words of its own, nothing finer checked E:
    # it is not believed on its own (a truncation cancelling a tangent error would stand)
    f["smooth_over_span"] = ~every
    assert credible_deviations(t, [e, f]) == [None, None]
    # the finest estimate, with nothing finer at all, keeps |r - 1|
    assert credible_deviations(t, [e]) == [pytest.approx(3e-7)]
    # the mask itself, from the forward: centred differences at 1e-2 .. 1e-6 of a smooth forward (truncation c h^2)
    # but with a jump of 0.5 across one step on word 0 only (another on word 1 at two sizes).  The mask names the
    # size that crosses, not its neighbours; where no single size explains the differences, every size near them
    hs = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    clean = [[True, True, True, True]]
    for jumps, want in (({0: [2]}, {2: 0}), ({0: [4]}, {4: 0}), ({0: [0]}, {0: 0}), ({0: [1], 1: [1, 3]}, None)):
        fd = [np.full((1, 4), 1.0 + 0.01 * h * h) for h in hs]
        for w, js in jumps.items():
            for j in js:
                fd[j][0, w] += 0.5 / (2 * hs[j])
        m = [mi.tolist() for mi in _smooth_steps(hs, fd, [np.full((1, 4), 1e-16)] * 5)]
        if want is None:                          # word 1: two sizes cross, so every size of a broken three
            assert [mi[0][0] for mi in m] == [True, False, True, True, True]
            assert not any(mi[0][1] for mi in m)
            continue
        for i, mi in enumerate(m):
            assert mi == ([[False, True, True, True]] if i in want else clean), (jumps, i)
    assert _smooth_steps(hs[:2], fd[:2], [np.zeros((1, 4))] * 2) == [None, None]


def test_held_branch_at_a_kink_passes_and_its_columns_are_counted():
    cp = _cupy()
    x = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    x[::4] = 0.0                                     # a non-negative field exactly at its bound: on the switch
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0), lambda a: 3 * (a > 0), x)
    assert _passes(r), r["pairs"][0]
    assert r["switch_columns"] == 64


def test_held_branch_where_every_moving_point_is_on_a_jump_passes():
    cp = _cupy()
    x = np.zeros(128)
    r = _gates(cp, lambda a: cp.where(a > 0, 1.0 + 0.5 * a, 0.25 * a), lambda a: cp.where(a > 0, 0.5, 0.25), x)
    assert _passes(r), r["pairs"][0]


def test_a_tangent_missing_a_term_fails_at_a_kink_and_off_it():
    cp = _cupy()
    x = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    x[::4] = 0.0
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0) + 2 * a, lambda a: 3 * (a > 0), x)
    assert not _passes(r)
    xs = np.random.default_rng(3).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 1e-3 * a * a, lambda a: 0.0 * a, xs)
    assert not _passes(r)
    x0 = np.full(128, 0.2)                           # on a jump at a threshold that is not an exact zero
    r = _gates(cp, lambda a: cp.where(a > 0.2, 1.0 + 0.5 * a, 0.25 * a), lambda a: 0.0 * a, x0)
    assert not _passes(r)


def test_an_input_at_exactly_zero_with_a_jump_beside_it_is_a_counted_switch():
    # sea-ice snow at exactly 0: the forward jumps for any snow, and the branch at 0 is the isolated value
    cp = _cupy()
    x = np.random.default_rng(4).uniform(0.5, 1.0, 256)
    x[::8] = 0.0
    fwd = lambda a: cp.where(a > 0, 1.0 + 0.5 * a, cp.where(a < 0, 0.3 * a, 0.0))
    r = _gates(cp, fwd, lambda a: cp.where(a > 0, 0.5, 0.0), x)
    assert _passes(r), r["pairs"][0]
    assert r["switch_columns"] == 32
    # the same jump away from an exact zero is not excused: a tangent missing a term there still fails
    r = _gates(cp, fwd, lambda a: 0.0 * a, x)
    assert not _passes(r)


def test_a_tangent_wrong_on_part_of_the_columns_fails_and_is_not_a_switch_point():
    cp = _cupy()
    from woof.ad.gfs_v17.columns import verdict
    x = np.random.default_rng(5).uniform(0.5, 1.0, 256)
    part = cp.asarray(np.arange(256) % 8 == 0)
    for factor in (0.7, 0.0, 1.0 + 1e-4):            # a wrong term, a missing tangent, a small error: 32 columns each
        r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a) * cp.where(part, factor, 1.0), x)
        assert not _passes(r), factor
        assert r["pairs"][0]["wrong_words"]["columns"] == 32, (factor, r["pairs"][0]["wrong_words"])
        assert any("differs from a smooth forward" in b for b in verdict({"slots": [r]}))
    # the correct tangent on the same columns: no wrong word, and the pair passes
    r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a), x)
    assert _passes(r) and "wrong_words" not in r["pairs"][0]


def test_a_small_error_on_one_column_is_counted_and_listed_but_inside_the_bar():
    # 1e-5 on one column of 256 moves the pair's ratio by under the 1e-6 bar: not failed, and never dropped unseen
    cp = _cupy()
    x = np.random.default_rng(5).uniform(0.5, 1.0, 256)
    one = cp.asarray(np.arange(256) == 3)
    r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.exp(a) * cp.where(one, 1.0 + 1e-5, 1.0), x)
    w = r["pairs"][0]["wrong_words"]
    assert w["columns"] == 1 and not w["fails"] and 5e-6 < w["worst_relative_gap"] < 2e-5, w
    assert w["ratio_shift"] < 1e-6
    assert _passes(r) and len(r["pairs_with_counted_wrong_words"]) == 1


def test_a_missing_weak_dependence_fails_though_the_smallest_sizes_are_below_rounding():
    cp = _cupy()
    x = np.random.default_rng(6).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 300.0 + 1e-7 * a, lambda a: 0.0 * a, x)
    assert not _passes(r), r["pairs"][0]
    r = _gates(cp, lambda a: 300.0 + 1e-7 * a, lambda a: 1e-7 + 0.0 * a, x)
    assert _passes(r), r["pairs"][0]


def test_truncation_and_kinks_are_not_called_wrong_words():
    cp = _cupy()
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    r = _gates(cp, lambda a: 2e10 + cp.exp(10 * a), lambda a: 10 * cp.exp(10 * a), x)       # truncation at large sizes
    assert "wrong_words" not in r["pairs"][0] and _passes(r)
    y = np.random.default_rng(2).uniform(0.5, 1.0, 256)
    y[::4] = 0.0                                                                           # held branch at a kink
    r = _gates(cp, lambda a: 3 * cp.maximum(a, 0.0), lambda a: 3 * (a > 0), y)
    assert "wrong_words" not in r["pairs"][0] and _passes(r)
    assert r["columns_on_a_zero_or_tie"] == {"xin": 64}
    z = np.random.default_rng(3).uniform(0.5, 1.0, 256)                                    # a kink NEAR x, crossed at
    k = 0.3 + 3e-4 * np.arange(256) / 256.0                                                # the two largest sizes only
    r = _gates(cp, lambda a: cp.maximum(a - cp.asarray(z * (1 + k * 1e-3)), 0.0) + a, lambda a: 1.0 + 0.0 * a, z)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]


def test_structure_inside_the_larger_steps_that_is_odd_about_the_point_is_not_a_wrong_word():
    # slope 1 within 3e-5 of the point, a steady 1.0003 secant at the sizes above it, odd about the point so the second
    # difference is zero at every size: the two larger sizes agree with each other and not with the tangent, and the
    # smaller sizes agree with the tangent.  The tangent is right.
    cp = _cupy()
    z = np.random.default_rng(11).uniform(0.5, 1.0, 256)
    zc = None

    def fwd(a):
        s = a - zc
        return a + 3e-4 * cp.sign(s) * cp.maximum(cp.abs(s) - 3e-5, 0.0)

    zc = cp.asarray(z)
    r = _gates(cp, fwd, lambda a: 1.0 + 0.0 * a, z)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    # the same forward with a tangent that is neither the slope at the point nor the steady outer one is caught
    r = _gates(cp, fwd, lambda a: 1.001 + 0.0 * a, z)
    assert not _passes(r)


def test_a_kink_beside_a_floor_value_of_a_large_output_is_not_a_wrong_word():
    # a quarter of the words sit at a floor value under a threshold: a response appears on one side only, a million
    # times smaller than the output, and vanishes again at the two smallest sizes.  The held tangent (no response) is
    # one side's slope; the centred difference reads half the other side's, steadily, at four sizes.
    cp = _cupy()
    x = np.random.default_rng(12).uniform(0.5, 1.0, 256)
    x[::4] = 1e-30
    r = _gates(cp, lambda a: 300.0 + cp.where(a > 3e-9, 3e-6 * a, 0.0), lambda a: cp.where(a > 3e-9, 3e-6, 0.0), x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    # a tangent that is neither side's slope there (nor right elsewhere) is still caught
    r = _gates(cp, lambda a: 300.0 + cp.where(a > 3e-9, 3e-6 * a, 0.0), lambda a: 2e-6 + 0.0 * a, x)
    assert not _passes(r)


def test_wrong_words_that_carry_nothing_of_the_pair_are_counted_not_failed():
    # one column whose tangent is 1e-12 of the others' and wrong by half: nothing at the 1e-6 bar can move.  Along every
    # direction: the share of a one-column error is its own direction component over the norm of the pair, so it is
    # a draw of the direction (4.7e-4 at seed 4 on Metal), not a property of the column.
    cp = _cupy()
    x = np.random.default_rng(13).uniform(0.5, 1.0, 256)
    tiny = cp.asarray(np.arange(256) == 5)
    fwd = lambda a: cp.where(tiny, 1e-12, 1.0) * cp.exp(a)
    for s in range(SEEDS):
        r = _gates(cp, fwd, lambda a: cp.where(tiny, 0.5e-12, 1.0) * cp.exp(a), x, seed=s)
        w = r["pairs"][0]["wrong_words"]
        assert w["columns"] == 1 and w["worst_relative_gap"] > 0.4 and w["amplitude_share"] < 1e-6 and not w["fails"], (s, w)
        assert _passes(r), s
    # the same error on a column that carries its share fails: the share is above the 1e-6 bar below which a wrong word
    # is only counted (it is a few 1e-3 for most directions and under 1e-3 for those that put little on this column)
    for s in range(SEEDS):
        r = _gates(cp, lambda a: cp.exp(a), lambda a: cp.where(tiny, 0.5, 1.0) * cp.exp(a), x, seed=s)
        assert not _passes(r) and r["pairs"][0]["wrong_words"]["amplitude_share"] > 1e-5, (s, r["pairs"][0])


def test_a_difference_under_the_quantum_of_the_output_is_not_a_wrong_word():
    # a tendency formed as (T_new - T_old) / dt with T = 250: its quantum is eps * 250 / dt whatever its own size.
    # The response (1e-9 a unit) is resolved at the three largest sizes and exactly zero below them.
    cp = _cupy()
    x = np.random.default_rng(14).uniform(0.5, 1.0, 256)
    fwd = lambda a: ((250.0 + 1e-9 * a) - 250.0) / 720.0
    r = _gates(cp, fwd, lambda a: 1e-9 / 720.0 + 0.0 * a, x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]


def test_a_response_partly_lost_to_rounding_at_the_small_sizes_is_not_a_wrong_word():
    # two parts: one formed against 250 (lost below its quantum at the small sizes), one small and exact.  The large
    # sizes read the whole slope, which the tangent equals; the small sizes read the exact part alone, steadily.
    cp = _cupy()
    x = np.random.default_rng(15).uniform(0.5, 1.0, 256)
    fwd = lambda a: ((250.0 + 1e-9 * a) - 250.0) / 720.0 - 2.5e-13 * a
    slope = 1e-9 / 720.0 - 2.5e-13
    r = _gates(cp, fwd, lambda a: slope + 0.0 * a, x)
    # cleared wherever the two largest sizes resolve the whole slope; the columns whose direction is so small that
    # even those sizes are under the quantum cannot be told from a wrong tangent and stay flagged (a few of 256)
    w = r["pairs"][0].get("wrong_words")
    assert w is None or w["columns"] <= 48, w
    # the tangent of the exact part alone (wrong at the sizes that resolve the whole) is still caught
    r = _gates(cp, lambda a: 1e-9 * a / 720.0 - 2.5e-13 * a, lambda a: -2.5e-13 + 0.0 * a, x)
    assert not _passes(r)


def test_an_isolated_branch_at_full_cover_is_a_counted_tie_not_a_wrong_word():
    # a fraction exactly 1 takes the first value alone; any other fraction blends the two: the blend passes through
    # the point with a slope, the branch at the point has none.  The held tangent (no dependence) is the branch's.
    cp = _cupy()
    x = np.random.default_rng(16).uniform(0.2, 0.9, 256)
    x[::8] = 1.0
    fwd = lambda a: cp.where(a == 1.0, 3.0, a * 3.0 + (1.0 - a) * 5.0)
    r = _gates(cp, fwd, lambda a: cp.where(a == 1.0, 0.0, -2.0), x)
    assert "wrong_words" not in r["pairs"][0], r["pairs"][0]["wrong_words"]
    assert r["columns_on_a_zero_or_tie"] == {"xin": 32}


def test_level_ties_are_found_whichever_axis_holds_the_levels():
    cp = _cupy()
    from woof.ad.gfs_v17.check import _ties
    rng = np.random.default_rng(17)
    a = rng.uniform(0.5, 0.9, (6, 3, 8))             # (level, tracer, column)
    a[4, 1, 2] = a[3, 1, 2]                          # two neighbouring levels of one tracer equal in column 2
    b = np.ascontiguousarray(a.transpose(1, 0, 2))   # the same as (tracer, level, column)
    for arr in (a, b):
        assert cp.asnumpy(_ties(cp.asarray(arr))).tolist() == [False, False, True] + [False] * 5


def test_levels_closer_than_the_smallest_probe_are_ties():
    # a limiter reads the ratio of two level differences behind a threshold: where the state's own difference is
    # under the threshold the branch at the point is "no limiter", and any probe sets the ratio by itself: the
    # response is linear along the direction, not linear in it, and no difference can judge the held tangent
    cp = _cupy()
    from woof.ad.gfs_v17.check import _ties
    rng = np.random.default_rng(18)
    a = rng.uniform(0.5, 0.9, (6, 8))
    a[3, 2] = a[2, 2] * (1.0 + 1e-13)                # two levels 1e-13 apart in column 2
    a[5, 6] = 1e-14                                  # a word 1e-14 of the field's scale from zero in column 6
    assert cp.asnumpy(_ties(cp.asarray(a))).tolist() == [False, False, True, False, False, False, True, False]
    b = rng.uniform(0.5, 0.9, (6, 8))
    b[3, 2] = b[2, 2] * (1.0 + 1e-6)                 # levels a millionth apart are no tie: the smallest probes resolve them
    assert not bool(cp.any(_ties(cp.asarray(b))))


def test_filler_words_of_an_output_do_not_unresolve_its_pairs():
    cp = _cupy()
    x = np.random.default_rng(8).uniform(0.5, 1.0, 256)
    absent = cp.asarray(np.arange(256) % 4 == 0)      # columns without this surface type: the output holds HUGE there
    fwd = lambda a: cp.where(absent, 9.99e36, cp.exp(a))
    r = _gates(cp, fwd, lambda a: cp.where(absent, 0.0, cp.exp(a)), x)
    row = r["pairs"][0]
    assert _passes(r) and "best" in row and not row.get("rounding_limited"), row
    assert all(e["resolved"] for e in row["by_size"][:3]), row["by_size"][:3]
    assert "tangent_on_filler_words" not in r
    r = _gates(cp, fwd, lambda a: cp.where(absent, 0.0, cp.exp(a) * (1 + 1e-5)), x)
    assert not _passes(r)
    r = _gates(cp, fwd, lambda a: cp.exp(a), x)       # a tangent written on the filler words is counted
    assert r["tangent_on_filler_words"] == 64


class _Step:
    """The least a whole-step twin is to check.step_gates: one toy slot, recorded and replayed."""
    schedule = (("toy", 0),)

    def __init__(self, forward, twin):
        self.forward, self.twins, self.records, self.shapes = forward, {"toy": twin}, [], {}

    def record(self, state, ctx):
        from woof.ad.gfs_v17.pool import pool_shapes, snapshot
        f = state.fields
        snap = snapshot(f, ("xin",))
        f["yout"][...] = self.forward(f["xin"])
        self.records = [("toy", 0, snap)]
        self.shapes = pool_shapes(f)

    def tl(self, d):
        self.twins["toy"].tl(self.records[0][2], d)
        return d

    def ad(self, a):
        self.twins["toy"].ad(self.records[0][2], a)
        return a


def test_whole_step_gate_judges_a_field_that_holds_filler_words_and_names_what_it_cannot_judge():
    cp = _cupy()
    from woof.ad.gfs_v17.check import step_gates
    n = 256
    x = np.random.default_rng(9).uniform(0.5, 1.0, n)
    absent = cp.asarray(np.arange(n) % 4 == 0)
    fwd = lambda a: cp.where(absent, 9.99e36, cp.exp(a))

    def run(deriv):
        pool = {"xin": cp.asarray(x), "yout": cp.zeros(n),
                "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}
        return step_gates(_Step(fwd, _Twin(deriv)), pool, SimpleNamespace(iteration=0), inputs=["xin"])

    r = run(lambda a: cp.where(absent, 0.0, cp.exp(a)))
    assert "best" in r["fields"][0] and r["tl_vs_fd_worst_dev"] <= 1e-6, r["fields"][0]
    assert not r.get("fields_not_resolved") and not r.get("fields_with_no_tangent_where_the_forward_moves")
    r = run(lambda a: cp.where(absent, 0.0, 1.01 * cp.exp(a)))          # wrong everywhere by 1 %
    assert r["tl_vs_fd_worst_dev"] > 1e-6 or r.get("fields_not_resolved") == ["yout"], r["fields"][0]
    r = run(lambda a: 0.0 * a)                                           # no tangent at all
    assert r.get("fields_with_no_tangent_where_the_forward_moves") == ["yout"]


def test_the_dot_only_whole_step_gate_takes_no_sizes():
    """columns.run_columns gates the composed step with sizes=() (dot test only): no centred difference to round."""
    cp = _cupy()
    from woof.ad.gfs_v17.check import central_rounding, step_gates
    assert central_rounding((), {}, {}) == {}
    n = 64
    pool = {"xin": cp.asarray(np.random.default_rng(3).uniform(0.5, 1.0, n)), "yout": cp.zeros(n),
            "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}
    r = step_gates(_Step(cp.exp, _Twin(cp.exp)), pool, SimpleNamespace(iteration=0), inputs=["xin"], sizes=())
    assert r["dot"] is not None

# -- the dot test's two forms (engine audit P0, check.py:39): a skew error in the adjoint ---------------------------
class _SkewTwin(_Twin):
    """An identity tangent (yout = xin) whose adjoint carries a skew matrix S on top of the identity's transpose."""

    def __init__(self, skew):
        super().__init__(lambda a: 1.0)
        self.skew = skew

    def tl(self, f, d):
        d("yout")[...] = d("xin")

    def ad(self, f, a):
        a("xin")[...] += a("yout") + self.skew @ a("yout")
        a("yout")[...] = 0.0


def test_a_skew_adjoint_error_fails_through_the_independent_pair():
    # <v, (I + S) M v> = <Mv, Mv> for every v when M = I and S is skew: the squares pair reads rounding while the
    # independent pair reads the error; the verdict judges both at the existing 1e-12 bar
    cp = _cupy()
    from woof.ad.gfs_v17.check import slot_gates
    from woof.ad.gfs_v17.columns import verdict
    n = 256
    x = np.random.default_rng(11).uniform(0.5, 1.0, n)
    k = cp.asarray(np.random.default_rng(12).standard_normal((n, n)))

    def run(skew):
        pool = {"xin": cp.asarray(x), "yout": cp.zeros(n),
                "physics_timestep_initial_air_temperature": cp.full((2, n), 280.0)}

        def binding(state, ctx):
            state.fields["yout"][...] = state.fields["xin"]

        return slot_gates(binding, _SkewTwin(skew), pool, SimpleNamespace(iteration=0), seed=7)

    none = {"rows": (), "composed": False}
    wrong = run(k - k.T)
    assert wrong["tl_vs_fd_worst_dev"] <= 1e-6 and wrong["dot"]["rel"] <= 1e-12, wrong["dot"]
    assert wrong["dot"]["rel_pair"] > 1e-3, wrong["dot"]
    bad = verdict({"slots": [wrong]}, expected=none)
    assert bad and all("independent pair" in b for b in bad), bad
    right = run(cp.zeros((n, n)))
    assert right["dot"]["rel"] <= 1e-12 and right["dot"]["rel_pair"] <= 1e-12, right["dot"]
    assert not verdict({"slots": [right]}, expected=none)
