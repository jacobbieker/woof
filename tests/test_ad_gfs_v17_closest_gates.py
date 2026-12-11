# SPDX-License-Identifier: Apache-2.0
"""The shared "closest to 1" rule (woof.ad.gfs_v17.check.credible_central) of the gates beside slot_gates.

THE BREAKAGE THIS PREVENTS: handover, check_drag_pool, the radiation proof (TL table and dcyc2t3), surface_gates and
the carried radiation step each took the finite-difference size whose ratio sat closest to 1, so at one size the
centred difference's h^2 truncation cancelled a real tangent error (the finer sizes, where the error drops every
word, gave nothing to contradict it).  They now read every pair as slot_gates does (#1083, #1089).  Toys on the host:
no card.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from woof.ad.gfs_v17.check import credible_central, credible_functional

SIZES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
SEEDS = 32
ROOT = pathlib.Path(__file__).resolve().parents[1]

# (forward, derivative): a large offset, where only the two largest sizes resolve the pair and their truncation can
# cancel the error; and no offset, where every size resolves and the error drops every word at the small ones
_TOYS = {
    "offset": (lambda a: 2e10 + np.exp(10 * a), lambda a: 10 * np.exp(10 * a)),
    "plain": (lambda a: np.exp(10 * a), lambda a: 10 * np.exp(10 * a)),
    "smooth": (lambda a: np.sin(3 * a) * a * a + a, lambda a: 3 * np.cos(3 * a) * a * a + 2 * a * np.sin(3 * a) + 1),
}


def _pair(toy, error, seed, naive=False):
    fw, dv = _TOYS[toy]
    x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
    v = np.random.default_rng(seed).standard_normal(256)
    t = dv(x) * v * (1 + error)
    fd, ym = {}, {}
    for h in SIZES:
        yp, yn = fw(x + h * v), fw(x - h * v)
        fd[h], ym[h] = (yp - yn) / (2 * h), np.maximum(np.abs(yp), np.abs(yn))
    got = credible_central(t, SIZES, fd, ym)
    if naive:
        # the rule this replaces: the resolved size's ratio closest to 1, no finer check
        tt = float(np.sum(t * t))
        r = {}
        for h in SIZES:
            if tt ** 0.5 > 1e6 * np.linalg.norm(ym[h]) * 2.2e-16 / h:
                good = np.abs(fd[h] - t) <= 1e-6 * np.maximum(np.abs(fd[h]), np.abs(t)) + 64 * 2.2e-16 * ym[h] / h
                tg = t * good
                if np.sum(tg * tg) > 0:
                    r[h] = float(np.sum(fd[h] * good * tg)) / float(np.sum(tg * tg))
        return min((abs(x_ - 1) for x_ in r.values()), default=None)
    return got["dev"]


def _passes(dev):
    return dev is not None and dev <= 1e-6


@pytest.mark.parametrize("toy", sorted(_TOYS))
def test_a_correct_tangent_passes_along_every_direction(toy):
    failed = [s for s in range(SEEDS) if not _passes(_pair(toy, 0.0, s))]
    assert failed == [], f"a correct tangent failed along directions {failed}"


@pytest.mark.parametrize("toy", sorted(_TOYS))
@pytest.mark.parametrize("error", [1e-5, -1e-5, 5e-6])
def test_a_wrong_tangent_fails_along_every_direction(toy, error):
    passed = [s for s in range(SEEDS) if _passes(_pair(toy, error, s))]
    assert passed == [], f"a tangent wrong by {error:g} passed along directions {passed}"


def test_the_rule_it_replaces_passed_a_wrong_tangent():
    # the toy bites: closest to 1 alone accepts a tangent wrong by 1e-5 along some direction
    passed = [s for s in range(SEEDS) if _passes(_pair("offset", 1e-5, s, naive=True))]
    assert passed, "the naive rule no longer passes this toy: pick one that does, or the tests above prove nothing"


def test_a_pair_the_forward_leaves_unresolved_reads_none():
    t = np.ones((3, 4))
    fd = {h: np.ones((3, 4)) for h in SIZES}
    ym = {h: np.full((3, 4), 1e30) for h in SIZES}          # every size under its rounding
    got = credible_central(t, SIZES, fd, ym)
    assert got["dev"] is None and not got["unchecked_on_switches"]


def _kink_pair(error, seed, forward_mask):
    """y = 3 / (1 + max(x, 0)) of words of which 1 in 8 sit exactly at the kink x = 0 (the hand-over's max(qv, 0) on
    real columns: 391 of 112,640 words), the tangent holding the x >= 0 branch there as the generated code does."""
    rng = np.random.default_rng(1)
    x = rng.uniform(0.5, 1.0, 256)
    x[rng.random(256) < 0.125] = 0.0
    v = np.random.default_rng(seed).standard_normal(256)
    t = np.where(x >= 0, -3.0 / (1 + x) ** 2, 0.0) * v * (1 + error)
    fw = lambda a: 3.0 / (1 + np.maximum(a, 0.0))                      # noqa: E731
    y0 = fw(x)
    fd, ym, sd = {}, {}, {}
    for h in SIZES:
        yp, yn = fw(x + h * v), fw(x - h * v)
        fd[h], ym[h], sd[h] = (yp - yn) / (2 * h), np.maximum(np.abs(yp), np.abs(yn)), (yp - y0, y0 - yn)
    return credible_central(t, SIZES, fd, ym, forward_mask=forward_mask,
                            sides=sd if forward_mask else None)["dev"]


def test_a_kink_every_size_crosses_is_read_off_the_forward_alone():
    # unmasked, the kink words read half the slope jump at every size: the correct tangent is far from 1
    assert all(not _passes(_kink_pair(0.0, s, False)) for s in range(SEEDS))
    failed = [s for s in range(SEEDS) if not _passes(_kink_pair(0.0, s, True))]
    assert failed == [], f"a correct tangent failed along directions {failed} with the forward's masks"


def _smooth_pair(error, seed):
    """exp(5x) and 200 + sin(20x): smooth, with a 4th difference at the coarse sizes far above rounding."""
    got = []
    for fw, dv in ((lambda a: np.exp(5 * a), lambda a: 5 * np.exp(5 * a)),
                   (lambda a: 200 + np.sin(20 * a), lambda a: 20 * np.cos(20 * a))):
        x = np.random.default_rng(1).uniform(0.5, 1.0, 256)
        v = np.random.default_rng(seed).standard_normal(256)
        t = dv(x) * v * (1 + error)
        y0 = fw(x)
        fd, ym, sd = {}, {}, {}
        for h in SIZES:
            yp, yn = fw(x + h * v), fw(x - h * v)
            fd[h], ym[h], sd[h] = (yp - yn) / (2 * h), np.maximum(np.abs(yp), np.abs(yn)), (yp - y0, y0 - yn)
        got.append(credible_central(t, SIZES, fd, ym, forward_mask=True, sides=sd))
    return got


def test_the_kink_mask_leaves_a_smooth_forwards_coarse_sizes_whole():
    # the coarse sizes' own truncation is not a kink: no size loses most of its words, so a correct tangent reads
    # what it read without the masks and a wrong one still fails
    for s in range(8):
        for ok, bad in zip(_smooth_pair(0.0, s), _smooth_pair(1e-5, s)):
            assert _passes(ok["dev"]) and not ok["unchecked_on_switches"]
            assert not _passes(bad["dev"])


def test_a_pair_the_masks_take_every_word_of_is_unchecked_not_silently_clean():
    # every word on the kink: the forward alone masks them all at every size
    x = np.zeros(8)
    v = np.random.default_rng(0).standard_normal(8)
    fw = lambda a: 3.0 / (1 + np.maximum(a, 0.0))                      # noqa: E731
    fd, ym, sd = {}, {}, {}
    for h in SIZES:
        yp, yn = fw(x + h * v), fw(x - h * v)
        fd[h], ym[h], sd[h] = (yp - yn) / (2 * h), np.maximum(np.abs(yp), np.abs(yn)), (yp - fw(x), fw(x) - yn)
    got = credible_central(-3.0 * v, SIZES, fd, ym, forward_mask=True, sides=sd)
    assert got["dev"] is None and got["unchecked_on_switches"]


@pytest.mark.parametrize("error", [1e-5, -1e-5, 5e-6])
def test_the_forward_masks_do_not_pass_a_wrong_tangent(error):
    passed = [s for s in range(SEEDS) if _passes(_kink_pair(error, s, True))]
    assert passed == [], f"a tangent wrong by {error:g} passed along directions {passed}"


@pytest.mark.parametrize("path", [
    "woof/ad/gfs_v17/handover.py", "tools/ad/gfsv17_drag_photochem/check_drag_pool.py",
    "tools/ad/gfs_v17_radiation/prove.py", "tools/ad/gfsv17/surface_gates.py",
    "tools/ad_gfs_v17/check_radiation_step.py", "tools/ad_gfs_v17/check_radiation_chain.py",
    "tools/ad_tempo_gfs/gate.py", "tools/ad_tempo_gfs/phase2_gate.py", "tools/ad_tempo_gfs/radii_gate.py",
    "components/hex/tools/ad/gfs_v17_phase2_check.py", "components/hex/tools/ad/gfs_v17_phase2_switch_check.py"])
def test_every_gate_reads_its_pairs_through_the_shared_rule(path):
    src = (ROOT / path).read_text()
    ast.parse(src)
    assert "credible_central" in src or "credible_functional" in src
    # no gate keeps its own "closest to 1" selection
    assert "abs(r_off - 1) <" not in src and "abs(ratio - 1.0) < abs(best" not in src
    assert "dev < best[" not in src and "np.argmin(errs)" not in src


def test_a_scalar_functional_reads_the_finer_sizes_too():
    """The report tools that check one functional J (TEMPO, radii, hex phase two) read it through
    credible_functional: a 1e-5 error that the truncation cancels at h = 1e-3 alone still reads ~1e-5."""
    sizes = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]

    def J(ratios, floor=1e-14, **kw):
        jp = [5.0 + h * r for h, r in zip(sizes, ratios)]
        jm = [5.0 - h * r for h, r in zip(sizes, ratios)]
        return credible_functional(jp, jm, sizes, floor, **kw)
    assert J([1 + 1e-3, 1 + 5e-7, 1 - 1e-5 + 1e-7, 1 - 1e-5, 1 - 1e-5])["dev"] > 5e-6
    assert J([1 + 1e-4, 1 + 1e-6, 1 + 1e-8, 1 + 1e-10, 1 + 2e-10])["dev"] < 1e-9
    # a binary32 forward (floor ~1e-5): the binary64 rule resolves no size, the door's bar (1e-2) does
    assert J([1 + 1e-4, 1 + 1e-6, 1 + 1e-6, 1 + 1e-6, 1 + 1e-6], floor=1e-5)["dev"] is None
    assert J([1 + 1e-4, 1 + 1e-6, 1 + 1e-6, 1 + 1e-6, 1 + 1e-6], floor=1e-5, resolved_below=1e-2)["dev"] is not None
    # a size whose steps cross a switch (a jump in J) reads nothing, so it cannot contradict a right coarser size
    jumped = [1 + 1e-4, 1 + 1e-6, 1 + 1e-8, 1 + 3e-2, 1 - 2e-2]
    assert J(jumped)["dev"] > 1e-3
    assert J(jumped, on_switch={1e-5: 2, 1e-6: 1})["dev"] < 1e-6
    # nothing finite to read: None, not a failure
    assert J([float("nan")] * 5)["dev"] is None
