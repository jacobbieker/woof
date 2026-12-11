"""Radiances with an ensemble: 4DEnVar and the FGAT hybrid (woof.da.var.envar4d, plan 4D.6.R-a).

WRFDA 4.8.1's ``da_transform_vtoy`` (non-``var4d`` branch, 166-221) sets
``iv%instid%info%n1:n2`` per ``nobwin`` under ``use_4denvar``, so each
radiance pixel's ``H'`` (its slot's K-matrix) reads that slot's increment
(static plus that slot's ensemble part); without ``use_4denvar`` (the FGAT
hybrid) every slot's pixels read the one increment.  ``da_varbc_tl`` runs
once after the slot loop (231) and VarBC's block follows the alpha control
variables (``size_jb + size_je``).

Synthetic: test_var_4denvar's three slots and ensembles plus a radiance
term with batches in slots 1 and 3 (two sensors, VarBC on).

- the slot loop with radiances and VarBC's block is its own transpose (to 1e-13)
  and ``da_check_gradient``'s Taylor ratio is 1 to 1e-6;
- the radiance rows are ``tl_slots`` of each slot's increment (``slot_xa``) word
  for word, and only the slot whose ensemble changes moves its pixels;
- the conventional rows are the radiance-free cost's, word for word;
- the FGAT hybrid with radiances puts VarBC's block after the alpha control
  variables and is its own transpose;
- on CUDA the oracle tier's slot loop with radiances is the reference's words.

The WRFDA 4.8.1 gate is tests/test_var_fgat_radiance_wrfda.py's ensemble lanes.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from conftest import requires_gpu

from woof.da.var import envar4d as e4
from woof.da.var import hybrid as hy
from woof.da.var import radiance as rad
from woof.da.var import varbc as vbc
from woof.da.var.cost import check_gradient
from woof.da.var.minimise import minimise_cg

from test_var_4denvar import _ensembles, _slots
from test_var_hybrid import NX, NY, NZ, _serial, _setup
from test_var_radiance import _batch
from test_var_varbc import _extras


def _radiance(seed=11, with_varbc=True):
    rng = np.random.default_rng(seed)
    b1 = _extras(_batch(rng, NX, NY, NZ, n=30, nchan=3), rng, NZ)
    b2 = _extras(_batch(rng, NX, NY, NZ, n=20, nchan=3), rng, NZ)
    b3 = _extras(_batch(rng, NX, NY, NZ, n=15, nchan=2, sensor="ahi_himawari9"), rng, NZ)
    b2.slot, b3.slot = 2, 2
    batches = [b1, b2, b3]
    term = rad.RadianceTerm(batches, (NX, NY, NZ))
    if with_varbc:
        vb = vbc.VarBC({"abi_g16": vbc.template("abi_g16", range(7, 17)),
                        "ahi_himawari9": vbc.template("ahi_himawari9", range(7, 17))})
        for b, bc in zip(batches, vb.bias_all(batches)):
            b.inv = b.inv - bc
        term = rad.RadianceTerm(batches, (NX, NY, NZ))
        vb.attach(term)
    return term


def _cost(with_varbc=True, seeds=(21, 22, 23), tier="reference", radiance=True):
    b, xb, _, cfg, _ = _setup(2.0, 2)
    cfg = dataclasses.replace(cfg, use_4denvar=True)
    eps = _ensembles(b, xb, seeds)
    terms = _slots(b, xb)
    rterm = _radiance(with_varbc=with_varbc) if radiance else None
    cost = e4.envar_cost(b, xb, e4.SlotObsTerm(terms, radiance=rterm), eps, cfg, tier=tier)
    return cost, rterm


@pytest.mark.parametrize("with_varbc", [False, True])
def test_slot_loop_with_radiances_is_its_own_transpose(with_varbc):
    cost, rterm = _cost(with_varbc)
    assert cost.cv_size == cost.cv_u + (rterm.control_size if with_varbc else 0)
    assert cost.term.size == cost.term.nconv + rterm.m
    rng = np.random.default_rng(4)
    v = rng.standard_normal(cost.cv_size)
    y = rng.standard_normal(cost.term.size)
    lhs = _serial(cost.vtoy(v)[0], y)
    rhs = _serial(v, cost.vtoy_adj([y]))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)


def test_gradient_with_radiances_and_varbc():
    cost, _ = _cost()
    v = np.random.default_rng(7).uniform(size=cost.cv_size) - 0.5
    j = cost.calculate_j(v, None, iter_=1)
    assert j.jp > 0.0 and j.total == pytest.approx(j.jb + j.jo + j.je + j.jp, rel=1e-15)
    out = check_gradient(cost, 0.1 * v, pdx=1e-16)
    assert abs(out["best"] - 1.0) <= 1e-6, out


def test_each_pixel_reads_its_own_slots_increment():
    cost, rterm = _cost()
    base, _ = _cost(radiance=False)
    rng = np.random.default_rng(2)
    v = rng.standard_normal(cost.cv_size)
    (y,) = cost.vtoy(v)
    nc = cost.term.nconv
    # the conventional rows do not see the radiances
    assert np.array_equal(y[:nc], base.vtoy(v[:cost.cv_u])[0])
    xs = [cost.slot_xa(v[:cost.cv_u], n) for n in range(3)]
    assert np.array_equal(y[nc:], rterm.tl_slots(xs, v[cost.cv_u:]))
    # slot 2 (0-based 1) has no pixels: changing its ensemble moves no radiance row
    other, _ = _cost(seeds=(21, 99, 23))
    assert np.array_equal(other.vtoy(v)[0][nc:], y[nc:])
    # slot 3's does move slot 3's pixels, and only those
    third, _ = _cost(seeds=(21, 22, 98))
    moved = third.vtoy(v)[0][nc:] != y[nc:]
    k = rterm.offsets[1]
    assert not moved[:k].any() and moved[k:].any()
    # radiance Jo groups follow the conventional ones, offset past them
    groups = cost.term.jo_split()
    assert groups[-1][0] == "radiance" and min(int(i.min()) for _, i in groups[-1][1]) == nc


def test_fgat_hybrid_with_radiances_puts_varbc_after_alpha():
    """The FGAT hybrid (one ensemble, every slot's pixels on the one increment): VarBC's
    block follows ``cv_size_jb + cv_size_je`` and the cost is its own transpose."""
    b, xb, ep, cfg, sobs = _setup(2.0, 2)
    rterm = _radiance()
    cost = hy.hybrid_cost(b, xb, [sobs, rterm], ep, cfg)
    assert cost.cv_u == cost.u.cv_size > cost.cv_size_jb and cost.cv_size == cost.cv_u + rterm.control_size
    rng = np.random.default_rng(6)
    v = rng.standard_normal(cost.cv_size)
    ys = [rng.standard_normal(np.size(t.d)) for t in cost.terms]
    lhs = sum(_serial(a, b_) for a, b_ in zip(cost.vtoy(v), ys))
    rhs = _serial(v, cost.vtoy_adj(ys))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)
    # FGAT: every slot's pixels read the one increment
    xa = cost.u.apply(v[:cost.cv_u])["xa"]
    assert np.array_equal(cost.vtoy(v)[1], rterm.tl(dict(xa, varbc=v[cost.cv_u:])))
    out = check_gradient(cost, 0.05 * rng.uniform(size=cost.cv_size) - 0.025, pdx=1e-16)
    assert abs(out["best"] - 1.0) <= 1e-6, out


def test_built_slot_term_refuses_a_second_radiance_term():
    b, xb, _, cfg, _ = _setup(2.0, 2)
    cfg = dataclasses.replace(cfg, use_4denvar=True)
    with pytest.raises(ValueError, match="radiances go in with FGAT's innovations"):
        e4.envar_cost(b, xb, e4.SlotObsTerm(_slots(b, xb)), _ensembles(b, xb), cfg, radiance=_radiance())
    rterm = _radiance()
    rterm.batches[0].slot = 3
    with pytest.raises(ValueError, match="slot outside"):
        e4.SlotObsTerm(_slots(b, xb), radiance=rterm)


@requires_gpu
def test_oracle_tier_with_radiances_is_the_reference_word_for_word():
    rc, _ = _cost()
    dc, _ = _cost(tier="oracle")
    rng = np.random.default_rng(7)
    v = rng.standard_normal(rc.cv_size)
    g = rng.standard_normal(rc.term.size)
    assert np.array_equal(dc.vtoy(dc.asarray(v))[0], rc.vtoy(v)[0])
    assert np.array_equal(np.asarray(dc.vtoy_adj([g]).get()), rc.vtoy_adj([g]))
    a, f = minimise_cg(rc, ntmax=5, eps=1e-12), minimise_cg(dc, ntmax=5, eps=1e-12)
    assert list(a.j) == list(f.j) and np.array_equal(np.asarray(f.xhat.get()), a.xhat)
