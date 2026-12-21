"""The WRF route's core at 1,024 levels: ladders and prices (no device).

The words are graded on a device in tests/test_core_1024_levels_gpu.py.
"""
from __future__ import annotations

import pytest


def test_the_ieva_ladder_keeps_its_shallow_tiers_and_reaches_1024():
    from woof.core.ieva_constants import level_tier
    assert [level_tier(n) for n in (1, 64, 65, 128, 129, 256)] == [65, 65, 129, 129, 257, 257]
    assert [level_tier(n) for n in (257, 512, 513, 1024)] == [513, 513, 1025, 1025]
    with pytest.raises(ValueError, match="1024 half levels"):
        level_tier(1025)


def test_the_ieva_price_follows_the_tier():
    from woof.core.preflight import IEVA_TIER_FRAME
    assert [IEVA_TIER_FRAME.frame_bytes(t) for t in (65, 257, 1025)] == [1040, 4112, 16400]


def test_the_partial_nest_solve_takes_the_acoustic_ladder(monkeypatch):
    """At 128 levels or fewer no define is injected; deeper, only the tier."""
    from woof.core import kernels, partial_nest_dyn as pn
    seen = []
    monkeypatch.setattr(pn, "get_kernel", lambda *a: seen.append(("plain", a)))
    monkeypatch.setattr(kernels, "get_kernel_int_defines", lambda *a: seen.append(("tier", a)))
    for nz in (40, 128, 129, 1024):
        pn._w_phi_top_kernel("advance_w_phi_top", nz)
    base = ("nest_top", "advance_w_phi_top")
    assert seen == [("plain", base), ("plain", base),
                    ("tier", base + ((("WPHI_MAX_LEV", 193),),)),
                    ("tier", base + ((("WPHI_MAX_LEV", 1025),),))]


def test_the_paired_rrtmgp_solvers_are_priced_above_256_levels():
    from woof.core import preflight as pf

    price = pf.rrtmgp_rte_frame_bytes
    # At 256 levels or fewer the price is what it was.
    assert price(256, 100.0) == 7216 and price(49, 100.0) == 3600
    # Depot bytes of the paired solvers (see RRTMGP_RTE_SW_PAIR_BYTES_PER_LAYER).
    assert 53328 <= price(1024, 100.0) <= 53328 + 64
    assert 17428 <= price(1024, 100.0, shortwave=False) <= 17428 + 64


def test_a_deep_parent_prices_the_interpolation_at_its_tier():
    from woof.core.preflight import vert_interp_frame_bytes as price

    assert [price(n) for n in (40, 137, 255)] == [768] * 3
    assert price(256) == price(511) == 768 + 8 * 448
    assert price(512) == price(1024) == 768 + 8 * 961
    assert price(2000) == 768
