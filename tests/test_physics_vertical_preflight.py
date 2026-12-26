"""Preparation-time vertical bounds for resolved physics components.

The expected values are the independently audited first-call kernel/adapter
bounds.  Tests deliberately do not import the constants under test.
"""

from __future__ import annotations

import pytest

from woof.physics_compat import (
    PhysicsVerticalPreflightError,
    validate_resolved_physics_vertical_levels,
)


def _selection(nz: int, **overrides):
    selected = {
        "nz": nz,
        "cu_physics": 0,
        "sf_surface_physics": 0,
        "mp_physics": 0,
        "bl_pbl_physics": 0,
        "ra_lw_physics": 0,
        "ra_sw_physics": 0,
        "sf_sfclay_physics": 0,
        "ra_rrtmg_variant": "rte-rrtmgp",
    }
    selected.update(overrides)
    return selected


@pytest.mark.parametrize(
    ("label", "selector", "inside", "outside"),
    (
        ("MYNN PBL", {"bl_pbl_physics": 5}, 5, 4),
        # The PBL column kernels hold one whole column in per-thread local
        # memory at a compiled KMAX, and their implicit vertical solves need
        # a minimum number of interior rows.  Both ends are first-call
        # rejections inside the launcher, so both belong in the preflight.
        ("YSU PBL", {"bl_pbl_physics": 1}, 4, 3),
        # MYJ's column lives in a runtime workspace (2026-10-12), so its
        # ceiling is the 256-level refusal guard, not a frame budget.
        ("MYJ PBL", {"bl_pbl_physics": 2}, 256, 257),
        ("MYJ PBL", {"bl_pbl_physics": 2}, 4, 3),
        ("Shin-Hong PBL", {"bl_pbl_physics": 11}, 256, 257),
        ("Shin-Hong PBL", {"bl_pbl_physics": 11}, 4, 3),
        ("SASE PBL", {"bl_pbl_physics": 900}, 256, 257),
        ("SASE PBL", {"bl_pbl_physics": 900}, 2, 1),
        ("Kain-Fritsch cumulus", {"cu_physics": 1}, 8, 7),
        # GF's floor is the inversion-layer search window (kend clamps to
        # ktf-8, the stencil then reaches ktf-1); no upper bound -- the
        # kernel recompiles its level bound through the int-define tier.
        ("Grell-Freitas cumulus", {"cu_physics": 3}, 12, 11),
        ("Kessler microphysics", {"mp_physics": 1}, 256, 257),
        ("WSM6 microphysics", {"mp_physics": 6}, 2, 1),
        ("WSM6 microphysics", {"mp_physics": 6}, 1024, 1025),
        ("Thompson microphysics", {"mp_physics": 8}, 2, 1),
        # 1024 since 3.0.18: the fallout compiles deeper capacities
        # (woof.core.thompson_deep, refusal audit row 26).
        ("Thompson microphysics", {"mp_physics": 8}, 1024, 1025),
        ("Morrison microphysics", {"mp_physics": 10}, 2, 1),
        ("Morrison microphysics", {"mp_physics": 10}, 256, 257),
        ("NSSL-2 microphysics", {"mp_physics": 18}, 3, 2),
        ("NSSL-2 microphysics", {"mp_physics": 18}, 256, 257),
        # The four rows the if/elif dispatch never had (audit R-020): each
        # scheme enforced its bound at the first call and nowhere earlier.
        ("Milbrandt-Yau microphysics", {"mp_physics": 9}, 3, 2),
        ("Milbrandt-Yau microphysics", {"mp_physics": 9}, 256, 257),
        ("WDM6 microphysics", {"mp_physics": 16}, 2, 1),
        ("WDM6 microphysics", {"mp_physics": 16}, 1024, 1025),
        ("P3 microphysics", {"mp_physics": 50}, 1, 0),
        ("New Tiedtke cumulus", {"cu_physics": 16}, 4, 3),
        # Orographic drag is a run setting, not a registry component; its
        # per-thread stress profile is sized by TD_KMAX = 256.
        ("Terrain drag gwd_opt=1", {"gwd_opt": 1}, 256, 257),
        ("Terrain drag gwd_opt=3", {"gwd_opt": 3}, 256, 257),
    ),
)
def test_component_owned_model_level_bound_inside_and_outside(
        label, selector, inside, outside):
    receipt = validate_resolved_physics_vertical_levels(
        _selection(inside, **selector))
    assert any(check["component"] == label for check in receipt["checks"])

    with pytest.raises(PhysicsVerticalPreflightError, match=label):
        validate_resolved_physics_vertical_levels(
            _selection(outside, **selector))


def test_rte_rrtmgp_model_level_bound_inside_and_outside():
    """RTE+RRTMGP bounds MODEL levels at 1,024; the cap rides on top.

    The old bound was 128 radiation layers including the cap (the
    Planck-source kernel's fixed ``pfrac[128]``), so 104 levels under a
    100 hPa top (+25 cap layers) used to be refused.  No RRTMGP kernel holds
    a fixed per-layer array now, so a column of 1,024 model levels plus any
    cap is admitted and 1,025 levels are refused by number.
    """
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
    }
    receipt = validate_resolved_physics_vertical_levels(
        _selection(104, **selector), p_top=10000.0)
    longwave = next(
        check for check in receipt["checks"]
        if check["component"] == "RTE+RRTMGP longwave")
    assert longwave["above_model_layers"] == 25
    assert longwave["total_layers"] == 129

    receipt = validate_resolved_physics_vertical_levels(
        _selection(1024, **selector), p_top=10000.0)
    totals = {
        check["component"]: (check["total_layers"], check["maximum"])
        for check in receipt["checks"]
        if check["component"].startswith("RTE+RRTMGP")
    }
    assert totals == {
        "RTE+RRTMGP longwave": (1049, 1049),
        "RTE+RRTMGP shortwave": (1025, 1025),
    }
    # The 1 hPa top: nint(100/400) = 0 LW cap layers, but upstream 1.2.0's
    # longwave takes at least SW's one closing layer (woof.core.rrtmgp), so
    # both carry one.
    receipt = validate_resolved_physics_vertical_levels(
        _selection(1024, **selector), p_top=100.0)
    totals = {
        check["component"]: check["total_layers"]
        for check in receipt["checks"]
        if check["component"].startswith("RTE+RRTMGP")
    }
    assert totals == {"RTE+RRTMGP longwave": 1025,
                      "RTE+RRTMGP shortwave": 1025}

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels(
            _selection(1025, **selector), p_top=10000.0)
    message = str(caught.value)
    assert ("RTE+RRTMGP longwave requires model levels nz <= 1024 "
            "(plus 25 cap layers above the model top), got 1025+25=1050"
            ) in message
    assert "RTE+RRTMGP shortwave requires model levels nz <= 1024" in message


def test_the_rrtmgp_receipt_bound_is_the_solvers_index_bound():
    """The receipt's number is the solver's 32-bit index bound, not a copy.

    It binds the contract constant to ``RRTMGP_INDEX_LIMIT``, the default
    column chunk and the longwave g-point count through the solver's own
    ``check_index_extent``: the largest depth it admits at that chunk is
    the constant, and one more layer is refused.  A change to any of the
    three moves the solver's bound and fails here until the receipt does.
    """
    from woof.config import DEFAULT_COLUMN_CHUNK
    from woof.core import rrtmgp
    from woof.physics_vertical_contract import (
        ACOUSTIC_VERTICAL_LEVEL_BOUNDS,
        RRTMGP_DEFAULT_CHUNK_INDEX_BOUND_LAYERS,
        rrtmgp_above_model_layer_counts,
    )

    # The solver sizes the cube at the larger of the active spectra's
    # g-point counts; longwave's is the larger, so it sets the bound.
    ngpt = rrtmgp.gas_table_shape("lw").ngpt
    assert ngpt >= rrtmgp.gas_table_shape("sw").ngpt
    bound = RRTMGP_DEFAULT_CHUNK_INDEX_BOUND_LAYERS
    assert bound == (rrtmgp.RRTMGP_INDEX_LIMIT - 1) // (
        DEFAULT_COLUMN_CHUNK * ngpt) - 1
    rrtmgp.check_index_extent(DEFAULT_COLUMN_CHUNK, bound, ngpt)
    with pytest.raises(ValueError, match="32-bit indices"):
        rrtmgp.check_index_extent(DEFAULT_COLUMN_CHUNK, bound + 1, ngpt)
    # Why the preflight records it and does not refuse by it: the deepest
    # column the acoustic core admits, under the deepest cap any top below
    # 1000 hPa builds, stays under it at the default chunk.
    deepest_cap, _ = rrtmgp_above_model_layer_counts(99_999.0)
    assert ACOUSTIC_VERTICAL_LEVEL_BOUNDS[1] + deepest_cap < bound


def test_legacy_rrtmg_engine_bounds_inside_and_outside():
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "ra_rrtmg_variant": "rrtmg_legacy",
    }
    receipt = validate_resolved_physics_vertical_levels(
        _selection(63, **selector), p_top=26000.0)
    totals = {
        check["component"]: check["total_layers"]
        for check in receipt["checks"]
        if check["component"].startswith("legacy RRTMG")
    }
    assert totals == {
        "legacy RRTMG longwave": 128,
        "legacy RRTMG shortwave": 64,
    }

    # The old flat 128-layer LW bound is gone: 64 + 65 = 129 builds.
    receipt = validate_resolved_physics_vertical_levels(
        _selection(64, **selector), p_top=26000.0)
    longwave = next(check for check in receipt["checks"]
                    if check["component"] == "legacy RRTMG longwave")
    assert longwave["total_layers"] == 129
    assert longwave["maximum"] == 1024 + 65
    # SW storage scales with the layer count and has no fixed ceiling.
    receipt = validate_resolved_physics_vertical_levels(
        _selection(79, **selector), p_top=5000.0)
    sw = next(check for check in receipt['checks'] if check['component'] == 'legacy RRTMG shortwave')
    assert sw['total_layers'] == 80 and sw['maximum'] is None


@pytest.mark.parametrize(
    ("p_top", "cap"),
    # nint(p_top / 400 Pa), WRF's 4 hPa buffer layers above the model top
    # (50 hPa builds 12.5 -> 13, half away from zero), with the one clear
    # layer the runtime keeps where that rounds to none (1 hPa;
    # rrtmg_legacy_prep.compute_lw_nlayers).
    ((100.0, 1), (5000.0, 13), (26000.0, 65)))
def test_legacy_rrtmg_longwave_is_bounded_by_model_depth_1024(p_top, cap):
    """Legacy LW refuses only past the dycore's nz <= 1024, at any p_top;
    the radiation column then carries WRF's cap layers on top of it."""
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "ra_rrtmg_variant": "rrtmg_legacy",
    }
    receipt = validate_resolved_physics_vertical_levels(
        _selection(1024, **selector), p_top=p_top)
    longwave = next(check for check in receipt["checks"]
                    if check["component"] == "legacy RRTMG longwave")
    assert longwave["model_levels"] == 1024
    assert longwave["above_model_layers"] == cap
    assert longwave["total_layers"] == 1024 + cap
    assert longwave["maximum"] == 1024 + cap

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels(
            _selection(1025, **selector), p_top=p_top)
    message = str(caught.value)
    assert "legacy RRTMG longwave" in message
    assert f"(nz <= 1024), got 1025+{cap}={1025 + cap}" in message
    assert "legacy RRTMG shortwave" not in message


def test_legacy_longwave_layer_tier_ladder():
    from woof.physics_vertical_contract import legacy_longwave_layer_tier
    expected = {1: 128, 74: 128, 128: 128, 129: 192, 192: 192, 193: 256,
                256: 256, 257: 384, 385: 512, 513: 768, 769: 1280, 1280: 1280}
    assert {n: legacy_longwave_layer_tier(n) for n in expected} == expected
    with pytest.raises(ValueError, match="1280 layers, got 1281"):
        legacy_longwave_layer_tier(1281)


def test_every_legacy_longwave_column_the_solver_admits_has_a_tier():
    # Up to 1.2.12 the longwave march was compiled for 128 layers, 115 model
    # levels at the usual top.
    from woof.physics_vertical_contract import legacy_longwave_layer_tier
    selector = {
        "mp_physics": 8,
        "ra_lw_physics": 4,
        "ra_sw_physics": 4,
        "ra_rrtmg_variant": "rrtmg_legacy",
    }
    for levels, top in ((64, 26000.0), (116, 5000.0), (1024, 5000.0), (1024, 99_000.0)):
        receipt = validate_resolved_physics_vertical_levels(
            _selection(levels, **selector), p_top=top)
        lw = next(check for check in receipt["checks"] if check["component"] == "legacy RRTMG longwave")
        assert lw["total_layers"] <= lw["maximum"]
        assert lw["total_layers"] <= legacy_longwave_layer_tier(lw["total_layers"]) <= 1280


@pytest.mark.parametrize("selector", (
    {"bl_pbl_physics": 1}, {"cu_physics": 1}, {"mp_physics": 6}))
def test_deep_columns_start_for_ysu_kf_and_wsm6(selector):
    """Refusal audit, 3 Dec 2026: the 128/128/80 ceilings named no breakage."""
    receipt = validate_resolved_physics_vertical_levels(_selection(200, **selector))
    assert receipt["checks"]


def test_preflight_aggregates_more_than_one_resolved_component_failure():
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels(_selection(
            4,
            bl_pbl_physics=5,
            cu_physics=1,
            mp_physics=18,
        ))
    message = str(caught.value)
    assert "MYNN PBL requires nz >= 5" in message
    assert "Kain-Fritsch cumulus requires nz >= 8" in message
    assert "NSSL-2 microphysics" not in message


@pytest.mark.parametrize("p_top", (0.0, 139.2, 10000.0, 26000.0))
def test_lightweight_layer_count_contract_matches_both_runtime_adapters(
        p_top):
    from woof.core.rrtmg_legacy import (
        legacy_radiation_layer_counts as runtime_legacy_counts,
    )
    from woof.core.rrtmgp import (
        rrtmgp_above_model_layer_counts as runtime_rrtmgp_counts,
    )
    from woof.physics_vertical_contract import (
        legacy_radiation_layer_counts,
        rrtmgp_above_model_layer_counts,
    )

    assert rrtmgp_above_model_layer_counts(p_top) == (
        runtime_rrtmgp_counts(p_top))
    assert legacy_radiation_layer_counts(49, p_top) == (
        runtime_legacy_counts(49, p_top))


@pytest.mark.parametrize('count',[0,-1,True,1.5,2**31])
def test_legacy_sw_layer_index_validation(count):
    from woof.core.rrtmg_sw import _radiation_layer_count
    with pytest.raises(ValueError,match='layer count'):
        _radiation_layer_count(count)


@pytest.mark.parametrize(("p_top", "longwave_cap"),
                         ((270.0, 1), (450.0, 1), (1000.0, 3), (4000.0, 10)))
@pytest.mark.parametrize("half", ("root", "nest"))
def test_the_les_tree_suite_admits_256_levels_under_a_deep_top(
        half, p_top, longwave_cap):
    """Both halves of the LES-nest tree suite at the balloon column.

    256 mass levels under a 2.7-40 hPa top: every component the suite runs
    (Thompson, MYNN or the PBL-off TKE closure, the MYNN surface layer,
    Noah-MP, RTE+RRTMGP on both streams) admits the depth, and the
    radiation column carries WRF's nint(p_top / 400 Pa) longwave cap layers
    and one shortwave layer on top of it.  1,025 is refused by number.
    """
    from woof.physics_compat import (LES_NEST_TREE_PROFILE_ID,
                                     TREE_PHYSICS_PROFILES,
                                     single_domain_runtime_switches)

    tree = TREE_PHYSICS_PROFILES[LES_NEST_TREE_PROFILE_ID]
    switches = single_domain_runtime_switches(getattr(tree, half))
    receipt = validate_resolved_physics_vertical_levels(
        {**switches, "nz": 256}, p_top=p_top)
    totals = {
        check["component"]: check["total_layers"]
        for check in receipt["checks"]
        if check["component"].startswith("RTE+RRTMGP")
    }
    assert totals == {"RTE+RRTMGP longwave": 256 + longwave_cap,
                      "RTE+RRTMGP shortwave": 257}
    assert any(check["component"] == "Thompson microphysics"
               for check in receipt["checks"])

    with pytest.raises(PhysicsVerticalPreflightError,
                       match="RTE\\+RRTMGP longwave requires model levels"):
        validate_resolved_physics_vertical_levels(
            {**switches, "nz": 1025}, p_top=p_top)
