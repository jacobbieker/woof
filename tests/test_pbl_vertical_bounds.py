"""The PBL column kernels' vertical bounds, and where a user meets them.

Two surfaces, one pair of numbers each.  ``woof check`` must refuse an
impossible vertical grid BEFORE a user pays for fetch and preparation, and
the launcher must refuse it by name if anything ever reaches it anyway.  The
defect these pin: a 130-level YSU configuration passed ``woof check`` and
both preparation stages, then died mid-run on a bare
``ValueError: nz=130 exceeds YSU_KMAX=128``.  YSU, Shin-Hong, Kain-Fritsch
and terrain drag now sit at the dycore's 256-level ceiling, so the
over-the-ceiling cases here are 257 levels.

No device is opened here.  Every launcher rejects the level count before it
touches an array, so a host array of the right shape reaches the refusal.
"""

from __future__ import annotations

import numpy as np
import pytest

from woof.physics_vertical_contract import (
    ACOUSTIC_VERTICAL_LEVEL_BOUNDS,
    KF_VERTICAL_LEVEL_BOUNDS,
    MYJ_VERTICAL_LEVEL_BOUNDS,
    PhysicsVerticalPreflightError,
    SASE_VERTICAL_LEVEL_BOUNDS,
    SHINHONG_VERTICAL_LEVEL_BOUNDS,
    TERRAIN_DRAG_VERTICAL_LEVEL_BOUNDS,
    YSU_VERTICAL_LEVEL_BOUNDS,
)


def test_the_contract_bounds_are_the_launchers_own_bounds():
    """The standalone contract restates each launcher's number; pin them.

    ``woof/physics_vertical_contract.py`` deliberately imports no forecast
    executor, so it cannot read these off the runtime modules.  This is what
    stops the restatement drifting from the kernel that owns it.
    """
    from woof.core import myjpbl, sase_limits, shinhong, ysu

    assert YSU_VERTICAL_LEVEL_BOUNDS == ysu.VERTICAL_LEVEL_BOUNDS
    assert SHINHONG_VERTICAL_LEVEL_BOUNDS == shinhong.VERTICAL_LEVEL_BOUNDS
    assert MYJ_VERTICAL_LEVEL_BOUNDS == (myjpbl.MYJ_MIN_COLUMN_LEVELS,
                                         myjpbl.MYJ_MAX_COLUMN_LEVELS)
    assert SASE_VERTICAL_LEVEL_BOUNDS[1] == sase_limits.MAX_COLUMN_LEVELS


def test_the_guard_only_ceilings_are_the_launchers_own_bounds():
    """YSU, KF and MSKF have no fixed level ceiling (upstream 1.2.4: a deeper
    column compiles its own guard); Shin-Hong and terrain drag go to the
    dycore's 1,024 levels."""
    from woof.core import kf, terrain_drag
    from woof.core import ysu

    assert KF_VERTICAL_LEVEL_BOUNDS == kf.VERTICAL_LEVEL_BOUNDS == (8, None)
    assert TERRAIN_DRAG_VERTICAL_LEVEL_BOUNDS == terrain_drag.VERTICAL_LEVEL_BOUNDS
    assert YSU_VERTICAL_LEVEL_BOUNDS == ysu.VERTICAL_LEVEL_BOUNDS == (4, None)
    dycore_ceiling = ACOUSTIC_VERTICAL_LEVEL_BOUNDS[1]
    for bounds in (SHINHONG_VERTICAL_LEVEL_BOUNDS,
                   TERRAIN_DRAG_VERTICAL_LEVEL_BOUNDS):
        assert bounds[1] == dycore_ceiling == 1024


def test_the_ensemble_batch_ysu_plan_follows_the_contract():
    """The batch planner once carried its own literal 128."""
    from woof.ensemble.batch_physics import ysu_output_plan

    low, high = YSU_VERTICAL_LEVEL_BOUNDS
    assert high is None
    ysu_output_plan(nz=300, ny=2, nx=2, members=2)
    with pytest.raises(ValueError, match=f"{low}"):
        ysu_output_plan(nz=low - 1, ny=2, nx=2, members=2)


@pytest.mark.parametrize("define, module_name, bounds", (
    # 1.1.0 retired ysu.cu: the default arithmetic compiles ysu_default.cu
    # and the wrf_480 generation ysu_480.cu; both carry the ceiling.
    ("YSU_KMAX", "ysu_default", YSU_VERTICAL_LEVEL_BOUNDS),
    ("YSU_KMAX", "ysu_480", YSU_VERTICAL_LEVEL_BOUNDS),
    ("SHINHONG_KMAX", "shinhong", SHINHONG_VERTICAL_LEVEL_BOUNDS),
    ("MYJ_KMAX", "myjpbl", MYJ_VERTICAL_LEVEL_BOUNDS),
    ("KF_KMAX", "kf", KF_VERTICAL_LEVEL_BOUNDS),
    ("TD_KMAX", "terrain_drag", TERRAIN_DRAG_VERTICAL_LEVEL_BOUNDS),
))
def test_the_declared_ceiling_is_the_compiled_kernel_ceiling(
        define, module_name, bounds):
    """The ceiling is a compile-time array extent, so read it from the .cu."""
    from pathlib import Path

    import woof.core.kernels as kernels

    if module_name == "ysu":
        # ysu.cu was removed (ff92f3006a); the default generation's module
        # is the one a plain YSU run compiles.
        from woof.ysu_generations import (
            YSU_DEFAULT_GENERATION, ysu_kernel_selection)
        module_name = ysu_kernel_selection(
            YSU_DEFAULT_GENERATION, strict=False)[0]
    source = (Path(kernels.__file__).with_name(f"{module_name}.cu")
              .read_text(encoding="utf-8"))
    line = next(ln for ln in source.splitlines()
                if ln.startswith(f"#define {define} "))
    if bounds[1] is None:
        # No ceiling: the file's value is the shipped guard a deeper column
        # replaces (woof.core.ysu.ysu_level_defines).
        from woof.core import ysu
        assert int(line.split()[-1]) == ysu._KMAX
        return
    # The file ships its guard at 256; a deeper column compiles the unit with
    # the contract's ceiling in its place.
    assert int(line.split()[-1]) == 256 < bounds[1]
    if module_name == "terrain_drag":
        from woof.core.terrain_drag import module_source
        deep = module_source(deep=True)
    else:
        from woof.core.kernels import module_source_int_defines
        deep = module_source_int_defines(module_name, ((define, bounds[1]),))
    assert f"#define {define} {bounds[1]}\n" in deep


def test_the_sase_ceiling_is_the_deepest_compiled_tier():
    """SASE compiles ``SASE_KMAX`` per run, so its ceiling is a tier, not
    the source's ``#ifndef`` default (the 128 census tier).

    The declared ceiling must be the deepest the launcher can compile (past
    256 levels with the arrays in a device workspace), every column the contract admits must map to a tier that holds it, and
    the source must keep the guard the tier is injected through.
    """
    from pathlib import Path

    import woof.core.kernels as kernels
    from woof.core import sase_limits

    low, high = SASE_VERTICAL_LEVEL_BOUNDS
    assert sase_limits.KMAX_TIERS[-1] == 256
    assert high == sase_limits.MAX_COLUMN_LEVELS == 1024
    for nz in (low, 32, 33, 64, 65, 128, 129, 256, 257, high):
        assert nz <= sase_limits.kmax_tier(nz) <= high
    with pytest.raises(ValueError, match="SASE_KMAX=1024"):
        sase_limits.kmax_tier(high + 1)
    source = (Path(kernels.__file__).with_name("sase.cu")
              .read_text(encoding="utf-8"))
    assert "#ifndef SASE_KMAX" in source


def _column(nz: int) -> np.ndarray:
    return np.zeros((nz, 2, 2), dtype=np.float32)


def test_ysu_has_no_level_ceiling_and_a_deep_column_compiles_its_own_guard():
    # Refusal audit, 3 Dec 2026: YSU_KMAX sizes nothing (runtime workspace), so
    # a column deeper than the shipped guard compiles its own instead of being refused.
    from woof.core import ysu
    from woof.core.kernels import lift_in_file_limits
    assert ysu.VERTICAL_LEVEL_BOUNDS == (4, None)
    # The fork ships the guard at the dycore's 256 (upstream ships 128); a
    # deeper column compiles its own either way.
    kmax = ysu._KMAX
    assert ysu.ysu_level_defines(kmax) == ()
    assert ysu.ysu_level_defines(kmax + 2) == (("YSU_KMAX", kmax + 2),)
    text = f"#define YSU_KMAX {kmax}\nif (nz > YSU_KMAX) return;\n"
    assert lift_in_file_limits(text, ()) == text
    lifted = lift_in_file_limits(text, (("YSU_KMAX", kmax + 2),))
    assert f"#define YSU_KMAX {kmax}" not in lifted and "nz > YSU_KMAX" in lifted


def test_ysu_refuses_too_few_levels_by_name():
    from woof.core.ysu import launch_ysu

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch_ysu(*(_column(3) for _ in range(6)), None, None, None, None,
                   psfc=None, znt=None, ust=None, hfx=None, qfx=None,
                   wspd=None, br=None, psim=None, psih=None, xland=None,
                   u10=None, v10=None, dt=60.0)
    assert "YSU PBL requires nz >= 4, got nz=3" in str(caught.value)


def test_shinhong_refuses_out_of_range_levels_by_name():
    from woof.core.shinhong import launch_shinhong

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch_shinhong(*(_column(1025) for _ in range(6)), None, None, None,
                        None, None, psfc=None, znt=None, ust=None, hfx=None,
                        qfx=None, wspd=None, br=None, psim=None, psih=None,
                        xland=None, u10=None, v10=None, corf=None,
                        dt=60.0, dx=1000.0, dy=1000.0)
    assert ("Shin-Hong PBL requires 4 <= nz <= 1024, got nz=1025"
            in str(caught.value))


def test_kf_refuses_too_few_levels_and_has_no_ceiling():
    from woof.core.kf import kernel_capacity, launch_kf

    assert kernel_capacity(256) == 256
    assert kernel_capacity(300) == 300      # no fixed ceiling (1.2.4)
    with pytest.raises(ValueError, match="KF requires 8 <= nz, got 7"):
        launch_kf(*(_column(7) for _ in range(9)),
                  dx=12000.0, dt=60.0, cudt_minutes=5.0)


@pytest.mark.parametrize("gwd_opt", (1, 3))
def test_terrain_drag_refuses_too_many_levels_by_name(gwd_opt):
    from woof.core import terrain_drag

    launch = (terrain_drag.launch_gwdo if gwd_opt == 1
              else terrain_drag.launch_gwdo_gsl)
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch({}, _column(1025), _column(1025), **{
            name: None for name in (
                ("var", "con", "oa", "ol", "sina", "cosa") if gwd_opt == 1
                else ("ls", "ss", "sina", "cosa", "xland", "br", "pblh",
                      "kpbl"))},
            **({"kpblmax": 10} if gwd_opt == 3 else {}),
            dx=3000.0, dt=60.0)
    message = str(caught.value)
    assert (f"Terrain drag gwd_opt={gwd_opt} requires nz <= 1024, "
            "got nz=1025") in message
    assert "woof check" in message


@pytest.mark.parametrize("gwd_opt", (1, 3))
def test_the_preflight_refuses_a_too_deep_terrain_drag_run(gwd_opt):
    """Terrain drag used to meet its ceiling only at the first PBL call."""
    from woof.physics_compat import validate_resolved_physics_vertical_levels

    selection = {
        "cu_physics": 0, "sf_surface_physics": 0, "mp_physics": 0,
        "bl_pbl_physics": 0, "ra_lw_physics": 0, "ra_sw_physics": 0,
        "sf_sfclay_physics": 0, "ra_rrtmg_variant": "rte-rrtmgp",
        "gwd_opt": gwd_opt,
    }
    label = f"Terrain drag gwd_opt={gwd_opt}"
    receipt = validate_resolved_physics_vertical_levels(
        dict(selection, nz=1024))
    row = next(c for c in receipt["checks"] if c["component"] == label)
    assert (row["minimum"], row["maximum"]) == (None, 1024)
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels(dict(selection, nz=1025))
    assert f"{label} requires nz <= 1024, got nz=1025" in str(caught.value)
    # Off, it is not asked at all.
    receipt = validate_resolved_physics_vertical_levels(
        dict(selection, nz=1025, gwd_opt=0))
    assert not [c for c in receipt["checks"]
                if c["component"].startswith("Terrain drag")]


def test_myj_refuses_out_of_range_levels_by_name():
    from woof.core.myjpbl import launch_myj_pbl

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch_myj_pbl({"dz": _column(1025)}, {"psfc": np.zeros((2, 2))},
                       None, None, None, dtturbl=60.0, flqi=False)
    assert ("MYJ PBL requires 4 <= nz <= 1024, got nz=1025"
            in str(caught.value))
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch_myj_pbl({"dz": _column(3)}, {"psfc": np.zeros((2, 2))},
                       None, None, None, dtturbl=60.0, flqi=False)
    assert "MYJ PBL requires 4 <= nz <= 1024, got nz=3" in str(caught.value)


def test_myjurb_refuses_out_of_range_levels_by_name():
    """The urban companion carries the same contract pair as MYJ."""
    from woof.core.myjurb import launch_myjurb

    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        launch_myjurb({"dz": _column(1025)}, {"psfc": np.zeros((2, 2))},
                      None, None, dtturbl=60.0, bep={}, frc_urb2d=None)
    assert ("MYJURB PBL requires 4 <= nz <= 1024, got nz=1025"
            in str(caught.value))


def test_a_named_refusal_is_still_a_value_error():
    """Existing callers catch ValueError; the named class must not break them."""
    assert issubclass(PhysicsVerticalPreflightError, ValueError)


def test_the_preflight_and_the_launcher_name_the_same_thing():
    """One grammar, so a user meets the same sentence at check and at run."""
    from woof.physics_compat import (
        PhysicsVerticalPreflightError as CompatError,
        validate_resolved_physics_vertical_levels,
    )

    assert CompatError is PhysicsVerticalPreflightError
    with pytest.raises(PhysicsVerticalPreflightError) as caught:
        validate_resolved_physics_vertical_levels({
            "nz": 3, "cu_physics": 0, "sf_surface_physics": 0,
            "mp_physics": 8, "bl_pbl_physics": 1, "ra_lw_physics": 0,
            "ra_sw_physics": 0, "sf_sfclay_physics": 0,
            "ra_rrtmg_variant": "rte-rrtmgp",
        })
    assert "YSU PBL requires nz >= 4, got nz=3" in str(caught.value)
