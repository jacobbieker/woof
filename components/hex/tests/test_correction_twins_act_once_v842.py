"""Two repairs of one fault never act together: the fork's findings beside the ones upstream WOOF has for the same line.

Host only.  Every suite of both suite routes is resolved with its default corrections, and the WRF route's keys are asked
through its own table (woof.correct_mode.UPSTREAM_TWINS)."""
import pytest

from woof.hex.mpasphys import driver_v842 as v842
from woof.hex.mpasphys import finding_names
from woof.hex.mpasphys.rrfs import driver_rrfs as rrfs
from woof.hex.physics_suites import load_table

#: (the fork's finding, upstream's): the same statement, or the same water or heat, repaired by both.
TWINS = (
    ("FQ2", "PB1"),        # YSU's surface heat flux without the Exner function
    ("FQ2", "PB2"),        # YSU's rates, the lines around it
    ("FQ5", "WB8"),        # Thompson's rain and snow collection after its limiters
    ("FQ26", "WB8"),       # Thompson's cloud water on melting snow and graupel
)
RRFS_TABLES = ("mpasphys_rrfs", "mpasphys_rrfs_44c0849")


def _deck(suite, **options):
    return "&physics\n" + "".join(f" {k}={v}\n" for k, v in {"config_physics_suite": repr(suite), **options}.items()) + "/\n"


def _suites(key):
    table = load_table()
    return sorted(table[key]["suites"] if key != "mpasphys_v842" else table[key]["suite_routes"])


CASES = [("mpasphys_v842", suite) for suite in _suites("mpasphys_v842")] + [
    (key, suite) for key in RRFS_TABLES for suite in _suites(key)]


def _resolve(key, suite, mode, **options):
    if key == "mpasphys_v842":
        return v842.resolve_namelist(_deck(suite, **options), default_backend="hex-cuda", physics_mode=mode)
    return rrfs.resolve_namelist(_deck(suite, **options), default_backend="hex-cuda", physics_mode=mode, table_key=key)


@pytest.mark.parametrize("key,suite", CASES)
def test_no_suite_applies_both_of_a_pair_and_exact_mode_applies_none(key, suite):
    applied = set(_resolve(key, suite, "correct").corrections)
    assert applied or suite == "none"
    assert not [pair for pair in TWINS if set(pair) <= applied]
    assert not applied & set(finding_names.RETIRED)
    assert not _resolve(key, suite, "exact").corrections


@pytest.mark.parametrize("scheme", ["mp_thompson", "mp_thompson_aerosols"])
def test_thompson_by_name_takes_upstreams_repair_alone(scheme):
    config = _resolve("mpasphys_v842", "convection_permitting", "correct", config_microp_scheme=repr(scheme))
    assert "WB8" in config.corrections and not {"FQ5", "FQ26"} & set(config.corrections)


def test_ysu_by_name_takes_upstreams_repair_alone():
    config = _resolve("mpasphys_v842", "convection_permitting", "correct", config_pbl_scheme="'bl_ysu'",
                      config_sfclayer_scheme="'sf_monin_obukhov_rev'")
    assert {"PB1", "PB2"} <= set(config.corrections) and "FQ2" not in config.corrections


def test_a_retired_finding_is_in_no_table_and_a_skip_of_it_names_the_one_that_acts():
    from woof.hex.mpasphys.rrfs.fork_corrections import FORK_CORRECTIONS
    for old, new in finding_names.RETIRED.items():
        assert old not in v842.CORRECTIONS_V842 and old not in FORK_CORRECTIONS
        assert new in v842.CORRECTIONS_V842
        with pytest.raises(ValueError, match=f"{old} is gone: {new} makes its repair now"):
            v842.resolve_namelist(_deck("convection_permitting"), default_backend="hex-cuda", physics_mode="correct",
                                  correct_skip=(old,))


def test_the_column_route_reads_one_repair_of_each_pair():
    from woof import correct_mode
    keys = {finding: correct_mode.CORRECTIONS_BY_FINDING[finding].keys for finding in ("FQ1", *finding_names.RETIRED)}
    for finding, names in keys.items():
        for key in names:
            selector, value, what = correct_mode.UPSTREAM_TWINS[key]
            assert correct_mode.replaced_by(key, {selector: value}) == what, finding
            assert correct_mode.replaced_by(key, {selector: not value}) is None, finding


THOMPSON = ("FQ7", "OB1", "WB1", "WB3", "WB8", "WB9", "WB10", "WB11", "WB14", "WB15")


#: Module text by (name, builder): the repairs of one unit, together and each alone.
def _units():
    from woof.hex.mpasphys import (bl_mynn_v842, kain_fritsch_v842, noah_v842, rrtmg_lw_v842, sf_mynn_v842, thompson_aero_v842,
                                   thompson_v842)
    yield "noah", noah_v842.CORRECT_MODE_SOURCE, lambda c: noah_v842.cuda_source(tuple(c), "fast")
    yield "noah hydro", noah_v842.CORRECT_MODE_SOURCE, lambda c: noah_v842.cuda_source(tuple(c), "fast", hydro=True)
    yield "rrtmg_lw", rrtmg_lw_v842.CORRECT_MODE_SOURCE, lambda c: rrtmg_lw_v842.module_source(0, "fast", tuple(c))
    yield "sf_mynn", sf_mynn_v842.SCHEME_CORRECTIONS, lambda c: sf_mynn_v842._cuda_source(
        frozenset(c), stable="gfs" if c else "mynn")
    yield "kain_fritsch", kain_fritsch_v842.TEXT_CORRECTIONS, lambda c: kain_fritsch_v842.cuda_text(tuple(c))
    for form in ("strict", "fast64", "fast"):
        yield f"bl_mynn {form}", bl_mynn_v842.MYNN_TEXT_CORRECTIONS, lambda c, form=form: bl_mynn_v842.module_source(
            "// maths\n", frozenset(c), numerics=form)
        for name, module in (("thompson", thompson_v842), ("thompson_aero", thompson_aero_v842)):
            yield f"{name} {form}", THOMPSON, lambda c, form=form, module=module: module.cuda_source(
                device_math_source="// maths\n", max_levels=55, corrections=tuple(c), workspace=True, numerics=form)


@pytest.mark.parametrize("unit", list(_units()), ids=lambda unit: unit[0])
def test_the_repairs_of_a_unit_go_in_together_and_each_alone(unit):
    """A repair whose words another one changed raises in correct_source; here every one finds its own."""
    name, table, build = unit
    plain = build(())
    assert build(sorted(table)) != plain
    for finding in table:
        build((finding,))
        build(sorted(set(table) - {finding}))
