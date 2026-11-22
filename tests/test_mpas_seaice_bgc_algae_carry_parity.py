"""MPAS-Seaice's vertical biochemistry through the ITD thermodynamics and the ridging, word for word against v8.4.2.

The reference is MPAS-Model v8.4.2 with ``config_use_column_biogeochemistry``,
``config_use_brine``, ``config_use_vertical_tracers``,
``config_use_vertical_biochemistry`` and ``config_use_nitrate`` (with and
without ammonium and silicate, the z-aerosols and the nonreactive tracer),
compiled with gfortran -O0 -ffp-contract=off at RKIND 8 on an x86-64 glibc
2.44 host, driven by ``tools/mpas_seaice_oracle/run_column.F90``. Its outputs
are committed (tests/data/oracles/mpas_seaice_bgc_algae_carry, PROVENANCE.md),
so the GPU comparison runs without gfortran.

The ITD thermodynamics and the ridging have no branch of their own for the
algae or the nutrients: ``add_new_ice_bgc``, ``adjust_tracer_profile``,
``lateral_melt``'s snow, ``lateral_melt_bgc``, ``zap_small_bgc`` and
``zap_snow`` run over every vertical tracer, each with its own ``bio_index``,
ocean concentration (``bio_index_o``: the algae 1-3, nitrate 4, ammonium 12,
silicate 13), ``zbgc_init_frac`` and ``oceanBioFluxes`` entry. Up to ten
tracers ride together here (three algae, three nutrients, the nonreactive
tracer and three z-aerosols).

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance: every word of every
   field the stages may write must be bit-identical.
2. A tracer object whose algae or nutrients sit at other places, or take
   another ocean concentration (the mutations below).
3. ``regrid_stationary``'s remap stop not raised as the ITD's abort.
4. A case generator whose bytes drift: the input digests are pinned.
"""
from __future__ import annotations

import pytest

from conftest import requires_gpu
from woof.hex.mpas_seaice import column_itd_v842 as citd
from woof.hex.mpas_seaice import column_ridge_v842 as crdg
from woof.hex.mpas_seaice import column_v842 as cv
from woof.verify import mpas_seaice_column_oracle as co

FIXTURE = co.BGC_ALGAE_CARRY_FIXTURE_DIR
ROWS = co.BGC_ALGAE_CARRY_CASES
ALGAE = "tracers/verticalAlgaeConc"
NITRATE = "tracers/verticalNitrateConc"
FLUX = "biogeochemistry/oceanBioFluxes"
ABORT = "itd_algae_nutrients_abort_regrid"
WITHOUT = "itd_nutrients_nonreactive_without_algae"
ALL = "itd_algae_nutrients_zaero_nonreactive_types_frazil_three_layers"
_ITD_NAMES = tuple(row[0] for row in ROWS if row[2] == "itd_thermodynamics" and row[0] != ABORT)
_RIDGE_NAMES = tuple(row[0] for row in ROWS if row[2] == "ridging")


def _row(name):
    return next(row for row in ROWS if row[0] == name)


def _nbio(config) -> int:
    c = config
    return (3 * c["config_use_vertical_biochemistry"] + c["config_use_nitrate"] + c["config_use_ammonium"]
            + c["config_use_silicate"] + c["config_use_nonreactive"] + 3 * c[cv.ZAERO_FLAG])


def test_case_inputs_are_the_recorded_bytes():
    recorded = {}
    for line in (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        recorded[name] = digest
    assert recorded == {f"{case['name']}/r8": co.input_digest(case) for case in co.cases("r8", ROWS)}


def test_fixture_moves_the_algae_and_the_nutrients():
    fixture, logs = co.load_fixture(FIXTURE), co.load_logs(FIXTURE)
    cases = {c["name"]: c for c in co.cases("r8", ROWS)}
    assert set(logs) == set(cases) == set(fixture)
    for name, case in cases.items():
        assert logs[name].get("crash") is None, name
        assert logs[name]["tracer_object"]["colpkg_zbgc"][0] == _nbio(case["config"]), name
    # regrid_stationary's remap stop on the first tracer: add_new_ice_bgc's abort, cell 2 (indexToCellID 3)
    assert logs[ABORT]["log"] == ["ERR column_itd_thermodynamics: ice: remap_layers_bgc error", "ERR iCell: $i",
                                  "INTS 3"]
    for name in _ITD_NAMES + _RIDGE_NAMES:
        assert logs[name]["tracer_object"]["IERR"] == [0], name
        assert NITRATE in fixture[name] and FLUX in fixture[name], name
        assert (ALGAE in fixture[name]) == (name != WITHOUT), name


def test_the_itd_and_the_ridging_take_the_vertical_biochemistry():
    for name in (_ITD_NAMES[0], ALL, _RIDGE_NAMES[1]):
        case = co.make_case(*_row(name))
        crdg.refuse_unported(case["config"], {**case["dims"], "nSnowLayers": 1})


def test_the_frazil_fractions_follow_the_transport_types():
    case = co.make_case(*_row(ALL))
    state = cv.init_parameters(case["pools"], case["config"], biogeochemistry=True, z_tracers=cv.VT_INIT_PORTED)
    fracs = cv.zbgc_parameters(case["config"], state.tracers)["init_frac"]
    assert len(fracs) == 10 and set(fracs) == {0.6, 0.7}


@requires_gpu
def test_gpu_matches_the_oracle_word_for_word():
    report = co.measure_carry(rows=ROWS, fixture_dir=FIXTURE)
    assert set(report) == {row[0] for row in ROWS}
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


def _mismatches(names):
    report = co.measure_carry(rows=tuple(_row(name) for name in names), fixture_dir=FIXTURE)
    return sum(sum(row.values()) for row in report.values())


@requires_gpu
@pytest.mark.parametrize("names, original, mutated", [
    # every tracer's ocean concentration the first's (an alga's for the nutrients)
    (_ITD_NAMES, "return T.ocean_conc[T.bio_o[m]];", "return T.ocean_conc[T.bio_o[0]];"),
    # every tracer's frazil fraction the first's
    ((ALL,), "M(M(D(vi0_init, dt), itd_ocean_bio(T, m)), T.init_frac[m])",
     "M(M(D(vi0_init, dt), itd_ocean_bio(T, m)), T.init_frac[0])"),
    # zap_small_bgc on the first tracer's layers for every tracer
    (_ITD_NAMES + _RIDGE_NAMES, "dflux_bio[m] = A(dflux_bio[m], D(M(tr[T.bio[m] + k - 1], bvol), dt));",
     "dflux_bio[m] = A(dflux_bio[m], D(M(tr[T.bio[0] + k - 1], bvol), dt));"),
])
def test_a_mutated_tracer_loop_is_caught(monkeypatch, names, original, mutated):
    source = citd.module_source
    assert source(7).count(original) == 1
    monkeypatch.setattr(citd, "module_source", lambda nil: source(nil).replace(original, mutated))
    citd._module_on.cache_clear()
    crdg._module_on.cache_clear()
    try:
        assert _mismatches(names) > 0
    finally:
        citd._module_on.cache_clear()
        crdg._module_on.cache_clear()


def test_the_ocean_concentrations_sit_at_bio_index_o():
    case = co.make_case(*_row(ALL))
    state = cv.init_parameters(case["pools"], case["config"], biogeochemistry=True, z_tracers=cv.VT_INIT_PORTED)
    # the algae 1-3, nitrate 4, ammonium 12, silicate 13, then the nonreactive tracer (17) and the
    # z-aerosols (23-25)
    assert tuple(state.tracers.bio_index_o) == (1, 2, 3, 4, 12, 13, 17, 23, 24, 25)
