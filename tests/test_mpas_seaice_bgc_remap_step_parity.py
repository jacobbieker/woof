"""MPAS-Seaice's coupled step with the incremental remap between the dynamics subcycles and the vertical tracers.

The reference is MPAS-Model v8.4.2's ``seaice_timestep`` with the column
package, the velocity solver and ``config_use_advection`` (the incremental
remap), with ``config_use_column_biogeochemistry``, ``config_use_brine``
and ``config_use_vertical_tracers`` (the nonreactive tracer; in the second
case the z-aerosols too), two dynamics subcycles and the ridging, over two
steps. Each subcycle runs the velocity solver, ``seaice_run_advection``
(the remap moves every tracer of its list, each vertical tracer's
separated ``*Snow`` and ``*Ice`` fields among them) and
``seaice_column_dynamics_time_integration`` (the combine of the separated
fields back into the tracer, then the ridging). Everything is compiled with
gfortran -O0 -ffp-contract=off at RKIND 8 on an x86-64 glibc 2.44 host and
driven by ``tools/mpas_seaice_oracle/run_column.F90``'s ``seaice_step``
stage on the remap oracle's planar blocks (a hexagonal and a quadrilateral
one, with halo layers), whose geometry the remap's init derives. Its
outputs are committed (tests/data/oracles/mpas_seaice_bgc_remap_step,
PROVENANCE.md), so the GPU comparison runs without gfortran; the GPU takes
the init's geometry from the fixture, as the remap's other GPU runs do. The
BL99 thermodynamics and the delta-Eddington shortwave call glibc's binary64
libm, so the comparison runs under the opt-in transcription
(``WOOF_GLIBC239_LIBM64=1``, source checkouts only).

v8.4.2 separates the vertical tracers once a step, after the pre-dynamics,
and combines them every subcycle, so the second subcycle's remap moves the
pre-dynamics ``*Snow``/``*Ice`` (not the tracer the first subcycle's ridging
left) and its combine puts them back. That is kept word for word; the
opt-in correction ``subcycle_snow_ice_tracers`` (separate after every
subcycle) is tested here for what it says, not against the oracle.

THE BREAKAGES THESE PREVENT
---------------------------
1. A coupled step with advection that agrees with MPAS only to a tolerance:
   every graded word of every field must be bit-identical after the last
   step (the remap's init geometry is the input and its triangle values are
   scratch, so neither is graded).
2. A step whose remap skips a subcycle, or whose tracer list drops a
   separated vertical tracer (the mutations below).
3. The correction not handing each subcycle's remap the tracer the previous
   subcycle left.
4. A case generator whose bytes drift: the input digests are pinned.
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.mpas_seaice import column_radiation_v842 as crad
from woof.hex.mpas_seaice import column_step_v842 as cstep
from woof.hex.mpas_seaice import column_therm_v842 as ct
from woof.hex.mpas_seaice import column_v842 as cv
from woof.hex.mpas_seaice import remap_v842 as rv
from woof.hex.mpas_seaice import timestep_v842 as ts
from woof.verify import mpas_seaice_column_oracle as co

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = co.BGC_REMAP_STEP_FIXTURE_DIR
ROWS = co.BGC_REMAP_STEP_CASES
NONREACTIVE = "seaice_remap_nonreactive_bl99_dedd_two_subcycles_gregorian"
ZAERO = "seaice_remap_zaero_nonreactive_types_bl99_dedd_two_subcycles_quad"
CONC = "tracers/verticalNonreactiveConc"
SNOW = "tracers/verticalNonreactiveSnow"
ICE = "tracers/verticalNonreactiveIce"
AERO = "tracers/verticalAerosolsConc"
P1 = 8                                  # nBioLayers + 1
#: the unpatched stages the hand-over probe wraps (each probe wraps these, not an earlier probe)
_RUN, _PREDYNAMICS, _DYNAMICS = rv.run, cstep.predynamics, cstep.dynamics


def _row(name):
    return next(row for row in ROWS if row[0] == name)


def _case(name, *corrections):
    case = co.make_case(*_row(name))
    if corrections:
        case["config"]["woof_v842_corrections"] = (*cv.corrections(case["config"]), *corrections)
    return case


@pytest.fixture
def glibc239(monkeypatch):
    """The opt-in glibc 2.39 binary64 transcriptions (LGPL, source checkout only)."""
    from woof.core import glibc239_gpu
    if not glibc239_gpu.header_path().is_file():
        pytest.skip("the opt-in glibc 2.39 transcription is only in a source checkout")
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    caches = [ct._module_on, crad._module_on]
    for cache in caches:
        cache.cache_clear()
    yield
    for cache in caches:
        cache.cache_clear()


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (FIXTURE / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/r8": co.input_digest(case) for case in co.cases("r8", ROWS)}


def test_fixture_advects_the_vertical_tracers_between_the_subcycles():
    fixture, logs = co.load_fixture(FIXTURE), co.load_logs(FIXTURE)
    cases = {c["name"]: c for c in co.cases("r8", ROWS)}
    assert set(logs) == set(cases) == set(fixture)
    for name, case in cases.items():
        config, out = case["config"], fixture[name]
        n = case["dims"]["nCellsSolve"]
        assert co.advects(case) and cv.vertical_tracers(config), name
        assert config["config_dynamics_subcycle_number"] == 2 and config["oracle_n_steps"] == 2, name
        assert config["config_use_velocity_solver"] and config["config_use_column_ridging"], name
        assert logs[name].get("crash") is None, name
        assert logs[name]["tracer_object"]["IERR"] == [0] and logs[name]["tracer_object"]["STEP"] == [2], name
        # the solver moved the ice, the remap's init and run wrote its geometry and fluxes,
        # and the separated vertical tracers crossed the edges
        assert np.count_nonzero(out["velocity_solver/uVelocity"][:case["dims"]["nVertices"]]) > 0, name
        assert "incremental_remap/xVertexOnCell" in out and "ridging/areaLossRidge" in out, name
        for field in ("verticalNonreactiveSnowEdgeFlux", "verticalNonreactiveIceEdgeFlux"):
            assert np.count_nonzero(out[f"tracer_edge_fluxes/{field}"]) > 0, (name, field)
        for field in (CONC, SNOW, ICE):
            assert np.isfinite(out[field][:n]).all() and (out[field][:n] >= 0).all(), (name, field)
    zaero = fixture[ZAERO]
    assert np.count_nonzero(zaero["tracer_edge_fluxes/verticalAerosolsIceEdgeFlux"]) > 0
    assert AERO in zaero and cases[ZAERO]["config"]["config_use_zaerosols"]
    assert cases[ZAERO]["dims"]["vertexDegree"] == 4 and cases[NONREACTIVE]["dims"]["vertexDegree"] == 3


def test_the_old_cases_carry_no_remap_pools():
    # the coupled cases without advection keep their stream: no remap pool rows
    for rows in (co.COUPLED_CASES, co.BGC_NONREACTIVE_STEP_CASES):
        for case in co.cases("r8", rows):
            assert not co.advects(case)
            assert not {pool for pool, *_ in case["fields"]} & set(co.REMAP_POOLS), case["name"]


def test_the_remap_s_tree_carries_the_separated_fields():
    for name in (NONREACTIVE, ZAERO):
        case = _case(name)
        tree = {t.name: t for t in ts.advection_tree(case["pools"], case["config"])}
        assert tree["verticalNonreactiveSnow"].parent_name == "snowVolumeCategory"
        assert tree["verticalNonreactiveIce"].parent_name == "brineFraction"
        assert ("verticalAerosolsIce" in tree) == (name == ZAERO)


def test_without_the_fixture_s_geometry_the_gpu_run_is_refused():
    with pytest.raises(ValueError, match="init geometry"):
        co.run_gpu(_case(NONREACTIVE))


@requires_gpu
def test_gpu_matches_the_oracle_word_for_word(glibc239):
    report = co.measure_coupled(rows=ROWS, fixture_dir=FIXTURE)
    assert set(report) == {row[0] for row in ROWS}
    for name, row in report.items():
        assert row["abort"] == row["step"] == row["tracer_object"] == 0, name
        assert len(row) > 500, name            # every graded field of the stream
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


def _mismatches(name, *fields):
    report = co.measure_coupled(rows=(_row(name),), fixture_dir=FIXTURE)[name]
    return sum(report.get(f, 0) for f in fields)


@requires_gpu
def test_a_step_whose_second_subcycle_does_not_advect_is_caught(monkeypatch, glibc239):
    calls = []
    run = rv.run

    def first_subcycle_only(tree, **kwargs):
        calls.append(None)
        if len(calls) % 2:
            return run(tree, **kwargs)
        return 0, []

    monkeypatch.setattr(rv, "run", first_subcycle_only)
    assert _mismatches(NONREACTIVE, CONC, SNOW, ICE) > 0
    assert len(calls) == 4                     # two steps of two subcycles


@requires_gpu
def test_a_remap_that_drops_a_separated_tracer_is_caught(monkeypatch, glibc239):
    tree = ts.advection_tree

    def without_the_ice_field(pools, configs):
        kept = [t for t in tree(pools, configs) if t.name != "verticalNonreactiveIce"]
        for t in kept:
            t.children = [c for c in t.children if c.name != "verticalNonreactiveIce"]
        return kept

    monkeypatch.setattr(ts, "advection_tree", without_the_ice_field)
    assert _mismatches(NONREACTIVE, CONC, ICE) > 0


def _ice(pools, field, n):
    t = pools["tracers"]
    value = t[field]
    return np.asarray(value.get() if hasattr(value, "get") else value)[:n]


def _weights(pools, n):
    t = pools["tracers"]
    get = lambda k: np.asarray(t[k].get() if hasattr(t[k], "get") else t[k])[:n]
    return (get("iceVolumeCategory") * get("brineFraction")).reshape(n, -1)


def _hand_over(monkeypatch, case):
    """Per subcycle, how far the ice inventory the remap moves (its ``*Ice``
    field, per cell and bio-grid point, weighted by ice volume and brine
    fraction) is from the one the previous subcycle's ridging left (the
    tracer itself), relative, from each step's second subcycle on."""
    n = case["dims"]["nCellsSolve"]
    record, last = [], {}

    def remap(tree, **kwargs):
        pools = kwargs["pools"]
        if "conc" in last:
            moved = np.einsum("cnk,cn->ck", _ice(pools, "verticalNonreactiveIce", n), _weights(pools, n))
            left = np.einsum("cnk,cn->ck", last["conc"], _weights(pools, n))
            record.append(float(np.abs(moved - left).max() / np.abs(left).max()))
        return _RUN(tree, **kwargs)

    def column_dynamics(pools, configs, state):
        abort = _DYNAMICS(pools, configs, state)
        last["conc"] = _ice(pools, "verticalNonreactiveConc", n)[:, :, :P1].copy()
        return abort

    def predynamics_reset(pools, configs, state, now):
        last.clear()                           # the pre-dynamics' separate starts each step afresh
        return _PREDYNAMICS(pools, configs, state, now)

    monkeypatch.setattr(rv, "run", remap)
    monkeypatch.setattr(cstep, "dynamics", column_dynamics)
    monkeypatch.setattr(cstep, "predynamics", predynamics_reset)
    co.run_gpu(case, co.load_fixture(FIXTURE)[case["name"]])
    return record


@requires_gpu
def test_subcycle_snow_ice_tracers_hands_each_remap_the_tracer_the_last_subcycle_left(monkeypatch, glibc239):
    plain = _hand_over(monkeypatch, _case(NONREACTIVE))
    fixed = _hand_over(monkeypatch, _case(NONREACTIVE, cstep.SUBCYCLE_SNOW_ICE))
    # the second subcycle of each of the two steps
    assert len(plain) == len(fixed) == 2
    # v8.4.2: the second remap moves the pre-dynamics tracer at the ridged volumes
    assert all(change > 1e-6 for change in plain), plain
    # the correction: the tracer the first subcycle left, word for word
    assert all(change == 0.0 for change in fixed), fixed


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_seaice")


@pytest.mark.skipif(_oracle_toolchain() is None or platform.machine() != "x86_64"
                    or platform.libc_ver() != ("glibc", "2.44"),
                    reason="the fixture is the x86-64 glibc 2.44 host's (its atan, exp, log, pow, sin, cos and "
                           "asin, PROVENANCE.md); it needs gfortran (pixi -e mpas-oracle) and WOOF_MPAS_V842_SOURCE")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_seaice_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_seaice_oracle" / "make_column_fixture.py"),
                    str(tmp_path / "build"), "--cases", "bgc_remap_step", "--out", str(tmp_path / "fixture")],
                   check=True)
    fresh = np.load(tmp_path / "fixture" / "oracle-r8.npz")
    pinned = np.load(FIXTURE / "oracle-r8.npz")
    assert sorted(fresh.files) == sorted(pinned.files)
    for key in pinned.files:
        assert co.word_mismatches(fresh[key], pinned[key]) == 0, key
    for name in ("column-logs.json", "inputs.sha256"):
        assert (tmp_path / "fixture" / name).read_text() == (FIXTURE / name).read_text()
