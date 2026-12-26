"""Sulfur sources must fill three prescribed daily-mean oxidant fields.

The GOCART sulfur sets carry WRF-Chem's three background oxidant rows
(backg_oh, backg_h2o2, backg_no3, species/gocart_oxidants.json), prescribed
mol mol-1 fields filled from the cams-oxidants daily mean. A run that does
not enable that source must stop at the door, and an enabled source cannot
stand in for absent state fields.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from woof.chem_table import SpeciesRow, load_sets
from woof.core import chem_sulfur


def _cfg(sets="gocart_lite", sources="cams-oxidants"):
    return SimpleNamespace(chem_sets=sets, chem_sources=sources)


def _door_cfg(sets, sources):
    from woof.config import RunConfig
    return RunConfig(nx=12, ny=10, nz=49, dx=3000.0, dy=3000.0,
                     ztop=20000.0, dt=18.0, run_seconds=3600.0,
                     chem_sets=sets, chem_sources=sources,
                     bl_pbl_physics=1, sf_sfclay_physics=1,
                     sf_surface_physics=2, chem_conv_tr=0)


@pytest.mark.parametrize("sets", ["gocart_lite", "gocart_simple"])
def test_catalog_carries_the_three_prescribed_oxidant_rows(sets):
    table = load_sets((sets,), ("cams-oxidants",))
    _species, oxidants = chem_sulfur._roles(table)
    assert sorted(oxidants) == sorted(chem_sulfur.OXIDANT_ROLES)
    for role, row in oxidants.items():
        assert row.name == f"backg_{role}"
        assert not row.transported and row.units == "mol mol-1"
        assert row in table.prescribed and row not in table.transported
        assert row.boundary[0]["source"] == "cams-oxidants"
        assert row.boundary[0]["frames"] == "initial"
    assert chem_sulfur.refusal(_cfg(sets)) is None


@pytest.mark.parametrize("sets", ["gocart_lite", "gocart_simple"])
def test_the_normal_configuration_door_passes_with_the_oxidant_source(sets):
    from woof.config import validate_chem_config
    validate_chem_config(_door_cfg(sets, "cams-oxidants"))


@pytest.mark.parametrize("sets", ["gocart_lite", "gocart_simple"])
def test_the_normal_configuration_door_rejects_an_unserved_oxidant(sets):
    from woof.config import validate_chem_config
    with pytest.raises(ValueError, match="oxidant"):
        validate_chem_config(_door_cfg(sets, ""))
    reason = chem_sulfur.refusal(_cfg(sets, ""))
    assert "no enabled data-store oxidant source" in reason


@pytest.mark.parametrize("sets", ["", "cams_aq", "gocart_primary", "dust",
                                  "radm2", "radm2sorg"])
def test_non_sulfur_sets_carry_no_oxidant_row(sets):
    assert chem_sulfur.refusal(_cfg(sets)) is None
    if sets:
        table = load_sets((sets,), ())
        assert not any(row.name.startswith("backg_") for row in table.rows)


def test_an_unserved_oxidant_stops_initialization_before_importing_a_device():
    ctx = SimpleNamespace(table=load_sets(("gocart_lite",), ()),
                          cfg=_cfg(sources=""))
    with pytest.raises(ValueError, match="no enabled data-store oxidant source"):
        chem_sulfur.init(ctx)


def test_cams_mass_mixing_ratio_becomes_dry_molar_mixing_ratio():
    from woof.chem_boundary_remap import MWDRY_G_MOL, _conversion
    table = load_sets(("gocart_lite",), ("cams-oxidants",))
    for name, molar in (("backg_oh", 17.007), ("backg_h2o2", 34.014),
                        ("backg_no3", 62.004)):
        row = table.row(name)
        scale, dry = _conversion(row, row.boundary[0])
        assert dry
        assert scale == pytest.approx(MWDRY_G_MOL / molar, rel=0, abs=0)
        assert np.float32(scale) > 0


def _inputs():
    species = load_sets(("gocart_lite",)).row("so2")
    oxidants = [
        SpeciesRow(name=f"background_{role}", output_name=None,
                   long_name=f"prescribed {role}", units="mol mol-1",
                   phase="gas", family="oxidant", sets=("gocart_lite",),
                   default_inflow=0.0, processes=("chem.sulfur",),
                   provenance="test prescribed input", source_file="test",
                   transported=False, sulfur_role=role,
                   boundary=({"source": "background", "fields": [role],
                              "weights": [1.0], "conversion": "identity"},))
        for role in chem_sulfur.OXIDANT_ROLES]
    source = SimpleNamespace(kind="oxidant", acquisition={"kind": "cads"},
                             time={"interpolation": "daily_mean"})
    return species, oxidants, source


def _table(species, oxidants, source):
    return SimpleNamespace(rows_for=lambda _key: (species, *oxidants),
                           sources={"background": source})


def test_partial_prescribed_inputs_name_the_missing_role():
    species, oxidants, source = _inputs()
    reason = chem_sulfur._oxidant_refusal(
        _table(species, oxidants[:-1], source), ("background",))
    assert "['no3']" in reason


@pytest.mark.parametrize("change", [dict(transported=True), dict(units="ppmv")])
def test_oxidants_must_be_prescribed_molar_daily_means(change):
    species, oxidants, source = _inputs()
    oxidants[0] = replace(oxidants[0], **change)
    reason = chem_sulfur._oxidant_refusal(
        _table(species, oxidants, source), ("background",))
    assert "must be prescribed in mol mol-1" in reason


@pytest.mark.parametrize("change", [
    dict(acquisition=None), dict(kind="boundary"),
    dict(time={"interpolation": "linear"})])
def test_an_unserved_or_instantaneous_source_is_not_a_daily_mean(change):
    species, oxidants, source = _inputs()
    source = SimpleNamespace(**(vars(source) | change))
    reason = chem_sulfur._oxidant_refusal(
        _table(species, oxidants, source), ("background",))
    assert "no enabled data-store oxidant source with daily-mean" in reason


def test_a_disabled_source_leaves_the_prescribed_input_unserved():
    species, oxidants, source = _inputs()
    reason = chem_sulfur._oxidant_refusal(
        _table(species, oxidants, source), ())
    assert "allocated field would stay zero" in reason


def test_three_served_prescribed_roles_pass_the_input_contract():
    species, oxidants, source = _inputs()
    assert chem_sulfur._oxidant_refusal(
        _table(species, oxidants, source), ("background",)) is None


def test_the_oxidant_rows_take_the_days_mean_as_dry_molar_ratios(tmp_path):
    """The three rows through the CAMS remap: the mean of the start day's
    eight 3-hourly frames, per dry air, in mol mol-1 (q/(1-q_v) * mwdry/M)."""
    from datetime import datetime, timedelta, timezone
    from pathlib import Path

    from woof import chem_table
    from woof.chem_boundary_remap import (
        MWDRY_G_MOL, SourceFrames, TargetGrid, _needed_variables,
        boundary_fields_for_grid, boundary_rows, decode_source_files)
    try:
        from woof.ingest.cpu_backend import CpuPreprocessBackend
        backend = CpuPreprocessBackend()
    except Exception as error:  # the library is not built on this box
        pytest.skip(f"CPU preprocessing bridge unavailable: {error}")
    data = Path(__file__).resolve().parent / "data" / "chem_cams"
    ml = sorted(data.glob("SYNTHETIC-cams-ml-*.grib2"))
    sl = sorted(data.glob("SYNTHETIC-cams-sl-*.grib2"))
    if not ml or not sl:
        pytest.skip("synthetic CAMS fixture absent")
    gas = chem_table.load_sets(["cams_aq"], ["cams-global"])
    cams = gas.sources["cams-global"]
    decoded = decode_source_files(
        cams, {"model_level": ml[0], "single_level": sl[0]},
        _needed_variables(cams, boundary_rows(gas, cams.name)), tmp_path)
    base = decoded.frames[decoded.times[0]]
    table = load_sets(("gocart_lite",), ("cams-oxidants",))
    source = table.sources["cams-oxidants"]
    keys = {"backg_oh": "hydroxyl_radical", "backg_h2o2": "hydrogen_peroxide",
            "backg_no3": "nitrate_radical"}
    day = datetime(2025, 7, 30, tzinfo=timezone.utc)
    frames = {}
    for n in range(8):
        slot = {"specific_humidity": base["specific_humidity"],
                "surface_pressure": base["surface_pressure"]}
        like = base["specific_humidity"]
        for i, key in enumerate(keys.values()):
            values = np.full(like.array.shape, (n + 1) * 1.0e-12 * (i + 1),
                             np.float32)
            slot[key] = SimpleNamespace(
                key=key, valid_time=day + timedelta(hours=3 * n),
                levels=like.levels, latitude=like.latitude,
                longitude=like.longitude,
                coordinate_values=like.coordinate_values, array=values)
        frames[day + timedelta(hours=3 * n)] = slot
    lat = np.linspace(min(like.latitude) + 0.1, max(like.latitude) - 0.1, 3)
    lon = np.linspace(min(like.longitude) + 0.1, max(like.longitude) - 0.1, 4)
    lon2, lat2 = np.meshgrid(lon, lat)
    column = np.linspace(99000.0, 15000.0, 10)
    target = TargetGrid(lat2, lon2, np.broadcast_to(
        column[:, None, None], (10, *lat2.shape)).astype(np.float32))
    fields, receipt = boundary_fields_for_grid(
        table, source, SourceFrames(source.name, frames), target,
        day + timedelta(hours=13), backend=backend, frame="initial")
    assert sorted(fields) == sorted(keys)
    assert receipt["time_interpolation"] == "daily_mean"
    assert len(receipt["frames"]) == 8
    assert receipt["weights"] == pytest.approx([0.125] * 8)
    q = np.asarray(base["specific_humidity"].array, np.float64)
    for i, name in enumerate(keys):
        mean = 4.5e-12 * (i + 1)          # the mean of (1..8) * 1e-12 * (i+1)
        scale = mean * MWDRY_G_MOL / table.row(name).molar_mass_g_mol
        got = np.asarray(fields[name], np.float64)
        assert got.shape == (10, 3, 4)
        assert np.all(got >= scale / (1 - q.min()) * (1 - 1e-6))
        assert np.all(got <= scale / (1 - q.max()) * (1 + 1e-6))
    # A later forcing frame never refills them: WRF reads them once.
    assert boundary_rows(table, source.name, frame="boundary") == ()
