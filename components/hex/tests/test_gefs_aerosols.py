"""WOOF's GEFS-Aerosols conversion for --aerosol-inputs gefs-aerosols (woof.hex.gefs_aerosols; opt-in).

Breakage these prevent: (1) the ug/m3 -> kg/kg conversion drifting from what its docstring says (layer pressure
from the L65 ak/bk and the surface pressure, UPP's moist density, ln p interpolation), graded against an
independent column-by-column NumPy computation, on synthetic columns and (network) on a real downloaded lead;
(2) the five dust bins, which share VAR and LEVEL in the .idx, read as one another; (3) the appended records
landing on levels the intermediate does not carry, in the other byte order, or with a wrong time blend;
(4) the opt-in reaching a route that would ignore it, or a default run changing.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.hex import gefs_aerosols as G
from woof.hex.hrrr_intermediate import LatLonTarget, wps_record_bytes
from woof.hex.mpasphys.rrfs import cold_start_rrfs as cs
from woof.hex.wps_intermediate import WpsIntermediateReader


# ------------------------------------------------------------------------------------------------------------------
# the independent computation: one column at a time, plain loops and np.interp
# ------------------------------------------------------------------------------------------------------------------
def reference_column(conc, ps, t_levels, t, q_levels, q, targets):
    table = G.load_table()
    ak, bk = table["vertical_coordinate"]["ak_pa"], table["vertical_coordinate"]["bk"]
    rd, d608, qmin = (table["density"][k] for k in ("rd", "d608", "qmin"))
    interfaces = [float(ak[k]) + float(bk[k]) * float(ps) for k in range(len(ak))]
    layers = np.array([(interfaces[k] + interfaces[k + 1]) / 2.0 for k in range(len(ak) - 1)])
    order_t, order_q = np.argsort(t_levels), np.argsort(q_levels)
    temp = np.interp(np.log(layers), np.log(np.asarray(t_levels, float)[order_t]), np.asarray(t, float)[order_t])
    hum = np.interp(np.log(layers), np.log(np.asarray(q_levels, float)[order_q]), np.asarray(q, float)[order_q])
    rho = layers / (rd * temp * (1.0 + d608 * np.maximum(hum, qmin)))
    ratio = np.asarray(conc, float) * 1.0e-9 / rho
    # np.interp wants increasing x: the top layer (lowest pressure) first
    return np.interp(np.log(np.asarray(targets, float)), np.log(layers[::-1]), ratio[::-1])


def reference(lead: G.LeadFields, targets):
    out = {}
    ny, nx = lead.surface_pressure.shape
    for name, conc in lead.concentration.items():
        field = np.empty((len(targets), ny, nx))
        for j in range(ny):
            for i in range(nx):
                field[:, j, i] = reference_column(conc[:, j, i], lead.surface_pressure[j, i], lead.temperature_levels,
                                                  lead.temperature[:, j, i], lead.humidity_levels,
                                                  lead.humidity[:, j, i], targets)
        out[name] = field
    return out


def compare_words(got, want):
    """(words, equal words, largest float32 ulp distance)."""
    a = np.asarray(got, dtype=np.float32).ravel()
    b = np.asarray(want, dtype=np.float32).ravel()
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    return a.size, int(np.count_nonzero(ia == ib)), int(np.abs(ia - ib).max()) if a.size else 0


PRESSURES = np.array([100., 200., 300., 500., 700., 1000., 2000., 3000., 5000., 7000., 10000., 15000., 20000.,
                      25000., 30000., 35000., 40000., 45000., 50000., 55000., 60000., 65000., 70000., 75000., 80000.,
                      85000., 90000., 92500., 95000., 97500., 100000.])


def synthetic_lead(ny=5, nx=6, seed=0) -> G.LeadFields:
    rng = np.random.default_rng(seed)
    ps = rng.uniform(62000.0, 104500.0, (ny, nx)).astype(np.float32)     # high terrain to deep lows
    temperature = (200.0 + 90.0 * (PRESSURES / 1.0e5) ** 0.3)[:, None, None] + rng.normal(0, 3, (PRESSURES.size, ny, nx))
    humidity = (0.018 * (PRESSURES / 1.0e5) ** 3)[:, None, None] * rng.uniform(0.0, 1.0, (PRESSURES.size, ny, nx))
    humidity[0] = -1.0e-9                         # a packed negative: max(q, qmin) holds
    concentration = {}
    for name in G.fields():
        values = rng.lognormal(-2.0, 2.0, (64, ny, nx)) * np.exp(-np.arange(64) / 12.0)[:, None, None]
        values[rng.uniform(size=values.shape) < 0.05] = 0.0
        concentration[name] = values.astype(np.float32)
    return G.LeadFields(concentration, ps, PRESSURES.copy(), temperature.astype(np.float32), PRESSURES.copy(),
                        humidity.astype(np.float32))


TARGETS = [110000., 100000., 97500., 92500., 85000., 70000., 50000., 30000., 10000., 5000., 1000., 100., 10., 1.]


def test_conversion_matches_the_independent_column_computation():
    lead = synthetic_lead()
    got = G.mixing_ratios(lead, TARGETS)
    want = reference(lead, TARGETS)
    total = equal = 0
    worst = 0
    for name in G.fields():
        n, e, u = compare_words(got[name], want[name])
        total, equal, worst = total + n, equal + e, max(worst, u)
        np.testing.assert_allclose(got[name], want[name], rtol=1e-12, atol=0)
    # Every written word (float32) equal: 2026-12-24, 10,080 of 10,080 on four seeds of 8 x 9 columns.
    assert equal == total, (equal, total, worst)


def test_layer_pressure_and_density_are_upps():
    table = G.load_table()
    ps = np.array([[100000.0]])
    layers = G.full_level_pressure(ps, table["vertical_coordinate"]["ak_pa"], table["vertical_coordinate"]["bk"])
    assert layers.shape == (64, 1, 1)
    assert layers[0, 0, 0] == pytest.approx(0.5 * (100000.0 + 0.99467119 * 100000.0))
    assert layers[-1, 0, 0] == pytest.approx(0.5 * (64.247 + 20.0))
    assert np.all(np.diff(layers[:, 0, 0]) < 0)
    rho = G.air_density(np.array([90000.0]), np.array([280.0]), np.array([0.01]))
    assert rho[0] == pytest.approx(90000.0 / (287.04 * 280.0 * (1 + 0.608 * 0.01)))


def test_interpolation_holds_the_end_values_beyond_the_column():
    values = np.array([[1.0], [2.0], [4.0]])
    pressure = np.array([[100000.0], [50000.0], [10000.0]])
    out = G.log_pressure_interp(values, pressure, np.array([[120000.0], [100000.0], [70710.678], [5000.0]]))
    assert out[0, 0] == 1.0 and out[1, 0] == 1.0 and out[3, 0] == 4.0
    assert out[2, 0] == pytest.approx(1.5, rel=1e-6)
    # either source order
    flipped = G.log_pressure_interp(values[::-1], pressure[::-1], np.array([[70710.678]]))
    assert flipped[0, 0] == pytest.approx(1.5, rel=1e-6)
    with pytest.raises(G.GefsAerosolsError):
        G.log_pressure_interp(values, np.array([[1.0], [3.0], [2.0]]), np.array([[2.5]]))


# ------------------------------------------------------------------------------------------------------------------
# leads, cycles and records
# ------------------------------------------------------------------------------------------------------------------
def test_leads_and_cycle():
    cycle = datetime(2026, 12, 22, 0)
    assert G.leads_for(cycle, datetime(2026, 12, 22, 3)) == (3, 3, 0.0)
    first, second, weight = G.leads_for(cycle, datetime(2026, 12, 22, 4))
    assert (first, second) == (3, 6) and weight == pytest.approx(1 / 3)
    with pytest.raises(G.GefsAerosolsError):
        G.leads_for(cycle, datetime(2026, 12, 27, 1))      # past f120
    published = {"2026122206"}
    chosen = G.choose_cycle(datetime(2026, 12, 22, 7), datetime(2026, 12, 22, 13),
                            exists=lambda url: any(f"gefs.{c[:8]}/{c[8:]}/" in url for c in published))
    assert chosen == datetime(2026, 12, 22, 6)
    published = {"2026122200"}                            # the 06Z run not posted yet: the one before
    chosen = G.choose_cycle(datetime(2026, 12, 22, 7), datetime(2026, 12, 22, 13),
                            exists=lambda url: any(f"gefs.{c[:8]}/{c[8:]}/" in url for c in published))
    assert chosen == datetime(2026, 12, 22, 0)
    with pytest.raises(G.GefsAerosolsError):
        G.choose_cycle(datetime(2026, 12, 22, 7), datetime(2026, 12, 22, 13), exists=lambda url: False)
    assert G.object_url("chem", cycle, 3).endswith(
        "gefs.20261222/00/chem/pgrb2ap5/gefs.chem.t00z.a3d_0p50.f003.grib2")


#: Lines of the live gefs.20261222/00 a3d_0p50 f003 .idx (layer 1, and the first record of layer 2).
IDX = """1:0:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=2e-07,<2e-06:
2:42427:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=2e-06,<3.6e-06:
3:79275:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=3.6e-06,<6e-06:
4:110158:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=6e-06,<1.2e-05:
5:129886:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=1.2e-05,<2e-05:
6:141086:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Sea salt dry:aerosol_size >=6e-08,<2e-07:
7:471847:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Sea salt dry:aerosol_size >=2e-07,<1e-06:
8:792294:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Sea salt dry:aerosol_size >=1e-06,<3e-06:
9:1112079:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Sea salt dry:aerosol_size >=3e-06,<1e-05:
10:1408831:d=2026122200:PMTC:1 hybrid level:3 hour fcst:aerosol=Sea salt dry:aerosol_size >=1e-05,<2e-05:
11:1650313:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Sulphate dry:aerosol_size =1.39e-07:
12:1882079:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Particulate organic matter hydrophobic dry:aerosol_size =4.24e-08:
13:1946470:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Particulate organic matter hydrophilic dry:aerosol_size =4.24e-08:
14:2118556:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Black carbon hydrophobic dry:aerosol_size =2.36e-08:
15:2209176:d=2026122200:PMTF:1 hybrid level:3 hour fcst:aerosol=Black carbon hydrophilic dry:aerosol_size =2.36e-08:
16:2434155:d=2026122200:PMTF:2 hybrid level:3 hour fcst:aerosol=Dust dry:aerosol_size >=2e-07,<2e-06:
"""


def test_each_species_selects_its_own_records():
    from woof.record_index import select_ncep, validate_declaration

    wanted = {"DUST1": [(0, 42427), (2434155, 100)], "DUST2": [(42427, 79275 - 42427)],
              "DUST3": [(79275, 110158 - 79275)], "DUST4": [(110158, 129886 - 110158)],
              "DUST5": [(129886, 141086 - 129886)], "SULPH": [(1650313, 1882079 - 1650313)],
              "OMHO": [(1882079, 1946470 - 1882079)], "OMHI": [(1946470, 2118556 - 1946470)],
              "BCHO": [(2118556, 2209176 - 2118556)], "BCHI": [(2209176, 2434155 - 2209176)]}
    for name, declaration in G.declarations().items():
        if declaration["object"] != "chem":
            continue
        validate_declaration({"format": "ncep-idx", "select": declaration["select"]}, name)
        ranges, _ = select_ncep(IDX.encode(), declaration["select"], 2434255)
        assert list(ranges) == wanted[name.removesuffix(".grib2")], name
    # A two-part entry still selects by VAR and LEVEL alone (every existing row).
    ranges, _ = select_ncep(IDX.encode(), [["PMTC", "1 hybrid level"]], 2434255)
    assert len(ranges) == 6


# ------------------------------------------------------------------------------------------------------------------
# attaching to an intermediate
# ------------------------------------------------------------------------------------------------------------------
GRID = LatLonTarget(south=30.0, west=-100.0, dlat=1.0, dlon=1.0, nx=4, ny=3)


def write_met(path: Path, endian=">", levels=(100000.0, 50000.0), extra=()):
    with path.open("wb") as handle:
        for name, level in [("TT", 200100.0), *[("TT", lv) for lv in levels], *[("GHT", lv) for lv in levels], *extra]:
            handle.write(wps_record_bytes(hdate="2026-12-22_04:00:00", xfcst=4.0, map_source="test", field_name=name,
                                          units="K", description="test", level=level, target=GRID,
                                          values=np.full((GRID.ny, GRID.nx), 250.0, np.float32), endian=endian))


def fake_source(tmp_path, times):
    leads = {3: synthetic_lead(3, 4, seed=3), 6: synthetic_lead(3, 4, seed=6)}
    crop = G.Crop((2, 1, 0), (0, 1, 2, 3), 29.0, -101.0)
    calls = []

    def fetch(cycle, lead, root=None, progress=None):
        calls.append(lead)
        return {"x": {"url": f"https://example/f{lead:03d}"}}

    def decode(files, work, lat, lon):
        lead = int(next(iter(files.values()))["url"][-3:])
        return leads[lead], crop

    source = G.GefsAerosolSource(mesh=tmp_path / "mesh.nc", times=times, work=tmp_path / "work",
                                 exists=lambda url: "gefs.20261222/00/" in url, fetch=fetch, decode=decode)
    source._mesh = (np.zeros(1), np.zeros(1))
    return source, leads, crop, calls


@pytest.mark.parametrize("endian", [">", "<"])
def test_attach_appends_every_species_on_the_intermediates_levels(tmp_path, endian):
    met = tmp_path / "MET:2026-12-22_04"
    write_met(met, endian)
    source, leads, crop, calls = fake_source(tmp_path, ["2026-12-22_04:00:00", "2026-12-22_05:00:00"])
    out = source.attach("2026-12-22_04:00:00", met)
    assert out != met and out.read_bytes()[:met.stat().st_size] == met.read_bytes()
    assert sorted(set(calls)) == [3, 6] and source.cycle == datetime(2026, 12, 22, 0)
    levels = [100000.0, 50000.0]
    early, late = G.mixing_ratios(leads[3], levels), G.mixing_ratios(leads[6], levels)
    seen = {}
    with WpsIntermediateReader(out) as reader:
        assert reader.endian == endian
        for record in reader.iter_fields():
            if record.field in G.fields():
                assert record.map_source.strip() == G.MAP_SOURCE and "WOOF" in record.description
                assert record.units.strip() == G.UNITS and record.valid_time.startswith("2026-12-22_04:00:00")
                assert (record.nx, record.ny) == (crop.nx, crop.ny)
                assert record.projection.start_latitude == pytest.approx(crop.south)
                seen[(record.field, record.level)] = record.values
    assert set(seen) == {(name, level) for name in G.fields() for level in levels}
    for name in G.fields():
        for k, level in enumerate(levels):
            blend = (2.0 / 3.0) * early[name][k] + (1.0 / 3.0) * late[name][k]     # 04Z: one third of 03Z->06Z
            got = np.asarray(seen[(name, level)])
            got = got if got.shape == blend.shape else got.T
            np.testing.assert_array_equal(got, blend.astype(np.float32))
    record = source.receipt()
    assert "WOOF" in record["by"] and "not the RRFS fork" in record["by"]
    assert record["intermediates"][0]["leads"] == [3, 6] and record["cycle"] == "2026-12-22T00Z"


def test_an_intermediate_with_the_fields_is_used_and_a_partial_one_refused(tmp_path):
    whole = tmp_path / "MET:whole"
    write_met(whole, extra=[(name, 100000.0) for name in G.fields()])
    source, *_ = fake_source(tmp_path, ["2026-12-22_04:00:00"])
    assert source.attach("2026-12-22_04:00:00", whole) == whole
    assert source.receipt()["intermediates"][0]["fields"] == "the intermediate's own"
    partial = tmp_path / "MET:partial"
    write_met(partial, extra=[("SULPH", 100000.0)])
    with pytest.raises(G.GefsAerosolsError, match="SULPH but not"):
        source.attach("2026-12-22_04:00:00", partial)
    native = tmp_path / "MET:native"
    write_met(native, extra=[("PRES", 1.0)])
    with pytest.raises(G.GefsAerosolsError, match="not on isobaric levels"):
        source.attach("2026-12-22_04:00:00", native)


def test_crop_covers_the_mesh_and_wraps_at_greenwich():
    latitude = 90.0 - 0.5 * np.arange(361)
    longitude = 0.5 * np.arange(720)
    crop = G.crop_for(np.array([50.0, 55.0]), np.array([-5.0, 3.0]), latitude, longitude)
    assert crop.west == pytest.approx(-5.0 - 0.5 * G.MARGIN_CELLS)
    lons = [longitude[i] for i in crop.columns]
    assert 355.0 in lons and 3.0 in lons and 0.0 in lons
    covered = np.array([crop.west + 0.5 * k for k in range(crop.nx)])
    assert covered.min() < -5.0 and covered.max() > 3.0
    rows = [latitude[j] for j in crop.rows_north_first]
    assert rows == sorted(rows, reverse=True) and min(rows) < 50.0 and max(rows) > 55.0
    assert crop.south == min(rows)


# ------------------------------------------------------------------------------------------------------------------
# doors and defaults
# ------------------------------------------------------------------------------------------------------------------
def test_regional_and_country_take_the_opt_in_and_refuse_it_without_a_producer():
    from woof.hex import country_door, regional_door

    for module in (regional_door, country_door):
        assert "add_aerosol_inputs_argument" in Path(module.__file__).read_text()
    cs.require_aerosol_producer(None, None)
    cs.require_aerosol_producer("rrfs-a", None)
    with pytest.raises(cs.RrfsInitError, match="needs an init producer"):
        cs.require_aerosol_producer("gefs-aerosols", None)
    assert cs.gefs_aerosol_source({"name": "default"}, mesh=Path("/x"), times=[], work=Path("/x")) is None


def test_reuse_follows_the_aerosol_choice(tmp_path):
    from woof.hex.regional_door import _aerosol_inputs_made

    receipt = tmp_path / "lbc-door-receipt.json"
    plain, opted = argparse.Namespace(aerosol_inputs=None), argparse.Namespace(aerosol_inputs="gefs-aerosols")
    assert _aerosol_inputs_made(receipt, plain) and not _aerosol_inputs_made(receipt, opted)
    receipt.write_text(json.dumps({"boundary_recipe": {"name": "default"}}))
    assert _aerosol_inputs_made(receipt, plain) and not _aerosol_inputs_made(receipt, opted)
    receipt.write_text(json.dumps({"aerosol_inputs": {"name": "gefs-aerosols"}}))
    assert _aerosol_inputs_made(receipt, opted) and not _aerosol_inputs_made(receipt, plain)


def test_default_record_bytes_are_unchanged():
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    common = dict(hdate="2026-12-22_00:00:00", xfcst=0.0, map_source="m", field_name="TT", units="K",
                  description="d", level=100000.0, target=GRID, values=values)
    plain = wps_record_bytes(**common)
    assert plain == wps_record_bytes(**common, endian=">")
    assert struct.unpack(">i", plain[:4])[0] == 4
    assert struct.unpack("<i", wps_record_bytes(**common, endian="<")[:4])[0] == 4


# ------------------------------------------------------------------------------------------------------------------
# a real lead (network)
# ------------------------------------------------------------------------------------------------------------------
@pytest.mark.network
@pytest.mark.skipif(os.environ.get("WOOF_NETWORK_TESTS") != "1", reason="live GEFS download: WOOF_NETWORK_TESTS=1")
def test_real_lead_against_the_independent_computation(tmp_path):
    """2026-12-22 00Z f003 (NOAA keeps the GEFS archive): ten species, 64 layers, cropped over the US southern
    plains, converted by the module and by the column loops above, every written word compared."""
    root = Path(os.environ.get("WOOF_GEFS_AEROSOLS_TEST_CACHE") or tmp_path / "cache")
    files = G.fetch_lead(datetime(2026, 12, 22, 0), 3, root=root)
    assert all(item["messages"] == 64 for name, item in files.items() if not name.startswith("atmos"))
    lead, crop = G.decode_lead(files, tmp_path / "decode", np.array([30.0, 38.0]), np.array([-104.0, -94.0]))
    assert lead.temperature_levels.tolist() == PRESSURES.tolist()
    assert lead.humidity_levels.tolist() == PRESSURES.tolist()
    assert (crop.ny, crop.nx) == lead.surface_pressure.shape
    targets = [100000., 92500., 85000., 70000., 50000., 30000., 20000., 10000., 5000., 1000.]
    got = G.mixing_ratios(lead, targets)
    want = reference(lead, targets)
    total = equal = worst = 0
    for name in G.fields():
        n, e, u = compare_words(got[name], want[name])
        total, equal, worst = total + n, equal + e, max(worst, u)
        assert np.all(np.isfinite(got[name])) and got[name].min() >= 0.0
    print(f"real lead: {equal}/{total} float32 words equal, largest difference {worst} ulp")
    # 2026-12-24 on aero: 81,000 of 81,000 words equal.
    assert equal == total, (equal, total, worst)


@pytest.mark.parametrize("producer", sorted(cs.load_producers()["producers"]))
def test_the_opt_in_start_declares_its_smoke_and_dust_and_the_default_does_not(producer):
    row = cs.load_producers()["producers"][producer]
    p = Path("/nonexistent")

    def prepare(chosen):
        return cs.case7_jobs(chosen, static=p, met=p, start_time="2026-12-22_00:00:00", nfglevels=40,
                             nfgsoillevels=9, artifact=p, out=p, levels_file=p, aerosols=p, regional=True)[0]["config"]

    plain = prepare(row)
    names = [item["name"] for item in plain["variables"]]
    assert not {"smoke_fine", "dust_fine", "dust_coarse"} & set(names)
    assert prepare(cs.aerosol_inputs(row, "rrfs-a")[0]) == plain
    opted = [item["name"] for item in prepare(cs.aerosol_inputs(row, "gefs-aerosols")[0])["variables"]]
    assert opted[:len(names)] == names and opted[len(names):] == ["smoke_fine", "dust_fine", "dust_coarse"]


def test_a_boundary_series_keeps_its_inits_cycle(tmp_path):
    receipt = tmp_path / "init.nc.provenance.json"
    receipt.write_text(json.dumps({"aerosol_inputs": {"name": "gefs-aerosols",
                                                      "conversion": {"cycle": "2026-12-22T00Z"}}}))
    assert G.receipt_cycle(receipt) == datetime(2026, 12, 22, 0)
    assert G.receipt_cycle(tmp_path / "absent.json") is None
    everything = G.GefsAerosolSource(mesh=tmp_path, times=[], work=tmp_path, exists=lambda url: True,
                                     pinned_cycle=datetime(2026, 12, 22, 0))
    # the 06Z run is published too, but the init's 00Z run still covers 07-13Z: it is kept
    assert everything._pinned(datetime(2026, 12, 22, 7), datetime(2026, 12, 22, 13)) == datetime(2026, 12, 22, 0)
    late = G.GefsAerosolSource(mesh=tmp_path, times=[], work=tmp_path, exists=lambda url: True,
                               pinned_cycle=datetime(2026, 12, 22, 12))
    assert late._pinned(datetime(2026, 12, 22, 7), datetime(2026, 12, 22, 13)) is None


def test_rrfs_a_reuses_a_default_series(tmp_path):
    from woof.hex.regional_door import _aerosol_inputs_made

    receipt = tmp_path / "lbc-door-receipt.json"
    receipt.write_text("{}")
    assert _aerosol_inputs_made(receipt, argparse.Namespace(aerosol_inputs="rrfs-a"))
