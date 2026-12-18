"""GOES GLM lightning over any area for the 4dvar engine (fork; "RDA anywhere", item A7)."""
from __future__ import annotations

import datetime as dt
import math
from unittest import mock

import numpy as np
import pytest

from woof_rda import area as rda_area
from woof_rda import cli, coverage
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import MissingDataError, RefusedInputError
from woof_rda.obs import glm, mtg

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 10, 18, 0, tzinfo=UTC)
BOX = (-60.0, -50.0, -30.0, -20.0)
T_SCALE = 0.00038147560553625226
A_SCALE = 152601.859375


class _Arr:
    """A zarr-like 1-D array: shape, chunks, attrs, slicing."""

    def __init__(self, a, chunk=2, **attrs):
        self.a = np.asarray(a)
        self.shape = self.a.shape
        self.chunks = (chunk,)
        self.attrs = attrs

    def __getitem__(self, k):
        return self.a[k]


class _Group(dict):
    def __init__(self, arrays, attrs=None):
        super().__init__(arrays)
        self.attrs = attrs or {}


class _Root:
    def __init__(self, groups):
        self._g = groups

    def groups(self):
        return iter(self._g.items())


def _raw_offset(seconds):
    """LCFA's packing of a flash time offset: unsigned 16-bit, scale and -5 s offset, stored as int16."""
    return np.round((np.asarray(seconds, np.float64) + 5.0) / T_SCALE).astype(np.uint16).view(np.int16)


def _lcfa_group(rows, file_starts, attrs=None):
    """rows: (file, offset_s, lat, lon, area_km2, quality); file_starts: datetimes of each LCFA file."""
    ref = np.array([int(t.timestamp()) * 10 ** 9 for t in file_starts], np.int64)
    area_raw = np.round(np.array([r[4] for r in rows]) * 1e6 / A_SCALE).astype(np.uint16).view(np.int16)
    return _Group({
        "time_offset_reference": _Arr(ref),
        "flash_file_index": _Arr(np.array([r[0] for r in rows], np.int32)),
        "flash_time_offset_of_first_event": _Arr(_raw_offset([r[1] for r in rows]), scale_factor=T_SCALE,
                                                 add_offset=-5.0, _Unsigned="true", units="s"),
        "flash_lat": _Arr(np.array([r[2] for r in rows], np.float32)),
        "flash_lon": _Arr(np.array([r[3] for r in rows], np.float32)),
        "flash_area": _Arr(area_raw, scale_factor=A_SCALE, add_offset=0.0, _Unsigned="true", units="m2",
                           _FillValue=-1),
        "flash_quality_flag": _Arr(np.array([r[5] for r in rows], np.int16), _Unsigned="true", _FillValue=-1),
    }, attrs)


def _files(start, n, step_s=20):
    return [start + dt.timedelta(seconds=step_s * i) for i in range(n)]


def _south_america_group():
    """Four LCFA files around 17:10Z and one on another day; flashes inside and outside the box and window."""
    starts = _files(dt.datetime(2026, 12, 10, 17, 10, tzinfo=UTC), 4) + [dt.datetime(2026, 12, 9, 17, 10,
                                                                                    tzinfo=UTC)]
    rows = [
        (0, 1.0, -25.0, -55.0, 300.0, 0),
        (0, 19.5, -25.0, -55.0, 1200.0, 0),       # area > 1000 km2: past int16, so it must be read unsigned
        (1, -3.0, -25.1, -55.1, 100.0, 0),        # negative offset (flash began before its file)
        (1, 2.0, -25.0, -55.0, 100.0, 3),         # degraded quality: dropped
        (2, 2.0, -10.0, -55.0, 100.0, 0),         # north of the box
        (3, 2.0, -25.0, -65.0, 100.0, 0),         # west of the box
        (4, 2.0, -25.0, -55.0, 100.0, 0),         # another day
    ]
    return _lcfa_group(rows, starts)


def test_decode_reads_unsigned_scaled_and_fill():
    arr = _Arr(np.array([-1, 0, -32768], np.int16), scale_factor=2.0, add_offset=1.0, _Unsigned="true",
               _FillValue=-1)
    out = glm._decode(arr, arr[:])
    assert np.isnan(out[0]) and out[1] == 1.0 and out[2] == 32768 * 2.0 + 1.0
    off = glm._decode(_Arr([], scale_factor=T_SCALE, add_offset=-5.0, _Unsigned="true"), _raw_offset([-3.0, 19.5]))
    assert off == pytest.approx([-3.0, 19.5], abs=T_SCALE)
    assert glm._area_km2(_Arr([], units="km2"), np.array([5.0]))[0] == 5.0
    for fill in (65535, -1.0):           # a fill stored as its unsigned value or as a float is masked too
        assert np.isnan(glm._decode(_Arr([], _Unsigned="true", _FillValue=fill), np.array([-1], np.int16))[0])
    with pytest.raises(MissingDataError, match="units"):
        glm._area_km2(_Arr([], units="pixels"), np.array([5.0]))


def test_read_glm_flashes_selects_window_box_and_quality():
    g = _south_america_group()
    f = glm.read_glm_flashes(dt.datetime(2026, 12, 10, 17, 0, tzinfo=UTC), dt.datetime(2026, 12, 10, 18, 0,
                                                                                     tzinfo=UTC), BOX, [g])
    assert f["n_files"] == 4 and len(f["time"]) == 3
    base = dt.datetime(2026, 12, 10, 17, 10, tzinfo=UTC).timestamp()
    assert f["time"] == pytest.approx([base + 1.0, base + 17.0, base + 19.5], abs=1e-3)
    assert sorted(f["footprint_km2"].round(0)) == [100.0, 300.0, 1200.0]
    # a window starting after the first flash drops it, and one with no file in it reads nothing
    f = glm.read_glm_flashes(dt.datetime(2026, 12, 10, 17, 10, 10, tzinfo=UTC),
                             dt.datetime(2026, 12, 10, 18, 0, tzinfo=UTC), BOX, [g])
    assert len(f["time"]) == 2
    f = glm.read_glm_flashes(dt.datetime(2026, 12, 11, 0, 0, tzinfo=UTC), dt.datetime(2026, 12, 11, 1, 0, tzinfo=UTC),
                             BOX, [g])
    assert f["n_files"] == 0 and len(f["time"]) == 0
    # the same flashes in two groups (a rewritten partition) count once
    f = glm.read_glm_flashes(dt.datetime(2026, 12, 10, 17, 0, tzinfo=UTC), dt.datetime(2026, 12, 10, 18, 0,
                                                                                     tzinfo=UTC), BOX, [g, g])
    assert f["n_files"] == 8 and len(f["time"]) == 3


def test_read_glm_flashes_across_the_dateline():
    starts = _files(dt.datetime(2026, 12, 10, 17, 10, tzinfo=UTC), 1)
    g = _lcfa_group([(0, 1.0, -18.0, 179.5, 100.0, 0), (0, 2.0, -18.0, -179.5, 100.0, 0),
                     (0, 3.0, -18.0, 170.0, 100.0, 0)], starts)
    f = glm.read_glm_flashes(dt.datetime(2026, 12, 10, 17, 0, tzinfo=UTC), dt.datetime(2026, 12, 10, 18, 0,
                                                                                     tzinfo=UTC),
                             (175.0, 185.0, -20.0, -15.0), [g])
    assert sorted(f["lon"]) == pytest.approx([179.5, 180.5])
    lat_c, lon_c = mtg.fed_grid((175.0, 185.0, -20.0, -15.0))
    fed = mtg.flash_extent_density(f, np.array([dt.datetime(2026, 12, 10, 17, 10, tzinfo=UTC).timestamp()]),
                                   lat_c, lon_c)
    assert int((fed > 0).sum()) >= 2


def test_groups_follow_the_partitions_written():
    t_a, t_b = dt.datetime(2026, 12, 10, 17, 0, tzinfo=UTC), dt.datetime(2026, 12, 10, 18, 5, tzinfo=UTC)
    assert glm.partitions(t_a, t_b) == ["2026-12-10T12", "2026-12-10T18"]
    root = _Root({"glm_lcfa": _Group({}, {"partitions_written": ["2026-12-10T12#1"]}),
                  "glm_lcfa_15012025": _Group({}, {"partitions_written": ["2025-01-15T12"]}),
                  "glm_lcfa_x": _Group({}),                   # says nothing: read
                  "glm_lcfa_y": _Group({}, {"partitions_written": "2026-12-10T18"}),   # one string
                  "dmw_f_c14": _Group({}, {"partitions_written": ["2026-12-10T12"]})})
    got = glm._groups_for(root, t_a, t_b)
    assert len(got) == 3 and root._g["glm_lcfa"] in got and root._g["glm_lcfa_x"] in got


def _first(spec):
    return [g.key for _, g in glm.rank(rda_area.parse(spec))]


def test_rank_picks_the_nearest_nadir_glm_and_refuses_by_name():
    assert _first("circle:-34.6,-58.4,300") == ["goes-east"]
    assert _first("circle:21.3,-157.9,300") == ["goes-west"]
    assert _first("circle:30.0,-105.0,300") == ["goes-east", "goes-west"]
    assert _first("circle:35.7,139.7,300") == []
    with pytest.raises(MissingDataError, match="FY-4's LMI"):
        glm.build_glm(T0, (139.0, 140.0, 35.0, 36.0), 60, None, area=rda_area.parse("circle:35.7,139.7,300"))
    with pytest.raises(MissingDataError, match="build-mtg li"):
        glm.build_glm(T0, (3.0, 4.0, 6.0, 7.0), 60, None, area=rda_area.parse("box:3,4,6,7"))
    with pytest.raises(MissingDataError, match="polar"):
        glm.build_glm(T0, (-180.0, 180.0, 80.0, 90.0), 60, None, area=rda_area.parse("cap:N,80"))
    with pytest.raises(RefusedInputError):
        glm.glm("fy-4")


def test_satellite_follows_the_date():
    east, west = glm.glm("goes-east"), glm.glm("goes-west")
    assert (glm.satellite_number(east, T0), glm.satellite_number(west, T0)) == (19, 18)
    old = dt.datetime(2022, 6, 1, tzinfo=UTC)
    assert (glm.satellite_number(east, old), glm.satellite_number(west, old)) == (16, 17)


def test_build_glm_writes_the_engine_schema_and_the_engine_reads_it(tmp_path):
    opened = []

    def opener(sat, a, b):
        opened.append(sat)
        return [_south_america_group()]

    area = rda_area.parse("box:-60,-50,-30,-20")
    out = glm.build_glm(T0, BOX, 60, tmp_path, area=area, opener=opener)
    assert opened == [19] and out.name == "goes19_glm_fed_20261210T1800Z.npz"
    d = np.load(out)
    assert d["fed_5min_10km"].shape == (len(d["bin_start_epoch"]), len(d["lat_centers"]), len(d["lon_centers"]))
    assert d["bin_start_epoch"][0] == (T0 - dt.timedelta(hours=1)).timestamp() and len(d["bin_start_epoch"]) == 13
    assert int(d["n_flashes"]) == 3 and int(d["n_files"]) == 4 and str(d["satellite"]) == "goes19"
    b = int(np.searchsorted(d["bin_start_epoch"], dt.datetime(2026, 12, 10, 17, 10, tzinfo=UTC).timestamp()))
    assert d["fed_5min_10km"][b].max() == 2.0          # the two flashes at one centroid light its cell twice
    # the 1200 km2 flash lights a ~20 km radius disc: more cells than the 100 and 300 km2 ones
    assert int((d["fed_5min_10km"][b] > 0).sum()) > 5 and float(d["fed_5min_10km"].sum()) > 3.0
    # a recipe without MTG LI reads every GLM file (upstream 1.2.5); an MTG LI recipe reads it when no MTG LI file is
    # there
    assert R._lightning_files(tmp_path, {}) == [out]
    assert R._lightning_files(tmp_path, {"mtg_li_lightning": True, "goes_glm_lightning": False}) == [out]
    li = mtg.build_li(T0, BOX, 60, tmp_path, group={
        "time_coverage_start": _Arr([]), "time_coverage_end": _Arr([]), "flash_file_index": _Arr([])})
    assert R._lightning_files(tmp_path, {"mtg_li_lightning": True}) == [li]
    assert R._lightning_files(tmp_path, {}) == [out]
    # the empty-window guard counts it as observations
    assert cli._npz_rows(out, T0.timestamp()) > 0


def test_build_glm_falls_back_to_the_next_glm_and_names_each_failure(tmp_path):
    def opener(sat, a, b):
        if sat == 19:
            return []
        return [_south_america_group()]

    area = rda_area.parse("circle:30.0,-105.0,300")
    out = glm.build_glm(T0, BOX, 60, tmp_path, area=area, opener=opener)
    assert out.name.startswith("goes18_glm_fed_")
    with pytest.raises(MissingDataError, match=r"GOES-East GLM \(goes19, zenith .*GOES-West GLM \(goes18"):
        glm.build_glm(T0, BOX, 60, tmp_path, area=area, opener=lambda sat, a, b: [])
    late = dt.datetime(2027, 1, 1, tzinfo=UTC)
    with pytest.raises(MissingDataError, match="no glm goes19 LCFA file"):
        glm.build_glm(late, BOX, 60, tmp_path, satellite="goes-east", opener=lambda sat, a, b: [_south_america_group()])


def test_cli_builds_from_an_area(tmp_path, capsys):
    root = _Root({"glm_lcfa": _south_america_group()})
    with mock.patch.object(glm, "_open_points", return_value=root):
        rc = cli.main(["build-glm", "--t0", "2026-12-10T18:00Z", "--area", "box:-60,-50,-30,-20",
                       "--out-dir", str(tmp_path)])
    assert rc == 0 and (tmp_path / "goes19_glm_fed_20261210T1800Z.npz").is_file()
    assert cli.main(["build-glm", "--t0", "2026-12-10T18:00Z", "--area", "circle:35.7,139.7,300",
                     "--out-dir", str(tmp_path)]) != 0
    assert "FY-4" in capsys.readouterr().err
    assert cli.main(["--help"]) == 0 and "build-glm" in capsys.readouterr().out


def _row(rep, name):
    return next(r for r in rep["satellite"] if r["sensor"] == name)


def test_coverage_names_build_glm_and_lmi():
    sa = coverage.report(rda_area.parse("circle:-25.0,-55.0,300"))
    east = _row(sa, "GOES-East GLM lightning")
    assert east["status"] == "available" and east["builder"] == "woof rda build-glm"
    assert _row(sa, "GOES-West GLM lightning")["status"] == "not seen"
    assert "missing" not in sa
    tokyo = coverage.report(rda_area.parse("circle:35.7,139.7,300"))
    assert _row(tokyo, "FY-4 LMI lightning")["status"].startswith("seen; no store")
    assert tokyo["missing"] == ["no geostationary lightning sensor sees this area"]
    # GLM's limit is its field of view, not the imagers' limb: 60 degrees off its sub-point is outside it
    assert coverage.satellite_zenith_deg(0.0, -75.2 + 62.0, -75.2) > glm.GLM_MAX_ZENITH_DEG
    assert _row(coverage.report(rda_area.parse("circle:0.0,-13.2,100")), "GOES-East GLM lightning")["status"] \
        == "not seen"
    assert math.isclose(glm.GLM_MAX_ZENITH_DEG, 66.9)
