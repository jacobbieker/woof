"""Geostationary water vapour from any satellite for the 4dvar engine (fork; "RDA anywhere", item A3)."""
from __future__ import annotations

import datetime as dt
import types
from unittest import mock

import numpy as np
import pytest

from woof_rda import area as rda_area
from woof_rda import cli, coverage
from woof_rda.engines.fourdvar import runner as R
from woof_rda.errors import MissingDataError, RefusedInputError
from woof_rda.obs import geo_wv, mtg

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 11, 20, 0, 0, tzinfo=UTC)


def _first(spec):
    return [im.key for _, im in geo_wv.rank(rda_area.parse(spec))]


def test_rank_picks_the_nearest_nadir_imager():
    assert _first("circle:37.5,127.0,300")[0] == "gk2a"
    assert _first("circle:35.7,139.7,300")[0] == "himawari"
    assert _first("circle:-34.6,-58.4,300")[0] == "goes-east"
    assert _first("circle:21.3,-157.9,300")[0] == "goes-west"
    assert _first("circle:51.5,-0.1,300")[:2] == ["mtg-fci", "seviri"]
    assert _first("cap:N,80") == []


def test_satellite_of_each_family_follows_the_date():
    at = {k: geo_wv.satellite_at(geo_wv.imager(k), T0)[0] for k in geo_wv.IMAGER_KEYS}
    assert at == {"goes-east": "goes19", "goes-west": "goes18", "himawari": "himawari9", "gk2a": "gk2a",
                  "mtg-fci": "fci", "seviri": "seviri"}
    old = dt.datetime(2022, 6, 1, tzinfo=UTC)
    assert [geo_wv.satellite_at(geo_wv.imager(k), old)[0] for k in ("goes-east", "goes-west", "himawari")] == [
        "goes16", "goes17", "himawari8"]
    with pytest.raises(RefusedInputError, match="--satellite"):
        geo_wv.imager("insat")


def _grid(w, e, s, n, ny=3, nx=4):
    lons = np.linspace(w, e, nx) if w <= e else (np.linspace(w, e + 360.0, nx) + 180.0) % 360.0 - 180.0
    return np.meshgrid(np.linspace(s, n, ny), lons, indexing="ij")


def _reader(seen, fail=(), bounds=(124.0, 132.0, 33.0, 40.0)):
    lat, lon = _grid(*bounds)

    def reader(im, t0):
        tag = im.key.replace("-", "")

        def read(when, bbox, root):
            seen.append((im.key, when, bbox))
            if im.key in fail:
                raise RuntimeError(f"{im.key}: no segment covers {when:%Y-%m-%d}")
            hi, lo, win = (np.full(lat.shape, v, np.float32) for v in (235.0, 252.0, 280.0))
            win[0, 0] = 230.0
            return types.SimpleNamespace(time=when + dt.timedelta(seconds=32), lat=lat, lon=lon,
                                         values={int(im.bands[0]): hi, int(im.bands[1]): lo, int(im.bands[2]): win})
        return tag, read
    return reader


def test_build_writes_the_fci_file_format_from_the_best_imager_with_scans(tmp_path):
    seen = []
    area = rda_area.parse("box:124,132,33,40")
    out = geo_wv.build_geo_wv(T0, (124.0, 132.0, 33.0, 40.0), 30, tmp_path, area=area,
                              reader=_reader(seen, fail=("gk2a",)))
    assert out.name == "geo_wv_himawari_20261120T0000Z.npz"
    assert {k for k, _, _ in seen} == {"gk2a", "himawari"}
    d = np.load(out)
    assert str(d["satellite"]) == "himawari" and float(d["sub_lon"]) == 140.7
    assert [str(s) for s in d["slots"]] == ["23:30Z", "23:40Z", "23:50Z", "00:00Z"]
    assert d["tb_wv63"].shape == (4, 3, 4) and d["clear_sky_mask"][:, 0, 0].sum() == 0
    assert d["box_mask"].all()
    # the engine reads it when there is no FCI file, and an FCI file first when there is
    assert R._find_first(tmp_path, ("mtg_fci_wv_*.npz",)) is None and R._nearest_geo_wv(tmp_path, T0) == out
    # several satellites or cycles in one directory: the scan nearest t0 wins, not the first name
    later = T0 + dt.timedelta(hours=6)
    other = geo_wv.build_geo_wv(later, (124.0, 132.0, 33.0, 40.0), 0, tmp_path, satellite="gk2a",
                                reader=_reader([]))
    assert other.name < out.name
    assert R._nearest_geo_wv(tmp_path, T0) == out and R._nearest_geo_wv(tmp_path, later) == other
    assert "geo_wv_*.npz" in cli._AUX_OBS_GLOBS
    assert cli._npz_rows(out, T0.timestamp()) == 3


def test_seviri_scans_every_15_minutes_and_its_window_is_10_8_um(tmp_path):
    seen = []
    out = geo_wv.build_geo_wv(T0, (-5.0, 5.0, 45.0, 52.0), 30, tmp_path, satellite="seviri",
                              reader=_reader(seen, bounds=(-5.0, 5.0, 45.0, 52.0)))
    assert [w.minute for _, w, _ in seen] == [30, 45, 0]
    assert np.load(out)["tb_ir105"].shape[0] == 3 and geo_wv.imager("seviri").bands[2] == "11200"


def test_no_imager_with_scans_is_refused_naming_each(tmp_path):
    area = rda_area.parse("box:124,132,33,40")
    with pytest.raises(MissingDataError, match=r"GK-2A AMI \(gk2a, zenith [\d.]+ deg\).*Himawari AHI"):
        geo_wv.build_geo_wv(T0, (124.0, 132.0, 33.0, 40.0), 20, tmp_path, area=area,
                            reader=_reader([], fail=geo_wv.IMAGER_KEYS))
    with pytest.raises(MissingDataError, match="NO GEOSTATIONARY WATER-VAPOUR IMAGER"):
        geo_wv.build_geo_wv(T0, (-180.0, 180.0, 80.0, 90.0), 20, tmp_path, area=rda_area.parse("cap:N,80"))


def test_an_area_across_the_dateline_reads_west_greater_than_east(tmp_path):
    captured = {}

    def fake(t0, bounds, window, out_dir, **kw):
        captured.update(bounds=bounds, area=kw["area"], satellite=kw["satellite"])
        return out_dir / "x.npz"

    with mock.patch.object(geo_wv, "build_geo_wv", fake):
        assert cli.main(["build-geo-wv", "--t0", "2026-11-20T00:00Z", "--area", "box:175,-175,-20,-15",
                         "--out-dir", str(tmp_path)]) == 0
    assert captured["bounds"] == (175.0, -175.0, -20.0, -15.0) and captured["area"].crosses_dateline
    seen = []
    out = geo_wv.build_geo_wv(T0, captured["bounds"], 0, tmp_path, area=captured["area"],
                              reader=_reader(seen, bounds=(175.0, -175.0, -20.0, -15.0)))
    assert seen[0][2] == (175.0, -20.0, -175.0, -15.0)
    assert np.load(out)["box_mask"].all()
    assert seen[0][0] in ("goes-west", "himawari")


def test_cli_lists_the_command(capsys):
    assert cli.main(["no-such-command"]) != 0
    assert "build-geo-wv" in capsys.readouterr().err
    assert cli.main(["--help"]) == 0
    assert "build-geo-wv" in capsys.readouterr().out


def test_coverage_names_the_builder_for_every_imager_it_reads():
    rep = coverage.report(rda_area.parse("circle:37.5,127.0,300"))
    gk = next(r for r in rep["satellite"] if r["sensor"].startswith("GK-2A"))
    assert gk["status"] == "available" and "build-geo-wv" in gk["builder"]
    built = {r["sensor"] for r in coverage.GEO_SENSORS if r["kind"] == "wv" and r["builder"]}
    assert len(built) == len(geo_wv.IMAGERS)


def test_fci_builder_is_unchanged_through_the_shared_writer(tmp_path):
    lat, lon = _grid(9.0, 11.0, 44.0, 46.0)

    def scene(when, bbox):
        return types.SimpleNamespace(time=when.replace(tzinfo=None), lat=lat, lon=lon,
                                     values={6200: np.full(lat.shape, 240.0), 7330: np.full(lat.shape, 255.0),
                                             10400: np.full(lat.shape, 280.0)})

    out = mtg.build_fci_wv(T0, (9.0, 11.0, 44.0, 46.0), 20, tmp_path, read_scene=scene)
    d = np.load(out)
    assert out.name == "mtg_fci_wv_20261120T0000Z.npz"
    assert sorted(d.files) == sorted(["slots", "slot_epoch", "lat", "lon", "tb_wv63", "tb_wv73", "tb_ir105",
                                      "box_mask", "clear_sky_mask", "source"])
    assert str(d["source"]) == "MTG-I1 FCI L1c (bkr/geo mtg_2000m)"
