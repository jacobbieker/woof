"""woof.obs.lightning_calibration: GLM flashes against NCEI's NLDN tiles, and the fitted scale's use.

Offline: NCEI's tile rule (its own example), the tile file's format, the
LCFA reader on a small file in GLM's layout (packed first-event offsets,
quality flags), the pooled block fit on synthetic counts with a known ratio,
and the refusals (days only one side covers, a product with no fit).  The
live smoke reads one public LCFA file and one NCEI monthly tile file.
"""

from __future__ import annotations

import gzip
import os
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from woof.obs import lightning_calibration as lc


def test_tiles_follow_nceis_own_example():
    # SWDI: -95.45,36.88 is the tile -95.4500 to -95.5499 by 36.85 to 36.9499
    assert lc.tile_index([-95.45, 36.88, -95.4499, 0.04, -0.05]).tolist() == [-955, 369, -954, 0, -1]


def test_nldn_tile_files_are_read_and_checked(tmp_path):
    text = ("#This file contains the count of Vaisala NLDN lightning strikes within a 0.1 degree grid cell\n"
            "#ZDAY,CENTERLON,CENTERLAT,TOTAL_COUNT\n"
            "20260619,-96,37.6,4\n20260619,-95.1,37.6,2\n20260620,-95.1,37.6,9\n")
    path = tmp_path / "nldn-tiles-202606.csv.gz"
    path.write_bytes(gzip.compress(text.encode()))
    tiles = lc.read_nldn_tiles(path, days=[20260619])
    assert tiles.day.tolist() == [20260619, 20260619] and tiles.lon.tolist() == [-960, -951]
    assert tiles.total() == 6.0
    (tmp_path / "bad.csv").write_text("#ZDAY,LON,LAT,N\n20260619,-96,37.6,4\n")
    with pytest.raises(ValueError, match="expected the header"):
        lc.read_nldn_tiles(tmp_path / "bad.csv")


def test_glm_lcfa_keeps_good_flashes_on_their_first_event_day(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    path = tmp_path / "OR_GLM-L2-LCFA_G19_s20261702359400.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("number_of_flashes", 4)
        for name in ("flash_lat", "flash_lon"):
            ds.createVariable(name, "f4", ("number_of_flashes",))
        ds["flash_lat"][:] = [35.0, 35.0, 36.0, 37.0]
        ds["flash_lon"][:] = [-97.0, -97.0, -96.0, -95.0]
        q = ds.createVariable("flash_quality_flag", "i2", ("number_of_flashes",), fill_value=np.int16(-1))
        q[:] = [0, 0, 1, 0]
        t = ds.createVariable("flash_time_offset_of_first_event", "i2", ("number_of_flashes",))
        t.scale_factor, t.add_offset = np.float32(0.0003814756), np.float32(-5.0)
        t.units = "seconds since 2026-06-19 23:59:58.000"
        t[:] = [0.0, 4.0, 1.0, -3.0]
    lat, lon, when = lc.read_glm_lcfa(path)
    assert lat.tolist() == [35.0, 35.0, 37.0]          # the degraded flash is dropped
    tiles = lc.count_tiles(lat, lon, when)
    # 23:59:58 + 4 s crosses midnight: the second flash counts on the 20th
    assert sorted(zip(tiles.day.tolist(), tiles.count.tolist())) == [(20260619, 1.0), (20260619, 1.0),
                                                                     (20260620, 1.0)]


def _synthetic(ratio=0.3, shift=1):
    rng = np.random.default_rng(7)
    sat_rows, ground_rows = [], []
    for day in (20260619, 20260705):
        for _ in range(400):
            lon, lat = rng.integers(-1040, -760), rng.integers(260, 440)
            n = float(rng.integers(1, 40))
            sat_rows.append((day, lon, lat, n))
            # the ground network sees the same storm `shift` tiles east (a parallax-sized offset)
            ground_rows.append((day, lon + shift, lat, ratio * n))
    def tiles(rows):
        a = np.array(rows)
        return lc.merge_counts([lc.TileCounts(a[:, 0].astype(np.int64), a[:, 1].astype(np.int64),
                                              a[:, 2].astype(np.int64), a[:, 3])])
    return tiles(sat_rows), tiles(ground_rows)


def test_the_pooled_block_fit_recovers_a_known_ratio():
    box = (-105.0, 25.0, -75.0, 45.0)
    sat, ground = _synthetic(0.3, shift=0)
    fit = lc.fit_scale(sat, ground, bbox=box, block_deg=1.0, min_glm=20.0)
    assert fit["scale"] == pytest.approx(0.3, rel=1e-12) and fit["blocks_without_ground"] == 0
    # a one-tile offset: tile by tile most of it misses, 1-degree blocks keep most of it
    sat, ground = _synthetic(0.3, shift=1)
    tiles = lc.fit_scale(sat, ground, bbox=box, block_deg=0.1, min_glm=1.0)["scale"]
    blocks = lc.fit_scale(sat, ground, bbox=box, block_deg=1.0, min_glm=20.0)
    assert tiles < 0.5 * blocks["scale"] and 0.25 < blocks["scale"] <= 0.3
    fit = blocks
    assert set(fit["per_day"]) == {"20260619", "20260705"}
    assert fit["blocks"] > 0 and fit["block_ratio_quartiles"][0] <= fit["block_ratio_quartiles"][2]
    one_day = ground.select(ground.day == 20260619)
    with pytest.raises(ValueError, match="different days"):
        lc.fit_scale(sat, one_day, bbox=(-105.0, 25.0, -75.0, 45.0))
    with pytest.raises(ValueError, match="no 1.0 degree block"):
        lc.fit_scale(sat, ground, bbox=(-105.0, 25.0, -75.0, 45.0), min_glm=1e9)


def _keys(day, skip=()):
    out = []
    for n in range(4320):
        if n in skip:
            continue
        t = datetime(day.year, day.month, day.day) + timedelta(seconds=20 * n)
        out.append(f"GLM-L2-LCFA/x/OR_GLM-L2-LCFA_G19_s{t:%Y%j%H%M%S}0_e0_c0.nc")
    return out


def test_a_day_with_a_gap_in_glm_files_is_refused():
    day = date(2026, 6, 19)
    lc.check_glm_coverage(_keys(day), day)
    lc.check_glm_coverage(_keys(day, skip={100, 101}), day)          # 40 s missing: within 60 s
    with pytest.raises(ValueError, match="80 s gap after 00:33:00"):
        lc.check_glm_coverage(_keys(day, skip={100, 101, 102, 103}), day)
    with pytest.raises(ValueError, match="gap"):
        lc.check_glm_coverage(_keys(day, skip=set(range(4300, 4320))), day)   # the last 400 s


def test_the_scale_is_resolved_by_product_and_never_by_default():
    with pytest.raises(ValueError, match="mtg-li-lfl.*ground-network"):
        lc.resolve_stroke_scale("mtg-li-lfl")
    with pytest.raises(ValueError, match="no calibration"):
        lc.resolve_stroke_scale("wwlln")
    glm = lc.resolve_stroke_scale("glm")
    assert 0.0 < glm.value < 1.0 and glm.cases and min(glm.per_case) <= glm.value <= max(glm.per_case)


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("WOOF_NETWORK_TESTS") != "1",
                    reason="live network smoke; set WOOF_NETWORK_TESTS=1")
def test_live_glm_file_and_nldn_tiles(tmp_path):
    keys = lc.glm_keys(19, date(2026, 6, 19))
    assert len(keys) >= 4000
    lat, lon, when = lc.read_glm_lcfa(lc._get(f"{lc.GLM_BUCKET.format(satellite=19)}/{keys[0]}"), name=keys[0])
    assert lat.size and np.all(np.abs(lat) < 90) and str(when[0]).startswith("2026-06-1")
    path = tmp_path / "nldn-tiles-202606.csv.gz"
    path.write_bytes(lc._get(lc.NLDN_TILES_URL.format(month="202606")))
    tiles = lc.read_nldn_tiles(path, days=[20260619])
    assert tiles.total() > 100_000
