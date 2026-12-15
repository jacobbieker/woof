"""The ifs-0p1 pressure ladder reaches above every model lid the RDA runs use (no start extrapolates above it).

Measured 2026-12-15 on the GCS mirror's 0 h indexes of every 0.1-degree cycle (tools/probe_ifs_open_data_top.py):
14 levels, 1000 to 10 hPa.  The 0.25-degree ifs ladder topped at 50 hPa until about 2026-05, which is why its row
(and not this one) has the ifs-gfs-top companion.
"""
import json

from tools.probe_ifs_open_data_top import TOPS_M, ladder_covers, standard_pressure_hpa

LADDER_0P1 = [10, 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LADDER_0P25_2025 = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]


def test_standard_pressure_at_the_lids():
    assert abs(standard_pressure_hpa(11000.0) - 226.3) < 0.5
    assert abs(standard_pressure_hpa(20000.0) - 54.7) < 0.5
    assert 21.0 < standard_pressure_hpa(25878.7) < 23.0
    assert 11.0 < standard_pressure_hpa(30000.0) < 13.0


def test_the_0p1_ladder_covers_every_lid_and_the_50_hpa_ladder_covers_none():
    for name, top in TOPS_M.items():
        assert ladder_covers(LADDER_0P1, top), name
        assert not ladder_covers(LADDER_0P25_2025, top), name
    assert not ladder_covers([], 25878.7)


def test_the_row_says_the_ladder_reaches_10_hpa():
    from woof.hex.init_sources import load_table, resolve_source

    row = resolve_source(load_table(), "ifs-0p1")
    assert any("1000 to 10 hPa" in limit for limit in row["limits"])
    assert "upper_air_donor" not in row
    assert "upper_air_donor" in resolve_source(load_table(), "ifs-gfs-top")
