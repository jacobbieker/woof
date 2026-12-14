"""A GFS decode failure names the undecodable file and the previous cycle."""
from datetime import datetime

from woof.gfs_direct import _gfs_decode_failure


def _bridge(tmp_path):
    script = tmp_path / "bridge"
    # Fails on the lead whose series row names a file called bad.grib2.
    script.write_text('#!/bin/sh\ngrep -q bad.grib2 "$2" && '
                      '{ echo "GRIB record 412 (TMP 500 mb): bad template" >&2; exit 2; }\nexit 0\n')
    script.chmod(0o755)
    return script


def test_the_failing_lead_is_found_and_named(tmp_path):
    records = [(0, tmp_path / "good.grib2"), (3, tmp_path / "bad.grib2"),
               (6, tmp_path / "other.grib2")]
    message = _gfs_decode_failure(
        "series failed", bridge=_bridge(tmp_path), records=records,
        cycle_time=datetime(2026, 9, 23, 6), scratch=tmp_path, environment=None)
    assert "GFS_RECORD_UNDECODABLE: cycle 2026-09-23T06" in message
    assert f"f003 file {tmp_path / 'bad.grib2'}" in message
    assert "GRIB record 412" in message
    assert "woof go CONFIG --cycle 2026-09-23T00" in message


def test_no_isolated_failure_lists_the_files(tmp_path):
    records = [(0, tmp_path / "a.grib2"), (3, tmp_path / "b.grib2")]
    message = _gfs_decode_failure(
        "merge failed", bridge=_bridge(tmp_path), records=records,
        cycle_time=datetime(2026, 9, 23, 6), scratch=tmp_path, environment=None)
    assert "no single lead fails alone" in message
    assert "a.grib2" in message and "b.grib2" in message
