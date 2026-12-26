"""woof.hex.ugwp_oro: which runs need the GSL drag statistics, and the file layout they are written in.

The breakage these pin: an RRFS-shape run (rrfs_v2_dev) on a mesh RRFS publishes
no ugwp_oro_data.nc for stopped before its first step (2026-10-24); the
prepare stages build the file only for runs whose physics reads it.
"""
from __future__ import annotations

from woof.hex import ugwp_oro


def test_rrfs_shape_suites_read_the_statistics():
    assert ugwp_oro.suite_reads_ugwp("rrfs_v2_dev")
    assert ugwp_oro.suite_reads_ugwp("rrfs_v2_tempo_candidate")
    assert not ugwp_oro.suite_reads_ugwp("arwen_mpas_column")
    assert not ugwp_oro.suite_reads_ugwp(None)


def test_forecast_argv_spellings():
    assert ugwp_oro.forecast_args_read_ugwp(["forecast", "--forecast-arg=--physics-suite=rrfs_v2_dev"])
    assert ugwp_oro.forecast_args_read_ugwp(["forecast", "--physics-suite", "rrfs_v2_dev"])
    assert ugwp_oro.forecast_args_read_ugwp(["--physics", "config_gwdo_scheme=bl_ugwp_gwdo"])
    assert not ugwp_oro.forecast_args_read_ugwp(["--physics-suite", "rrfs_v2_dev",
                                                 "--physics", "config_gwdo_scheme=bl_ysu_gwdo"])
    assert not ugwp_oro.forecast_args_read_ugwp(["forecast", "--mesh", "x1.40962"])


def test_prepare_skips_runs_that_read_no_statistics(tmp_path):
    assert ugwp_oro.prepare_for_forecast(["forecast", "--mesh", "m"], tmp_path / "m.grid.nc") is None
    named = ["forecast", "--physics-suite", "rrfs_v2_dev", "--orographic-statistics", "x.ugwp_oro_data.nc"]
    assert ugwp_oro.prepare_for_forecast(named, tmp_path / "m.grid.nc") is None


def test_file_layout_is_rrfs_order():
    assert len(ugwp_oro.ORDER) == 20
    assert ugwp_oro.ORDER[:2] == ("var2dls", "conls") and ugwp_oro.ORDER[10:12] == ("var2dss", "conss")
    assert ugwp_oro.VARIABLES["oa3ss"] == (
        "unitless", "asymmetry of subgrid-scale orography for south-westerly flow (small-scale GWD)")
    assert ugwp_oro.default_path("/w/mesh.grid.nc", "region-ab").name == "region-ab.ugwp_oro_data.nc"


# ---------------------------------------------------------------------------
# The generator itself (rust/ugwp-oro, vendored from gpuwm-hex 0.4.14).
#
# THE BREAKAGE THIS PREVENTS: the generator shipped only in the Linux helper
# archive, so a source checkout (every Mac) had no way to make the statistics
# and a GSL drag run on any mesh RRFS publishes no file for stopped on
# "rw_hex_ugwp_oro is not installed".  The words below are the published
# gpuwm-hex 0.4.14 Linux wheel's own rw_hex_ugwp_oro (hexcore/libexec, sha256
# a1b94fd9...) on this synthetic terrain; a build from rust/ugwp-oro must
# write the same words, on every host.
# ---------------------------------------------------------------------------

import hashlib
import json
import subprocess

import numpy as np
import pytest

#: sha256 of the 20 x 24 float32 words the published 0.4.14 binary writes for SYNTHETIC_CELLS.
GOLDEN_WORDS_SHA256 = "df98bbdf71506d11a8c9d1204dac08cbb8a9a496be74e1e76b915997f4509168"

#: (lat, lon) degrees and box side (m): 3 km boxes (the ls set is the ss set), 12 km, 30 km and 60 km boxes.
SYNTHETIC_CELLS = [(lat, lon, side) for side in (3000.0, 12000.0, 30000.0, 60000.0)
                   for lat, lon in ((24.4, 4.9), (25.0, 5.6), (23.7, 3.8), (26.2, 6.4), (24.9, 2.6), (22.3, 5.0))]


def _synthetic_topo(root):
    """One WPS 30" tile (20-30N, 0-10E; every other tile absent, which WPS reads as sea) of integer terrain:
    a cone, a ridge and a ripple, so every statistic is exercised and no libm enters the heights."""
    topo = root / "topo_gmted2010_30s"
    topo.mkdir()
    (topo / "index").write_text(
        "type = continuous\nsigned = yes\nprojection = regular_ll\ndx = 0.00833333\ndy = 0.00833333\n"
        "known_x = 1.0\nknown_y = 1.0\nknown_lat = -89.99583\nknown_lon = 0.004166667\nwordsize = 2\n"
        "tile_x = 1200\ntile_y = 1200\ntile_z = 1\ntile_bdr=3\nunits=\"meters MSL\"\n")
    j, i = np.mgrid[0:1206, 0:1206].astype(np.int64)
    cone = np.maximum(0, 2400 - 3 * np.abs(i - 560) - 4 * np.abs(j - 520))
    ridge = np.maximum(0, 900 - 6 * np.abs((i + 2 * j) // 3 - 700))
    ripple = (i * 37 + j * 23 + (i * j) % 101) % 160
    height = ((cone + ridge + ripple) * (i % 400 > 40)).astype(">i2")
    (topo / "00001-01200.13201-14400").write_bytes(height.tobytes())
    return topo


def test_the_generator_writes_the_published_words(tmp_path):
    try:
        exe = ugwp_oro.binary()
    except ugwp_oro.UgwpOroError as error:
        pytest.skip(f"no rw_hex_ugwp_oro here ({error}); tools/build_hex_helpers.sh builds it")
    topo = _synthetic_topo(tmp_path)
    cells = np.asarray(SYNTHETIC_CELLS, dtype="<f8")
    with open(tmp_path / "cells.bin", "wb") as stream:
        stream.write(np.uint64(len(cells)).tobytes())
        for column in (np.radians(cells[:, 0]), np.radians(cells[:, 1]), cells[:, 2]):
            stream.write(np.ascontiguousarray(column, dtype="<f8").tobytes())
    out = tmp_path / "stats.bin"
    result = subprocess.run([str(exe), "--cells", str(tmp_path / "cells.bin"), "--topo", str(topo),
                             "--out", str(out), "--threads", "2"], capture_output=True, text=True, check=True)
    receipt = json.loads(result.stdout)
    assert receipt["variables"] == list(ugwp_oro.ORDER)
    assert receipt["cells_ls_from_ss"] == 6
    words = np.fromfile(out, dtype="<f4").reshape(20, len(cells))
    assert np.all(np.isfinite(words)) and words[0].max() > 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == GOLDEN_WORDS_SHA256
