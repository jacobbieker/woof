"""woof.hex.ugwp_oro: which runs need the GSL drag statistics, and the file layout they are written in.

The breakage these pin: an RRFS-shape run (rrfs_v2_dev) on a mesh RRFS publishes
no ugwp_oro_data.nc for stopped before its first step (2026-10-24); the
prepare stages build the file only for runs whose physics reads it.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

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
    assert ugwp_oro.FIELDS == ugwp_oro.ORDER + ("elvmax",)
    assert ugwp_oro.METHOD == "hex-ugwp-oro/3"
    assert ugwp_oro.ORDER[:2] == ("var2dls", "conls") and ugwp_oro.ORDER[10:12] == ("var2dss", "conss")
    assert ugwp_oro.VARIABLES["oa3ss"] == (
        "unitless", "asymmetry of subgrid-scale orography for south-westerly flow (small-scale GWD)")
    assert ugwp_oro.default_path("/w/mesh.grid.nc", "region-ab").name == "region-ab.ugwp_oro_data.nc"


# ---------------------------------------------------------------------------
# The generator itself (rust/ugwp-oro, vendored from gpuwm-hex 0.8.0, method hex-ugwp-oro/3).
#
# THE BREAKAGE THIS PREVENTS: the generator shipped only in the Linux helper
# archive, so a source checkout (every Mac) had no way to make the statistics
# and a GSL drag run on any mesh RRFS publishes no file for stopped on
# "rw_hex_ugwp_oro is not installed".  The words below are the published
# gpuwm-hex 0.8.0 Linux wheel's own rw_hex_ugwp_oro (hexcore/libexec, sha256
# 3c445532...) on this synthetic terrain; a build from rust/ugwp-oro must
# write the same words, on every host.
# ---------------------------------------------------------------------------

#: sha256 of the 21 x 24 float32 words the published 0.8.0 binary writes for SYNTHETIC_CELLS.
GOLDEN_WORDS_SHA256 = "f01bd26da1eaf65894365953d643de1c33b62cc3753ff4dc01bb553d6d9dfc8c"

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
    assert receipt["variables"] == list(ugwp_oro.FIELDS)
    assert receipt["made_as"] == ugwp_oro.METHOD
    assert receipt["cells_ls_from_ss"] == 6
    words = np.fromfile(out, dtype="<f4").reshape(21, len(cells))
    assert np.all(np.isfinite(words)) and words[0].max() > 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == GOLDEN_WORDS_SHA256


# ---------------------------------------------------------------------------
# The method handshake.
#
# THE BREAKAGE THIS PREVENTS: the statistics moved from hex-ugwp-oro/1 (its
# "ls" set a fraction of MPAS-A's on a coarse mesh: x1.2562 land-mean var2dls
# 44.8 m) to hex-ugwp-oro/3.  A /1 file beside a grid was read as present by
# every later run, and a /1 program (an older helper, a stale build, PATH)
# would write /1 words under the /3 name.  Neither may happen silently.
# ---------------------------------------------------------------------------

def _written(path, method):
    fields = np.arange(21 * 3, dtype="<f4").reshape(21, 3)
    ugwp_oro.write(path, fields, provenance={"schema": ugwp_oro.SCHEMA, "method": method})
    return path


def _netcdf_or_skip():
    try:
        from woof.netcdf_bridge import open_dataset  # noqa: F401
        import netCDF4  # noqa: F401
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no NetCDF reader here ({error})")


def test_a_file_an_older_method_made_is_superseded(tmp_path):
    _netcdf_or_skip()
    old = _written(tmp_path / "old.ugwp_oro_data.nc", "hex-ugwp-oro/1")
    two = _written(tmp_path / "two.ugwp_oro_data.nc", "hex-ugwp-oro/2")
    new = _written(tmp_path / "new.ugwp_oro_data.nc", ugwp_oro.METHOD)
    rrfs = _written(tmp_path / "rrfs.ugwp_oro_data.nc", "")
    newer = _written(tmp_path / "newer.ugwp_oro_data.nc", "hex-ugwp-oro/4")
    assert ugwp_oro.superseded(old) and ugwp_oro.superseded(two)
    assert not ugwp_oro.superseded(new) and not ugwp_oro.superseded(rrfs) and not ugwp_oro.superseded(newer)


def test_ensure_makes_an_older_methods_file_anew(tmp_path, monkeypatch):
    _netcdf_or_skip()
    from woof.hex import prep_store

    out = _written(tmp_path / "m.ugwp_oro_data.nc", "hex-ugwp-oro/1")
    built = []

    def fake_store(grid, geog, target, *, receipt, builder):
        builder()
        return {"source": "built"}

    def fake_build(grid, target, geog, *, receipt=None, threads=None):
        assert not Path(target).exists()  # the old file is out of the way while the new one is made
        built.append(_written(Path(target), ugwp_oro.METHOD))
        return {}

    monkeypatch.setattr(prep_store, "ugwp_oro", fake_store)
    monkeypatch.setattr(ugwp_oro, "build", fake_build)
    got = ugwp_oro.ensure(tmp_path / "m.grid.nc", out, tmp_path, log=lambda _: None)
    assert built == [out] and got["replaced"] == "older method"
    assert not ugwp_oro.superseded(out) and not out.with_name(out.name + ".old-method").exists()
    # A file of this method is kept as it is.
    assert ugwp_oro.ensure(tmp_path / "m.grid.nc", out, tmp_path)["source"] == "present"


def test_ensure_puts_the_old_file_back_when_the_new_one_cannot_be_made(tmp_path, monkeypatch):
    _netcdf_or_skip()
    from woof.hex import prep_store

    out = _written(tmp_path / "m.ugwp_oro_data.nc", "hex-ugwp-oro/1")
    before = out.read_bytes()

    def failing(grid, geog, target, *, receipt, builder):
        raise ugwp_oro.UgwpOroError("no terrain")

    monkeypatch.setattr(prep_store, "ugwp_oro", failing)
    with pytest.raises(ugwp_oro.UgwpOroError):
        ugwp_oro.ensure(tmp_path / "m.grid.nc", out, tmp_path, log=lambda _: None)
    assert out.read_bytes() == before


def test_a_generator_of_another_method_is_refused(tmp_path, monkeypatch):
    """An older rw_hex_ugwp_oro (twenty fields, no made_as) never writes a file under this method's name."""
    program = tmp_path / "rw_hex_ugwp_oro"
    import sys
    program.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "open(sys.argv[sys.argv.index('--out') + 1], 'wb').close()\n"
        f"print(json.dumps({{'variables': {list(ugwp_oro.ORDER)!r}}}))\n")
    program.chmod(0o755)
    monkeypatch.setenv(ugwp_oro.BINARY_ENV, str(program))
    one = np.zeros(1)
    monkeypatch.setattr(ugwp_oro, "cell_boxes", lambda grid: (one, one, one + 1000.0, {}))
    monkeypatch.setattr(ugwp_oro, "topo_dir", lambda geog: tmp_path)
    out = tmp_path / "m.ugwp_oro_data.nc"
    with pytest.raises(ugwp_oro.UgwpOroError, match="hex-ugwp-oro/3"):
        ugwp_oro.build(tmp_path / "m.grid.nc", out, tmp_path)
    assert not out.exists()


def test_a_builder_of_another_method_is_refused(tmp_path, monkeypatch):
    """Its file would carry this version's name: the box of a method 2 program lies half a pixel off on half the cells."""
    program = tmp_path / "rw_hex_ugwp_oro"
    monkeypatch.setattr(ugwp_oro, "cell_boxes", lambda grid: (*np.ones((3, 2)), "test"))
    monkeypatch.setattr(ugwp_oro, "topo_dir", lambda geog: tmp_path)
    monkeypatch.setattr(ugwp_oro, "binary", lambda: program)
    for made_as in (None, "hex-ugwp-oro/2"):
        said = {"variables": list(ugwp_oro.FIELDS), **({"made_as": made_as} if made_as else {})}
        program.write_text(f"#!/bin/sh\necho '{json.dumps(said)}'\n")
        program.chmod(0o755)
        with pytest.raises(ugwp_oro.UgwpOroError, match="another version"):
            ugwp_oro.build(tmp_path / "grid.nc", tmp_path / "out.nc", tmp_path)
    source = Path(__file__).resolve().parents[3] / "rust/ugwp-oro/src/main.rs"
    assert f'const MADE_AS: &str = "{ugwp_oro.METHOD}";' in source.read_text(encoding="utf-8")
