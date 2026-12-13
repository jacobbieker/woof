"""GSI's lightning proxy (the gsi_lightning opt-in), bitwise against GSI f5be29ce.

``convert_lghtn2ref`` and ``read_Lightning2cld`` from ``src/GSD/gsdcloud``,
run by ``woof_gsi_lightning.convert`` on the oracle's cases (no radar and
merged with radar; zero, fractional, low and high rates around the 0.1 gate
and the 30-stroke clamp; heights on and beside every profile level and both
band edges; a subdomain with reports on the halo ring and a repeated cell;
shallow and deep grids), each in GSI's hard-wired summer and in winter.
The fixture is ``optional/gsi_lightning/oracle/convert/build.sh`` (gfortran
-O0 -ffp-contract=off).  Then the adapter and the heating-window writer.
Every test skips, naming the rule, unless ``WOOF_ENABLE_GSI_LIGHTNING=1``
(LGPL-3.0).
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from woof import optin

REASON = optin.unavailable_reason("gsi_lightning")
pytestmark = pytest.mark.skipif(REASON is not None, reason=f"opt-in rule: {REASON}")

FIX = optin.optional_root() / "gsi_lightning" / "oracle" / "fixtures"
CASES = ("deep_top", "high_rates", "level_edges", "low_rates", "merge_with_radar",
         "no_radar_counts", "no_reports", "shallow_top", "subdomain_halo", "zero_reports")


@pytest.fixture(scope="module")
def gsi():
    return optin.load("gsi_lightning")


def _load(directory: Path):
    with open(directory / "input.bin", "rb") as f:
        nlon, nlat, nsig, n, istart, jstart = (int(v) for v in np.fromfile(f, "<i4", 6))
        ref = np.fromfile(f, "<f8", nlon * nlat * nsig).reshape((nlon, nlat, nsig), order="F")
        hbk = np.fromfile(f, "<f4", nlon * nlat * nsig).reshape((nlon, nlat, nsig), order="F")
        reports = np.fromfile(f, "<f8", 3 * n).reshape(n, 3)
    with open(directory / "output.bin", "rb") as f:
        lightning = np.fromfile(f, "<f4", nlon * nlat).reshape((nlon, nlat), order="F")
        out = np.fromfile(f, "<f8", nlon * nlat * nsig).reshape((nlon, nlat, nsig), order="F")
    return ref, hbk, reports, istart, jstart, lightning, out


def test_fixtures_are_the_ones_the_build_hashed():
    lines = (FIX / "oracle-sha256sums.txt").read_text().splitlines()
    assert len(lines) == 2 * 2 * len(CASES)
    for line in lines:
        digest, rel = line.split()
        assert hashlib.sha256((FIX / rel.lstrip("*")).read_bytes()).hexdigest() == digest, rel


@pytest.mark.parametrize("season", ["summer", "winter"])
@pytest.mark.parametrize("case", CASES)
def test_the_port_is_bitwise_gsi(gsi, case, season):
    ref, hbk, reports, istart, jstart, lightning, out = _load(FIX / season / case)
    got_lightning = gsi.read_lightning2cld(reports, ref.shape[0], ref.shape[1],
                                           istart=istart, jstart=jstart)
    assert got_lightning.dtype == np.float32
    assert got_lightning.tobytes() == lightning.tobytes()
    got = gsi.convert_lghtn2ref(ref.copy(), got_lightning, hbk,
                                season=1 if season == "summer" else 2)
    assert got.tobytes() == out.tobytes(), (
        f"{int((got != out).sum())} points differ, max {np.abs(got - out).max()}")


def test_the_cases_reach_the_branches(gsi):
    from woof_gsi_lightning.convert import TABLE_SUMMER, TABLE_WINTER
    summer_max, winter_max, mrefs = set(), set(), {"summer": set(), "winter": set()}
    for season, table, seen in (("summer", TABLE_SUMMER, summer_max),
                                ("winter", TABLE_WINTER, winter_max)):
        for case in CASES:
            ref, hbk, reports, *_ , lightning, out = _load(FIX / season / case)
            inner = lightning[1:-1, 1:-1].astype(np.float64)
            lit = inner > 0.1
            num = np.clip(np.trunc(inner[lit]).astype(np.int64), 1, 30)
            seen.update(num.tolist())
            dbz = table[num - 1]
            mrefs[season].update(np.minimum(4, np.trunc((dbz - 30) / 5).astype(int) + 1).tolist())
        assert {1, 30} <= seen and len(seen) >= 25
    assert mrefs["summer"] == {1, 2, 3}       # summer's table tops out at 43.74 dBZ
    assert mrefs["winter"] == {1, 2, 3, 4}
    # the 0.1 gate: binary32 0.1 is above binary64 0.1, so it is lit
    ref, hbk, reports, *_ , lightning, out = _load(FIX / "summer" / "low_rates")
    assert np.float32(0.1) in lightning and (out != ref).any()


def test_the_adapter_is_gsis_no_radar_path(gsi):
    rng = np.random.default_rng(11)
    ny, nx, nz = 9, 13, 40
    counts = rng.integers(0, 40, (ny, nx))
    counts[rng.random((ny, nx)) < 0.5] = 0
    z_w = np.cumsum(np.concatenate([np.full((1, ny, nx), 120.0),
                                    np.full((nz, ny, nx), 400.0)]), axis=0)
    z_w += rng.uniform(0, 30, (1, ny, nx))
    height = gsi.height_agl_from_z_w(z_w)
    assert height.dtype == np.float32 and height.shape == (nz, ny, nx)
    ref, receipt = gsi.proxy_reflectivity(counts, height)
    assert ref.shape == (nz, ny, nx) and ref.dtype == np.float32
    unlit = counts == 0
    # no lightning is not evidence of no echo: no coverage, never -99
    assert (ref[:, unlit] == -99999.0).all()
    assert not (ref == -99.0).any()
    lit = ~unlit
    band = (height >= 750.0) & (height < 12000.0)
    assert (ref[band & lit[None]] >= 0.001).all()
    assert (ref[~band] == -99999.0).all()
    assert receipt["lit_cells"] == int(lit.sum())
    # the same numbers through GSI's own arrays, cell by cell
    from woof_gsi_lightning.convert import convert_lghtn2ref, read_lightning2cld
    reports = [(i + 1.0, j + 1.0, float(counts[j, i])) for j in range(ny) for i in range(nx)
               if counts[j, i] > 0]
    lightning = read_lightning2cld(reports, nx + 2, ny + 2)
    hbk = np.pad(height.transpose(2, 1, 0), ((1, 1), (1, 1), (0, 0)), mode="edge")
    direct = convert_lghtn2ref(np.full((nx + 2, ny + 2, nz), -99999.0), lightning, hbk)
    assert ref.tobytes() == direct[1:-1, 1:-1].transpose(2, 1, 0).astype(np.float32).tobytes()
    # merged into radar: max, and radar elsewhere untouched
    radar = np.full((nz, ny, nx), -99.0, dtype=np.float32)
    merged, _ = gsi.proxy_reflectivity(counts, height, radar=radar)
    assert (merged[:, unlit] == -99.0).all()
    assert (merged >= radar).all()
    # flashes are scaled before the table, and the scale is recorded
    half, rec = gsi.proxy_reflectivity(counts, height, scale=0.5)
    assert rec["scale"] == 0.5 and (half.max(axis=0) <= ref.max(axis=0)).all()
    # one flash at scale 0.1 is binary32 0.1000000015 on GSI's grid: lit there, and counted lit
    one = np.zeros((ny, nx), int)
    one[4, 6] = 1
    lit_one, rec_one = gsi.proxy_reflectivity(one, height, scale=0.1)
    assert rec_one["lit_cells"] == 1 and (lit_one[:, 4, 6] > 0).any()


def test_the_windows_are_what_the_heating_door_reads(gsi, tmp_path):
    from test_forecast_heating import _prepared_root
    from woof.config import RadarHeatingConfig
    from woof.da import forecast_heating as fh
    from woof.obs.lightning import Flashes
    from woof_gsi_lightning import windows

    nz, ny, nx = 30, 20, 40
    root = _prepared_root(tmp_path, nz=nz, ny=ny, nx=nx)
    grid = fh.grid_for_prepared(root)
    start = datetime(2026, 10, 1, 18, 0)
    # a storm in cell (j, i) = (10, 20): 12 flashes at 18:10, 5 minutes
    # before the end of window 1, and one far outside every window
    lat, lon = float(grid.lat[10, 20]), float(grid.lon[10, 20])
    times = [np.datetime64(start + timedelta(minutes=10), "ms")] * 12 + [
        np.datetime64(start - timedelta(hours=3), "ms")]
    flashes = Flashes(np.asarray(times), np.full(13, lat), np.full(13, lon), sources=["synthetic"])
    ends = windows.window_ends(start, 15.0, 2)
    out = tmp_path / "windows"
    rows = windows.windows_for_domain(root, flashes, ends, out)
    # GSI's (-10, +10) min: 18:10 is in window 1's [18:05, 18:25), not in
    # window 2's [18:20, 18:40)
    assert [r["lit_cells"] for r in rows] == [1, 0]
    heating = RadarHeatingConfig(windows=str(out), window_minutes=15.0, active_minutes=30.0)
    read = fh.read_windows(heating, start, grid.identity_sha256())
    assert [r["cone_filled"] for r in read] == [True, True]
    from woof.da import radar_tten
    from woof_gsi_lightning.convert import TABLE_SUMMER
    host, receipt = radar_tten.read_window_host(read[0]["path"],
                                                identity_sha256=grid.identity_sha256())
    assert receipt["source"]["kind"] == "lightning_proxy" and receipt["cone_filled"] is True
    column = host[:, 10, 20]
    # 12 flashes: 38.00 dBZ column maximum, profile class 2 (its peak is 1.0)
    assert 30.0 < column.max() <= np.float32(TABLE_SUMMER[11])
    mask = np.ones((ny, nx), bool)
    mask[10, 20] = False
    assert (host[:, mask] == -99999.0).all()
    # real time, nothing after the end: [17:55, 18:15) and [18:10, 18:30)
    late = windows.windows_for_domain(root, flashes, ends, tmp_path / "rt",
                                      before_minutes=20.0, after_minutes=0.0)
    assert [r["lit_cells"] for r in late] == [1, 1]
    short = windows.windows_for_domain(root, flashes, ends, tmp_path / "short",
                                       before_minutes=4.0, after_minutes=0.0)
    assert [r["lit_cells"] for r in short] == [0, 0]
    # ends that share a minute would share a directory: refused, not overwritten
    with pytest.raises(ValueError, match="distinct minutes"):
        windows.windows_for_domain(root, flashes, windows.window_ends(start, 0.25, 4), tmp_path / "sub")


def test_the_tool_refuses_by_name_when_off(monkeypatch, capsys):
    import importlib.util
    path = optin.optional_root() / "gsi_lightning" / "tools" / "lightning_ref_windows.py"
    spec = importlib.util.spec_from_file_location("lightning_ref_windows", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.delenv("WOOF_ENABLE_GSI_LIGHTNING", raising=False)
    assert tool.main(["--prepared", "x", "--flashes", "x", "--out", "x", "--start", "x"]) == 2
    assert "WOOF_ENABLE_GSI_LIGHTNING" in capsys.readouterr().err


def test_default_code_never_imports_the_opt_in():
    repo = Path(__file__).resolve().parents[1]
    offenders = [str(p.relative_to(repo)) for p in (repo / "woof").rglob("*.py")
                 if re.search(r"^\s*(from|import)\s+woof_gsi_lightning\b|"
                              r"import_module\(\s*['\"]woof_gsi_lightning",
                              p.read_text(encoding="utf-8", errors="ignore"), re.M)]
    assert offenders == []


def test_scale_from_takes_the_fitted_scale_or_refuses_by_product(capsys):
    from woof.obs.lightning_calibration import resolve_stroke_scale
    from woof_gsi_lightning import windows

    base = ["--prepared", "x", "--flashes", "none-*.nc", "--out", "x", "--start", "2026-06-19T18:00Z"]
    assert windows.main(base + ["--scale-from", "mtg-li-lfl"]) == 2
    assert "no flash-to-stroke scale for 'mtg-li-lfl'" in capsys.readouterr().err
    # glm resolves (the run then stops at the missing flash files, after the scale)
    assert resolve_stroke_scale("glm").value > 0
    assert windows.main(base + ["--scale-from", "glm"]) == 2
    assert "no flash files match" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        windows.build_parser().parse_args(base + ["--scale", "0.5", "--scale-from", "glm"])
