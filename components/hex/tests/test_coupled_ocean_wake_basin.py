"""tools/coupled_ocean_wake.py: the off-track reference is the storm's own basin (land separates basins)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")

TOOL = Path(__file__).resolve().parents[1] / "tools" / "coupled_ocean_wake.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("coupled_ocean_wake", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip(n_cells):
    """A row of cells along the equator, 1 degree apart; each cell's neighbours are the cells either side."""
    coc = np.zeros((n_cells, 6), dtype=np.int32)
    nedges = np.full(n_cells, 6, dtype=np.int32)
    for i in range(n_cells):
        if i > 0:
            coc[i, 0] = i  # 1-based: cell i-1
        if i < n_cells - 1:
            coc[i, 1] = i + 2  # 1-based: cell i+1
    return coc, nedges


def test_storm_basin_stops_at_land_and_at_the_member_set():
    tool = _load_tool()
    coc, nedges = _strip(10)
    # cell 4 is land (not a member), so cells 5..9 are another basin
    members = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9])
    keep = tool.storm_basin(coc, nedges, members, seeds=[1])
    assert keep.tolist() == [True, True, True, True, False, False, False, False, False]
    keep = tool.storm_basin(coc, nedges, members, seeds=[1, 8])
    assert keep.all()
    # a seed that is not a member joins nothing
    assert not tool.storm_basin(coc, nedges, members, seeds=[4]).any()


def _write_history(path: Path, sst, xland, lat, lon, coc=None, nedges=None):
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", len(sst))
        for name, values in (("sst", sst), ("xland", xland)):
            v = d.createVariable(name, "f4", ("Time", "nCells"))
            v[0] = values
        for name, values in (("latCell", lat), ("lonCell", lon)):
            d.createVariable(name, "f8", ("nCells",))[:] = np.radians(values)
        if coc is not None:
            d.createDimension("maxEdges", coc.shape[1])
            d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
            d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = nedges


def _case(tmp_path, *, with_mesh=True):
    """30 cells along the equator at 0..29 E; cell 12 is land. The track runs over cells 0..3, so cells 13..29 are
    another basin: they cool by 1 K, the storm's basin's far cells by 0.1 K, and the on-track cells by 0.5 K."""
    n = 30
    lat = np.zeros(n)
    lon = np.arange(n, dtype=float)
    xland = np.full(n, 2.0)
    xland[12] = 1.0
    sst0 = np.full(n, 300.0)
    sst1 = sst0.copy()
    sst1[:4] -= 0.5 + 0.01 * np.arange(4)
    sst1[4:12] -= 0.1 + 0.01 * np.arange(8)
    sst1[13:] -= 1.0 + 0.01 * np.arange(17)
    coc, nedges = _strip(n)
    run = tmp_path / "run"
    run.mkdir()
    mesh = (coc, nedges) if with_mesh else (None, None)
    _write_history(run / "history.2022-09-24_03.00.00.nc", sst0, xland, lat, lon, *mesh)
    _write_history(run / "history.2022-09-29_00.00.00.nc", sst1, xland, lat, lon, *mesh)
    grid = tmp_path / "grid.nc"
    with netCDF4.Dataset(grid, "w") as d:
        d.createDimension("nCells", n)
        d.createDimension("maxEdges", 6)
        d.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat)
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon)
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = nedges
    track = tmp_path / "track.csv"
    track.write_text("2022092400,0.0,0.0\n2022092900,0.0,3.0\n")
    return run, track, grid


def _expected(on, off):
    on, off = np.asarray(on), np.asarray(off)
    return on.mean() - off.mean(), math.sqrt(on.var(ddof=1) / on.size + off.var(ddof=1) / off.size)


KW = dict(box=(-5.0, 5.0, -1.0, 40.0), near_km=200.0, far_km=500.0)


def test_storm_basin_drops_the_other_basin_and_records_it(tmp_path):
    tool = _load_tool()
    run, track, _ = _case(tmp_path)
    out = tool.wake(run, track, **KW)
    dsst = np.zeros(30)
    dsst[:4] = -(0.5 + 0.01 * np.arange(4))
    dsst[4:12] = -(0.1 + 0.01 * np.arange(8))
    dsst[13:] = -(1.0 + 0.01 * np.arange(17))
    # near: within 200 km of 0..3 E (cells 0..4); far: beyond 500 km of 3 E (cells 8.. on the water)
    near = [0, 1, 2, 3, 4]
    far_basin = [8, 9, 10, 11]
    far_box = far_basin + list(range(13, 30))
    diff, se = _expected(dsst[near], dsst[far_basin])
    box_diff, box_se = _expected(dsst[near], dsst[far_box])
    assert out["basin"] == "storm" and "IHO S-23" in out["basin_rule"]
    assert out["box_cells"] == 29 and out["basin_cells"] == 12
    assert out["on_track_cells"] == 5 and out["off_track_cells"] == 4
    assert out["off_track_cells_outside_basin"] == 17
    assert out["on_minus_off_k"] == pytest.approx(diff, abs=1e-4)  # f4 SST
    assert out["on_minus_off_se_k"] == pytest.approx(se, abs=1e-4)  # f4 SST
    assert out["box_on_minus_off_k"] == pytest.approx(box_diff, abs=1e-4)  # f4 SST
    assert out["box_on_minus_off_se_k"] == pytest.approx(box_se, abs=1e-4)  # f4 SST
    json.dumps(out)


def test_box_basin_is_the_whole_box(tmp_path):
    tool = _load_tool()
    run, track, _ = _case(tmp_path)
    storm = tool.wake(run, track, **KW)
    box = tool.wake(run, track, basin="box", **KW)
    assert box["basin_cells"] == box["box_cells"] == 29
    assert box["off_track_cells"] == 21 and box["off_track_cells_outside_basin"] == 0
    assert box["on_minus_off_k"] == box["box_on_minus_off_k"] == storm["box_on_minus_off_k"]


def test_mesh_from_grid_when_the_history_has_none(tmp_path):
    tool = _load_tool()
    run, track, grid = _case(tmp_path, with_mesh=False)
    with pytest.raises(SystemExit, match="--grid"):
        tool.wake(run, track, **KW)
    assert tool.wake(run, track, grid=grid, **KW)["off_track_cells"] == 4
    assert tool.wake(run, track, basin="box", **KW)["off_track_cells"] == 21


def test_cli_records_the_basin(tmp_path, capsys):
    tool = _load_tool()
    run, track, _ = _case(tmp_path)
    out_json = tmp_path / "wake.json"
    assert tool.main(["--run", str(run), "--track", str(track), "--box", "-5", "5", "-1", "40",
                      "--json", str(out_json)]) == 0
    capsys.readouterr()
    out = json.loads(out_json.read_text())
    assert out["basin"] == "storm" and out["off_track_cells"] == 4


def test_box_basin_needs_no_mesh_table_and_storm_refuses_another_mesh(tmp_path):
    tool = _load_tool()
    run, track, _ = _case(tmp_path, with_mesh=False)
    for name in ("history.2022-09-24_03.00.00.nc", "history.2022-09-29_00.00.00.nc"):
        with netCDF4.Dataset(run / name, "a") as d:
            d.renameVariable("latCell", "latCellX")
    bare = tmp_path / "bare.nc"
    with netCDF4.Dataset(bare, "w") as d:
        d.createDimension("nCells", 30)
        d.createVariable("latCell", "f8", ("nCells",))[:] = 0.0
        d.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(np.arange(30.0))
    assert tool.wake(run, track, grid=bare, basin="box", **KW)["off_track_cells"] == 21
    other = tmp_path / "other.nc"
    coc, nedges = _strip(31)
    with netCDF4.Dataset(other, "w") as d:
        d.createDimension("nCells", 31)
        d.createDimension("maxEdges", 6)
        d.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = coc
        d.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = nedges
    (tmp_path / "b").mkdir()
    run2, track2, _ = _case(tmp_path / "b", with_mesh=False)
    with pytest.raises(SystemExit, match="--grid must be the run's mesh"):
        tool.wake(run2, track2, grid=other, **KW)
