"""An adapting run's frames on one mesh (woof.hex.refine_frames)."""

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from woof.hex import refine_frames
from woof.hex.refine_amr import AmrRefusal

from test_refine_epoch import MESH, needs_bins

netCDF4 = pytest.importorskip("netCDF4")
NLEV = 3


def _grid(folder: Path, name: str, km: float, fine: bool) -> Path:
    spec = {"background_km": km}
    if fine:
        spec["regions"] = [{"shape": {"kind": "cap", "center_deg": [35.0, -40.0], "radius_km": 1500},
                            "spacing_km": km / 2, "transition_km": 3000.0}]
    (folder / f"{name}.json").write_text(json.dumps(spec))
    grid = folder / f"{name}.grid.nc"
    done = subprocess.run([str(MESH), "--spec", str(folder / f"{name}.json"), "--out", str(grid)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-600:]
    return grid


def _frame(grid: Path, folder: Path, wind=(10.0, -5.0, 3.0), bucket: int = 0) -> Path:
    """A history frame on ``grid``: solid 3-D wind vector projected on the sphere, a constant and a smooth theta."""

    folder.mkdir(exist_ok=True)
    path = folder / "history.nc"
    (folder / "forecast-start.json").write_text(json.dumps({"grid": str(grid), "init": str(grid)}))
    with netCDF4.Dataset(grid) as g, netCDF4.Dataset(path, "w") as d:
        g.set_auto_mask(False)
        d.setncatts({name: g.getncattr(name) for name in g.ncattrs()})
        d.file_id = grid.stem
        for name, size in g.dimensions.items():
            d.createDimension(name, None if name == "Time" else len(size))
        for name, size in (("Time", None), ("nVertLevels", NLEV)):
            if name not in d.dimensions:
                d.createDimension(name, size)
        for name, v in g.variables.items():
            d.createVariable(name, "f4" if v.dtype.kind == "f" else v.dtype, v.dimensions)[:] = v[:]     # as a forecast does
        n, xyz = len(g.dimensions["nCells"]), np.stack([g[a + "Cell"][:] for a in "xyz"])
        r = xyz / np.sqrt((xyz ** 2).sum(0))
        w = np.asarray(wind)[:, None]
        w = w - (w * r).sum(0) * r
        lat, lon = g["latCell"][:], g["lonCell"][:]
        east, north = refine_frames._basis(lat, lon)
        pair = g["cellsOnEdge"][:] - 1
        t = r[:, pair[:, 1]] - r[:, pair[:, 0]]
        t /= np.sqrt((t ** 2).sum(0))
        u = (0.5 * (w[:, pair[:, 0]] + w[:, pair[:, 1]]) * t).sum(0)

        def put(name, dims, values, kind="f4"):
            d.createVariable(name, kind, dims)[:] = values
        cells = ("Time", "nCells", "nVertLevels")
        put("uReconstructZonal", cells, np.repeat((w * east).sum(0)[None, :, None], NLEV, 2))
        put("uReconstructMeridional", cells, np.repeat((w * north).sum(0)[None, :, None], NLEV, 2))
        put("u", ("Time", "nEdges", "nVertLevels"), np.repeat(u[None, :, None], NLEV, 2))
        put("theta", cells, np.repeat((300 + 10 * np.sin(lat))[None, :, None], NLEV, 2))
        put("one", ("Time", "nCells"), np.ones((1, n)))
        put("xland", ("Time", "nCells"), (1 + (lon % 1.0 > 0.5))[None])
        put("kpbl", ("Time", "nCells"), (np.arange(n) % 5)[None], "i4")
        put("vorticity", ("Time", "nVertices", "nVertLevels"), 0.0)
        put("i_rainnc", ("Time", "nCells"), bucket, "i4")
    return path


@needs_bins
@pytest.mark.parametrize("fine", [False, True], ids=["uniform", "variable"])
def test_a_frame_on_another_mesh(tmp_path, fine):
    a, b = (_frame(_grid(tmp_path, n, km, fine), tmp_path / f"run-{n}") for n, km in (("a", 480.0), ("b", 400.0)))
    left = refine_frames.FrameMap(a, b).write(a, tmp_path / "out.nc")
    assert left == ["vorticity"]
    with netCDF4.Dataset(tmp_path / "out.nc") as got, netCDF4.Dataset(b) as want:
        assert len(got.dimensions["nCells"]) == len(want.dimensions["nCells"])
        assert np.array_equal(got["verticesOnCell"][:], want["verticesOnCell"][:])
        assert (got["one"][:] == 1).all() and got.file_id == want.file_id == "b.grid"
        assert abs(got["theta"][:] - want["theta"][:]).max() < 0.4
        for name in ("uReconstructZonal", "uReconstructMeridional", "u"):
            assert abs(got[name][:] - want[name][:]).max() < 1.0, name          # of a 11.6 m/s wind
        assert set(np.unique(got["xland"][:])) == {1.0, 2.0} and got["kpbl"].dtype == np.int32
    assert not (tmp_path / "out.nc.partial").exists()


@needs_bins
def test_the_same_mesh_keeps_every_word_edge_winds_too(tmp_path):
    a = _frame(_grid(tmp_path, "a", 480.0, True), tmp_path / "run-a")
    refine_frames.FrameMap(a, a).write(a, tmp_path / "out.nc")
    with netCDF4.Dataset(tmp_path / "out.nc") as got, netCDF4.Dataset(a) as want:
        for name in got.variables:
            assert np.asarray(got[name][:]).tobytes() == np.asarray(want[name][:]).tobytes(), name


@needs_bins
def test_full_rain_buckets_are_refused(tmp_path):
    a = _frame(_grid(tmp_path, "a", 480.0, False), tmp_path / "run-a", bucket=1)
    with pytest.raises(AmrRefusal, match="rain buckets"):
        refine_frames.FrameMap(a, a).write(a, tmp_path / "out.nc")
    assert not list(tmp_path.glob("out.nc*"))


def test_a_frame_away_from_its_forecast_is_refused(tmp_path):
    with pytest.raises(AmrRefusal, match="names its grid file"):
        refine_frames.FrameMap(tmp_path / "history.nc", tmp_path / "other.nc")


def test_only_an_adapting_run_has_frames_to_bring_together(tmp_path):
    with pytest.raises(AmrRefusal, match="amr-run.json"):
        refine_frames.common_frames(tmp_path, tmp_path / "out")
