"""``[hex_nests]`` beside ``[hex_amr]``: frames, looks and firings across the meshes of one run."""

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from woof.hex import add_nest_door, export_door, nest_budget, refine_nests, render_door
from woof.hex import nest_triggers as nt
from woof.hex.refine_amr import AmrRefusal

START = "2025-05-19_12:00:00"
TABLE = """[hex_nests]
max_firings = 2
max_live = 2
cadence_s = 1800
sustain_looks = 2
cooldown_s = 0
area = { box = { south = 30, north = 40, west = -104, east = -92 } }
nest = { dx_km = 3, size_km = 60, hours = 1 }
[[hex_nests.when]]
all = [ { field = "refl", op = ">=", value = 45, cover_km2 = 100 } ]
"""


def _grid(path, n):
    """An n x n patch of square cells over the table's box."""

    lat, lon = (v.ravel() for v in np.meshgrid(np.linspace(31, 39, n), np.linspace(-103, -93, n), indexing="ij"))
    i, j = (v.ravel() for v in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    near = [[a * n + b + 1 for a, b in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)) if 0 <= a < n and 0 <= b < n]
            for y, x in zip(i, j)]
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("nCells", n * n), ds.createDimension("maxEdges", 4)
        for name, values in (("latCell", np.radians(lat)), ("lonCell", np.radians(lon) % (2 * np.pi)),
                             ("areaCell", np.full(n * n, (1000.0 / n) ** 2 * 1e6))):
            ds.createVariable(name, "f8", ("nCells",))[:] = values
        ds.createVariable("nEdgesOnCell", "i4", ("nCells",))[:] = [len(row) for row in near]
        ds.createVariable("cellsOnCell", "i4", ("nCells", "maxEdges"))[:] = [row + [0] * (4 - len(row)) for row in near]
    return lat, lon


class Run:
    """An adapting run's folder, written one frame at a time."""

    def __init__(self, root):
        self.root, self.rows, self.points = root / "out", [], {}
        self.root.mkdir()

    def segment(self, n):
        number = len(self.rows)
        grid, self.folder = self.root.parent / f"g{number}.nc", self.root / f"segment-{number:03d}" / "fc"
        self.points = _grid(grid, n)
        (self.folder.parent / "control").mkdir(parents=True), self.folder.mkdir()
        (self.folder / "forecast-start.json").write_text(json.dumps(dict(
            grid=str(grid), init=f"i{number}.nc", start_time=START, forecast_hours=1.0, history_every_minutes=30.0)))
        self.rows.append(dict(path=str(self.folder.parent)))
        self.record()

    def record(self, **words):
        (self.root / "amr-run.json").write_text(json.dumps(dict(segments=self.rows, hours=3.0, history_minutes=30.0,
                                                                    dx_min_km=60.0, **words)))

    def frame(self, minutes, storm=None):
        stamp = f"2025-05-19_{12 + minutes // 60:02d}.{minutes % 60:02d}.00"
        history, look = self.folder / f"history.{stamp}.nc", self.folder / f"tracker-frame.{minutes * 60:08d}.nc"
        history.write_bytes(b"h")
        lat, lon = self.points
        with netCDF4.Dataset(look, "w") as ds:
            ds.createDimension("Time", 1), ds.createDimension("nCells", lat.size)
            wet = np.zeros(lat.size) if storm is None else np.hypot(lat - storm[0], lon - storm[1]) < 0.8
            ds.createVariable("refl10cm", "f4", ("Time", "nCells"))[0] = np.where(wet, 55.0, 0.0)
        with (self.folder / "history-ready.jsonl").open("a") as out:
            out.write(json.dumps(dict(step=minutes, path=str(history))) + "\n")
        with (self.folder.parent / "control" / "progress.jsonl").open("a") as out:
            out.write(json.dumps(dict(model_seconds=60.0 * minutes, history=str(look), final=False)) + "\n")


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(nest_budget, "card_fit_hook", lambda *a, **k: lambda firing: (True, "reserved"))
    (tmp_path / "nests.toml").write_text(TABLE)
    return Run(tmp_path)


def _look(run, frame=1800.0):
    return refine_nests.NestLook(run.root.parent / "nests.toml", run.root, start=START, hours=3.0, frame=frame)


def test_a_firing_counts_the_looks_of_both_meshes(run):
    look = _look(run)
    run.segment(20)
    run.frame(0), run.frame(30, (35.0, -98.0))
    look.poll()
    assert nt.read_firings(run.root) == []
    run.segment(31)                               # the mesh changes between the two looks the table wants
    run.frame(60, (35.0, -98.0))
    look.poll(), look.poll()
    firing, = nt.read_firings(run.root)
    assert (firing["nest_start_valid"], firing["look_valid"]) == ("2025-05-19T13:00:00Z",) * 2
    assert abs(firing["lat"] - 35.0) < 0.5 and abs(firing["lon"] + 98.0) < 0.5
    # the firing's own echo starts no second nest; a storm elsewhere does, up to max_firings
    run.frame(90, (35.0, -98.0)), look.poll()
    assert len(nt.read_firings(run.root)) == 1
    look.close()
    receipt = json.loads((run.root / "nest-trigger-receipt.json").read_text())
    assert receipt["looks"] == receipt["state"]["looks"] == 3 and len(receipt["firings"]) == 1


def test_a_resumed_run_looks_at_nothing_twice(run):
    run.segment(20)
    run.frame(30, (35.0, -98.0))
    _look(run).poll()
    again = _look(run)
    again.poll()
    assert again.last == 1 and nt.read_firings(run.root) == []
    run.frame(60, (35.0, -98.0)), again.poll()
    assert len(nt.read_firings(run.root)) == 1


@pytest.mark.parametrize("frame, change, why", [
    (3600.0, "", "whole number"),
    (1800.0, 'field = "wmax"', "reflectivity"),
])
def test_a_table_the_frames_cannot_answer_is_refused(run, frame, change, why):
    if change:
        path = run.root.parent / "nests.toml"
        path.write_text(TABLE.replace('field = "refl"', change))
    with pytest.raises(AmrRefusal, match=why):
        _look(run, frame)


def test_the_parent_of_a_nest_is_the_whole_run(run):
    assert refine_nests.parent_facts(run.root) == {} and not add_nest_door._parent_done(run.root)
    run.segment(20), run.frame(0), run.frame(60)
    run.segment(31), run.frame(60), run.frame(120)     # a frame both segments wrote is the first one's
    parent = add_nest_door.parent_run(run.root)
    assert (parent["forecast"], parent["hours"], parent["simulation_start"]) == (str(run.root), 3.0, START)
    frames = add_nest_door.closed_frames(run.root)
    assert [(v.hour, p.parent.parent.name) for v, p in frames] == [
        (12, "segment-000"), (13, "segment-000"), (14, "segment-001")]
    run.record(finished=True)
    assert add_nest_door._parent_done(run.root)


def test_frames_a_resumed_run_made_again_are_the_new_ones(run):
    run.segment(20), run.frame(0), run.frame(60), run.frame(120)
    run.rows[0]["superseded_after_seconds"] = 3600.0       # refine_run._rewind: resumed from the seal at 1 h
    run.segment(31), run.frame(120, (35.0, -98.0))
    assert [p.parent.parent.name for _, p in refine_nests.closed_frames(run.root)] == ["segment-000"] * 2 + ["segment-001"]
    assert [(t, p.parent.parent.name) for t, p in _look(run)._frames()][-1] == (7200.0, "segment-001")


def test_the_follower_reads_each_frame_with_its_own_mesh(run, monkeypatch, tmp_path):
    read, windows = [], set()

    def convert(convert_exe, *, histories, scratch, mesh, init, window, **_words):
        windows.add(window)
        frames, rows = Path(scratch) / "frames", []
        frames.mkdir(parents=True)
        for history in histories:
            valid = export_door.history_valid_time(Path(history))
            read.append((valid.hour, Path(mesh).name, str(init)))
            out = frames / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
            out.write_bytes(b"f")
            rows.append(dict(output=str(out), output_sha256="x" * 64, valid_time=f"{valid:%Y-%m-%dT%H:%M:%S}"))
        return dict(frames=rows), ["fake"]

    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda value: Path("fake"))
    run.segment(20), run.frame(0), run.frame(60)
    run.segment(31), run.frame(90), run.frame(120)
    words = dict(forecast_dir=str(run.root), mesh="g0.nc", init="i0.nc", simulation_start=START, follow=True,
                 follow_frames=3, follow_every_minutes=60, follow_timeout_minutes=1.0, follow_poll_seconds=0.01,
                 out=str(tmp_path / "export"), scratch=None, remap="product", view="nest", field_set="full",
                 nc_format="cdf5", model_label="hex", keep_scratch=False, overwrite=False, convert_exe=None)
    args = argparse.Namespace(window="region-latlon:35.5,-97.5,1300,1300", **words)
    assert export_door.run_export(args) == 0
    assert read == [(12, "g0.nc", "i0.nc"), (13, "g0.nc", "i0.nc"), (14, "g1.nc", "i1.nc")]
    window, = windows
    assert window.startswith("latlon:")            # one grid, whatever the mesh: a nest's boundary cannot change grid
    with pytest.raises(export_door.ExportDoorError, match="changes its mesh"):
        export_door.run_export(argparse.Namespace(window="mesh", **words))
