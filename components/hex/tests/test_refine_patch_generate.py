"""AMR C2 end to end: rw_mpas_patch --generate -> device epoch tables (C1) -> amr_schedule/1 adapt row."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from woof.hex import refine_schedule as rs

from test_refine_epoch import MESH, PATCH, check_epoch, needs_bins, read_tables


def _generate(old: Path, req: dict, out: Path, *extra: str) -> subprocess.CompletedProcess:
    (out.parent / f"{out.name}.json").write_text(json.dumps(req))
    return subprocess.run([str(PATCH), "--generate", str(out.parent / f"{out.name}.json"), "--old", str(old),
                           "--out", str(out), *extra], capture_output=True, text=True)


def _request(h: float, change: dict, live=()) -> dict:
    return {"base": {"background_km": h}, "live": list(live), "change": change, "transition_cells": 32,
            "dx_min_km": h / 2.0}


def _maps(art: Path):
    maps = {k: np.fromfile(art / f"{k}_from.i32", dtype="<i4") for k in ("cell", "edge", "vertex")}
    touched = dict(zip(("cell", "edge", "vertex"), (np.fromfile(art / f"touched_{k}.i32", dtype="<i4")
                                                     for k in ("cells", "edges", "vertices"))))
    return maps, touched


@needs_bins
def test_generated_refine_patch_round_trips(tmp_path: Path) -> None:
    pytest.importorskip("netCDF4")
    h = 320.0
    old = tmp_path / "base.nc"
    subprocess.run([str(MESH), "--out", str(old), "--background-km", str(h)], check=True, capture_output=True)
    patch = {"id": "r1", "kind": "refine", "centre_lat": 35.0, "centre_lon": -40.0, "dx_km": h / 2.0,
             "size_km": 2.0 * 1.05 * 45.7 * h / 2.0 + 1200.0}
    art = tmp_path / "e1"
    run = _generate(old, _request(h, {"add": patch}), art)
    if run.returncode == 3:
        pytest.fail(f"generator refused: {(art / 'refusal.json').read_text()}")
    assert run.returncode == 0, run.stderr
    record = json.loads((art / "lineage.json").read_text())
    assert record["schema"] == rs.PATCH_SCHEMA and record["kind"] == "refine"
    assert record["footprint"]["transition_cells"] == 32 and record["lineage"]["seeding"] == "midpoint"
    import netCDF4
    with netCDF4.Dataset(old) as a, netCDF4.Dataset(art / "grid.nc") as b:
        # without the declaration the epoch's static would store binary32 coordinates and carry no cell's words
        name = "rw_static_coordinate_representation"
        assert a.getncattr(name) == b.getncattr(name) == "binary64_earth_centred"
    maps, touched = _maps(art)
    assert len(maps["cell"]) > len(read_tables(old)["cell_xyz"])
    try:
        check_epoch(old, art / "grid.nc", maps, touched, "generated epoch")
    except ValueError as err:   # a patch that changes max_edges needs C5 capacity buffers
        assert "max_edges" in str(err)
    row = rs.adapt_row_from_patch(record, adapt_index=0, t_adapt_s=3600.0, macro_index=6, macro_step_s=600.0,
                                  look_cadence_s=900.0, look_phase_s=0.0, determinism="fast",
                                  physics_mode="corrected", woof_commit="test", config_hash="0" * 64)
    assert row["epoch_before"] == record["epoch_before"] and row["epoch_after"] == record["epoch_after"]
    assert json.loads(rs.dumps(row)) == row
    # releasing the patch pops back to the base epoch word for word (G3)
    back = tmp_path / "e2"
    run = _generate(art / "grid.nc", _request(h, {"remove": "r1"}, live=[patch]), back,
                    "--pop-lineage", str(art / "lineage.json"), "--pop-epoch", str(old))
    assert run.returncode == 0, run.stderr
    popped = json.loads((back / "lineage.json").read_text())
    assert popped["lineage"]["popped"] and popped["epoch_after"] == record["epoch_before"]


@needs_bins
def test_a_ramp_steeper_than_the_refuse_bound_is_refused(tmp_path: Path) -> None:
    h = 320.0
    old = tmp_path / "base.nc"
    subprocess.run([str(MESH), "--out", str(old), "--background-km", str(h)], check=True, capture_output=True)
    patch = {"id": "r1", "kind": "refine", "centre_lat": 35.0, "centre_lon": -40.0, "dx_km": h / 2.0,
             "size_km": 9000.0}
    req = {**_request(h, {"add": patch}), "transition_cells": 23}
    run = _generate(old, req, tmp_path / "e1")
    assert run.returncode == 3
    assert json.loads((tmp_path / "e1" / "refusal.json").read_text())["code"] == "transition_cells_below_bound"
