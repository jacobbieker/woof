"""A region nudged toward its own boundary series (``woof hex regional --forecast-arg=--nudging=F``).

Host-only: the boundary frames as nudging analyses (woof.hex.fdda_nudging reads lbc_theta / lbc_qv / lbc_u), the plan's
refusals before any download, and the frames the forecast stage hands the door on the analysis clock."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import fdda_nudging as nudging, regional_door

TABLE = '[nudging]\nmode = "grid"\nguv = 3e-4\ngt = 3e-4\ngq = 1e-5\ngfdda_interval_m = {interval}\n'


def _table(tmp_path: Path, interval: float = 60.0, extra: str = "") -> Path:
    path = tmp_path / "nudging.toml"
    path.write_text(TABLE.format(interval=interval) + extra)
    return path


def _lbc(path: Path, when: str, cells: int = 4, edges: int = 9, levels: int = 3) -> Path:
    from netCDF4 import Dataset

    with Dataset(path, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("StrLen", 64)
        for name, size in (("nCells", cells), ("nEdges", edges), ("nVertLevels", levels)):
            d.createDimension(name, size)
        xtime = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        xtime[0, :] = np.array(list(when.ljust(64)), dtype="S1")
        for name, entity, base in (("lbc_theta", "nCells", 300.0), ("lbc_qv", "nCells", 0.01),
                                   ("lbc_u", "nEdges", 5.0)):
            variable = d.createVariable(name, "f4", ("Time", entity, "nVertLevels"))
            count = cells if entity == "nCells" else edges
            variable[0] = base + np.arange(count * levels, dtype=np.float32).reshape(count, levels)
    return path


def test_a_boundary_series_frame_reads_as_an_analysis(tmp_path):
    first = _lbc(tmp_path / "lbc.2025-05-30_12.00.00.nc", "2025-05-30_12:00:00")
    second = _lbc(tmp_path / "lbc.2025-05-30_13.00.00.nc", "2025-05-30_13:00:00")
    frames = nudging.analysis_frames([second, first], start_time="2025-05-30_12:00:00")
    assert [frame.offset_seconds for frame in frames] == [0.0, 3600.0]
    fields = nudging.read_analysis(frames[0], n_cells=4, n_edges=9, n_levels=3)
    assert fields["theta"].shape == (3, 4) and fields["u"].shape == (3, 9)
    assert fields["theta"][1, 0] == np.float32(301.0)  # (level, cell) from lbc's (cell, level)
    controls = nudging.load_config(_table(tmp_path))
    nudging.check_frames(controls, frames, run_seconds=3600.0, dt=60.0)


def test_only_a_nudging_with_no_analyses_of_its_own_reads_the_series():
    assert regional_door._nudging_from_series(["--physics-suite=x", "--nudging=/a.toml"]) == "/a.toml"
    assert regional_door._nudging_from_series(["--nudging", "/a.toml"]) == "/a.toml"
    assert regional_door._nudging_from_series(["--nudging=/a.toml", "--nudging-analysis=/b.nc"]) is None
    assert regional_door._nudging_from_series(["--nudging-surface-analysis=/s.nc", "--nudging=/a.toml"]) is None
    assert regional_door._nudging_from_series(["--obs-nudging=/o.toml"]) is None


def test_the_plan_refuses_what_the_series_cannot_give(tmp_path):
    refusal = regional_door._nudging_plan_refusal
    assert refusal(str(_table(tmp_path)), minute_start=False, interval_hours=1) is None
    assert refusal(str(_table(tmp_path, 180.0)), minute_start=False, interval_hours=3) is None
    assert "HEX_NUDGING_ANALYSIS_CLOCK" in refusal(str(_table(tmp_path, 90.0)), minute_start=False, interval_hours=1)
    assert "minute start" in refusal(str(_table(tmp_path)), minute_start=True, interval_hours=1)
    spectral = tmp_path / "spectral.toml"
    spectral.write_text('[nudging]\nmode = "spectral"\nguv = 3e-4\ngfdda_interval_m = 60.0\nconvention = "regional"\n')
    assert "HEX_NUDGING_CONVENTION" in refusal(str(spectral), minute_start=False, interval_hours=1)
    assert "HEX_NUDGING_ANALYSES_SHORT" in refusal(str(_table(tmp_path, 180.0)), minute_start=False,
                                                   interval_hours=1, hours=4, series_hours=4)
    assert refusal(str(_table(tmp_path, 120.0)), minute_start=False, interval_hours=1, hours=4, series_hours=4) is None
    (tmp_path / "typo.toml").write_text('[nudging]\nmode = "grid"\nguv = 3e-4\ngfdda_intervl_m = 60.0\n')
    assert refusal(str(tmp_path / "typo.toml"), minute_start=False, interval_hours=1)
    assert "does not exist" in refusal(str(tmp_path / "missing.toml"), minute_start=False, interval_hours=1)


def test_the_forecast_reads_the_series_frames_on_the_analysis_clock(tmp_path):
    series = tmp_path / "lbc"
    series.mkdir()
    for hour in range(12, 15):
        (series / f"lbc.2025-05-30_{hour:02d}.00.00.nc").write_bytes(b"")
    value = {"nudging_analyses": {"config": str(_table(tmp_path, 120.0))}, "start_time": "2025-05-30_12:00:00",
             "hours": 2}
    notes = []
    flags = regional_door._series_analyses(value, series, SimpleNamespace(note=notes.append))
    assert flags == [f"--nudging-analysis={series / f'lbc.2025-05-30_{hour}.00.00.nc'}" for hour in (12, 14)]
    assert "2 analyses every 120 min" in notes[-1]
    # A 3 h run needs the 240 min frame, past the series' end: refused by name.
    value["hours"] = 3
    with pytest.raises(regional_door.RegionalRefusal, match="HEX_NUDGING_ANALYSES_SHORT.*2025-05-30_16:00:00"):
        regional_door._series_analyses(value, series, SimpleNamespace(note=notes.append))
    # gfdda_end_h ends the window early: the 120 min frame is the last one read.
    value["nudging_analyses"]["config"] = str(_table(tmp_path, 120.0, "gfdda_end_h = 2.0\n"))
    assert len(regional_door._series_analyses(value, series, SimpleNamespace(note=notes.append))) == 2
