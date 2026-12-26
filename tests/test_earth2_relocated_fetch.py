"""A sealed Earth-2 fetch copied from the CUDA host that wrote it is reused from its new directory.

HealDA v2 runs on CUDA only; a Metal or CPU host consumes the analysis directory produced there.
The receipt's absolute paths name the writing host; reuse reads the copy and still verifies every byte.
No model runtime or GPU is used.
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from woof import earth2_run


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sealed(root: Path) -> dict:
    from netCDF4 import Dataset
    model_id, row = earth2_run.resolve_model("healda-v2")
    root.mkdir(parents=True)
    (root / "analysis").mkdir()
    frame = root / f"earth2-{model_id}-20260115T00-m0000-f0000.nc"
    with Dataset(frame, "w") as nc:
        nc.setncattr("earth2_member", 0)
        nc.setncattr("earth2_generation_seed", 0)
    donor = root / "analysis" / "era5-combined.nc"
    donor.write_bytes(b"donor analysis")
    receipt = {
        "schema": "gpuwm-earth2-fetch-v2", "model": model_id, "source": f"earth2-{model_id}",
        "model_row": row, "model_table_sha256": _sha(earth2_run.TABLE),
        "initial_condition_source": row.get("initial_condition_source", "era5"),
        "cycle": "2026-01-15T00:00:00", "members": [0], "forecast_start_hour": 0, "hours": 0, "area": None,
        "forecast": [str(frame)], "analysis": str(donor),
        "runner": {"output": str(root / f"earth2-{model_id}-20260115T00.nc"), "seed": 0, "members": [0],
                   "files": [{"path": str(frame), "member": 0, "lead_hours": 0, "seed": 0,
                              "bytes": frame.stat().st_size, "sha256": _sha(frame)}]},
        "donor": {"analysis": str(donor), "sha256": _sha(donor),
                  "supplements": {"physical_analysis_surface_data": str(donor)}},
    }
    (root / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    return receipt


def _reuse(root, out):
    model_id, row = earth2_run.resolve_model("healda-v2")
    return earth2_run.reuse_completed(root=root, out=out, model_id=model_id, row=row,
                                      cycle=datetime(2026, 1, 15), hours=0, crop=None,
                                      ic_source=row.get("initial_condition_source", "era5"),
                                      members=[0], forecast_start_hour=0)


def _copy(tmp_path):
    written = tmp_path / "cuda-host" / "healda"
    _sealed(written)
    copied = tmp_path / "metal-host" / "healda"
    shutil.copytree(written, copied)
    shutil.rmtree(written)
    return written, copied


def test_a_copied_sealed_fetch_is_read_from_its_new_directory(tmp_path):
    written, copied = _copy(tmp_path)
    receipt = _reuse(copied, copied)
    assert receipt["runner"]["files"][0]["path"].startswith(str(copied.resolve()))
    assert set(receipt["donor"]["supplements"].values()) == {receipt["donor"]["analysis"]}
    assert receipt["donor"]["analysis"].startswith(str(copied.resolve()))
    listing = (copied / "inputs-m0000.txt").read_text().split()
    assert listing == [receipt["runner"]["files"][0]["path"]]
    arguments = (copied / "prep-arguments.json").read_text()
    assert str(written) not in arguments and str(copied.resolve()) in arguments


def test_a_copied_fetch_reused_into_another_output(tmp_path):
    _, copied = _copy(tmp_path)
    receipt = _reuse(copied, tmp_path / "run")
    assert receipt["forecast"][0].startswith(str(copied.resolve()))
    assert json.loads((tmp_path / "run" / earth2_run.RECEIPT).read_text())["forecast"] == receipt["forecast"]


def test_a_changed_copy_is_refused(tmp_path):
    _, copied = _copy(tmp_path)
    (copied / "analysis" / "era5-combined.nc").write_bytes(b"donor analysiS")
    with pytest.raises(ValueError, match="hash differs"):
        _reuse(copied, copied)


def _hex_generation(tmp_path, area=None):
    from woof.hex import init_sources
    row = next(r for r in json.loads(init_sources.GENERATED_TABLE_PATH.read_text())["sources"]
               if r["id"] == "earth2-healda-v2")
    written = tmp_path / "cuda-host" / "generation"
    receipt = _sealed(written)
    receipt.update(area=area, initial_condition_source=row["generation"]["ic_source"],
                   cycle="2026-01-15T00:00:00+00:00")  # hex passes a UTC-aware cycle
    (written / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    copied = tmp_path / "metal-host" / "init" / "generation"
    shutil.copytree(written, copied)
    shutil.rmtree(written)
    return init_sources, row, written, copied


def test_hex_reuses_a_copied_analysis_generation(tmp_path, monkeypatch):
    init_sources, row, written, copied = _hex_generation(tmp_path)
    monkeypatch.setattr(earth2_run, "run_model", lambda **_: pytest.fail("ran the model"))
    receipt = init_sources.generate(row, init_sources.Cycle.parse("2026-01-15T00"), 0, None, copied)
    assert receipt["hex_binding"]["reused_verified_forecast"] is True
    assert receipt["runner"]["files"][0]["path"] == str(copied / Path(receipt["forecast"][0]).name)


def test_hex_refuses_a_cropped_generation(tmp_path, monkeypatch):
    init_sources, row, _, copied = _hex_generation(tmp_path, area=[24.5, 249.5, 50.5, 290.5])
    monkeypatch.setattr(earth2_run, "run_model", lambda **_: pytest.fail("ran the model"))
    with pytest.raises(Exception, match="different request"):
        init_sources.generate(row, init_sources.Cycle.parse("2026-01-15T00"), 0, None, copied)


def test_hex_rerun_of_a_shared_generation_reads_the_shared_frames(tmp_path, monkeypatch):
    """A generation taken from --earth2-input records the shared folder's frames; a rerun reads them there."""
    from woof.hex import init_sources
    row = next(r for r in json.loads(init_sources.GENERATED_TABLE_PATH.read_text())["sources"]
               if r["id"] == "earth2-healda-v2")
    shared = tmp_path / "shared"
    receipt = _sealed(shared)
    receipt.update(initial_condition_source=row["generation"]["ic_source"], cycle="2026-01-15T00:00:00+00:00",
                   reuse={"root": str(shared)})
    out = tmp_path / "init" / "generation"
    out.mkdir(parents=True)
    (out / earth2_run.RECEIPT).write_text(json.dumps(receipt))
    monkeypatch.setattr(earth2_run, "run_model", lambda **_: pytest.fail("ran the model"))
    result = init_sources.generate(row, init_sources.Cycle.parse("2026-01-15T00"), 0, None, out)
    assert result["runner"]["files"][0]["path"].startswith(str(shared))
