"""``woof rda run --engine 4dvar --area global`` (fork; "RDA anywhere", item A5): inputs, the device-memory refusal,
the driver's argument vector, the cycle receipt and ``woof rda coverage --area global``.  The driver is mocked: no
GPU, no data."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from unittest import mock

import netCDF4 as nc
import numpy as np
import pytest

from woof_rda import area as rda_area
from woof_rda import cli, coverage, global_run
from woof_rda.errors import InsufficientVramError, MissingDataError, RefusedInputError

T0 = "2026-12-12T00:00:00Z"
T0_EP = dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc).timestamp()


def _grid(path: Path, cells: int = 12, edges: int = 30, open_edges: int = 0) -> Path:
    with nc.Dataset(str(path), "w") as g:
        g.on_a_sphere = "YES"
        g.sphere_radius = 1.0
        g.createDimension("nCells", cells)
        g.createDimension("nEdges", edges)
        g.createDimension("TWO", 2)
        v = g.createVariable("dcEdge", "f8", ("nEdges",))
        v[:] = np.full(edges, 120000.0 / 6371229.0)
        coe = np.ones((edges, 2), dtype=np.int32)
        coe[:open_edges, 1] = 0
        g.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = coe
    return path


def _init(path: Path, xtime: str = "2026-12-12_00:00:00", cells: int = 12, levels: int = 55) -> Path:
    with nc.Dataset(str(path), "w") as d:
        d.createDimension("Time", None)
        d.createDimension("StrLen", 64)
        d.createDimension("nCells", cells)
        d.createDimension("nVertLevels", levels)
        x = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        x[0, :] = nc.stringtoarr(xtime, 64)
    return path


def _obs(obs_dir: Path, rel_min=(0.0, 10.0, 600.0), withheld=(0, 0, 0)) -> Path:
    obs_dir.mkdir(parents=True, exist_ok=True)
    for name in global_run.OBS_FAMILIES:
        np.savez(obs_dir / f"{name}.npz", lat=np.zeros(len(rel_min)), epoch=T0_EP + 60.0 * np.asarray(rel_min),
                 split_withheld=np.asarray(withheld, dtype=bool))
    return obs_dir


def _work(tmp_path: Path, **init_kw) -> Path:
    work = tmp_path / "hexglobal"
    (work / "init").mkdir(parents=True)
    grid = _grid(tmp_path / "x1.40962.grid.nc")
    init = _init(work / "init" / "init.nc", **init_kw)
    plan = {"schema": "gpuwm-hex.global-plan/v1", "row": {"id": "global-120km"}, "source": "gfs",
            "cycle": "2026-12-12T00", "mesh": {"id": "x1.40962", "cells": 40962, "nominal_dx_m": 120000.0},
            "paths": {"grid": str(grid), "init": str(init)}}
    (work / "global-plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return work


def _driver_receipt(out_dir: Path) -> None:
    (out_dir / global_run.DRIVER_RECEIPT_NAME).write_text(json.dumps({
        "da_convergence": {"iters_completed": 6, "J_init": 1000.0, "J_final": 819.0, "cost_drop_pct": 18.1,
                           "Jo_init": 1000.0, "Jo_final": 780.0, "jo_drop_pct": 22.0},
        "obs_partition": {"total_assimilated_scalars": 201172,
                          "by_family": {"global_raob": {"assimilated_scalars": 1172},
                                        "global_gpsro": {"assimilated_scalars": 200000}}},
        "vram_monitor": {"max_gpu_peak_gib": 30.0, "metal_peak_gib": 12.9, "process_peak_rss_gib": 4.0},
        "peak_vram_gib_max": 30.0, "total_wall_s": 100.0}), encoding="utf-8")


class _Run:
    """The mocks of one run: backend, device, driver."""

    def __init__(self, backend: str = "cuda", free_gib: float = 45.0, rc: int = 0):
        self.argv = None
        self.backend, self.free_gib, self.rc = backend, free_gib, rc

    def launch(self, argv, log_path, backend):
        self.argv = list(argv)
        log_path.write_text("driver log\n", encoding="utf-8")
        if self.rc == 0:
            _driver_receipt(Path(argv[argv.index("--out-dir") + 1]))
        return {"rc": self.rc, "wall_s": 108.0, **({"process_peak_gib": 16.2} if backend == "cuda" else {})}

    def __enter__(self):
        self._ps = [mock.patch("woof_rda.device.backend", return_value=self.backend),
                    mock.patch.object(global_run, "device_available", return_value=("Test GPU", self.free_gib)),
                    mock.patch.object(global_run, "launch", side_effect=self.launch)]
        for p in self._ps:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._ps:
            p.stop()


def _args(tmp_path: Path, *extra: str) -> list:
    return ["run", "--engine", "4dvar", "--area", "global", "--start", T0, "--out-dir", str(tmp_path / "out"), *extra]


def test_memory_estimate_is_anchored_on_the_measured_run():
    for be, gib in (("cuda", 17.5), ("mlx", 13.0)):
        assert global_run.estimate_device_gib(40962, 122880, 55, 6, be)["need_gib"] == pytest.approx(gib, abs=0.01)
    small = global_run.estimate_device_gib(40962, 122880, 55, 3, "cuda")["need_gib"]
    big = global_run.estimate_device_gib(2621442, 7864320, 55, 20, "cuda")["need_gib"]
    assert small < 17.5 < 48.0 < big
    assert [global_run.default_dt_s(x) for x in (120.0, 60.0, 30.0, 15.0, 3.0)] == [300.0, 300.0, 180.0, 90.0, 30.0]


def test_the_15km_mesh_is_refused_by_name_with_its_size():
    mesh = {"name": "x1.2621442", "cells": 2621442, "levels": 55}
    need = global_run.estimate_device_gib(2621442, 7864320, 55, 20, "cuda")
    with pytest.raises(InsufficientVramError) as exc:
        global_run.check_fits(mesh, 20, need, 47.5, None, "RTX A6000", "cuda")
    msg = str(exc.value)
    assert "x1.2621442 (2,621,442 cells" in msg and "47.5 GiB available" in msg and "CUDA" in msg
    assert f"{need['need_gib']:.1f} GiB" in msg
    # a --max-vram-gib cap below the free memory is what the fit is held to, and named
    ok = global_run.estimate_device_gib(40962, 122880, 55, 6, "mlx")
    assert global_run.check_fits({"name": "x1.40962", "cells": 40962, "levels": 55}, 6, ok, 90.0, 60.0, "M3", "mlx") == 60.0
    with pytest.raises(InsufficientVramError, match=r"Metal device M3.*--max-vram-gib 12"):
        global_run.check_fits({"name": "x1.40962", "cells": 40962, "levels": 55}, 6, ok, 90.0, 12.0, "M3", "mlx")


def test_global_run_from_a_hex_work_dir(tmp_path, capsys):
    work = _work(tmp_path)
    obs = _obs(tmp_path / "obs")
    with _Run() as r:
        assert cli.main(_args(tmp_path, "--hex-work-dir", str(work), "--obs-dir", str(obs), "--gpu", "1")) == 0
    a = r.argv
    assert a[:3] == [sys.executable, "-m", global_run.DRIVER_MODULE]
    opt = {a[i]: a[i + 1] for i in range(3, len(a) - 1) if a[i].startswith("--") and not a[i + 1].startswith("--")}
    assert opt["--gpus"] == "1" and opt["--dt-s"] == "300" and opt["--window-minutes"] == "30"
    assert opt["--max-iters"] == "6" and opt["--max-vram-gib"] == "45" and opt["--start-time-iso"] == T0
    assert opt["--grid-nc"].endswith("x1.40962.grid.nc") and opt["--init-nc"].endswith("init/init.nc")
    assert "--true-obs-time" in a and "--no-fd-check" in a
    rec = json.loads((tmp_path / "out" / global_run.RECEIPT_NAME).read_text())
    assert rec["schema"] == global_run.RECEIPT_SCHEMA and rec["area"]["kind"] == "global"
    assert rec["mesh"]["name"] == "x1.40962" and rec["mesh"]["levels"] == 55 and rec["mesh"]["dx_km"] == 120.0
    assert rec["mesh"]["hex_plan"]["row"] == "global-120km"
    # the window takes rows within 7.5 min of 0..30 min: 0 and 10 min, not 600
    assert rec["observations"]["train_rows_in_window"] == {n: 2 for n in global_run.OBS_FAMILIES}
    assert rec["observations"]["assimilated_scalars"] == 201172
    assert rec["cost"]["J_reduction_pct"] == 18.1 and rec["window"]["iterations"] == 6
    assert rec["device"] == {"backend": "cuda", "gpu": 1, "name": "Test GPU", "free_gib_at_launch": 45.0,
                             "max_vram_gib": 45.0}
    assert rec["memory"]["peak_gib"] == 16.2 and rec["memory"]["card_peak_gib"] == 30.0
    assert rec["memory"]["estimate_gib"] > 0 and "measured" in rec["memory"]["estimate_basis"]
    assert rec["forecast"] is None
    assert "[global] done: J 1,000.0 -> 819.0 (-18.1%)" in capsys.readouterr().out


def test_global_run_on_metal_with_explicit_paths(tmp_path):
    grid = _grid(tmp_path / "mesh.grid.nc")
    init = _init(tmp_path / "init.nc")
    obs = _obs(tmp_path / "obs")
    with _Run(backend="mlx", free_gib=80.0) as r:
        assert cli.main(_args(tmp_path, "--grid-nc", str(grid), "--init-nc", str(init), "--obs-dir", str(obs),
                              "--max-vram-gib", "60", "--window-minutes", "15", "--max-iters", "2")) == 0
    a = r.argv
    assert a[a.index("--gpus") + 1] == "0" and a[a.index("--max-vram-gib") + 1] == "60"
    assert a[a.index("--window-minutes") + 1] == "15" and a[a.index("--max-iters") + 1] == "2"
    rec = json.loads((tmp_path / "out" / global_run.RECEIPT_NAME).read_text())
    assert rec["mesh"]["name"] == "mesh" and rec["mesh"]["dx_km"] == pytest.approx(120.0)
    assert rec["memory"]["peak_gib"] == 12.9 and rec["memory"]["card_peak_gib"] is None
    with _Run(backend="mlx"):
        assert cli.main(_args(tmp_path, "--grid-nc", str(grid), "--init-nc", str(init), "--obs-dir", str(obs),
                              "--gpu", "1")) == 3


def test_raw_dir_is_ingested_over_the_gdas_cycle(tmp_path):
    work = _work(tmp_path)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "gdas.t00z.prepbufr.nr").write_bytes(b"x")
    seen = {}

    def ingest(raw_dir, out_dir, start, end, mesh_archive_bytes=0):
        seen.update(raw=raw_dir, start=start, end=end)
        _obs(out_dir)
        return {"families": {n: {"obs_train": 3} for n in global_run.OBS_FAMILIES}}

    with _Run() as r, mock.patch("woof_rda.engines.global_4dvar.obs_ingest.ingest_global_obs", side_effect=ingest):
        assert cli.main(_args(tmp_path, "--hex-work-dir", str(work), "--raw-dir", str(raw))) == 0
    assert (seen["start"], seen["end"]) == ("2026-12-11T21:00:00Z", "2026-12-12T03:00:00Z")
    assert r.argv[r.argv.index("--obs-dir") + 1] == str((tmp_path / "out" / "obs").resolve())
    rec = json.loads((tmp_path / "out" / global_run.RECEIPT_NAME).read_text())
    assert rec["observations"]["ingested"]["files"] == ["gdas.t00z.prepbufr.nr"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with _Run():
        assert cli.main(_args(tmp_path, "--hex-work-dir", str(work), "--raw-dir", str(empty))) == 4


def test_refusals_by_name(tmp_path, capsys):
    work = _work(tmp_path)
    obs = _obs(tmp_path / "obs")
    base = ("--hex-work-dir", str(work), "--obs-dir", str(obs))

    def refused(rc, words, *extra, run=None):
        with run or _Run():
            assert cli.main(_args(tmp_path, *extra)) == rc
        assert words in capsys.readouterr().err

    refused(3, "UNSUPPORTED FLAG FOR --area global: --background", *base, "--background", "gfs")
    refused(3, "UNSUPPORTED FLAG FOR --area global: --config", *base, "--config", "x.yaml")
    refused(3, "UNSUPPORTED FLAG FOR --area global: --gpus", *base, "--gpus", "0,1")
    refused(3, "UNSUPPORTED --physics-mode exact", *base, "--physics-mode", "exact")
    refused(4, "exactly one of --obs-dir", "--hex-work-dir", str(work))
    refused(3, "not both", *base, "--raw-dir", str(obs))
    refused(3, "UNSUPPORTED FLAG FOR --area global: --profile", *base, "--profile", "1km")
    lam = tmp_path / "lam"
    lam.mkdir()
    refused(3, "has 4 boundary edges (a limited-area mesh)", "--grid-nc", str(_grid(lam / "lam.grid.nc", open_edges=4)),
            "--init-nc", str(_init(lam / "init.nc")), "--obs-dir", str(obs))
    refused(4, "MISSING GLOBAL MESH", "--obs-dir", str(obs))
    refused(4, "NO GLOBAL PLAN", "--hex-work-dir", str(tmp_path), "--obs-dir", str(obs))
    refused(3, "NO GPU BACKEND", *base, run=_Run(backend="host"))
    refused(5, "GLOBAL MESH DOES NOT FIT", *base, run=_Run(free_gib=5.0))
    late = _work(tmp_path / "late", xtime="2026-12-12_06:00:00")
    refused(3, "INIT NOT VALID AT T0", "--hex-work-dir", str(late), "--obs-dir", str(obs))
    stale = _obs(tmp_path / "stale", rel_min=(-60.0, 600.0, 5.0), withheld=(0, 0, 1))
    refused(4, "NO OBSERVATIONS for the global cycle", "--hex-work-dir", str(work), "--obs-dir", str(stale))
    (obs / "global_gpsro.npz").unlink()
    refused(4, "MISSING GLOBAL OBSERVATIONS", *base)
    obs = _obs(tmp_path / "obs")
    refused(1, "global 4D-Var driver failed (rc=7)", *base, run=_Run(rc=7))
    # the global flags mean nothing to the regional engines, and the fast engine still refuses a global area
    with mock.patch("woof_rda.engines.fourdvar.runner.run_full_cycle") as regional:
        assert cli.main(["run", "--engine", "4dvar", "--area", "box:3,7,50,54", "--start", T0, "--mesh-receipt",
                         "m.json", "--obs-dir", str(obs), "--out-dir", str(tmp_path / "o"), "--raw-dir", "x"]) == 3
        regional.assert_not_called()
    assert "UNSUPPORTED FLAG --raw-dir: only with --engine 4dvar --area global" in capsys.readouterr().err
    assert cli.main(["run", "--engine", "fast", "--area", "global", "--out-dir", str(tmp_path)]) == 3
    assert "global 4D-Var" in capsys.readouterr().err


def test_coverage_says_the_global_engine_runs_and_what_it_needs(capsys):
    rep = coverage.report(rda_area.parse("global"))
    g = rep["engines"]["4dvar"]
    assert g["runs"] and g["reason"] is None and "--gpus <one id>" in g["driver"]
    assert any("--hex-work-dir" in n for n in g["needs"]) and any("prepbufr" in n for n in g["needs"])
    est = {(r["mesh"].split()[0], r["backend"]): r["need_gib"] for r in g["memory_estimates"]}
    assert est[("120", "cuda")] == pytest.approx(17.5, abs=0.01) and est[("120", "mlx")] == pytest.approx(13.0, abs=0.01)
    assert est[("15", "cuda")] > 48.0
    assert not rep["engines"]["fast"]["runs"] and "missing" not in rep
    assert all(r["status"] in ("not seen", "seen; the global 4D-Var has no term for it") for r in rep["satellite"])
    assert cli.main(["coverage", "--area", "global"]) == 0
    out = capsys.readouterr().out
    assert "engine 4dvar  runs" in out and "needs: a global MPAS mesh" in out and "40,962 cells" in out


def test_launch_runs_the_driver_and_logs_its_output(tmp_path, capsys):
    log = tmp_path / "driver.log"
    code = "import sys; print('step 1'); print('caf\\u00e9'); sys.exit(3)"
    res = global_run.launch([sys.executable, "-c", code], log, "mlx")
    assert res["rc"] == 3 and "process_peak_gib" not in res and res["wall_s"] >= 0.0
    assert log.read_text(encoding="utf-8").splitlines() == ["step 1", "caf\u00e9"]
    assert "step 1" in capsys.readouterr().out
    with mock.patch.object(global_run, "_cuda_process_mib", return_value=None):
        res = global_run.launch([sys.executable, "-c", "pass"], log, "cuda")
    assert res["rc"] == 0 and res["process_peak_gib"] is None


def test_launch_runs_the_driver_from_the_output_directory(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    res = global_run.launch([sys.executable, "-c", "import os; print(os.getcwd())"], out / "driver.log", "mlx")
    assert res["rc"] == 0
    assert Path((out / "driver.log").read_text(encoding="utf-8").strip()).resolve() == out.resolve()


def test_default_budget_is_the_drivers_60_not_the_free_memory():
    assert global_run.resolve_default_cap(95.7) == 60.0
    assert global_run.resolve_default_cap(64.0) == 60.0
    assert global_run.resolve_default_cap(45.9) == 45.0
