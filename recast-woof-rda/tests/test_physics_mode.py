"""The forecast legs' physics mode (fork; plan item I3, decision D9): both engines pass it to every hex forecast,
record it in the cycle receipt, and exact mode runs only where it reproduces upstream WOOF-RDA 1.2.4's forecast."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from woof_rda import cli, physics_mode
from woof_rda.engines.fast import cycle_driver
from woof_rda.engines.fourdvar import runner
from woof_rda.errors import RefusedInputError


def _fourdvar_cmd(tmp_path: Path, mode):
    return runner.build_gpuwm_hex_forecast_cmd(
        mesh_row="q3.test", grid_nc=tmp_path / "g.nc", static_nc=tmp_path / "s.nc", init_nc=tmp_path / "init.nc",
        lbc_dir=tmp_path / "lbc", start_time_mpas="2025-03-15_18:00:00", hours=3.0, out_dir=tmp_path / "fc",
        scratch_dir=tmp_path / "sc", physics_mode=mode)


def _mode_of(cmd):
    assert cmd.count("--physics-mode") == 1, cmd
    return cmd[cmd.index("--physics-mode") + 1]


@pytest.mark.parametrize("mode", [None, "correct", "exact"])
def test_the_fourdvar_forecast_names_correct_mode(tmp_path, mode):
    # Upstream 1.2.4 passes no --physics-mode; its door default is correct mode, so both RDA modes name it.
    assert _mode_of(_fourdvar_cmd(tmp_path, mode)) == "correct"


@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_fast_forecast_names_correct_mode(tmp_path, monkeypatch, mode):
    seen = {}

    class _Proc:
        def __init__(self, cmd, **kw):
            seen["cmd"] = [str(a) for a in cmd]

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(cycle_driver.subprocess, "Popen", _Proc)
    monkeypatch.setattr(cycle_driver, "FORECAST_PHYSICS_MODE", mode)
    mesh_info = {"mesh_row": "q3.test", "grid_nc": "g.nc", "static_nc": "s.nc", "lbc_dir": "lbc",
                 "mesh_rows_json": "rows.json"}
    cycle_driver.run_hrrrv5_gpu(0, mesh_info, {"engine": {}}, tmp_path / "init.nc", "2025-03-15_18:00:00", 0.5, 15,
                                tmp_path / "fc", "t", 18.0)
    assert _mode_of(seen["cmd"]) == "correct"


def test_the_door_default_upstream_rda_ran_is_correct_mode():
    # Exact mode's argument: the explicit --physics-mode correct is what upstream 1.2.4's door ran by default.
    from woof.hex import correct_mode, forecast_door

    assert forecast_door.PHYSICS_MODE_DEFAULT == "correct"
    assert correct_mode.DEFAULT_PHYSICS_MODE == "correct"


def test_this_trees_hrrrv5_corrections_are_upstream_1_2_4s():
    # Fails when the fork adds (or drops) a correction on RDA's forecast route: then the two modes part and exact
    # mode needs a way to leave the fork's addition out before it can run again.
    assert physics_mode.resolved_corrections("hrrrv5") == physics_mode.UPSTREAM_1_2_4_CORRECTIONS["hrrrv5"]


def test_the_receipt_records_the_mode():
    for mode in ("correct", "exact"):
        rec = physics_mode.receipt_record(mode, "hrrrv5")
        assert rec["mode"] == mode
        assert rec["forecast_argv"] == ["--physics-mode", "correct"]
        assert rec["forecast_corrections"] == ["RC1", "TP4", "TP5", "TP6", "TP7", "TP8", "TP9"]
        assert rec["upstream_corrections"] == rec["forecast_corrections"]


def test_exact_refuses_what_it_cannot_reproduce(monkeypatch):
    monkeypatch.setattr(physics_mode, "resolved_corrections", lambda suite: frozenset({"RC1", "TP4", "XX9"}))
    with pytest.raises(RefusedInputError, match=r"added \['XX9'\]"):
        physics_mode.receipt_record("exact", "hrrrv5")
    rec = physics_mode.receipt_record("correct", "hrrrv5")
    assert rec["forecast_corrections"] == ["RC1", "TP4", "XX9"]
    with pytest.raises(RefusedInputError, match="no recorded correction set"):
        physics_mode.receipt_record("exact", "mesoscale_reference")

    def boom(suite):
        raise ValueError("no such suite")

    monkeypatch.setattr(physics_mode, "resolved_corrections", boom)
    with pytest.raises(RefusedInputError, match="did not resolve"):
        physics_mode.receipt_record("exact", "hrrrv5")
    assert "no such suite" in physics_mode.receipt_record("correct", "hrrrv5")["forecast_corrections_error"]
    with pytest.raises(RefusedInputError, match="INVALID --physics-mode"):
        physics_mode.validate("native")


def test_run_forwards_the_mode(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = []
    with mock.patch.object(cycle_driver, "main", side_effect=lambda argv: seen.append(list(argv)) or 0):
        assert cli.main(["run", "--engine", "fast", "--gpus", "0", "--out-dir", "o"]) == 0
        assert cli.main(["run", "--engine", "fast", "--gpus", "0", "--out-dir", "o", "--physics-mode", "exact"]) == 0
    assert [a[a.index("--physics-mode") + 1] for a in seen] == ["correct", "exact"]
    assert cycle_driver.build_arg_parser().parse_args(["--out-dir", "o"]).physics_mode == "correct"

    kw = {}
    with mock.patch.object(runner, "run_full_cycle", side_effect=lambda **k: kw.update(k) or {}), \
         mock.patch.object(cli, "_fourdvar_publish"):
        rc = cli.main(["run", "--engine", "4dvar", "--start", "2025-03-15T18:00:00Z", "--mesh-receipt", "m.json",
                       "--obs-dir", ".", "--out-dir", "o4", "--physics-mode", "exact"])
    assert rc == 0 and kw["physics_mode"] == "exact"
    assert cli.main(["run", "--engine", "fast", "--physics-mode", "native"]) == 3
    assert "--physics-mode" in capsys.readouterr().err
