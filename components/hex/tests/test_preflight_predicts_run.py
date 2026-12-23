"""``--preflight`` answers as the forecast does for a limited-area setup.

THE BREAKAGE THIS PREVENTS: preflight exited 1 on a setup no proven class admits, while the forecast records that
answer and runs. Host-only: the driver, the bind and the card are stand-ins."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import forecast_door as door
from woof.hex import regional_contract_receipt as rcr
from woof.hex.cuda_backend import regional_admission as ra

from test_forecast_door import GIB, _namespace, _registry  # noqa: E402
from test_regional_experimental_classes import _fake_deck_runner, _write_synthetic_cull  # noqa: E402

MINTED_EDGE_M, UNMINTED_EDGE_M, DT = 869.251, 784.136, 5.0


def _case(tmp_path, monkeypatch, *, finest_m, free_gib=15):
    """The door's arguments over a synthetic cull, with the card and the driver stood in."""
    from woof.hex import kernel_prewarm

    paths = _write_synthetic_cull(tmp_path, finest_m=finest_m)
    if finest_m == MINTED_EDGE_M:
        ledger = tmp_path / "ledger"
        rcr.generate_local_contract_receipt(
            paths["grid"], out=ledger / "cull.json", dt_seconds=DT, static=paths["static"],
            init=paths["init"], lbc_dir=tmp_path, deck_runner=_fake_deck_runner(paths["digest"]))
        monkeypatch.setenv(ra.CONTRACT_LEDGER_ENVIRONMENT, str(ledger))
    monkeypatch.delenv(ra.EXPERIMENTAL_DT_ENVIRONMENT, raising=False)
    started = []
    monkeypatch.setattr(kernel_prewarm, "install_recorder", lambda: None)
    monkeypatch.setattr(kernel_prewarm, "start_replay", lambda: None)
    monkeypatch.setattr(door, "load_registry", lambda repo: _registry())
    monkeypatch.setattr(door, "_load_drivers",
                        lambda repo: (object(), SimpleNamespace(main=lambda argv: started.append(argv) or 0)))
    monkeypatch.setattr(door, "_bind", lambda binding, driver, request: {
        "rebound": True, "timestep_admission": {"requested_dt_seconds": DT}})
    monkeypatch.setattr(door, "measure_device_memory", lambda: (free_gib * GIB, 16 * GIB))
    card = door.card_profile_from_attributes(
        "stand-in", {"MultiProcessorCount": 84, "MaxThreadsPerMultiProcessor": 2048})
    monkeypatch.setattr(door, "read_card_profile", lambda device=0: card)
    monkeypatch.setattr(door, "admit_architecture", lambda: {"sm": "12.0", "basis": "stand-in"})
    resolve = door.resolve_request

    def resolved(arguments, **kwargs):
        request = resolve(arguments, **kwargs)
        return dataclasses.replace(request, grid=paths["grid"], static=paths["static"], dt_seconds=DT,
                                   input_problems=())

    monkeypatch.setattr(door, "resolve_request", resolved)

    def arguments(**overrides):
        work = tmp_path / ("preflight" if overrides.get("preflight") else "run")
        work.mkdir()
        return _namespace(work, physics_suite="arwen_mpas_column", receipt=work / "receipt.json",
                          gpuwm_checkout=str(Path(door.__file__).resolve().parents[2]), **overrides)

    return arguments, started


def _preflight(arguments):
    args = arguments(preflight=True)
    request = door.resolve_request(args, registry=_registry())
    rc = door._run_preflight(request, _registry(), started=0.0)
    return rc, json.loads(args.receipt.read_text())


@pytest.mark.parametrize("finest_m, admitted", [(MINTED_EDGE_M, True), (UNMINTED_EDGE_M, False)])
def test_preflight_and_run_agree_on_the_class(tmp_path, monkeypatch, capsys, finest_m, admitted):
    arguments, started = _case(tmp_path, monkeypatch, finest_m=finest_m)
    rc, receipt = _preflight(arguments)
    assert rc == 0 and receipt["preflight_problems"] == []
    assert receipt["regional_admission"]["admitted"] is admitted
    assert bool(receipt["preflight_warnings"]) is not admitted
    del started[:]
    door.run_forecast(arguments())     # raises if refused; the stand-in driver writes no history
    assert len(started) == 1
    out = capsys.readouterr().out
    assert ("no proven class admits this setup" in out) is not admitted
    assert "REFUSED" not in out


def test_preflight_and_run_agree_on_a_refusal(tmp_path, monkeypatch):
    arguments, started = _case(tmp_path, monkeypatch, finest_m=UNMINTED_EDGE_M, free_gib=0)
    rc, receipt = _preflight(arguments)
    assert rc == 1 and receipt["preflight_problems"]
    del started[:]
    with pytest.raises(door.ForecastDoorRefusal):
        door.run_forecast(arguments())
    assert not started
