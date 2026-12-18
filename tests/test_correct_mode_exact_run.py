"""An exact run marks its process (WOOF_PHYSICS_EXACT=1) so process-wide fast routes keep their host words.

woof.correct_mode.mark_exact_run is called by the hex forecast door (exact physics mode) and the WRF run-config
battery (woof.config.validate_run_config); the Metal facade's fast binary64 routes read it
(woof.backend.facade._ops._f64_fast)."""

from woof import correct_mode


def test_mark_exact_run_only_for_exact(monkeypatch):
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    assert correct_mode.mark_exact_run("correct") is False
    assert not correct_mode.exact_run()
    assert correct_mode.mark_exact_run("exact") is True
    assert correct_mode.exact_run()
    assert correct_mode.exact_run({correct_mode.EXACT_RUN_ENV: "1"})
    assert not correct_mode.exact_run({})


def test_run_config_battery_marks_an_exact_run(monkeypatch):
    from woof import config
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    calls = []
    monkeypatch.setattr(correct_mode, "mark_exact_run", lambda mode: calls.append(mode))
    monkeypatch.setattr("woof.dfi_control.validate_dfi", lambda cfg: (_ for _ in ()).throw(StopIteration))

    class Cfg:
        pass
    try:
        config.validate_run_config(Cfg())
    except StopIteration:
        pass
    assert calls == ["exact"]          # no correction key on reads as exact
