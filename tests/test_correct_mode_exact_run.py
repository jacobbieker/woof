"""An exact run marks its process (WOOF_PHYSICS_EXACT=1) so process-wide fast routes keep their host words.

woof.correct_mode.mark_exact_run is called by the hex forecast door (every route; the mode it resolves) and the WRF run-config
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
        mp_physics = 0
    try:
        config.validate_run_config(Cfg())
    except StopIteration:
        pass
    assert calls == ["exact"]          # no correction key on reads as exact


def test_a_later_correct_run_clears_what_an_exact_run_set_but_not_the_users_variable(monkeypatch):
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    monkeypatch.setattr(correct_mode, "_MARKED", False)
    correct_mode.mark_exact_run("exact")
    assert correct_mode.exact_run()
    correct_mode.mark_exact_run("correct")
    assert not correct_mode.exact_run()
    monkeypatch.setenv(correct_mode.EXACT_RUN_ENV, "1")      # set from outside: left alone
    correct_mode.mark_exact_run("exact")
    correct_mode.mark_exact_run("correct")
    assert correct_mode.exact_run()


def test_the_hex_door_marks_every_exact_route(monkeypatch):
    import argparse
    from woof.hex import forecast_door
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    monkeypatch.setattr(correct_mode, "_MARKED", False)
    forecast_door._physics_mode_fields(argparse.Namespace(physics_mode="exact", physics_correct_skip=None))
    assert correct_mode.exact_run()
    forecast_door._physics_mode_fields(argparse.Namespace(physics_mode="correct", physics_correct_skip=None))
    assert not correct_mode.exact_run()


_TABLE_PROBE = """
import json
from woof.core import kernels
table = {}
for rows in (kernels._FAST_FIX_DEFINES, kernels._FAST_FIX_HEADER_DEFINES):
    for unit, macros in rows.items():
        table.setdefault(unit, set()).update(macros)
print(json.dumps({unit: sorted(m for m in macros if f"#define {m} 1\\n" in kernels.module_source(unit))
                  for unit, macros in table.items()}))
"""


def _switched_on(**settings):
    """The rows of upstream's two repair tables that a fresh process compiles in, by unit."""
    import json
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items()
           if k not in ("GPUWM_NUMERICS", "WOOF_NUMERICS", "GPUWM_WRF_EXACT", "WOOF_WRF_EXACT", correct_mode.EXACT_RUN_ENV)}
    run = subprocess.run([sys.executable, "-c", _TABLE_PROBE], env={**env, **settings}, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.splitlines()[-1])


def test_every_row_of_the_repair_tables_is_off_in_exact_mode():
    """Fast and strict numerics alike; correct mode takes every row under fast numerics and none under strict."""
    from woof.core import kernels
    rows = {}
    for table in (kernels._FAST_FIX_DEFINES, kernels._FAST_FIX_HEADER_DEFINES):
        for unit, macros in table.items():
            rows.setdefault(unit, set()).update(macros)
    on = _switched_on(GPUWM_NUMERICS="fast")
    assert {unit: sorted(macros) for unit, macros in rows.items()} == on
    exact = {correct_mode.EXACT_RUN_ENV: "1"}
    for settings in ({"GPUWM_NUMERICS": "fast", **exact}, {"GPUWM_NUMERICS": "strict", **exact},
                     {"GPUWM_NUMERICS": "strict"}, {"GPUWM_WRF_EXACT": "1"}):
        left = {unit: macros for unit, macros in _switched_on(**settings).items() if macros}
        assert not left, (settings, left)


def test_a_forecast_holds_its_mode_through_the_checks_it_makes(monkeypatch):
    from types import SimpleNamespace

    from woof import config, physics_repairs
    monkeypatch.delenv(correct_mode.EXACT_RUN_ENV, raising=False)
    monkeypatch.setattr(correct_mode, "_MARKED", False)
    seen = []

    @physics_repairs.of_the_run
    def forecast(inputs, *, step):
        correct_mode.mark_exact_run("exact" if seen else "correct")      # a default configuration, checked on the way
        seen.append(physics_repairs.process_mode())
        return step

    values = dict(nx=6, ny=4, nz=5, dx=3000.0, dy=3000.0, ztop=20000.0, dt=20.0, run_seconds=3600.0)
    keys = {key: False for finding in correct_mode.CORRECTIONS for key in finding.keys if hasattr(config.RunConfig, key)}
    exact = config.RunConfig(**values, **keys)
    inputs = SimpleNamespace(experiment=SimpleNamespace(root=SimpleNamespace(run=exact)))
    assert forecast(inputs, step=3) == 3 and seen == ["exact"] and not correct_mode.exact_run()
