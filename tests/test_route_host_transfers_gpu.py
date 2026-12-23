"""A nested and a global hex step's host<->device transfers, by name and count.

The same lists as test_step_host_transfers_gpu.py (its docstring says what to do with a new transfer), for the
routes it does not run.  On Metal they also name an operation that falls back to NumPy inside a step.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

cp = pytest.importorskip("cupy")

from conftest import requires_gpu
import _numerics_child
from _host_transfers import count_transfers
from test_step_host_transfers_gpu import _check

pytestmark = requires_gpu

STEPS = 4
#: The most transfers in the last four parent steps of a nested forecast.
NESTED = {
    # The step's status words and counters, one parent and three child steps: copied without a wait, judged a step later.
    ("read", "core/lagged_health.py:sink"): 4 * STEPS,
    ("read", "core/lagged_health.py:_ledger_snapshot"): 4 * STEPS,
    # The whole-state check every fourth step, one per domain: its verdict, and its table when the state's arrays changed.
    ("read", "core/health.py:submit"): 2,
    ("upload", "core/health.py:_refresh"): 2,
}
#: The most transfers in the last four steps of a dry global hex forecast.
HEX_GLOBAL = {
    # The step's validation flag, which stops a bad state before the next step reads it.  The clip of negative
    # scalars reads once more inside CuPy's own putmask; the Metal facade's does not.
    ("read", "hex/cuda_driver.py:_step_device_v841"): (1 if getattr(cp, "__woof_facade__", False) else 2) * STEPS,
}


def _second_half(run):
    """Transfers of the last half of ``run(steps)``: the longer run's count less the shorter one's.

    What a run makes once, at its start or end, cancels."""
    counts = []
    for steps in (STEPS, 2 * STEPS):
        with count_transfers() as seen:
            run(steps)
        cp.cuda.runtime.deviceSynchronize()
        assert any(kind == "read" for kind, _ in seen), "the recorder saw nothing"
        counts.append(seen)
    return Counter(counts[1]) - Counter(counts[0])


@pytest.mark.parametrize("feedback", [0, 1])
def test_a_nested_step_makes_only_the_listed_transfers(monkeypatch, feedback):
    from tilestream import test_moving_nest as moving
    from tilestream import test_nest_executor as executor
    from woof.core.model import execute_experiment

    monkeypatch.setattr(executor, "PARENT_DT", 15.0)
    monkeypatch.setattr(executor, "I_PARENT_START", 20)
    monkeypatch.setattr(executor, "J_PARENT_START", 20)

    def run(steps):
        cfg = moving.parent_cfg(nx=64, ny=64, nz=24, dt=15.0, run_seconds=15.0 * steps, bl_pbl_physics=1,
                                sf_sfclay_physics=1, cu_physics=0)
        state, geography = moving.build_parent(cfg, boundaries=moving.domain_boundaries(cfg, seconds=21600))
        exp = replace(executor.experiment(cfg, moving.child_cfg(cfg, nx=27, ny=27), steps=steps), feedback=feedback)
        model = executor.assemble(exp, state, geography.grid, feedback=feedback)
        if feedback:
            executor.initial_feedback(model)
        execute_experiment(model, validate_state=True, pool_trim_per_period=False)
        assert model.node(2).coupler.force_count == steps

    run(1)                                      # compiles, and fills the tables a process keeps
    _check(_second_half(run), NESTED)


def test_a_global_hex_step_makes_only_the_listed_transfers():
    from woof.verify.cases import hex_obstacles as case

    _, driver, _ = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)

    def run(steps):
        for _ in range(steps):
            driver.atmosphere = driver.step_device().atmosphere

    run(1)
    _check(_second_half(run), HEX_GLOBAL)


@pytest.mark.parametrize("module, tests", [
    ("test_route_host_transfers_gpu.py", ["test_a_nested_step_makes_only_the_listed_transfers",
                                          "test_a_global_hex_step_makes_only_the_listed_transfers"]),
    ("test_step_host_transfers_gpu.py", ["test_a_resident_step_makes_only_the_listed_transfers",
                                         "test_a_streamed_step_uploads_each_tiles_forcing_once"]),
], ids=["routes", "step"])
def test_the_lists_hold_in_fast_numerics(module, tests):
    """A forecast's own mode: fast and unordered.  The tests above run as the suite does, strict and ordered."""
    _numerics_child.run(Path(__file__).with_name(module), tests, "fast", "0", unset=["WOOF_DETERMINISTIC"])
