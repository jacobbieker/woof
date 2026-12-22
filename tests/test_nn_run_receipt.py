"""The ``--nn`` seat's close-time receipt reaches the config route's records."""

import dataclasses
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from woof import runtime, supervisor

RECEIPT = {"mode": "tap", "scheme": "mynn", "calls": 7, "samples": 3}


@pytest.mark.parametrize("cls", [runtime.RealCaseRunSummary, runtime.ExperimentRunSummary])
def test_the_run_summaries_carry_the_nn_receipt(cls):
    field = {f.name: f for f in dataclasses.fields(cls)}["nn_column_seat"]
    assert field.default is None


@pytest.mark.parametrize("receipt", [None, RECEIPT])
def test_the_supervised_capsule_and_the_report_state_it(tmp_path, receipt):
    want = {} if receipt is None else {"nn_column_seat": receipt}
    assert runtime._nn_receipts(receipt) == want
    summary = SimpleNamespace(nn_column_seat=receipt, hydro_receipts=None, nan_free=True,
                              completed_seconds=60.0, wrfout_paths=())
    got = supervisor._success_receipts(tmp_path, summary)
    assert got.get("nn_column_seat") == receipt
    assert ("nn_column_seat" in got) is (receipt is not None)
    exp = SimpleNamespace(name="x", start_time=datetime(2026, 1, 1), run_seconds=60.0, domains=())
    path = runtime._write_runtime_report(tmp_path, exp, summary, wall_seconds=1.0)
    report = json.loads(path.read_text())
    assert report.get("nn_column_seat") == receipt
    assert ("nn_column_seat" in report) is (receipt is not None)
