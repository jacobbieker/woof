"""tests.yml asks for macOS machines only with the macos-ci label, and says when the nights got none."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
yaml = pytest.importorskip("yaml")
WORKFLOW = ROOT / ".github/workflows/tests.yml"
pytestmark = pytest.mark.skipif(not WORKFLOW.is_file(), reason="needs the repository's workflows")


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


@pytest.mark.parametrize("event, schedule, labelled, asked, macos", [
    ("pull_request", "", "false", "", "false"), ("pull_request", "", "true", "", "true"),
    ("push", "", "false", "", "false"), ("schedule", "17 6 * * *", "false", "", "true"),
    ("schedule", "17 0,12,18 * * *", "false", "", "false"), ("workflow_dispatch", "", "false", "true", "true"),
    ("workflow_dispatch", "", "false", "false", "false")])
def test_who_gets_the_macos_jobs(tmp_path, event, schedule, labelled, asked, macos):
    (step,) = _jobs()["changes"]["steps"]
    out = tmp_path / "out"
    subprocess.run(["bash", "-c", step["run"]], check=True, stdout=subprocess.DEVNULL, env={
        "PATH": "/usr/bin:/bin", "EVENT": event, "SCHEDULE": schedule, "LABELLED": labelled, "DISPATCH_MACOS": asked,
        "GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")})
    assert out.read_text() == f"macos={macos}\n"


def test_the_summary_waits_for_every_macos_job_of_the_night():
    jobs = _jobs()
    summary = jobs["macos-nightly"]
    assert {name for name, job in jobs.items() if str(job["runs-on"]).startswith("macos")} == set(summary["needs"])
    assert summary["runs-on"].startswith("ubuntu") and "always()" in summary["if"]
    crons = [row["cron"] for row in yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]["schedule"]]
    assert summary["if"].split("== ")[-1].strip("'") in crons


def test_the_jobs_that_run_tests_are_known_by_name():
    from fnmatch import fnmatch
    names = {job["name"] for job in _jobs().values() if str(job["runs-on"]).startswith("macos")}
    assert sum(fnmatch(name, "macos (*") or fnmatch(name, "metal gates (*") for name in names) == 2


def _job(conclusion, machine="", labels=("macos-15",), name="macos (macos-15, mlx env, 1)"):
    return {"name": name, "labels": list(labels), "conclusion": conclusion, "runner_name": machine}


LINUX = [_job("success", "linux 1", ["ubuntu-24.04"]), _job("skipped")]
NONE = LINUX[:1] + [_job("cancelled"), _job("cancelled", "mac 3")]      # in the queue; at its time limit
BUILD = NONE + [_job("success", "mac 4", name="native (macos-15)")]     # built, and no test ran


@pytest.mark.parametrize("nights, code", [
    ([NONE, NONE, NONE], 1), ([BUILD, BUILD, BUILD], 1), ([NONE, LINUX, NONE, LINUX, NONE], 1), ([NONE, NONE, NONE + [_job("failure", "mac 1")]], 0),
    ([NONE, NONE], 0), ([NONE, NONE, [_job("success", "mac 2")], NONE], 0)])
def test_three_nights_without_a_finished_test_fail(monkeypatch, tmp_path, capsys, nights, code):
    spec = importlib.util.spec_from_file_location("macos_nights", ROOT / ".github/ci/macos_nights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def api(path):
        if "/jobs" in path:
            return {"jobs": nights[int(path.split("/runs/")[1].split("/")[0])]}
        return {"workflow_runs": [{"id": i, "created_at": f"2026-12-{27 - i}T06:17:00Z"} for i in range(len(nights))]}

    monkeypatch.setattr(module, "api", api)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert module.main() == code
    said = (tmp_path / "summary").read_text()
    assert "NO RESULT" in said and ("no macOS test finished in 3 nights" in said) is bool(code)
    assert ("::error::" in capsys.readouterr().out) is bool(code)
