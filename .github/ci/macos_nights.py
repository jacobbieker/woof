"""Did the macOS tests of the last nightly runs of tests.yml finish?

Writes one line per night to the step summary and exits 1 when none of the last
``NIGHTS`` nightly runs finished a macOS test job: "no result" must not read as
"passed".  The build and the GPU probe are not tests, and a job stopped in the
queue or at its time limit has no result.  Run by tests.yml's macos-nightly job, after the night's macOS jobs.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections import Counter

NIGHTS = 3
#: How the names of the jobs of tests.yml that run tests on macOS begin.
TESTS = ("macos (", "metal gates (")


def api(path: str) -> dict:
    return json.loads(subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True).stdout)


def macos_jobs(jobs: list[dict]) -> list[dict]:
    """The macOS jobs a run asked for.  A skipped one was never asked for, as in the Linux-only runs."""
    return [job for job in jobs if any(label.startswith("macos") for label in job["labels"])
            and job["conclusion"] != "skipped"]


def night(jobs: list[dict]) -> tuple[int, str]:
    """(test jobs that finished, one line in words)."""
    asked = [job for job in macos_jobs(jobs) if job["name"].startswith(TESTS)]
    ran = Counter(job["conclusion"] for job in asked
                  if job.get("runner_name") and job["conclusion"] in ("success", "failure"))
    finished = sum(ran.values())
    words = ", ".join(f"{count} {how}" for how, count in sorted(ran.items())) or "NO RESULT"
    return finished, f"{finished} of {len(asked)} macOS test jobs finished: {words}"


def last_nights(repository: str) -> list[tuple[int, str]]:
    found = []
    runs = api(f"repos/{repository}/actions/workflows/tests.yml/runs?event=schedule&per_page=40")["workflow_runs"]
    for run in runs:
        jobs = api(f"repos/{repository}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
        if macos_jobs(jobs):
            finished, words = night(jobs)
            found.append((finished, f"{run['created_at'][:10]}: {words}"))
        if len(found) == NIGHTS:
            break
    return found


def main() -> int:
    nights = last_nights(os.environ["GITHUB_REPOSITORY"])
    lines = [words for _, words in nights]
    alarm = len(nights) == NIGHTS and not any(finished for finished, _ in nights)
    if alarm:
        lines.append(f"::error::no macOS test finished in {NIGHTS} nights: the macOS tests have no result")
    print("\n".join(lines))
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write("".join(f"- {line.removeprefix('::error::')}\n" for line in lines))
    return int(alarm)


if __name__ == "__main__":
    raise SystemExit(main())
