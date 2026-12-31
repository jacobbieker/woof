"""release-metal.yml: every merge into main becomes a metal-woof build.

The version step's own shell script is run against a scratch repository, so
the versions it plans from the tags are the ones the workflow would tag.
"""
from __future__ import annotations

import http.client
import importlib.util
import os
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/release-metal.yml"

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None,
                                reason="needs git and bash")


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    return _workflow()["jobs"]["release"]["steps"]


def _version_script() -> str:
    (step,) = [s for s in _steps() if s.get("id") == "version"]
    return step["run"]


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, version: str, message: str) -> str:
    (repo / "pyproject.toml").write_text(f'[project]\nname = "recast-woof"\nversion = "{version}"\n')
    (repo / "f").write_text(message)
    _git(repo, "add", "pyproject.toml", "f")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _scratch(tmp_path: Path) -> Path:
    origin = tmp_path / "origin.git"
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "remote", "add", "origin", str(origin))
    return repo


def _push(repo: Path) -> None:
    _git(repo, "push", "-q", "origin", "HEAD:refs/heads/main", "--tags")


def _plan(repo: Path, tmp_path: Path) -> tuple[dict[str, str], list[list[str]]]:
    out = tmp_path / "github_output"
    out.write_text("")
    runner = tmp_path / "runner"
    runner.mkdir(exist_ok=True)
    subprocess.run(["bash", "-c", _version_script()], cwd=repo, check=True, capture_output=True,
                   text=True, env={**os.environ, "GITHUB_OUTPUT": str(out),
                                   "RUNNER_TEMP": str(runner)})
    outputs = dict(line.split("=", 1) for line in out.read_text().splitlines() if "=" in line)
    plan = Path(outputs["plan"])
    rows = [line.split(" ") for line in plan.read_text().splitlines()] if plan.exists() else []
    return outputs, rows


def test_first_build_after_an_upstream_release_is_dot_one(tmp_path):
    repo = _scratch(tmp_path)
    _commit(repo, "1.1.5", "old")
    _git(repo, "tag", "metal-v1.1.5.2")
    head = _commit(repo, "1.1.6", "sync 1.1.6")
    _push(repo)
    outputs, rows = _plan(repo, tmp_path)
    assert outputs["skip"] == "false"
    assert rows == [[head, "1.1.6.1", "metal-v1.1.5.2"]]


def test_merges_a_dropped_run_missed_are_released_in_order(tmp_path):
    repo = _scratch(tmp_path)
    _commit(repo, "1.1.6", "a")
    _git(repo, "tag", "metal-v1.1.6.9")
    b = _commit(repo, "1.1.6", "b")
    c = _commit(repo, "1.1.6", "c [skip release]")
    d = _commit(repo, "1.1.6", "d")
    _push(repo)
    _, rows = _plan(repo, tmp_path)
    assert c not in [r[0] for r in rows]
    assert rows == [[b, "1.1.6.10", "metal-v1.1.6.9"], [d, "1.1.6.11", "metal-v1.1.6.10"]]


def test_an_upstream_bump_mid_catch_up_restarts_the_build_number(tmp_path):
    repo = _scratch(tmp_path)
    _commit(repo, "1.1.6", "a")
    _git(repo, "tag", "metal-v1.1.6.3")
    b = _commit(repo, "1.1.6", "b")
    c = _commit(repo, "1.1.7", "sync 1.1.7")
    _push(repo)
    _, rows = _plan(repo, tmp_path)
    assert [r[:2] for r in rows] == [[b, "1.1.6.4"], [c, "1.1.7.1"]]
    assert rows[1][2] == "metal-v1.1.6.4"


def test_an_already_released_head_is_skipped(tmp_path):
    repo = _scratch(tmp_path)
    _commit(repo, "1.1.6", "a")
    _git(repo, "tag", "metal-v1.1.6.2")
    _push(repo)
    outputs, rows = _plan(repo, tmp_path)
    assert outputs["skip"] == "true" and rows == []


def test_no_previous_release_releases_only_head(tmp_path):
    repo = _scratch(tmp_path)
    _commit(repo, "1.1.6", "a")
    head = _commit(repo, "1.1.6", "b")
    _push(repo)
    _, rows = _plan(repo, tmp_path)
    assert rows == [[head, "1.1.6.1", ""]]


def test_runs_on_main_and_releases_every_planned_version_without_publishing():
    wf = _workflow()
    on = wf.get("on", wf.get(True))  # PyYAML reads the bare key `on` as True
    assert on["push"]["branches"] == ["main"]
    assert wf["concurrency"]["cancel-in-progress"] is False
    job = wf["jobs"]["release"]
    # PyPI is publish-metal.yml's own schedule, so this job dispatches nothing.
    assert job["permissions"] == {"contents": "write"}
    assert "refs/heads/main" in job["if"]
    checkout = next(s for s in _steps() if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False
    loop = next(s["run"] for s in _steps() if "gh release create" in s.get("run", ""))
    assert "while read -r sha version previous" in loop
    assert '--target "$sha"' in loop and "--generate-notes" in loop
    assert "gh workflow run" not in loop


def _publish_workflow():
    return yaml.safe_load((ROOT / ".github" / "workflows" / "publish-metal.yml").read_text(encoding="utf-8"))


def test_publish_metal_tries_four_times_a_day_on_the_newest_tag_wheel_only():
    wf = _publish_workflow()
    on = wf.get("on", wf.get(True))
    assert on["schedule"] == [{"cron": "17 4,10,16,22 * * *"}]
    assert on["push"]["tags"] == ["metal-v*"] and "workflow_dispatch" in on
    jobs = wf["jobs"]
    resolve = "\n".join(s.get("run", "") for s in jobs["resolve"]["steps"])
    assert "sort -V | tail -n1" in resolve and "pypi.org/pypi/metal-woof/" in resolve
    assert jobs["build"]["if"] == "needs.resolve.outputs.skip != 'true'"
    build = "\n".join(s.get("run", "") for s in jobs["build"]["steps"])
    assert "--wheel" in build and "--sdist" not in build
    assert jobs["publish"]["if"] == "needs.resolve.outputs.publish == 'true'"
    assert jobs["publish"]["concurrency"]["cancel-in-progress"] is False
    assert jobs["publish"]["concurrency"]["queue"] == "max"


def _due_module():
    spec = importlib.util.spec_from_file_location("pypi_publish_due", ROOT / ".github/ci/pypi_publish_due.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NOW = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)


def _pypi(hours_ago: dict[str, float]) -> dict:
    return {"releases": {version: [
        {"upload_time_iso_8601": (NOW - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")}]
        for version, h in hours_ago.items()}}


@pytest.mark.parametrize("hours_ago, due", [
    ({"1.2.1": 40, "1.2.2": 21}, True),
    ({"1.2.1": 40, "1.2.2": 19}, False),    # one version a day
    ({"1.2.1": 40, "1.2.3": 30}, False),    # this version is there
])
def test_a_scheduled_publish_is_due_once_a_day(hours_ago, due):
    assert _due_module().decide(_pypi(hours_ago), "1.2.3", NOW)[0] is due


@pytest.mark.parametrize("answer", [OSError("no route"), http.client.IncompleteRead(b""), {}, {"releases": {}}, []])
def test_no_usable_answer_from_pypi_publishes_nothing(monkeypatch, capsys, answer):
    module = _due_module()

    def fetch():
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(module, "fetch", fetch)
    assert module.main(["1.2.3"]) == 1
    assert "due=" not in capsys.readouterr().out


def _resolve(tmp_path, pypi_body="print('due=true')\n", released=True, **settings):
    """The resolve step's own script, on a schedule unless ``settings`` say otherwise, with the PyPI script replaced."""
    repo = _scratch(tmp_path)
    _commit(repo, "1.2.1", "a")
    _git(repo, "tag", "metal-v1.2.1.9")
    _git(repo, "tag", "metal-v1.2.1.10")
    _push(repo)
    script = repo / ".github/ci/pypi_publish_due.py"
    script.parent.mkdir(parents=True)
    script.write_text(pypi_body)
    out = tmp_path / "github_output"
    out.write_text("")
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir(exist_ok=True)
    gh.write_text(f'#!/bin/sh\n[ "$*" = "release view metal-v1.2.1.10 --json tagName" ] || exit 2\nexit {int(not released)}\n')
    gh.chmod(0o755)
    (step,) = [s for s in _publish_workflow()["jobs"]["resolve"]["steps"] if s.get("id") == "v"]
    done = subprocess.run(["bash", "-c", step["run"]], cwd=repo, capture_output=True, text=True,
                          env={**os.environ, "GITHUB_OUTPUT": str(out), "EVENT": "schedule",
                               "PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}", "REF": "refs/heads/main", "REF_NAME": "main",
                               "INPUT_VERSION": "", "INPUT_PUBLISH": "", **settings})
    return done.returncode, dict(line.split("=", 1) for line in out.read_text().splitlines())


@pytest.mark.parametrize("due, skip", [("true", "false"), ("false", "true")])
def test_the_linux_job_skips_a_try_that_is_not_due(tmp_path, due, skip):
    code, outputs = _resolve(tmp_path, f"print('due={due}')\n")
    assert code == 0 and outputs["version"] == "1.2.1.10" and outputs["skip"] == skip


def test_a_version_without_a_github_release_is_not_published(tmp_path):
    code, outputs = _resolve(tmp_path, "print('due=true')\n", released=False)
    assert code != 0 and outputs == {}


@pytest.mark.parametrize("ref, publish, runs", [
    ("refs/heads/main", "true", False), ("refs/tags/metal-v1.2.1.9", "true", False),
    ("refs/tags/metal-v1.2.1.10", "true", True), ("refs/heads/main", "false", True),
])
def test_a_manual_run_publishes_only_from_the_versions_own_tag(tmp_path, ref, publish, runs):
    """Its files stay on that version's release for good."""
    curl = tmp_path / "bin" / "curl"
    curl.parent.mkdir()
    curl.write_text("#!/bin/sh\nprintf 404\n")
    curl.chmod(0o755)
    code, outputs = _resolve(tmp_path, EVENT="workflow_dispatch", REF=ref, INPUT_VERSION="1.2.1.10", INPUT_PUBLISH=publish)
    assert (code == 0) == runs
    assert outputs == ({"version": "1.2.1.10", "ref": ref, "skip": "false", "publish": publish} if runs else {})


def test_the_linux_job_stops_when_pypi_does_not_answer(tmp_path):
    code, outputs = _resolve(tmp_path, "raise SystemExit(1)\n")
    assert code != 0 and outputs == {}


def test_publish_metal_steps_that_failed_or_let_a_fault_through():
    jobs = _publish_workflow()["jobs"]
    ordinary = [s["run"] for s in jobs["build"]["steps"] if "build-env/bin/python" in s.get("run", "")]
    assert len(ordinary) == 2
    assert all(run.index("unset PYTHON_GIL PYTHONPATH WOOF_BACKEND") < run.index("build-env") for run in ordinary)
    smoke = "\n".join(s.get("run", "") for s in jobs["smoke"]["steps"])
    assert "thompson_table_dir()" in smoke
    assert "check_startup_bridges()" in smoke and 'woof" go --help' in smoke
    upload = jobs["publish"]["steps"][-1]
    assert upload["uses"].startswith("pypa/gh-action-pypi-publish")
    assert "steps.due.outputs.due == 'true'" in upload["if"]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f".github/ci/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("size, fits, level", [
    (1001, False, "::error::"), (1000, True, "::warning::"), (950, True, "::warning::"), (949, True, "")])
def test_the_wheel_is_measured_against_pypis_file_limit(size, fits, level):
    ok, message = _script("wheel_under_limit").verdict("w.whl", size, 1000)
    assert ok is fits and message.startswith(level or "w.whl is")
    assert f"{size:,} bytes" in message and "limit of 1,000 bytes" in message


def test_the_size_check_follows_the_build_before_the_upload_of_the_wheel():
    steps = _publish_workflow()["jobs"]["build"]["steps"]
    at = {key: next(i for i, s in enumerate(steps) if key in s.get("run", "") + s.get("uses", ""))
          for key in ("-m build --wheel", "wheel_under_limit.py", "actions/upload-artifact")}
    assert at["-m build --wheel"] < at["wheel_under_limit.py"] < at["actions/upload-artifact"]


def _project_tool():
    spec = importlib.util.spec_from_file_location("metal_woof_project", ROOT / "tools/metal_woof_project.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_mac_wheels_tree_loses_only_the_named_files(tmp_path):
    tool = _project_tool()
    kept = {"woof/data/mynn/tables.bin", "woof/hex/data/places.v1.json", "woof/verify/mrf_oracle.py"}
    dropped = {"woof/data/keps/wrf471/defined/a.xz"} | {
        pattern.replace("**/*", "a.bin").replace("*", "x") for pattern in tool.LEFT_OUT}
    for name in kept | dropped:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    assert set(tool.leave_out(tmp_path)) == dropped
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()} == kept


def test_a_mac_install_asks_for_the_kernel_companions_only_through_verify():
    source = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    text = _project_tool().rewrite(source, "1.2.13.7", (ROOT / "recast-woof-rda/pyproject.toml").read_text(encoding="utf-8"))
    before, after = (tomllib.loads(t)["project"] for t in (source, text))
    kernels = [r for r in before["dependencies"] if r.startswith("gpuwm-kernels")]
    assert len(kernels) == 2 and not any(r.startswith("gpuwm") for r in after["dependencies"])
    assert after["optional-dependencies"]["verify"] == [r for r in kernels if r.startswith("gpuwm-kernels==")]
    kept = [r for r in before["dependencies"] if not r.startswith(("gpuwm-kernels", "recast-woof-rda"))]
    assert after["dependencies"][:len(kept)] == kept


@pytest.mark.parametrize("name, wanted, unwanted", [
    ("metal-woof", 'pip install "metal-woof[verify]', "gpuwm-kernels"),
    ("recast-woof", "pip install --force-reinstall gpuwm-kernels", "metal-woof")])
def test_a_check_without_its_captures_names_the_install_that_has_them(monkeypatch, tmp_path, name, wanted, unwanted):
    import woof
    from woof import data_assets
    monkeypatch.setattr(woof, "DISTRIBUTION_NAME", name)
    with pytest.raises(data_assets.CompanionDataMissing) as caught:
        data_assets.require_verify_oracle(tmp_path / "absent")
    assert wanted in str(caught.value) and unwanted not in str(caught.value)


def test_doctor_on_a_mac_names_metal_woof_in_every_install_line(monkeypatch):
    import woof
    from woof import doctor
    from woof.hex import doctor as hex_doctor
    lines = ("pip install --upgrade recast-woof\n#   pip install 'recast-woof[obs]'  # or recast-woof[obs]\n"
             "pip install recast-woof-data==1\ngit clone https://x/recast-woof recast-woof\n"
             "pip uninstall --yes metal-woof recast-woof")
    assert doctor.Check("x", "missing", lines, lines, action=lines).remedy == lines
    monkeypatch.setattr(woof, "DISTRIBUTION_NAME", "metal-woof")
    said = ("pip install --upgrade metal-woof\n#   pip install 'metal-woof[obs]'  # or metal-woof[obs]\n"
            "pip install recast-woof-data==1\ngit clone https://x/recast-woof recast-woof\n"
            "pip uninstall --yes metal-woof recast-woof")
    check = doctor.Check("x", "missing", lines, lines, action=lines)
    assert (check.detail, check.remedy, check.action) == (said, said, said)
    assert hex_doctor.Finding("x", "missing", lines, lines).remedy == said


@pytest.mark.parametrize("name, named", [("metal-woof", "metal-woof"), ("recast-woof", "recast-woof")])
def test_what_a_command_prints_names_the_installed_distribution(tmp_path, name, named):
    program = ("import sys, woof\n"
               f"woof.DISTRIBUTION_NAME = {name!r}\n"
               "from woof import bridges, cli\n"
               "cli._dispatch_argv = lambda *a, **k: (print(\"needs h5py: pip install 'recast-woof[obs]'\"), "
               "print('install recast-woof[render]; see recastsystems/recast-woof', file=sys.stderr), "
               "print('\\n'.join(bridges.build_from_clone_hint())), 0)[-1]\n"
               "sys.argv = ['woof', 'version']\n"
               "status = cli.main()\n"
               "sys.stdout.buffer.write(b'recast-woof[raw]')\n"
               "sys.exit(status)\n")
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    assert f"pip install '{named}[obs]'" in done.stdout and "recast-woof[raw]" in done.stdout
    assert f"install {named}[render]; see recastsystems/recast-woof" in done.stderr
    assert ("github.com/jacobbieker/woof" in done.stdout) == (name == "metal-woof")


@pytest.mark.parametrize("status, wanted, blocks", [("verified", "verified", False), ("missing", "missing", True)])
def test_the_hex_doctor_judges_a_mac_by_its_apple_gpu(monkeypatch, status, wanted, blocks):
    from woof import doctor
    from woof.hex import doctor as hex_doctor
    monkeypatch.setenv("WOOF_BACKEND", "mlx")
    monkeypatch.setattr(doctor, "_metal_runtime_check", lambda: doctor.Check("mlx (Apple GPU runtime)", status, "said", "fix"))
    monkeypatch.setattr(hex_doctor, "_ran", lambda check, *a: check(*a) if check is hex_doctor.check_metal_runtime else
                        [hex_doctor.Finding(check.__name__, "info", "")])
    found = {f.subject: f for f in hex_doctor.collect()}
    assert found["mlx (Apple GPU runtime)"].status == wanted
    assert not {"check_cards", "check_gpu_runtime", "check_gpu_packages", "check_gpu_architecture", "check_kernel_pack"} & set(found)
    assert bool(hex_doctor.blocking_gaps(list(found.values()))) is blocks


def test_a_mac_install_without_mlx_is_not_sent_to_cuda(monkeypatch):
    from woof import backend
    from woof.hex import doctor as hex_doctor
    monkeypatch.setattr(backend, "requested", lambda: "cpu")
    assert not hex_doctor._metal_backend()
    monkeypatch.setattr(hex_doctor, "DISTRIBUTION_NAME", "metal-woof")
    assert hex_doctor._metal_backend()


def test_a_checkout_is_never_thinned(tmp_path):
    (tmp_path / ".git").write_text("gitdir: elsewhere")
    with pytest.raises(SystemExit, match="git checkout"):
        _project_tool().leave_out(tmp_path)


def test_every_left_out_pattern_names_files_of_this_tree():
    for pattern in _project_tool().LEFT_OUT:
        assert any(path.is_file() for path in ROOT.glob(pattern)), pattern


def test_a_build_is_never_cancelled_and_stops_early_when_another_try_published():
    """GitHub does not say whether a job waiting for a machine counts as running, so neither kind may be cancelled."""
    jobs = _publish_workflow()["jobs"]
    assert jobs["build"]["concurrency"]["cancel-in-progress"] is False
    assert jobs["build"]["concurrency"]["queue"] == "max"
    steps = jobs["build"]["steps"]
    at = next(i for i, s in enumerate(steps) if s.get("id") == "due")
    assert "pypi_publish_due.py" in steps[at]["run"]
    assert all("setup-pixi" not in s.get("uses", "") and "cargo" not in s.get("run", "") for s in steps[:at])
    assert len(steps) > at + 8 and all(s["if"] == "steps.due.outputs.due == 'true'" for s in steps[at + 1:])
    assert jobs["smoke"]["if"] == "needs.build.outputs.due == 'true'"


@pytest.mark.parametrize("event, answer, due", [
    ("schedule", "true", "true"), ("schedule", "false", "false"), ("workflow_dispatch", "false", "true"),
    ("push", "false", "true")])
def test_the_macos_machine_asks_again_only_for_a_scheduled_try(tmp_path, event, answer, due):
    script = tmp_path / ".github/ci/pypi_publish_due.py"
    script.parent.mkdir(parents=True)
    script.write_text(f"print('due={answer}')\n")
    (step,) = [s for s in _publish_workflow()["jobs"]["build"]["steps"] if s.get("id") == "due"]
    out = tmp_path / "out"
    subprocess.run(["bash", "-c", step["run"]], cwd=tmp_path, check=True,
                   env={"PATH": "/usr/bin:/bin", "GITHUB_EVENT_NAME": event, "GITHUB_OUTPUT": str(out), "VERSION": "1.2.3"})
    assert out.read_text() == f"due={due}\n"
