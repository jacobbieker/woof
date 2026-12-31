"""WOOF-RDA on the fork is installed from source, at recast-woof's own version (user decision D10).

THE BREAKAGE IT PREVENTS: `recast-woof-rda` pins `recast-woof==<version>` and reads `woof_rda/VERSION`, and
the fork installs it editable beside the root package.  If the root version moves (an upstream merge) and the
RDA pin, its VERSION file or its pixi feature do not move with it, `pixi install -e rda` fails to resolve or
installs an RDA that the doctor refuses, on a card, late.  This holds the three together and holds the
`rda` and `rda-cpu` environments to an editable install of the checkout's own `recast-woof-rda/` (never a
PyPI copy: the fork publishes no RDA wheel).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RDA = ROOT / "recast-woof-rda"


def _toml(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_rda_version_pin_and_version_file_equal_the_root_version():
    root = _toml(ROOT / "pyproject.toml")["project"]["version"]
    rda = _toml(RDA / "pyproject.toml")["project"]
    assert (RDA / "woof_rda" / "VERSION").read_text(encoding="utf-8").strip() == root
    assert rda["version"] == root
    assert f"recast-woof=={root}" in rda["dependencies"]
    # recast-woof's own `rda` extra pins the same version (the pin the pixi override below leaves unenforced)
    assert f"recast-woof-rda=={root}" in _toml(ROOT / "pyproject.toml")["project"]["optional-dependencies"]["rda"]


def test_every_model_environment_installs_this_checkout_of_the_rda():
    pixi = _toml(ROOT / "pyproject.toml")["tool"]["pixi"]
    dep = pixi["feature"]["base"]["pypi-dependencies"]["recast-woof-rda"]
    assert dep == {"path": "recast-woof-rda", "editable": True, "extras": ["dev"]}
    # the gpu extra would add a second CuPy line beside the environment's own
    assert "gpu" not in dep["extras"]
    # recast-woof itself requires the RDA distribution, which holds the native programs.  The override names the checkout itself: an override replaces every requirement on the package, so a version
    # range here (">=0") made the lock take the PyPI wheel instead of this tree.
    assert pixi["feature"]["base"]["pypi-options"]["dependency-overrides"] == {
        "recast-woof-rda": {"path": "recast-woof-rda", "editable": True}}
    envs = pixi["environments"]
    assert "rda" in envs["rda"]["features"] and "rda" in envs["rda-cpu"]["features"]
    assert "gpu" in envs["rda"]["features"] and "cpu" in envs["rda-cpu"]["features"]
    for task in ("test-rda", "test-rda-host"):
        assert task in pixi["feature"]["rda"]["tasks"]


def test_every_rda_environment_locks_this_checkout_not_the_wheel():
    import re

    lock = (ROOT / "pixi.lock").read_text(encoding="utf-8")
    envs = lock.split("\nenvironments:\n", 1)[1].split("\npackages:\n", 1)[0]
    blocks = dict(re.findall(r"^  (\S+):\n((?:(?:    .*)?\n)*)", envs, re.M))
    for name in ("default", "cuda12", "cpu", "mlx", "rda", "rda-cpu", "rda-mlx"):
        assert "      - pypi: ./recast-woof-rda\n" in blocks[name], name
    assert "/recast_woof_rda-" not in lock


def test_the_host_gate_runs_without_a_card():
    task = _toml(ROOT / "pyproject.toml")["tool"]["pixi"]["feature"]["rda"]["tasks"]["test-rda-host"]
    assert task["env"] == {"CUDA_VISIBLE_DEVICES": "", "WOOF_BACKEND": "host"}


def test_the_root_wheel_excludes_the_rda_tree():
    """One repository, three distributions: recast-woof's wheel must not carry WOOF-RDA."""
    excl = _toml(ROOT / "pyproject.toml")["tool"]["setuptools"]["packages"]["find"]["exclude"]
    assert any(e.startswith("recast-woof-rda") for e in excl)


def test_the_rda_tasks_name_files_that_exist_and_run_the_same_set():
    tasks = _toml(ROOT / "pyproject.toml")["tool"]["pixi"]["feature"]["rda"]["tasks"]
    host, gpu = tasks["test-rda-host"]["cmd"].split(), tasks["test-rda"].split()
    assert host == gpu
    paths = [w for w in gpu if w.startswith(("tests/", "recast-woof-rda/"))]
    assert paths and all((ROOT / w).exists() for w in paths), paths
