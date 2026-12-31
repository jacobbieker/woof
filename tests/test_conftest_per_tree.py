"""One pytest call over two test trees: each file gets its own tree's ``conftest`` and helpers (root conftest.py)."""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TREES = ("tests", "components/hex/tests")


@pytest.fixture
def two_trees(tmp_path):
    shutil.copy(ROOT / "conftest.py", tmp_path / "conftest.py")
    for tree in TREES:
        folder = tmp_path / tree
        folder.mkdir(parents=True)
        (folder / "conftest.py").write_text(f"TREE = {tree!r}\n")
        (folder / "helper.py").write_text(f"TREE = {tree!r}\n")
        own = "one" if tree == "tests" else "two"
        for name in ("test_same_name.py", f"test_{own}.py"):
            (folder / name).write_text(f"""
from conftest import TREE
import helper

def test_the_top_of_the_file():
    assert TREE == helper.TREE == {tree!r}

def test_an_import_in_a_test():
    import conftest, helper as again
    assert conftest.TREE == again.TREE == {tree!r}
    assert again is helper
""")
    return tmp_path


@pytest.mark.parametrize("order", [TREES, TREES[::-1]], ids=["tests-first", "hex-first"])
def test_each_tree_reads_its_own_conftest_and_helpers(two_trees, order):
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PYTEST_", "COV_"))}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *order], cwd=two_trees, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
    assert "8 passed" in done.stdout
