"""A worktree beside the shared env's editable install is not ambiguous.

pb runs worktrees of one bare clone with PYTHONPATH=<worktree> against an
environment whose editable install points at another woof checkout (queue
#35).  The executing tree's own declared release must be the reported one,
while a stranger's metadata stays borrowed.
"""

import json
from pathlib import Path

import woof
from woof import _sibling_checkout_version


class _Dist:
    def __init__(self, source: Path, editable: bool = True):
        self._source, self._editable = source, editable

    def read_text(self, name):
        if name != "direct_url.json":
            return None
        return json.dumps({"url": self._source.as_uri(),
                           "dir_info": {"editable": self._editable}})


def _tree(path: Path, version: str, package: bool = True) -> Path:
    (path / "woof").mkdir(parents=True, exist_ok=True)
    if package:
        (path / "woof" / "__init__.py").write_text("")
    (path / "pyproject.toml").write_text(
        f'[project]\nname = "recast-woof"\nversion = "{version}"\n')
    return path


def test_worktree_beside_other_checkout_reports_its_own_release(tmp_path):
    env_tree = _tree(tmp_path / "gate-env", "1.1.7")
    work = _tree(tmp_path / "wt", "1.2.2")     # moved on; the env did not
    assert _sibling_checkout_version(_Dist(env_tree), work) == "1.2.2"


def test_non_editable_metadata_stays_borrowed(tmp_path):
    env_tree = _tree(tmp_path / "a", "1.1.7")
    work = _tree(tmp_path / "wt", "1.2.2")
    assert _sibling_checkout_version(_Dist(env_tree, False), work) is None


def test_editable_install_of_a_non_woof_tree_stays_borrowed(tmp_path):
    other = _tree(tmp_path / "other", "1.1.7", package=False)
    work = _tree(tmp_path / "wt", "1.2.2")
    assert _sibling_checkout_version(_Dist(other), work) is None


def test_tree_that_does_not_declare_woof_stays_borrowed(tmp_path):
    env_tree = _tree(tmp_path / "a", "1.1.7")
    work = _tree(tmp_path / "wt", "1.2.2")
    (work / "pyproject.toml").write_text(
        '[project]\nname = "stranger"\nversion = "9"\n')
    assert _sibling_checkout_version(_Dist(env_tree), work) is None
    assert isinstance(woof.__version__, str)
