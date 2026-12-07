"""find_nvcc / require_nvcc search order and error (CPU only, fake toolkits in tmp_path)."""
import os
import stat

import pytest

from woof import cuda_toolkit as ct


def _fake(root):
    p = root / "bin" / "nvcc"
    p.parent.mkdir(parents=True)
    p.write_text("#!/bin/sh\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


@pytest.fixture
def nowhere(monkeypatch, tmp_path):
    monkeypatch.setattr(ct, "FIXED_ROOTS", (str(tmp_path / "fixed1"), str(tmp_path / "fixed2")))
    return tmp_path


def test_path_wins(nowhere):
    on_path = _fake(nowhere / "onpath")
    _fake(nowhere / "home")
    env = {"PATH": os.path.dirname(on_path), "CUDA_HOME": str(nowhere / "home")}
    assert ct.require_nvcc(env) == on_path


def test_cuda_home_then_cuda_path_then_fixed_roots_in_order(nowhere):
    home, cpath = _fake(nowhere / "home"), _fake(nowhere / "cpath")
    f1, f2 = _fake(nowhere / "fixed1"), _fake(nowhere / "fixed2")
    env = {"PATH": "", "CUDA_HOME": str(nowhere / "home"), "CUDA_PATH": str(nowhere / "cpath")}
    assert ct.require_nvcc(env) == home
    del env["CUDA_HOME"]
    assert ct.require_nvcc(env) == cpath
    del env["CUDA_PATH"]
    assert ct.require_nvcc(env) == f1
    os.remove(f1)
    assert ct.require_nvcc(env) == f2


def test_non_executable_or_directory_is_skipped(nowhere):
    p = _fake(nowhere / "home")
    os.chmod(p, 0o644)
    assert ct.find_nvcc({"PATH": "", "CUDA_HOME": str(nowhere / "home")}) is None


def test_missing_raises_named_error_listing_everything_tried(nowhere):
    env = {"PATH": "/nonexistent/bin", "CUDA_HOME": "/no/home", "CUDA_PATH": "/no/path"}
    assert ct.find_nvcc(env) is None
    with pytest.raises(ct.NvccNotFound) as e:
        ct.require_nvcc(env)
    assert isinstance(e.value, FileNotFoundError)
    msg = str(e.value)
    for needle in ("/nonexistent/bin", "/no/home/bin/nvcc", "/no/path/bin/nvcc",
                   str(nowhere / "fixed1" / "bin" / "nvcc"), str(nowhere / "fixed2" / "bin" / "nvcc"),
                   "CUDA_HOME"):
        assert needle in msg
    assert len(e.value.tried) == 5


def test_unset_vars_are_not_listed(nowhere):
    with pytest.raises(ct.NvccNotFound) as e:
        ct.require_nvcc({"PATH": ""})
    assert len(e.value.tried) == 3


def test_env_without_path_does_not_fall_back_to_the_process_path(nowhere, monkeypatch):
    on_path = _fake(nowhere / "ambient")
    monkeypatch.setenv("PATH", os.path.dirname(on_path))
    assert ct.find_nvcc({}) is None
    assert ct.find_nvcc() == on_path
