"""woof.earth2_compile_cache: where HealDA v2's compiled kernels are kept between runs."""
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof import earth2_compile_cache as cc, earth2_runner

KEY = {"torch": "2.14.1", "driver": "620", "gpu": "A", "weights": "w1"}


def _torch(**changes):
    values = dict(version="2.14.1", cuda="13.0", name="RTX A6000", capability=(8, 6)) | changes
    return SimpleNamespace(__version__=values["version"], version=SimpleNamespace(cuda=values["cuda"]),
                           cuda=SimpleNamespace(get_device_name=lambda: values["name"],
                                                get_device_capability=lambda: values["capability"]))


def test_both_caches_go_beside_the_weights_and_the_key_is_kept(tmp_path):
    environ = {}
    record = cc.configure(tmp_path, KEY, {}, environ)
    assert record["location"] == "weight cache"
    assert set(environ) == {cc.INDUCTOR, cc.TRITON} and environ == record["directories"]
    folders = {Path(path).parent for path in environ.values()}
    assert len(folders) == 1 and folders.pop().parent == tmp_path
    note = next(tmp_path.glob("*/key.json"))
    assert json.loads(note.read_text()) == KEY
    assert not [p for p in tmp_path.rglob("*") if "probe" in p.name or p.suffix == ".tmp"]


@pytest.mark.parametrize("change", [dict(version="2.15.0"), dict(cuda="13.1"), dict(name="H100"),
                                    dict(capability=(9, 0))])
def test_another_torch_cuda_or_gpu_gets_another_folder(monkeypatch, tmp_path, change):
    monkeypatch.setattr(cc, "_driver", lambda: "620.70")
    keys = [cc.cache_key(torch, model="HealDAv2", code=("healda",), weights="w1")
            for torch in (_torch(), _torch(), _torch(**change))]
    first, again, other = (cc.configure(tmp_path, key, {}, {})["directories"] for key in keys)
    assert first == again != other


def test_another_driver_weights_or_triton_gets_another_folder(monkeypatch, tmp_path):
    def folder(driver="620.70", weights="w1", triton="3.8.0"):
        monkeypatch.setattr(cc, "_driver", lambda: driver)
        monkeypatch.setattr(cc, "_version", lambda name: triton if name == "triton" else "0.1.0")
        key = cc.cache_key(_torch(), model="HealDAv2", code=("healda",), weights=weights)
        return cc.configure(tmp_path, key, {}, {})["directories"][cc.INDUCTOR]
    assert len({folder(), folder(driver="621"), folder(weights="w2"), folder(triton="3.9.0")}) == 4


def test_an_unreadable_driver_keeps_torchs_defaults(monkeypatch, tmp_path):
    assert cc._driver(tmp_path / "absent") is None
    monkeypatch.setattr(cc, "_driver", lambda: None)
    environ = {}
    key = cc.cache_key(_torch(), model="HealDAv2", code=(), weights="w1")
    assert key is None and cc.configure(tmp_path, key, {}, environ)["location"] == "torch default"
    assert environ == {} and not list(tmp_path.iterdir())


@pytest.mark.parametrize("given,ours", [
    ({cc.INDUCTOR: "/mine"}, set()), ({cc.TRITON: "/mine"}, {cc.INDUCTOR}),
    ({cc.TRITON_HOME: "/mine"}, {cc.INDUCTOR}), ({cc.INDUCTOR: "/a", cc.TRITON: "/b"}, set())])
def test_the_callers_own_locations_are_left_alone(tmp_path, given, ours):
    environ = dict(given)
    record = cc.configure(tmp_path, KEY, cc.given_settings(environ), environ)
    assert {name: environ[name] for name in given} == given and set(environ) - set(given) == ours
    assert record["location"] == ("weight cache" if ours else "caller")


def test_a_folder_that_cannot_be_written_falls_back(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")  # a file where the folder should be: refused for any user, root included
    environ = {}
    record = cc.configure(blocked, KEY, {}, environ)
    assert record["location"] == "torch default" and "cannot be used" in record["why"] and environ == {}


def test_a_nearly_full_disk_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(cc.shutil, "disk_usage", lambda path: SimpleNamespace(free=cc.FREE_BYTES - 1))
    environ = {}
    record = cc.configure(tmp_path, KEY, {}, environ)
    assert record["location"] == "torch default" and "needed" in record["why"] and environ == {}


def test_a_failed_write_falls_back_and_leaves_no_probe(monkeypatch, tmp_path):
    def full(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(cc.os, "replace", full)
    environ = {}
    assert cc.configure(tmp_path, KEY, {}, environ)["location"] == "torch default"
    assert environ == {} and not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_a_git_installed_model_is_known_by_its_commit(monkeypatch):
    import importlib.metadata as metadata
    found = SimpleNamespace(version="0.1.0", read_text=lambda name: '{"vcs_info": {"commit_id": "abc"}}')
    monkeypatch.setattr(metadata, "distribution", lambda name: found)
    assert cc._version("healda") == "0.1.0+abc"
    for text in (None, "{", "null", '{"vcs_info": null}'):
        found.read_text = lambda name: text
        assert cc._version("healda") == "0.1.0"


def _configure(root, queue):
    environ = {}
    queue.put((cc.configure(root, KEY, {}, environ)["location"], environ))


def test_two_processes_share_one_folder(tmp_path):
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    workers = [context.Process(target=_configure, args=(str(tmp_path), queue)) for _ in range(2)]
    [worker.start() for worker in workers]
    results = [queue.get(timeout=60) for _ in workers]
    [worker.join(60) for worker in workers]
    assert results[0] == results[1] and results[0][0] == "weight cache"
    assert len(list(tmp_path.iterdir())) == 1


def test_the_runner_uses_it_for_cuda_only_and_beside_the_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(earth2_runner._COMPILE_CACHE, "_driver", lambda: "620.70")
    monkeypatch.setattr(earth2_runner, "_GIVEN_COMPILE_CACHE", {})
    for name in (cc.INDUCTOR, cc.TRITON):
        monkeypatch.setenv(name, "torch-set-this-itself")
    request = {"model_class": "HealDAv2", "weight_cache": str(tmp_path), "package_root": "p@rev"}
    for device in ("mps", "cpu"):
        assert earth2_runner._healda_compile_cache(_torch(), device, request) is None
    record = earth2_runner._healda_compile_cache(_torch(), "cuda", request)
    assert record["location"] == "weight cache"
    assert os.environ[cc.INDUCTOR].startswith(str(tmp_path / "compiled"))
    assert json.loads(next((tmp_path / "compiled").glob("*/key.json")).read_text())["weights"] == "p@rev"
