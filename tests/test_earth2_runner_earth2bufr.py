"""earth2bufr's Rust extension is loaded once, on one thread, before decoding starts."""

import inspect
import sys
import types

from woof import earth2_runner


def test_the_runner_loads_earth2bufr_once_before_any_decoder_thread(monkeypatch):
    calls = []
    fake = types.ModuleType("earth2bufr")

    def get_lib():
        calls.append("loaded")
        return object()

    fake._get_lib = get_lib
    monkeypatch.setitem(sys.modules, "earth2bufr", fake)
    earth2_runner._load_earth2bufr()
    assert calls == ["loaded"]


def test_a_runtime_without_earth2bufr_is_untouched(monkeypatch):
    monkeypatch.setitem(sys.modules, "earth2bufr", None)  # import raises ImportError
    earth2_runner._load_earth2bufr()


def test_an_earth2bufr_without_the_lazy_loader_is_left_alone(monkeypatch):
    monkeypatch.setitem(sys.modules, "earth2bufr", types.ModuleType("earth2bufr"))
    earth2_runner._load_earth2bufr()


def test_main_loads_earth2bufr_before_either_run_path_starts():
    # main() needs the pinned Earth2Studio to get further, so check the order in its source:
    # the load precedes the prepare-only branch and both loader-input preparations.
    source = inspect.getsource(earth2_runner.main)
    load = source.index("_load_earth2bufr()")
    assert load < source.index("if prepare_only:")
    assert load < source.index("prepare_loader_inputs(")
