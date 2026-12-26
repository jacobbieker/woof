import sys
import types

import pytest

from woof_rda.history_codec import usable_history_codec


def _bridge(monkeypatch, codecs):
    module = types.ModuleType("woof.hex.restart_v842")
    module.bridge_codecs = lambda: frozenset(codecs)
    monkeypatch.setitem(sys.modules, "woof.hex.restart_v842", module)
    import woof.hex
    monkeypatch.setattr(woof.hex, "restart_v842", module, raising=False)


def test_deflate_fast_falls_back_when_the_bridge_lacks_it(monkeypatch):
    _bridge(monkeypatch, {"deflate"})
    with pytest.warns(UserWarning, match="using deflate"):
        assert usable_history_codec("deflate-fast", "hrrrv5") == "deflate"


def test_deflate_fast_is_kept_when_the_bridge_writes_it(monkeypatch):
    _bridge(monkeypatch, {"deflate", "deflate-fast"})
    assert usable_history_codec("deflate-fast", "hrrrv5") == "deflate-fast"


def test_the_engine_column_route_and_other_codecs_are_untouched(monkeypatch):
    _bridge(monkeypatch, {"deflate"})
    assert usable_history_codec("deflate-fast", "tempo_edmf") == "deflate-fast"
    assert usable_history_codec("deflate", "hrrrv5") == "deflate"
