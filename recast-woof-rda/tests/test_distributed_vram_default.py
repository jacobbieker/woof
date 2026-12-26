import pytest

import woof  # noqa: F401  -- installs the backend's cupy (the Metal facade) before the import below
pytest.importorskip("cupy")
d4 = pytest.importorskip("woof_rda.engines.fourdvar.distributed_4dvar")


def test_distributed_4dvar_defaults_to_60_gib_below_the_arena_threshold():
    assert d4.resolve_max_vram_gib(None) == 60.0 < 64.0
    assert d4.resolve_max_vram_gib(88) == 88.0
    assert d4.resolve_max_vram_gib(0.0) == 0.0
