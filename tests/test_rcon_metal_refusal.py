"""RCON (mp_physics = 29) is refused by name on Metal, and a missing table file
names its origin."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof import backend
from woof.core import rcon


def test_metal_refuses_rcon_at_the_doors_and_at_launch(monkeypatch):
    from woof.config import ConfigurationRefused, microphysics_lookup_table_precondition

    monkeypatch.setattr(backend, "_active", "mlx")
    cfg = SimpleNamespace(mp_physics=29)
    assert "not available on the Metal backend" in microphysics_lookup_table_precondition(cfg)
    with pytest.raises(ConfigurationRefused, match="Metal"):
        rcon.launch_driver({"qv": np.zeros((4, 1, 1), np.float32)}, 10.0)
    monkeypatch.setattr(backend, "_active", "cuda")
    assert rcon.metal_refusal() is None


def test_a_missing_table_says_where_it_comes_from(monkeypatch, tmp_path):
    from woof import tables

    monkeypatch.setenv("WOOF_RCON_TABLE_ROOT", str(tmp_path / "none"))
    with pytest.raises(tables.MissingTableAssets, match="builds the table from WRF's own source"):
        tables.ensure(["rcon"], fetch=False)
