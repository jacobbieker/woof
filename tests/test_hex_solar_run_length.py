"""The hex suite constructor seals the forecast's length exactly when the solar
series (solar_tsi_opt / solar_ssi_opt) is read over it (CPU only)."""
import numpy as np
import pytest


@pytest.mark.parametrize("key", ["solar_tsi_opt", "solar_ssi_opt"])
def test_the_constructor_carries_run_seconds_only_with_the_solar_series_on(monkeypatch, key):
    from woof.hex import cuda_suite_physics_v841 as adapter

    suite = {"selection": {"land_surface_scheme": "ruc"},
             "physics": {"bl_pbl_physics": 5}, "fractional_seaice": 1}
    monkeypatch.setattr(adapter, "_suite_for_row", lambda name: suite)
    values = {"n_columns": 4, "xice_threshold": 0.5}

    def build(**kw):
        return adapter.constructor_values_for(values, row_name="x", orographic_statistics=None,
                                              cell_area_m2=np.ones(4), **kw)

    assert not adapter.reads_run_length(suite["physics"])
    assert "run_seconds" not in build(run_seconds=3600.0)
    suite["physics"] = {"bl_pbl_physics": 5, key: 1}
    assert adapter.reads_run_length(suite["physics"])
    with pytest.raises(ValueError, match="run_seconds"):
        build()
    assert build(run_seconds=7200)["run_seconds"] == 7200.0
