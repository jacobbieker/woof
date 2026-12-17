"""Hex R1 (the WOOF-ArWen column seam) starts its Noah-MP snow pack with the conduction profile by default.

The seam builds a woof RunConfig; ``noahmp_snow_tinit`` is 2 there as on the WRF route (user decision
2026-12-17), and ``WOOF_HEX_NOAHMP_SNOW_TINIT=1`` restores WRF's isothermal SNOW_INIT.  CPU-only: the
constructor touches no device.
"""

import datetime

import numpy as np
import pytest

from woof.core.mpas_column_batch import SNOW_TINIT_ENV, MpasColumnBatchPhysics


def _seam():
    return MpasColumnBatchPhysics(
        n_levels=20, n_columns=8, dt=120.0, radiation_seconds=600.0, surface_pbl_seconds=120.0,
        start_time=datetime.datetime(2021, 6, 1, 18, 0),
        latitude_deg=np.full(8, 35.0), longitude_deg=np.full(8, -97.0), terrain_height_m=np.zeros(8),
        z_interface_nominal_m=np.linspace(0.0, 16000.0, 21), p_top_pa=14000.0, dx_m=15000.0)


def test_the_seam_starts_snow_with_the_conduction_profile_by_default(monkeypatch):
    monkeypatch.delenv(SNOW_TINIT_ENV, raising=False)
    assert _seam()._cfg.noahmp_snow_tinit == 2


def test_the_env_restores_the_isothermal_start_and_refuses_a_typo(monkeypatch):
    monkeypatch.setenv(SNOW_TINIT_ENV, "1")
    assert _seam()._cfg.noahmp_snow_tinit == 1
    monkeypatch.setenv(SNOW_TINIT_ENV, "3")
    with pytest.raises(ValueError, match=SNOW_TINIT_ENV):
        _seam()


def test_every_snow_and_ice_start_setting_is_in_the_prepared_start_key(monkeypatch):
    from woof.ingest import surface_start_env as env

    for name in env.ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    assert set(env.material()) == set(env.ENV_NAMES) and set(env.material().values()) == {None}
    for name in env.ENV_NAMES:
        before = env.material()
        monkeypatch.setenv(name, " Off ")
        assert env.material() != before and env.material()[name] == "off"
        monkeypatch.delenv(name)
        assert env.material() == before
    assert {"WOOF_SNOW_ANALYSIS", "WOOF_SNOW_COVER", "WOOF_SEA_ICE_ANALYSIS", "WOOF_SEA_ICE_THICKNESS"} <= set(env.ENV_NAMES)
    assert {n for n in env.ENV_NAMES if n.startswith("WOOF_HEX_")} >= {
        "WOOF_HEX_SNOW_ANALYSIS", "WOOF_HEX_SNOW_COVER", "WOOF_HEX_SEA_ICE_ANALYSIS", "WOOF_HEX_NOAHMP_SNOW_TINIT"}


def test_the_prepared_cache_identity_carries_the_settings(monkeypatch):
    from woof.ingest.prepared_cache import prepared_cache_identity
    from woof.ingest import surface_start_env as env

    def identity():
        return prepared_cache_identity(
            bridge_manifest_sha256="a" * 64, source_manifest_sha256="b" * 64, static_cache_sha256="c" * 64,
            namelist_sha256="d" * 64, domain_config={}, forcing_hours=[0], source_identity={"x": 1})

    monkeypatch.delenv("WOOF_SEA_ICE_ANALYSIS", raising=False)
    default = identity()
    assert {k: v for k, v in default["surface_start_env"].items() if k != "sea_ice_default_on"} == env.material()
    monkeypatch.setenv("WOOF_SEA_ICE_ANALYSIS", "off")
    assert identity() != default


def test_the_prepared_identity_follows_the_default_sea_ice_start(monkeypatch):
    from types import SimpleNamespace
    from woof.ingest.prepared_cache import _sea_ice_default_on
    from woof import correct_mode

    monkeypatch.setattr(correct_mode, "STRICT", False)
    assert _sea_ice_default_on(SimpleNamespace(run=SimpleNamespace(seaice_prognostic=True))) is True
    assert _sea_ice_default_on(SimpleNamespace(run=SimpleNamespace(seaice_prognostic=False))) is False
    monkeypatch.setattr(correct_mode, "STRICT", True)
    assert _sea_ice_default_on(SimpleNamespace(run=SimpleNamespace(seaice_prognostic=True))) is False
