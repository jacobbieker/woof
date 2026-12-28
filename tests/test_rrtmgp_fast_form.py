"""GPUWM_RRTMG_FAST's 3.0.12 reach: RRTMGP's fast form (kernels/fast/rrtmgp_*.diff) is composed
by its define, never by fast libm.

THE BREAKAGE THIS PREVENTS
--------------------------
* A GPUWM_FWD_SPEED or WOOF_REGIONAL_FAST_LIBM run getting new RRTMGP fluxes (that group leaves
  RRTMGP alone, tests/test_regional_fwd_speed.py), or a GPUWM_RRTMG_FAST run compiling RRTMGP's
  ordinary words under the fast key.
"""
from __future__ import annotations

import pytest
from test_regional_fast_physics import FAST_MARKERS, _clear

from woof.core import kernels, physics_fast
from woof.core import regional_speed as rs


def test_rrtmgp_fast_form_follows_its_define_not_fast_libm(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    for unit in ("rrtmgp_rte", "rrtmgp_mcica"):
        assert unit not in rs.FAST_LIBM_MODULES
        assert physics_fast.FAST_UNITS[unit][1] == "rrtmg_fast"
        plain = kernels.module_source_int_defines(unit, (("RRTMGP_MAX_LAYERS", 50),))
        fast = physics_fast.unit_source(
            unit, (("RRTMGP_MAX_LAYERS", 50), ("RRTMGP_FAST_MATH", 1)))
        assert FAST_MARKERS[unit] not in plain and FAST_MARKERS[unit] in fast, unit


def test_rrtmgp_fused_table_cache_is_table_owned_and_counters_exist():
    from woof.core import rrtmgp
    assert not hasattr(rrtmgp, "_FUSED_TABLE_CACHE")
    assert rrtmgp.FUSED_FAST_COLUMN_CHUNK == 50000
    rrtmgp.reset_fused_path_counters()
    c = rrtmgp.fused_path_counters()
    assert c["fused_lw_launches"] == 0 and c["fused_sw_launches"] == 0


@pytest.mark.parametrize("switch", [rs.ALL_FAST_ENV, "GPUWM_RRTMG_FAST"])
def test_a_column_the_fast_solvers_cannot_compile_is_refused_by_name(monkeypatch, switch):
    from woof.config import RunConfig
    from woof.core import rrtmgp
    from woof.physics_compat import validate_resolved_physics_vertical_levels as check
    from woof.physics_vertical_contract import (
        MAX_RRTMGP_FAST_LAYERS, PhysicsVerticalPreflightError)

    # 5,000 Pa puts 13 longwave cap layers and 1 shortwave above the model.
    top = MAX_RRTMGP_FAST_LAYERS - 13
    cfg = lambda nz, **ra: RunConfig(  # noqa: E731
        nx=8, ny=8, nz=nz, dx=1000.0, dy=1000.0, ztop=20000.0, dt=1.0,
        run_seconds=0.0, moist=True,
        **(ra or dict(ra_lw_physics=4, ra_sw_physics=4)))
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_BACKEND", "cuda")
    check(cfg(256), p_top=5000.0)                  # the ordinary solvers
    monkeypatch.setenv(switch, "1")
    check(cfg(top), p_top=5000.0)
    with pytest.raises(PhysicsVerticalPreflightError) as refused:
        check(cfg(top + 1), p_top=5000.0)
    text = str(refused.value)
    assert f"{switch}=1 with RTE+RRTMGP longwave" in text
    assert "shared memory" in text and "shortwave requires" not in text
    for kind, func in (("shortwave", "rrtmgp_sw_2stream_pair"),
                       ("longwave", "rrtmgp_lw_noscat_pair")):
        with pytest.raises(PhysicsVerticalPreflightError, match=f"{switch}=1.*{kind}"):
            rrtmgp._rte_kernel(func, MAX_RRTMGP_FAST_LAYERS + 1)
    # Shortwave alone, one cap layer: it counts its own layers.
    sw = dict(ra_lw_physics=1, ra_sw_physics=4)
    check(cfg(MAX_RRTMGP_FAST_LAYERS - 1, **sw), p_top=5000.0)
    with pytest.raises(PhysicsVerticalPreflightError, match=f"{switch}=1.*shortwave"):
        check(cfg(MAX_RRTMGP_FAST_LAYERS, **sw), p_top=5000.0)
    # The bound is CUDA's: an AMD device, Metal and the host backend are not
    # held to it, HIP on an NVIDIA card is.
    with monkeypatch.context() as m:
        for free in ("rocm", "mlx", "host"):
            m.setenv("WOOF_BACKEND", free)
            check(cfg(top + 1), p_top=5000.0)
        for held in ("hip-nvidia", "cpu"):
            m.setenv("WOOF_BACKEND", held)
            with pytest.raises(PhysicsVerticalPreflightError):
                check(cfg(top + 1), p_top=5000.0)
        # A Mac names no backend: the installed one answers.
        from woof import backend
        m.delenv("WOOF_BACKEND")
        m.setattr(backend, "_active", "mlx")
        check(cfg(top + 1), p_top=5000.0)
    # Off by name wins over the umbrella switch.
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    check(cfg(256), p_top=5000.0)


def test_a_deep_column_takes_the_ordinary_solvers_when_fast_is_only_the_default(monkeypatch):
    """1.2.13 made the fast form the default: a 256-level default forecast passed the checks and
    then stopped at its first radiation call with the refusal meant for the switch."""
    from woof.core import rrtmg_fast, rrtmgp
    from woof.physics_vertical_contract import MAX_RRTMGP_FAST_LAYERS as most
    _clear(monkeypatch)
    monkeypatch.setenv("WOOF_BACKEND", "cuda")
    monkeypatch.setattr(rs, "requested_by", lambda env: rs.BY_DEFAULT)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda *, rrtmgp=False: True)
    for kind in ("longwave", "shortwave"):
        assert rrtmgp._fast_solvers_take(most, kind)
        assert not rrtmgp._fast_solvers_take(most + 1, kind)
    monkeypatch.setenv("WOOF_BACKEND", "mlx")      # Metal's threadgroup memory ends sooner
    assert rrtmgp._fast_solvers_take(127, "shortwave")
    assert not rrtmgp._fast_solvers_take(128, "shortwave")
    monkeypatch.setattr(rs, "requested_by", lambda env: env)     # by name: Metal answers itself
    assert rrtmgp._fast_solvers_take(128, "shortwave")


@pytest.mark.gpu
def test_the_adapter_keeps_the_chunk_the_memory_estimate_prices(monkeypatch):
    """The paired solvers hold per-g-point arrays; only the fused ones may take 50,000 columns."""
    import cupy as cp
    from datetime import datetime
    from woof.config import DEFAULT_COLUMN_CHUNK
    from woof.core import rrtmg_fast, rrtmgp
    monkeypatch.delenv("WOOF_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda *, rrtmgp=False: True)
    adapter = rrtmgp.RRTMGPRadiation(datetime(2024, 6, 21, 18), cp.zeros((2, 2)), cp.zeros((2, 2)))
    assert adapter.column_chunk == DEFAULT_COLUMN_CHUNK
    assert rrtmgp._fused_column_chunk(adapter) == rrtmgp.FUSED_FAST_COLUMN_CHUNK


@pytest.mark.gpu
def test_the_fast_layer_bound_is_the_compilers(monkeypatch):
    from woof.physics_vertical_contract import (
        MAX_RRTMGP_FAST_LAYERS as top, _cuda_compiles_kernels)

    if not _cuda_compiles_kernels():
        pytest.skip("CUDA's shared-memory limit")
    _clear(monkeypatch)
    build = lambda n: physics_fast.get_kernel(  # noqa: E731
        "rrtmgp_rte", "rrtmgp_sw_2stream_pair",
        (("RRTMGP_MAX_LAYERS", n), ("RRTMGP_FAST_MATH", 1)))
    assert build(top) is not None
    with pytest.raises(Exception, match="too much shared data"):
        build(top + 1)
