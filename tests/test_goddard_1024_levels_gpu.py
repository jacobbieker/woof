"""New Goddard radiation on columns of 257 to 1,024 levels.

``goddard_bands_columns`` keeps about 1.5 KB of binary64 arrays per level in
the thread's frame, which the driver reserves for every resident thread and
caps at 512 KB a thread.  Above 256 levels those arrays sit in a device
workspace (woof.core.column_workspace); at 256 and below the source, and so
every depth that ran before, is unchanged.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from woof.core import column_workspace as cw


def _source(defines):
    from woof.core.kernels import module_source_int_defines
    return module_source_int_defines("goddard", defines)


def test_the_deep_source_moves_every_level_array_and_nothing_else():
    frame = _source((("GDD_MAX_LEVELS", 1024),))
    deep = _source(cw.unit_defines("goddard", 1024))
    assert "gpuwm_cws" not in _source((("GDD_MAX_LEVELS", 256),))
    before = set(frame.splitlines())
    changed = [line for line in deep.splitlines() if line not in before]
    assert changed and all("gpuwm_c" in line or "GPUWM_C" in line
                           or line in ("{", "}")
                           or "column arrays in" in line or "contiguous slot" in line
                           or "blockIdx.x * blockDim.x" in line
                           for line in changed)
    # The four arrays WRF starts from zero still start from zero.
    assert deep.count("gpuwm_z = 0") == 3 and "sf[4]={0};" in deep


def test_the_memory_gate_prices_the_workspace():
    from woof.config import RunConfig
    from woof.core import preflight as pf
    from woof.experiment import experiment_from_run_config

    def exp(nz):
        return experiment_from_run_config(RunConfig(
            nx=8, ny=6, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=10.0,
            run_seconds=10.0, ra_lw_physics=5, ra_sw_physics=5),
            datetime(2026, 1, 1))
    assert pf.generated_column_workspace_bytes(exp(256)) == 0
    assert pf.kernel_local_frame_bytes(exp(256))["goddard"] > 256 * 1500
    assert pf.generated_column_workspace_bytes(exp(1024)) == cw.workspace_bytes(
        "goddard", 1024, 48)
    assert pf.kernel_local_frame_bytes(exp(1024))["goddard"] < 65536


def _radiate(nz, *, columns=2):
    """One ColumnTableRadiation call on a clear summer-midday column."""
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.radiation_composition import ColumnTableRadiation

    cp.cuda.Device().synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    pi = np.linspace(1e5, 1000.0, nz + 1)
    p = 0.5 * (pi[1:] + pi[:-1])
    exner = (p / 1e5) ** 0.2857
    t = np.maximum(300.0 * exner, 210.0)
    rho = p / (287.0 * t)
    dz = -np.diff(pi) / (rho * 9.81)
    shape = (2, columns)

    def grid(a):
        return cp.asarray(np.broadcast_to(np.asarray(a, np.float32)[:, None, None],
                                          (len(a),) + shape).copy())

    def flat(value):
        return cp.full(shape, value, cp.float32)

    half = np.full(nz, 0.5, np.float32)
    atmosphere = dict(
        pressure=grid(p), temperature=grid(t), p_interface=grid(pi),
        exner=grid(exner), rho=grid(rho), dz=grid(dz),
        z_interface=grid(np.concatenate([[0.0], np.cumsum(dz)])))
    state = SimpleNamespace(qv=grid(0.012 * (p / 1e5) ** 3), fnm=half, fnp=half,
                            elapsed_seconds=0.0)
    cfg = SimpleNamespace(mp_physics=1, icloud=1, cu_physics=0, radt=10.0,
                          radt_minutes=10.0, bl_pbl_physics=0, icloud_bl=0,
                          use_mp_re=0, shcu_physics=0, dt=15.0)
    scheme = ColumnTableRadiation(datetime(2026, 6, 21, 18), flat(37.0), flat(-90.0))
    result = scheme(atmosphere=atmosphere, state=state, cfg=cfg, fields=dict(
        tsk=flat(302.0), emiss=flat(0.98), albedo=flat(0.2)))
    return {name: cp.asnumpy(getattr(result, name)) for name in (
        "rthratenlw", "rthratensw", "swdown", "glw", "gsw", "olr")}


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [24, 40])
def test_the_workspace_gives_the_frame_words(nz, monkeypatch):
    frame = _radiate(nz)
    assert frame["swdown"].min() > 100.0
    monkeypatch.setattr(cw, "FRAME_CAPACITIES", (8,))
    assert cw.uses_workspace(nz)
    deep = _radiate(nz)
    assert [n for n in frame if frame[n].tobytes() != deep[n].tobytes()] == []


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [300, 1024])
def test_a_deep_column_radiates_like_a_shallow_one(nz):
    deep, shallow = _radiate(nz), _radiate(40)
    assert all(np.isfinite(v).all() for v in deep.values())
    # The same smooth atmosphere on finer layers: the fluxes agree to 3 %.
    for name in ("swdown", "glw", "gsw", "olr"):
        assert abs(deep[name][0, 0] / shallow[name][0, 0] - 1.0) < 0.03, name


@pytest.mark.gpu
def test_the_priced_frame_covers_the_driver_reading():
    import cupy as cp
    from woof.core.kernels import get_kernel_int_defines, kernel_local_size_bytes
    if not hasattr(cp.cuda.driver, "funcGetAttribute"):
        pytest.skip("backend exposes no CUfunction local-size attribute")
    seen = kernel_local_size_bytes(get_kernel_int_defines(
        "goddard", "goddard_bands_columns", cw.unit_defines("goddard", 1024)))
    print(seen)
    assert seen <= cw.WORKSPACE_FRAME_BYTES["goddard"]
