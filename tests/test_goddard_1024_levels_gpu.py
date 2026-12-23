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


def _radiate(nz, *, columns=2, cloud=False, copies=1, chunk=None):
    """One ColumnTableRadiation call on a summer-midday column, clear or cloudy;
    ``copies`` repeats the ``columns`` side by side."""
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
    shape = (2, columns * copies)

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
    if cloud:  # a liquid layer whose water differs from column to column
        layer = grid(np.where((p < 9e4) & (p > 7e4), 3e-4, 0.0))
        state.qc = layer * cp.tile(cp.linspace(
            0.0, 1.0, 2 * columns, dtype=cp.float32).reshape(2, columns), (1, copies))
        # Radii in microns, from a scheme that supplies them: without them they are 0 and the cloud is clear.
        state.effc, state.effi, state.effs = (cp.full_like(state.qv, r) for r in (10.0, 50.0, 100.0))
    cfg = SimpleNamespace(mp_physics=8 if cloud else 1, icloud=1, cu_physics=0, radt=10.0,
                          radt_minutes=10.0, bl_pbl_physics=0, icloud_bl=0,
                          use_mp_re=int(cloud), shcu_physics=0, dt=15.0)
    scheme = ColumnTableRadiation(datetime(2026, 6, 21, 18), flat(37.0), flat(-90.0),
                                  **({} if chunk is None else {"column_chunk": chunk}))
    result = scheme(atmosphere=atmosphere, state=state, cfg=cfg, fields=dict(
        tsk=flat(302.0), emiss=flat(0.98), albedo=flat(0.2)))
    return {name: cp.asnumpy(getattr(result, name)) for name in (
        "rthratenlw", "rthratensw", "swdown", "glw", "gsw", "olr")}


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [24, 40])
def test_the_workspace_gives_the_frame_words(nz, monkeypatch):
    frame = _radiate(nz, columns=40, cloud=True)
    # The cloud reaches the solver: thicker water, less sun at the ground.
    assert frame["swdown"].min() < 0.8 * frame["swdown"].max()
    monkeypatch.setattr(cw, "uses_workspace", lambda nz, unit="": True)
    launch, taken = cw.launch, []
    monkeypatch.setattr(cw, "launch", lambda *a, **k: (taken.append(a[1]), launch(*a, **k)))
    deep = _radiate(nz, columns=40, cloud=True)
    assert taken and set(taken) == {"goddard"}
    assert [n for n in frame if frame[n].tobytes() != deep[n].tobytes()] == []
    # 80 columns in chunks of 32 through one small workspace.
    monkeypatch.setattr(cw, "WORKSPACE_BUDGET_BYTES", 1)
    parts = _radiate(nz, columns=40, cloud=True)
    assert [n for n in frame if frame[n].tobytes() != parts[n].tobytes()] == []


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [200, 300, 1024])
def test_a_deep_column_radiates_like_a_shallow_one(nz):
    if not cw.uses_workspace(nz, "goddard"):
        pytest.skip("about 300 KB a thread, reserved for every thread the card holds")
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
