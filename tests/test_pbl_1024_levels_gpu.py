"""Shin-Hong, MYJ, MYJURB, QNSE, BouLac, SASE and terrain drag to 1,024 levels.

Shin-Hong and MYJ keep the column in a workspace sized to the run already and
only raise their guard; terrain drag compiles longer stress profiles; QNSE,
BouLac and SASE move their column arrays from the thread's frame to a device
workspace above 256 levels (woof.core.column_workspace).  Per scheme:

1. a 1,024-level column to a 1 hPa top runs, finite and moving;
2. the same on a grid with 80 of every 95 layers in the lowest 1.6 km, at 95
   and 1,024 levels, in this process' numerics and in fast numerics;
3. the deep build gives the words of the shipped one: at 260 levels the
   workspace build against the same arrays left in the frame, and at 49 the
   raised guard or profile against the shipped source.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(_HERE), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_myj_workspace as myj  # noqa: E402
import test_pbl_qnse_boulac_256_levels as qb  # noqa: E402
import test_physics_256_levels_gpu as base  # noqa: E402
from woof.core import column_workspace as cw  # noqa: E402

pytestmark = pytest.mark.gpu

DEEP = 1024
#: One capacity step above the in-frame tiers.
FRAME_NZ = 260


def _in_frame(monkeypatch):
    """The same launchers with the arrays left in the thread's frame."""
    monkeypatch.setattr(cw, "uses_workspace", lambda nz, unit="": False)
    monkeypatch.setattr(cw, "unit_defines", lambda unit, nz: (
        (cw.FRAME_UNITS[unit], cw.capacity(nz)),))


def _count_launches(monkeypatch):
    """Launches per workspace call, as a list that grows with the calls."""
    counts, launch = [], cw.launch

    def counted(kernel, *args, **kwargs):
        counts.append(0)

        def one(*a):
            counts[-1] += 1
            return kernel(*a)
        return launch(one, *args, **kwargs)
    monkeypatch.setattr(cw, "launch", counted)
    return counts


def _shinhong(nz):
    import cupy as cp
    from woof.core import shinhong as S

    return base._bits(S.launch_shinhong(
        **base._pbl_columns(cp, nz, 64, shinhong=True),
        **base._surface(cp, 64, shinhong=True), dt=30.0, dx=1000.0, dy=1000.0))


def _myj(nz, urban, faces=None):
    host = myj._columns(nz, 6, 21, seed=256, faces=faces)
    out = (myj._run_myjurb_new(host, myj._bep(host, seed=256), flag_bep=True)
           if urban else myj._run_myjpbl_new(host, flqi=True))
    return {k: np.asarray(v.get()) for k, v in out.items()}


def _qnse(nz, mfshconv):
    import cupy as cp
    return qb._run_qnse(cp, nz, mfshconv)


def _boulac(nz):
    import cupy as cp
    return qb._run_boulac(cp, nz, 300)  # wider than two of its 128-column blocks


def _sase(nz, faces=None):
    from test_sase_gpu import _column_tier_probe
    return _column_tier_probe(nz, faces=faces)


def _drag(nz, gwd_opt):
    import cupy as cp
    from woof.core import terrain_drag as td
    return base._run_drag(td, base._drag_case(cp, nz, 64), gwd_opt)


def test_shinhong_runs_1024_levels_and_the_raised_guard_moves_nothing(monkeypatch):
    from woof.core import shinhong as S

    out = _shinhong(DEEP)
    base._assert_ran(out, ("du", "dv", "dtheta", "exch_h", "hpbl"))
    assert ((out["kpbl"] >= 1) & (out["kpbl"] < DEEP)).all()
    shipped = _shinhong(49)
    monkeypatch.setattr(S, "_SHIPPED_KMAX", 8)
    base._assert_bitwise(_shinhong(49), shipped, "SHINHONG_KMAX 256 -> 1024")


@pytest.mark.parametrize("urban", [False, True])
def test_myj_runs_1024_levels_and_the_raised_guard_moves_nothing(urban, monkeypatch):
    from woof.core import myjpbl

    out = _myj(DEEP, urban)
    for name, words in out.items():
        assert np.isfinite(words).all(), name
    assert out["tke"].max() < 100.0 and np.count_nonzero(out["rthblten"]) > 0
    assert (out["pblh"] > 0.0).all() and (out["pblh"] < 6000.0).all()
    assert ((out["kpbl"] >= 1) & (out["kpbl"] <= DEEP)).all()
    shipped = _myj(49, urban)
    monkeypatch.setattr(myjpbl, "MYJ_SHIPPED_KMAX", 8)
    raised = _myj(49, urban)
    assert [n for n in shipped if shipped[n].tobytes() != raised[n].tobytes()] == []


@pytest.mark.parametrize("gwd_opt", [1, 3])
def test_terrain_drag_runs_1024_levels_with_the_shipped_words(gwd_opt, monkeypatch):
    from woof.core import terrain_drag as td

    base._assert_ran(_drag(DEEP, gwd_opt), ("du", "dv"))
    shipped = _drag(49, gwd_opt)
    monkeypatch.setattr(td, "_SHIPPED_KMAX", 8)
    real = td._deepened
    monkeypatch.setattr(td, "_deepened", lambda source, deep: (
        source.replace("#define TD_KMAX 256\n", "#define TD_KMAX 1024\n")
        if deep else real(source, deep)))
    base._assert_bitwise(_drag(49, gwd_opt), shipped, "TD_KMAX 256 -> 1024")


_WORKSPACE = {
    "qnse": (lambda nz: _qnse(nz, False), ("rublten", "rthblten", "exch_h")),
    "qnse-mf": (lambda nz: _qnse(nz, True), ("rublten", "rthblten", "exch_h")),
    "boulac": (_boulac, ("rublten", "rthblten")),
    "sase": (_sase, ("kv_1", "vent0_1", "n2m_1")),
}


@pytest.mark.parametrize("scheme", sorted(_WORKSPACE))
def test_the_workspace_gives_the_frame_words(scheme, monkeypatch):
    run, moved = _WORKSPACE[scheme]
    deep = run(FRAME_NZ)
    base._assert_ran(deep, moved)
    with monkeypatch.context() as m:
        m.setattr(cw, "WORKSPACE_BUDGET_BYTES", 1)
        launches = _count_launches(m)
        parts = run(FRAME_NZ)
    assert max(launches) > 1, "the columns went through in one launch"
    with monkeypatch.context() as m:
        _in_frame(m)
        frame = run(FRAME_NZ)
    assert [n for n in deep if deep[n].tobytes() != frame[n].tobytes()] == []
    assert [n for n in deep if deep[n].tobytes() != parts[n].tobytes()] == []


@pytest.mark.parametrize("scheme", sorted(_WORKSPACE))
def test_a_1024_level_column_runs(scheme):
    run, moved = _WORKSPACE[scheme]
    base._assert_ran(run(DEEP), moved)


_THIN = {
    "shinhong": (_shinhong, ("du", "dtheta")),
    "myj": (lambda nz: _myj(nz, False, base.thin_faces), ("rthblten",)),
    "myjurb": (lambda nz: _myj(nz, True, base.thin_faces), ("rthblten",)),
    "drag1": (lambda nz: _drag(nz, 1), ("du",)),
    "drag3": (lambda nz: _drag(nz, 3), ("du",)),
    **_WORKSPACE,
    "sase": (lambda nz: _sase(nz, base.thin_faces), ("kv_1",)),
}


@pytest.mark.parametrize("nz", [95, DEEP])
@pytest.mark.parametrize("scheme", sorted(_THIN))
def test_thin_layers_near_the_ground_stay_finite(scheme, nz, monkeypatch):
    run, moved = _THIN[scheme]
    monkeypatch.setattr(base, "_faces", base.thin_faces)
    base._assert_ran(run(nz), moved)


def test_thin_layers_stay_finite_in_fast_numerics():
    """Fast is the production default, and the battery pins strict."""
    from _numerics_child import run
    run(__file__, ["test_thin_layers_near_the_ground_stay_finite"], "fast", "0")


def test_the_priced_frames_cover_the_driver_readings():
    import cupy as cp
    from woof.core.kernels import get_kernel_int_defines, kernel_local_size_bytes

    if not hasattr(cp.cuda.driver, "funcGetAttribute"):
        pytest.skip("backend exposes no CUfunction local-size attribute")
    names = {"qnsepbl": ("qnsepbl_column", "mfshconv_column"),
             "boulac": ("boulac_column",),
             "sase": sorted(cw.WORKSPACE_ENTRIES["sase"])}
    seen = {unit: max(kernel_local_size_bytes(get_kernel_int_defines(
        unit, name, cw.unit_defines(unit, DEEP)
        + ((("SASE_TPB", 128),) if unit == "sase" else ())))
        for name in entries) for unit, entries in names.items()}
    print(seen)
    assert {u: n for u, n in seen.items() if n > cw.WORKSPACE_FRAME_BYTES[u]} == {}
