"""WSM3/5/6/7 and WDM5/6/7 on columns of 257 to 1,024 levels.

Above 256 levels WSM3, WSM5, WSM7, WDM5 and WDM7, and the WDM6, WDM7 and
Thompson reflectivity units, keep their column arrays in a device workspace
(``woof.core.column_workspace.unit_to_workspace``); WSM6 and WDM6 already did
and compile their refusal ceiling raised.  The claims:

1. the workspace moves storage and no arithmetic: a deep column gives the
   same words through it as through a per-thread frame, and in one launch as
   in several chunks;
2. a 1,024-level column runs, moves and conserves water.

The composed sources, the bounds, the registry and the memory gate are
``test_column_workspace_units.py``, which needs no device.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import test_wsm_wdm_256_levels_gpu as base  # noqa: E402
from woof.core import column_workspace as cw  # noqa: E402

DEEP = 1024
#: One capacity step above the in-frame tiers.
FRAME_NZ = 260
_EXTRA = {"wdm7": (("WDM_HAIL", 1),), "wdm7_refl": (("WDM_HAIL", 1),)}


def _call_wsm6(cp, d, s, e):
    from woof.core import wsm6

    wsm6.launch_wsm6(
        d["theta"], d["qv"], d["qc"], d["qr"], d["qi"], d["qs"], d["qg"],
        d["rho"], d["pii"], d["pressure"], d["dz"], s["rainnc"],
        s["rainncv"], s["snownc"], s["snowncv"], s["graupelnc"],
        s["graupelncv"], s["sr"], base.DT, **e)


def _call_wdm6(cp, d, s, e):
    from woof.core import wdm6

    wdm6.launch_wdm6(
        d["theta"], d["qv"], d["qc"], d["qr"], d["qi"], d["qs"], d["qg"],
        d["nn"], d["nc"], d["nr"], d["rho"], d["pii"], d["pressure"],
        d["dz"], d["xland"], s["rainnc"], s["rainncv"], s["snownc"],
        s["snowncv"], s["graupelnc"], s["graupelncv"], s["sr"], base.DT, **e)


SIX = ("qv", "qc", "qr", "qi", "qs", "qg")
ALL = base.SCHEMES + ("wsm6", "wdm6")


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    for name, call in (("wsm6", _call_wsm6), ("wdm6", _call_wdm6)):
        monkeypatch.setitem(base._CALL, name, call)
        monkeypatch.setitem(base._CARRIES, name, SIX)


# --- 1. words -------------------------------------------------------------

def _moved(a, b):
    """``name: words that differ (levels, columns, largest difference)``."""
    out = []
    for name in a:
        x, y = np.ascontiguousarray(a[name]), np.ascontiguousarray(b[name])
        moved = np.argwhere(x.view(f"u{x.itemsize}") != y.view(f"u{y.itemsize}"))
        if len(moved):
            gap = np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))
            out.append(f"{name}: {len(moved)} (levels {sorted(set(moved[:, 0].tolist()))[:4]}, "
                       f"columns {sorted(set(moved[:, -1].tolist()))[:4]}, {gap:.3g})")
    return out


def _in_frame(monkeypatch):
    """The same launchers with the arrays left in the thread's frame."""
    from woof.core import wsm_family
    # WSM7's modules are cached by tier: compile this arm's own.
    monkeypatch.setattr(wsm_family, "_module", wsm_family._module.__wrapped__)
    monkeypatch.setattr(cw, "uses_workspace", lambda nz: False)
    monkeypatch.setattr(cw, "unit_defines", lambda unit, nz: (
        (cw.FRAME_UNITS[unit], cw.capacity(nz)),))


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", base.SCHEMES)
def test_the_workspace_gives_the_frame_words(scheme, monkeypatch):
    out, _ = base._run(scheme, FRAME_NZ)
    assert (out["s_rainnc"] > 0).any(), "the comparison graded nothing"
    deep = base._words(out)
    with monkeypatch.context() as m:
        _in_frame(m)
        frame = base._words(base._run(scheme, FRAME_NZ)[0])
    assert [n for n in deep if deep[n] != frame[n]] == []


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ALL)
def test_chunks_of_columns_give_the_words_of_one_launch(scheme, monkeypatch):
    monkeypatch.setattr(base, "NCOL", 80)
    monkeypatch.setattr(base._fields, "__defaults__", (80,))
    whole = base._run(scheme, 300, steps=1)[0]
    monkeypatch.setattr(cw, "WORKSPACE_BUDGET_BYTES", 1)
    from woof.core import wdm6, wsm6
    monkeypatch.setattr(wsm6, "wsm6_tile_limit", lambda nz: 32)
    monkeypatch.setattr(wdm6, "wdm6_tile_limit", lambda nz: 32)
    parts = base._run(scheme, 300, steps=1)[0]
    assert _moved(whole, parts) == []


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ALL)
@pytest.mark.parametrize("byte", (0x00, 0xFF))
def test_the_words_do_not_depend_on_what_the_workspace_held(scheme, byte, monkeypatch):
    """The arrays start as whatever the memory held: a value read before it is
    written shows as a word that moves with the fill (0xFF is a NaN)."""
    import cupy as cp
    plain = base._run(scheme, 300, steps=1)[0]
    empty = cp.empty

    def filled(shape, dtype=float, *args, **kwargs):
        out = empty(shape, dtype, *args, **kwargs)
        out.reshape(-1).view(cp.uint8)[...] = byte
        return out
    monkeypatch.setattr(cp, "empty", filled)
    held = base._run(scheme, 300, steps=1)[0]
    assert _moved(plain, held) == []


def _refl(kind, nz):
    import cupy as cp
    from woof.core import refl, wsm_family
    from woof.core.column_schemes import COLUMN_SCHEMES
    from woof.core.microphysics import launch_column_refl

    f = base._fields(nz)
    f["t"] = f["theta"] * f["pii"]
    d = base._device(cp, f, base._VOLUME + ("t",))
    out = cp.empty(d["t"].shape, cp.float32)
    if kind == "wsm5":
        row = COLUMN_SCHEMES[4]
        launch_column_refl(row, tuple(d[n] for n in row.refl_species),
                           d["t"], d["pressure"], out)
    elif kind == "wsm6":
        refl.launch_refl10cm_wsm6(d["qv"], d["qr"], d["qs"], d["qg"], d["t"],
                                  d["pressure"], out)
    elif kind == "wsm7":
        wsm_family.launch_refl10cm(
            24, qv=d["qv"], species=d, t=d["t"], pressure=d["pressure"],
            refl=out)
    elif kind == "wdm5":
        refl.launch_refl10cm_wdm5(d["qv"], d["qr"], d["nr"], d["qs"], d["t"],
                                  d["pressure"], out)
    elif kind == "thompson":
        refl.launch_refl10cm_thompson(
            d["qv"], d["qr"], d["nr"], d["qs"], d["qg"], d["nr"], d["t"],
            d["pressure"], out)
    else:
        refl.launch_refl10cm_wdm6(
            d["qv"], d["qr"], d["nr"], d["qs"], d["qg"], d["t"],
            d["pressure"], out, mp_physics=26 if kind == "wdm7" else 16)
    return cp.asnumpy(out)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["wsm5", "wsm6", "wsm7", "wdm5", "wdm6",
                                  "wdm7", "thompson"])
def test_reflectivity_runs_at_depth_with_the_frame_words(kind, monkeypatch):
    top = _refl(kind, DEEP)
    assert np.isfinite(top).all() and top.max() > 10.0 and top.min() >= -35.0
    deep = _refl(kind, FRAME_NZ)
    if kind != "wsm6":              # its arrays were never in a frame
        with monkeypatch.context() as m:
            _in_frame(m)
            if kind == "wdm7":
                # Its launcher names the shipped capacity, not the column's.
                from woof.core import refl
                monkeypatch.setattr(refl, "_KMAX", cw.capacity(FRAME_NZ))
            assert deep.tobytes() == _refl(kind, FRAME_NZ).tobytes()


# --- 2. a 1,024-level column ----------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ALL)
def test_a_1024_level_column_runs_conserves_water_and_moves(
        scheme, monkeypatch):
    monkeypatch.setattr(base, "DEEP", DEEP)
    if scheme == "wdm5":
        # WRF fixes the rain substeps before it refreshes the fall speeds, so
        # 20 m layers at 60 s gain water at any depth (64 levels: 3e-3).
        monkeypatch.setattr(base, "DT", 20.0)
    base.test_a_256_level_column_runs_conserves_water_and_moves(scheme)


@pytest.mark.gpu
def test_the_priced_frames_are_what_the_driver_reports():
    import cupy as cp
    from woof.core import wsm_family
    from woof.core.kernels import get_kernel_int_defines, kernel_local_size_bytes

    if not hasattr(cp.cuda.driver, "funcGetAttribute"):
        pytest.skip("backend exposes no CUfunction local-size attribute")
    launched = {
        "wsm3": ("wsm3_column",),
        "wsm5": ("wsm5_column", "wsm5_refl10cm_column"),
        "wdm5": ("wdm5_column", "refl10cm_wdm5_column"),
        "wdm7": ("wdm7_column",), "refl": ("refl10cm_thompson_column",),
        "wdm6_refl": ("refl10cm_wdm6_column",),
        "wdm7_refl": ("refl10cm_wdm6_column",)}
    seen = {unit: max(kernel_local_size_bytes(get_kernel_int_defines(
        unit, name, cw.unit_defines(unit, DEEP) + _EXTRA.get(unit, ())))
        for name in names) for unit, names in launched.items()}
    row = wsm_family.row(24)
    seen["wsm7"] = max(kernel_local_size_bytes(
        wsm_family._function(row, name, DEEP))
        for name in (row.column_kernel, row.refl_kernel))
    over = {u: (n, cw.WORKSPACE_FRAME_BYTES[u]) for u, n in seen.items()
            if n > cw.WORKSPACE_FRAME_BYTES[u]}
    print(seen)
    assert not over


# --- 3. the same column gives the same words wherever it runs -------------

#: On Metal, WDM7 through the workspace at 250 levels gave 12 of 10,240 copies
#: other words, all in 2 of 20 launches.  50 launches of 512 copies see a fault
#: that rare with better than 99% chance (1 - 0.9**50); one launch would not.
COPIES, LAUNCHES = 512, 50


def _workspace_on_metal(scheme, nz):
    from woof.backend import active

    return active() == "mlx" and cw.uses_workspace(nz)


@pytest.mark.parametrize("nz", [60, 120, 250, 300, 1000])
@pytest.mark.parametrize("scheme", ALL)
def test_copies_of_the_same_columns_agree(scheme, nz, monkeypatch):
    """Many threadgroups run the same 32 columns; every copy gives the same words.

    On Metal, WSM7 and WDM7 through the workspace gave whole threadgroups
    other words, while two runs of one column usually agreed.
    """
    group = 32
    launches = LAUNCHES if _workspace_on_metal(scheme, nz) else 5
    source = base._fields

    def tiled(nz, ncol=None, *, seed=3):
        return {k: np.concatenate([np.asarray(v)] * COPIES, axis=-1) if np.ndim(v) else v
                for k, v in source(nz, group, seed=seed).items()}

    monkeypatch.setattr(base, "NCOL", group * COPIES)
    monkeypatch.setattr(base, "_fields", tiled)
    first = None
    for launch in range(launches):
        state = base._run(scheme, nz, steps=1)[0]
        cut = {}
        for name, value in state.items():
            words = np.ascontiguousarray(value)
            cut[name] = words.view(f"u{words.itemsize}").reshape(-1, COPIES, group)
        if first is None:
            first = {name: words[:, :1].copy() for name, words in cut.items()}
        for name, words in cut.items():
            moved = np.flatnonzero((words != first[name]).any(axis=(0, 2)))
            assert moved.size == 0, f"launch {launch}: {name} differs in copies {moved[:20].tolist()}"
