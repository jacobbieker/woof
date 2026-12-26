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

import json
import os
import subprocess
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
    monkeypatch.setattr(cw, "uses_workspace", lambda nz, unit="": False)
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
    # On Metal WDM7 stays out of the workspace, so it has no deep build to read.
    launched = {unit: names for unit, names in launched.items()
                if unit not in cw.FRAME_UNITS or cw.uses_workspace(DEEP, unit)}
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

GROUP, COPIES = 32, 512
#: On Metal WSM7 and WDM7 through the workspace gave whole threadgroups other
#: words, in none of 20 launches of one process and 19 of 20 of the next: more
#: launches in one process do not make up for few processes.  One bad run gave
#: 12 of 10,240 copies; this takes 5,120 in each of six processes.
PROCESSES, LAUNCHES = 6, 10
REFL = ("wsm5", "wsm6", "wsm7", "wdm5", "wdm6", "wdm7", "thompson")
#: WSM7 forced through the workspace: the known fault, run in every process.
CONTROL = "control:wsm7:300"
CASES = ([f"{kind}:{name}:{nz}" for nz in (300, 1000)
          for kind, names in (("column", ALL), ("refl", REFL)) for name in names]
         + ["column:udm:300", "column:thompson44:300", "column:thompson44:1000"]
         + [f"radiation:goddard:{nz}" for nz in (200, 300, 1000)])


def _udm(nz):
    import cupy as cp
    import test_deep_columns_gpu as deep

    fields = {name: cp.concatenate([value] * COPIES, axis=-2)
              for name, value in deep._udm_fields(nz).items()}
    return {name: value.reshape(value.shape[:-2] + (COPIES, -1))
            for name, value in deep._udm_run(fields).items()}


def _thompson44(nz, fields):
    """The generated WRF 4.4 column.  WRF 4.6.1's tables stand in for its own
    (same shapes): this grades repeatability, not WRF 4.4's answer."""
    from pathlib import Path
    import cupy as cp
    from woof.core import thompson_column as tc
    from woof.core.kernels import get_kernel_int_defines
    from woof.physics_compat import user_thompson_table_root

    records, root = {}, Path(user_thompson_table_root())
    for n in ("qr_acr_qg_V4.dat", "qr_acr_qsV2.dat", "freezeH2O.dat"):
        records.update(tc.read_sequential_records(
            root / n, tc.GENERATED_TABLE_FILES[n], byteorder="little"))
    records.update(tc.read_sequential_records(
        tc.auxiliary_path(), tc.AUXILIARY_TABLE_RECORDS[:5]))
    tables = [cp.asarray(np.asarray(records[n]).reshape(
        [x for x in records[n].shape if x != 1], order="F"), dtype=cp.float64, order="F")
        for n in tc.TABLE_ARGUMENTS]
    n = GROUP * COPIES
    d = {k: cp.asarray(np.ascontiguousarray(np.asarray(v, np.float32)))
         for k, v in fields.items() if np.ndim(v) == 3}
    d["ni"] = (d["qi"] > 0).astype(cp.float32) * np.float32(1e5)
    d["t"] = d["theta"] * d["pii"]
    surface = {f"s_{k}": cp.zeros((1, n), cp.float32) for k in (
        "rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "sr")}
    column = {k: cp.zeros(d["t"].shape, cp.float32) for k in ("effc", "effi", "effs", "refl")}
    kernel = get_kernel_int_defines("thompson_column", "thompson_column_step",
                                    cw.unit_defines("thompson_column", nz))
    cw.launch_columns(kernel, "thompson_column", nz, n, (
        *(d[k] for k in ("qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr")), d["t"],
        d["pressure"], d["w"], d["dz"], *surface.values(), *column.values(), np.int32(1),  # 1: with reflectivity
        np.int32(nz), np.int32(n), np.float32(60.0), *tables))
    return {k: cp.asnumpy(v) for k, v in {**d, **surface, **column}.items()}


def _goddard(nz):
    """New Goddard at 64 copies: a launch costs far more than a microphysics one."""
    import test_goddard_1024_levels_gpu as goddard

    out = goddard._radiate(nz, columns=GROUP, cloud=True, copies=64, chunk=1024)
    return {n: np.ascontiguousarray(v).view("u4").reshape(-1, 64, GROUP)
            for n, v in out.items()}


def _odd_copies(kind, name, nz, launches):
    """``{launch: {field: copies that differ from the first launch's first}}``."""
    source, first, odd = base._fields, None, {}
    if kind == "radiation":
        launches = 1  # minutes each on Metal; the fault comes with the process, not the launch

    def tiled(nz, ncol=None, *, seed=3):
        return {k: np.concatenate([np.asarray(v)] * COPIES, axis=-1) if np.ndim(v) else v
                for k, v in source(nz, GROUP, seed=seed).items()}

    with pytest.MonkeyPatch.context() as m:
        m.setitem(base._CALL, "wsm6", _call_wsm6)
        m.setitem(base._CALL, "wdm6", _call_wdm6)
        for six in ("wsm6", "wdm6"):
            m.setitem(base._CARRIES, six, SIX)
        m.setattr(base, "NCOL", GROUP * COPIES)
        m.setattr(base, "_fields", tiled)
        if kind == "control":
            from woof.core import wsm_family
            m.setattr(cw, "METAL_THREAD_MEMORY", frozenset())
            m.setattr(wsm_family, "_module", wsm_family._module.__wrapped__)
        for launch in range(launches):
            if name == "udm":
                out = _udm(nz)
            elif name == "goddard":
                out = _goddard(nz)
            else:
                out = ({"refl": _refl(name, nz)} if kind == "refl"
                       else _thompson44(nz, tiled(nz)) if name == "thompson44"
                       else base._run(name, nz, steps=1)[0])
                assert kind == "refl" or (out["s_rainnc"] > 0).any()
                out = {n: np.ascontiguousarray(v) for n, v in out.items()}
                out = {n: v.view(f"u{v.itemsize}").reshape(-1, COPIES, GROUP)
                       for n, v in out.items()}
            if first is None:
                first = {n: v[..., :1, :].copy() for n, v in out.items()}
            for n, v in out.items():
                axes = tuple(a for a in range(v.ndim) if a != v.ndim - 2)
                moved = np.flatnonzero((v != first[n]).any(axis=axes))
                if moved.size:
                    odd.setdefault(launch, {})[n] = moved.tolist()
    return odd


@pytest.mark.gpu
@pytest.mark.parametrize("nz", [60, 120, 250, 300, 1000])
@pytest.mark.parametrize("scheme", ALL)
def test_copies_of_the_same_columns_agree(scheme, nz):
    """Every threadgroup runs the same 32 columns and gives the same words."""
    assert _odd_copies("column", scheme, nz, 3) == {}


@pytest.mark.gpu
@pytest.mark.timeout(5 * 3600)  # each process takes about 35 minutes
def test_copies_agree_in_every_process_on_metal():
    """Every unit the workspace route has, beside a case known to fail.

    Skipped, not passed, when the known case never failed: the processes
    then met no conditions that show the fault.
    """
    from woof.backend import active

    if active() != "mlx":
        pytest.skip("the fault is Metal's")
    odd, control = {}, 0
    for process in range(PROCESSES):
        run = subprocess.run(
            [sys.executable, os.path.abspath(__file__), CONTROL, *CASES],
            cwd=_ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(
                [_ROOT, os.environ.get("PYTHONPATH", "")])})
        assert run.returncode == 0, run.stderr[-3000:]
        seen = json.loads(run.stdout.splitlines()[-1])
        assert sorted(seen) == sorted([CONTROL, *CASES])
        control += bool(seen.pop(CONTROL))
        odd.update({f"{case} (process {process})": bad for case, bad in seen.items() if bad})
    print(f"the known case failed in {control} of {PROCESSES} processes")
    assert odd == {}
    if not control:
        pytest.skip(f"the known case agreed in all {PROCESSES} processes: nothing graded")


if __name__ == "__main__":
    import woof  # noqa: F401  (installs the backend)

    found = {}
    for case in sys.argv[1:]:
        kind, name, nz = case.split(":")
        found[case] = _odd_copies(kind, name, int(nz), LAUNCHES)
    print(json.dumps(found))
