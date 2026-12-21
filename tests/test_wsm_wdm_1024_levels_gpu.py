"""WSM3/5/6/7 and WDM5/6/7 on columns of 257 to 1,024 levels.

Above 256 levels WSM3, WSM5, WSM7, WDM5 and WDM7, and the WDM6, WDM7 and
Thompson reflectivity units, keep their column arrays in a device workspace
(``woof.core.column_workspace.unit_to_workspace``); WSM6 and WDM6 already did
and compile their refusal ceiling raised.  The claims:

1. the source every level count up to 256 compiles is not touched;
2. the workspace moves storage and no arithmetic: a deep column gives the
   same words through it as through a per-thread frame, and in one launch as
   in several chunks;
3. a 1,024-level column runs, moves and conserves water;
4. the bounds, the registry and the memory gate follow.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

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


# --- 1. sources -----------------------------------------------------------

@pytest.mark.parametrize("unit", sorted(cw.FRAME_UNITS))
def test_only_the_storage_changes_in_the_deep_source(unit):
    from woof.core.kernels import module_source_int_defines as source

    macro = cw.FRAME_UNITS[unit]
    extra = _EXTRA.get(unit, ())
    for cap in (64, 256):
        assert "gpuwm_cws" not in source(unit, ((macro, cap),) + extra)
    frame = source(unit, ((macro, DEEP),) + extra)
    deep = source(unit, cw.unit_defines(unit, DEEP) + extra)
    before, after = frame.splitlines(), deep.splitlines()
    added = [line for line in after if line not in set(before)]
    # Every line the route writes is a pointer, an entry signature, its
    # column index or the prelude.
    allowed = re.compile(r"gpuwm_c|GPUWM_C|__shared__ char|^\{$|^\}$|column arrays in|"
                         r"contiguous slot|blockIdx\.x \* blockDim\.x")
    assert added and all(allowed.search(line) for line in added), [
        line for line in added if not allowed.search(line)][:3]
    assert not re.search(r"\w\s*\[[^\]\n]*\b(?:%s|KMAX)\b" % macro,
                         cw._strip_comments(deep))


def test_the_route_refuses_what_it_cannot_move():
    with pytest.raises(ValueError, match="cannot move"):
        cw.unit_to_workspace(
            'float a[WSM3_KMAX];\nstatic const float b[2][WSM3_KMAX] = {0};\n'
            'extern "C" __global__ void f(int n)\n{\n'
            'int c = blockIdx.x * blockDim.x + threadIdx.x;\n}\n', "wsm3", 512)
    with pytest.raises(ValueError, match="one-thread-per-column"):
        cw.unit_to_workspace(
            'extern "C" __global__ void f(int n)\n{\n    float a[WSM3_KMAX];\n}\n',
            "wsm3", 512)
    with pytest.raises(ValueError, match="own level tiers"):
        cw.unit_defines("wsm3", 200)


# --- 2. words -------------------------------------------------------------

def _in_frame(monkeypatch):
    """The same launchers with the arrays left in the thread's frame."""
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
    whole = base._words(base._run(scheme, 300, steps=1)[0])
    monkeypatch.setattr(cw, "WORKSPACE_BUDGET_BYTES", 1)
    from woof.core import wdm6, wsm6
    monkeypatch.setattr(wsm6, "wsm6_tile_limit", lambda nz: 32)
    monkeypatch.setattr(wdm6, "wdm6_tile_limit", lambda nz: 32)
    parts = base._words(base._run(scheme, 300, steps=1)[0])
    assert [n for n in whole if whole[n] != parts[n]] == []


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
            assert deep.tobytes() == _refl(kind, FRAME_NZ).tobytes()


# --- 3. a 1,024-level column ----------------------------------------------

@pytest.mark.gpu
@pytest.mark.parametrize("scheme", ALL)
def test_a_1024_level_column_runs_conserves_water_and_moves(
        scheme, monkeypatch):
    monkeypatch.setattr(base, "DEEP", DEEP)
    base.test_a_256_level_column_runs_conserves_water_and_moves(scheme)


# --- 4. bounds and prices -------------------------------------------------

def test_the_bounds_and_the_registry_say_1024():
    import woof
    from woof import physics_vertical_contract as contract
    from woof.core import wdm6_constants as wdm
    from woof.core import wsm3_constants as wsm3
    from woof.core import wsm6_constants as wsm6

    for bounds in (wsm3.WSM3_VERTICAL_LEVEL_BOUNDS,
                   wsm6.WSM5_VERTICAL_LEVEL_BOUNDS,
                   wsm6.WSM6_VERTICAL_LEVEL_BOUNDS,
                   contract.WSM7_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM5_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM6_VERTICAL_LEVEL_BOUNDS,
                   wdm.WDM7_VERTICAL_LEVEL_BOUNDS):
        assert bounds == (2, DEEP)
    for fn in (wsm3.wsm3_level_tier, wsm6.wsm5_level_tier,
               wdm.wdm5_level_tier, wdm.wdm6_level_tier):
        assert fn(256) == 256 and fn(257) == 288 and fn(DEEP) == DEEP
        with pytest.raises(ValueError):
            fn(DEEP + 1)
    options = json.loads((Path(woof.__file__).parent
                          / "physics_registry_v2.json").read_text())[
                              "components"]["microphysics"]["options"]
    for key in ("wsm3-mp3", "wsm5-mp4", "wsm6-mp6", "wsm7-mp24",
                "wdm5-mp14", "wdm6-mp16", "wdm7-mp26"):
        row = options[key]
        assert row["consumers"]["vertical_level_bounds"]["maximum"] == DEEP
        assert row["compatible_previous_vertical_level_bounds"] == [[2, 256]]


@pytest.mark.parametrize("mp, unit", [(3, "wsm3"), (4, "wsm5"), (24, "wsm7"),
                                      (14, "wdm5"), (26, "wdm7")])
def test_the_memory_gate_prices_the_workspace_and_not_the_deep_frame(mp, unit):
    from test_deep_columns import _experiment
    from woof.core import preflight as pf

    exp = _experiment(DEEP, mp)
    columns = int(exp.root.run.nx) * int(exp.root.run.ny)
    held = pf.generated_column_workspace_bytes(exp)
    assert held >= cw.workspace_bytes(unit, DEEP, columns) > 0
    assert pf.kernel_local_frame_bytes(exp)[unit] == cw.WORKSPACE_FRAME_BYTES[unit]
    assert pf.generated_column_workspace_bytes(_experiment(256, mp)) == 0


@pytest.mark.parametrize("mp", [6, 16])
def test_the_deep_wsm6_and_wdm6_tiles_stay_near_two_gib(mp):
    from test_deep_columns import _experiment
    from woof.core import preflight as pf
    from woof.core.wdm6_constants import wdm6_tile_limit
    from woof.core.wsm6_constants import wsm6_tile_limit

    price = (pf.wsm6_column_workspace_bytes if mp == 6
             else pf.wdm6_column_workspace_bytes)
    limit = wsm6_tile_limit if mp == 6 else wdm6_tile_limit
    assert limit(256) is None and limit(DEEP) % 32 == 0
    assert 0 < price(_experiment(DEEP, mp)) <= 2 << 30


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
