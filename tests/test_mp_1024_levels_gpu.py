"""The other column microphysics schemes on 257 to 1,024 levels.

Kessler, Lin, SBU-YLin, NSSL2 and the Goddard GCE, Lin and aerosol-aware
Morrison reflectivity move their column arrays from the thread's frame to a
device workspace above their in-frame tiers (woof.core.column_workspace);
Morrison, Milbrandt-Yau, aerosol-aware Morrison and NTU compile longer lane
profiles.  Everything runs through ``microphysics.apply`` with a history step
due, so the reflectivity kernels run too.  Per scheme:

1. a 1,024-level column runs, moves and stays finite; so does a column with
   80 of every 95 layers in the lowest 1.6 km, at 95 and 1,024 levels, in this
   process' numerics and in fast numerics;
2. the workspace gives the words of the same arrays left in the frame, in one
   launch as in several chunks; a longer profile gives the words of the
   shipped one.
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

from woof.core import column_workspace as cw  # noqa: E402

pytestmark = pytest.mark.gpu

DEEP = 1024
NX = 40
WORKSPACE = {1: 260, 2: 520, 13: 260, 18: 260, 40: 260, 97: 260}
PROFILE = (9, 10, 40, 56)
MASSES = ("qc", "qr", "qi", "qs", "qg", "qh")
#: Number concentrations (1/kg) by species, whichever name a scheme carries.
NUMBERS = {"nc": 2.0e8, "qndrop": 2.0e8, "nr": 1.0e4, "ni": 5.0e4,
           "ns": 1.0e4, "ng": 1.0e3, "nh": 1.0e1}


def _thin_eta(nz, ztop):
    """Eta faces of ``thin_faces``' heights, for a 7.4 km scale height."""
    from test_physics_256_levels_gpu import thin_faces

    p = np.exp(-thin_faces(nz, ztop) / 7400.0)
    eta = (p - p[-1]) / (p[0] - p[-1])
    eta[0], eta[-1] = 1.0, 0.0
    return eta


def _state(mp, nz, thin=False):
    """A saturated lower troposphere under a mixed-phase deck, to 20 km.

    18 km for scheme 40: in air near 160 K it takes more vapour than there is,
    at 64 levels as at 1,024."""
    import cupy as cp
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics

    cfg = RunConfig(nx=NX, ny=1, nz=nz, dx=3000.0, dy=3000.0,
                    ztop=18000.0 if mp == 40 else 20000.0,
                    dt=20.0, run_seconds=0.0, moist=True, mp_physics=mp)
    coord = make_vertical_coord(nz, eta_levels=_thin_eta(nz, cfg.ztop) if thin else None)
    base = make_base_state(
        coord, lambda z: 295.0 + 0.0042 * np.asarray(z, float),
        p_surf=cfg.p_surf, ztop=cfg.ztop)
    s = init_moist_balanced(
        cfg, coord, base,
        lambda z: 0.013 * np.exp(-np.asarray(z, float) / 2600.0))
    z = np.asarray(s.height_half(), float)[:, None, None]
    across = np.linspace(0.3, 1.7, NX)[None, None, :]
    warm, cold = (z < 4500.0), (z > 3000.0) & (z < 11000.0)
    seeds = {"qc": 1.0e-3 * warm, "qr": 6.0e-4 * warm, "qi": 2.0e-4 * cold,
             "qs": 5.0e-4 * cold, "qg": 4.0e-4 * cold, "qh": 2.0e-4 * cold}
    seeds |= {n: v * (warm if n in ("nc", "qndrop", "nr") else cold)
              for n, v in NUMBERS.items()}
    for name, value in seeds.items():
        field = getattr(s, name, None)
        if field is not None:
            field[...] = cp.asarray(
                np.broadcast_to(value * across, s.p.shape), cp.float32)
    initialize_physics(s, cfg)
    if mp in (10, 40):
        # The column reflectivity kernels are WRF's, melting term included.
        s.refl10cm_from_melting = True
    return s, cfg


def _run(mp, nz, steps=2, thin=False):
    import cupy as cp
    from woof.core import microphysics

    s, cfg = _state(mp, nz, thin)
    names = ("thp", "qv") + MASSES + tuple(NUMBERS)
    held = [n for n in names if getattr(s, n, None) is not None]
    before = {n: cp.asnumpy(getattr(s, n)).copy() for n in held}
    for step in range(steps):
        diagnostics = microphysics.apply(
            s, cfg, cfg.dt, refl_10cm_due=step == steps - 1)
    out = {n: cp.asnumpy(getattr(s, n)) for n in held}
    out["rainnc"] = cp.asnumpy(diagnostics.rainnc)
    refl = getattr(s, "refl_10cm", None)
    if refl is not None:
        out["refl_10cm"] = cp.asnumpy(refl)
    return before, out


def _words(out):
    return {n: a.tobytes() for n, a in out.items()}


def _differ(a, b):
    assert a.keys() == b.keys()
    return [n for n in a if a[n] != b[n]]


@pytest.mark.parametrize("mp", sorted({*WORKSPACE, *PROFILE}))
def test_a_1024_level_column_runs(mp):
    _assert_ran(*_run(mp, DEEP))


@pytest.mark.parametrize("nz", (95, DEEP))
@pytest.mark.parametrize("mp", sorted({*WORKSPACE, *PROFILE}))
def test_thin_layers_near_the_ground_stay_finite(mp, nz):
    _assert_ran(*_run(mp, nz, thin=True))


def test_thin_layers_stay_finite_in_fast_numerics():
    """Fast is the production default, and the battery pins strict."""
    from _numerics_child import run
    run(__file__, ["test_thin_layers_near_the_ground_stay_finite"], "fast", "0")


def _assert_ran(before, out):
    for name, a in out.items():
        assert np.isfinite(a).all(), name
    for name in ("thp", "qv", "qr"):
        assert (before[name] != out[name]).any(), name
    assert (out["qv"] >= 0).all() and (out["rainnc"] > 0).any()


@pytest.mark.parametrize("mp", sorted(WORKSPACE))
def test_the_workspace_gives_the_frame_words(mp, monkeypatch):
    nz = WORKSPACE[mp]
    calls = []
    real = cw.launch

    def launch(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)
    monkeypatch.setattr(cw, "launch", launch)
    deep = _words(_run(mp, nz)[1])
    assert calls, "no kernel took the workspace"
    with monkeypatch.context() as m:
        m.setattr(cw, "WORKSPACE_BUDGET_BYTES", 1)
        assert _differ(deep, _words(_run(mp, nz)[1])) == []
    if mp == 13:
        # Its launcher picks the workspace from the registry row; the sizes
        # of the same arrays in the frame are given by the row's own tier.
        import dataclasses
        from woof.core import column_microphysics as cm
        row = cm.column_kernel_row(13)
        monkeypatch.setattr(cm, "column_kernel_row", lambda mp: (
            dataclasses.replace(row, level_tiers=row.level_tiers + (512,))))
    monkeypatch.setattr(cw, "uses_workspace", lambda nz, unit="": False)
    monkeypatch.setattr(cw, "unit_defines", lambda unit, nz: (
        (cw.FRAME_UNITS[unit], cw.capacity(nz)),))
    if mp == 2:
        from woof.core import lin
        monkeypatch.setattr(lin, "FRAME_TIERS", (128, 256, 512, 544))
    calls.clear()
    frame = _words(_run(mp, nz)[1])
    assert calls == []
    assert _differ(deep, frame) == []


@pytest.mark.parametrize("mp", PROFILE)
def test_a_longer_profile_gives_the_shipped_words(mp, monkeypatch):
    shipped = _words(_run(mp, 200)[1])
    if mp in (9, 10):
        from woof.core import milbrandt2, morrison
        monkeypatch.setattr(
            milbrandt2 if mp == 9 else morrison, "_GENERIC_KMAX", 8)
        monkeypatch.setattr(cw, "capacity", lambda nz: DEEP)
    elif mp == 40:
        from woof.core import morrison_aero
        monkeypatch.setattr(morrison_aero, "KMAX_TIERS", (DEEP,))
    else:
        from woof.core import ntu
        monkeypatch.setattr(ntu, "KMAX_TIERS", (DEEP,))
    assert _differ(shipped, _words(_run(mp, 200)[1])) == []


def test_the_priced_frames_cover_the_driver_readings():
    import cupy as cp
    from woof.core.kernels import get_kernel_int_defines, kernel_local_size_bytes
    from woof.core.kernels.no_ftz import get_kernel_no_ftz

    if not hasattr(cp.cuda.driver, "funcGetAttribute"):
        pytest.skip("backend exposes no CUfunction local-size attribute")
    units = {"kessler": ("kessler_column",), "lin": ("lin_column",),
             "lin_refl": ("refl10cm_lin_column",),
             "gsfcgce_refl": ("gsfcgce_refl_column",),
             "morrison_aero_refl": ("refl10cm_morrison_aero_column",),
             **{u: sorted(cw.WORKSPACE_ENTRIES[u]) for u in (
                 "sbu_ylin", "nssl2", "nssl2_driver_support")}}
    seen = {}
    for unit, entries in units.items():
        load = (get_kernel_no_ftz if unit == "morrison_aero_refl"
                else get_kernel_int_defines)
        seen[unit] = max(kernel_local_size_bytes(
            load(unit, name, cw.unit_defines(unit, DEEP))) for name in entries)
    print(seen)
    assert {u: n for u, n in seen.items() if n > cw.WORKSPACE_FRAME_BYTES[u]} == {}


def test_the_longer_profiles_price_at_their_slope():
    import cupy as cp
    from woof.core import morrison_aero, ntu, preflight as pf
    from woof.core.kernels import get_kernel_int_defines, kernel_local_size_bytes

    if not hasattr(cp.cuda.driver, "funcGetAttribute"):
        pytest.skip("backend exposes no CUfunction local-size attribute")
    seen = {
        "morrison": get_kernel_int_defines(
            "morrison", "mo_sediment_256", (("MORR_KMAX_GENERIC", DEEP),)),
        "milbrandt2": get_kernel_int_defines(
            "milbrandt2", "milbrandt2_sediment_256", (("MY2_KMAX_GENERIC", DEEP),)),
        "morrison_aero": morrison_aero._kernel(
            "morrison_aero_sediment", DEEP, "wrf"),
        "ntu": ntu._module(cp.cuda.runtime.getDevice(), DEEP).get_function("ntu_column_flux_kernel"),
    }
    seen = {u: kernel_local_size_bytes(k) for u, k in seen.items()}
    print(seen)
    for unit, frame in seen.items():
        priced = (pf.KERNEL_MAX_LOCAL_SIZE_BYTES[unit]
                  + pf.DEEP_FRAME_BYTES_PER_LEVEL[unit] * (DEEP - 256))
        assert frame <= priced, unit
