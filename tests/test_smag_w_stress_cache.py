"""The W face-deformation route of the diff_opt=2 horizontal stress divergence
(on by default; GPUWM_SMAG_W_STRESS_CACHE=0 takes the reference kernel).

The breakage this prevents: the route (smag2d_wfaces.cu
``wrf_smag_w_deformation`` + ``wrf_smag_hd_w_faces``) drifting from the
reference ``wrf_smag_hd_w`` words, reading its borrowed face workspaces
before writing them, being selected while a launch stream is recorded for
the adjoint, or its unit no longer being smag2d's module
source with the route appended.

The last test runs both routes in child processes under fast and strict numerics:
conftest pins strict, and production runs fast.
"""
from __future__ import annotations

from dataclasses import replace

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

SWITCH = "GPUWM_SMAG_W_STRESS_CACHE"


@pytest.mark.parametrize("value,selected", [
    (None, True), ("0", False), ("false", False), ("off", False), ("", False),
    ("1", True)])
def test_the_route_is_on_unless_switched_off(monkeypatch, value, selected):
    from woof.core import ad_seams, dycore, launch_observer

    # The switch alone decides here: a recorded launch stream (an attached seam handler or launch observer,
    # which another test in the same process can leave behind) keeps the reference kernel by design.
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert dycore._smag_w_stress_cache_selected() is selected


@pytest.mark.parametrize("recorder", ["seam_handler", "launch_observer"])
def test_a_recorded_launch_stream_keeps_the_reference_kernel(monkeypatch, recorder):
    from woof.core import ad_seams, dycore, launch_observer

    monkeypatch.setenv(SWITCH, "1")
    if recorder == "seam_handler":
        monkeypatch.setattr(ad_seams, "HANDLER", lambda *args, **kwargs: None)
    else:
        monkeypatch.setattr(launch_observer, "OBSERVER", lambda *args: None)
    assert dycore._smag_w_stress_cache_selected() is False


def test_the_unit_is_smag2d_with_the_route_appended():
    from woof.core import kernels

    smag2d = kernels.module_source("smag2d")
    unit = kernels.module_source("smag2d_wfaces")
    assert unit.startswith(smag2d)
    tail = unit[len(smag2d):]
    assert "void wrf_smag_w_deformation(" in tail and "void wrf_smag_hd_w_faces(" in tail
    assert "smag2d_wfaces" in kernels._DIFFUSION_MODULES
    assert kernels.module_options("smag2d_wfaces") == kernels.module_options("smag2d")
    # smag2d.cu #undefs its grid macros; the unit restates them verbatim.
    smag = (kernels._KDIR / "smag2d.cu").read_text(encoding="utf-8")
    start = smag.index("#define WRF_SMAG_GRID_ARGS")
    macros = smag[start:smag.index('extern "C" __global__', start)]
    assert macros.count("#define") == 2 and macros in tail


def _launch(dycore, state, cfg, km, initial, monkeypatch, enabled):
    if enabled:
        monkeypatch.setenv(SWITCH, "1")
    else:
        monkeypatch.setenv(SWITCH, "0")
    seen = []
    lookup = dycore.get_kernel

    def spy(module, name, *args):
        seen.append((module, name))
        return lookup(module, name, *args)

    monkeypatch.setattr(dycore, "get_kernel", spy)
    out = initial.copy()
    dycore.launch_wrf_smag2d_hd(state, cfg, state.w, km, out, stagger="z",
                                time_t=False)
    monkeypatch.setattr(dycore, "get_kernel", lookup)
    return out, seen


@requires_gpu
@pytest.mark.parametrize("shape", [(8, 7, 11), (12, 1, 13), (9, 5, 1), (36, 97, 125)],
                         ids=["8x7x11", "12x1x13", "9x5x1", "36x97x125"])
@pytest.mark.parametrize("mode", ["periodic", "open_x", "open_y", "specified"])
def test_the_face_route_writes_the_reference_words(monkeypatch, shape, mode):
    import cupy as cp

    from woof.core import dycore
    from woof.verify.npref import random_acoustic_state

    nz, ny, nx = shape
    flat = ny == 1
    state, cfg = random_acoustic_state(
        seed=708, nz=nz, ny=ny, nx=nx, hill_height=0.0 if flat else 80.0,
        hybrid_opt=2, moist=nx != 1, msf_amp=0.0 if flat else 0.1)
    if mode != "periodic":
        cfg = replace(cfg, **{mode: True})
    z, y, x = np.indices((nz, ny, nx))
    km = cp.asarray((5.0 + (0.1 * z + 1.2 * y + 2.3 * x) % 83.0).astype(np.float32))
    # A nonzero incoming tendency exposes any change in the final +=.
    rng = np.random.default_rng(607)
    initial = cp.asarray(rng.normal(0.0, 1e-3, state.w.shape).astype(np.float32))
    # Poison the borrowed face workspaces: the route must write before it reads.
    for slot, face in (("diff6_x", (nz, ny, nx + 1)), ("diff6_y", (nz, ny + 1, nx))):
        state.scratch(face, slot)[...] = cp.float32(np.nan)

    reference, seen_off = _launch(dycore, state, cfg, km, initial, monkeypatch, False)
    candidate, seen_on = _launch(dycore, state, cfg, km, initial, monkeypatch, True)
    assert seen_off == [("smag2d", "wrf_smag_hd_w")]
    assert seen_on == [("smag2d_wfaces", "wrf_smag_w_deformation"),
                       ("smag2d_wfaces", "wrf_smag_hd_w_faces")]
    want = cp.asnumpy(reference).view(np.uint32)
    got = cp.asnumpy(candidate).view(np.uint32)
    assert np.count_nonzero(cp.asnumpy(reference) != cp.asnumpy(initial)) > 0
    assert np.count_nonzero(want != got) == 0


def _identity(boundary_mode, cp):
    """Child-process body: both routes on sloped terrain with WRF-like vertical weights."""
    import test_smag2d_uv_faces as faces
    from woof.core import dycore
    from woof.core.dycore import launch_wrf_smag2d_hd, launch_wrf_smag2d_km

    cfg, state, rng = faces._state(boundary_mode)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    km, kh = (state.scratch((nz, ny, nx), slot) for slot in ("smag_km", "smag_kh"))
    launch_wrf_smag2d_km(state, cfg, km, kh, time_t=False)
    incoming = cp.asarray(rng.standard_normal(state.w.shape), dtype=cp.float32)
    words, seen = {}, []
    launched = dycore.get_kernel
    dycore.get_kernel = lambda module, name: seen.append(name) or launched(module, name)
    for route in ("0", "1"):
        os.environ[SWITCH] = route
        for slot, shape in (("diff6_x", (nz, ny, nx + 1)), ("diff6_y", (nz, ny + 1, nx))):
            state.scratch(shape, slot)[...] = cp.float32(np.nan)
        out = incoming.copy()
        launch_wrf_smag2d_hd(state, cfg, state.w, km, out, stagger="z", time_t=False)
        words[route] = cp.asnumpy(out).view(np.uint32)
    assert seen == ["wrf_smag_hd_w", "wrf_smag_w_deformation", "wrf_smag_hd_w_faces"]
    assert np.all(np.isfinite(words["1"].view(np.float32)))
    assert np.count_nonzero(words["0"] != cp.asnumpy(incoming).view(np.uint32)) > 0
    assert np.array_equal(words["0"], words["1"])
    print("IDENTICAL")


@requires_gpu
@pytest.mark.parametrize("numerics", ["fast", "strict"])
@pytest.mark.parametrize("boundary_mode", ["periodic", "specified", "nested"])
def test_both_routes_write_the_same_words_in_each_numerics_mode(boundary_mode, numerics):
    if numerics == "fast" and os.environ.get("GPUWM_WRF_EXACT", "0") == "1":
        pytest.skip("GPUWM_WRF_EXACT=1 is strict numerics")
    here = Path(__file__).resolve().parent
    # conftest pins strict at import; the child sets its mode after that import and before the first compile.
    code = (f"import os, sys; sys.path.insert(0, {str(here)!r}); import test_smag_w_stress_cache as t; "
            f"os.environ['GPUWM_NUMERICS'] = {numerics!r}; from woof import numerics; "
            f"assert numerics.mode() == {numerics!r}; import cupy; t._identity({boundary_mode!r}, cupy)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                          cwd=here.parent, env=dict(os.environ))
    assert done.returncode == 0 and "IDENTICAL" in done.stdout, done.stdout[-2000:] + done.stderr[-4000:]


@pytest.mark.parametrize("lateral", [{}, {"specified": True}, {"nested": True}])
@pytest.mark.parametrize("km_opt", [1, 2, 3, 4])
def test_the_face_workspaces_are_priced_without_the_sixth_order_filter(km_opt, lateral):
    """The route adds no memory: its two buffers are the mixing package's own."""
    from woof.config import RunConfig
    from woof.core.preflight import scratch_slot_registry

    cfg = RunConfig(nx=16, ny=14, nz=12, dx=1000.0, dy=1000.0, dt=5.0, ztop=9000.0,
                    run_seconds=0.0, moist=True, diff_opt=2, km_opt=km_opt, khdif=10.0,
                    kvdif=10.0, diff_6th_opt=0, **lateral)
    for slots in (scratch_slot_registry(cfg), scratch_slot_registry(cfg, tile_buffer=True)):
        assert slots["diff6_x"] == (12, 14, 17)
        assert slots["diff6_y"] == (12, 15, 16)
