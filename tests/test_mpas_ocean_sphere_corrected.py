"""MPAS-Ocean v8.4.2 at RKIND 8 on a sphere, in corrected mode, without the glibc opt-in.

The sphere's mesh fit (``mpas_initialize_deriv_two``: sin, cos, asin), the velocity reconstruction
(cos, sin) and the bulk wind stress (cos, sin) call glibc's binary64 trig in exact mode, whose LGPL words
need ``WOOF_GLIBC239_LIBM64=1``. In corrected mode (the default) without it they take the correctly
rounded sin/cos and CORE-MATH's correctly rounded ``asin`` (each call within 1 ulp of glibc's): results
within rounding of the glibc words, not word-exact. Exact mode without the opt-in is refused by name. With the opt-in nothing changes (the
word-exact gates: ``test_mpas_ocean_split_step_parity.py``, ``test_mpas_ocean_stream_io.py``, ...).
These tests need no external data: the level-3 analytic sphere of ``test_mpas_ocean_global_init.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal

N_STEPS = 10
#: bound on |corrected - glibc| / max|glibc| of a field after N_STEPS steps (measured: see the test's report)
REL_BOUND = 1e-10
FIELDS = ("layerThickness", "normalVelocity", "temperature", "salinity", "ssh")


def _opt_in_available() -> bool:
    from woof.core import glibc239_gpu
    return glibc239_gpu.header_path().is_file()


@pytest.fixture(scope="module")
def sphere_init(tmp_path_factory):
    import test_mpas_ocean_global_init as g
    from woof.hex.graded_mesh import graded_sphere_mesh
    mesh = graded_sphere_mesh(level=3, zoom=1.0, radius=1.0, dtype=np.float64)
    root = tmp_path_factory.mktemp("sphere")
    g._write_mesh(mesh, root / "mesh.nc")
    from woof.hex.mpas_ocean import global_init_v842 as gi
    gi.build_init_file(mesh_path=root / "mesh.nc", bathymetry=g._bathymetry(), analysis=g._analysis(),
                       out_path=root / "init.nc", start_time=g.IAN_START, options=gi.InitOptions(bathymetry_block=1))
    (root / "namelist.ocean").write_text(g.IAN_NAMELIST, encoding="utf-8")
    return root


def _run(root, name, mode, monkeypatch, opt_in):
    from woof.hex.mpas_ocean import run_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    if opt_in:
        monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    else:
        monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    text = (root / "namelist.ocean").read_text(encoding="utf-8")
    namelist = root / f"namelist.{name}"
    namelist.write_text(text + f"&woof\n    config_physics_mode = '{mode}'\n/\n", encoding="utf-8")
    run_v842.run(namelist=namelist, input=root / "init.nc", out=root / name, n_steps=N_STEPS, precision="r8")
    return sio.read_output(root / name / "output.nc")


@requires_gpu
def test_corrected_mode_runs_the_sphere_without_the_opt_in(sphere_init, monkeypatch, capsys):
    got = _run(sphere_init, "corrected", "correct", monkeypatch, opt_in=False)
    assert got["layerThickness"].shape[0] == N_STEPS + 1
    for name in FIELDS:
        assert np.isfinite(got[name]).all(), name
    assert np.abs(got["normalVelocity"][-1]).max() > 0.0
    if not _opt_in_available():
        pytest.skip("the opt-in transcription is not in this checkout: nothing to compare to")
    want = _run(sphere_init, "glibc", "correct", monkeypatch, opt_in=True)
    report = {}
    differing = 0
    for name in sorted(want):
        if not isinstance(want[name], np.ndarray) or want[name].dtype != np.float64:
            continue
        a, b = got[name], want[name]
        scale = np.abs(b[np.isfinite(b)]).max() if np.isfinite(b).any() else 0.0
        report[name] = float(np.nanmax(np.abs(a - b)) / scale) if scale else 0.0
        differing += int(np.count_nonzero(a != b))
    assert differing, "the opt-in and the corrected words are the same everywhere: the test sees no libm"
    with capsys.disabled():
        worst = sorted(report.items(), key=lambda kv: -kv[1])[:6]
        print(f"\ncorrected vs glibc after {N_STEPS} steps ({differing} words differ), "
              f"worst max|d|/max|glibc|: {worst}")
    assert max(report.values()) < REL_BOUND, report


@requires_gpu
def test_exact_mode_without_the_opt_in_is_refused_by_name(sphere_init, monkeypatch):
    with pytest.raises(ConfigurationRefusal, match="WOOF_GLIBC239_LIBM64=1") as refusal:
        _run(sphere_init, "exact", "exact", monkeypatch, opt_in=False)
    assert refusal.value.knob == "config_physics_mode"
    assert "word-exact" in str(refusal.value)


def test_the_corrected_sphere_fit_compiles_the_correctly_rounded_asin(monkeypatch):
    from woof.hex.mpas_ocean import mesh_init_v842 as mi
    monkeypatch.delenv("WOOF_GLIBC239_LIBM64", raising=False)
    monkeypatch.delenv("WOOF_EXACT_CR", raising=False)
    sphere = {"mesh:on_a_sphere": True, "config_physics_mode": "correct"}
    assert mi.trig(sphere, "r8") == "cr_sphere"
    assert mi.trig({"mesh:on_a_sphere": False, "config_physics_mode": "correct"}, "r8") == "cr"
    src = mi.module_source("r8", "cr_sphere")
    assert "MI_CR_SPHERE" in src and "uw_asin" in src and "WOOF_CR_ASIN_FLT64" in src
    assert "WOOF_CR_ASIN_FLT64" not in mi.module_source("r8", "cr")
