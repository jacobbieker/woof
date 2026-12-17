"""MPAS-Seaice's mesh init (``seaice_init_mesh``), word for word against v8.4.2 (RKIND 8).

The reference is ``seaice_init_mesh``, ``rescale_mesh``, ``coriolis_parameter``, ``init_boundary`` and the
``interior_*`` routines cut verbatim out of ``mpas_seaice_mesh.F`` (53-615), compiled with gfortran -O0
-ffp-contract=off and run by ``tools/mpas_seaice_oracle/run_mesh_init.F90``; the fixture is
tests/data/oracles/mpas_seaice_mesh_init (see its PROVENANCE.md). The port is
``woof.hex.mpas_seaice.mesh_init_v842``.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with the Fortran only to a tolerance, or only for the arithmetic a numpy restatement
   of it spells (the test this one replaces re-derived the words in numpy): every position, area, kite area,
   triangle area, ``dvEdge``, ``dcEdge``, the interior masks and ``blockIDout`` are word for word; the
   Coriolis parameter is too, under the opt-in glibc sin (``WOOF_GLIBC239_LIBM64=1``, set by the ``glibc239``
   fixture: the pytest battery runs MPAS parity in exact mode, which refuses the correctly rounded sin).
2. A case generator whose bytes drift: the input digests are pinned.
3. A fixture that misses a branch: a sphere not on ``earthRadius`` (unit, and a little off), one on it
   (v8.4.2 still rescales), a restart (nothing moved), the Coriolis parameter off (``fVertex`` untouched),
   a mesh not on a sphere, halo elements (untouched), missing neighbours as 0 and as ``nCells + 1``, entries
   past ``nEdgesOnCell`` (not read).
4. A gate that cannot fail: a mutated rescale (the norm, the area ratio's order, the triangle re-sum), a
   mutated mask (``>=`` for ``>``, the unread entries read) and a mutated Coriolis term produce mismatches.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
import _oracle_toolchains
from woof.verify import mpas_seaice_mesh_init_oracle as oo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def glibc239(monkeypatch):
    """The opt-in glibc 2.39 binary64 sin (LGPL, source checkout only): the oracle's words."""
    from woof.core import glibc239_gpu
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    if not glibc239_gpu.header_path().is_file():
        pytest.skip("the opt-in glibc 2.39 transcription is only in a source checkout")
    monkeypatch.setenv("WOOF_GLIBC239_LIBM64", "1")
    mi._module_on.cache_clear()
    yield
    mi._module_on.cache_clear()


gpu = pytest.mark.usefixtures("glibc239")


def _mismatches(cases=None) -> int:
    want = oo.load_fixture()
    return sum(sum(oo.word_mismatches(oo.run_gpu(case), want[case["name"]]).values()) for case in (cases or oo.cases()))


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/r8": oo.input_digest(case) for case in oo.cases()}


def test_fixture_covers_the_branches():
    fixture = oo.load_fixture()
    cases = {case["name"]: case for case in oo.cases()}
    assert set(fixture) == set(cases)
    seen = dict.fromkeys(("rescaled", "same_radius_rescaled", "restart", "coriolis_off", "planar", "halo",
                          "missing_zero", "missing_dummy", "unread_past_edges", "interior_both", "boundary_both",
                          "block_id"), 0)
    for name, out in fixture.items():
        case, cfg = cases[name], cases[name]["config"]
        assert set(out) == set(oo.OUTPUTS) | {"sphere_radius"}, name
        m, b = case["pools"]["mesh"], out
        sphere = cfg["mesh:on_a_sphere"] and not cfg["config_do_restart"]
        moved = not np.array_equal(out["mesh/xCell"], m["xCell"])
        assert moved == sphere, name
        assert out["sphere_radius"][0] == (oo.EARTH_RADIUS if cfg["mesh:on_a_sphere"] else cfg["mesh:sphere_radius"])
        seen["rescaled"] += int(sphere and cfg["mesh:sphere_radius"] != oo.EARTH_RADIUS)
        seen["same_radius_rescaled"] += int(sphere and cfg["mesh:sphere_radius"] == oo.EARTH_RADIUS)
        seen["restart"] += int(cfg["config_do_restart"])
        seen["planar"] += int(not cfg["mesh:on_a_sphere"])
        # fVertex is set exactly when the Coriolis parameter is on
        solved_v = int(m["nVertices"])
        set_f = not np.any(out["mesh/fVertex"][:solved_v] == -123.0)
        assert set_f == cfg["config_calculate_coriolis"], name
        seen["coriolis_off"] += int(not cfg["config_calculate_coriolis"])
        nv, nc, ne = (int(m[k]) for k in ("nVerticesSolve", "nCellsSolve", "nEdgesSolve"))
        seen["halo"] += int(nc < int(m["nCells"]))
        # the halo's and the dummy's masks are left at the input's -1
        for key, n in (("interiorVertex", nv), ("interiorCell", nc), ("interiorEdge", ne)):
            arr = b[f"boundary/{key}"]
            assert (arr[:n] >= 0).all() and (arr[n:] == -1).all(), (name, key)
        iv, ic, ie = (b[f"boundary/{k}"] for k in ("interiorVertex", "interiorCell", "interiorEdge"))
        seen["interior_both"] += int(iv[:nv].any() and ic[:nc].any() and ie[:ne].any())
        seen["boundary_both"] += int(not iv[:nv].all() and not ic[:nc].all() and not ie[:ne].all())
        seen["block_id"] += int(b["boundary/blockIDout"][0] == 0)
        coc = m["cellsOnCell"][:nc]
        on = np.arange(coc.shape[1])[None, :] < m["nEdgesOnCell"][:nc, None]
        seen["unread_past_edges"] += int(np.any(~on & (coc > int(m["nCells"]))
                                                & (~np.any(on & (coc > int(m["nCells"])), axis=1))[:, None]))
        seen["missing_zero"] += int((m["cellsOnVertex"] == 0).any())
        seen["missing_dummy"] += int((m["cellsOnVertex"] == int(m["nCells"]) + 1).any())
    assert all(seen.values()), seen


@requires_gpu
@gpu
def test_gpu_matches_the_v842_oracle_word_for_word():
    want = oo.load_fixture()
    bad = {case["name"]: oo.word_mismatches(oo.run_gpu(case), want[case["name"]]) for case in oo.cases()}
    assert not any(bad.values()), bad


@requires_gpu
@gpu
@pytest.mark.parametrize(*MODES)
def test_word_exact_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, ["test_gpu_matches_the_v842_oracle_word_for_word"], numerics, exact)


@requires_gpu
@gpu
@pytest.mark.parametrize("original, mutated", [
    # the Coriolis constant 2 omega off by 5e-11 (well over the ulp the correctly rounded sin may differ by)
    ("__dmul_rn(2.0, omega)", "__dmul_rn(2.0000000001, omega)"),
    # sin of the wrong latitude
    ("SI_SIN(latVertex[i])", "SI_SIN(latVertex[i] * 1.0000001)"),
])
def test_a_mutated_coriolis_kernel_is_caught(monkeypatch, original, mutated):
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    real = mi.module_source
    assert real().count(original) == 1
    monkeypatch.setattr(mi, "module_source", lambda trig_kind="cr": real(trig_kind).replace(original, mutated))
    mi._module_on.cache_clear()
    try:
        assert _mismatches() > 0
    finally:
        mi._module_on.cache_clear()


@requires_gpu
@gpu
def test_a_mutated_rescale_is_caught(monkeypatch):
    """The rescale with the unit vector's product and quotient swapped, ``(old * R) / norm``."""
    from woof.hex.mpas_seaice import mesh_init_v842 as mi

    def unit(r, x, y, z, n, radius):
        ox, oy, oz = x[:n].copy(), y[:n].copy(), z[:n].copy()
        norm = r.sqrt(ox * ox + oy * oy + oz * oz)
        x[:n], y[:n], z[:n] = (ox * radius) / norm, (oy * radius) / norm, (oz * radius) / norm

    monkeypatch.setattr(mi, "_unit", unit)
    assert _mismatches() > 0


@requires_gpu
@gpu
def test_a_mutated_area_ratio_is_caught(monkeypatch):
    """``areaCell`` scaled by ``new**2 / old**2`` instead of ``(a / old**2) * new**2``."""
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    real = mi.rescale_mesh

    def rescale(mesh, configs, *, restart=False):
        a = mesh["areaCell"].copy()
        real(mesh, dict(configs), restart=restart)
        if configs.get("mesh:on_a_sphere") and not restart:
            old = float(configs["mesh:sphere_radius"])
            n = int(mesh["nCells"])
            mesh["areaCell"][:n] = a[:n] * (mi.EARTH_RADIUS ** 2 / old ** 2)
            configs["mesh:sphere_radius"] = mi.EARTH_RADIUS

    monkeypatch.setattr(mi, "rescale_mesh", rescale)
    assert _mismatches() > 0


@requires_gpu
@gpu
def test_a_mutated_boundary_mask_is_caught(monkeypatch):
    """``interiorEdge`` with the missing neighbour 0 counted a boundary (``< 1`` as well as ``> nCells``)."""
    import cupy as cp
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    real = mi.init_boundary

    def init_boundary(mesh, boundary):
        real(mesh, boundary)
        ne = int(mesh["nEdgesSolve"])
        coe = mesh["cellsOnEdge"][:ne]
        boundary["interiorEdge"][:ne] = (~cp.any((coe > int(mesh["nCells"])) | (coe < 1), axis=1)).astype(np.int32)

    monkeypatch.setattr(mi, "init_boundary", init_boundary)
    assert _mismatches() > 0


@requires_gpu
@gpu
def test_a_mutated_vertex_mask_is_caught(monkeypatch):
    """``interiorVertex`` counting a missing neighbour 0 as a real cell (``<= nCells`` for ``1 <= . <= nCells``)."""
    import cupy as cp
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    real = mi.init_boundary

    def init_boundary(mesh, boundary):
        real(mesh, boundary)
        nv = int(mesh["nVerticesSolve"])
        cov = mesh["cellsOnVertex"][:nv]
        boundary["interiorVertex"][:nv] = (cp.sum(cov <= int(mesh["nCells"]), axis=1)
                                           == int(mesh["vertexDegree"])).astype(np.int32)

    monkeypatch.setattr(mi, "init_boundary", init_boundary)
    assert _mismatches() > 0


@requires_gpu
@gpu
def test_the_unread_cells_on_cell_entries_matter_to_the_mask(monkeypatch):
    """``interiorCell`` reading entries past ``nEdgesOnCell`` is not the Fortran."""
    import cupy as cp
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    real = mi.init_boundary

    def init_boundary(mesh, boundary):
        real(mesh, boundary)
        nc = int(mesh["nCellsSolve"])
        boundary["interiorCell"][:nc] = (~cp.any(mesh["cellsOnCell"][:nc] > int(mesh["nCells"]), axis=1)).astype(np.int32)

    monkeypatch.setattr(mi, "init_boundary", init_boundary)
    assert _mismatches() > 0


def test_a_restart_on_another_radius_is_refused_by_name():
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpas_seaice import mesh_init_v842 as mi
    with pytest.raises(ConfigurationRefusal, match="inconsistent radii"):
        mi.rescale_mesh({}, {"mesh:on_a_sphere": True, "mesh:sphere_radius": 1.0}, restart=True)


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_seaice")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Seaice oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_seaice_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_seaice_oracle" / "make_mesh_init_fixture.py"),
                    str(tmp_path / "build"), "--out", str(tmp_path / "fixture")], check=True)
    want, got = oo.load_fixture(), np.load(tmp_path / "fixture" / "oracle-r8.npz")
    assert set(got.files) == {f"{c}::{f}" for c, fields in want.items() for f in fields}
    for case, fields in want.items():
        for field, words in fields.items():
            assert oo.word_mismatches({field: got[f"{case}::{field}"]}, {field: words}) == {}, (case, field)
