"""MPAS-Ocean pressure gradient and hmix, word for word against v8.4.2, at RKIND 4 and 8.

The reference is MPAS-Model v8.4.2's own ``ocn_vel_pressure_grad_tend`` (every
``config_pressure_gradient_type``) and ``ocn_vel_hmix_tend`` (del2, Leith,
del4 and the two tensor forms, with ``mpas_tensor_operations`` and the matrix
and vector operators behind them), compiled verbatim with gfortran -O0 -ffp-contract=off at MPAS's default
single precision and at its double precision, and driven by
``tools/mpas_ocean_oracle/run_pgrad_hmix.F90``. The outputs are committed
(tests/data/oracles/mpas_ocean_pgrad_hmix, PROVENANCE.md). When ``GFORTRAN``
(or gfortran on PATH) and ``WOOF_MPAS_V842_SOURCE`` are set, the fixture itself
is rebuilt and compared.

THE BREAKAGES THESE PREVENT
---------------------------
1. A port that agrees with MPAS only to a tolerance, in either precision.
2. A case generator whose bytes drift. The input digests are pinned.
3. A gate that cannot fail. A mutated evaluation order, the Jacobian
   branches' layer-1 term skipped on a land edge, a boundary cell's strain
   rate formed or del4 tensor's viscosity cut to the active levels must
   produce mismatches.
4. An unported option (another pressure-gradient type) silently running as
   something else. It is refused by name.
5. The del4 tensor viscosity quirk corrected in exact mode, or left
   uncorrected in correct mode.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
import _oracle_toolchains
from woof.hex.errors import ConfigurationRefusal
from woof.verify import mpas_ocean_pgrad_hmix_oracle as oo

ROOT = Path(__file__).resolve().parents[1]


def test_case_inputs_are_the_recorded_bytes():
    recorded = dict(reversed(line.split()) for line in
                    (oo.FIXTURE_DIR / "inputs.sha256").read_text(encoding="utf-8").splitlines())
    assert recorded == {f"{case['name']}/{p}": oo.input_digest(case, p)
                        for p in oo.PRECISIONS for case in oo.cases()}


def test_fixture_covers_the_branches():
    all_cases = oo.cases()
    assert {case["pgradType"] for case in all_cases} == set(oo.PGRAD_TYPES)
    assert {case["reals"]["config_common_level_weight"] for case in all_cases} >= {0.0, 0.5, 1.0}
    for flag in oo.FLAGS:
        assert {case["flags"][flag] for case in all_cases} == {True, False}, flag
    for case in all_cases:
        land = case["maxLevelEdgeTop"] == 0
        assert (land & (case["edgeMask"][:, 0] == 1)).any()
        inside = np.arange(case["nVertLevels"])[None, :] < case["maxLevelEdgeTop"][:, None]
        assert (inside & (case["edgeMask"] == 0)).any()
        assert (case["maxLevelVertexTop"] < case["nVertLevels"]).any()
        assert {-1, 1} <= set(np.unique(case["edgeSignOnVertex"]))
        assert (case["dvEdge"] < 0.25 * case["dcEdge"]).any()
    r8 = oo.load_fixture("r8")
    # Leith viscosities on both sides of config_Leith_visc2_max
    leith = [c for c in all_cases if c["flags"]["config_use_Leith_del2"] and not c["flags"]["config_use_mom_del2"]]
    for case in leith:
        visc = r8[case["name"]]["viscosity"]
        cap = case["reals"]["config_Leith_visc2_max"]
        assert (visc == cap).any() and ((visc > 0) & (visc < cap)).any()
    for precision in oo.PRECISIONS:
        fixture = oo.load_fixture(precision)
        assert set(fixture) == {row[0] for row in oo.CASES}
        assert all(np.isfinite(v).all() for c in fixture.values() for v in c.values())
    # the tensor forms: each alone and together, beside the other forms, on boundary edges, disabled
    tensor = [c for c in all_cases if "tensor" in c]
    for knob in ("config_use_mom_del2_tensor", "config_use_mom_del4_tensor"):
        assert {c["tensor"][knob] for c in tensor} == {True, False}, knob
    assert any(c["tensor"]["config_use_mom_del2_tensor"] and c["tensor"]["config_use_mom_del4_tensor"]
               and c["flags"]["config_use_mom_del4"] for c in tensor)
    assert any(c["flags"]["config_disable_vel_hmix"] for c in tensor)
    for case in tensor:
        n = case["edgeNormalVectors"]
        assert np.allclose((n * n).sum(axis=1), 1.0)
        assert np.allclose((n * case["edgeTangentVectors"]).sum(axis=1), 0.0)
    boundary = [c for c in tensor if c["tensor"]["boundary"]]
    assert boundary
    for case in boundary:
        nc, ne = case["nCells"], case["nEdges"]
        on_boundary = (case["cellsOnEdge"][: ne - 1] == nc).any(axis=1)
        assert on_boundary.any() and (case["maxLevelEdgeTop"][: ne - 1][on_boundary] > 0).any()
        inside = np.arange(case["edgesOnCell"].shape[1])[None, :] < case["nEdgesOnCell"][:, None]
        assert not (inside & (case["edgesOnCell"] == ne)).any()


def test_unported_options_are_refused_by_name():
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    assert [ph.pgrad_type_code(t) for t in oo.PGRAD_TYPES] == [1, 2, 3, 4, 5]
    with pytest.raises(ConfigurationRefusal) as exc:
        ph.pgrad_type_code("Jacobian_POM_SCRUM")
    assert "config_pressure_gradient_type" in str(exc.value)
    with pytest.raises(ConfigurationRefusal, match=ph.DEL4_TENSOR_VISCOSITY_KEY):
        ph.del4_tensor_viscosity_all_levels("every_level")


def test_the_tensor_forms_are_no_longer_refused():
    from woof.hex.mpas_ocean import forcing_v842
    configs = forcing_v842._configs({"config_use_mom_del2_tensor": True, "config_use_mom_del4_tensor": True,
                                    "config_physics_mode": "correct"})
    forcing_v842.refuse_unported(configs, "r4")
    assert configs["woof_del4_tensor_viscosity"] == "corrected"


def test_the_viscosity_correction_follows_the_physics_mode():
    from woof import quirk_corrections
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    key = ph.DEL4_TENSOR_VISCOSITY_KEY
    assert quirk_corrections.option({"config_physics_mode": "exact"}, key) == "v842"
    assert quirk_corrections.option({"config_physics_mode": "correct"}, key) == "corrected"
    assert ph.del4_tensor_viscosity_all_levels("v842") and not ph.del4_tensor_viscosity_all_levels("corrected")


def test_pgrad_constants_are_the_rkind_words():
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    d0, g0 = ph.pgrad_constants(1026.0, "r4")
    assert d0.dtype == np.float32 and d0 == np.float32(1.0) / np.float32(1026.0)
    assert g0 == np.float32(9.80616) / np.float32(1026.0)
    d0, g0 = ph.pgrad_constants(1026.0, "r8")
    assert g0.dtype == np.float64 and g0 == 9.80616 / 1026.0


@requires_gpu
@pytest.mark.parametrize("precision", sorted(oo.PRECISIONS))
def test_gpu_matches_the_v842_oracle_word_for_word(precision):
    report = oo.measure(precision)
    bad = {case: {k: v for k, v in fields.items() if v} for case, fields in report.items()}
    assert not any(bad.values()), bad


@requires_gpu
@pytest.mark.parametrize("precision", sorted(oo.PRECISIONS))
@pytest.mark.parametrize("original, mutated, case_name, field", [
    # the Jacobian's zStar denominator reassociated
    ("D(S(M(z2m, z1m), M(z2k, z1k)), S(A(S(z2m, z2k), z1m), z1k))",
     "D(S(M(z2m, z1m), M(z2k, z1k)), S(S(z2m, z2k), S(z1k, z1m)))",
     "jdens_all", "tendPgrad"),
    # the layer-1 term skipped where maxLevelEdgeTop is 0
    ("rk pGrad = M(M((rk)edgeMask[base], invdcEdge), x);\n        tend[base] = A(tend[base], pGrad);",
     "rk pGrad = M(M((rk)edgeMask[base], invdcEdge), x);\n        if (kmax > 0) tend[base] = A(tend[base], pGrad);",
     "jts_gamma1", "tendPgrad"),
    # the Leith viscosity's factors regrouped
    ("visc2 = M(M(M(M(p, M(p, p)), ABS(dRv)), invLength1), (rk)SQRT3);",
     "visc2 = M(M(p, M(p, p)), M(ABS(dRv), M(invLength1, (rk)SQRT3)));",
     "mont_leith", "tendHmix"),
    # del4's vertex sum term regrouped
    ("M(M(M(sign, dcEdge[iEdge]), delsqU[iEdge * nl + k]), invAreaTri1)",
     "M(M(sign, dcEdge[iEdge]), M(delsqU[iEdge * nl + k], invAreaTri1))",
     "montd_del4", "tendHmix"),
    # the strain rate's cell sum term regrouped
    ("M(M(M(sign, o[c]), invAreaCell), dvEdge[iEdge])", "M(M(sign, o[c]), M(invAreaCell, dvEdge[iEdge]))",
     "zmid_del2_tensor", "tendHmix"),
    # the divergence of the tensor's term regrouped
    ("M(M(signDv, dot), invAreaCell)", "M(signDv, M(dot, invAreaCell))", "mont_del4_tensor", "tendHmix"),
    # sqrt(coef*meshScalingDel4) split into two roots
    ("mode == 0 ? coefScaled : SQRT(coefScaled)", "mode == 0 ? coefScaled : M(SQRT(coef), SQRT(meshScaling[iEdge]))",
     "jdens_all_tensor", "tendHmix"),
    # the boundary cell's strain rate formed from its own edges instead of left zero
    ("    if (iCell < nCompute) {\n        const rk invAreaCell = D((rk)1.0, areaCell[iCell]);\n"
     "        const int n = nEdgesOnCell[iCell];\n        for (int i = 0; i < n; ++i) {\n"
     "            const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;\n"
     "            const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];\n            const rk *o",
     "    if (iCell < nCellRows) {\n        const rk invAreaCell = D((rk)1.0, areaCell[iCell]);\n"
     "        const int n = nEdgesOnCell[iCell];\n        for (int i = 0; i < n; ++i) {\n"
     "            const int iEdge = edgesOnCell[iCell * maxEdges + i] - 1;\n"
     "            const rk sign = (rk)edgeSignOnCell[iCell * maxEdges + i];\n            const rk *o",
     "boundary_tensor", "tendHmix"),
    # del4 tensor's viscosity cut to the active levels
    ("if (mode == 2 && viscAllLevels) viscosity", "if (mode == 2 && viscAllLevels && k < maxLevelEdgeTop[iEdge]) viscosity",
     "mont_del4_tensor", "viscosity"),
])
def test_a_mutated_port_is_caught(monkeypatch, precision, original, mutated, case_name, field):
    from woof.hex.mpas_ocean import pgrad_hmix_v842
    real = pgrad_hmix_v842.module_source
    assert real("r4").count(original) == 1
    monkeypatch.setattr(pgrad_hmix_v842, "module_source", lambda p="r4": real(p).replace(original, mutated))
    pgrad_hmix_v842._module_on.cache_clear()
    try:
        case = next(c for c in oo.cases() if c["name"] == case_name)
        got = oo.run_gpu(case, precision)
        assert oo.bit_mismatches(got[field], oo.load_fixture(precision)[case_name][field]) > 0
    finally:
        pgrad_hmix_v842._module_on.cache_clear()


@requires_gpu
@pytest.mark.parametrize("precision", sorted(oo.PRECISIONS))
def test_the_corrected_del4_tensor_viscosity(precision):
    """v8.4.2 adds config_mom_del4_tensor * meshScalingDel4 into viscosity at
    every level; corrected, del4 tensor adds nothing, and the tendency is the same."""
    dtype = oo.PRECISIONS[precision]
    case = next(c for c in oo.cases() if c["name"] == "mont_del4_tensor")
    exact = oo.run_gpu(case, precision)
    assert oo.bit_mismatches(exact["viscosity"], oo.load_fixture(precision)[case["name"]]["viscosity"]) == 0
    expected = dtype(case["tensor"]["config_mom_del4_tensor"]) * np.asarray(case["meshScalingDel4"], dtype)
    assert np.array_equal(exact["viscosity"], np.broadcast_to(expected[:, None], exact["viscosity"].shape))
    for corrections in ({"config_physics_mode": "correct"}, {"woof_del4_tensor_viscosity": "corrected"}):
        corrected = oo.run_gpu(case, precision, **corrections)
        assert not corrected["viscosity"].any()
        for field in ("tendPgrad", "tendHmix"):
            assert oo.bit_mismatches(corrected[field], exact[field]) == 0, field


def _tensor_only(case, precision, cut):
    """The boundary case's tensor forms alone, on its arrays or on arrays cut to
    the loops' extents (as split_step and rk4 cut the pools: the boundary edges
    then name a cell past the cell arrays, as nCells+1 does in MPAS)."""
    import cupy as cp
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    from woof.hex.mpas_ocean import tend_v842
    dtype = oo.PRECISIONS[precision]
    nc, ne, nv = case["nCells"] - 1, case["nEdges"] - 1, case["nVertices"] - 1
    rows = {case["nCells"]: nc, case["nEdges"]: ne, case["nVertices"]: nv} if cut else {}
    dev = {}
    for name in oo.INT_FIELDS + oo.MESH_REAL_FIELDS + oo.STATE_FIELDS + oo.OUT_FIELDS + oo.TENSOR_FIELDS:
        a = np.ascontiguousarray(case[name], np.int32 if name in oo.INT_FIELDS else None)
        a = a if name in oo.INT_FIELDS else a.astype(dtype)
        dev[name] = cp.asarray(np.ascontiguousarray(a[: rows.get(a.shape[0], a.shape[0])]))
    t = case["tensor"]
    with tend_v842.halo_extents(cells=[nc] * 4, edges=[ne] * 4, vertices=[nv] * 4):
        ph.vel_hmix_tend(
            mesh=dev, divergence=dev["divergence"], relative_vorticity=dev["relativeVorticity"],
            normal_velocity=dev["normalVelocity"], tangential_velocity=dev["tangentialVelocity"],
            viscosity=dev["viscosity"], tend=dev["tendHmix"], config_disable_vel_hmix=False,
            config_use_mom_del2=False, config_mom_del2=1.0, config_use_Leith_del2=False,
            config_Leith_parameter=1.0, config_Leith_dx=1.0, config_Leith_visc2_max=1.0,
            config_use_mom_del4=False, config_mom_del4=1.0, config_mom_del4_div_factor=1.0,
            config_use_mom_del2_tensor=True, config_mom_del2_tensor=t["config_mom_del2_tensor"],
            config_use_mom_del4_tensor=True, config_mom_del4_tensor=t["config_mom_del4_tensor"],
            woof_del4_tensor_viscosity="v842")
    return {name: cp.asnumpy(dev[name])[:ne] for name in ("tendHmix", "viscosity")}


@requires_gpu
@pytest.mark.parametrize("precision", sorted(oo.PRECISIONS))
def test_the_tensor_forms_on_pools_cut_to_the_block(precision):
    """split_step and rk4 cut every array to the block's count; the tensor
    scratch keeps MPAS's zero nCells+1 cell (and garbage edge) past them, so
    the words are those of the uncut arrays."""
    case = next(c for c in oo.cases() if c["name"] == "boundary_tensor")
    whole, cut = _tensor_only(case, precision, False), _tensor_only(case, precision, True)
    for field in whole:
        assert oo.bit_mismatches(cut[field], whole[field]) == 0, field


def test_the_integrators_refuse_a_tensor_form_without_the_edge_vectors():
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    vectors = {"edgeNormalVectors": np.zeros((2, 3)), "edgeTangentVectors": np.zeros((2, 3))}
    for knob in ph.TENSOR_KNOBS:
        with pytest.raises(ConfigurationRefusal, match="edgeTangentVectors") as exc:
            ph.refuse_tensor_without_vectors({knob: True}, {"edgeNormalVectors": vectors["edgeNormalVectors"]})
        assert knob in str(exc.value)
        ph.refuse_tensor_without_vectors({knob: True}, vectors)
        ph.refuse_tensor_without_vectors({knob: True, "config_disable_vel_hmix": True}, {})
    ph.refuse_tensor_without_vectors({}, {})


def _oracle_toolchain() -> tuple[str, Path] | None:
    return _oracle_toolchains.mpas_v842("core_ocean")


@pytest.mark.skipif(_oracle_toolchain() is None,
                    reason="the MPAS-Ocean oracle build needs gfortran (pixi -e mpas-oracle) and "
                           "WOOF_MPAS_V842_SOURCE naming an MPAS-Model v8.4.2 tree")
def test_the_oracle_rebuilt_here_writes_the_fixture(tmp_path):
    gfortran, source = _oracle_toolchain()
    subprocess.run(["bash", str(ROOT / "tools" / "mpas_ocean_oracle" / "build.sh"), str(source),
                    str(tmp_path / "build")], check=True, env={**os.environ, "GFORTRAN": gfortran})
    subprocess.run([sys.executable, str(ROOT / "tools" / "mpas_ocean_oracle" / "make_fixture.py"),
                    str(tmp_path / "build"), "--piece", "pgrad_hmix", "--out", str(tmp_path / "fixture")],
                   check=True)
    for precision in oo.PRECISIONS:
        fresh = np.load(tmp_path / "fixture" / f"oracle-{precision}.npz")
        pinned = np.load(oo.FIXTURE_DIR / f"oracle-{precision}.npz")
        assert sorted(fresh.files) == sorted(pinned.files)
        for key in pinned.files:
            assert oo.bit_mismatches(fresh[key], pinned[key]) == 0, (precision, key)


@requires_gpu
@pytest.mark.parametrize("precision", sorted(oo.PRECISIONS))
def test_del4_scratch_is_not_consumed(monkeypatch, precision):
    """B209: delsq_u/vorticity/divergence rows beyond the halo extents are never written; NaN-filled or
    zero-filled, every del4 case gives the same words."""
    from woof.hex.mpas_ocean import pgrad_hmix_v842 as ph
    del4 = [c for c in oo.cases() if c["flags"]["config_use_mom_del4"] or "tensor" in c]
    assert del4
    for case in del4:
        monkeypatch.setattr(ph, "_POISON_SCRATCH", None)
        clean = oo.run_gpu(case, precision)
        monkeypatch.setattr(ph, "_POISON_SCRATCH", float("nan"))
        poisoned = oo.run_gpu(case, precision)
        assert {k: oo.bit_mismatches(poisoned[k], clean[k]) for k in clean} == {k: 0 for k in clean}, case["name"]
