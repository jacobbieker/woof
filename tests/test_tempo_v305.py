"""TEMPO v3.0.5, the generation WRF v4.8.1 pins (phys/TEMPO 881614f), selectable as tempo_version = "v3.0.5".

Breakages these prevent:
* kernels/tempo305 drifting from kernels/tempo (v3.0.3) anywhere but at the marked v3.0.4 (#28) and v3.0.5 (#29)
  sites, so the "v3.0.3 plus the upstream deltas" claim stops being checkable;
* one of the upstream deltas being lost (vtboost .014, melting ventilation 0.28, the 100 % humidity level
  skipped not ending the column, the guarded graupel melt fraction in the reflectivity, the net-flux
  sedimentation update, the explicit substeps keeping their first fall speeds);
* v3.0.5 running the v3.2.5 first-step semantics instead of TEMPO main's SAVE flag, or the v3.2.5 context;
* the hail switch being accepted where no hail category exists.

TEMPO_ORACLE_DIR_V305 names the directory tools/tempo_ref/oracle/build_reference_v305.sh wrote (unmodified
TEMPO 881614f, byte-identical to WRF v4.8.1's phys/TEMPO/src when the WRF tree is given).  With it the GPU
column runtime at v3.0.5 is checked word for word against TEMPO's Fortran in strict numerics.
"""
from __future__ import annotations

import dataclasses
import difflib
import importlib.util
import os
from pathlib import Path

import pytest

from woof.config import RunConfig, validate_run_config

pytest.importorskip("cupy")
from woof.core import tempo_runtime as tr  # noqa: E402

_TINY = dict(nx=8, ny=8, nz=10, dx=3000.0, dy=3000.0, ztop=20000.0, dt=18.0,
             run_seconds=0.0, moist=True)
_MARKERS = ("v3.0.4 (#28)", "v3.0.5 (#29)")


def test_v305_is_selectable_and_not_the_default():
    cfg = RunConfig(**_TINY, mp_physics=900)
    assert cfg.tempo_version == "v3.2.5"
    assert "v3.0.5" in tr.TEMPO_VERSIONS
    validate_run_config(dataclasses.replace(cfg, tempo_version="v3.0.5"))
    with pytest.raises(ValueError, match="tempo_hailhyperaware"):
        validate_run_config(dataclasses.replace(cfg, tempo_version="v3.0.5", tempo_hailhyperaware=False))
    with pytest.raises(ValueError, match="mixed"):
        validate_run_config(dataclasses.replace(cfg, tempo_version="v3.0.5", tempo_precision="mixed"))


def test_v305_context_and_generation():
    assert tr.ctx_dtype("v3.0.5") is tr.CTX_DTYPE
    assert tr._TEMPO_GEN["v3.0.5"] == 305 and 303 < 305 < 325
    assert tr.kernel_dir("v3.0.5").name == "tempo305"
    l303 = tr.blob_layout((tr.kernel_dir("v3.0.3") / "tempo_common.cuh").read_text())
    l305 = tr.blob_layout((tr.kernel_dir("v3.0.5") / "tempo_common.cuh").read_text())
    assert l303 == l305
    assert "881614f68aa65de8f383d56139162049baf600fa" in (
        tr.kernel_dir("v3.0.5") / "NOTICE-TEMPO.txt").read_text()


def _changed_blocks(old: str, new: str):
    a, b = old.splitlines(), new.splitlines()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            yield a[i1:i2], b[j1:j2]


def test_v305_headers_are_v303_plus_marked_upstream_deltas():
    """Every change from kernels/tempo to kernels/tempo305 outside the provenance comments carries a
    #28/#29 marker, and the set of deltas is exactly the upstream one."""
    d303, d305 = tr.kernel_dir("v3.0.3"), tr.kernel_dir("v3.0.5")
    assert sorted(p.name for p in d303.iterdir()) == sorted(p.name for p in d305.iterdir())
    marked = 0
    for path in sorted(d303.glob("*.cuh")):
        for old, new in _changed_blocks(path.read_text(), (d305 / path.name).read_text()):
            text = "\n".join(new)
            if all(line.lstrip().startswith("//") for line in old + new):
                # provenance comments only
                assert "9adf9ef" not in text or "tempo_v3.0.3" in text, (path.name, new)
                continue
            assert any(m in text for m in _MARKERS), (path.name, old, new)
            marked += 1
    assert marked == 7
    column = (d305 / "tempo_column.cuh").read_text()
    processes = (d305 / "tempo_processes.cuh").read_text()
    diags = (d305 / "tempo_diags.cuh").read_text()
    assert "(r_frac - 2.) * .014)" in processes and "(r_frac - 2.) * .016)" not in processes
    assert "olfus * 0.28 * PS(sc3)" in processes and "olfus * 0.2 * PS(sc3)" not in processes
    assert "if (fabs(ssatw[k]) < PS(eps)) continue;" in processes
    assert "rg / tmax(rg + rr, PS(r1))" in diags
    assert "(sed_r[k + 1] - sed_r[k]) * odz" in column
    # The explicit substeps: no fall-speed recompute; the semi-Lagrangian substeps keep theirs.
    assert column.count("rain_fallspeed(P, C, nz, W.rhof, W.l_qr, W.rr, W.ilamr, dz1d, W.vtrr, W.vtnr, nullptr, nullptr);") == 1
    assert column.count("W.ilamg, dz1d, W.vtrg, W.vtng, nullptr, nullptr);") == 1


def test_v305_compiles_with_its_generation_and_keeps_the_save_flag():
    """The adapter keeps TEMPO main's SAVE first_call_main for v3.0.5 as for v3.0.3."""
    src = (Path(tr.__file__).with_name("tempo.py")).read_text()
    assert 'if rt.version in ("v3.0.3", "v3.0.5"):' in src


ORACLE = os.environ.get("TEMPO_ORACLE_DIR_V305")
TABLES = os.environ.get("TEMPO_TABLE_DIR")
TOOL = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "oracle" / "run_woof_oracle.py"


def _oracle(tmp_path, source, oracle=None, aware="on"):
    spec = importlib.util.spec_from_file_location("tempo_run_woof_oracle_v305", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    d = Path(oracle or ORACLE)
    args = tool.parse_args([str(d / "columns_in.bin"), str(d / "columns_catalog.json"),
                            str(d / "ref_out.bin"), *source, "--out", str(tmp_path / "summary.json"),
                            "--mode", "both", "--version", "v3.0.5", "--aware", aware])
    result = tool.run(args)
    for mode, m in result["modes"].items():
        assert m["mismatched"] == 0, (mode, m["max_ulp"], m["first_miss"])
        assert m["values"] == result["values_per_mode"]
        assert m["tempo_undefined_frozen_fraction_cells"] < 0.001 * m["values"]


@pytest.mark.gpu
@pytest.mark.skipif(not ORACLE, reason="TEMPO_ORACLE_DIR_V305 not set")
@pytest.mark.skipif(os.environ.get("GPUWM_WRF_EXACT") != "1", reason="the oracle is word-exact in strict numerics")
def test_v305_column_oracle_fortran_init_blob_is_bitwise(tmp_path):
    _oracle(tmp_path, ["--blob", str(Path(ORACLE) / "tempo_blob.bin")])


@pytest.mark.gpu
@pytest.mark.skipif(not (ORACLE and TABLES), reason="TEMPO_ORACLE_DIR_V305 / TEMPO_TABLE_DIR not set")
@pytest.mark.skipif(os.environ.get("GPUWM_WRF_EXACT") != "1", reason="the oracle is word-exact in strict numerics")
def test_v305_column_oracle_engine_init_is_bitwise(tmp_path):
    _oracle(tmp_path, ["--tables", TABLES])


ORACLE_OFF = os.environ.get("TEMPO_ORACLE_DIR_V305_OFF")


@pytest.mark.gpu
@pytest.mark.skipif(not (ORACLE_OFF and TABLES), reason="TEMPO_ORACLE_DIR_V305_OFF / TEMPO_TABLE_DIR not set")
@pytest.mark.skipif(os.environ.get("GPUWM_WRF_EXACT") != "1", reason="the oracle is word-exact in strict numerics")
def test_v305_column_oracle_switches_off_is_bitwise(tmp_path):
    """WRF v4.8's mp_physics = 88 default (tempo_aerosolaware = tempo_hailaware = 0) as TEMPO documents it:
    build_reference_v305.sh with TEMPO_ORACLE_AWARE=off."""
    _oracle(tmp_path, ["--tables", TABLES], oracle=ORACLE_OFF, aware="off")
