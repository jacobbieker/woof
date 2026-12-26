"""WRF 4.8.0 Shin-Hong on the GPU against the native WRF 4.8.0 objects.

tests/data/oracles/shinhong480_columns holds tools/shinhong480_oracle's
1,161-column corpus (the wide-column regimes at six grid spacings, plus the
YSU counter-gradient, stratocumulus/dissipation and topo_wind arms) and the
outputs of the native WRF 4.8.0 strict objects (wrf.exe f6f47f86's
bl_shinhong.o and module_bl_shinhong.o, GNU 13.3 -O2 -fno-fast-math
-ffp-contract=off -fno-tree-vectorize):

* corpus.wrf-patched-out.bin.gz: the labelled-patched wrapper (TKE copy-in,
  tools/shinhong480_oracle/patch_tke_copyin.py), the referee of record;
* corpus.wrf-out.bin.gz: the pristine wrapper, whose TKE/EL are undefined
  words (it never copies TKE_PBL in) -- every other output is defined.

* corpus.wrf481-out.bin.gz: the native WRF 4.8.1 objects (bl_shinhong.o
  sha256 6da76783..., module_bl_shinhong.o a37eafe6..., the same flags) on
  the same columns; 4.8.1's wrapper copies TKE in, so every word is defined.

Under GPUWM_WRF_EXACT=1 the kernel reproduces each word for word, the
wrf_480 statements the 4.8.0 files (TKE/EL against the patched referee
only) and the wrf_481 statements the 4.8.1 file.  Default arithmetic is not
graded here.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

DATA = (Path(__file__).resolve().parent / "data" / "oracles"
        / "shinhong480_columns")

pytestmark = pytest.mark.skipif(
    os.environ.get("GPUWM_WRF_EXACT") != "1",
    reason="graded under strict arithmetic (GPUWM_WRF_EXACT=1) only")


@pytest.fixture(scope="module")
def replay():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:  # noqa: BLE001
        pytest.skip("no CUDA device")
    from tools.shinhong480_oracle.columns import read_v2, run_port
    recs = read_v2(DATA / "corpus.bin.gz")
    return recs, run_port(recs, generation="wrf_480")


@pytest.fixture(scope="module")
def replay481(replay):
    from tools.shinhong480_oracle.columns import run_port
    recs, _ = replay
    return recs, run_port(recs, generation="wrf_481")


def test_every_word_matches_the_native_481_objects(replay481):
    from tools.shinhong480_oracle.columns import compare, read_wrf_out
    recs, port = replay481
    rep = compare(recs, read_wrf_out(DATA / "corpus.wrf481-out.bin.gz",
                                     recs), port)
    assert rep["words"] == 543816
    assert rep["different"] == 0, {k: v for k, v in rep["fields"].items()
                                   if v["different"]}


def test_the_481_referee_discriminates_the_generations(replay):
    # 4.8.1 moves 13,558 words of this corpus off 4.8.0's (scu search and
    # scales, the ysu-cg mf, entfrac, the NaN-capped xkzh): the wrf_480
    # statements cannot pass the 4.8.1 file.
    from tools.shinhong480_oracle.columns import compare, read_wrf_out
    recs, port = replay
    rep = compare(recs, read_wrf_out(DATA / "corpus.wrf481-out.bin.gz",
                                     recs), port)
    assert rep["different"] > 10000


def test_every_word_matches_the_patched_native_referee(replay):
    from tools.shinhong480_oracle.columns import compare, read_wrf_out
    recs, port = replay
    rep = compare(recs, read_wrf_out(DATA / "corpus.wrf-patched-out.bin.gz",
                                     recs), port)
    assert rep["words"] == 543816
    assert rep["different"] == 0, {k: v for k, v in rep["fields"].items()
                                   if v["different"]}


def test_every_defined_word_matches_the_pristine_native_objects(replay):
    from tools.shinhong480_oracle.columns import compare, read_wrf_out
    recs, port = replay
    rep = compare(recs, read_wrf_out(DATA / "corpus.wrf-out.bin.gz", recs),
                  port)
    bad = {k for k, v in rep["fields"].items() if v["different"]}
    assert bad <= {"tke", "el"}, bad


def test_one_spacing_per_column_matches_the_native_481_objects(replay):
    # The scheme takes dxmeter per column; a hex mesh hands it one per
    # cell.  Launched that way (the SHINHONG_CELL_DX unit), every word is
    # still the 4.8.1 objects'.  That the unit reads each column's own
    # value when spacings mix in a launch is
    # tests/test_shinhong_cell_dx_gpu.py's.
    from tools.shinhong480_oracle.columns import (compare, read_wrf_out,
                                                  run_port)
    recs, _ = replay
    port = run_port(recs, generation="wrf_481", column_dx=True)
    rep = compare(recs, read_wrf_out(DATA / "corpus.wrf481-out.bin.gz",
                                     recs), port)
    assert rep["words"] == 543816
    assert rep["different"] == 0, {k: v for k, v in rep["fields"].items()
                                   if v["different"]}
