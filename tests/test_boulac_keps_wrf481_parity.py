"""WRF 4.8.1's BouLac and k-epsilon downward length sign (P1, P2), word for word.

WRF 4.8.1 (wrf-model/WRF PR 2431) divides the last, constant-theta step of
the sinking parcel by ``beta*(th(iz)-th(izz))`` in module_bl_boulac.F and in
module_bl_keps.F's boulac_length; 4.6.1 to 4.8.0 divide by the opposite
difference.  ``boulac_generation = "wrf_481"`` (the default) compiles the
4.8.1 sign in exact mode as well as in correct mode (woof.core.boulac.
boulac_down_sign); ``"wrf_471"`` keeps the older arithmetic, which
tests/test_boulac_wrf461_parity.py and tests/test_keps_wrf471_parity.py grade.

The references are byte-unmodified 4.8.1 Fortran:

* BouLac: tools/boulac_wrf461_oracle/build.sh on the 4.8.1 source, the
  driver linked against the 4.8.1 scalar wrf.exe's own module_bl_boulac.o,
  over the same generated grids (tests/data/oracles/boulac/wrf481; the
  inputs are the 4.6.1 deck's).  Four of the five grids reach the branch.
* k-epsilon: tools/keps_wrf471_oracle/wrf481.sh, native_replay.py's
  single-call harness built from the 4.7.1 and 4.8.1 sources, on the seven
  real-forecast entry states (where 4.8.1 is byte-identical to 4.7.1: no
  real column stops in an exactly constant layer) and on constant-theta
  columns that do (tests/data/oracles/keps481).

Discrimination: the 4.8.1 sign against a 4.7.1 record, and the 4.7.1 sign
against a 4.8.1 record, must each differ, so the 0-word arms are not
blind.  Breakage prevented: an exact 4.8.1 run that keeps WRF 4.7.1's sign
(or a 4.7.1 run that takes 4.8.1's), and records that silently stop
reaching the branch.
"""

from __future__ import annotations

import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
import pytest

from woof.verify.boulac_oracle import FIXTURE_DIR, grids, read_record

BOULAC_481 = FIXTURE_DIR / "wrf481"
KEPS_481 = Path(__file__).resolve().parent / "data" / "oracles" / "keps481"
KEPS_MANIFEST = json.loads((KEPS_481 / "manifest.json").read_text())
KEPS_471 = Path(__file__).resolve().parents[1] / "woof" / "data" / "keps" / "wrf471"
#: The BouLac grids whose columns reach the downward linear branch.
BOULAC_REACHED = ("bep40", "idiff40", "rural40", "rural61")
GRIDS = tuple(g["grid"] for g in grids())


def test_the_481_boulac_records_are_pinned_and_reach_the_branch():
    sums = dict(line.split()[::-1] for line in
                (BOULAC_481 / "SHA256SUMS").read_text().splitlines())
    assert sorted(sums) == sorted(f"{g}.rec.bin" for g in GRIDS)
    for name, digest in sums.items():
        assert hashlib.sha256((BOULAC_481 / name).read_bytes()).hexdigest() == digest
    assert (BOULAC_481 / "source-sha256.txt").read_text().startswith(
        "8ce2335f3ecaef0d532d92f7adf6a779af2ea6714e7059c59f62ee008c6fccd4")
    assert "fixture of record: wrfobj" in (BOULAC_481 / "variants-report.txt").read_text()
    for grid in GRIDS:
        old = (FIXTURE_DIR / f"{grid}.rec.bin").read_bytes()
        new = (BOULAC_481 / f"{grid}.rec.bin").read_bytes()
        assert len(old) == len(new)
        assert (old != new) is (grid in BOULAC_REACHED), grid
        # The first step's inputs are the same words (later steps carry the
        # state the sign moved, so only step 1's entry is shared).
        a, b = read_record(FIXTURE_DIR / f"{grid}.rec.bin"), \
            read_record(BOULAC_481 / f"{grid}.rec.bin")
        assert len(a["steps"]) == len(b["steps"])
        for sa, sb in zip(a["steps"][:1], b["steps"][:1]):
            for key in sa["in"]:
                assert np.array_equal(sa["in"][key].view(np.uint32),
                                      sb["in"][key].view(np.uint32)), (grid, key)


def _capture(name):
    return lzma.decompress((KEPS_481 / f"{name}.bin.xz").read_bytes())


def test_the_481_keps_captures_are_pinned_and_discriminate():
    rows = {row["name"]: row for row in KEPS_MANIFEST["captures"]}
    for name, row in rows.items():
        raw = _capture(name[:-len(".bin")])
        assert len(raw) == row["bytes"]
        assert hashlib.sha256(raw).hexdigest() == row["sha256"], name
    assert KEPS_MANIFEST["sources"]["4.8.1"] == (
        "4a77469d16415ac87ee7edf13bcd139b6afa81e03ebbe3990fd5dabaa8e858d7")
    for variant in ("original", "defined"):
        assert _capture(f"keps-constant-2431-471-{variant}") != \
            _capture(f"keps-constant-2431-481-{variant}"), variant
    # The real-forecast entry states never reach the branch: WRF 4.8.1's
    # words there are the committed 4.7.1 captures'.
    real = KEPS_MANIFEST["real_captures_481_byte_identical_to_471"]
    assert sorted(real) == sorted(
        row["name"] for row in json.loads((KEPS_471 / "manifest.json").read_text())["captures"])
    assert all(real.values())


def _strict():
    from woof.wrf_exact import ENABLED
    if not ENABLED:
        pytest.skip("bitwise replay requires GPUWM_WRF_EXACT=1")


@pytest.mark.gpu
@pytest.mark.parametrize("grid", GRIDS)
def test_boulac_481_sign_is_wrf_481s_words(grid):
    _strict()
    from test_boulac_wrf461_parity import mismatches, run_grid
    labels = next(g["labels"] for g in grids() if g["grid"] == grid)
    _inp, rec, results = run_grid(grid, down_sign=True, record_dir=BOULAC_481)
    bad = mismatches(grid, rec, results, labels)
    assert not bad, f"{grid}: {len(bad)} words differ from WRF 4.8.1's, first {bad[:8]}"


@pytest.mark.gpu
@pytest.mark.parametrize("grid", BOULAC_REACHED)
def test_boulac_each_sign_misses_the_other_release(grid):
    _strict()
    from test_boulac_wrf461_parity import mismatches, run_grid
    labels = next(g["labels"] for g in grids() if g["grid"] == grid)
    _inp, rec, results = run_grid(grid, down_sign=True)
    assert mismatches(grid, rec, results, labels), "4.8.1 sign vs the 4.7.1 record"
    _inp, rec, results = run_grid(grid, record_dir=BOULAC_481)
    assert mismatches(grid, rec, results, labels), "4.7.1 sign vs the 4.8.1 record"


def _replay(name, down_sign):
    from tools.keps_wrf471_oracle.replay import replay
    return replay(KEPS_481 / f"{name}.bin.xz", down_sign=down_sign)


@pytest.mark.gpu
@pytest.mark.parametrize("name, down_sign, differ", [
    ("keps-constant-2431-481-defined", True, False),
    ("keps-constant-2431-471-defined", False, False),
    ("keps-control-2431-481-defined", True, False),
    ("keps-control-2431-481-defined", False, False),
    # Discrimination: each sign against the other release's words.
    ("keps-constant-2431-471-defined", True, True),
    ("keps-constant-2431-481-defined", False, True),
])
def test_keps_constant_theta_columns(name, down_sign, differ):
    _strict()
    pytest.importorskip("cupy")
    result = _replay(name, down_sign)
    assert result["words"] > 0
    assert (result["differing_words"] > 0) is differ, result["differing_words"]


@pytest.mark.gpu
@pytest.mark.parametrize("release", ["471", "481"])
def test_keps_byte_unmodified_481_differs_only_by_the_undefined_witness(release):
    """The byte-unmodified captures read WRF's two undefined locals (ttke,
    radsum); every word woof's replay differs from them by is exactly a word
    the defined capture differs from them by, as tests/test_keps_wrf471_parity
    requires of the real captures."""
    _strict()
    pytest.importorskip("cupy")
    from tools.keps_wrf471_oracle.replay import read_capture
    original = read_capture(KEPS_481 / f"keps-constant-2431-{release}-original.bin.xz")
    defined = read_capture(KEPS_481 / f"keps-constant-2431-{release}-defined.bin.xz")
    for group in (0, 1):
        for key, words in original[group].items():
            assert np.array_equal(words.view(np.uint32),
                                  defined[group][key].view(np.uint32)), key
    raw = _replay(f"keps-constant-2431-{release}-original", release == "481")
    for field, words in original[2].items():
        witness = words.view(np.uint32) != defined[2][field].view(np.uint32)
        assert raw["fields"][field]["differing_words"] == int(witness.sum()), field


@pytest.mark.gpu
@pytest.mark.parametrize("name", [row["name"] for row in json.loads(
    (KEPS_471 / "manifest.json").read_text())["captures"]])
def test_keps_real_captures_with_the_481_sign(name):
    """WRF 4.8.1 is byte-identical to 4.7.1 on the real entry states, and so
    is woof's 4.8.1 sign: the defined captures replay with 0 differences."""
    _strict()
    pytest.importorskip("cupy")
    from tools.keps_wrf471_oracle.replay import replay
    result = replay(KEPS_471 / "defined" / (name + ".xz"), down_sign=True)
    assert result["words"] == 60048
    assert result["differing_words"] == 0, result["differing_words"]
