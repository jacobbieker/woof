"""tools/ad/reach_table.py keeps per-architecture check records and merges one module into the table.

Breakage this prevents: a writer that could not reproduce the checked-in table (no per-architecture keys,
no proven_on), so a re-sweep of one module meant hand-editing REACH.json or rewriting every other row.
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "ad"))
import reach_table  # noqa: E402

TABLE_PATH = ROOT / "woof" / "ad" / "kernels" / "reach" / "REACH.json"
UNIT = "woof/core/kernels/mod_x.cu"


def run(tmp_path, sweep, checks, base):
    out = tmp_path / "REACH.json"
    out.write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "sweep.json").write_text(json.dumps(sweep), encoding="utf-8")
    (tmp_path / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
    assert reach_table.main(["--merge", "--sweep", str(tmp_path / "sweep.json"),
                             "--checks", str(tmp_path / "checks.json"), "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_an_empty_merge_reproduces_the_checked_in_table_byte_for_byte(tmp_path):
    base = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    run(tmp_path, [], [], base)
    assert (tmp_path / "REACH.json").read_text(encoding="utf-8") == TABLE_PATH.read_text(encoding="utf-8")


def test_per_arch_records_round_trip_and_replace_only_the_named_module(tmp_path):
    base = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    sweep = [{"unit": UNIT, "outcome": "compiles", "generated": ["k_b", "k_a"],
              "compile_fails": {"k_bad": "adjoint: error: no instance of function template"}}]
    rec = {"unit": UNIT, "inputs": "synthetic", "seeds": [7, 13], "verdict": "CORRECT", "G1_words": 0,
           "G2_float64": 1e-16, "G3": "taylor", "G4": True, "card": "a card", "nvrtc": "13.4"}
    checks = [
        {**rec, "kernel": "k_a", "arch": "sm_86"},
        {**rec, "kernel": "k_a", "arch": "sm_89"},
        {**rec, "kernel": "k_b", "arch": "sm_86"},
        {**rec, "kernel": "k_b", "arch": "sm_89", "verdict": "INCORRECT", "reason": "dot test"},
        {"unit": UNIT, "kernel": "k_a", "inputs": "static", "arch": "sm_120", "static": True,
         "verdict": "COMPILES", "nvrtc": "13.4"},
    ]
    out = run(tmp_path, sweep, checks, copy.deepcopy(base))
    rows = {e["kernel"]: e for e in out["kernels"] if e["module"] == "mod_x"}
    assert [e["kernel"] for e in out["kernels"] if e["module"] == "mod_x"] == ["k_b", "k_a", "k_bad"]
    a = rows["k_a"]
    assert a["status"] == "offered" and a["proven_on"] == ["sm_86", "sm_89"]
    assert set(a["checks"]) == {"synthetic_sm_86", "synthetic_sm_89", "static_sm_120"}
    assert a["checks"]["synthetic_sm_86"]["G3"] == "taylor" and "unit" not in a["checks"]["synthetic_sm_86"]
    assert a["checks"]["static_sm_120"] == {"verdict": "COMPILES", "nvrtc": "13.4"}
    assert rows["k_b"]["status"] == "refused" and "proven_on" not in rows["k_b"]      # one failing card refuses it
    assert rows["k_b"]["reason"].startswith("INCORRECT on synthetic inputs")
    assert rows["k_bad"]["status"] == "refused" and "does not compile (NVRTC)" in rows["k_bad"]["reason"]
    assert out["modules"].count({"module": "mod_x", "kernels": ["k_a"]}) == 1
    others = [e for e in out["kernels"] if e["module"] != "mod_x"]
    assert others == base["kernels"] and out["selftest"] == base["selftest"]
    assert out["counts"]["offered"] == base["counts"]["offered"] + 1
    assert out["proven_on_means"] == base["proven_on_means"]
    # the same sweep again changes nothing
    again = run(tmp_path, sweep, checks, copy.deepcopy(out))
    assert again == out


def test_proven_on_lists_only_passing_architectures_and_a_missing_table_is_an_error(tmp_path):
    base = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
    sweep = [{"unit": UNIT, "outcome": "compiles", "generated": ["k_a"]}]
    rec = {"unit": UNIT, "kernel": "k_a", "inputs": "synthetic", "verdict": "CORRECT", "G3": "taylor", "G4": True}
    checks = [{**rec, "arch": "sm_86"}, {**rec, "arch": "sm_89", "verdict": "NOT EXERCISED"}]
    out = run(tmp_path, sweep, checks, copy.deepcopy(base))
    row = next(e for e in out["kernels"] if e["module"] == "mod_x")
    assert row["status"] == "offered" and row["proven_on"] == ["sm_86"]
    assert "synthetic_sm_89" in row["checks"]
    import pytest
    with pytest.raises(SystemExit):
        reach_table.main(["--merge", "--sweep", str(tmp_path / "sweep.json"), "--out", str(tmp_path / "nope.json")])
    # a compile-fails kernel of a module that compiles, and a --label appended to the table's checked_on
    out = tmp_path / "REACH.json"
    reach_table.main(["--merge", "--sweep", str(tmp_path / "sweep.json"), "--checks", str(tmp_path / "checks.json"),
                      "--out", str(out), "--label", "More text."])
    assert json.loads(out.read_text(encoding="utf-8"))["checked_on"].endswith(" More text.")
