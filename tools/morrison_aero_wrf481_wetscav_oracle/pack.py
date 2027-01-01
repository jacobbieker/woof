"""Pack the mp_physics=40 wet-scavenging oracle into tests/data/oracles/morrison/aero-wrf481-wetscav.npz.

    python pack.py OUT_DIR

OUT_DIR is build.sh's.  Every input and every other output column of WRF v4.8.1's rows must equal the committed
v4.6.1 fixture's (tests/data/oracles/morrison/aero_oracle), word for word, or nothing is written; the archive then
holds only the five wet-scavenging arrays per configuration, ``{tag}_{name}`` (nz, 1, ncol) float32.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "morrison_aero_wrf461_oracle"))
import validate_morrison_aero_oracle as v  # noqa: E402

WET = ("qlsink", "precr", "preci", "precs", "precg")
OUT = HERE.parents[1] / "tests" / "data" / "oracles" / "morrison" / "aero-wrf481-wetscav.npz"


def main(out_dir: Path):
    arrays = {}
    for variant, tag in v.FIXTURES:
        if variant != "pinned":
            continue
        meta, inputs, expected = v.load_fixture(variant, tag)
        meta1, inputs1, expected1 = v.load_fixture(variant, tag, out_dir)
        for k in inputs:
            assert inputs[k].tobytes() == inputs1[k].tobytes(), (tag, k)
        for k in expected:
            assert expected[k].tobytes() == expected1[k].tobytes(), (tag, k)
        rows = v._rows(out_dir / f"{variant}-{tag}-levels.csv.gz")
        nz, ncol = meta["nz"], meta["ncol"]
        for name in WET:
            a = np.zeros((nz, 1, ncol), np.uint32)
            for r in rows:
                a[int(r["k"]) - 1, 0, int(r["col"]) - 1] = v._word(r[f"{name}_out"])
            arrays[f"{tag}_{name}"] = a.view(np.float32)
    arrays["provenance"] = np.array(json.dumps({
        "wrf": "v4.8.1", "sources": (HERE / "SOURCES.sha256").read_text(),
        "toolchain": (out_dir / "toolchain.txt").read_text(),
        "state": "every input and other output equals tests/data/oracles/morrison/aero_oracle (v4.6.1)"}, indent=1))
    np.savez_compressed(OUT, **arrays)
    print(f"packed {len(arrays) - 1} arrays -> {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
