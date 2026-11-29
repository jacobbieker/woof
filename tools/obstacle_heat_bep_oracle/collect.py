"""Write tests/data/obstacle_heat_bep_oracle.json from an oracle build.

    python tools/obstacle_heat_bep_oracle/collect.py BUILD_DIR OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import COLUMNS, samples  # noqa: E402


def main(build_dir, out_json):
    build = Path(build_dir)
    kind, values = samples()
    expected = np.loadtxt(build / "outputs.txt", dtype=np.int64)
    assert expected.size == kind.size
    provenance = (build / "provenance.txt").read_text().splitlines()
    document = {
        "source": "WRF v4.7.1 phys/module_sf_bep_bem.F flux_wall (sfw) and "
                  "flux_flat (sf); byte-identical in v4.8.1",
        "build": "tools/obstacle_heat_bep_oracle/build.sh, gfortran -O0",
        "provenance": provenance[:2],
        "columns": ["kind", *COLUMNS],
        "kind": kind.tolist(),
        "inputs": {name: values[name].view(np.uint32).tolist()
                   for name in COLUMNS},
        "expected": (expected & 0xFFFFFFFF).astype(np.uint32).tolist(),
    }
    Path(out_json).write_text(json.dumps(document, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
