"""The convection.grell process key on the WRF-Chem package rows.

WRF-Chem's grelldrvct (chem_conv_tr = 1) transports every species of the
package's chem array (chem/module_ctrans_grell.F, nv = 2..num_chem).  The
rows of WOOF's four sets with a WRF chem_opt (radm2 1, radm2sorg 2,
gocart_simple 300, dust 401) therefore all name the process, gated by
``process_sets`` to those of the four sets the row belongs to (a shared row
such as so2 or o3 is not transported in a set without a WRF package).
Prescribed rows (GOCART's background oxidants) are not chem-array species.

The row generators (tools/chem_gocart/make_gocart_rows.py,
tools/chem_radm2/make_radm2_rows.py) call :func:`gate` on every row they
write; ``python tools/chem_ctrans/rows.py`` applies it to the committed
species files in place (idempotent).
"""
import json
import sys
from pathlib import Path

KEY = "convection.grell"
WRF_PACKAGE_SETS = ("radm2", "radm2sorg", "gocart_simple", "dust")


def gate(row):
    """Name KEY on ``row`` (a species row dict) when it belongs to a WRF
    package set; returns the row."""
    if not row.get("transported", True):
        return row
    sets = [s for s in WRF_PACKAGE_SETS if s in row["sets"]]
    if not sets:
        return row
    if KEY not in row["processes"]:
        row["processes"] = list(row["processes"]) + [KEY]
    gates = dict(row.get("process_sets") or {})
    gates[KEY] = sets
    row["process_sets"] = gates
    return row


def main(root):
    for path in sorted((Path(root) / "woof/data/chem/species").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        before = json.dumps(document, indent=2) + "\n"
        for row in document["rows"]:
            gate(row)
        after = json.dumps(document, indent=2) + "\n"
        if after != before:
            path.write_text(after, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
