"""Extract E3SM v3.2.0's per-mesh MPAS-Ocean settings into woof's preset table.

E3SM's ``components/mpas-ocean/bld/namelist_files/namelist_defaults_mpaso.xml`` sets some namelist options per
ocean mesh (``ocn_grid="..."``: the time steps, del2/del4 viscosity, mesh scaling, the GM/Redi closures and
tapers, the land-ice fluxes). This writes those rows, and the file's default for each option they set, to
``woof/hex/mpas_ocean/data/e3sm-grid-presets.v1.json``. A row that also depends on another attribute
(``ocn_forcing``) is kept under ``conditional`` with its condition, and is not part of a preset.

Usage: python tools/mpas_ocean_presets/extract_e3sm_presets.py E3SM_SOURCE_ROOT [OUT]
(E3SM_SOURCE_ROOT a checkout of E3SM v3.2.0, commit 648b167b7f95267a159a9fdee25faf604c2bfc4f.)
"""
from __future__ import annotations

import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TAG = "v3.2.0"
COMMIT = "648b167b7f95267a159a9fdee25faf604c2bfc4f"
PATH = "components/mpas-ocean/bld/namelist_files/namelist_defaults_mpaso.xml"
SHA256 = "1b94f3c57190dfd3ffa597b92d83c5af7ba762f529effe09a56d53fba0b0f91f"
OUT = Path(__file__).resolve().parents[2] / "woof/hex/mpas_ocean/data/e3sm-grid-presets.v1.json"


def value(text: str):
    """A namelist literal as JSON: logicals, quoted strings, integers and reals (as Fortran spells them)."""
    t = text.strip()
    if t.lower() in (".true.", ".false."):
        return t.lower() == ".true."
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1]
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t.lower().replace("d", "e"))
    except ValueError:
        return t  # a bare word (e.g. ``none``), kept as written


def extract(source_root: Path) -> dict:
    path = Path(source_root) / PATH
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, expected {SHA256} (E3SM {TAG})")
    root = ET.fromstring(raw)
    defaults, grids, conditional = {}, {}, {}
    for el in root:
        if not isinstance(el.tag, str):
            continue
        attrs = dict(el.attrib)
        grid = attrs.pop("ocn_grid", None)
        if grid is None:
            if not attrs:
                defaults.setdefault(el.tag, value(el.text or ""))
            continue
        if attrs:
            conditional.setdefault(grid, []).append({"option": el.tag, "value": value(el.text or ""), "when": attrs})
            continue
        grids.setdefault(grid, {})[el.tag] = value(el.text or "")
    keys = sorted({k for rows in grids.values() for k in rows} | {c["option"] for rows in conditional.values()
                                                                   for c in rows})
    return {"schema": "woof-hex.mpas-ocean-presets/v1",
            "source": {"repository": "https://github.com/E3SM-Project/E3SM", "tag": TAG, "commit": COMMIT,
                       "path": PATH, "sha256": SHA256, "licence": "BSD-3-Clause (E3SM)"},
            "defaults": {k: defaults[k] for k in keys if k in defaults},
            "grids": {g: dict(sorted(rows.items())) for g, rows in sorted(grids.items())},
            "conditional": {g: rows for g, rows in sorted(conditional.items())}}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1]) if len(argv) > 1 else OUT
    out.write_text(json.dumps(extract(Path(argv[0])), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
