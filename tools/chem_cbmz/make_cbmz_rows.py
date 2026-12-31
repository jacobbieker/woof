"""Write the CBMZ_MOSAIC_4BIN (chem_opt 7) species rows and set.

Usage: python tools/chem_cbmz/make_cbmz_rows.py REGISTRY_CHEM [--check]

REGISTRY_CHEM is WRF v4.8.1's Registry/registry.chem (package cbmz_mosaic_4bin, :3948, and the state lines' names
and units).  Run after tools/chem_radm2/make_radm2_rows.py, which rewrites the rows the two packages share:

* the 34 CBM-Z gases RADM2, GOCART or CAMS already carry join the set where they are: ``chem.cbmz`` is added and
  gated to the set, every process of theirs other than vertical mixing and Fast-TUV photolysis is gated to the
  sets it already served (so nothing of RADM2's, GOCART's or CAMS's acts in a chem_opt 7 run), and those two act
  in it as well;
* the other 19 CBM-Z gases and MOSAIC's 44 aerosol rows go to woof/data/chem/species/cbmz_mosaic.json.

``--check`` rewrites nothing and fails when a file would change.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SET = "cbmz_mosaic_4bin"
SHARED_OK = ("mixing.vertmx", "photolysis.ftuv")
CHECK = "--check" in sys.argv[1:]
REGISTRY = Path([a for a in sys.argv[1:] if a != "--check"][0])
SPECIES = ROOT / "woof/data/chem/species"
FAMILY = {"so4": "sulfate", "no3": "nitrate", "cl": "inorganic", "nh4": "ammonium", "na": "seasalt",
          "oin": "pm_other", "oc": "oc", "bc": "bc", "hysw": "pm_other", "water": "pm_other", "num": "number"}
RADICALS = {"ho", "ho2", "ch3o2", "ethp", "to2", "cro", "c2o3", "ro2", "ano2", "nap", "xo2", "xpar", "isopp",
            "isopn", "isopo2"}
#: molar masses of the gases only CBM-Z carries (g/mol): the molecule, or for a lumped species or operator the
#: CBM-Z convention's representative one (par / xpar per carbon).  WRF-Chem's CBM-Z never reads them; WOOF's mass
#: ledger does (ppmv to kg).
MOLAR_MASS = {"ch3o2": 47.03, "ethp": 61.06, "ch3oh": 32.04, "c2h5oh": 46.07, "par": 14.03, "to2": 141.14,
              "cro": 107.13, "open": 98.10, "op3": 118.13, "c2o3": 75.04, "ro2": 61.06, "ano2": 89.07,
              "nap": 47.03, "xo2": 47.03, "xpar": 14.03, "isoprd": 70.09, "isopp": 117.12, "isopn": 162.12,
              "isopo2": 117.12}
PROVENANCE = ("registry.chem:3948 package cbmz_mosaic_4bin (chem_opt 7), WRF v4.8.1; floor = WRF epsilc "
              "1.E-16; default_inflow = epsilc (WOOF's constant stand-in at an inflow face with no enabled "
              "boundary source); tools/chem_cbmz/make_cbmz_rows.py")
changed = []


def dump(path, document):
    text = json.dumps(document, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    changed.append(str(path.relative_to(ROOT)))
    if not CHECK:
        path.write_text(text, encoding="utf-8", newline="\n")


registry = REGISTRY.read_text(errors="replace")
package = next(line for line in registry.splitlines() if line.split()[:2] == ["package", SET])
species = package.split()[4].split(":", 1)[1].split(",")
gases = species[:species.index("so4_a01")]
aerosols = species[species.index("so4_a01"):]
state = {}
for line in registry.splitlines():
    p = line.split()
    if len(p) > 5 and p[0] == "state" and p[4] == "chem":
        quoted = re.findall(r'"([^"]*)"', line)
        state[p[2]] = quoted[-2] if len(quoted) >= 2 else p[2]

shared = {}
for path in sorted(SPECIES.glob("*.json")):
    if path.name == "cbmz_mosaic.json":
        continue
    document = json.loads(path.read_text(encoding="utf-8"))
    touched = False
    for row in document["rows"]:
        if row["name"] not in gases:
            continue
        # idempotent: take the row back to its other sets' form first
        old = [s for s in row["sets"] if s != SET]
        gates = {k: [s for s in v if s != SET] for k, v in (row.get("process_sets") or {}).items()
                 if k != "chem.cbmz"}
        processes = [p for p in row["processes"] if p != "chem.cbmz"]
        for p in processes:
            if p in SHARED_OK:
                if p in gates:
                    gates[p] = gates[p] + [SET]
            elif p not in gates:
                gates[p] = old
        gates["chem.cbmz"] = [SET]
        row["sets"] = old + [SET]
        row["processes"] = processes + ["chem.cbmz"]
        row["process_sets"] = gates
        shared[row["name"]] = path.name
        touched = True
    if touched:
        dump(path, document)

template = next(r for r in json.loads((SPECIES / "radm2.json").read_text(encoding="utf-8"))["rows"]
                if r["name"] == "corn")
rows = []
for name in gases + aerosols:
    if name in shared:
        continue
    aerosol = name in aerosols
    base = name.rsplit("_a0", 1)[0]
    row = {key: template[key] for key in template}
    row.update(name=name, output_name=name, long_name=state.get(name, name),
               units=("kg-1" if base == "num" else "ug kg-1") if aerosol else "ppmv",
               phase="aerosol" if aerosol else "gas",
               family=FAMILY[base] if aerosol else ("radical" if name in RADICALS else "voc"),
               sets=[SET], transported=True, floor=1e-16, default_inflow=1e-16,
               molar_mass_g_mol=None if aerosol else MOLAR_MASS[name],
               processes=["mixing.vertmx", "aerosol.mosaic" if aerosol else "chem.cbmz"],
               emissions=[], boundary=[], drydep=None, settling=None, wetdep_ls_alpha=0.0, aging=None,
               optics=None, mp_coupling=None, exclusive_group=None, process_sets=None, provenance=PROVENANCE)
    rows.append(row)
dump(SPECIES / "cbmz_mosaic.json", {
    "schema": "gpuwm.chem.species.v1", "owner": "pnnl-cbmz-mosaic",
    "description": ("WRF-Chem's CBMZ_MOSAIC_4BIN package (chem_opt 7): the CBM-Z gases no other set carries and "
                    "MOSAIC's 4-section aerosol (11 rows per section), one row per species (registry.chem:3948, "
                    "WRF v4.8.1; tools/chem_cbmz/make_cbmz_rows.py). The CBM-Z gas phase (chem.cbmz) and MOSAIC "
                    "(aerosol.mosaic) run only in the Battelle/PNNL opt-in (optional/wrfchem_pnnl, "
                    "WOOF_ENABLE_WRFCHEM_PNNL=1)."),
    "rows": rows})
dump(ROOT / "woof/data/chem/sets" / f"{SET}.json", {
    "schema": "gpuwm.chem.set.v1", "name": SET,
    "description": ("WRF-Chem's CBMZ_MOSAIC_4BIN package, the CBM-Z gases and MOSAIC's 4-section aerosol, 97 "
                    "species (registry.chem:3948, WRF v4.8.1): CBM-Z by RODAS3, MOSAIC's box chemistry, section "
                    "regridding, nucleation and coagulation, Fast-TUV photolysis, vertical mixing. Runs only in "
                    "the Battelle/PNNL opt-in (optional/wrfchem_pnnl, WOOF_ENABLE_WRFCHEM_PNNL=1)."),
    "wrf_chem_opt": 7, "wrf_tracer_opt": None, "provenance": "registry.chem:3948 package cbmz_mosaic_4bin chem_opt==7"})
if CHECK and changed:
    raise SystemExit(f"would change: {changed}")
print(f"{len(shared)} shared rows, {len(rows)} new rows; changed: {changed}")
