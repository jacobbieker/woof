"""Write the CBMZ_MOSAIC_4BIN (chem_opt 7) species rows and set.

Usage: python tools/chem_cbmz/make_cbmz_rows.py REGISTRY_CHEM [--check]

REGISTRY_CHEM is WRF v4.8.1's Registry/registry.chem (package cbmz_mosaic_4bin, :3948, and the state lines' names
and units).  Run after tools/chem_radm2/make_radm2_rows.py, which rewrites the rows the two packages share:

* the 34 CBM-Z gases RADM2, GOCART or CAMS already carry join the set where they are: ``chem.cbmz`` is added and
  gated to the set, every process of theirs other than vertical mixing, Fast-TUV photolysis and Wesely dry
  deposition is gated to the sets it already served (so nothing of RADM2's, GOCART's or CAMS's acts in a chem_opt
  7 run), and those three act in it as well; where wesely_driver's CBM-Z branch gives a row other numbers than
  RADM2's (sulf takes hno3's velocity, :291; ho and ho2 are not the package's last two gases, so their surface
  resistance is rc's, :242-247) the row's Wesely block carries them under ``by_set``;
* the other 19 CBM-Z gases and MOSAIC's 44 aerosol rows go to woof/data/chem/species/cbmz_mosaic.json; the gases
  wesely_driver's CBM-Z branch gives a velocity carry a Wesely block (par its own, dep_init :2215, :2492, :2704,
  :2921; ch3oh, c2h5oh, open and op3 the species whose velocity it copies, :296-303), the ones it zeroes
  (:294-311) do not name drydep.wesely, so their velocity is the driver's zero.

``--check`` rewrites nothing and fails when a file would change.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SET = "cbmz_mosaic_4bin"
#: chem_opt 9, CBMZ_MOSAIC_4BIN_AQ (registry.chem:3950): the same 97 species and MOSAIC's cloud-borne aerosol
SET_AQ = "cbmz_mosaic_4bin_aq"
BOTH = [SET, SET_AQ]
#: the aqueous package's own processes (cloud chemistry, wet scavenging), gated to it
AQ_OWN = ("cloudchem.mosaic", "wetdep.mosaic")
SHARED_OK = ("mixing.vertmx", "photolysis.ftuv", "drydep.wesely")
#: The set's own processes on a shared gas row, gated to the set
OWN = ("emission.cbmz", "chem.cbmz")
ALL_OWN = OWN + AQ_OWN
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
DEP = "chem/module_dep_simple.F"
#: wesely_driver's CBM-Z copies (module_dep_simple.F:290-303): row -> the species whose velocity it takes
WESELY_COPY = {"sulf": "hno3", "ch3oh": "hcho", "c2h5oh": "hcho", "open": "xyl", "op3": "op2"}
#: dep_init's par numbers (module_dep_simple.F:2215, 2492, 2704, 2921: dvj 0.118, ket's), dratio and scpr23 as the
#: Fortran computed them (tests/data/oracles/chem/wesely_cbmz)
PAR_WESELY = {"hstar": 0.00113, "dhr": 0.0, "f0": 0.0, "dratio": 2.112452507019043, "scpr23": 1.4898877143859863,
              "arm": "general",
              "from": f"hstar {DEP}:2215; dhr {DEP}:2492; f0 {DEP}:2704; dvj {DEP}:2921; dratio and scpr23 "
                      f"{DEP}:3482-3488 (the CBM-Z Wesely oracle, tests/data/oracles/chem/wesely_cbmz)"}
PROVENANCE_AQ = ("registry.chem:3950 package cbmz_mosaic_4bin_aq (chem_opt 9), WRF v4.8.1; floor = WRF epsilc "
                 "1.E-16; default_inflow = epsilc; tools/chem_cbmz/make_cbmz_rows.py")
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
package_aq = next(line for line in registry.splitlines() if line.split()[:2] == ["package", SET_AQ])
species_aq = package_aq.split()[4].split(":", 1)[1].split(",")
assert species_aq[:len(species)] == species, "CBMZ_MOSAIC_4BIN_AQ is CBMZ_MOSAIC_4BIN plus its cloud-borne rows"
cloud_borne = species_aq[len(species):]
gases = species[:species.index("so4_a01")]
aerosols = species[species.index("so4_a01"):]
state = {}
for line in registry.splitlines():
    p = line.split()
    if len(p) > 5 and p[0] == "state" and p[4] == "chem":
        quoted = re.findall(r'"([^"]*)"', line)
        state[p[2]] = quoted[-2] if len(quoted) >= 2 else p[2]

wesely_blocks = {}
for path in sorted(SPECIES.glob("*.json")):
    for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        block = (row.get("drydep") or {}).get("wesely")
        if block is not None and row["name"] in gases:
            wesely_blocks[row["name"]] = block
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
        old = [s for s in row["sets"] if s not in BOTH]
        gates = {k: [s for s in v if s not in BOTH] for k, v in (row.get("process_sets") or {}).items()
                 if k not in ALL_OWN}
        processes = [p for p in row["processes"] if p not in ALL_OWN]
        for p in processes:
            if p in SHARED_OK:
                if p in gates:
                    gates[p] = gates[p] + BOTH
            elif p not in gates:
                gates[p] = old
        for p in OWN:
            gates[p] = list(BOTH)
        for p in AQ_OWN:
            gates[p] = [SET_AQ]
        wesely = (row.get("drydep") or {}).get("wesely")
        if wesely is not None:
            wesely.pop("by_set", None)
        source = WESELY_COPY.get(row["name"])
        if wesely is not None and source is not None:
            copied = {k: v for k, v in wesely_blocks[source].items() if k != "by_set"}
            copied["from"] = (f"{source}'s numbers on {source}'s arm: wesely_driver's CBM-Z branch copies "
                              f"ddvel(p_{row['name']}) = ddvel(p_{source}) ({DEP}:290-291)")
            wesely["by_set"] = {name: copied for name in BOTH}
        elif wesely is not None and wesely["arm"] == "zero_surface":
            own = {k: v for k, v in wesely.items() if k != "by_set"}
            own["arm"] = "general"
            own["from"] = (f"the row's own numbers on rc's arm: in CBM-Z it is not one of the package's last two "
                           f"gases, whose surface resistance wesely_driver zeroes ({DEP}:242-247)")
            wesely["by_set"] = {name: own for name in BOTH}
        row["sets"] = old + BOTH
        row["processes"] = processes + list(ALL_OWN)
        row["process_sets"] = gates
        shared[row["name"]] = path.name
        touched = True
    if touched:
        dump(path, document)

template = next(r for r in json.loads((SPECIES / "radm2.json").read_text(encoding="utf-8"))["rows"]
                if r["name"] == "corn")
rows = []
for name in gases + aerosols + cloud_borne:
    if name in shared:
        continue
    cw = name in cloud_borne
    aerosol = name in aerosols or cw
    base = name.rsplit("_cw0" if cw else "_a0", 1)[0]
    row = {key: template[key] for key in template}
    row.update(name=name, output_name=name, long_name=state.get(name, name),
               units=("kg-1" if base == "num" else "ug kg-1") if aerosol else "ppmv",
               phase="aerosol" if aerosol else "gas",
               family=FAMILY[base] if aerosol else ("radical" if name in RADICALS else "voc"),
               sets=[SET_AQ] if cw else list(BOTH), transported=True, floor=1e-16, default_inflow=1e-16,
               molar_mass_g_mol=None if aerosol else MOLAR_MASS[name],
               # chem_opt 9: mixactivate mixes the aerosol (interstitial and cloud-borne) and vertmx only the gases
               # (dry_dep_driver.F:776-790); cloud-borne rows exist only there
               processes=(["emission.cbmz", "drydep.mosaic", "activation.mosaic", "aerosol.mosaic"] + list(AQ_OWN)
                          if cw else
                          ["emission.cbmz", "drydep.mosaic", "mixing.vertmx", "activation.mosaic",
                           "aerosol.mosaic"] + list(AQ_OWN) if aerosol
                          else ["emission.cbmz", "mixing.vertmx", "chem.cbmz"] + list(AQ_OWN)),
               emissions=[], boundary=[], drydep=None, settling=None, wetdep_ls_alpha=0.0, aging=None,
               optics=None, mp_coupling=None, exclusive_group=None,
               process_sets=(None if cw else
                             {"mixing.vertmx": [SET], "activation.mosaic": [SET_AQ],
                              **{p: [SET_AQ] for p in AQ_OWN}} if aerosol else
                             {p: [SET_AQ] for p in AQ_OWN}),
               provenance=PROVENANCE if not cw else PROVENANCE_AQ)
    wesely = None
    if name == "par":
        wesely = dict(PAR_WESELY)
    elif name in WESELY_COPY:
        source = WESELY_COPY[name]
        wesely = {k: v for k, v in wesely_blocks[source].items() if k != "by_set"}
        wesely["from"] = (f"{source}'s numbers on {source}'s arm: wesely_driver's CBM-Z branch copies "
                          f"ddvel(p_{name}) = ddvel(p_{source}) ({DEP}:296-303)")
    if wesely is not None:
        row["processes"] = row["processes"] + ["drydep.wesely"]
        row["drydep"] = {"scheme": "wesely", "wesely": wesely}
    rows.append(row)
dump(SPECIES / "cbmz_mosaic.json", {
    "schema": "gpuwm.chem.species.v1", "owner": "pnnl-cbmz-mosaic",
    "description": ("WRF-Chem's CBMZ_MOSAIC_4BIN and CBMZ_MOSAIC_4BIN_AQ packages (chem_opt 7 and 9): the CBM-Z gases "
                    "no other set carries, MOSAIC's 4-section aerosol (11 rows per section) and, for chem_opt 9, its "
                    "cloud-borne aerosol (9 rows per section), one row per species (registry.chem:3948, 3950, "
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
dump(ROOT / "woof/data/chem/sets" / f"{SET_AQ}.json", {
    "schema": "gpuwm.chem.set.v1", "name": SET_AQ,
    "description": ("WRF-Chem's CBMZ_MOSAIC_4BIN_AQ package, CBMZ_MOSAIC_4BIN's 97 species and MOSAIC's cloud-borne "
                    "aerosol, 133 species (registry.chem:3950, WRF v4.8.1): chem_opt 7's processes, with MOSAIC's "
                    "droplet activation and aerosol mixing (mixactivate), cloud chemistry (the CMU bulk aqueous "
                    "chemistry) and wet scavenging (for Lin and Morrison-aerosol microphysics). Runs only in the "
                    "Battelle/PNNL opt-in (optional/wrfchem_pnnl, WOOF_ENABLE_WRFCHEM_PNNL=1)."),
    "wrf_chem_opt": 9, "wrf_tracer_opt": None,
    "provenance": "registry.chem:3950 package cbmz_mosaic_4bin_aq chem_opt==9"})
if CHECK and changed:
    raise SystemExit(f"would change: {changed}")
print(f"{len(shared)} shared rows, {len(rows)} new rows; changed: {changed}")
