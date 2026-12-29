"""Translate one CMAQ gas mechanism (rate constants and EBI solver routines) into a kernel header.

    pixi run -e default python -I tools/chem_cmaq/transcribe_ebi.py CCTM_SRC MECH [--check]

CCTM_SRC is CMAQ's CCTM/src (branch MPAS_CMAQ; MIT, EPA) and MECH the mechanism folder (cracmm2).  Every
file read must match tools/chem_cmaq/SOURCES.<MECH>.sha256.  Written, whole:

* woof/cmaq/kernels/mech_<MECH>.cuh: CALC_RCONST and its rate functions, HRRATES, HRG1-HRG4 and
  HRPRODLOSS through tools/chem_f2cu (every operation rounded, unfused, in gfortran's association), the
  relative tolerances and the list of species the backward Euler step solves;
* woof/cmaq/data/<MECH>.json: species, molar masses, particle flags and photolysis and surface rates.

The solver loop and the driver around it are the same in every mechanism and hand-written
(woof/cmaq/kernels/ebi.cu).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "chem_f2cu"))
import f2cu  # noqa: E402

#: mechanism folder -> EBI solver folder
SOLVERS = {"cracmm2": "ebi_cracmm2"}
FUNCTIONS = ("power_t02", "arrhenuis_t03", "arrhenuis_t04", "falloff_t08", "falloff_t09", "falloff_t10",
             "falloff_t11", "halogen_falloff")
SOLVER_FILES = (("hrrates", "hrrates.F"), ("hrg1", "hrg1.F"), ("hrg2", "hrg2.F"), ("hrg3", "hrg3.F"),
                ("hrg4", "hrg4.F"), ("hrprodloss", "hrprodloss.F"))
#: the per-point state, in workspace order: (array, extent)
STATE = (("yc", "NS"), ("yc0", "NS"), ("ycp", "NS"), ("prod", "NS"), ("loss", "NS"), ("rki", "NR"),
         ("rxrat", "NR"))


def sources(src, mech):
    mechs, gas = src / "MECHS" / mech, src / "gas" / SOLVERS[mech]
    out = {"data": mechs / "RXNS_DATA_MODULE.F90", "func": mechs / "RXNS_FUNC_MODULE.F90",
           "hrdata": gas / "hrdata_mod.F", "hrinit": gas / "hrinit.F"}
    return out | {name: gas / f for name, f in SOLVER_FILES}


def read_pinned(src, mech):
    pins = {}
    for line in (Path(__file__).parent / f"SOURCES.{mech}.sha256").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, rel = line.split()
            pins[rel] = digest
    texts = {}
    for name, path in sources(src, mech).items():
        raw = path.read_bytes()
        rel = str(path.relative_to(src))
        if hashlib.sha256(raw).hexdigest() != pins[rel]:
            raise SystemExit(f"{rel}: not the pinned file")
        texts[name] = raw.decode("latin-1")
    return texts


def free_form(text):
    """Fixed-form source as free form, line for line: comment lines blanked, continued lines given an &."""
    out, last = [], None
    for line in text.splitlines():
        if line[:1] in "cC*#" and line[:1]:
            out.append("")
            continue
        code = f2cu.strip_comment(line)
        if not code.strip():
            out.append("")
            continue
        if len(code) > 5 and code[:5].strip() == "" and code[5] not in " 0":
            out[last] += " &"
            code = "      " + code[6:]
        out.append("      END SUBROUTINE" if code.strip().upper() == "END" else code)
        last = len(out) - 1
    return "\n".join(out)


def statements(text):
    return [s for _, _, s in f2cu.logical_lines(enumerate(text.splitlines(), 1))]


def parameter(text, name):
    m = re.search(r"PARAMETER\s*::\s*%s\s*=\s*(\S+)" % name, text)
    return m.group(1)


def names(text, array):
    """The strings of DATA ( ARRAY( IRXXN ), ... ) / ... /."""
    m = re.search(r"DATA \( %s\( IRXXN \), IRXXN = 1, \w+ \) / &(.*?)/" % array, text, re.S)
    return [s.strip() for s in re.findall(r"'([^']*)'", m.group(1))]


def mechanism(texts):
    data = texts["data"]
    members = re.findall(r'MEMBER\("(\S+)\s*",\s*\d+, "(\w\w)",\s*([\d.]+)D0, ([TF])\)', data)
    ns, nr = int(parameter(data, "NUMB_MECH_SPC")), int(parameter(data, "NRXNS"))
    if len(members) != ns:
        raise SystemExit(f"{len(members)} species read, {ns} declared")
    index = {n.lower(): int(i) for n, i in re.findall(
        r"INTEGER, PARAMETER :: (\w+)\s*=\s*(\d+)\s*$", texts["hrdata"], re.M)}
    if [index[m[0].lower()] for m in members] != list(range(1, ns + 1)):
        raise SystemExit("hrdata's species order is not the mechanism's")
    init = free_form(texts["hrinit"])
    rtol = {n.lower(): v for n, v in re.findall(r"RTOL\(\s*(\w+)\s*\)\s*=\s*(\S+)", init)}
    order = re.findall(r"EBISP\(\s*(\d+)\s*\)\s*=\s*(\w+)", init)
    count = int(re.search(r"N_EBISP\s*=\s*(\d+)", init).group(1))
    if [int(i) for i, _ in order] != list(range(1, count + 1)):
        raise SystemExit("EBISP is not listed in order")
    if int(parameter(data, "NSPECIAL")):
        raise SystemExit("special rate constants are not carried")
    return {"name": parameter(data, "MECHNAME").strip("'"),
            "species": [m[0] for m in members], "molar_mass": [float(m[2]) for m in members],
            "particle": [m[3] == "T" or m[1] == "AE" for m in members], "reactions": nr,
            "photolysis": names(data, "PHOTAB"), "surface": names(data, "HETERO"),
            }, [rtol[m[0].lower()] for m in members], [index[n.lower()] for _, n in order]


def translator(texts, mech):
    ns, nr, nj, nh = (len(mech["species"]), mech["reactions"], len(mech["photolysis"]), len(mech["surface"]))
    keep = [s for s in statements(texts["data"])
            if re.match(r"INTEGER\s*(, PARAMETER)?\s*::\s*(NW\w+|NRXW\w+|IJ_\w+|IK_\w+|NRXNS)\b", s)
            or re.match(r"DATA \( NRXW", s) or re.match(r"REAL\( 8 \),\s*PARAMETER :: ATM_", s)]
    keep += [s for s in statements(free_form(texts["hrdata"])) if re.match(r"INTEGER, PARAMETER ::", s)]
    keep += [f"REAL( 8 ) :: {a}( {ns if n == 'NS' else nr} )" for a, n in STATE]
    tr = f2cu.Translator(["\n".join(keep)], struct_name="CmaqPoint", implicit=False, prefix="cmaq_")
    tr.module_data_constants = True
    func = texts["func"]
    # One point per thread: CALC_RCONST's block dimension goes, line for line.
    func = re.sub(r"\(\s*NCELL\s*,\s*", "( ", func)
    func = re.sub(r"(BLK\w+|SEAWATER)\s*\(\s*NCELL\s*\)", r"\1", func)
    func = re.sub(r"DO NCELL = 1, NUMCELLS", "DO NCELL = 1, 1", func)
    func = re.sub(r"::\s*(BLKTEMP|BLKPRES|BLKH2O|SEAWATER)\s*\(\s*:\s*\)", r":: \1", func)
    for name, extent in (("RJBLK", nj), ("BLKHET", nh)):
        func = re.sub(r"%s\s*\(\s*:\s*,\s*:\s*\)" % name, f"{name}( {extent} )", func)
    # The generic names f2cu knows for the REAL(8) specific ones.
    func = re.sub(r"\bDLOG10\b", "LOG10", re.sub(r"\bDMIN1\b", "MIN", func))
    # RKI is the workspace's, as in the solver routines.
    func, n = re.subn(r"REAL\( 8 \),\s*INTENT\( OUT \) :: RKI \( :, : \)", "", func)
    func, k = re.subn(r"SEAWATER, RKI, NUMCELLS \)", "SEAWATER, NUMCELLS )", func)
    if (n, k) != (1, 1):
        raise SystemExit("CALC_RCONST's header is not the expected one")
    used = [f for f in FUNCTIONS if re.search(r"\b%s\(" % f, func.split("SUBROUTINE CALC_RCONST")[1], re.I)]
    tr.add_source(func, [*used, "calc_rconst"])
    for name, _ in SOLVER_FILES:
        tr.add_source(free_form(texts[name]), [name])
    return tr, [*used, "calc_rconst", *(n for n, _ in SOLVER_FILES)]


def on_workspace(line):
    """mod.<array>[(i)-1] as the workspace macro of the array; the module argument as the workspace's."""
    out, at = "", 0
    for m in re.finditer(r"\bmod\.(\w+)\[", line):
        depth, end = 1, m.end()
        while depth:
            depth += {"[": 1, "]": -1}.get(line[end], 0)
            end += 1
        inner = line[m.end():end - 1]
        if re.fullmatch(r"[\d+\-*() ]+", inner):
            inner = str(eval(inner))  # digits and operators only, by the match above
        out += line[at:m.start()] + f"{m.group(1).upper()}({inner})"
        at = end
    out += line[at:]
    out = out.replace("wcr_log10(", "cmaq_log10(")  # glibc's fdlibm words, ebi_support.cuh
    out = out.replace("CmaqPoint &mod", "CMAQ_WS").replace("(mod,", "(CMAQ_WS_PASS,").replace("(mod)", "(CMAQ_WS_PASS)")
    if re.search(r"\bmod\b", out):
        raise SystemExit(f"module state left in: {out}")
    return out


def unnested(line, longest=40):
    """A left-nested sum of many DADD as one addition per statement, same order: Metal's front end stops at 256
    levels of brackets."""
    m = re.fullmatch(r"(\s*)(\S.*?) = ((?:DADD\(){%d,}.*);(\s*//.*)?" % longest, line)
    if not m:
        return [line]
    indent, target, rest, note = m.groups()
    terms = []
    while rest.startswith("DADD("):
        depth, comma = 0, None
        for i, c in enumerate(rest):
            depth += {"(": 1, ")": -1}.get(c, 0)
            if c == "," and depth == 1:
                comma = i
        if depth or rest[-1] != ")":
            raise SystemExit(f"not one nested sum: {line[:80]}")
        terms.append(rest[comma + 1:-1].strip())
        rest = rest[5:comma]
    return [f"{indent}{{ double sum = {rest};", *(f"{indent}  sum = DADD(sum, {t});" for t in reversed(terms)),
            f"{indent}  {target} = sum; }}{note or ''}"]


def generate(texts):
    mech, rtol, order = mechanism(texts)
    tr, routines = translator(texts, mech)
    bodies = [tr.emit_routine(tr.routines[n]) for n in routines]
    ns, nr = len(mech["species"]), mech["reactions"]
    out = [f"// CMAQ gas mechanism {mech['name']}: rate constants and EBI solver routines (US EPA, MIT licence,",
           "// licenses/LICENSE-CMAQ-MIT.txt).  Written whole by tools/chem_cmaq/transcribe_ebi.py; do not edit.",
           f"#define CMAQ_NS {ns}", f"#define CMAQ_NR {nr}", f"#define CMAQ_NJ {len(mech['photolysis'])}",
           f"#define CMAQ_NH {len(mech['surface'])}", f"#define CMAQ_NE {len(order)}"]
    offset = []
    for a, n in STATE:
        out.append(f"#define {a.upper()}(i) CMAQ_AT({' + '.join(offset) or '0'}, i)")
        offset.append(f"CMAQ_{n}")
    out.append(f"#define CMAQ_STATE ({' + '.join(offset)})")
    out += _table("double", "CMAQ_RTOL", [f2cu.literal(f2cu.parse_literal(v, "double"), "double") for v in rtol])
    out += _table("int", "CMAQ_EBISP", [str(i - 1) for i in order])
    out += [*tr.constant_tables, *tr.module_tables.values()]
    out += [on_workspace(tr.prototype(tr.routines[n])) + ";" for n in routines]
    for b in bodies:
        out += [part for line in b for part in unnested(on_workspace(line))]
    return "\n".join(out) + "\n", json.dumps(mech, indent=1) + "\n"


def _table(kind, name, values):
    rows = [", ".join(values[i:i + 12]) for i in range(0, len(values), 12)]
    return [f"__constant__ {kind} {name}[{len(values)}] = {{", *(f"    {r}," for r in rows), "};"]


def outputs(folder):
    return (ROOT / f"woof/cmaq/kernels/mech_{folder}.cuh", ROOT / f"woof/cmaq/data/{folder}.json")


def main(argv):
    src, folder = Path(argv[1]), argv[2]
    if "--pin" in argv:
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(src)}"
                 for p in sources(src, folder).values()]
        (Path(__file__).parent / f"SOURCES.{folder}.sha256").write_text(
            "# CMAQ CCTM/src, branch MPAS_CMAQ, commit b5d2dcce2343\n" + "\n".join(lines) + "\n")
        return
    for path, text in zip(outputs(folder), generate(read_pinned(src, folder))):
        if "--check" in argv:
            if not path.is_file() or path.read_text() != text:
                raise SystemExit(f"{path.name} is stale")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)


if __name__ == "__main__":
    main(sys.argv)
