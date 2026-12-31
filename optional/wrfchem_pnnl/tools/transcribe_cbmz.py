# WOOF-OPTIN: wrfchem_pnnl
"""Translate WRF-Chem's CBM-Z gas phase into cbmz.cu with tools/chem_f2cu.

    pixi run -e default python optional/wrfchem_pnnl/tools/transcribe_cbmz.py WRF_SRC [--check]

WRF_SRC is a WRF v4.8.1 tree (pins: oracle/cbmz/SOURCES.sha256).  Translated:

* chem/module_cbmz.F: ``cbmz_driver`` (one grid box at a time: the regime selection, rate constants, the rodas
  integration of the CBM-Z mechanism and the chem <-> box mapping) and its call tree;
* chem/module_cbmz_rodas_prep.F and module_cbmz_rodas3_solver.F: the RODAS3 Rosenbrock solver and its
  per-regime set-ups (``cbmz_v02r0N_*``);
* chem/module_cbmz_addemiss.F: ``cbmz_addemiss_anthro`` (the anthropogenic gas emissions);
* chem/module_cbmz_initmixrats.F: ``cbmz_init_wrf_mixrats`` (the HCl start profile).

Restatements, all checked by the oracle's words:

* the files' preprocessor lines are applied as WRF's build applies them (module_cbmz_initmixrats.F defines
  ``CASENAME 4``; the ``CHEM_DBG_*`` debug blocks are not built), keeping line numbers;
* ``config_flags%name`` -> a module variable ``cfg_name``, the ``grid_config_rec_type`` declarations -> an unused
  INTEGER, and the Registry's species indices (``p_*``) and counts module variables the kernel sets
  (transcribe_mosaic_driver.py's rules);
* ``rodas3_ff_x2``'s four procedure arguments (the regime's KPP ``dydt``, ``jacob``, ``decomp`` and ``solve``)
  -> one copy of the solver per regime calling them by name (the Metal Shading Language has no function
  pointers), and each regime's CALL -> its copy;
* ``cbmz_driver``'s and ``gasodesolver_rodas``' SAVEd counters (only printed) -> module variables, and an empty
  SELECT CASE in ``cbmz_addemiss_anthro`` -> nothing;
* refused if reached (a fatal is recorded): the LSODES solver, which ``cbmz_driver`` falls back to only when RODAS
  fails or ``igas_solver`` = 2, and ``bdy_chem_value`` (the PNNL gas profile, built only without ``CASENAME 4``);
* omitted: CALLs that only print or check (``print_gasode_stats``, ``peg_message``, ``peg_debugmsg``,
  ``addemiss_masscheck``, disabled by its own parameter).
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("woof_transcribe_mosaic_driver", HERE / "tools" /
                                               "transcribe_mosaic_driver.py")
td = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = td
_spec.loader.exec_module(td)
f2cu = td.f2cu

KERNEL = HERE / "woof_wrfchem_pnnl" / "cbmz.cu"
ORACLE = HERE / "oracle" / "cbmz"
PINS = ORACLE / "SOURCES.sha256"
RUNTIME_LIST = ORACLE / "runtime_names.txt"
RUNTIME_INC = ORACLE / "runtime_values.inc"
DATA = ("chem/module_data_radm2.F", "chem/module_data_sorgam.F", "chem/module_data_cbmz.F")
CBMZ = "chem/module_cbmz.F"
SOURCES = {
    "chem/module_cbmz_rodas3_solver.F": None,
    "chem/module_cbmz_rodas_prep.F": None,
    CBMZ: None,
    "chem/module_cbmz_addemiss.F": ["cbmz_addemiss_anthro"],
    "chem/module_cbmz_initmixrats.F": ["cbmz_init_wrf_mixrats"],
}
ROOTS = ["cbmz_driver", "cbmz_addemiss_anthro", "cbmz_init_wrf_mixrats"]
IGNORED = {"print_gasode_stats", "peg_message", "peg_debugmsg", "addemiss_masscheck", "wrf_debug",
           "wrf_message"}
FATAL = {"gasodesolver_lsodes", "lsodes_solver", "xsetf", "set_lsodes_common_vars", "bdy_chem_value",
         "peg_error_fatal"}
COUNTS = ("num_chem", "num_moist", "num_emis_ant")
WS_THRESHOLD = 2048
NUM_CHEM_MAX = 256


def cpp(text):
    """WRF's preprocessor on these files (``#define NAME [value]``, ``#if``/``#ifdef``/``#else``/``#endif`` with
    ``defined(X)``, ``&&``, ``||``, ``!``, ``==``, ``!=``; an undefined name is 0), keeping line numbers."""
    out, stack, defs = [], [], {}

    def value(expr):
        e = re.sub(r"defined\s*\(\s*(\w+)\s*\)", lambda m: "1" if m.group(1) in defs else "0", expr)
        e = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(defs.get(m.group(0), 0) or 0), e)
        e = e.replace("&&", " and ").replace("||", " or ").replace("!=", " ne ").replace("!", " not ")
        e = e.replace(" ne ", " != ")
        return bool(eval(e, {"__builtins__": {}}))           # noqa: S307 - integers and operators only

    for line in text.splitlines():
        st = line.strip()
        if st.startswith("#"):
            m = re.match(r"#\s*(\w+)\s*(.*)$", st)
            word, rest = m.group(1), m.group(2)
            if word == "define":
                p = rest.split(None, 1)
                if all(stack):
                    defs[p[0]] = int(p[1]) if len(p) > 1 and p[1].strip().lstrip("-").isdigit() else 1
            elif word == "ifdef":
                stack.append(rest.strip() in defs)
            elif word == "ifndef":
                stack.append(rest.strip() not in defs)
            elif word == "if":
                stack.append(value(rest))
            elif word == "else":
                stack[-1] = not stack[-1]
            elif word == "endif":
                stack.pop()
            else:
                raise SystemExit(f"preprocessor line not handled: {line!r}")
            out.append("")
            continue
        out.append(line if all(stack) else "")
    return "\n".join(out) + "\n"


#: file -> {line: (the line as WRF v4.8.1 has it, its restatement)}
PATCHES = {
    # cbmz_driver's and gasodesolver_rodas' SAVEd counters (printed only; nrodas_failures > 100 only stops the
    # failure dump) -> module variables (SAVED_COUNTERS), zero at the start of every kernel call
    CBMZ: {
        181: ("\tinteger, dimension(2,6), save :: inforodas=0", "!"),
        182: ("\tinteger, dimension(6), save :: iodestatus_count=0, ioderegime_count=0", "!"),
        591: ("\tinteger, save         :: nrodas_failures = 0", "!"),
    },
    # an empty SELECT CASE (no CASE in it)
    "chem/module_cbmz_addemiss.F": {
        164: ("         chem_select_2 : SELECT CASE( config_flags%chem_opt )", "!"),
        166: ("         END SELECT  chem_select_2", "!"),
    },
}
SAVED_COUNTERS = ("      integer, save :: inforodas(2,6) = 0, iodestatus_count(6) = 0, ioderegime_count(6) = 0\n"
                  "      integer, save :: nrodas_failures = 0\n")
SOLVER = "chem/module_cbmz_rodas3_solver.F"
PREP = "chem/module_cbmz_rodas_prep.F"
REGIMES = ("r01", "r02", "r03", "r04", "r05", "r06")
_PROCS = ("dydt", "jacob", "decomp", "solve")


def _solver_copy(text, regime):
    """rodas3_ff_x2 for one regime: its four procedure arguments (KPP's dydt, jacob, decomp, solve routines of that
    regime) called by name, as the Metal Shading Language has no function pointers."""
    lines = text.splitlines()
    for n, (was, now) in {
        16: ("      subroutine rodas3_ff_x2( n, t, tnext, hmin, hmax, hstart,   &",
             f"      subroutine rodas3_ff_x2_{regime}( n, t, tnext, hmin, hmax, hstart,   &"),
        20: ("            info, iok, lunerr,   &", "            info, iok, lunerr )"),
        21: ("            dydtsubr, yjacsubr, decompsubr, solvesubr )", "!"),
        107: ("      external   dydtsubr, yjacsubr, decompsubr, solvesubr", "      logical woof_g200"),
        # the step loop: 10 ... go to 10 -> DO WHILE; goto 200 (give up) -> a flag and EXIT past the success
        # settings; the forward goto 135s are tools/chem_f2cu's
        181: (" 10    continue", "      woof_g200 = .false.; do while (.true.)"),
        199: ("            go to 10", "             cycle"),
        204: ("            goto 200", "             woof_g200 = .true.; exit"),
        345: ("\t\tgoto 200", "\t\twoof_g200 = .true.; exit"),
        351: ("\t\tgoto 10", "\t\tcycle"),
        376: ("      if ( t .lt. tnext ) go to 10", "      if ( t .lt. tnext ) cycle; exit; end do"),
        378: ("      iok = 1", "      if (.not. woof_g200) then; iok = 1"),
        379: ("      if (nnocnvg .gt. 0) iok = 2", "      if (nnocnvg .gt. 0) iok = 2; end if"),
        383: ("200   info(2) = nfcn", "      info(2) = nfcn"),
    }.items():
        if lines[n - 1] != was:
            raise SystemExit(f"{SOLVER}:{n} is {lines[n - 1]!r}, expected {was!r}")
        lines[n - 1] = now
    text = "\n".join(lines) + "\n"
    for proc, name in zip(("dydtsubr", "yjacsubr", "decompsubr", "solvesubr"), _PROCS):
        text = re.sub(rf"\bcall\s+{proc}\b", f"call cbmz_v02{regime}_{name}", text)
    text = re.sub(r"(?im)^(\s*end\s+subroutine)\s+rodas3_ff_x2\b", rf"\1 rodas3_ff_x2_{regime}", text)
    return text


def _prep_calls(text):
    """The prep routines' CALL rodas3_ff_x2(..., cbmz_v02rNN_dydt, ..._jacob, ..._decomp, ..._solve) -> CALL
    rodas3_ff_x2_rNN(...)."""
    lines = text.splitlines()
    for k, line in enumerate(lines):
        if re.match(r"^\s*call rodas3_ff_x2\(\s*&\s*$", line):
            regime = None
            for j in range(k + 1, k + 12):
                m = re.match(r"^\s*cbmz_v02(r0\d)_dydt,\s*&\s*$", lines[j])
                if m:
                    regime = m.group(1)
                    if not lines[j - 1].rstrip().endswith("iok, lunerr,   &"):
                        raise SystemExit(f"{PREP}:{j}: unexpected rodas3_ff_x2 argument list")
                    lines[j - 1] = lines[j - 1].replace("iok, lunerr,   &", "iok, lunerr )")
                    for d in range(4):
                        lines[j + d] = "!"
                    break
            if regime is None:
                raise SystemExit(f"{PREP}:{k + 1}: rodas3_ff_x2 call without a regime")
            lines[k] = line.replace("rodas3_ff_x2(", f"rodas3_ff_x2_{regime}(")
    return "\n".join(lines) + "\n"


def _source(src, rel):
    text = (src / rel).read_text()
    lines = text.splitlines()
    for n, (was, now) in PATCHES.get(rel, {}).items():
        if lines[n - 1] != was:
            raise SystemExit(f"{rel}:{n} is {lines[n - 1]!r}, expected {was!r}")
        lines[n - 1] = now
    text = "\n".join(lines) + "\n"
    if rel == PREP:
        text = _prep_calls(text)
    text = re.sub(r"(?im)^(\s*)type\s*\(\s*grid_config_rec_type\s*\)[^:\n]*::\s*config_flags\s*$",
                  r"\1integer :: config_flags", text)
    text = re.sub(r"config_flags%(\w+)", r"cfg_\1", text, flags=re.I)
    return cpp(text)


def _routines(text):
    return list(f2cu.find_routines(text))


def runtime_names(src):
    species = td._species(src)
    names = set()
    for rel in SOURCES:
        body = re.sub(r"!.*", "", _source(src, rel))
        names |= {m.lower() for m in re.findall(r"\bp_\w+", body)} & species
        names |= {m.lower() for m in re.findall(r"\bcfg_\w+", body)}
    return sorted(names) + list(COUNTS)


def _translator(src):
    texts = {rel: _source(src, rel) for rel in SOURCES}
    data = [(src / rel).read_text() for rel in DATA]
    state = "".join(f"      integer, parameter :: {n} = {v}\n"
                    for n, v in sorted(td._packages(src, texts.values()).items()))
    state += "      integer, parameter :: param_first_scalar = 2\n"
    state += "".join(f"      integer, save :: {n}\n" for n in runtime_names(src))
    state += SAVED_COUNTERS
    heads = [td.tc._head(t) for rel, t in texts.items() if rel != SOLVER]
    tr = f2cu.Translator(data + [state] + heads, struct_name="CbmzModule", implicit=True, prefix="cz_")
    tr.zero_locals = True
    tr.workspace = {"threshold": WS_THRESHOLD}
    tr.ignored_calls |= IGNORED
    tr.unreachable_calls |= FATAL
    for rel, text in texts.items():
        if rel == SOLVER:
            for regime in REGIMES:
                tr.add_source(_solver_copy(text, regime), [f"rodas3_ff_x2_{regime}"])
            continue
        names = SOURCES[rel] or [n for n in _routines(text) if n not in FATAL | IGNORED]
        for n in names:
            tr.dummy_bounds[(n, "num_chem")] = NUM_CHEM_MAX
        tr.add_source(text, names)
    return tr


def _needed(tr):
    """The roots' call tree, in a stable order."""
    seen, stack = [], list(ROOTS)
    while stack:
        n = stack.pop(0)
        if n in seen or n not in tr.routines:
            continue
        seen.append(n)
        body = " ".join(s for _n, _l, s in tr.routines[n].body).lower()
        for m in sorted(set(re.findall(r"\b(\w+)\s*\(", body)) | set(re.findall(r"\bcall\s+(\w+)", body))):
            if m in tr.routines and m not in seen:
                stack.append(m)
    return seen


HEADER = ["// BEGIN GENERATED by optional/wrfchem_pnnl/tools/transcribe_cbmz.py from",
          "// chem/module_cbmz.F, module_cbmz_rodas_prep.F, module_cbmz_rodas3_solver.F, module_cbmz_addemiss.F,",
          "// module_cbmz_initmixrats.F and their data modules (WRF v4.8.1).  Do not edit by hand."]


def generate(src: Path) -> str:
    tr = _translator(src)
    names = _needed(tr)
    bodies = [tr.emit_routine(tr.routines[n]) for n in names]
    runtime = runtime_names(src)
    out = list(HEADER)
    struct = tr.module_struct(extra=runtime)
    struct[-1:-1] = ["    double *ws_d, *ws_d_end;  // workspace stack (binary64 arrays)",
                     "    int *ws_i, *ws_i_end;     // workspace stack (integer arrays)",
                     "    float *ws_f, *ws_f_end;   // workspace stack (binary32 arrays)"]
    out += struct
    out += f2cu.HELPERS.strip().splitlines()
    out += tr.constant_tables
    out += [tr.prototype(tr.routines[n]) + ";" for n in names]
    for b in bodies:
        out += b
    module = f2cu.Routine("m", [], scope=tr.module)
    out.append("__device__ void cz_data_init(CbmzModule &mod) {")
    for name in sorted(tr.module_vars_used | set(runtime)):
        v = tr.module.vars[name]
        if v.data is None or v.param is not None:
            continue
        if v.dims is None:
            out.append(f"    mod.{name} = {f2cu.literal(v.data[0], v.kind)};")
        else:
            size = tr._size(v, module)
            data = v.data * size if len(v.data) == 1 else v.data      # an array = scalar initial value
            if len(data) != size:
                raise SystemExit(f"{name}: DATA covers {len(v.data)} of {size} elements")
            out += [f"    mod.{name}[{k}] = {f2cu.literal(x, v.kind)};" for k, x in enumerate(data)]
    out.append("}")
    out.append("__device__ void cz_set_runtime(CbmzModule &mod, const int *v) {")
    out += [f"    mod.{n} = v[{k}];" for k, n in enumerate(runtime)]
    out += ["}", f"#define CZ_RUNTIME_N {len(runtime)}", "// END GENERATED"]
    return "\n".join(out) + "\n"


def runtime_include(src) -> str:
    out = ["! Generated by optional/wrfchem_pnnl/tools/transcribe_cbmz.py: the Registry indices and counts and the",
           "! namelist keys, in runtime_names.txt's order.  Do not edit by hand."]
    for n in runtime_names(src):
        value = f"config_flags%{n[4:]}" if n.startswith("cfg_") else n
        out.append(f"      call put_i([{value}], 1)")
    return "\n".join(out) + "\n"


def check_pins(src):
    for line in PINS.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            digest, rel = line.split()
            if hashlib.sha256((src / rel).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{rel}: not the pinned file")


def main(argv):
    src = Path(argv[1])
    check_pins(src)
    block = generate(src)
    text = KERNEL.read_text()
    start = text.index("// BEGIN GENERATED")
    end = text.index("// END GENERATED") + len("// END GENERATED\n")
    new = text[:start] + block + text[end:]
    names = "\n".join(runtime_names(src)) + "\n"
    if "--check" in argv:
        if new != text:
            raise SystemExit("cbmz.cu's generated block is stale")
        if RUNTIME_LIST.read_text() != names or RUNTIME_INC.read_text() != runtime_include(src):
            raise SystemExit("oracle/cbmz runtime lists are stale")
        return
    KERNEL.write_text(new)
    RUNTIME_LIST.write_text(names)
    RUNTIME_INC.write_text(runtime_include(src))


if __name__ == "__main__":
    main(sys.argv)
