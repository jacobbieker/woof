# WOOF-OPTIN: wrfchem_pnnl
"""Translate MOSAIC v1's WRF driver layer into mosaic_driver.cu with tools/chem_f2cu.

    pixi run -e default python optional/wrfchem_pnnl/tools/transcribe_mosaic_driver.py WRF_SRC [--check]

WRF_SRC is a WRF v4.8.1 tree (pins: oracle/mosaic_driver/SOURCES.sha256).  On top of the column step
(transcribe_mosaic_column.py) this translates:

* chem/module_mosaic_driver.F: ``init_data_mosaic_asect`` and ``init_data_mosaic_ptr`` (MOSAIC's set-up from the
  namelist and the Registry's species indices), ``mapaer_tofrom_host`` (chem and moist <-> rsub) and
  ``mosaic_aerchem_driver`` (the whole aerosol step of a tile);
* chem/module_mosaic_csuesat.F: ``esat_gchm`` and ``init_csuesat`` (the saturation vapour pressure table);
* chem/module_mosaic_drydep.F: ``mosaic_drydep_driver``, ``mosaic_drydep_1clm``, ``aerosol_depvel_2``;
* chem/module_mosaic_addemiss.F: ``mosaic_addemiss`` with the sea-salt emission routines.

Restatements, all checked by the oracle's words:

* the files' preprocessor lines are applied as WRF's build applies them (``cw_species_are_in_registry`` is
  defined by module_mosaic_driver.F itself; ``aboxtest_box_testing_active`` is not), keeping line numbers;
* ``config_flags%name`` -> a module variable ``cfg_name`` (the kernel sets the namelist keys the files read), and
  the ``grid_config_rec_type`` declarations -> an unused INTEGER;
* the Registry's species indices (``p_*``, the names in its packages' species lists) and counts (``num_chem``, ``num_moist``, ``num_emis_ant``, ...) are
  module variables the kernel sets; its package names are their Registry values;
* ``aerosol_depvel_2``'s COMMON block (only that routine uses it) -> locals;
* ``mosaic_aerchem_driver``'s ``aercoag_onoff = 1`` / ``aernewnuc_onoff = 1`` declarations (implicitly SAVEd) ->
  plain locals: the routine sets both before any use, on every call;
* ``mosaic_aerchem_driver``'s pH sections ``ph_aer01(it,kms:kme,jt)`` -> their first element (sequence
  association): contiguous because the kernel runs one column (``ims = ime``, ``jms = jme``);
* ``mosaic_addemiss``' OPTIONAL ``emis_dust`` -> a plain argument (read only by the dust schemes);
* refused if reached (a fatal is recorded): the MOSAIC2 driver and set-up (``mosaic_aerchem_optaa``'s ones digit
  2), and the dust schemes inside MOSAIC (``dust_opt`` 2, DUSTRAN, and 13, GOCART into MOSAIC);
* omitted: CALLs that only print or check (``print_mosaic_stats``, ``aerchem_debug_dump``, ``test_move_sections``,
  ``addemiss_masscheck``, disabled by its own parameter), ``aboxtest_get_extra_args`` (box-test builds only) and
  ``initwet`` (the impaction-scavenging tables, read only by the wet scavenging).
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("woof_transcribe_mosaic_column", HERE / "tools" /
                                               "transcribe_mosaic_column.py")
tc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tc
_spec.loader.exec_module(tc)
tm = tc.tm
f2cu = tm.f2cu

KERNEL = HERE / "woof_wrfchem_pnnl" / "mosaic_driver.cu"
ORACLE = HERE / "oracle" / "mosaic_driver"
PINS = ORACLE / "SOURCES.sha256"
RUNTIME_LIST = ORACLE / "runtime_names.txt"
RUNTIME_INC = ORACLE / "runtime_values.inc"
DRIVER = "chem/module_mosaic_driver.F"
DRYDEP = "chem/module_mosaic_drydep.F"
ADDEMISS = "chem/module_mosaic_addemiss.F"
CSUESAT = "chem/module_mosaic_csuesat.F"
REGISTRY = "Registry/registry.chem"
ROUTINES = {
    CSUESAT: ["esat_gchm", "init_csuesat"],
    DRIVER: ["mosaic_aerchem_driver", "mapaer_tofrom_host", "init_data_mosaic_asect", "init_data_mosaic_ptr"],
    DRYDEP: ["mosaic_drydep_driver", "mosaic_drydep_1clm", "aerosol_depvel_2"],
    ADDEMISS: ["mosaic_addemiss", "mosaic_seasalt_emiss", "seasalt_emitfactors_1bin", "seasalt_emit_feuntes_1bin"],
}
IGNORED = {"print_mosaic_stats", "aerchem_debug_dump", "test_move_sections", "addemiss_masscheck",
           "aboxtest_get_extra_args", "initwet", "wrf_debug"}
FATAL = {"mosaic2_aerchem_driver", "init_data_mosaic2_asect", "mosaic_dust_emiss", "mosaic_dust_gocartemis"}
#: the counts the Registry generates, which the kernel sets
COUNTS = ("num_chem", "num_moist", "num_emis_ant", "num_ebu", "num_emis_dust", "num_soil_layers")
#: automatic arrays over num_chem (chem_sum in mosaic_addemiss) take this extent
NUM_CHEM_MAX = 256
#: local arrays over this many elements (mosaic_aerchem_driver's rsub0, ...) live in the per-thread workspace
WS_THRESHOLD = 2048

#: file -> {line: (the line as WRF v4.8.1 has it, its restatement)}
PATCHES = {
    DRIVER: {
        258: ("\tinteger :: aercoag_onoff = 1", "\tinteger :: aercoag_onoff"),
        259: ("\tinteger :: aernewnuc_onoff = 1", "\tinteger :: aernewnuc_onoff"),
        459: ("                           ph_aer01(it,kms:kme,jt), ph_aer02(it,kms:kme,jt), &",
              "                           ph_aer01(it,kms,jt), ph_aer02(it,kms,jt), &"),
        460: ("                           ph_aer03(it,kms:kme,jt), ph_aer04(it,kms:kme,jt), &",
              "                           ph_aer03(it,kms,jt), ph_aer04(it,kms,jt), &"),
    },
    DRYDEP: {
        452: ("\tcommon / aerosol_depvel_cmn01 /   &", "!"),
        453: ("      \t\taerodiffus_0, schmidt_0, stokes_0, facdepresist_d0,   &", "!"),
        454: ("      \t\taerodiffus_3, schmidt_3, stokes_3, facdepresist_d3", "!"),
    },
}


def cpp(text, defined=()):
    """WRF's preprocessor on these files: ``#define X``, ``#if defined ( X )`` and ``#endif`` (lines kept)."""
    out, stack, defs = [], [], set(defined)
    for line in text.splitlines():
        st = line.strip()
        m = re.match(r"#\s*if\s+defined\s*\(\s*(\w+)\s*\)", st)
        if m:
            stack.append(m.group(1) in defs)
            out.append("")
            continue
        m = re.match(r"#\s*if\s+\(\s*(defined\s*\(\s*\w+\s*\)(?:\s*&&\s*defined\s*\(\s*\w+\s*\))*)\s*\)\s*$", st)
        if m:
            stack.append(all(n in defs for n in re.findall(r"defined\s*\(\s*(\w+)", m.group(1))))
            out.append("")
            continue
        m = re.match(r"#\s*if\s+([01])\s*$", st)
        if m:
            stack.append(m.group(1) == "1")
            out.append("")
            continue
        if st.startswith("#endif"):
            stack.pop()
            out.append("")
            continue
        m = re.match(r"#\s*define\s+(\w+)", st)
        if m:
            defs.add(m.group(1))
            out.append("")
            continue
        if st.startswith("#"):
            raise SystemExit(f"preprocessor line not handled: {line!r}")
        out.append(line if all(stack) else "")
    return "\n".join(out) + "\n"


def _source(src, rel):
    text = (src / rel).read_text()
    lines = text.splitlines()
    for n, (was, now) in PATCHES.get(rel, {}).items():
        if lines[n - 1] != was:
            raise SystemExit(f"{rel}:{n} is {lines[n - 1]!r}, expected {was!r}")
        lines[n - 1] = now
    text = "\n".join(lines) + "\n"
    text = re.sub(r"(?im)^(\s*)type\s*\(\s*grid_config_rec_type\s*\)[^:\n]*::\s*config_flags\s*$",
                  r"\1integer :: config_flags", text)
    text = re.sub(r"config_flags%(\w+)", r"cfg_\1", text, flags=re.I)
    text = re.sub(r"(?i)(dimension\(\s*ims:ime,\s*1,\s*jms:jme,\s*num_emis_dust\s*\)),\s*optional,", r"\1,", text)
    return cpp(text)


def runtime_names(src):
    """The module variables the kernel sets before MOSAIC's set-up: the Registry's species indices and counts
    and the namelist keys, in this (sorted) order."""
    texts = [_source(src, rel) for rel in ROUTINES]
    species = _species(src)
    names = set()
    for t in texts:
        body = re.sub(r"!.*", "", t)
        names |= {m.lower() for m in re.findall(r"\bp_\w+", body)} & species
        names |= {m.lower() for m in re.findall(r"\bcfg_\w+", body)}
    return sorted(names) + list(COUNTS)


def _species(src):
    """``p_<name>`` for every Registry state variable and package species (other p_ words are variables)."""
    out = set()
    for rel in (REGISTRY, "Registry/Registry.EM_COMMON"):
        for line in (src / rel).read_text(errors="replace").splitlines():
            p = line.split()
            if len(p) >= 5 and p[0] == "state":
                out.add(f"p_{p[2].lower()}")
            if len(p) >= 5 and p[0] == "package":
                for part in p[4].split(";"):
                    if ":" in part:
                        out |= {f"p_{n.lower()}" for n in part.split(":", 1)[1].split(",")}
    return out


def _packages(src, texts):
    used = set()
    for t in texts:
        used |= {w.lower() for w in re.findall(r"\b\w+\b", re.sub(r"!.*", "", t))}
    values = {}
    for line in (src / REGISTRY).read_text(errors="replace").splitlines():
        p = line.split()
        if len(p) >= 3 and p[0] == "package" and "==" in p[2]:
            values.setdefault(p[1].lower(), int(p[2].split("==")[1]))
    return {n: v for n, v in values.items() if n in used}


def _kw(src):
    kw = tc._kw(src)
    texts = {rel: _source(src, rel) for rel in ROUTINES}
    state = "".join(f"      integer, parameter :: {n} = {v}\n"
                    for n, v in sorted(_packages(src, texts.values()).items()))
    state += "".join(f"      integer, save :: {n}\n" for n in runtime_names(src))
    kw["modules"] = kw["modules"] + [state] + [tc._head(texts[rel]) for rel in (CSUESAT, DRYDEP, ADDEMISS)]
    kw["extra"] = kw["extra"] + [(texts[rel], routines) for rel, routines in ROUTINES.items()]
    kw["ignored"] = set(kw["ignored"]) | IGNORED
    kw["fatal"] = FATAL
    kw["bounds"] = {"num_chem": NUM_CHEM_MAX}
    kw["workspace"] = {"threshold": WS_THRESHOLD}
    return kw


HEADER = ["// BEGIN GENERATED by optional/wrfchem_pnnl/tools/transcribe_mosaic_driver.py from",
          "// chem/module_mosaic_driver.F, module_mosaic_csuesat.F, module_mosaic_drydep.F, module_mosaic_addemiss.F,",
          "// the column step's files and the MOSAIC data modules (WRF v4.8.1).  Do not edit by hand."]


def generate(src: Path) -> str:
    block = tm.generate(src, header=HEADER, box_fields=tc.COLUMN_FIELDS, struct_extra=runtime_names(src),
                        **_kw(src))
    # the workspace stacks (the kernel hands each thread its slices)
    at = block.index("struct MosaicModule {")
    end = block.index("};", at)
    block = block[:end] + ("    double *ws_d, *ws_d_end;  // workspace stack (binary64 arrays)\n"
                           "    int *ws_i, *ws_i_end;     // workspace stack (integer arrays)\n"
                           "    float *ws_f, *ws_f_end;   // workspace stack (binary32 arrays)\n") + block[end:]
    names = runtime_names(src)
    # the runtime names, from the caller's int array in runtime_names.txt's order
    setter = ["__device__ void mo_set_runtime(MosaicModule &mod, const int *v) {"]
    setter += [f"    mod.{n} = v[{k}];" for k, n in enumerate(names)]
    setter += ["}", f"#define MO_RUNTIME_N {len(names)}"]
    return block.replace("// END GENERATED\n", "\n".join(setter) + "\n// END GENERATED\n")


def runtime_include(src) -> str:
    """oracle/mosaic_driver/runtime_values.inc: the oracle writes the runtime names' values in the kernel's order."""
    out = ["! Generated by optional/wrfchem_pnnl/tools/transcribe_mosaic_driver.py: the Registry indices and counts and",
           "! the namelist keys, in runtime_names.txt's order.  Do not edit by hand."]
    for n in runtime_names(src):
        value = f"config_flags%{n[4:]}" if n.startswith("cfg_") else \
            ("config_flags%num_soil_layers" if n == "num_soil_layers" else n)
        out.append(f"      call put_i([{value}], 1)")
    return "\n".join(out) + "\n"


def check_pins(src):
    tm.check_pins(src)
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
            raise SystemExit("mosaic_driver.cu's generated block is stale")
        if RUNTIME_LIST.read_text() != names:
            raise SystemExit("oracle/mosaic_driver/runtime_names.txt is stale")
        if RUNTIME_INC.read_text() != runtime_include(src):
            raise SystemExit("oracle/mosaic_driver/runtime_values.inc is stale")
        return
    KERNEL.write_text(new)
    RUNTIME_LIST.write_text(names)
    RUNTIME_INC.write_text(runtime_include(src))


if __name__ == "__main__":
    main(sys.argv)
