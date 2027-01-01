"""Translate ecRad 1.8.0's RRTMG-IFS gas optics (ifsrrtm) into ecrad_rrtm.cu with tools/chem_f2cu.

    pixi run -e default python tools/ecrad_rrtm/transcribe_rrtm.py ECRAD_SRC [--check]

ECRAD_SRC is an ecRad 1.8.0 tree (github.com/ecmwf-ifs/ecrad, commit 16cdc967); every file read must match
the pin in woof.core.ecrad_data.FILES.  The block between ``// BEGIN GENERATED`` and ``// END GENERATED``
in woof/core/kernels/ecrad_rrtm.cu is rewritten (``--check`` only compares), and the module layout the
generated bind function reads is written to woof/core/ecrad_rrtm_layout.json.

Translated, whole and unchanged: RRTM_PREPARE_GASES, RRTM_SETCOEF_140GP, RRTM_GAS_OPTICAL_DEPTH with
RRTM_TAUMOL1..16 (longwave), SRTM_SETCOEF and SRTM_GAS_OPTICAL_DEPTH with SRTM_TAUMOL16..29 (shortwave).
Before translation only DR_HOOK instrumentation, ASSOCIATE lines (unused aliases), the RS6K @PROCESS
block and #include'd interface blocks are dropped.  Each band's table module (YOERRTAn, YOESRTAn) has its
names suffixed (ABSA -> ABSA_L3, ABSA_S16) so one module struct holds every band.

Module state.  Every module array and scalar the routines read is a field of EcrRrtm: arrays as pointers
into one table buffer (doubles) and one integer buffer, bound in the layout order; the tables come from
woof.core.ecrad_tables (built from the same sources and pinned word for word against ecRad's setup).
Automatic local arrays live in a per-column workspace stack (ws_d / ws_i).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "chem_f2cu"))
sys.path.insert(0, str(ROOT))
import f2cu  # noqa: E402

KERNEL = ROOT / "woof/core/kernels/ecrad_rrtm.cu"
LAYOUT = ROOT / "woof/core/ecrad_rrtm_layout.json"
LW_BANDS = range(1, 17)
SW_BANDS = range(16, 30)
ROUTINES = (["rrtm_prepare_gases", "rrtm_setcoef_140gp"] + [f"rrtm_taumol{b}" for b in LW_BANDS]
            + ["rrtm_gas_optical_depth", "srtm_setcoef"] + [f"srtm_taumol{b}" for b in SW_BANDS]
            + ["srtm_gas_optical_depth"])
SHARED_MODULES = ["ifsaux/yomcst_ecrad", "ifsaux/yomdyncore"]
#: the longwave and shortwave modules declare many of the same names (JPGPT, NG16, JPG, NSPA, PREFLOG, ...):
#: every name of these is suffixed, in the module and in every routine that uses it
RENAMED = {"parrrtm": "_LP", "yoerrtm": "_LM", "yoerrtwn": "_LWN", "yoerrtrf": "_LRF",
           "parsrtm": "_SP", "yoesrtm": "_SM", "yoesrtwn": "_SWN"}
WS_THRESHOLD = 8


def _band_module(name: str):
    m = re.fullmatch(r"yoe([rs])rta(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else None


def suffix(kind: str, band: int) -> str:
    return f"_{'L' if kind == 'r' else 'S'}{band}"


def preprocess(text: str) -> str:
    out, skip = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#ifdef RS6K"):
            skip = True
            continue
        if skip:
            skip = not s.startswith("#endif")
            continue
        if s.startswith("#") or "HOOK" in line.upper() or re.match(r"(END\s*)?ASSOCIATE\b", s, re.I):
            out.append("")   # keep line numbers
            continue
        out.append(line)
    return "\n".join(out)


def declared_names(module_text: str):
    """(variables, parameters) a module declares."""
    names, params = [], []
    for stmt in f2cu.logical_lines(enumerate(module_text.splitlines(), 1)):
        s = stmt[2]
        m = re.match(r"^\s*(REAL|INTEGER)\b(.*?)::\s*(.*)$", s, re.I)
        if not m:
            continue
        target = params if "PARAMETER" in m.group(2).upper() else names
        for item in f2cu.split_top(m.group(3)):
            target.append(re.match(r"\s*(\w+)", item).group(1))
    return names, params


def rename(text: str, names, suf: str) -> str:
    for n in sorted(set(names), key=len, reverse=True):
        text = re.sub(rf"\b{n}\b", n + suf, text, flags=re.I)
    return text


def read_source(src: Path, rel: str) -> str:
    from woof.core import ecrad_data
    data = (src / rel).read_bytes()
    size, sha = ecrad_data.FILES[rel]
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{rel}: not the pinned ecRad 1.8.0 file")
    return data.decode()


def uses(text: str) -> list[str]:
    joined = re.sub(r"&[ \t]*\n[ \t]*&?", " ", text)
    return [m.group(1).lower() for m in re.finditer(r"^\s*USE\s+(\w+)", joined, re.M | re.I)]


def translator(src: Path):
    modules = [preprocess(read_source(src, f"{m}.F90")) for m in SHARED_MODULES]
    routine_texts = {}
    for r in ROUTINES:
        text = preprocess(read_source(src, f"ifsrrtm/{r}.F90"))
        for u in uses(text):
            bm = _band_module(u)
            if bm:
                mtext = preprocess(read_source(src, f"ifsrrtm/{u}.F90"))
                names, params = declared_names(mtext)
                suf = suffix(*bm)
                # the band's variables are suffixed everywhere; its PARAMETERs (NG3, JPG, ...) only inside the
                # module, so the routine keeps reading them from YOERRTM/YOESRTM/PARSRTM
                modules.append(rename(mtext, names + params, suf))
                text = rename(text, names, suf)
        routine_texts[r] = text
    shared = {name: preprocess(read_source(src, f"ifsrrtm/{name}.F90")) for name in RENAMED}
    declared = {name: declared_names(text) for name, text in shared.items()}
    for name, suf in RENAMED.items():
        names, params = declared[name]
        shared[name] = rename(shared[name], names + params, suf)
    for name, suf in RENAMED.items():
        names, params = declared[name]
        for other in shared:
            if other != name and name in uses(shared[other]):
                shared[other] = rename(shared[other], names + params, suf)
        for r in routine_texts:
            if name in uses(routine_texts[r]):
                routine_texts[r] = rename(routine_texts[r], names + params, suf)
    modules += list(shared.values())
    tr = f2cu.Translator(modules, struct_name="EcrRrtm", implicit=False, prefix="ecr_",
                         kind_names={"jprb": 8, "jprd": 8, "jpim": 4})
    tr.workspace = {"threshold": WS_THRESHOLD}
    for r, text in routine_texts.items():
        tr.add_source(text, [r])
    return tr


def _eval(tr, node, scope, env):
    try:
        return tr.const(node, scope)[0]
    except f2cu.NotConstant:
        pass
    tag = node[0]
    if tag == "ref" and node[2] is None:
        return env[node[1]]
    if tag == "bin":
        a, b = _eval(tr, node[2], scope, env), _eval(tr, node[3], scope, env)
        return {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[node[1]]
    if tag == "neg":
        return -_eval(tr, node[1], scope, env)
    raise ValueError(node)


def workspace_need(tr, klev: int):
    env = {"klev": klev, "kidia": 1, "kfdia": 1, "klon": 1}
    need = {"double": 0, "int": 0}
    for routine, name, kind, dims in tr.workspace_arrays:
        scope = tr.routines[routine].scope
        size = 1
        for lo, hi in dims:
            size *= _eval(tr, hi, scope, env) - _eval(tr, lo, scope, env) + 1
        need[kind] += size
    return need["double"], need["int"]


def _size(tr, v):
    size = 1
    for lo, hi in v.dims:
        size *= tr.const(hi, tr.module)[0] - tr.const(lo, tr.module)[0] + 1
    return size


def generate(src: Path):
    tr = translator(src)
    bodies = [tr.emit_routine(tr.routines[r]) for r in ROUTINES]
    used = sorted(tr.module_vars_used)
    layout = []
    d_off = i_off = 0
    for n in used:
        v = tr.module.vars[n]
        size = _size(tr, v) if v.dims is not None else 1
        kind = "double" if v.kind == "double" else "int"
        layout.append({"name": n, "kind": kind, "size": size, "array": v.dims is not None,
                       "offset": d_off if kind == "double" else i_off})
        if kind == "double":
            d_off += size
        else:
            i_off += size
    # workspace: linear in klev (checked at two sizes)
    (d1, i1), (d2, i2), (d3, i3) = (workspace_need(tr, k) for k in (10, 20, 137))
    ad, bd = (d2 - d1) // 10, d1 - (d2 - d1)
    ai, bi = (i2 - i1) // 10, i1 - (i2 - i1)
    assert ad * 137 + bd == d3 and ai * 137 + bi == i3, "workspace is not linear in klev"
    out = ["// BEGIN GENERATED by tools/ecrad_rrtm/transcribe_rrtm.py from ecRad 1.8.0's ifsrrtm",
           "// (commit 16cdc967; RRTMG-IFS, AER 3-clause BSD, ECMWF Apache-2.0).  Do not edit by hand.",
           f"#define ECR_TABLE_D {d_off}",
           f"#define ECR_TABLE_I {i_off}",
           f"#define ECR_WS_D(klev) ({ad} * (klev) + {bd})",
           f"#define ECR_WS_I(klev) ({ai} * (klev) + {bi})",
           "struct EcrRrtm {"]
    for e in layout:
        ctype = "double" if e["kind"] == "double" else "int"
        out.append(f"    {'const ' if e['array'] else ''}{ctype} {'*' if e['array'] else ''}{e['name']};")
    out += ["    double *ws_d, *ws_d_end;", "    int *ws_i, *ws_i_end;", "    int f2cu_fatal;", "};",
            "__device__ void ecr_bind(EcrRrtm &mod, const double *d, const int *i) {"]
    for e in layout:
        buf = "d" if e["kind"] == "double" else "i"
        out.append(f"    mod.{e['name']} = {'' if e['array'] else '*('}{buf} + {e['offset']}{'' if e['array'] else ')'};")
    out += ["    mod.f2cu_fatal = 0;", "}"]
    out += f2cu.HELPERS.strip("\n").splitlines()
    for b in bodies:
        out += b
    out.append("// END GENERATED")
    return "\n".join(out) + "\n", layout


def main(argv):
    src = Path(argv[1])
    block, layout = generate(src)
    text = KERNEL.read_text()
    start = text.index("// BEGIN GENERATED")
    end = text.index("// END GENERATED") + len("// END GENERATED\n")
    new = text[:start] + block + text[end:]
    new_layout = json.dumps(layout, indent=1) + "\n"
    if "--check" in argv:
        if new != text or (not LAYOUT.is_file() or LAYOUT.read_text() != new_layout):
            raise SystemExit("ecrad_rrtm.cu's generated block (or its layout) is stale")
        return
    KERNEL.write_text(new)
    LAYOUT.write_text(new_layout)


if __name__ == "__main__":
    main(sys.argv)
