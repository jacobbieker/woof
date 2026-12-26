"""Generate complete CUDA DVIC procedures from the pinned public-domain WRF v4.

This offline generator preserves the native expression tree and every branch,
including native iteration limits and labels. It runs only during development.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import re

from .build import LSM_SHA256

PARAMETERS = {name: f"p[P_{name}+({{index}})-1]" for name in
              ("SMCMAX", "SMCWLT", "DKSAT", "DWSAT", "BEXP")}
SCALARS = {name: f"p[W_P_STRIDE+{k}]" for k, name in
           enumerate(("BBVIC", "BDVIC", "GDVIC"))}
SIGNATURES = {
    "RR1": "const float*p,float i_0,float i_max,float yd,float&r1",
    "RR2": "float yd,float y0,float r1,float fmax,float fsur,float dt,float dp,float bb,float&r2",
    "PHILIP_INFIL": "const float*p,const float*smc,const float*sice,float qinsur,float dt,float&facc,float&fsur,int inflmax",
    "GREEN_AMPT_INFIL": "const float*p,const float*zsoil,const float*smc,const float*sice,float qinsur,float&facc,float&fsur,int inflmax",
    "SMITH_PARLANGE_INFIL": "const float*p,const float*zsoil,const float*smc,const float*sice,float qinsur,float&facc,float&fsur,int inflmax",
    "DYNAMIC_VIC": "const float*p,float dt,const float*smc,const float*sh2o,const float*sice,float sicemax,const float*zsoil,float qinsur,float&facc,float&pddum,float&runsrf,int opt_infdv",
}
#: gfortran's MIN and MAX at each native site of these routines, as the pinned
#: oracle build compiles them (gfortran 16.2, -O0 -ffp-contract=off, x86-64):
#: native line -> index of the argument left in minss/maxss's destination
#: register.  minss/maxss return the destination where the comparison holds
#: and the source otherwise, so the other argument is returned on a NaN in
#: either one and on a +0/-0 tie (DYNAMIC_VIC's MIN(RUNSRF,QINSUR) turns a NaN
#: runoff into QINSUR: all the inflow runs off).  The emitted dvic_minss /
#: dvic_maxss take the destination first.  Read from the build's assembly,
#: one row per native MIN/MAX; a native line without a row refuses.
GFORTRAN_MINMAX_DEST = {
    8400: 0, 8401: 1,                       # DYNAMIC_VIC: MIN(RUNSRF,QINSUR), MAX(RUNSRF,0.0)
    8502: 0, 8514: 0, 8524: 0,              # SMITH_PARLANGE_INFIL
    8587: 0, 8592: 0,                       # GREEN_AMPT_INFIL
    8648: 0, 8649: 0, 8662: 1, 8665: 0, 8666: 0, 8673: 0,  # PHILIP_INFIL
}
#: The helpers emitted once at the head of the generated block: the two
#: selects, and ``**`` as the oracle's glibc powf computes it on a negative
#: base.  runoff_powf (glibc's powf on positive normal bases) gives a NaN for
#: every negative base; glibc gives |x|**y there when y is an integer (negated
#: when y is odd) and a NaN otherwise.  DYNAMIC_VIC reaches negative bases:
#: RR2's infiltration-curve base past the curve's domain, raised to BB+1,
#: which is exactly 2 for BBVIC = 1.0 (SOILPARM.TBL's sand, silt, loam, clay
#: and organic classes), and the relative moisture of a top layer a soil
#: substep left negative.  dvic_powf is runoff_powf wherever the base is not
#: negative, so it changes no other word.
HELPERS = (
    "// gfortran's MIN/MAX (x86 minss/maxss): d is the destination operand, s\n"
    "// the source, returned on a NaN or a tie.  GFORTRAN_MINMAX_DEST in the generator.\n"
    "__device__ __forceinline__ float dvic_minss(float d,float s) { return (d<s)?d:s; }\n"
    "__device__ __forceinline__ float dvic_maxss(float d,float s) { return (d>s)?d:s; }\n"
    "// glibc powf's negative base (its checkint): |x|**y for an integral y,\n"
    "// negated for an odd one; a NaN otherwise (y is finite in every call here).\n"
    "// runoff_powf for every other base, and for y = 0 (1, as glibc).\n"
    "__device__ float dvic_powf(float x,float y) {\n"
    "    if(!(x<0.0f)||y==0.0f) return runoff_powf(x,y);\n"
    "    unsigned int iy=__float_as_uint(y);\n"
    "    int e=(int)((iy>>23)&0xffu);\n"
    "    if(e<0x7f||e==0xff) return __int_as_float(0x7fc00000);\n"
    "    if(e>0x7f+23) return runoff_powf(f_neg(x),y);\n"
    "    unsigned int bit=1u<<(0x7f+23-e);\n"
    "    if(iy&(bit-1u)) return __int_as_float(0x7fc00000);\n"
    "    float m=runoff_powf(f_neg(x),y);\n"
    "    if(iy&bit) m=f_neg(m);\n"
    "    return m;\n"
    "}\n\n")


def expression(text, line=None):
    text = text.upper().replace("PARAMETERS%", "")
    for old, new in ((".GT.", ">"), (".GE.", ">="), (".LT.", "<"),
                     (".LE.", "<="), (".EQ.", "=="), (".NE.", "!="),
                     (".AND.", " and "), (".OR.", " or ")):
        text = text.replace(old, new)
    node = ast.parse(text.strip(), mode="eval").body

    def emit(n):
        if isinstance(n, ast.Name):
            return SCALARS.get(n.id, "NSOIL" if n.id == "NSOIL" else n.id.lower())
        if isinstance(n, ast.Constant):
            return repr(float(n.value)) + "f"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return f"f_neg({emit(n.operand)})"
        if isinstance(n, ast.BinOp):
            fn = {ast.Add: "FADD", ast.Sub: "FSUB", ast.Mult: "FMUL",
                  ast.Div: "FDIV", ast.Pow: "dvic_powf"}[type(n.op)]
            return f"{fn}({emit(n.left)},{emit(n.right)})"
        if isinstance(n, ast.Compare):
            assert len(n.ops) == 1
            op = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<=",
                  ast.Eq: "==", ast.NotEq: "!="}[type(n.ops[0])]
            return f"({emit(n.left)}{op}{emit(n.comparators[0])})"
        if isinstance(n, ast.BoolOp):
            op = "&&" if isinstance(n.op, ast.And) else "||"
            return "(" + op.join(emit(v) for v in n.values) + ")"
        if isinstance(n, ast.Call):
            name = n.func.id
            if name in PARAMETERS:
                return PARAMETERS[name].format(index=emit(n.args[0]))
            if name in ("SMC", "SICE", "SH2O", "ZSOIL"):
                return f"{name.lower()}[(int)({emit(n.args[0])})-1]"
            if name in ("MIN", "MAX"):
                if line not in GFORTRAN_MINMAX_DEST or len(n.args) != 2:
                    raise ValueError(f"native line {line}: {name} has no measured gfortran operand order")
                dest = GFORTRAN_MINMAX_DEST[line]
                return (f"dvic_{name.lower()}ss({emit(n.args[dest])},"
                        f"{emit(n.args[1 - dest])})")
            fn = {"ABS": "fabsf", "SQRT": "sqrtf", "EXP": "glibc_expf"}[name]
            return fn + "(" + ",".join(emit(v) for v in n.args) + ")"
        raise ValueError(ast.dump(n))

    # Array indices are integers; the scientific arithmetic remains real.
    return re.sub(r"p\[(P_\w+)\+\(([^()]*)\)-1\]",
                  r"p[\1+(int)(\2)-1]", emit(node))


def split_args(text):
    depth = 0
    first = 0
    out = []
    for k, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if char == "," and depth == 0:
            out.append(text[first:k].strip())
            first = k + 1
    return out + [text[first:].strip()]


def statement(text, line=None):
    if text.startswith("CALL "):
        name, args = text[5:].split("(", 1)
        name = name.strip()
        args = split_args(args.rsplit(")", 1)[0])
        if name == "WDFCND2":
            _, wdf, wcnd, smc, sice, layer = args
            k = f"(int)({expression(layer)})-1"
            return (f"d_wdfcnd2({expression(smc, line)},{expression(sice, line)},"
                    + ",".join(f"p[P_{n}+{k}]" for n in
                               ("SMCMAX", "BEXP", "DWSAT", "DKSAT"))
                    + f",&{wdf.lower()},&{wcnd.lower()});")
        args = ["p" if a == "PARAMETERS" else expression(a, line) for a in args if a != "NSOIL"]
        return name.lower() + "(" + ",".join(args) + ");"
    if text.startswith("GOTO "):
        return "goto label_" + text[5:].strip() + ";"
    if text == "EXIT":
        return "break;"
    left, right = text.split("=", 1)
    left = left.strip().lower()
    return left + "=" + (right.strip() if left in ("isoil", "izmax", "inflmax")
                         else expression(right, line)) + ";"


def routine(source, name):
    match = re.search(r"^[ \t]*SUBROUTINE\s+" + name + r"\s*\(", source, re.M | re.I)
    assert match, name
    end = re.search(r"END SUBROUTINE\s+" + name, source[match.end():], re.I)
    assert end, name
    text = source[match.start():match.end()+end.start()]
    line0 = source[:match.start()].count("\n") + 1
    lines = []
    pending = ""
    locals_ = []
    begun = False
    start_line = None
    for number, line in enumerate(text.splitlines(), start=line0):
        raw = line.split("!", 1)[0].strip().upper()
        if not raw:
            continue
        if "::" in raw:
            if "INTENT" not in raw and "TYPE" not in raw:
                kind = "int" if raw.startswith("INTEGER") else "float"
                locals_.append(kind + " " + raw.split("::", 1)[1].strip().lower() + ";")
            continue
        if raw.startswith(("SUBROUTINE", "IMPLICIT")):
            continue
        if raw.endswith("&"):
            start_line = start_line if pending else number
            pending += raw[:-1]
            continue
        at = start_line if pending else number
        raw = pending + raw.lstrip("&")
        pending = ""
        begun = True
        label = re.match(r"^(\d+)\s+", raw)
        if label:
            lines.append("label_" + label[1] + ": ;")
            raw = raw[label.end():]
        if raw == "ELSE":
            lines.append("} else {")
        elif raw in ("END IF", "ENDIF", "END DO", "ENDDO"):
            lines.append("}")
        elif re.match(r"(?:ELSE\s+)?IF\s*\(", raw):
            start = raw.index("(")
            depth = 1
            stop = start + 1
            while depth:
                depth += (raw[stop] == "(") - (raw[stop] == ")")
                stop += 1
            prefix = "} else " if raw.startswith("ELSE") else ""
            cond = expression(raw[start+1:stop-1], at)
            tail = raw[stop:].strip()
            lines.append(prefix + "if(" + cond + ")" +
                         (" {" if tail == "THEN" else " " + statement(tail, at)))
        elif raw.startswith("DO "):
            loop, bounds = raw[3:].strip().split("=", 1)
            first, last = split_args(bounds)
            loop = loop.strip().lower()
            # Native bounds are integer expressions.
            last = last.lower().replace("nsoil", "NSOIL")
            lines.append(f"for({loop}={first};{loop}<={last};++{loop}) {{")
        else:
            lines.append(statement(raw, at))
    assert begun and not pending
    if name == "DYNAMIC_VIC":
        # Native YD is unassigned before two RR1 calls. Retain a quiet-NaN
        # residue rather than invent a hydrologic value. The native witness
        # dvic_undefined.py documents this input-dependent undefined path.
        locals_.append("yd=__int_as_float(0x7fc00000);")
    return (f"// Native module_sf_noahmplsm.F:{line0}, complete {name}.\n"
            f"__device__ void {name.lower()}({SIGNATURES[name]}) {{\n"
            + "\n".join("    " + line for line in locals_+lines) + "\n}\n")


def generate(source):
    assert hashlib.sha256(source).hexdigest() == LSM_SHA256
    text = source.decode()
    order = ("RR1", "RR2", "PHILIP_INFIL", "GREEN_AMPT_INFIL",
             "SMITH_PARLANGE_INFIL", "DYNAMIC_VIC")
    return ("// BEGIN GENERATED NATIVE DYNAMIC VIC\n"
            "// Public domain WRF v4; licenses/LICENSE-WRF-public-domain.txt.\n"
            "// Generated by tools/noahmp_options_wrf461_oracle/generate_dynamic_vic.py.\n"
            + HELPERS
            + "\n".join(routine(text, name) for name in order)
            + "// END GENERATED NATIVE DYNAMIC VIC\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(generate(args.source.read_bytes()))


if __name__ == "__main__":
    main()
