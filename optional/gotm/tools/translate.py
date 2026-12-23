# WOOF-OPTIN: gotm
"""Translate GOTM's turbulence routines (GPL) to the kernels in ``woof_gotm/kernels``.

    python optional/gotm/tools/translate.py GOTM_SOURCE [--check]

``GOTM_SOURCE`` is E3SM-Project/GOTMcode at the commit in ``../NOTICE.md``. One ``.cuh`` is written per Fortran file,
with its authors and copyright line; ``--check`` compares instead. Each operation becomes one correctly rounded
operation in gfortran -O0's order: default-real literals and constant expressions are binary32 widened, a real power
is glibc's ``pow``, ``x**2`` is ``x*x``. ``goto`` is only ever used to leave loops, and becomes ``break``.

:data:`CORRECTIONS` are woof's own lines, off in exact mode.

Not translated: the optional seagrass production, the namelist's file handling, printing, ``report_model``,
``nus`` (always ``nuh``), and what E3SM never calls.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

FILES = ("util/tridiagonal", "util/diff_face", "turbulence/fk_craig", "turbulence/turbulence", "turbulence/production",
         "turbulence/alpha_mnb", "turbulence/cmue_c", "turbulence/cmue_d", "turbulence/cmue_ma", "turbulence/cmue_rf",
         "turbulence/cmue_sg", "turbulence/compute_rist", "turbulence/compute_cpsi3", "turbulence/tkealgebraic",
         "turbulence/tkeeq", "turbulence/q2over2eq", "turbulence/kbalgebraic", "turbulence/kbeq",
         "turbulence/epsbalgebraic", "turbulence/ispralength", "turbulence/algebraiclength", "turbulence/potentialml",
         "turbulence/dissipationeq", "turbulence/genericeq", "turbulence/lengthscaleeq", "turbulence/internal_wave")
#: turbulence.F90's routines that are ported (init_turbulence's own lines after the namelist are init_model)
MODULE_ROUTINES = ("init_scnd", "generate_model", "analyse_model", "do_turbulence", "do_tke", "do_kb",
                   "do_lengthscale", "do_epsb", "kolpran", "stabilityfunctions", "compute_cm0", "k_bc", "q2over2_bc",
                   "epsilon_bc", "psi_bc", "q2l_bc")
#: the module's column arrays that are kept, then the solver's; `nus` and the counter-gradient terms are not
COLUMN = ("tke", "eps", "l", "kb", "epsb", "num", "nuh", "tkeo", "p", "b", "pb", "cmue1", "cmue2", "as", "an", "at",
          "xrf", "nn", "ss", "h", "au", "bu", "cu", "du", "ru", "qu")
LOCALS = 6  # the most local column arrays any routine has
DROPPED = ("nus",)
#: file -> (a translated line, woof's text for it); each differs behind a scalar only correct mode sets
CORRECTIONS = {"turbulence/potentialml": (
    ("""\
    const rk eps_min = g[G_EPS_MIN];
""", """\
    const rk eps_min = g[G_EPS_MIN];
    // woof, 2026: woof_e3sm_gotm_length_search. Both searches end where the parcel's energy is used up
    const bool energy = g[G_LENGTH_SEARCH] != 0.0;
"""), ("""\
                        V(F_LOCAL + 2, i) = S(V(F_LOCAL + 2, i), D(S(integral, V(F_TKE, i)), buoydiff));
""", """\
                        V(F_LOCAL + 2, i) = S(V(F_LOCAL + 2, i), D(S(integral, V(F_TKE, i)), buoydiff));
                        // woof, 2026: woof_e3sm_gotm_length. The level sought is in layer j, whose thickness lu lacks
                        if (energy || (g[G_LENGTH_LAYER] != 0.0 && V(F_LOCAL + 2, i) <= 0.0))
                            V(F_LOCAL + 2, i) = A(V(F_LOCAL + 2, i), V(F_H, j));
"""), ("""\
        for (j = i - 1; j >= 1; --j) {
""", """\
        for (j = energy ? i : i - 1; j >= 1; --j) {  // woof: layer i is the first below interface i
"""), ("""\
            integral = S(integral, M(buoydiff, V(F_H, j)));
""", """\
            integral = energy ? A(integral, M(buoydiff, V(F_H, j))) : S(integral, M(buoydiff, V(F_H, j)));
"""), ("""\
                if (j != 0) {
                    if (j != i - 1) {
                        V(F_LOCAL + 3, i) = S(V(F_LOCAL + 3, i), D(S(integral, V(F_TKE, i)), buoydiff));
""", """\
                if (j != (energy ? 1 : 0)) {
                    if (j != (energy ? i : i - 1)) {
                        V(F_LOCAL + 3, i) = S(V(F_LOCAL + 3, i), D(S(integral, V(F_TKE, i)), buoydiff));
                        if (energy) V(F_LOCAL + 3, i) = A(V(F_LOCAL + 3, i), V(F_H, j));
"""))}


# --- the source ---------------------------------------------------------------------------------------------------
def logical_lines(text: str) -> list[str]:
    """Statements in lower case: comments, printing and the cpp branches off by default removed, lines joined."""
    out, held, skipping = [], "", 0
    for raw in text.splitlines():
        if raw.lstrip().startswith("#"):
            word = raw.replace(" ", "")
            if word.startswith(("#ifdef", "#if")):
                skipping += 1  # EXTRA_OUTPUT and _PRINTSTATE_ are off
            elif word.startswith("#endif"):
                skipping -= 1
            continue
        line = raw.split("!")[0].rstrip()
        if skipping or not line.strip():
            continue
        line = held + line.strip().lstrip("&").strip()
        if line.endswith("&"):
            held = line[:-1] + " "
            continue
        held = ""
        if not re.match(r"(stderr|level\d|fatal|stdout)\b", line, re.I):
            out.append(line.lower())
    return out


def header(text: str, name: str) -> str:
    """The file's own authors and copyright line."""
    authors = []
    for block in re.finditer(r"!\s*Original author\(s\):.*?\n((?:!\s{10,}\S.*\n)*)", text):
        said = " ".join(re.sub(r"^!\s*", "", x).strip() for x in block.group(0).strip().splitlines())
        said = re.sub(r"\s+", " ", said)
        if said not in authors:
            authors.append(said)
    copyright_line = re.search(r"!\s*(Copyright by the GOTM-team.*)", text).group(1).strip()
    lines = ["// WOOF-OPTIN: gotm", f"// {copyright_line}"]
    for said in authors:
        while said:
            cut = len(said) if len(said) <= 112 else said.rfind(" ", 0, 112)
            lines.append("// " + said[:cut])
            said = said[cut:].strip()
    lines += [f"// Translated in 2026 to CUDA C++ from GOTM's src/{name}.F90 by optional/gotm/tools/translate.py;",
              "// do not edit. GNU General Public License: see ../../LICENSE and ../../NOTICE.md."]
    return "\n".join(lines) + "\n"


# --- expressions ----------------------------------------------------------------------------------------------------
TOKEN = re.compile(r"\s*(?:(\d+\.\d*(?:[ed][+-]?\d+)?(?![a-z])|\.\d+(?:[ed][+-]?\d+)?|\d+(?:[ed][+-]?\d+)|\d+)"
                   r"|(\.[a-z]+\.)|([a-z_]\w*)|(\*\*|==|/=|<=|>=|[-+*/(),<>]))")
RELATION = {".gt.": ">", ".ge.": ">=", ".lt.": "<", ".le.": "<=", ".eq.": "==", ".ne.": "!=", "==": "==", "/=": "!=",
            "<": "<", ">": ">", "<=": "<=", ">=": ">="}


def tokens(text: str) -> list[str]:
    # "1.and." and "2.eq." never occur; "0.5*" and "1.e-10" do
    out, i = [], 0
    text = text.strip()
    while i < len(text):
        m = TOKEN.match(text, i)
        if not m:
            raise SyntaxError(text[i:])
        out.append(next(g for g in m.groups() if g is not None))
        i = m.end()
    return out


class Value:
    """C text with its kind ('i', 'r4' constant, 'r8', 'b') and, for a constant, its value."""

    def __init__(self, text, kind, const=None):
        self.text, self.kind, self.const = text, kind, const

    def real(self) -> str:
        if self.const is not None:
            value = repr(float(self.const))
            return f"({value})" if value.startswith("-") else value
        return f"(rk)({self.text})" if self.kind == "i" else self.text


def constant(value, kind) -> Value:
    if kind == "i":
        return Value(str(value), "i", value)
    return Value(repr(float(value)), kind, np.float32(value) if kind == "r4" else np.float64(value))


class Expression:
    def __init__(self, routine, text):
        self.r, self.t, self.i = routine, tokens(text), 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        self.i += 1
        return self.t[self.i - 1]

    def expect(self, want):
        if self.next() != want:
            raise SyntaxError(f"{want} expected in {' '.join(self.t)}")

    def whole(self) -> Value:
        value = self.either()
        if self.peek() is not None:
            raise SyntaxError(f"{self.peek()} left over in {' '.join(self.t)}")
        return value

    def either(self):
        a = self.both()
        while self.peek() == ".or.":
            self.next()
            a = Value(f"{a.text} || {self.both().text}", "b")
        return a

    def both(self):
        a = self.negation()
        while self.peek() == ".and.":
            self.next()
            a = Value(f"{a.text} && {self.negation().text}", "b")
        return a

    def negation(self):
        if self.peek() == ".not.":
            self.next()
            return Value(f"!({self.negation().text})", "b")
        a = self.sum()
        if self.peek() in RELATION:
            op, b = RELATION[self.next()], self.sum()
            if a.kind == b.kind == "i":
                return Value(f"{a.text} {op} {b.text}", "b")
            return Value(f"{a.real()} {op} {b.real()}", "b")
        return a

    def sum(self):
        sign = self.next() if self.peek() in ("+", "-") else None
        a = self.product()
        if sign == "-":
            a = constant(-a.const, a.kind) if a.const is not None else Value(f"-{a.text}", a.kind)
        while self.peek() in ("+", "-"):
            a = self.combine(a, self.next(), self.product())
        return a

    def product(self):
        a = self.power()
        while self.peek() in ("*", "/"):
            a = self.combine(a, self.next(), self.power())
        return a

    def power(self):
        a = self.primary()
        if self.peek() != "**":
            return a
        self.next()
        b = self.primary()
        if b.kind == "i":
            if a.const is not None or b.const is None:
                raise SyntaxError("integer power of a constant, or not a constant power")
            return Value(f"gotm_square({a.real()})" if b.const == 2 else f"gotm_powi({a.real()}, {b.const})", "r8")
        if a.const is not None and b.const is not None:
            return constant(np.float32(float(a.const) ** float(b.const)), "r4")
        return Value(f"gotm_pow({a.real()}, {b.real()})", "r8")

    @staticmethod
    def combine(a, op, b):
        if a.kind == b.kind == "i":
            return Value(f"{a.text} {op} {b.text}" if op in "+-" else f"({a.text}) {op} ({b.text})", "i",
                         None if a.const is None or b.const is None else
                         {"+": a.const + b.const, "-": a.const - b.const, "*": a.const * b.const}.get(op))
        if a.const is not None and b.const is not None:
            kind = "r8" if "r8" in (a.kind, b.kind) else "r4"
            wide = np.float64 if kind == "r8" else np.float32
            x, y = wide(a.const), wide(b.const)
            return constant({"+": x + y, "-": x - y, "*": x * y, "/": x / y if op == "/" else 0}[op], kind)
        return Value(f"{ {'+': 'A', '-': 'S', '*': 'M', '/': 'D'}[op]}({a.real()}, {b.real()})", "r8")

    def arguments(self):
        out = []
        self.expect("(")
        while self.peek() != ")":
            out.append(self.either())
            if self.peek() == ",":
                self.next()
        self.next()
        return out

    def primary(self):
        t = self.next()
        if t == "(":
            a = self.either()
            self.expect(")")
            if a.const is not None or a.kind == "r8":
                return a
            return Value(f"({a.text})", a.kind)
        if t in (".true.", ".false."):
            return Value("1" if t == ".true." else "0", "b")
        if t[0].isdigit() or t[0] == ".":
            if re.fullmatch(r"\d+", t):
                return constant(int(t), "i")
            if "d" in t:
                return constant(np.float64(t.replace("d", "e")), "r8")
            return constant(np.float32(t), "r4")
        if t in ("_zero_", "_one_", "_half_"):
            return constant({"_zero_": 0.0, "_one_": 1.0, "_half_": 0.5}[t], "r8")
        if self.peek() == "(":
            return self.r.reference(t, self.arguments())
        return self.r.name(t)


# --- routines -------------------------------------------------------------------------------------------------------
class Module:
    """turbulence.F90's scalars: name -> kind ('integer', 'logical', 'real'), and its integer parameters."""

    def __init__(self, lines):
        self.scalars, self.parameters = {}, {}
        for line in lines:
            if line == "contains":
                break
            m = re.match(r"(realtype|integer|logical)([^:]*)::\s*(.*)", line)
            if not m or "dimension" in m.group(2):
                continue
            kind = "real" if m.group(1) == "realtype" else m.group(1)
            for item in m.group(3).split(","):
                name, _, value = item.partition("=")
                if "parameter" in m.group(2):
                    self.parameters[name.strip()] = int(value)
                else:
                    self.scalars[name.strip()] = kind


class Routine:
    def __init__(self, module, lines, functions):
        self.m, self.lines, self.functions = module, lines, functions
        head = re.match(r"(?:realtype\s+)?(subroutine|function)\s+(\w+)\s*(?:\((.*)\))?$", lines[0])
        self.is_function, self.id = head.group(1) == "function", head.group(2)
        self.args = [a.strip() for a in (head.group(3) or "").split(",") if a.strip() and a.strip() != "xp"]
        self.kinds, self.arrays, self.locals, self.constants = {}, {}, [], {}
        self.used, self.set, self.body = [], set(), []

    # names
    def name(self, t):
        if self.is_function and t == self.id:
            return Value("result", "r8")
        if t in self.constants:
            return self.constants[t]
        if self.kinds.get(t, "column") != "column":
            return Value(t, {"real": "r8", "integer": "i", "logical": "b", "field": "field"}[self.kinds[t]])
        if t in COLUMN:
            return Value(f"F_{t.upper()}", "field")
        if t in self.arrays:
            return Value(self.arrays[t], "field")
        if t in self.m.scalars:
            if t not in self.used:
                self.used.append(t)
            return Value(t, {"real": "r8", "integer": "i", "logical": "b"}[self.m.scalars[t]])
        if t in self.m.parameters:
            return Value(f"GOTM_{t.upper()}", "i")
        raise NameError(f"{t} in {self.id}")

    def reference(self, t, args):
        if t in self.kinds and self.kinds[t] == "field":
            return Value(f"V({t}, {args[0].text})", "r8")
        if t in self.arrays:
            return Value(f"V({self.arrays[t]}, {args[0].text})", "r8")
        if t in COLUMN:
            return Value(f"V(F_{t.upper()}, {args[0].text})", "r8")
        if t in ("min", "max"):
            a, b = args
            if b.const is not None or b.text in self.m.scalars:
                a, b = b, a  # gfortran's operand order for MAX_EXPR: it decides what a NaN gives
            return Value(f"gotm_{t}({a.real()}, {b.real()})", "r8")
        if t == "sqrt" and args[0].const is not None:
            return constant(np.sqrt(args[0].const), args[0].kind)
        if t in ("sqrt", "abs", "exp"):
            return Value(f"{ {'sqrt': 'SQRT', 'abs': 'fabs', 'exp': 'glibc_exp'}[t]}({args[0].real()})", "r8")
        if t == "int":
            return Value(f"({args[0].text})", "i")
        if t in self.functions:
            return Value(self.call(t, args), "r8")
        raise NameError(f"{t}() in {self.id}")

    def call(self, t, args):
        kinds = self.functions[t]
        passed = [a.real() if k == "real" else a.text for k, a in zip(kinds, args, strict=True) if k != "column"]
        return f"{t}(" + ", ".join(["COLUMN", *passed]) + ")"

    def expression(self, text) -> Value:
        return Expression(self, text).whole()

    # declarations
    def declare(self, line) -> bool:
        if re.match(r"(use|implicit|interface|end interface|public|private)\b", line):
            return True
        m = re.match(r"(realtype|integer|logical)(.*?)::\s*(.*)$" if "::" in line else
                     r"(realtype|integer|logical)()\s+(\w.*)$", line)
        if not m or line.startswith("realtype function"):
            return False
        kind = "real" if m.group(1) == "realtype" else m.group(1)
        if "external" in m.group(2):
            return True
        for item in re.findall(r"\w+(?:\([^)]*\))?(?:\s*=\s*[^,]+)?", m.group(3)):
            name, _, value = (x.strip() for x in item.partition("="))
            bare = name.split("(")[0]
            if "(" in name:
                if bare in self.args:
                    self.kinds[bare] = "column" if bare in COLUMN else "field"
                elif bare not in COLUMN:
                    self.arrays[bare] = f"F_LOCAL + {len(self.arrays)}"
            elif "parameter" in m.group(2):
                self.constants[bare] = self.expression(value)
                if kind == "real":
                    self.constants[bare] = constant(np.float64(self.constants[bare].const), "r8")
            else:
                self.kinds[bare] = kind
                if bare not in self.args and bare != self.id:
                    self.locals.append((bare, kind, self.expression(value).real() if value else None))
        return True

    # statements
    def leaving(self, position):
        """goto LABEL at ``position``: how many loops it leaves."""
        label = self.lines[position].split()[-1]
        depth = left = 0
        for line in self.lines[position + 1:]:
            if re.match(r"do\b", line):
                depth += 1
            elif re.match(r"end\s*do\b", line):
                if depth:
                    depth -= 1
                else:
                    left += 1
            elif re.match(rf"{label}\s", line):
                return left
        raise SyntaxError(f"label {label} in {self.id}")

    def translate(self) -> str:
        out, depth, leave, exits = [], 1, False, []

        def put(text):
            out.append("    " * depth + text)

        statements = iter(enumerate(self.lines[1:], 1))
        in_interface, cases = False, []
        for at, line in statements:
            if line.startswith("interface"):
                in_interface = True
            if in_interface:
                in_interface = not line.startswith("end interface")
                continue
            if self.declare(line):
                continue
            line = re.sub(r"^\d+\s+", "", line)
            if re.match(r"end\s*(subroutine|function)\b", line):
                break
            if line in ("continue",) or re.match(r"(l_min|\w+)\s*=\s*$", line):
                continue
            if m := re.match(r"if\s*\(\s*present\s*\(\s*xp\s*\)\s*\)\s*then", line):
                while next(statements)[1] != "else":  # the seagrass branch
                    pass
                cases.append("skip")
                continue
            if m := re.match(r"do\s+(\w+)\s*=\s*(.*)$", line):
                first, last, *step = split_arguments(m.group(2))
                i, a, b = m.group(1), self.expression(first).text, self.expression(last).text
                down = step and step[0].strip() == "-1"
                put(f"for ({i} = {a}; {i} {'>=' if down else '<='} {b}; {'--' if down else '++'}{i}) {{")
                depth += 1
                exits.append(False)
                continue
            if re.match(r"end\s*do\b", line):
                depth -= 1
                put("}")
                if exits.pop():
                    put("if (leave) break;")
                continue
            if m := re.match(r"select\s*case\s*\((.*)\)$", line):
                put(f"switch ({self.expression(m.group(1)).text}) {{")
                cases.append(False)
                continue
            if m := re.match(r"case\s*(?:\((.*)\)|(default))$", line):
                if cases[-1]:
                    put("break;")
                    depth -= 1
                    put("}")
                cases[-1] = True
                put(f"case {self.expression(m.group(1)).text}: {{" if m.group(1) else "default: {")
                depth += 1
                continue
            if re.match(r"end\s*select\b", line):
                if cases.pop():
                    put("break;")
                    depth -= 1
                    put("}")
                put("}")
                continue
            if m := re.match(r"if\s*\((.*)\)\s*then$", line):
                put(f"if ({self.expression(m.group(1)).text}) {{")
                cases.append("if")
                depth += 1
                continue
            if line == "else":
                depth -= 1
                put("} else {")
                depth += 1
                continue
            if re.match(r"end\s*if\b", line):
                if cases.pop() != "skip":
                    depth -= 1
                    put("}")
                continue
            condition = None
            if line.startswith("if"):
                condition, line = split_condition(line)
            text, flag = self.simple(line, at)
            if flag:
                leave = True
                for k in range(1, flag):
                    exits[-k] = True
            for k, one in enumerate(text):
                if condition is not None and k == 0:
                    put(f"if ({self.expression(condition).text}) " + ("{" if len(text) > 1 else one))
                    if len(text) > 1:
                        depth += 1
                        put(one)
                else:
                    put(one)
            if condition is not None and len(text) > 1:
                depth -= 1
                put("}")
        return self.wrap(out, leave)

    def simple(self, line, at):
        if line.startswith("goto"):
            left = self.leaving(at)
            return (["leave = true;", "break;"], left) if left > 1 else (["break;"], 0)
        if line == "return":
            return ["RETURN"], 0
        if line.startswith("stop"):
            return ["STOP"], 0
        if m := re.match(r"call\s+(\w+)\s*(?:\((.*)\))?$", line):
            args = [self.expression(a) for a in split_arguments(m.group(2) or "")]
            return [self.call(m.group(1), args) + ";"], 0
        m = re.match(r"(\w+)\s*(\(.*?\))?\s*=\s*(.*)$", line)
        name, index, value = m.group(1), m.group(2), m.group(3)
        if name in DROPPED:
            return [], 0
        target = self.name(name) if index is None else self.expression(name + index)
        if target.kind == "field":  # a whole column
            source = self.expression(value)
            text = f"V({source.text}, k)" if source.kind == "field" else source.real()
            return [f"for (int k = 0; k <= nlev; ++k) V({target.text}, k) = {text};"], 0
        if name in self.m.scalars and name not in self.kinds and index is None:
            self.set.add(name)
        source = self.expression(value)
        return [f"{target.text} = {source.real() if target.kind == 'r8' else source.text};"], 0

    def wrap(self, out, leave) -> str:
        c = {"real": "rk", "integer": "int", "logical": "bool", "field": "int"}
        args = ["COLUMN_ARGS"] + [f"{c[self.kinds[a]]} {a}" for a in self.args if self.kinds[a] != "column"]
        lines = [f"__device__ {'rk' if self.is_function else 'void'} {self.id}({', '.join(args)})", "{"]
        body = "\n".join(out)

        def used(name):
            return re.search(rf"\b{name}\b", body)

        for name in self.used:
            if used(name):
                kind = c[self.m.scalars[name]]
                read = f"g[G_{name.upper()}]"
                read = read if kind == "rk" else f"(int){read}" if kind == "int" else f"{read} != 0.0"
                lines.append(f"    {'' if name in self.set else 'const '}{kind} {name} = {read};")
        for name, kind, value in self.locals:
            if used(name):
                lines.append(f"    {c[kind]} {name} = {value or ('false' if kind == 'logical' else 0 if kind == 'integer' else '0.0')};")
        if self.id in ("compute_rist", "compute_cpsi3"):
            lines.append("    const int nlev = 2;")
        if leave:
            lines.append("    bool leave = false;")
        if self.is_function:
            lines.append("    rk result = 0.0;")
        back = [f"g[G_{n.upper()}] = {n};" for n in self.m.scalars if n in self.set]
        done = "return result;" if self.is_function else "return;"
        while out and out[-1].strip() == "RETURN":
            out.pop()
        for one in out:
            pad, word = one[: len(one) - len(one.lstrip())], one.strip()
            if word.endswith("RETURN"):
                raise SyntaxError(f"early return in {self.id}")
            if word.endswith("STOP"):
                text = "{ g[G_STATUS] = 1.0; " + done + " }"
                lines.append(pad + word[: -len("STOP")] + text)
            else:
                lines.append(one)
        lines += ["    " + b for b in back]
        if self.is_function:
            lines.append("    return result;")
        return "\n".join(lines + ["}"]) + "\n"


def split_arguments(text):
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if ch == "," and not depth:
            out.append(text[start:i])
            start = i + 1
    return [a for a in out + [text[start:]] if a.strip()]


def split_condition(line):
    depth = 0
    for i, ch in enumerate(line):
        depth += (ch == "(") - (ch == ")")
        if ch == ")" and not depth:
            return line[line.index("(") + 1:i], line[i + 1:].strip()
    raise SyntaxError(line)


def routines(lines):
    """The subroutines and functions of a file, each as its lines."""
    out, held = [], None
    for line in lines:
        if held is None:
            if re.match(r"(realtype\s+)?(subroutine|function)\b", line):
                held = [line]
        else:
            held.append(line)
            if line.startswith("interface"):
                held.append("#")
            if line.startswith("end interface"):
                held.remove("#")
            if re.match(r"end\s*(subroutine|function)\b", line) and "#" not in held:
                out.append(held)
                held = None
    return out


def interface(lines, module):
    """A routine's name and its dummies' kinds, without translating it."""
    r = Routine(module, lines, {})
    for line in lines[1:]:
        try:
            r.declare(line)
        except (NameError, SyntaxError):
            pass
    return r.id, [r.kinds[a] for a in r.args]


def build(source: Path) -> dict[str, str]:
    texts = {f: (source / "src" / f"{f}.F90").read_text(encoding="latin-1") for f in FILES}
    lines = {f: logical_lines(t) for f, t in texts.items()}
    module = Module(lines["turbulence/turbulence"])
    parts = {f: [r for r in routines(x) if f != "turbulence/turbulence" or re.search(r"(?:subroutine|function)\s+(\w+)",
                                                                                      r[0]).group(1) in MODULE_ROUTINES]
             for f, x in lines.items()}
    parts["util/tridiagonal"] = [r for r in parts["util/tridiagonal"] if r[0].startswith("subroutine tridiagonal")]
    functions = dict(interface(r, module) for rs in parts.values() for r in rs)
    out = {}
    for f in FILES:
        text = header(texts[f], f)
        if f == "turbulence/turbulence":
            text += "\n// the module's scalars, in g\nenum {\n" + wrapped(
                [f"G_{n.upper()}" for n in module.scalars] + ["G_L_MIN", "G_LENGTH_LAYER", "G_LENGTH_SEARCH", "G_STATUS", "G_COUNT"]) + "};\nenum {\n" + wrapped(
                [f"GOTM_{n.upper()} = {v}" for n, v in module.parameters.items()]) + "};\n"
        for r in parts[f]:
            text += "\n" + Routine(module, r, functions).translate()
        if f in CORRECTIONS:
            for line, corrected in CORRECTIONS[f]:
                assert text.count(line) == 1, (f, line)
                text = text.replace(line, corrected)
        out[Path(f).name + ".cuh"] = text
    out["declarations.cuh"] = header(texts["turbulence/turbulence"], "*/*") + "\n" + "".join(
        re.search(r"^(__device__ .*)\n\{", Routine(module, r, functions).translate(), re.M).group(1) + ";\n"
        for f in FILES for r in parts[f])
    names = ",\n    ".join(f'"{n}": "{k}"' for n, k in module.scalars.items())
    out["scalars.py"] = (header(texts["turbulence/turbulence"], "turbulence/turbulence").replace("// ", "# ")
                         + f'\n#: turbulence.F90\'s scalars in the order of g, with their kinds\nSCALARS = {{\n    {names},\n}}\n'
                         + f"FIELDS = {len(COLUMN) + LOCALS}  # the column arrays in w\n")
    return out


def wrapped(items):
    out, line = "", "   "
    for item in items:
        if len(line) + len(item) > 114:
            out, line = out + line + "\n", "   "
        line += f" {item},"
    return out + line + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    target, differ = Path(__file__).resolve().parents[1] / "woof_gotm" / "kernels", []
    for name, text in build(args.source).items():
        path = target.parent / name if name.endswith(".py") else target / name
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                differ.append(name)
        else:
            path.write_text(text, encoding="utf-8")
    print("differ: " + ", ".join(differ) if differ else "ok")
    return bool(differ)


if __name__ == "__main__":
    sys.exit(main())
