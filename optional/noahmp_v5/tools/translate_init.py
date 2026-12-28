# WOOF-OPTIN: noahmp-v5
"""Transcribe Noah-MP v5.0's host-side init (NoahmpIOVarInitDefault, NoahmpReadTable) into plain data.

Part of the opt-in under UCAR's Noah-MP terms (../LICENSE); its output is too.

    python optional/noahmp_v5/tools/translate_init.py MPAS_SOURCE OUT.py [--check]

MPAS's init_lsm_noahmp (mpas_atmphys_lsm_noahmpinit.F) sets the dimensions and the 23 iopt_* switches, then calls
NoahmpIOVarInitDefault(mpas_noahmp), sets mpas_noahmp%llanduse = mminlu and calls NoahmpReadTable(mpas_noahmp).
This reads those two routines (drivers/mpas/NoahmpIOVarInitMod.F90, drivers/mpas/NoahmpReadTableMod.F90) through
fortran.py, folds their PARAMETERs (undefined_real, MVT, MAX_SOILTYP, ...) through translate.Program/ConstFolder,
and writes the operations, in source order, as Python literals (woof_noahmp_v5/kernels/noahmp_v5_init.py), which
woof_noahmp_v5/host_init.py executes without the MPAS tree or a Fortran compiler:

    ("allocate", member, ((lo, hi), ...))       under the source's `if (.not. allocated(m))` guard
    ("if", ((cond, body), ..., (None, body)))   if / else if / else; cond an expression
    ("assign", target, value)                   target ("member"|"local", name, subscripts | None)
    ("inquire", file, local)                    INQUIRE(FILE=, EXIST=local)
    ("open", file | None, iostat_local)         OPEN(15, FILE=, STATUS='old', ...) positions at the file's start
    ("close",)
    ("read", group)                             READ(15, group): a namelist read from the current position
    ("write", text)                             a warning print (no state)
    ("stop", text)

Expressions: ("int", v) ("real", kind, v) ("str", s) ("bool", v) ("member", name) ("local", name, subs)
("neg", a) ("bin", op, a, b) ("cmp", op, a, b) ("not", a) ("log", op, a, b) ("trim", a); subscripts are
("index", e) | ("range", lo, hi) with None for an omitted bound.  Constant subexpressions are folded exactly as
gfortran folds them (translate.ConstFolder); a real constant assigned to a real member is stored already rounded
to that member's kind.  Kinds: 0 integer, 1 real(4), 2 real(8), 3 logical, 4 character (oracle/dump.py's).

Exactly the statements these two routines use are supported; anything else is refused by name.
"""
from __future__ import annotations

import hashlib
import pprint
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fortran as F  # noqa: E402
import translate as T  # noqa: E402

DRIVERS = "drivers/mpas"
ROUTINES = (("NoahmpIOVarInitMod.F90", "noahmpiovarinitdefault"), ("NoahmpReadTableMod.F90", "noahmpreadtable"))
IO_TYPE = "noahmpiovartype.noahmpio_type"


class Refused(NotImplementedError):
    pass


def kind_code(d: F.Decl) -> int:
    if d.base == "real":
        return 2 if d.kind == 8 else 1
    code = {"integer": 0, "logical": 3, "character": 4}.get(d.base)
    if code is None:
        raise Refused(f"{d.name}: a {d.base} variable")
    return code


_KIND_NAME = {0: "int", 1: "float", 2: "double"}


def const_to(value, vkind: str, code: int):
    """A folded constant as the words of a variable of kind ``code`` (Fortran's intrinsic assignment)."""
    if code in (1, 2):
        if vkind not in ("int", "float", "double"):
            raise Refused(f"{vkind} constant into a real")
        exact = T.convert_const(value, vkind, _KIND_NAME[code])
        return ("real", code, float(Fraction(exact)))
    if code == 0:
        if vkind != "int":
            raise Refused(f"{vkind} constant into an integer")
        return ("int", int(value))
    if code == 3 and vkind == "bool":
        return ("bool", bool(value))
    raise Refused(f"{vkind} constant into kind {code}")


class Reader:
    """One routine's statements turned into operations."""

    def __init__(self, program: T.Program, routine: F.Routine, members: dict[str, F.Decl]):
        self.p, self.r, self.members = program, routine, members
        self.alias: dict[str, str] = {}
        self.local_params: dict[str, tuple] = {}
        self.locals: dict[str, dict] = {}
        self.namelists: dict[str, list[str]] = {}
        self.touched: set[str] = set()
        self.decls = dict(routine.decls)
        dummy = routine.args
        if dummy != ["noahmpio"]:
            raise Refused(f"{routine.name}({', '.join(dummy)}): expected the one NoahmpIO dummy")
        self.body = self._spec_tail(list(routine.body))
        self._fold_locals()

    # ---------------------------------------------------------------------------- declarations
    def _spec_tail(self, body):
        """fortran.py ends a routine's specification part at the first statement it does not know (NAMELIST);
        the declarations and NAMELIST groups after it are still specification here."""
        out, spec = [], True
        for st in body:
            low = st.text.lower()
            if spec and low.startswith("namelist"):
                m = re.match(r"^namelist\s*/\s*(\w+)\s*/\s*(.*)$", st.text, re.I)
                if not m or "/" in m.group(2):
                    raise Refused(f"namelist statement {st.text!r}")
                group = m.group(1).lower()
                if group in self.namelists:
                    raise Refused(f"namelist group {group} declared twice")
                self.namelists[group] = [x.strip().lower() for x in F.split_top(m.group(2))]
                continue
            if spec and F.is_declaration(st.text):
                for d in F.parse_declaration(st.text):
                    self.decls[d.name] = d
                continue
            spec = False
            out.append(st)
        return out

    def _fold_locals(self):
        for name, d in self.decls.items():
            if d.parameter:
                if d.dims:
                    raise Refused(f"array parameter {name}")
                v, k = T.ConstFolder(self.p, self.r.module, dict(self.local_params)).const(F.parse_expr(d.init))
                self.local_params[name] = (T.convert_const(v, k, T._kind_base(d)), T._kind_base(d))
        folder = T.ConstFolder(self.p, self.r.module, self.local_params)
        for name, d in self.decls.items():
            if name == "noahmpio" or d.parameter:
                continue
            if d.allocatable or d.pointer or d.save or d.intent:
                raise Refused(f"local {name}: allocatable/pointer/save/intent")
            dims = None
            if d.dims:
                dims = []
                for lo, hi in d.dims:
                    dims.append((int(folder.const(F.parse_expr(lo))[0]), int(folder.const(F.parse_expr(hi))[0])))
            code = kind_code(d)
            charlen = None
            if code == 4:
                charlen = int(folder.const(F.parse_expr(d.charlen))[0])
            init = None
            if d.init is not None:
                if dims:
                    raise Refused(f"array initialiser of {name}")
                init = const_to(*folder.const(F.parse_expr(d.init)), code)
            self.locals[name] = {"kind": code, "dims": tuple(dims) if dims else None, "charlen": charlen,
                                 "init": init}
        for group, names in self.namelists.items():
            for n in names:
                if n not in self.locals:
                    raise Refused(f"namelist {group} names {n}, which is not a local variable")

    # ---------------------------------------------------------------------------- expressions
    def member_decl(self, name: str) -> F.Decl:
        if name not in self.members:
            raise Refused(f"NoahmpIO has no member {name}")
        return self.members[name]

    def kind_of(self, e) -> int | str:
        tag = e[0]
        if tag == "int":
            return 0
        if tag == "real":
            return e[1]
        if tag == "str":
            return 4
        if tag == "bool":
            return 3
        if tag == "member":
            return kind_code(self.member_decl(e[1]))
        if tag == "local":
            return self.locals[e[1]]["kind"]
        if tag == "trim":
            return 4
        if tag in ("cmp", "not", "log"):
            return 3
        if tag == "neg":
            return self.kind_of(e[1])
        if tag == "bin":
            a, b = self.kind_of(e[2]), self.kind_of(e[3])
            if a == b:
                return a
            raise Refused(f"mixed-kind arithmetic {e}")
        raise Refused(f"expression {tag}")

    def expr(self, node, want=None):
        """The expression as operations; constants fold (want: the kind a real constant is compared with)."""
        folder = T.ConstFolder(self.p, self.r.module, self.local_params)
        try:
            if T.names_in(node) & (set(self.alias) | set(self.locals) | {"noahmpio"}):
                raise T.NotConstant("a variable")
            v, k = folder.const(node)
        except T.NotConstant:
            pass
        else:
            if k == "int":
                return ("int", int(v))
            if k == "bool":
                return ("bool", bool(v))
            return const_to(v, k, {"float": 1, "double": 2}[k])
        tag = node[0]
        if tag == "str":
            return ("str", node[1])
        if tag == "neg":
            return ("neg", self.expr(node[1]))
        if tag == "not":
            return ("not", self.expr(node[1]))
        if tag == "log":
            return ("log", node[1], self.expr(node[2]), self.expr(node[3]))
        if tag in ("cmp", "bin"):
            if tag == "bin" and node[1] not in "+-*":
                raise Refused(f"operator {node[1]}")
            a, b = self.expr(node[2]), self.expr(node[3])
            ka, kb = self.kind_of(a), self.kind_of(b)
            if ka != kb:
                # only a constant meets a variable of another kind here: convert the constant (gfortran folds it)
                if a[0] in ("int", "real") and kb in (1, 2):
                    a = self._promote(a, kb)
                elif b[0] in ("int", "real") and ka in (1, 2):
                    b = self._promote(b, ka)
                else:
                    raise Refused(f"comparison of kinds {ka} and {kb}: {node}")
            return (tag, node[1], a, b)
        if tag == "ref":
            return self.reference(node)
        raise Refused(f"expression {node}")

    def _promote(self, e, code):
        if e[0] == "int":
            return const_to(e[1], "int", code)
        if e[1] == code:
            return e
        raise Refused(f"real constant of kind {e[1]} against kind {code}")

    def reference(self, node):
        parts = node[1]
        if len(parts) == 1:
            name, args = parts[0]
            if name == "trim":
                if len(args) != 1:
                    raise Refused("trim with more than one argument")
                inner = self.expr(args[0])
                if self.kind_of(inner) != 4:
                    raise Refused("trim of a non-character")
                return ("trim", inner)
            if name in self.alias:
                if args is not None:
                    raise Refused(f"subscripted associate name {name}")
                return ("member", self.alias[name])
            if name in self.locals:
                return ("local", name, self.subscripts(args))
            raise Refused(f"unknown name {name}")
        if len(parts) == 2 and parts[0] == ("noahmpio", None):
            name, args = parts[1]
            self.member_decl(name)
            if args is not None:
                raise Refused(f"subscripted NoahmpIO%{name} in an expression")
            self.touched.add(name)
            return ("member", name)
        raise Refused(f"designator {parts}")

    def subscripts(self, args):
        if args is None:
            return None
        out = []
        for a in args:
            if a[0] == "range":
                if a[3] is not None:
                    raise Refused("strided section")
                out.append(("range", None if a[1] is None else self.expr(a[1]),
                            None if a[2] is None else self.expr(a[2])))
            elif a[0] == "kw":
                raise Refused(f"keyword subscript {a}")
            else:
                out.append(("index", self.expr(a)))
        return tuple(out)

    def target(self, text):
        node = F.parse_expr(text)
        if node[0] != "ref":
            raise Refused(f"assignment target {text!r}")
        parts = node[1]
        if len(parts) == 2 and parts[0] == ("noahmpio", None):
            name, args = parts[1]
            self.member_decl(name)
            self.touched.add(name)
            return ("member", name, self.subscripts(args))
        if len(parts) == 1 and parts[0][0] in self.locals:
            return ("local", parts[0][0], self.subscripts(parts[0][1]))
        raise Refused(f"assignment target {text!r}")

    def target_kind(self, t):
        return kind_code(self.member_decl(t[1])) if t[0] == "member" else self.locals[t[1]]["kind"]

    # ---------------------------------------------------------------------------- statements
    def run(self):
        ops, i = self.block(0, len(self.body))
        return ops

    def block(self, i, end):
        ops = []
        while i < end:
            op, i = self.statement(i)
            if op is not None:
                ops.append(op)
        return ops, i

    def find_end(self, i):
        """Index of the END IF closing the IF construct opened at i, and its ELSE IF / ELSE heads."""
        depth, heads = 0, []
        for j in range(i + 1, len(self.body)):
            low = self.body[j].text.lower()
            if re.match(r"^if\s*\(.*\)\s*then$", low):
                depth += 1
            elif re.match(r"^end\s*if$", low):
                if depth == 0:
                    return j, heads
                depth -= 1
            elif depth == 0 and (re.match(r"^else\s*if\s*\(.*\)\s*then$", low) or low == "else"):
                heads.append(j)
        raise Refused(f"unterminated IF at line {self.body[i].line}")

    def statement(self, i):
        st = self.body[i]
        text = st.text
        low = text.lower()
        if st.label:
            raise Refused(f"labelled statement {text!r}")
        m = re.match(r"^associate\s*\((.*)\)$", text, re.I)
        if m:
            for item in F.split_top(m.group(1)):
                name, target = [x.strip() for x in item.split("=>")]
                tm = re.fullmatch(r"noahmpio%(\w+)", target.lower())
                if not tm:
                    raise Refused(f"associate {item!r}")
                self.member_decl(tm.group(1))
                self.alias[name.lower()] = tm.group(1)
            return None, i + 1
        if re.match(r"^end\s*associate$", low):
            self.alias = {}
            return None, i + 1
        m = re.match(r"^if\s*\((.*)\)\s*then$", text, re.I)
        if m:
            end, heads = self.find_end(i)
            arms = []
            starts = [i] + heads
            for n, s in enumerate(starts):
                stop = starts[n + 1] if n + 1 < len(starts) else end
                head = self.body[s].text
                hm = re.match(r"^(?:else\s*)?if\s*\((.*)\)\s*then$", head, re.I)
                cond = self.condition(hm.group(1)) if hm else None
                body, _ = self.block(s + 1, stop)
                arms.append((cond, tuple(body)))
            return ("if", tuple(arms)), end + 1
        m = re.match(r"^if\s*\(", text, re.I)
        if m:
            close = T.matching_paren(text, text.index("("))
            cond_text, rest = text[text.index("(") + 1:close], text[close + 1:].strip()
            am = re.match(r"^\.not\.\s*allocated\s*\(\s*noahmpio%(\w+)\s*\)$", cond_text.strip(), re.I)
            if am:
                return self.allocate(am.group(1).lower(), rest), i + 1
            inner, _ = self.simple(rest)
            return ("if", ((self.condition(cond_text), (inner,)),)), i + 1
        return self.simple(text)[0], i + 1

    def condition(self, text):
        e = self.expr(F.parse_expr(text))
        if self.kind_of(e) != 3:
            raise Refused(f"non-logical condition {text!r}")
        return e

    def allocate(self, guarded: str, text: str):
        m = re.match(r"^allocate\s*\(\s*noahmpio%(\w+)\s*\((.*)\)\s*\)$", text, re.I)
        if not m or m.group(1).lower() != guarded:
            raise Refused(f"allocated({guarded}) guards {text!r}")
        d = self.member_decl(guarded)
        if not d.allocatable:
            raise Refused(f"allocate of non-allocatable {guarded}")
        bounds = []
        for b in F.split_top(m.group(2)):
            parts = F.split_top(b, ":") if ":" in b else ["1", b]
            if len(parts) != 2:
                raise Refused(f"bound {b!r}")
            lo, hi = (self.expr(F.parse_expr(x)) for x in parts)
            for e in (lo, hi):
                if self.kind_of(e) != 0:
                    raise Refused(f"non-integer bound {b!r}")
            bounds.append((lo, hi))
        if len(bounds) != len(d.dims):
            raise Refused(f"allocate {guarded} with rank {len(bounds)}, declared {len(d.dims)}")
        self.touched.add(guarded)
        return ("allocate", guarded, tuple(bounds))

    def simple(self, text):
        low = text.lower()
        m = re.match(r"^inquire\s*\((.*)\)$", text, re.I)
        if m:
            kw = self.keywords(m.group(1), positional=False)
            if set(kw) != {"file", "exist"}:
                raise Refused(f"inquire {text!r}")
            file = self.string(kw["file"])
            local = kw["exist"].lower()
            if self.locals.get(local, {}).get("kind") != 3:
                raise Refused(f"inquire exist= {local}")
            return ("inquire", file, local), None
        m = re.match(r"^open\s*\((.*)\)$", text, re.I)
        if m:
            kw = self.keywords(m.group(1), positional=True)
            if kw.pop("unit", None) != "15":
                raise Refused(f"open of a unit other than 15: {text!r}")
            fixed = {"status": "old", "form": "formatted", "action": "read"}
            for k, v in fixed.items():
                if self.string(kw.pop(k, "''")).lower() != v:
                    raise Refused(f"open {k}= in {text!r}")
            file = self.string(kw.pop("file")) if "file" in kw else None
            stat = kw.pop("iostat", "").lower()
            if kw or self.locals.get(stat, {}).get("kind") != 0:
                raise Refused(f"open {text!r}")
            return ("open", file, stat), None
        if re.fullmatch(r"close\s*\(\s*15\s*\)", low):
            return ("close",), None
        m = re.match(r"^read\s*\(\s*15\s*,\s*(\w+)\s*\)$", text, re.I)
        if m:
            group = m.group(1).lower()
            if group not in self.namelists:
                raise Refused(f"read of {group}, which is not a namelist group")
            return ("read", group), None
        if re.match(r"^write\s*\(\s*\*\s*,", low):
            return ("write", text), None
        m = re.match(r"^stop\s+(.*)$", text, re.I)
        if m:
            return ("stop", self.string(m.group(1))), None
        eq = F.find_assign(text)
        if eq > 0:
            return self.assign(text[:eq].strip(), text[eq + 1:].strip()), None
        raise Refused(f"statement {text!r}")

    def keywords(self, text, positional):
        out = {}
        for n, item in enumerate(F.split_top(text)):
            eq = F.find_assign(item)
            if eq < 0:
                if positional and n == 0:
                    out["unit"] = item.strip()
                    continue
                raise Refused(f"positional specifier {item!r}")
            out[item[:eq].strip().lower()] = item[eq + 1:].strip()
        return out

    @staticmethod
    def string(text):
        m = re.fullmatch(r"\s*(['\"])(.*)\1\s*", text)
        if not m:
            raise Refused(f"expected a string literal, got {text!r}")
        return m.group(2)

    def assign(self, lhs, rhs):
        t = self.target(lhs)
        value = self.expr(F.parse_expr(rhs))
        tk = self.target_kind(t)
        if value[0] == "int":
            value = const_to(value[1], "int", tk)
        elif value[0] == "real":
            value = const_to(Fraction(value[2]), _KIND_NAME[value[1]], tk)
        elif value[0] == "bool":
            value = const_to(value[1], "bool", tk)
        else:
            vk = self.kind_of(value)
            if vk != tk:
                raise Refused(f"{lhs} = {rhs}: kind {vk} into kind {tk}")
            if value[0] not in ("member", "local"):
                raise Refused(f"{lhs} = {rhs}: only constants and variables are assigned here")
        return ("assign", t, value)


MPAS_INIT = "src/core_atmosphere/physics/mpas_atmphys_lsm_noahmpinit.F"


def mpas_presets(root: Path) -> tuple[str, ...]:
    """The NoahmpIO members init_lsm_noahmp sets before NoahmpReadTable: noahmp_read_dimensions's and
    noahmp_read_namelist's ``mpas_noahmp%x = ...`` and its own ``mpas_noahmp%llanduse = mminlu``."""
    text = (root / MPAS_INIT).read_text()
    out = []
    for sub in ("noahmp_read_dimensions", "noahmp_read_namelist", "init_lsm_noahmp"):
        m = re.search(rf"^\s*subroutine\s+{sub}\b(.*?)^\s*end\s+subroutine\s+{sub}\b", text, re.I | re.M | re.S)
        if not m:
            raise Refused(f"{MPAS_INIT}: no subroutine {sub}")
        body = m.group(1)
        if sub == "init_lsm_noahmp":
            body = body[:body.lower().index("call noahmpreadtable")]
        for line in body.splitlines():
            line = line.split("!")[0]
            am = re.match(r"^\s*mpas_noahmp%(\w+)\s*=(?!=)", line, re.I)
            if am:
                out.append(am.group(1).lower())
    if len(set(out)) != len(out):
        raise Refused(f"{MPAS_INIT}: a member set twice: {out}")
    return tuple(out)


def generate(root: Path) -> str:
    program = T.Program(root)
    info = program.types[IO_TYPE]
    members = info.members
    base = root / T.NOAHMP / DRIVERS
    routines, locals_, namelists, touched, params, sources = {}, {}, {}, set(), {}, {}
    for fname, rname in ROUTINES:
        path = base / fname
        sources[f"{T.NOAHMP}/{DRIVERS}/{fname}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        sources[MPAS_INIT] = hashlib.sha256((root / MPAS_INIT).read_bytes()).hexdigest()
        r = program.routines[rname]
        rd = Reader(program, r, members)
        routines[rname] = tuple(rd.run())
        for name, spec in rd.locals.items():
            locals_[f"{rname}.{name}"] = spec
        for g, names in rd.namelists.items():
            namelists[g] = (rname, tuple(names))
        touched |= rd.touched
        for name, (v, k) in rd.local_params.items():
            params[f"{rname}.{name}"] = int(v) if k == "int" else float(Fraction(v))
    preset = mpas_presets(root)
    for name in preset:
        if name not in members:
            raise Refused(f"init_lsm_noahmp sets NoahmpIO%{name}, which NoahmpIO_type does not have")
    static = {}
    for d in info.td.members:
        if d.init is None:
            continue
        if d.dims or d.allocatable or d.pointer:
            raise Refused(f"NoahmpIO%{d.name}: initialised array")
        code = kind_code(d)
        if code == 4:
            static[d.name] = ("str", Reader.string(d.init))
        else:
            static[d.name] = const_to(*T.ConstFolder(program, "noahmpiovartype").const(F.parse_expr(d.init)), code)
    io_members = {}
    for name in sorted(touched | set(preset)):
        d = members[name]
        code = kind_code(d)
        charlen = int(d.charlen) if code == 4 else None
        io_members[name] = (code, len(d.dims) if d.dims else 0, charlen)
    out = [
        "# WOOF-OPTIN: noahmp-v5",
        '"""Generated by optional/noahmp_v5/tools/translate_init.py from MPAS-Model',
        f'{T.MPAS_COMMIT} (UCAR\'s Noah-MP terms, ../../LICENSE).',
        "",
        "Do not edit: regenerate.  The operations of NoahmpIOVarInitDefault and NoahmpReadTable in source order",
        "(the format is in translate_init.py's docstring); woof_noahmp_v5/host_init.py executes them.",
        '"""',
        "",
        f"MPAS_COMMIT = {T.MPAS_COMMIT!r}",
        "#: sha256 of the transcribed sources",
        "SOURCES = " + pprint.pformat(sources, width=118, sort_dicts=True),
        "#: NoahmpIO_type's default initialisers (its static storage starts there; every other scalar at 0)",
        "STATIC = " + pprint.pformat(static, width=118, sort_dicts=True),
        "#: the routines' own PARAMETERs, folded (routine.name -> value)",
        "PARAMETERS = " + pprint.pformat(params, width=118, sort_dicts=True),
        "#: NoahmpIO members MPAS's init_lsm_noahmp sets before NoahmpIOVarInitDefault / NoahmpReadTable, in order",
        "PRESET = " + pprint.pformat(preset, width=118, compact=True),
        "#: NoahmpIO members named: name -> (kind, rank, character length)",
        "MEMBERS = " + pprint.pformat(io_members, width=118, sort_dicts=True),
        "#: locals: routine.name -> kind, dims ((lo, hi), ...) or None, character length, initial value",
        "LOCALS = " + pprint.pformat(locals_, width=118, sort_dicts=True),
        "#: NAMELIST groups: group -> (routine, (local, ...)) in the group's order",
        "NAMELISTS = " + pprint.pformat(namelists, width=118, sort_dicts=True),
        "#: the operations, routine by routine",
        "ROUTINES = " + pprint.pformat(routines, width=118, sort_dicts=False),
    ]
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    root, out = Path(argv[1]), Path(argv[2])
    text = generate(root)
    if "--check" in argv:
        if not out.exists() or out.read_text() != text:
            print(f"{out} differs from a fresh generation", file=sys.stderr)
            return 1
        return 0
    out.write_text(text)
    print(f"{out}: {len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
