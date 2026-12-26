# WOOF-OPTIN: noahmp-v5
"""Reading Noah-MP v5.0's Fortran: statements, expressions, modules, routines and derived types.

Part of the opt-in under UCAR's Noah-MP terms (../LICENSE): it is written for, and reads, the MPAS-Model v8.4.2
physics_noahmp tree (MPAS-Dev/MPAS-Model f34984b2c89353cf31c235b08d3b4acd96b37bb3).  The tree is preprocessed
as MPAS builds it (``cpp -P -traditional -Dmpas -DSINGLE_PRECISION``), split into statements, and parsed into
plain tuples; ``translate.py`` turns them into CUDA C++.  Anything outside the subset Noah-MP uses is refused by
name, never guessed.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

DEFINES = ("-Dmpas", "-DSINGLE_PRECISION")


def preprocess(path: Path) -> str:
    return subprocess.run(["cpp", "-P", "-traditional", *DEFINES, str(path)], check=True,
                          capture_output=True, text=True).stdout


# ------------------------------------------------------------------------------------------------ statements
def _strip_comment(line: str) -> str:
    out, quote = [], None
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "!":
            break
        out.append(ch)
    return "".join(out).rstrip()


def _split_semicolons(text: str) -> list[str]:
    parts, cur, quote = [], [], None
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        if ch == ";":
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


@dataclass
class Stmt:
    line: int
    text: str
    label: str | None = None


def statements(text: str) -> list[Stmt]:
    """Free-form statements: comments dropped, & continuations joined, ; split, labels taken."""
    out: list[Stmt] = []
    pending, start = "", 0
    for n, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        if pending and line.startswith("&"):
            line = line[1:].lstrip()
        if line.endswith("&"):
            if not pending:
                start = n
            pending += line[:-1] + " "
            continue
        full = (pending + line) if pending else line
        first = start if pending else n
        pending = ""
        for piece in _split_semicolons(full):
            label = None
            m = re.match(r"(\d+)\s+(.*)$", piece)
            if m:
                label, piece = m.group(1), m.group(2)
            out.append(Stmt(first, piece, label))
    if pending:
        raise SyntaxError("unterminated continuation at end of file")
    return out


# ------------------------------------------------------------------------------------------------ expressions
TOKEN = re.compile(r"""\s*(?:
    (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][+-]?\d+)?(?:_\w+)?(?![A-Za-z]))
  | (?P<dotop>\.(?:and|or|not|eqv|neqv|true|false|gt|ge|lt|le|eq|ne)\.)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<op>\(/|/\)|\*\*|>=|<=|==|/=|//|=>|[-+*/(),<>:=%])
  | (?P<str>'[^']*'|"[^"]*")
)""", re.X | re.I)

_DOTOPS = {".gt.": ">", ".ge.": ">=", ".lt.": "<", ".le.": "<=", ".eq.": "==", ".ne.": "/=",
           ".and.": ".and.", ".or.": ".or.", ".not.": ".not.", ".eqv.": ".eqv.", ".neqv.": ".neqv.",
           ".true.": ".true.", ".false.": ".false."}


def tokenize(text: str):
    pos, out = 0, []
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise SyntaxError(f"cannot tokenize {text[pos:]!r} in {text!r}")
        pos = m.end()
        kind = m.lastgroup
        value = m.group(kind)
        if kind == "dotop":
            value = _DOTOPS[value.lower()]
            kind = "lit" if value in (".true.", ".false.") else "op"
        elif kind in ("name", "num"):
            value = value.lower()
        out.append((kind, value))
    return out


class Parser:
    """Fortran expressions as tuples:

    ('num', text) ('bool', v) ('str', s) ('neg', a) ('not', a) ('bin', op, a, b) ('pow', a, b)
    ('cmp', op, a, b) ('log', op, a, b) ('ctor', [items]) ('range', lo, hi, stride) ('kw', name, value)
    ('ref', [(name, args_or_None), ...])   -- a designator: a%b(i)%c ...
    """

    def __init__(self, text):
        self.t, self.i = tokenize(text), 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if value is not None and tok[1] != value:
            raise SyntaxError(f"expected {value!r}, got {tok!r} in {self.t}")
        self.i += 1
        return tok

    def done(self):
        return self.i >= len(self.t)

    def logical(self):
        node = self.disj()
        while self.peek()[1] in (".eqv.", ".neqv."):
            op = self.take()[1]
            node = ("log", op, node, self.disj())
        return node

    def disj(self):
        node = self.conj()
        while self.peek()[1] == ".or.":
            self.take()
            node = ("log", ".or.", node, self.conj())
        return node

    def conj(self):
        node = self.neg()
        while self.peek()[1] == ".and.":
            self.take()
            node = ("log", ".and.", node, self.neg())
        return node

    def neg(self):
        if self.peek()[1] == ".not.":
            self.take()
            return ("not", self.neg())
        return self.rel()

    def rel(self):
        left = self.concat()
        if self.peek()[1] in (">=", "<=", "==", "/=", "<", ">"):
            op = self.take()[1]
            return ("cmp", op, left, self.concat())
        return left

    def concat(self):
        node = self.expr()
        while self.peek()[1] == "//":
            self.take()
            node = ("bin", "//", node, self.expr())
        return node

    def expr(self):
        if self.peek()[1] in ("+", "-"):
            sign = self.take()[1]
            node = self.term()
            if sign == "-":
                node = ("neg", node)
        else:
            node = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            node = ("bin", op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek()[1] in ("*", "/"):
            op = self.take()[1]
            node = ("bin", op, node, self.factor())
        return node

    def factor(self):
        base = self.primary()
        if self.peek()[1] == "**":
            self.take()
            if self.peek()[1] in ("-", "+"):
                sign = self.take()[1]
                rhs = self.factor()
                return ("pow", base, ("neg", rhs) if sign == "-" else rhs)
            return ("pow", base, self.factor())
        return base

    def primary(self):
        kind, value = self.take()
        if kind == "num":
            return ("num", value)
        if kind == "lit":
            return ("bool", value == ".true.")
        if kind == "str":
            return ("str", value[1:-1])
        if value == "(":
            node = self.logical()
            self.take(")")
            return node
        if kind == "name":
            parts = [(value, self._args())]
            while self.peek()[1] == "%":
                self.take("%")
                k, name = self.take()
                if k != "name":
                    raise SyntaxError(f"component name expected in {self.t}")
                parts.append((name, self._args()))
            return ("ref", parts)
        if value == "(/":
            items = [self.logical()]
            while self.peek()[1] == ",":
                self.take(",")
                items.append(self.logical())
            self.take("/)")
            return ("ctor", items)
        raise SyntaxError(f"unexpected {value!r} in {self.t}")

    def _args(self):
        if self.peek()[1] != "(":
            return None
        self.take("(")
        args = []
        if self.peek()[1] != ")":
            args.append(self.subscript())
            while self.peek()[1] == ",":
                self.take(",")
                args.append(self.subscript())
        self.take(")")
        return args

    def subscript(self):
        if self.peek()[0] == "name" and self.peek(1)[1] == "=":
            name = self.take()[1]
            self.take("=")
            return ("kw", name, self.logical())
        lo = None if self.peek()[1] == ":" else self.logical()
        if self.peek()[1] != ":":
            return lo
        self.take(":")
        hi = None if self.peek()[1] in (":", ",", ")") else self.logical()
        st = None
        if self.peek()[1] == ":":
            self.take(":")
            st = self.logical()
        return ("range", lo, hi, st)


def parse_expr(text: str):
    p = Parser(text)
    node = p.logical()
    if not p.done():
        raise SyntaxError(f"trailing tokens in {text!r}")
    return node


def split_top(text: str, sep: str = ",") -> list[str]:
    """Split on ``sep`` outside parentheses and strings."""
    out, depth, cur, quote = [], 0, [], None
    for ch in text:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def find_assign(text: str) -> int:
    """Index of the top-level '=' of an assignment (not ==, <=, >=, /=, =>), or -1."""
    depth, quote = 0, None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "=" and depth == 0:
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if prev in "=<>/" or nxt in "=>":
                continue
            return i
    return -1


# ------------------------------------------------------------------------------------------------ declarations
@dataclass
class Decl:
    name: str
    base: str                      # real | integer | logical | character | type
    kind: int | None = None        # 4 or 8 for real (None = default real, kind 4)
    typename: str | None = None    # for type(...)
    dims: list | None = None       # list of (lo_text, hi_text) or ':' for deferred
    allocatable: bool = False
    pointer: bool = False
    parameter: bool = False
    intent: str | None = None
    optional: bool = False
    init: str | None = None        # initialisation text
    charlen: str | None = None
    save: bool = False


_TYPE_HEAD = re.compile(r"^(real|integer|logical|character|type|double\s+precision)\b", re.I)


def _parse_dims(text: str):
    out = []
    for d in split_top(text):
        if d.strip() == ":":
            out.append(":")
        elif ":" in d and d.count(":") == 1 and "(" not in d.split(":")[0][-1:]:
            lo, hi = d.split(":", 1)
            out.append((lo.strip(), hi.strip()))
        else:
            parts = split_top(d, ":")
            if len(parts) == 2:
                out.append((parts[0], parts[1]))
            else:
                out.append(("1", d.strip()))
    return out


def is_declaration(text: str) -> bool:
    if not _TYPE_HEAD.match(text):
        return False
    low = text.lower()
    if re.match(r"^(real|integer|logical|character|type)\s*(\(.*?\))?\s*function\b", low):
        return False
    if low.startswith("type") and ("::" not in low) and re.match(r"^type\s*[,:]|^type\s+\w+\s*$", low):
        return False  # a derived-type definition head, not a declaration
    return True


def parse_declaration(text: str) -> list[Decl]:
    if "::" in text:
        head, tail = text.split("::", 1)
    else:
        m = re.match(r"^(real|integer|logical|character|double\s+precision)(\s*\*\s*\d+|\s*\([^)]*\))?\s*(.*)$",
                     text, re.I)
        if not m:
            raise SyntaxError(f"declaration {text!r}")
        head, tail = text[:len(text) - len(m.group(3))], m.group(3)
    attrs = split_top(head)
    first = attrs[0].strip()
    m = re.match(r"^(real|integer|logical|character|type|double\s+precision)\s*(?:\((.*)\)|\*\s*(\d+))?$", first, re.I)
    if not m:
        raise SyntaxError(f"type spec {first!r}")
    base = m.group(1).lower()
    spec = (m.group(2) or "").strip()
    kind, typename, charlen = None, None, None
    if base == "double precision":
        base, kind = "real", 8
    elif base == "type":
        typename = spec.lower()
    elif base == "character":
        lm = re.match(r"(?:len\s*=\s*)?(\*|\w+)", spec, re.I)
        charlen = lm.group(1) if lm else "1"
    elif spec or m.group(3):
        value = (spec or m.group(3)).lower().replace(" ", "")
        value = value.split("=", 1)[1] if value.startswith("kind=") else value
        kind = {"kind_noahmp": 4, "4": 4, "8": 8, "rkind": 4, "r8": 8}.get(value)
        if kind is None and base == "real":
            raise SyntaxError(f"real kind {value!r} in {text!r}")
    common = dict(base=base, kind=kind, typename=typename, charlen=charlen)
    dims = None
    flags = dict(allocatable=False, pointer=False, parameter=False, intent=None, optional=False, save=False)
    for attr in attrs[1:]:
        a = attr.strip().lower()
        if a.startswith("dimension"):
            dims = _parse_dims(attr[attr.index("(") + 1:attr.rindex(")")])
        elif a == "allocatable":
            flags["allocatable"] = True
        elif a == "pointer":
            flags["pointer"] = True
        elif a == "parameter":
            flags["parameter"] = True
        elif a.startswith("intent"):
            flags["intent"] = a[a.index("(") + 1:a.rindex(")")].replace(" ", "")
        elif a == "optional":
            flags["optional"] = True
        elif a == "save":
            flags["save"] = True
        elif a in ("public", "private", "target", "contiguous"):
            pass
        else:
            raise SyntaxError(f"attribute {attr!r} in {text!r}")
    out = []
    for item in split_top(tail):
        init = None
        eq = find_assign(item)
        if eq >= 0:
            item, init = item[:eq].strip(), item[eq + 1:].strip()
        elif "=>" in item:
            item, init = item.split("=>", 1)
            item, init = item.strip(), "null"
        m = re.match(r"^(\w+)\s*(\((.*)\))?\s*(\*\s*\w+)?$", item)
        if not m:
            raise SyntaxError(f"entity {item!r} in {text!r}")
        d = Decl(name=m.group(1).lower(), dims=_parse_dims(m.group(3)) if m.group(3) else dims,
                 init=init, **common, **flags)
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------ program units
@dataclass
class TypeDef:
    name: str
    members: list[Decl] = field(default_factory=list)


@dataclass
class Routine:
    module: str
    name: str
    kind: str                      # subroutine | function
    args: list[str]
    result: str | None
    prefix: str | None             # function type prefix
    decls: dict[str, Decl] = field(default_factory=dict)
    statement_functions: dict = field(default_factory=dict)
    body: list[Stmt] = field(default_factory=list)
    uses: list[tuple[str, list | None]] = field(default_factory=list)
    line: int = 0


@dataclass
class Module:
    name: str
    path: str
    uses: list[tuple[str, list | None]] = field(default_factory=list)
    decls: dict[str, Decl] = field(default_factory=dict)
    types: dict[str, TypeDef] = field(default_factory=dict)
    routines: dict[str, Routine] = field(default_factory=dict)
    interfaces: dict[str, list[str]] = field(default_factory=dict)


_SKIP_SPEC = re.compile(r"^(implicit\s+none|private|public|save)\b(\s*::.*|\s+\w.*)?$", re.I)


def _use(text: str):
    m = re.match(r"^use\s+(\w+)\s*(?:,\s*only\s*:\s*(.*))?$", text, re.I)
    if not m:
        raise SyntaxError(f"use {text!r}")
    only = None
    if m.group(2) is not None:
        only = [x.strip().lower().split("=>")[-1].strip() for x in split_top(m.group(2)) if x.strip()]
    return m.group(1).lower(), only


_ROUTINE = re.compile(r"^(?:(recursive|pure|elemental)\s+)?(?:(real(?:\s*\([^)]*\))?|integer|logical)\s+)?"
                      r"(subroutine|function)\s+(\w+)\s*(?:\(([^)]*)\))?\s*(?:result\s*\(\s*(\w+)\s*\))?$", re.I)


def parse_module(path: Path, text: str | None = None) -> Module:
    text = preprocess(path) if text is None else text
    stmts = statements(text)
    mod: Module | None = None
    i = 0
    while i < len(stmts):
        s = stmts[i]
        low = s.text.lower()
        if mod is None:
            m = re.match(r"^module\s+(\w+)$", low)
            if not m:
                raise SyntaxError(f"{path}:{s.line}: expected a module, got {s.text!r}")
            mod = Module(m.group(1), str(path))
            i += 1
            continue
        if low.startswith("use "):
            mod.uses.append(_use(s.text))
        elif _SKIP_SPEC.match(low):
            pass
        elif low == "contains":
            pass
        elif re.match(r"^end\s*module\b", low):
            break
        elif re.match(r"^interface\b", low):
            name = low.split()[1] if len(low.split()) > 1 else None
            procs = []
            i += 1
            while not re.match(r"^end\s*interface\b", stmts[i].text.lower()):
                pm = re.match(r"^module\s+procedure\s+(.*)$", stmts[i].text, re.I)
                if pm:
                    procs += [x.strip().lower() for x in pm.group(1).split(",")]
                i += 1
            if name:
                mod.interfaces[name] = procs
        elif re.match(r"^type\s*(?:,\s*public\s*)?(?:::)?\s*\w+\s*$", low) and not low.startswith("type("):
            name = re.sub(r"^type\s*(?:,\s*public\s*)?(?:::)?\s*", "", low).strip()
            td = TypeDef(name)
            i += 1
            while not re.match(r"^end\s*type\b", stmts[i].text.lower()):
                td.members += parse_declaration(stmts[i].text)
                i += 1
            mod.types[name] = td
        elif _ROUTINE.match(s.text):
            routine, i = _parse_routine(mod, stmts, i, path)
            mod.routines[routine.name] = routine
            continue
        elif is_declaration(s.text):
            for d in parse_declaration(s.text):
                mod.decls[d.name] = d
        else:
            raise SyntaxError(f"{path}:{s.line}: module statement {s.text!r}")
        i += 1
    if mod is None:
        raise SyntaxError(f"{path}: no module")
    return mod


def _parse_routine(mod: Module, stmts: list[Stmt], i: int, path: Path):
    s = stmts[i]
    m = _ROUTINE.match(s.text)
    prefix = m.group(2).lower().replace(" ", "") if m.group(2) else None
    args = [a.strip().lower() for a in (m.group(5) or "").split(",") if a.strip()]
    r = Routine(mod.name, m.group(4).lower(), m.group(3).lower(), args, (m.group(6) or "").lower() or None,
                prefix, line=s.line)
    i += 1
    in_spec = True
    depth = 0
    while i < len(stmts):
        st = stmts[i]
        low = st.text.lower()
        if re.match(rf"^end\s*(subroutine|function)\b", low) and depth == 0:
            return r, i + 1
        if low == "end" and depth == 0:
            return r, i + 1
        if in_spec:
            if low.startswith("use "):
                r.uses.append(_use(st.text))
                i += 1
                continue
            if _SKIP_SPEC.match(low):
                i += 1
                continue
            if is_declaration(st.text):
                for d in parse_declaration(st.text):
                    r.decls[d.name] = d
                i += 1
                continue
            sf = re.match(r"^(\w+)\s*\(([\w\s,]*)\)\s*=(?!=)(.*)$", st.text)
            if sf and sf.group(1).lower() in r.decls and not r.decls[sf.group(1).lower()].dims:
                r.statement_functions[sf.group(1).lower()] = (
                    [a.strip().lower() for a in sf.group(2).split(",")], parse_expr(sf.group(3)))
                i += 1
                continue
            in_spec = False
        r.body.append(st)
        i += 1
    raise SyntaxError(f"{path}: routine {r.name} has no end")
