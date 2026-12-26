# WOOF-OPTIN: noahmp-v5
"""The NoahmpIO state MPAS's init_lsm_noahmp builds before NoahmpInitMain, word for word, on the host.

UCAR's Noah-MP terms govern this module (../LICENSE), not the Apache License 2.0.

MPAS (mpas_atmphys_lsm_noahmpinit.F) sets its=1, ite=nCellsSolve, kts=1, kte=nVertLevels, nsoil and nsnow
(noahmp_read_dimensions) and the 23 iopt_* switches (noahmp_read_namelist), calls NoahmpIOVarInitDefault, sets
llanduse = mminlu, and calls NoahmpReadTable, which reads NoahmpTable.TBL's NAMELIST groups.  :func:`default_state`
executes those two routines from kernels/noahmp_v5_init.py (generated from the pinned Fortran by
tools/translate_init.py) and reads data/NoahmpTable.TBL (upstream's, byte for byte) with gfortran's NAMELIST
semantics, so it needs neither the MPAS tree nor a Fortran compiler.  Graded against gfortran word for word
(oracle/oracle.F90 mode ``default``; tests/test_noahmp_v5_host_init.py).

Two things the Fortran leaves undefined, which this refuses rather than invents (see :func:`default_state`):
a NAMELIST local that the table never sets but the routine copies into NoahmpIO (NoahmpTable.TBL's crop group
has no IRRI, so NoahmpIO%IRRI_TABLE = IRRI copies a stack local), and words of an array the routines allocate
but never assign (their contents are whatever ALLOCATE's memory held).
"""
from __future__ import annotations

import hashlib
import importlib.util
import re
from fractions import Fraction
from pathlib import Path
from typing import Mapping

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "NoahmpTable.TBL"
#: sha256 of physics_noahmp/parameters/NoahmpTable.TBL at the pin, which data/NoahmpTable.TBL is byte for byte
TABLE_SHA256 = "1745397701c2bcea200a34f7add4dbf6c3be9bf79ffa0f4ab102f20abfbc16f0"
#: the file name NoahmpReadTable opens (and INQUIREs)
TABLE_NAME = "NoahmpTable.TBL"

DTYPE = {0: np.int32, 1: np.float32, 2: np.float64, 3: np.int32}


class Member:
    """One NoahmpIO member as oracle/dump.py's Member: kind 0 integer, 1 real(4), 2 real(8), 3 logical(4),
    4 character; ``lb`` the Fortran lower bounds; ``value`` a Fortran-order array (a numpy scalar for a scalar,
    bytes for a character); ``clen`` the character length."""
    __slots__ = ("name", "kind", "lb", "value", "clen")

    def __init__(self, name, kind, lb, value, clen=0):
        self.name, self.kind, self.lb, self.value, self.clen = name, kind, lb, value, clen

    def __repr__(self):
        return f"Member({self.name!r}, kind={self.kind}, lb={self.lb}, shape={np.shape(self.value)})"


class Undefined(RuntimeError):
    """The Fortran would leave a NoahmpIO word undefined (named)."""


def _load_ops():
    spec = importlib.util.spec_from_file_location("woof_noahmp_v5_init_data", HERE / "kernels" / "noahmp_v5_init.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_OPS = None


def ops():
    global _OPS
    if _OPS is None:
        _OPS = _load_ops()
    return _OPS


# ------------------------------------------------------------------------------------------------ binary32
def decimal_to_float32(text: str) -> np.float32:
    """A Fortran real literal (decimal, E or D exponent) correctly rounded to binary32, ties to even.

    gfortran's list-directed and NAMELIST input converts a real(4) with strtof (libgfortran read.c convert_real),
    which rounds the exact decimal once, to binary32.  float(text) then float32 would round twice (to binary64,
    then to binary32) and can differ when the binary64 rounding lands exactly on a binary32 halfway point; so the
    decimal is taken exactly as a Fraction and rounded once here."""
    m = re.fullmatch(r"([+-]?)(\d*)(?:\.(\d*))?(?:[EeDd]([+-]?\d+))?", text)
    if not m or not (m.group(2) or m.group(3)):
        raise ValueError(f"not a Fortran real: {text!r}")
    sign, whole, frac, exp = m.group(1), m.group(2) or "", m.group(3) or "", int(m.group(4) or 0)
    value = Fraction(int(whole + frac or "0")) * Fraction(10) ** (exp - len(frac))
    neg = sign == "-"
    if value == 0:
        return np.float32(-0.0) if neg else np.float32(0.0)
    # binary32: 24-bit significand, normal exponents -126..127, subnormals down to 2**-149
    e = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** e > value:
        e -= 1
    e = max(e, -126)
    scale = Fraction(2) ** (23 - e)
    q = value * scale
    n, rem = divmod(q.numerator, q.denominator)
    rem = Fraction(rem, q.denominator)
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and n % 2):
        n += 1
    result = Fraction(n) / scale
    if result >= Fraction(2) ** 128:
        raise OverflowError(f"{text!r} overflows real(4)")
    f = float(result)          # exact: every binary32 value is a binary64 value
    return np.float32(-f if neg else f)


# ------------------------------------------------------------------------------------------------ NAMELIST
class _Var:
    """A local variable's words and which of them are defined."""
    __slots__ = ("name", "kind", "dims", "charlen", "value", "defined")

    def __init__(self, name, spec):
        self.name, self.kind, self.dims, self.charlen = name, spec["kind"], spec["dims"], spec["charlen"]
        if self.kind == 4:
            self.value = bytearray(b" " * self.charlen)
            self.defined = np.zeros((), bool)
        else:
            shape = tuple(hi - lo + 1 for lo, hi in self.dims) if self.dims else ()
            self.value = np.zeros(shape, DTYPE[self.kind], order="F")
            self.defined = np.zeros(shape, bool, order="F")
        if spec["init"] is not None:
            _store_scalar(self, spec["init"])

    @property
    def lb(self):
        return [lo for lo, _ in self.dims] if self.dims else []


def _store_scalar(var, const):
    if var.kind == 4 or var.dims:
        raise Undefined(f"{var.name}: only scalar numeric initialisers are supported")
    var.value[...] = const[2] if const[0] == "real" else int(const[1])
    var.defined[...] = True


class NamelistError(ValueError):
    pass


_SEPARATORS = "/,\n \t;\r"


class NamelistFile:
    """A formatted sequential file read by READ(unit, nml): gfortran's semantics for what this table uses.

    Finding a group is libgfortran's find_nml_name: characters are skipped until '&' or '$'; '!' skips the rest
    of its line; the group name then matches case-insensitively and must be followed by a separator.  Inside a
    group: ``name = v1, v2, ...`` (blanks, commas and line ends separate; ``!`` comments; ``r*v`` repeats and
    ``r*`` / empty-between-commas null values, which leave their element unchanged), quoted character values
    (doubled quotes escape), integers, reals (decimal_to_float32), logicals (T/F/.true./.false.), and ``/`` ends
    the group.  Array elements are filled in array element order from the first; the rest keep their values.
    A subscripted name, an object not in the group, too many values or a malformed value raise, as gfortran's
    read would fail."""

    def __init__(self, text: str):
        self.text, self.pos = text, 0

    def _next(self):
        if self.pos >= len(self.text):
            return None
        c = self.text[self.pos]
        self.pos += 1
        return c

    def _eat_line(self):
        nl = self.text.find("\n", self.pos)
        self.pos = len(self.text) if nl < 0 else nl + 1

    def find(self, group: str):
        while True:
            c = self._next()
            if c is None:
                raise NamelistError(f"end of file before &{group}")
            if c == "!":
                self._eat_line()
                continue
            if c not in "&$":
                continue
            ok = True
            for ch in group:
                d = self._next()
                if d is None:
                    raise NamelistError(f"end of file before &{group}")
                if d.lower() != ch.lower():
                    ok = False
                    break
            if not ok:
                continue
            d = self._next()
            if d is None or d in _SEPARATORS or d == "!":
                if d == "!":
                    self.pos -= 1
                return
            self.pos -= 1

    def _skip_blank(self):
        """Blanks, line ends and comments; returns the next significant character (not consumed)."""
        while self.pos < len(self.text):
            c = self.text[self.pos]
            if c in " \t\r\n":
                self.pos += 1
            elif c == "!":
                self._eat_line()
            else:
                return c
        return None

    def _name_follows(self) -> bool:
        m = re.compile(r"[A-Za-z]\w*").match(self.text, self.pos)
        if not m:
            return False
        rest = re.compile(r"[ \t]*([=(])").match(self.text, m.end())
        return rest is not None

    def read(self, group: str, variables: dict[str, _Var]):
        self.find(group)
        while True:
            c = self._skip_blank()
            if c is None:
                raise NamelistError(f"end of file inside &{group}")
            if c == "/":
                self.pos += 1
                return
            if c == ",":
                self.pos += 1
                continue
            m = re.compile(r"[A-Za-z]\w*").match(self.text, self.pos)
            if not m:
                raise NamelistError(f"&{group}: expected an object name at {self.text[self.pos:self.pos + 40]!r}")
            name = m.group(0).lower()
            self.pos = m.end()
            c = self._skip_blank()
            if c == "(":
                raise NamelistError(f"&{group}: subscripted object {name}(...) is not supported")
            if c != "=":
                raise NamelistError(f"&{group}: expected '=' after {name}")
            self.pos += 1
            if name not in variables:
                raise NamelistError(f"&{group}: cannot match namelist object name {name}")
            self._values(group, variables[name])

    def _values(self, group, var: _Var):
        items = []                      # value text, or None for a null value
        need_value = True               # after '=' or a comma, an empty slot is a null value
        while True:
            c = self._skip_blank()
            if c is None or c == "/" or (c.isalpha() and self._name_follows()):
                break
            if c == ",":
                self.pos += 1
                if need_value:
                    items.append(None)
                need_value = True
                continue
            count = 1
            rm = re.compile(r"(\d+)\*").match(self.text, self.pos)
            if rm:                                  # r*c (r copies of c) or r* (r null values)
                count = int(rm.group(1))
                if count == 0:
                    raise NamelistError(f"&{group}: zero repeat count for {var.name}")
                self.pos = rm.end()
            c = self.text[self.pos] if self.pos < len(self.text) else ""
            if c and c in "'\"":
                items += [("str", self._quoted(c))] * count
            elif rm and (c == "" or c in _SEPARATORS or c == "!"):
                items += [None] * count
            else:
                m = re.compile(r"[^\s,/!]+").match(self.text, self.pos)
                self.pos = m.end()
                items += [m.group(0)] * count
            need_value = False
            # a value ends at a separator; a following comma belongs to it
            c = self._skip_blank()
            if c == ",":
                self.pos += 1
                need_value = True
        size = 1 if var.kind == 4 else var.value.size
        if len(items) > size:
            raise NamelistError(f"&{group}: {len(items)} values for {var.name} of {size} elements")
        for k, item in enumerate(items):
            if item is None:
                continue        # a null value leaves its element as it was
            if var.kind == 4:
                if not (isinstance(item, tuple) and item[0] == "str"):
                    raise NamelistError(f"&{group}: undelimited character value for {var.name}: {item!r}")
                raw = item[1].encode()[:var.charlen]
                var.value[:] = raw + b" " * (var.charlen - len(raw))
                var.defined[...] = True
                continue
            if isinstance(item, tuple):
                raise NamelistError(f"&{group}: character value for {var.name}")
            at = np.unravel_index(k, var.value.shape, order="F")      # array element order
            var.value[at] = self._convert(group, var, item)
            var.defined[at] = True

    def _quoted(self, quote):
        assert self.text[self.pos] == quote
        self.pos += 1
        out = []
        while True:
            if self.pos >= len(self.text):
                raise NamelistError("unterminated character value")
            c = self.text[self.pos]
            self.pos += 1
            if c == quote:
                if self.pos < len(self.text) and self.text[self.pos] == quote:
                    out.append(quote)
                    self.pos += 1
                    continue
                return "".join(out)
            if c == "\n":
                continue        # a character value continues across records without the line end
            out.append(c)

    @staticmethod
    def _convert(group, var, tok):
        if var.kind == 0:
            if not re.fullmatch(r"[+-]?\d+", tok):
                raise NamelistError(f"&{group}: bad integer {tok!r} for {var.name}")
            v = int(tok)
            if not -2 ** 31 <= v < 2 ** 31:
                raise NamelistError(f"&{group}: integer overflow {tok!r} for {var.name}")
            return v
        if var.kind == 1:
            try:
                return decimal_to_float32(tok)
            except ValueError:
                raise NamelistError(f"&{group}: bad real {tok!r} for {var.name}") from None
        if var.kind == 3:
            m = re.fullmatch(r"\.?([TtFf])\w*\.?", tok)
            if not m:
                raise NamelistError(f"&{group}: bad logical {tok!r} for {var.name}")
            return 1 if m.group(1) in "Tt" else 0
        raise NamelistError(f"&{group}: {var.name} of kind {var.kind} is not supported")


# ------------------------------------------------------------------------------------------------ the state
class _Array:
    """A NoahmpIO member's words and which are defined."""
    __slots__ = ("kind", "lb", "value", "defined", "clen")

    def __init__(self, kind, lb, shape, clen=0):
        self.kind, self.lb, self.clen = kind, list(lb), clen
        if kind == 4:
            self.value = bytearray(b" " * clen)
            self.defined = np.zeros((), bool)
        else:
            self.value = np.zeros(shape, DTYPE[kind], order="F")
            self.defined = np.zeros(shape, bool, order="F")


class _Machine:
    def __init__(self, data, table_text: str | None, table_exists: bool, undefined_locals: Mapping):
        self.data = data
        self.members: dict[str, _Array] = {}
        self.allocated: set[str] = set()
        self.read_members: set[str] = set()
        self.table_text, self.table_exists = table_text, table_exists
        self.undefined_locals = {k.lower(): v for k, v in undefined_locals.items()}
        self.used_undefined: set[str] = set()
        self.warnings: list[str] = []

    # -- scalars set before the routines run
    def set_scalar(self, name, value):
        kind, rank, clen = self.data.MEMBERS[name]
        if rank:
            raise ValueError(f"{name} is an array")
        a = _Array(kind, [], (), clen or 0)
        if kind == 4:
            raw = value.encode() if isinstance(value, str) else bytes(value)
            if len(raw) > clen:
                raise ValueError(f"{name}: {len(raw)} characters for character(len={clen})")
            a.value[:] = raw + b" " * (clen - len(raw))
        else:
            a.value[...] = value
        a.defined[...] = True
        self.members[name] = a

    def member(self, name) -> _Array:
        if name not in self.members:
            kind, rank, clen = self.data.MEMBERS[name]
            if rank:
                raise Undefined(f"NoahmpIO%{name} is referenced before it is allocated")
            # MPAS's mpas_noahmp is a module variable: static storage, at NoahmpIO_type's default initialiser
            # (or zero) until init_lsm_noahmp sets it
            a = _Array(kind, [], (), clen or 0)
            init = self.data.STATIC.get(name)
            if init is not None:
                if kind == 4:
                    a.value[:] = init[1].encode().ljust(clen)[:clen]
                else:
                    a.value[...] = init[2] if init[0] == "real" else int(init[1])
            a.defined[...] = True
            self.members[name] = a
        return self.members[name]

    # -- expressions
    def eval(self, e, frame):
        tag = e[0]
        if tag == "int":
            return int(e[1])
        if tag == "real":
            return np.float32(e[2]) if e[1] == 1 else np.float64(e[2])
        if tag == "str":
            return e[1].encode()
        if tag == "bool":
            return bool(e[1])
        if tag == "member":
            self.read_members.add(e[1])
            a = self.member(e[1])
            if a.kind != 4 and np.ndim(a.value):
                raise Undefined(f"NoahmpIO%{e[1]} (an array) in a scalar expression")
            if not a.defined.all():
                raise Undefined(f"NoahmpIO%{e[1]} is read undefined")
            return bytes(a.value) if a.kind == 4 else a.value[()]
        if tag == "local":
            v = frame[e[1]]
            if e[2] is not None or (v.kind != 4 and v.value.ndim):
                raise Undefined(f"array local {e[1]} in a scalar expression")
            if not v.defined.all():
                raise Undefined(f"{e[1]} is read undefined (the table does not set it)")
            return bytes(v.value) if v.kind == 4 else (bool(v.value[()]) if v.kind == 3 else v.value[()])
        if tag == "trim":
            return self.eval(e[1], frame).rstrip(b" ")
        if tag == "neg":
            return -self.eval(e[1], frame)
        if tag == "not":
            return not self.eval(e[1], frame)
        if tag == "log":
            a, b = self.eval(e[2], frame), self.eval(e[3], frame)
            return {".and.": a and b, ".or.": a or b, ".eqv.": a == b, ".neqv.": a != b}[e[1]]
        if tag == "bin":
            a, b = self.eval(e[2], frame), self.eval(e[3], frame)
            if not all(isinstance(x, (int, np.integer)) for x in (a, b)):
                raise Undefined(f"real arithmetic in {e}")
            return {"+": int(a) + int(b), "-": int(a) - int(b), "*": int(a) * int(b)}[e[1]]
        if tag == "cmp":
            a, b = self.eval(e[2], frame), self.eval(e[3], frame)
            if isinstance(a, bytes):
                n = max(len(a), len(b))
                a, b = a.ljust(n), b.ljust(n)
            op = e[1]
            return {"==": a == b, "/=": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
        raise Undefined(f"expression {tag}")

    def section(self, subs, lb, shape, frame):
        if subs is None:
            return tuple(slice(None) for _ in shape)
        if len(subs) != len(shape):
            raise Undefined(f"rank mismatch {subs}")
        out = []
        for s, lo, n in zip(subs, lb, shape):
            if s[0] == "index":
                i = int(self.eval(s[1], frame)) - lo
                if not 0 <= i < n:
                    raise Undefined(f"subscript {i + lo} out of bounds {lo}:{lo + n - 1}")
                out.append(i)
            else:
                a = lo if s[1] is None else int(self.eval(s[1], frame))
                b = lo + n - 1 if s[2] is None else int(self.eval(s[2], frame))
                if b >= a and (a < lo or b > lo + n - 1):
                    raise Undefined(f"section {a}:{b} out of bounds {lo}:{lo + n - 1}")
                out.append(slice(a - lo, max(b - lo + 1, a - lo)))
        return tuple(out)

    # -- operations
    def run(self, routine: str):
        frame = {}
        for key, spec in self.data.LOCALS.items():
            r, name = key.split(".", 1)
            if r == routine:
                frame[name] = _Var(name, spec)
        self.unit = None
        self.block(self.data.ROUTINES[routine], frame, routine)

    def block(self, body, frame, routine):
        for op in body:
            self.op(op, frame, routine)

    def op(self, op, frame, routine):
        tag = op[0]
        if tag == "allocate":
            name = op[1]
            if name in self.allocated:
                return
            kind, rank, clen = self.data.MEMBERS[name]
            lb, shape = [], []
            for lo, hi in op[2]:
                a, b = int(self.eval(lo, frame)), int(self.eval(hi, frame))
                lb.append(a)
                shape.append(max(b - a + 1, 0))
            self.members[name] = _Array(kind, lb, tuple(shape))
            self.allocated.add(name)
        elif tag == "if":
            for cond, body in op[1]:
                if cond is None or self.eval(cond, frame):
                    self.block(body, frame, routine)
                    break
        elif tag == "assign":
            self.assign(op[1], op[2], frame)
        elif tag == "inquire":
            if op[1] != TABLE_NAME:
                raise Undefined(f"INQUIRE of {op[1]}")
            v = frame[op[2]]
            v.value[...] = 1 if self.table_exists else 0
            v.defined[...] = True
        elif tag == "open":
            if op[1] != TABLE_NAME:
                raise Undefined(f"OPEN of unit 15 without FILE={TABLE_NAME!r} (fort.15)")
            if not self.table_exists:
                raise FileNotFoundError(TABLE_NAME)
            self.unit = NamelistFile(self.table_text)
            v = frame[op[2]]
            v.value[...] = 0
            v.defined[...] = True
        elif tag == "close":
            self.unit = None
        elif tag == "read":
            if self.unit is None:
                raise Undefined(f"READ of {op[1]} with unit 15 closed")
            owner, names = self.data.NAMELISTS[op[1]]
            self.unit.read(op[1], {n: frame[n] for n in names})
        elif tag == "write":
            self.warnings.append(op[1])
        elif tag == "stop":
            raise RuntimeError(f"{routine}: STOP {op[1]!r}")
        else:
            raise Undefined(f"operation {tag}")

    def assign(self, target, value, frame):
        where, name, subs = target
        if where == "member":
            if name in self.allocated:
                dest = self.members[name]
            else:
                kind, rank, clen = self.data.MEMBERS[name]
                if rank:
                    raise Undefined(f"NoahmpIO%{name} is assigned before it is allocated")
                dest = self.members.setdefault(name, _Array(kind, [], (), clen or 0))
            label = f"NoahmpIO%{name}"
        else:
            dest = frame[name]
            label = name
        if dest.kind == 4:
            if subs is not None:
                raise Undefined(f"substring of {label}")
            src = self._source(value, frame)
            raw, ok = src
            raw = bytes(raw)[:len(dest.value)]
            if not ok:
                raise Undefined(f"{label} = an undefined character value")
            dest.value[:] = raw + b" " * (len(dest.value) - len(raw))
            dest.defined[...] = True
            return
        lb = dest.lb if where == "member" else frame[name].lb
        idx = self.section(subs, lb, dest.value.shape, frame)
        words, ok, source_name = self._words(value, frame, dest.kind)
        region = dest.value[idx]
        if np.ndim(words) and np.shape(words) != np.shape(region):
            raise Undefined(f"{label}: shapes {np.shape(words)} and {np.shape(region)} do not conform")
        if not np.all(ok):
            if source_name in self.undefined_locals:
                fill = np.asarray(self.undefined_locals[source_name], dtype=DTYPE[dest.kind])
                words = np.where(ok, words, fill)
                self.used_undefined.add(source_name)
            else:
                raise Undefined(f"{label} = {source_name}: NoahmpTable.TBL leaves {source_name} undefined "
                                f"({int(np.size(ok) - np.count_nonzero(ok))} words); the Fortran copies a stack "
                                f"local's garbage (pass undefined_locals={{{source_name!r}: ...}} to choose them)")
        dest.value[idx] = words
        dest.defined[idx] = True

    def _source(self, value, frame):
        tag = value[0]
        if tag == "member":
            a = self.member(value[1])
            self.read_members.add(value[1])
            return a.value, bool(a.defined.all())
        if tag == "local":
            v = frame[value[1]]
            return v.value, bool(v.defined.all())
        if tag == "str":
            return value[1].encode(), True
        raise Undefined(f"character source {tag}")

    def _words(self, value, frame, kind):
        tag = value[0]
        if tag in ("int", "real", "bool"):
            w = self.eval(value, frame)
            return np.asarray(w, dtype=DTYPE[kind]), True, None
        if tag == "local":
            v = frame[value[1]]
            if v.kind != kind:
                raise Undefined(f"kind {v.kind} into kind {kind}")
            idx = self.section(value[2], v.lb, v.value.shape, frame)
            return v.value[idx].copy(order="F"), v.defined[idx].copy(order="F"), value[1]
        if tag == "member":
            a = self.member(value[1])
            self.read_members.add(value[1])
            if a.kind != kind:
                raise Undefined(f"kind {a.kind} into kind {kind}")
            return a.value.copy(order="F"), a.defined.copy(order="F"), f"NoahmpIO%{value[1]}"
        raise Undefined(f"value {tag}")


DIMENSIONS = ("its", "ite", "kts", "kte", "nsoil", "nsnow")


def table_text(table: Path | None = None) -> str:
    """NoahmpTable.TBL's text: ``table``, or the package's copy (its sha256 checked against the pin)."""
    if table is None:
        raw = TABLE.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != TABLE_SHA256:
            raise RuntimeError(f"{TABLE} is not the pinned NoahmpTable.TBL (sha256 {digest})")
    else:
        raw = Path(table).read_bytes()
    return raw.decode("ascii")


#: NoahmpIO's WRF_HYDRO arrays (NoahmpIOVarType.F90:106-112), allocated on its:ite and zeroed only in that build
WRF_HYDRO_ARRAYS = ("infxsrt", "sfcheadrt", "soldrain", "qtiledrain", "zwatble2d")


def default_state(*, its: int, ite: int, kts: int, kte: int, nsoil: int, nsnow: int, options: dict[str, int],
                  llanduse: str, table: Path | None = None, undefined_locals: Mapping[str, object] | None = None,
                  allocated_undefined: str = "raise", wrf_hydro: bool = False) -> dict[str, Member]:
    """NoahmpIO after MPAS's noahmp_read_dimensions, noahmp_read_namelist, NoahmpIOVarInitDefault,
    ``llanduse = mminlu`` and NoahmpReadTable, as gfortran leaves it: every member the routines name (allocated
    arrays with their Fortran lower bounds; scalars, the *_TABLE scalars and llanduse), name -> :class:`Member`.

    ``options`` holds the 23 iopt_* switches (all required).  Other NoahmpIO scalars the routines read
    (sf_urban_physics) are at their static initial value, 0 unless NoahmpIO_type initialises them: MPAS's
    mpas_noahmp is a module variable that init_lsm_noahmp has not otherwise set.

    ``undefined_locals``: values for NAMELIST locals the table never sets but the routine copies into NoahmpIO
    (the Fortran copies whatever the stack held); without one such a copy raises :class:`Undefined` naming the
    local.  The pinned table needs ``irri`` (NoahmpIO%IRRI_TABLE, which nothing in Noah-MP v5.0 reads).

    ``allocated_undefined``: what to do with arrays the routines allocate but never assign (NoahmpIOVarInitDefault
    allocates gddxy, grainxy, nonriverxy, rechclim and rivermask and assigns none of their words: their contents
    are ALLOCATE's memory): "raise" (the default) raises :class:`Undefined` naming them, "omit" leaves them out of
    the result, "zero" returns them as zero words.

    ``wrf_hydro``: NoahmpIOVarInitDefault as a -DWRF_HYDRO build compiles it, which also allocates infxsrt,
    sfcheadrt, soldrain, qtiledrain and zwatble2d on its:ite and sets them to 0.0 (NoahmpIOVarInitMod.F90:457-463,
    842-848).
    """
    if allocated_undefined not in ("raise", "omit", "zero"):
        raise ValueError(f"allocated_undefined={allocated_undefined!r}")
    data = ops()
    switches = [k for k in data.PRESET if k not in DIMENSIONS + ("llanduse",)]
    missing = [k for k in switches if k not in options]
    extra = [k for k in options if k not in switches]
    if missing or extra:
        raise ValueError(f"options: missing {missing}, unknown {extra}")
    m = _Machine(data, table_text(table), True, undefined_locals or {})
    dims = dict(its=its, ite=ite, kts=kts, kte=kte, nsoil=nsoil, nsnow=nsnow)
    for k in data.PRESET:
        if k != "llanduse":
            m.set_scalar(k, int(dims[k] if k in dims else options[k]))
    m.run("noahmpiovarinitdefault")
    m.set_scalar("llanduse", llanduse)
    m.run("noahmpreadtable")
    out, never = {}, []
    for name in sorted(m.members):
        a = m.members[name]
        if a.kind == 4:
            out[name] = Member(name, 4, [], bytes(a.value), len(a.value))
            continue
        if not a.defined.all():
            never.append(name)
            if allocated_undefined != "zero":
                continue
        value = a.value if np.ndim(a.value) else a.value[()]
        out[name] = Member(name, a.kind, list(a.lb), value)
    if never and allocated_undefined == "raise":
        raise Undefined(f"allocated but never assigned by NoahmpIOVarInitDefault/NoahmpReadTable: {never} "
                        "(allocated_undefined='omit' or 'zero' to accept)")
    if wrf_hydro:
        for name in WRF_HYDRO_ARRAYS:
            out[name] = Member(name, 1, [its], np.zeros(ite - its + 1, np.float32))
    unused = set(m.undefined_locals) - m.used_undefined
    if unused:
        raise ValueError(f"undefined_locals names {sorted(unused)}, which the table defines or nothing copies")
    return out
