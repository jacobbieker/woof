# WOOF-OPTIN: noahmp-v5
"""Translate Noah-MP v5.0 (MPAS-Model v8.4.2 physics_noahmp) into CUDA C++, word for word.

Part of the opt-in under UCAR's Noah-MP terms (../LICENSE); its output is too.

    python optional/noahmp_v5/tools/translate.py MPAS_SOURCE OUT.cuh [--tree NAME] [--wrf-hydro] [--check]

MPAS_SOURCE is an MPAS-Model tree at f34984b2c89353cf31c235b08d3b4acd96b37bb3, or (``--tree``, TREES) the
RRFSx fork's tree that carries the same physics_noahmp with its own changes.  The output is one header: the
derived types (noahmp_type and NoahmpIO_type) as C structs, every routine the per-column driver reaches as a
device function, and the column body of NoahmpDriverMain.

The words are gfortran's at MPAS's native build flags (-O3 -ffp-contract=off -fno-tree-vectorize
-fno-unsafe-math-optimizations, single precision):

* every binary32 + - * / is one NMP_FADD/FSUB/FMUL/FDIV (rounded, never fused) in the source's association;
  binary64 likewise with NMP_D*; integer arithmetic is C's (truncating division, as Fortran's);
* constant subexpressions (literals and named PARAMETERs) are folded exactly, rounded per operation, as gfortran
  folds them; intrinsics of constants are refused (none occur);
* x**n with a constant integer n is gfortran's multiplication chain (GCC's powi_table), 1/chain for n < 0;
  x**n with an integer variable n is libgcc's __powisf2 (nmp_powi); x**2.0 is x*x and x**(-1.0) is 1/x
  (GCC rewrites both); every other real power is powf (measured with gfortran 16.2 at those flags);
* MAX(a, b) is (b > a ? b : a) and MIN(a, b) is (b < a ? b : a), folded left to right (measured: MAX(-0., 0.)
  is -0., MAX(1., NaN) is 1., MAX(NaN, 1.) is NaN);
* NINT rounds half away from zero, INT truncates;
* RunoffSurfaceDynamicVic's read of DepthYTmp before it is set gives the word gfortran's frame holds there
  (DYNAMIC_VIC_WORD, measured under gdb on the oracle);
* EXP, LOG, POW, ATAN, TAN, ACOS, TANH, LOG10 call NMP_EXPF and friends: glibc's words (the device header
  maps them to WOOF's glibc transcriptions; the host test build calls the host's glibc).

Anything outside the subset Noah-MP uses is refused by name.
"""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fortran as F  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "chem_f2cu"))
import f2cu  # noqa: E402  (read only: round_to, parse_literal, literal; nothing in f2cu changes)

MPAS_COMMIT = "f34984b2c89353cf31c235b08d3b4acd96b37bb3"
#: --tree: the upstream tree MPAS_SOURCE is, as the header's first lines name it (the translation reads only the tree)
TREES = {"mpas-v842": ("MPAS-Model v8.4.2 physics_noahmp", f"MPAS-Dev/MPAS-Model {MPAS_COMMIT}"),
         "rrfs-1d6e370e": ("the RRFSx MPAS-Model fork's physics_noahmp",
                           "RRFSx/MPAS-Model 1d6e370e7b43a332074809f170532a216c2212fb"),
         "rrfs-44c0849": ("the RRFSx MPAS-Model fork's physics_noahmp",
                          "RRFSx/MPAS-Model 44c084944e17f7098668bef6d1e353d12e3c2d1a")}
NOAHMP = "src/core_atmosphere/physics/physics_noahmp"

#: the column dimensions MPAS fixes (ConfigVarInTransfer: NumSwRadBand = 2, NumCropGrowStage = 8; MPAS's
#: nSoilLevels = 4 and nSnowLevels = 3); the device checks the run's own values against them.
DIMS = {"numswradband": 2, "numsoillayer": 4, "numsnowlayermax": 3, "numcropgrowstage": 8,
        "nsoil": 4, "nsnow": 3}

#: files the per-column driver reaches (the rest are host-side: tables, namelists, IO allocation)
DEVICE_DRIVERS = ("ConfigVarInTransferMod", "ForcingVarInTransferMod", "EnergyVarInTransferMod",
                  "WaterVarInTransferMod", "BiochemVarInTransferMod", "ConfigVarOutTransferMod",
                  "ForcingVarOutTransferMod", "EnergyVarOutTransferMod", "WaterVarOutTransferMod",
                  "BiochemVarOutTransferMod", "NoahmpIOVarType", "NoahmpDriverMainMod")

#: calls that only print or log (dropped); stops become the column's error word
SILENT_CALLS = {"mpas_log_write", "wrf_message", "wrf_debug"}
POWI_TABLE = f2cu.POWI_TABLE

_RESERVED = set(f2cu._RESERVED) | {"main", "signed", "small", "near", "far", "abs", "min", "max", "exp", "log",
                                   "sqrt", "pow", "index", "time", "select", "y0", "y1", "j0", "j1"}


def cid(name: str) -> str:
    return name + "_" if name in _RESERVED else name


class Refused(NotImplementedError):
    pass


# ------------------------------------------------------------------------------------------------ program model
@dataclass
class TypeInfo:
    key: str                         # module.name
    td: F.TypeDef
    module: str
    members: dict[str, F.Decl] = field(default_factory=dict)
    layout: dict[str, tuple] = field(default_factory=dict)   # member -> (lbs, extents) for arrays


@dataclass
class Var:
    """A name in scope: a local, dummy, module variable or struct member."""
    name: str
    base: str                        # float | double | int | bool | char | type
    typekey: str | None = None
    dims: list | None = None         # [(lb, extent)] for fixed arrays (ints)
    deferred: bool = False           # a NoahmpIO descriptor array (runtime bounds)
    rank: int = 0
    dummy: str | None = None         # 'value' | 'ref' | 'ptr' | 'struct'
    code: str = ""
    io_id: str | None = None         # NoahmpIO array: its NMPIO_ index into the descriptor table
    arena: str | None = None         # and the arena (_f, _i, _d) that holds its words


def _kind_base(d: F.Decl) -> str:
    if d.base == "real":
        return "double" if d.kind == 8 else "float"
    return {"integer": "int", "logical": "bool", "character": "char", "type": "type"}[d.base]


class Program:
    def __init__(self, root: Path):
        self.root = root
        files = [f for d in ("utility", "src", "drivers/mpas") for f in mpas_objects(root / NOAHMP / d)]
        self.modules: dict[str, F.Module] = {}
        for path in files:
            mod = F.parse_module(path)
            self.modules[mod.name] = mod
        self.types: dict[str, TypeInfo] = {}
        for mod in self.modules.values():
            for name, td in mod.types.items():
                info = TypeInfo(f"{mod.name}.{name}", td, mod.name)
                for d in td.members:
                    info.members[d.name] = d
                self.types[info.key] = info
        self.routines: dict[str, F.Routine] = {}
        for mod in self.modules.values():
            for name, r in mod.routines.items():
                if name in self.routines:
                    raise Refused(f"routine {name} is defined twice ({self.routines[name].module}, {mod.name})")
                self.routines[name] = r
        self.params: dict[str, tuple] = {}
        self._fold_parameters()
        self._layouts()

    # -- names visible in a module (its own and use-associated), for type and parameter lookup
    def visible_modules(self, module: str, seen=None) -> list[str]:
        seen = set() if seen is None else seen
        if module in seen or module not in self.modules:
            return []
        seen.add(module)
        out = [module]
        for used, _only in self.modules[module].uses:
            out += self.visible_modules(used, seen)
        return out

    def type_key(self, typename: str, module: str) -> str:
        for m in self.visible_modules(module):
            if typename in self.modules[m].types:
                return f"{m}.{typename}"
        raise Refused(f"type {typename} not visible from {module}")

    def _fold_parameters(self):
        self.params["rkind"] = (4, "int", "mpas_kind_types")
        pending = [(mod, name, d) for mod in self.modules.values() for name, d in mod.decls.items() if d.parameter]
        while pending:
            left = []
            for mod, name, d in pending:
                if d.dims:
                    raise Refused(f"array parameter {mod.name}.{name}")
                kind = _kind_base(d)
                try:
                    value, vkind = ConstFolder(self, mod.name).const(F.parse_expr(d.init))
                except NotConstant:
                    left.append((mod, name, d))
                    continue
                if name in self.params and self.params[name][2] != mod.name:
                    raise Refused(f"parameter {name} in {mod.name} and {self.params[name][2]}")
                self.params[name] = (convert_const(value, vkind, kind), kind, mod.name)
            if len(left) == len(pending):
                raise Refused(f"parameters that do not fold: {[(m.name, n) for m, n, _ in left]}")
            pending = left

    def _layouts(self):
        """Bounds of every allocatable struct member, from the allocate statements that size it."""
        pattern = re.compile(r"allocate\s*\(\s*([\w%]+)\s*\((.*)\)\s*\)\s*$", re.I)
        found: dict[tuple, list] = {}
        for r in self.routines.values():
            for st in r.body:
                text = st.text
                m = re.search(r"\ballocate\s*\(", text, re.I)
                if not m or re.match(r"^\s*deallocate", text, re.I):
                    continue
                inner = text[m.start():]
                mm = pattern.match(inner)
                if not mm:
                    raise Refused(f"{r.name}: allocate {text!r}")
                path = mm.group(1).lower().split("%")
                if path[0] == "noahmpio":
                    continue   # NoahmpIO arrays carry their runtime bounds (NmpArr)
                bounds = []
                for b in F.split_top(mm.group(2)):
                    lo, hi = (F.split_top(b, ":") + [None])[:2] if ":" in b else ("1", b)
                    bounds.append((self.dim_value(lo), self.dim_value(hi)))
                key = tuple(path) if path[0] == "noahmp" else (r.name, *path)
                found.setdefault(key, []).append(bounds)
        self.allocations = found
        # member layouts: resolve each path through the types
        root = self.type_key("noahmp_type", "noahmpvartype")
        for path, sizes in found.items():
            if path[0] == "noahmp":
                key = root
                for comp in path[1:-1]:
                    d = self.types[key].members[comp]
                    key = self.type_key(d.typename, self.types[key].module)
                member = path[-1]
                if member not in self.types[key].members:
                    raise Refused(f"allocate of unknown member {'%'.join(path)}")
                if any(s != sizes[0] for s in sizes):
                    raise Refused(f"{'%'.join(path)} is allocated with different bounds: {sizes}")
                self.types[key].layout[member] = sizes[0]
        for info in self.types.values():
            if info.key.endswith(".noahmpio_type"):
                continue
            for name, d in info.members.items():
                if d.dims and name not in info.layout:
                    if all(x != ":" for x in d.dims):
                        info.layout[name] = [(self.dim_value(lo), self.dim_value(hi)) for lo, hi in d.dims]
                    else:
                        info.layout[name] = None   # never allocated: the column never reaches it

    def dummy_allocations(self, callee: F.Routine, dummy: str):
        position = callee.args.index(dummy)
        seen = []
        for r in self.routines.values():
            for st in r.body:
                m = re.search(rf"\bcall\s+{callee.name}\s*\((.*)\)\s*$", st.text, re.I)
                if not m:
                    continue
                actual = F.split_top(m.group(1))[position].strip().lower()
                sizes = self.allocations.get((r.name, actual))
                if not sizes:
                    raise Refused(f"{r.name} passes {actual} to allocatable {callee.name}({dummy}) unallocated here")
                seen += sizes
        if not seen or any(x != seen[0] for x in seen):
            raise Refused(f"allocatable dummy {callee.name}({dummy}): callers' bounds {seen}")
        return seen[0]

    def dim_value(self, text: str) -> int:
        node = F.parse_expr(text)
        return int(ConstFolder(self, None, dims=True).const(node)[0])


def mpas_objects(directory: Path) -> list[Path]:
    """The sources MPAS's own Makefile in ``directory`` compiles (its OBJS list), as the oracle builds them."""
    text = (directory / "Makefile").read_text().replace("\\\n", " ")
    m = re.search(r"^OBJS\s*=\s*(.*)$", text, re.M)
    return [directory / (o[:-2] + ".F90") for o in m.group(1).split() if o.endswith(".o")]


def convert_const(value, kind_from: str, kind_to: str):
    if kind_to in ("float", "double"):
        return f2cu.round_to(Fraction(value), kind_to) if kind_from != kind_to else value
    if kind_to == "int":
        if kind_from != "int":
            raise Refused("real constant to integer")
        return int(value)
    return value


class NotConstant(Exception):
    pass


class ConstFolder:
    """gfortran's folding of constant expressions: exact, rounded to the expression's kind per operation."""

    def __init__(self, program: Program, module: str | None, local_params: dict | None = None, dims: bool = False):
        self.p, self.module, self.local, self.dims = program, module, local_params or {}, dims

    def literal(self, text: str):
        if re.fullmatch(r"\d+(_\w+)?", text):
            return int(text.split("_")[0]), "int"
        kind = "float"
        body = text
        if "_" in text:
            body, suffix = text.split("_", 1)
            kind = {"8": "double", "r8": "double", "kind_noahmp": "float", "4": "float", "rkind": "float"}.get(suffix)
            if kind is None:
                raise Refused(f"literal kind {text}")
        if "d" in body:
            kind = "double"
        return f2cu.parse_literal(body, kind), kind

    def const(self, node):
        tag = node[0]
        if tag == "num":
            return self.literal(node[1])
        if tag == "bool":
            return node[1], "bool"
        if tag == "neg":
            v, k = self.const(node[1])
            return -v, k
        if tag == "bin":
            op = node[1]
            a, ka = self.const(node[2])
            b, kb = self.const(node[3])
            kind = promote(ka, kb)
            a, b = convert_const(a, ka, kind), convert_const(b, kb, kind)
            if kind == "int":
                return {"+": a + b, "-": a - b, "*": a * b,
                        "/": int(Fraction(a, b)) if b else None}[op], "int"
            exact = {"+": a + b, "-": a - b, "*": a * b, "/": Fraction(a) / Fraction(b)}[op]
            return f2cu.round_to(Fraction(exact), kind), kind
        if tag == "pow":
            a, ka = self.const(node[1])
            b, kb = self.const(node[2])
            if kb == "int" and ka == "int":
                return a ** b, "int"
            if kb == "int":
                return f2cu.round_to(Fraction(a) ** b, ka), ka
            raise NotConstant("real power of constants")
        if tag == "ref":
            parts = node[1]
            if len(parts) == 1 and parts[0][1] is None:
                name = parts[0][0]
                if self.dims and name in DIMS:
                    return DIMS[name], "int"
                if name in self.local:
                    return self.local[name][0], self.local[name][1]
                if name in self.p.params:
                    v, k, _m = self.p.params[name]
                    return v, k
            if self.dims and parts[-1][1] is None and parts[-1][0] in DIMS:
                return DIMS[parts[-1][0]], "int"
            if len(parts) == 1 and parts[0][0] in ("real", "float", "int", "dble") and parts[0][1]:
                args = parts[0][1]
                v, k = self.const(args[0])
                to = {"int": "int", "dble": "double"}.get(parts[0][0], "float")
                if len(args) == 2:
                    kw = args[1][2] if args[1][0] == "kw" else args[1]
                    to = {4: "float", 8: "double"}[int(self.const(kw)[0])]
                if to == "int":
                    return int(v), "int"
                return f2cu.round_to(Fraction(v), to), to
            raise NotConstant(str(parts))
        raise NotConstant(tag)


def promote(a: str, b: str) -> str:
    order = {"int": 0, "float": 1, "double": 2}
    if a not in order or b not in order:
        raise Refused(f"arithmetic on {a} and {b}")
    return a if order[a] >= order[b] else b


# ------------------------------------------------------------------------------------------------ emission
_FOPS = {"+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV"}
LIBM = {"exp": "EXP", "log": "LOG", "alog": "LOG", "atan": "ATAN", "tan": "TAN", "acos": "ACOS", "tanh": "TANH",
        "log10": "LOG10", "alog10": "LOG10", "cos": "COS", "sin": "SIN"}


class Scope:
    def __init__(self, tr: "Translator", routine: F.Routine | None):
        self.tr, self.routine = tr, routine
        self.vars: dict[str, Var] = {}
        self.aliases: list[dict[str, tuple]] = []
        self.local_params: dict[str, tuple] = {}

    def alias(self, name):
        for frame in reversed(self.aliases):
            if name in frame:
                return frame[name]
        return None


class Translator:
    def __init__(self, program: Program):
        self.p = program
        self.out: list[str] = []
        self.functions: dict[str, str] = {}
        self.prototypes: dict[str, str] = {}
        self.reached: list[str] = []
        self._label = 0

    # ---------------------------------------------------------------- types
    def struct_name(self, key: str) -> str:
        module, name = key.split(".")
        if name == "noahmp_type":
            return "NoahmpType"
        if name == "noahmpio_type":
            return "NoahmpIOType"
        prefix = module.replace("vartype", "")
        return f"Nmp_{prefix}_{name}"

    def struct_member_var(self, key: str, member: str, code: str) -> Var:
        info = self.p.types[key]
        d = info.members.get(member)
        if d is None:
            raise Refused(f"{self.struct_name(key)} has no member {member}")
        base = _kind_base(d)
        v = Var(member, base, code=code)
        if base == "type":
            v.typekey = self.p.type_key(d.typename, info.module)
        if d.dims:
            v.rank = len(d.dims)
            if key.endswith(".noahmpio_type"):
                v.deferred = True
                v.code = code[:code.rindex(".s.")]        # the NoahmpIOType object
                v.io_id = f"NMPIO_{member}"
                v.arena = {"float": "_f", "double": "_d", "int": "_i", "bool": "_i"}[base]
            else:
                lay = info.layout.get(member)
                if lay is None:
                    raise Refused(f"{member} of {self.struct_name(key)} is never allocated")
                v.dims = [(lo, hi - lo + 1) for lo, hi in lay]
        if base == "char":
            v.dims = None
        return v

    def emit_structs(self) -> str:
        order: list[str] = []

        def visit(key):
            if key in order:
                return
            info = self.p.types[key]
            for d in info.td.members:
                if d.base == "type":
                    visit(self.p.type_key(d.typename, info.module))
            order.append(key)

        visit(self.p.type_key("noahmp_type", "noahmpvartype"))
        visit(self.p.type_key("noahmpio_type", "noahmpiovartype"))
        lines = []
        io_arrays: list[str] = []
        for key in order:
            info = self.p.types[key]
            io = key.endswith(".noahmpio_type")
            lines.append(f"struct {'NoahmpIOScalars' if io else self.struct_name(key)} {{")
            for d in info.td.members:
                base = _kind_base(d)
                name = cid(d.name)
                if base == "type":
                    lines.append(f"  {self.struct_name(self.p.type_key(d.typename, info.module))} {name};")
                elif base == "char":
                    n = int(d.charlen) if d.charlen and d.charlen.isdigit() else 256
                    if d.dims:
                        raise Refused(f"character array member {d.name}")
                    lines.append(f"  char {name}[{n}];")
                elif d.dims:
                    ctype = {"float": "float", "double": "double", "int": "int", "bool": "int"}[base]
                    if key.endswith(".noahmpio_type"):
                        io_arrays.append(d.name)
                    else:
                        lay = info.layout.get(d.name)
                        if lay is None:
                            continue   # never allocated in the column (skipped: no storage, no access)
                        size = 1
                        for lo, hi in lay:
                            size *= hi - lo + 1
                        lines.append(f"  {ctype} {name}[{size}];")
                else:
                    ctype = {"float": "float", "double": "double", "int": "int", "bool": "int"}[base]
                    lines.append(f"  {ctype} {name};")
            if key.endswith(".noahmp_type"):
                lines.append("  int nmp_stop;   // the first STOP this column reached (0: none)")
            lines.append("};")
            if io:
                lines += ["// NoahmpIO: its scalars (one thread-local copy each), its arrays' words in three arenas and",
                          "// their bounds in a descriptor table indexed by NMPIO_ ids",
                          "struct NoahmpIOType {", "  NoahmpIOScalars s;",
                          "  float* _f; int* _i; double* _d; const NmpDesc* _desc;", "};"]
        enum = ["enum NmpIOArray {"] + [f"  NMPIO_{n} = {k}," for k, n in enumerate(io_arrays)] + \
            [f"  NMPIO_COUNT = {len(io_arrays)}", "};"]
        head = ["struct NmpDesc { int off; int lb[3]; int n[3]; };",
                "#define NMP_IO1(io, id, a, i) ((io).a[(io)._desc[id].off + ((i) - (io)._desc[id].lb[0])])",
                "#define NMP_IO2(io, id, a, i, j) ((io).a[(io)._desc[id].off + ((i) - (io)._desc[id].lb[0]) + "
                "(io)._desc[id].n[0] * ((j) - (io)._desc[id].lb[1])])",
                "#define NMP_IO3(io, id, a, i, j, k) ((io).a[(io)._desc[id].off + ((i) - (io)._desc[id].lb[0]) + "
                "(io)._desc[id].n[0] * (((j) - (io)._desc[id].lb[1]) + (io)._desc[id].n[1] * ((k) - "
                "(io)._desc[id].lb[2]))])"]
        return "\n".join(head + enum + lines)

    # ---------------------------------------------------------------- routines
    def routine_scope(self, r: F.Routine) -> Scope:
        scope = Scope(self, r)
        module = r.module
        # local parameters first (they may size arrays)
        for name, d in r.decls.items():
            if d.parameter:
                kind = _kind_base(d)
                folder = ConstFolder(self.p, module, scope.local_params)
                value, vk = folder.const(F.parse_expr(d.init))
                scope.local_params[name] = (convert_const(value, vk, kind), kind)
        for name, d in r.decls.items():
            if d.parameter:
                continue
            base = _kind_base(d)
            v = Var(name, base, code=cid(name))
            if base == "type":
                v.typekey = self.p.type_key(d.typename, module)
            if d.dims:
                v.rank = len(d.dims)
                if any(x == ":" for x in d.dims):
                    if name in r.args and d.allocatable:
                        # an allocatable dummy keeps the actual's bounds: those its callers allocate it with
                        sizes = self.p.dummy_allocations(r, name)
                        v.dims = [(lo, hi - lo + 1) for lo, hi in sizes]
                    elif name in r.args:
                        v.dims = [(1, None)] * v.rank      # assumed shape: lower bound 1
                    else:
                        size = self.p.allocations.get((r.name, name))
                        if not size:
                            raise Refused(f"{r.name}: allocatable local {name} never allocated")
                        v.dims = [(lo, hi - lo + 1) for lo, hi in size[0]]
                elif name in r.args and any(names_in(F.parse_expr(t)) & set(r.args) for b in d.dims for t in b):
                    # explicit shape sized by other dummies: its bounds are the call's (MatrixSolverTriDiagonal)
                    if len(d.dims) != 1:
                        raise Refused(f"{r.name}: dummy {name} of rank {len(d.dims)} with run-time bounds")
                    v.dims = [("rt", F.parse_expr(d.dims[0][0]), F.parse_expr(d.dims[0][1]))]
                else:
                    dv = lambda t: int(ConstFolder(self.p, module, scope.local_params, dims=True).const(  # noqa: E731
                        F.parse_expr(t))[0])
                    v.dims = [(dv(lo), dv(hi) - dv(lo) + 1) for lo, hi in d.dims]
            if name in r.args:
                if base == "type":
                    v.dummy = "struct"
                elif v.dims:
                    v.dummy = "ptr"
                elif d.intent == "in":
                    v.dummy = "value"
                else:
                    v.dummy = "ref"
            scope.vars[name] = v
        if r.kind == "function":
            res = r.result or r.name
            if res not in scope.vars:
                prefix = r.prefix or ""
                base = "double" if "8" in prefix else "int" if prefix == "integer" else \
                    "bool" if prefix == "logical" else "float"
                scope.vars[res] = Var(res, base, code=cid(res))
        return scope

    def signature(self, r: F.Routine, scope: Scope) -> str:
        params = []
        for a in r.args:
            v = scope.vars.get(a)
            if v is None:
                raise Refused(f"{r.name}: undeclared dummy {a}")
            c = {"float": "float", "double": "double", "int": "int", "bool": "bool"}.get(v.base)
            if v.dummy == "struct":
                params.append(f"{self.struct_name(v.typekey)}& {cid(a)}")
            elif v.dummy == "ptr":
                if v.base == "bool":
                    c = "int"
                params.append(f"{c}* {cid(a)}")
            elif v.dummy == "value":
                if v.base == "char":
                    params.append(f"const char* {cid(a)}")
                else:
                    params.append(f"{c} {cid(a)}")
            else:
                if v.base == "char":
                    params.append(f"char* {cid(a)}")
                else:
                    params.append(f"{c}& {cid(a)}")
        ret = "void"
        if r.kind == "function":
            res = scope.vars[r.result or r.name]
            ret = {"float": "float", "double": "double", "int": "int", "bool": "bool"}[res.base]
        return f"NMP_DEVICE {ret} nmp_{r.name}({', '.join(params)})"

    def reach(self, name: str):
        if name in self.functions or name in self.reached:
            return
        self.reached.append(name)

    def translate_all(self, entries: list[str]):
        for e in entries:
            self.reach(e)
        i = 0
        while i < len(self.reached):
            name = self.reached[i]
            r = self.p.routines[name]
            try:
                self.functions[name] = RoutineEmitter(self, r).emit()
            except Refused as error:
                raise Refused(f"{r.module}.{r.name}: {error}") from None
            i += 1


def _goto_target(text: str):
    m = re.match(r"^go\s*to\s+(\d+)$", text.strip(), re.I)
    return m.group(1) if m else None


def structure(r: F.Routine) -> F.Routine:
    """Noah-MP's GO TOs as structured statements (Metal has no goto), each rewrite exact for its pattern:

    * ``L continue / if (c) goto M / body / goto L / M continue``: a WHILE loop (Koren99's iteration);
    * RunoffSurfaceDynamicVic: every ``goto 2001`` is the last statement of a branch whose path to label 2001
      runs through END IF and ELSE skips only, so it is dropped; ``goto 1004`` leaves a DO whose END DO is
      followed by END IFs and ELSE skips only up to label 1004, so it is an EXIT; ``goto 1003`` leaves a DO that
      always ends through it (its test includes IndIter == NumIter, NumIter = 20), so it is an EXIT followed by
      the 1003 block, copied after that DO unless the DO is the one the block follows.
    """
    import copy
    body = list(r.body)
    if not any(_goto_target(st.text) or (st.text.lower().startswith("if") and re.search(r"\bgo\s*to\b", st.text,
                                                                                         re.I)) for st in body):
        return r
    r = copy.copy(r)
    out = []
    i = 0
    labels = {st.label: k for k, st in enumerate(body) if st.label}
    # pattern 1: the WHILE loop
    while i < len(body):
        st = body[i]
        if st.label and st.text.lower() == "continue" and i + 1 < len(body):
            m = re.match(r"^if\s*\((.*)\)\s*go\s*to\s+(\d+)$", body[i + 1].text, re.I)
            if m and m.group(2) in labels:
                end = labels[m.group(2)]
                back = end - 1
                if _goto_target(body[back].text) == st.label and body[end].text.lower() == "continue":
                    cond = m.group(1)
                    out.append(F.Stmt(st.line, f"do while (.not. ({cond}))"))
                    out += body[i + 2:back]
                    out.append(F.Stmt(body[back].line, "enddo"))
                    i = end + 1
                    continue
        out.append(st)
        i += 1
    body = out
    if r.name == "runoffsurfacedynamicvic":
        body = _structure_dynamic_vic(body)
    left = [st.text for st in body if _goto_target(st.text) or re.search(r"\bgo\s*to\b", st.text, re.I)]
    if left:
        raise Refused(f"{r.name}: GO TO with no structured form: {left[:3]}")
    r.body = body
    return r


def _structure_dynamic_vic(body):
    low = [st.text.lower().strip() for st in body]

    # the 1003 block: from the labelled statement to its closing goto 2001
    start = next(k for k, st in enumerate(body) if st.label == "1003")
    stop = next(k for k in range(start, len(body)) if _goto_target(body[k].text) == "2001")
    block = [F.Stmt(st.line, st.text) for st in body[start:stop]]
    out = []
    loop_stack = []
    pending_tail = {}
    for k, st in enumerate(body):
        t = low[k]
        tgt = _goto_target(st.text)
        if re.match(r"^(\w+\s*:\s*)?do\b", t):
            loop_stack.append(len(out))
        if tgt == "2001":
            continue
        if tgt in ("1003", "1004"):
            if not loop_stack:
                raise Refused(f"goto {tgt} outside a DO")
            out.append(F.Stmt(st.line, "exit"))
            if tgt == "1003":
                pending_tail[loop_stack[-1]] = True
            continue
        if re.match(r"^end\s*do\b", t):
            opened = loop_stack.pop()
            out.append(st)
            if pending_tail.pop(opened, False) and not (k + 1 < len(body) and body[k + 1].label == "1003"):
                out += [F.Stmt(x.line, x.text) for x in block]
            continue
        if st.label in ("1003", "1004", "2001"):
            out.append(F.Stmt(st.line, st.text))
            continue
        out.append(st)
    return out


class RoutineEmitter:
    def __init__(self, tr: Translator, r: F.Routine):
        r = structure(r)
        self.tr, self.r = tr, r
        self.scope = tr.routine_scope(r)
        self.lines: list[str] = []
        self.indent = 1
        self.loops: list[dict] = []
        self.tmp = 0
        self.do_labels: set[str] = set()
        self.data: dict[str, list] = {}
        self.cos_atan = cos_atan_locals(self.r)

    # ---------------------------------------------------------------- helpers
    def w(self, text: str):
        self.lines.append("  " * self.indent + text)

    def new_tmp(self, prefix="_t"):
        self.tmp += 1
        return f"{prefix}{self.tmp}"

    def folder(self):
        return ConstFolder(self.tr.p, self.r.module, self.scope.local_params)

    # ---------------------------------------------------------------- designators
    def resolve(self, node, want_lvalue=False):
        """('ref', parts) -> (Var of the final designator, code, element_or_None index list, sections)

        Returns a dict: var (Var), code (C expression of the object), subs (list of subscripts or None).
        """
        parts = list(node[1])
        name, args = parts[0]
        target = self.scope.alias(name)
        if target is not None:
            tparts = list(target[1])
            if args is not None:
                if tparts[-1][1] is not None:
                    raise Refused(f"subscript on an associated section {name}")
                tparts[-1] = (tparts[-1][0], args)
            parts = tparts + parts[1:]
            name, args = parts[0]
            target2 = self.scope.alias(name)
            if target2 is not None:
                return self.resolve(("ref", parts), want_lvalue)
        v = self.scope.vars.get(name)
        if v is None:
            raise Refused(f"unknown name {name}")
        code = v.code
        for idx, (comp, cargs) in enumerate(parts):
            if idx > 0:
                if v.base != "type":
                    raise Refused(f"component {comp} of a non-derived {v.name}")
                sep = ".s." if v.typekey.endswith(".noahmpio_type") else "."   # NoahmpIO scalars live in .s
                v = self.tr.struct_member_var(v.typekey, comp, f"{code}{sep}{cid(comp)}")
                code = v.code
            last = idx == len(parts) - 1
            a = args if idx == 0 else cargs
            if a is not None and not last:
                raise Refused(f"subscripted component path {name}")
        final_args = parts[-1][1] if len(parts) > 1 else args
        return {"var": v, "code": code, "subs": final_args}

    def element(self, info, subs_code: list[str]):
        v = info["var"]
        code = info["code"]
        if v.deferred:
            if len(subs_code) != v.rank:
                raise Refused(f"rank mismatch on {v.name}")
            return f"NMP_IO{v.rank}({v.code}, {v.io_id}, {v.arena}, {', '.join(subs_code)})"
        if not v.dims:
            raise Refused(f"subscript on scalar {v.name}")
        if len(subs_code) != len(v.dims):
            raise Refused(f"rank mismatch on {v.name}: {len(subs_code)} vs {len(v.dims)}")
        if v.dims[0][0] == "rt":
            lo = self.cast(*self.expr(v.dims[0][1]), "int")
            return f"{code}[({subs_code[0]})-({lo})]"
        flat, stride = [], 1
        offset_terms = []
        for (lo, ext), s in zip(v.dims, subs_code):
            term = f"(({s})-({lo}))" if lo != 0 else f"({s})"
            offset_terms.append(term if stride == 1 else f"{term}*{stride}")
            if ext is None:
                if len(v.dims) > 1:
                    raise Refused(f"assumed-shape rank {len(v.dims)} {v.name}")
                stride = None
            else:
                stride = stride * ext if stride is not None else None
        return f"{code}[{' + '.join(offset_terms)}]"

    def bounds(self, v: Var, dim: int):
        """(lo, hi) C expressions of dimension ``dim`` of an array variable."""
        if v.deferred:
            d = f"{v.code}._desc[{v.io_id}]"
            return f"{d}.lb[{dim}]", f"({d}.lb[{dim}]+{d}.n[{dim}]-1)"
        if v.dims[dim][0] == "rt":
            return (self.cast(*self.expr(v.dims[dim][1]), "int"), self.cast(*self.expr(v.dims[dim][2]), "int"))
        lo, ext = v.dims[dim]
        if ext is None:
            raise Refused(f"whole assumed-shape array {v.name}")
        return str(lo), str(lo + ext - 1)

    # ---------------------------------------------------------------- expressions
    def expr(self, node, elem=None):
        """C code and kind of an expression.  ``elem`` maps array-valued designators to loop indices."""
        try:
            value, kind = self.folder().const(node)
            if kind in ("float", "double", "int", "bool"):
                return f2cu.literal(value, kind) if kind != "int" or value >= 0 else f"({value})", kind
        except (NotConstant, Refused, KeyError, TypeError, ZeroDivisionError):
            pass
        tag = node[0]
        if tag == "num":
            value, kind = self.folder().literal(node[1])
            return f2cu.literal(value, kind), kind
        if tag == "bool":
            return ("true" if node[1] else "false"), "bool"
        if tag == "str":
            return '"' + node[1].replace('"', '\\"') + '"', "str"
        if tag == "neg":
            c, k = self.expr(node[1], elem)
            return f"(-{c})", k
        if tag == "not":
            c, k = self.expr(node[1], elem)
            return f"(!{c})", "bool"
        if tag == "log":
            a, _ = self.expr(node[2], elem)
            b, _ = self.expr(node[3], elem)
            op = {".and.": "&&", ".or.": "||", ".eqv.": "==", ".neqv.": "!="}[node[1]]
            if op in ("==", "!="):
                return f"((bool)({a}) {op} (bool)({b}))", "bool"
            return f"({a} {op} {b})", "bool"
        if tag == "cmp":
            op = {"/=": "!="}.get(node[1], node[1])
            ka_node, kb_node = node[2], node[3]
            a, ka = self.expr(ka_node, elem)
            b, kb = self.expr(kb_node, elem)
            if "str" in (ka, kb) or "char" in (ka, kb):
                if op not in ("==", "!="):
                    raise Refused("character ordering")
                test = f"nmp_streq({a}, {b})"
                return (test if op == "==" else f"(!{test})"), "bool"
            if ka == "bool" or kb == "bool":
                return f"((bool)({a}) {op} (bool)({b}))", "bool"
            k = promote(ka, kb)
            return f"({self.cast(a, ka, k)} {op} {self.cast(b, kb, k)})", "bool"
        if tag == "bin":
            op = node[1]
            if op == "//":
                raise Refused("character concatenation")
            a, ka = self.expr(node[2], elem)
            b, kb = self.expr(node[3], elem)
            k = promote(ka, kb)
            a, b = self.cast(a, ka, k), self.cast(b, kb, k)
            if k == "int":
                return f"({a} {op} {b})", "int"
            prefix = "NMP_F" if k == "float" else "NMP_D"
            return f"{prefix}{_FOPS[op]}({a}, {b})", k
        if tag == "pow":
            return self.power(node, elem)
        if tag == "ref":
            return self.reference(node, elem)
        raise Refused(f"expression {tag}")

    def cast(self, code: str, frm: str, to: str) -> str:
        if frm == to:
            return code
        if to == "float" and frm in ("int", "double"):
            return f"((float)({code}))"
        if to == "double" and frm in ("int", "float"):
            return f"((double)({code}))"
        if to == "int" and frm in ("float", "double"):
            return f"((int)({code}))"
        if to == "bool" and frm == "int":
            return f"(({code}) != 0)"
        if to == "int" and frm == "bool":
            return f"((int)({code}))"
        raise Refused(f"conversion {frm} -> {to}")

    def power(self, node, elem):
        base, kb = self.expr(node[1], elem)
        try:
            n, kn = self.folder().const(node[2])
        except (NotConstant, Refused):
            n, kn = None, None
        if kn == "int":
            if kb == "int":
                raise Refused("integer power of an integer")
            return self.chain(base, kb, int(n)), kb
        if kn in ("float", "double"):
            if n == 2:
                t = self.temp_value(base, kb)
                return f"{'NMP_FMUL' if kb == 'float' else 'NMP_DMUL'}({t}, {t})", kb
            if n == -1:
                one = "1.0f" if kb == "float" else "1.0"
                return f"{'NMP_FDIV' if kb == 'float' else 'NMP_DDIV'}({one}, {base})", kb
        e, ke = self.expr(node[2], elem)
        if ke == "int":
            if kb != "float":
                raise Refused("integer-variable power of a double")
            return f"nmp_powi({base}, {e})", "float"
        k = promote(kb, ke)
        fn = "NMP_POWF" if k == "float" else "NMP_DPOW"
        return f"{fn}({self.cast(base, kb, k)}, {self.cast(e, ke, k)})", k

    def temp_value(self, code: str, kind: str) -> str:
        """``code`` evaluated once (a lambda-free temporary through a helper)."""
        if re.fullmatch(r"[\w.\[\]+\-() *]+", code) and "(" not in code.replace("[(", "["):
            return code
        return f"nmp_id_{kind}({code})"

    def chain(self, base: str, kind: str, n: int) -> str:
        mul = "NMP_FMUL" if kind == "float" else "NMP_DMUL"
        div = "NMP_FDIV" if kind == "float" else "NMP_DDIV"
        one = "1.0f" if kind == "float" else "1.0"
        if n == 0:
            return one
        neg, m = n < 0, abs(n)
        # GCC's powi_as_mults: x**m built from POWI_TABLE, each power computed once
        name = f"nmp_powc_{kind}_{m}"
        self.tr.prototypes.setdefault(name, powi_function(name, kind, m))
        code = f"{name}({base})"
        return f"{div}({one}, {code})" if neg else code

    def reference(self, node, elem):
        parts = node[1]
        name, args = parts[0]
        if len(parts) == 1 and self.scope.alias(name) is None and name not in self.scope.vars:
            if name in self.scope.local_params:
                v, k = self.scope.local_params[name]
                return f2cu.literal(v, k) if k != "int" else str(v), k
            if name in self.tr.p.params and args is None:
                v, k, _ = self.tr.p.params[name]
                return f2cu.literal(v, k) if k != "int" else str(v), k
            if name in self.r.statement_functions and args is not None:
                dummies, body = self.r.statement_functions[name]
                return self.expr(substitute(body, dict(zip(dummies, args))), elem)
            if args is not None:
                return self.call_function(name, args, elem)
            raise Refused(f"unknown name {name}")
        if name in self.r.statement_functions and args is not None and len(parts) == 1:
            dummies, body = self.r.statement_functions[name]
            kind = _kind_base(self.r.decls[name])
            code, k = self.expr(substitute(body, dict(zip(dummies, args))), elem)
            return self.cast(code, k, kind), kind
        info = self.resolve(node)
        v = info["var"]
        subs = info["subs"]
        if v.base == "type":
            return info["code"], "type"
        kind = v.base
        if kind == "char":
            return info["code"], "char"
        is_array = bool(v.dims) or v.deferred
        if not is_array:
            if subs is not None:
                raise Refused(f"subscript on scalar {v.name}")
            code = info["code"]
            return (f"((bool){code})" if kind == "bool" else code), kind
        if subs is None or any(F_is_range(s) for s in subs):
            if elem is None:
                raise Refused(f"array-valued {v.name} outside an array assignment")
            subs_code = self.section_subs(v, subs, elem)
        else:
            subs_code = [self.cast(*self.expr(s, elem), "int") for s in subs]
        code = self.element(info, subs_code)
        return (f"((bool){code})" if kind == "bool" else code), kind

    def section_subs(self, v: Var, subs, elem):
        """Subscripts of an array-valued designator at the current element of the assignment's loop."""
        rank = v.rank
        subs = subs if subs is not None else [("range", None, None, None)] * rank
        out, d = [], 0
        for dim, s in enumerate(subs):
            if F_is_range(s):
                if d >= len(elem):
                    raise Refused(f"rank of {v.name} exceeds the assignment's")
                lo = self.cast(*self.expr(s[1]), "int") if s[1] is not None else self.bounds(v, dim)[0]
                if s[3] is not None:
                    raise Refused("strided section")
                out.append(f"({lo})+{elem[d]}")
                d += 1
            else:
                out.append(self.cast(*self.expr(s), "int"))
        return out

    def array_count(self, node) -> str:
        """Element count of an array-valued expression: that of its first array-valued designator."""
        found = []

        def walk(n):
            if not isinstance(n, tuple):
                return
            if n[0] == "ref":
                try:
                    info = self.resolve(n)
                except Refused:
                    info = None
                if info is not None and (info["var"].dims or info["var"].deferred) and info["var"].base != "type":
                    subs = info["subs"]
                    v = info["var"]
                    if subs is None:
                        if v.rank != 1 and len(v.dims or []) != 1:
                            raise Refused("whole multi-dimensional array in a reduction")
                        lo, hi = self.bounds(v, 0)
                        found.append(f"({hi}) - ({lo}) + 1")
                        return
                    for dim, sub in enumerate(subs):
                        if F_is_range(sub):
                            lo = self.cast(*self.expr(sub[1]), "int") if sub[1] is not None else self.bounds(v, dim)[0]
                            hi = self.cast(*self.expr(sub[2]), "int") if sub[2] is not None else self.bounds(v, dim)[1]
                            found.append(f"({hi}) - ({lo}) + 1")
                            return
                for _name, a in n[1]:
                    for x in a or []:
                        walk(x)
                return
            for x in n[1:]:
                if isinstance(x, tuple):
                    walk(x)
                elif isinstance(x, list):
                    for y in x:
                        walk(y)

        walk(node)
        if not found:
            raise Refused("reduction of a scalar")
        return found[0]

    def call_function(self, name, args, elem):
        if name in INTRINSIC_NAMES:
            return self.intrinsic(name, args, elem)
        if name in self.tr.p.routines:
            r = self.tr.p.routines[name]
            if r.kind != "function":
                raise Refused(f"subroutine {name} used as a function")
            self.tr.reach(name)
            callee = self.tr.routine_scope(r)
            res = callee.vars[r.result or name]
            return f"nmp_{name}({self.actuals(r, callee, args)})", res.base
        raise Refused(f"unknown function {name}")

    def intrinsic(self, name, args, elem):
        if name in ("min", "max", "amin1", "amax1", "min0", "max0"):
            vals = [self.expr(a, elem) for a in args]
            kind = vals[0][1]
            for _c, k in vals[1:]:
                kind = promote(kind, k)
            big = name.startswith(("max", "amax"))
            code = self.cast(*vals[0], kind)
            for c, k in vals[1:]:
                # gfortran -O3 gives MAX/MIN as GCC's MAX_EXPR/MIN_EXPR, whose result on a tie (+0/-0) or a NaN is
                # whichever operand the register allocator left second in maxss/minss: unspecified by the source.
                # With a constant operand the constant is second where measured (it is returned on a tie or NaN:
                # max(x/c, 0.) of -0. gives +0.; min(NaN, 12.) gives 12.), so that form is nmp_maxk/nmp_mink;
                # otherwise the first operand is returned (nmp_max/nmp_min).
                const = c.endswith("f") and re.fullmatch(r"\(?-?[\d.e+-]+f\)?", c) is not None or \
                    re.fullmatch(r"\(?-?[\d.e+-]+\)?", c) is not None
                fn = ("max" if big else "min") + ("k" if const else "")
                code = f"nmp_{fn}_{kind}({code}, {self.cast(c, k, kind)})"
            return code, kind
        if name == "abs":
            c, k = self.expr(args[0], elem)
            return {"int": f"nmp_iabs({c})", "float": f"NMP_FABS({c})", "double": f"NMP_DABS({c})"}[k], k
        if name == "sqrt":
            c, k = self.expr(args[0], elem)
            return (f"NMP_FSQRT({c})" if k == "float" else f"NMP_DSQRT({c})"), k
        if name == "cos" and args[0][0] == "ref" and len(args[0][1]) == 1 and args[0][1][0][0] in self.cos_atan:
            return self.expr(args[0], elem)
        if name in LIBM:
            c, k = self.expr(args[0], elem)
            if k == "int":
                raise Refused(f"{name} of an integer")
            return f"NMP_{'' if k == 'float' else 'D'}{LIBM[name]}{'F' if k == 'float' else ''}({c})", k
        if name in ("real", "float", "sngl", "dble"):
            c, k = self.expr(args[0], elem)
            to = "double" if name == "dble" else "float"
            if len(args) == 2:
                kw = args[1][2] if args[1][0] == "kw" else args[1]
                to = {4: "float", 8: "double"}[int(self.folder().const(kw)[0])]
            return self.cast(c, k, to), to
        if name == "int":
            c, k = self.expr(args[0], elem)
            return self.cast(c, k, "int"), "int"
        if name == "nint":
            c, k = self.expr(args[0], elem)
            return (f"nmp_nint_f({c})" if k == "float" else f"nmp_nint_d({c})"), "int"
        if name == "mod":
            (a, ka), (b, kb) = self.expr(args[0], elem), self.expr(args[1], elem)
            if ka == kb == "int":
                return f"(({a}) % ({b}))", "int"
            k = promote(ka, kb)
            if k != "float":
                raise Refused("binary64 MOD")
            # gfortran -O3: x87 fprem, the exact remainder (fmodf's words)
            return f"NMP_FMODF({self.cast(a, ka, k)}, {self.cast(b, kb, k)})", k
        if name == "sign":
            (a, ka), (b, kb) = self.expr(args[0], elem), self.expr(args[1], elem)
            k = promote(ka, kb)
            if k == "int":
                return f"nmp_isign({a}, {b})", "int"
            return f"nmp_sign_{k}({self.cast(a, ka, k)}, {self.cast(b, kb, k)})", k
        if name == "trim":
            c, k = self.expr(args[0], elem)
            return c, k
        if name == "allocated":
            return "true", "bool"
        if name == "size":
            if len(args) != 1 or args[0][0] != "ref":
                raise Refused("SIZE with DIM")
            info = self.resolve(args[0])
            v = info["var"]
            if info["subs"] is not None or v.deferred or not v.dims or len(v.dims) != 1 or v.dims[0][1] is None \
                    or v.dims[0][0] == "rt":
                raise Refused("SIZE of a non-vector")
            return str(v.dims[0][1]), "int"
        if name in ("maxval", "minval", "any", "all"):
            if len(args) != 1:
                raise Refused(f"{name} with DIM or MASK")
            count = self.array_count(args[0])
            k = self.new_tmp("_r")
            t = self.new_tmp("_v")
            if name in ("any", "all"):
                c, kind = self.expr(args[0], [k])
                init, upd = ("false", f"if ({c}) {{ {t} = true; break; }}") if name == "any" else \
                    ("true", f"if (!({c})) {{ {t} = false; break; }}")
                self.w(f"bool {t} = {init};")
                self.w(f"for (int {k} = 0; {k} < ({count}); ++{k}) {{ {upd} }}")
                return t, "bool"
            first, kind = self.expr(args[0], ["0"])
            c, _ = self.expr(args[0], [k])
            cmp = ">" if name == "maxval" else "<"
            self.w(f"{kind} {t} = {first};")
            self.w(f"for (int {k} = 1; {k} < ({count}); ++{k}) {{ {kind} _x = {c}; if (_x {cmp} {t}) {t} = _x; }}")
            return t, kind
        raise Refused(f"intrinsic {name}")

    def actuals(self, r: F.Routine, callee: Scope, args) -> str:
        if len(args) != len(r.args):
            raise Refused(f"call to {r.name} with {len(args)} arguments, {len(r.args)} dummies")
        out = []
        for dummy, actual in zip(r.args, args):
            if actual[0] == "kw":
                raise Refused("keyword actual")
            dv = callee.vars[dummy]
            if dv.dummy == "struct":
                out.append(self.resolve(actual)["code"])
            elif dv.dummy == "ptr":
                if actual[0] != "ref":
                    raise Refused(f"array actual for {dummy} is not a designator")
                info = self.resolve(actual)
                v = info["var"]
                if v.base != dv.base and not (v.base == "bool" and dv.base == "bool"):
                    raise Refused(f"array actual kind {v.base} for {dummy} {dv.base}")
                subs = info["subs"]
                if v.deferred:
                    raise Refused("NoahmpIO array as an actual")
                if subs is None:
                    out.append(f"&{self.element(info, [self.bounds(v, k)[0] for k in range(len(v.dims))])}")
                else:
                    ranged = [k for k, x in enumerate(subs) if F_is_range(x)]
                    if ranged and any(not (F_is_range(subs[k]) and subs[k][1] is None and subs[k][2] is None)
                                      for k in range(ranged[-1])):
                        raise Refused(f"non-contiguous section of {v.name} passed to {r.name} (Fortran copies it)")
                    if any(F_is_range(x) and x[3] is not None for x in subs):
                        raise Refused(f"strided section of {v.name} passed to {r.name}")
                    first = []
                    for dim, s in enumerate(subs):
                        if F_is_range(s):
                            first.append(self.cast(*self.expr(s[1]), "int") if s[1] is not None
                                         else self.bounds(v, dim)[0])
                        else:
                            first.append(self.cast(*self.expr(s), "int"))
                    out.append(f"&{self.element(info, first)}")
            elif dv.dummy == "value":
                c, k = self.expr(actual)
                out.append(c if dv.base == "char" else self.cast(c, k, dv.base))
            else:
                if actual[0] != "ref":
                    raise Refused(f"expression passed to intent(inout/out) {dummy} of {r.name}")
                c, k = self.lvalue(actual)
                if k != dv.base:
                    raise Refused(f"actual of kind {k} for {dummy} ({dv.base}) of {r.name}")
                out.append(c)
        return ", ".join(out)

    def lvalue(self, node, elem=None):
        info = self.resolve(node, want_lvalue=True)
        v = info["var"]
        subs = info["subs"]
        if not (v.dims or v.deferred):
            return info["code"], v.base
        if subs is None or any(F_is_range(s) for s in subs):
            if elem is None:
                raise Refused(f"array {v.name} as a scalar lvalue")
            return self.element(info, self.section_subs(v, subs, elem)), v.base
        return self.element(info, [self.cast(*self.expr(s), "int") for s in subs]), v.base

    # ---------------------------------------------------------------- statements
    def emit(self) -> str:
        sig = self.tr.signature(self.r, self.scope)
        self.tr.prototypes[f"nmp_{self.r.name}"] = sig + ";"
        for name, v in self.scope.vars.items():
            if name in self.r.args:
                continue
            ctype = {"float": "float", "double": "double", "int": "int", "bool": "bool"}.get(v.base)
            if v.base == "type":
                self.w(f"{self.tr.struct_name(v.typekey)} {v.code};")
            elif v.base == "char":
                self.w(f"char {v.code}[256] = {{0}};")
            elif v.dims:
                size = 1
                for _lo, ext in v.dims:
                    size *= ext
                self.w(f"{ctype} {v.code}[{size}] = {{0}};")
            else:
                self.w(f"{ctype} {v.code} = 0;")
        self.data_statements()
        self.block(self.r.body, 0, len(self.r.body))
        if self.r.kind == "function":
            res = self.scope.vars[self.r.result or self.r.name]
            self.w(f"return {res.code};")
        body = "\n".join(self.lines)
        return f"{sig} {{\n{body}\n}}\n"

    def data_statements(self):
        for name, d in self.r.decls.items():
            if d.init is not None and not d.parameter:
                v = self.scope.vars[name]
                c, k = self.expr(F.parse_expr(d.init))
                self.w(f"{v.code} = {self.cast(c, k, v.base)};   // initialised (SAVE) and never assigned")
                self.check_never_assigned(name)
        for st in self.r.body:
            m = re.match(r"^data\s+(\w+)\s*/(.*)/\s*$", st.text, re.I)
            if m:
                name = m.group(1).lower()
                v = self.scope.vars[name]
                values = [self.expr(F.parse_expr(x)) for x in F.split_top(m.group(2))]
                for i, (c, k) in enumerate(values):
                    self.w(f"{v.code}[{i}] = {self.cast(c, k, v.base)};   // DATA (SAVE), never assigned")
                self.check_never_assigned(name)

    def check_never_assigned(self, name):
        for st in self.r.body:
            eq = F.find_assign(st.text)
            if eq >= 0 and not st.text.lower().startswith("data"):
                lhs = st.text[:eq]
                lhs = re.sub(r"^\s*if\s*\(.*\)\s*", "", lhs, flags=re.I)
                if re.match(rf"^\s*{name}\b", lhs, re.I):
                    raise Refused(f"saved local {name} is assigned: its value would persist between calls")

    def find_end(self, body, i, opener, closer, middles=()):
        """Index of the statement that closes the construct opened at ``i``."""
        depth = 0
        for j in range(i + 1, len(body)):
            t = body[j].text.lower()
            if opener(t):
                depth += 1
            elif closer(t):
                if depth == 0:
                    return j
                depth -= 1
        raise Refused(f"unclosed construct at line {body[i].line}")

    def block(self, body, i, end):
        while i < end:
            i = self.statement(body, i)

    def statement(self, body, i):
        st = body[i]
        text = st.text.strip()
        low = text.lower()
        if st.label:
            if not st.text.lower().startswith(("continue", "enddo", "end do")) and st.label not in self.do_labels:
                raise Refused(f"label {st.label} left after structuring")
        # named construct prefix
        cname = None
        m = re.match(r"^(\w+)\s*:\s*(do\b.*)$", text, re.I)
        if m:
            cname, text = m.group(1).lower(), m.group(2)
            low = text.lower()
        if low.startswith("data "):
            return i + 1
        if re.match(r"^if\s*\(", low):
            cond_end = matching_paren(text, text.index("("))
            cond = text[text.index("(") + 1:cond_end]
            rest = text[cond_end + 1:].strip()
            if rest.lower() == "then":
                return self.if_construct(body, i, cond)
            c, k = self.expr(F.parse_expr(cond))
            self.w(f"if ({self.cast(c, k, 'bool')}) {{")
            self.indent += 1
            self.simple(rest, st)
            self.indent -= 1
            self.w("}")
            return i + 1
        if re.match(r"^do\b", low):
            return self.do_construct(body, i, text, cname)
        if re.match(r"^associate\s*\(", low):
            inner = text[text.index("(") + 1:text.rindex(")")]
            frame = {}
            for item in F.split_top(inner):
                n, target = item.split("=>", 1)
                frame[n.strip().lower()] = F.parse_expr(target.strip())
            end = self.find_end(body, i, lambda t: re.match(r"^associate\s*\(", t) is not None,
                                lambda t: re.match(r"^end\s*associate\b", t) is not None)
            self.scope.aliases.append(frame)
            self.block(body, i + 1, end)
            self.scope.aliases.pop()
            return end + 1
        if re.match(r"^where\b", low):
            raise Refused("WHERE construct")
        self.simple(text, st)
        return i + 1

    def if_construct(self, body, i, cond):
        def opener(t):
            return re.match(r"^if\s*\(.*\)\s*then$", t) is not None
        j = i
        branches = [(cond, i)]
        depth = 0
        k = i + 1
        while True:
            t = body[k].text.lower().strip()
            if opener(t):
                depth += 1
            elif re.match(r"^end\s*if\b", t):
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and re.match(r"^else\s*if\s*\(", t):
                txt = body[k].text.strip()
                p = txt.index("(")
                branches.append((txt[p + 1:matching_paren(txt, p)], k))
            elif depth == 0 and t == "else":
                branches.append((None, k))
            k += 1
        end = k
        closers = 0
        for n, (c, start) in enumerate(branches):
            stop = branches[n + 1][1] if n + 1 < len(branches) else end
            if c is None:
                self.w("} else {")
            elif n == 0:
                cc, ck = self.expr(F.parse_expr(c))
                self.w(f"if ({self.cast(cc, ck, 'bool')}) {{")
            else:
                mark = len(self.lines)
                cc, ck = self.expr(F.parse_expr(c))
                if len(self.lines) > mark:   # the condition needs statements first: nest it
                    pre = self.lines[mark:]
                    del self.lines[mark:]
                    self.w("} else {")
                    self.lines += ["  " + x for x in pre]
                    self.w(f"  if ({self.cast(cc, ck, 'bool')}) {{")
                    closers += 1
                else:
                    self.w(f"}} else if ({self.cast(cc, ck, 'bool')}) {{")
            self.indent += 1
            for lab in [body[start].label] if n else []:
                if lab:
                    raise Refused("label on else")
            self.block(body, start + 1, stop)
            self.indent -= 1
        self.w("}" + " }" * closers)
        if body[end].label:
            raise Refused(f"label {body[end].label} on END IF")
        return end + 1

    def do_construct(self, body, i, text, cname):
        m = re.match(r"^do\s+(\d+)\s*,?\s*(.*)$", text, re.I)
        label = None
        if m:
            label, text = m.group(1), "do " + m.group(2)
        if label:
            self.do_labels.add(label)
            end = next((j for j in range(i + 1, len(body)) if body[j].label == label), None)
            if end is None:
                raise Refused(f"labelled DO {label} without its end")
            last_inclusive = True
        else:
            end = self.find_end(body, i, lambda t: re.match(r"^(\w+\s*:\s*)?do\b", t) is not None,
                                lambda t: re.match(r"^end\s*do\b", t) is not None)
            last_inclusive = False
        n = len(self.loops)
        loop = {"name": cname, "exit": f"_exit{self.new_tmp('')}", "cycle": f"_cycle{self.tmp}", "used": set()}
        control = text[2:].strip()
        if not control:
            self.w("for (;;) {")
        elif control.lower().startswith("while"):
            cond = control[control.index("(") + 1:control.rindex(")")]
            c, k = self.expr(F.parse_expr(cond))
            self.w(f"while ({self.cast(c, k, 'bool')}) {{")
        else:
            var, rng = control.split("=", 1)
            parts = F.split_top(rng)
            iv = self.lvalue(F.parse_expr(var.strip()))[0]
            lo = self.cast(*self.expr(F.parse_expr(parts[0])), "int")
            hi = self.cast(*self.expr(F.parse_expr(parts[1])), "int")
            step = self.cast(*self.expr(F.parse_expr(parts[2])), "int") if len(parts) > 2 else "1"
            cnt = self.new_tmp("_n")
            self.w(f"{{ int {cnt} = (({hi}) - ({lo}) + ({step})) / ({step});")
            self.w(f"for ({iv} = {lo}; {cnt} > 0; --{cnt}, {iv} += {step}) {{")
        self.loops.append(loop)
        self.indent += 1
        self.block(body, i + 1, end + (1 if last_inclusive else 0) if last_inclusive else end)
        self.indent -= 1
        self.loops.pop()
        self.w("}" + (" }" if control and not control.lower().startswith("while") else ""))
        return end + 1

    def simple(self, text, st):
        low = text.lower().strip()
        if low in ("continue", ""):
            self.w(";")
            return
        if re.match(r"^(open|close|read|inquire|rewind)\b", low):
            raise Refused(f"IO statement {text!r}")
        if re.match(r"^write\s*\(", low) and not re.match(r"^write\s*\(\s*(\*|\d+)\s*,", low):
            raise Refused(f"internal WRITE {text!r}")
        if re.match(r"^(write|print|flush)\b", low):
            self.w(f"/* {low.split('(')[0].split()[0]} dropped */")
            return
        if re.match(r"^(de)?allocate\s*\(", low):
            return
        if re.match(r"^stop\b", low) or re.match(r"^call\s+wrf_error_fatal", low):
            if "noahmp" not in self.scope.vars:
                raise Refused("STOP outside a routine with noahmp")
            code = int(hashlib.sha1(f"{self.r.name}:{st.line}".encode()).hexdigest()[:6], 16) | 1
            self.w(f"if (noahmp.nmp_stop == 0) noahmp.nmp_stop = {code};   // {self.r.module}:{st.line} STOP")
            self.w("return" + (f" {self.scope.vars[self.r.result or self.r.name].code};"
                               if self.r.kind == "function" else ";"))
            return
        if low == "return":
            self.w("return" + (f" {self.scope.vars[self.r.result or self.r.name].code};"
                               if self.r.kind == "function" else ";"))
            return
        m = re.match(r"^(exit|cycle)\s*(\w*)$", low)
        if m:
            which, name = m.group(1), m.group(2) or None
            if not self.loops:
                raise Refused(f"{which} outside a loop")
            loop = self.loops[-1] if name is None else next((x for x in reversed(self.loops) if x["name"] == name),
                                                             None)
            if loop is None:
                raise Refused(f"{which} {name}: no such loop")
            if loop is not self.loops[-1]:
                raise Refused(f"{which} {name} leaves more than the innermost loop (Metal has no goto)")
            self.w("break;" if which == "exit" else "continue;")
            return
        if re.match(r"^go\s*to\s+(\d+)$", low):
            raise Refused(f"GO TO left after structuring: {text!r}")
        if low.startswith("call "):
            self.call(text[4:].strip())
            return
        eq = F.find_assign(text)
        if eq >= 0:
            self.assign(F.parse_expr(text[:eq].strip()), F.parse_expr(text[eq + 1:].strip()))
            return
        raise Refused(f"statement {text!r}")

    def call(self, text):
        m = re.match(r"^(\w+)\s*(?:\((.*)\))?\s*$", text)
        name = m.group(1).lower()
        if name in SILENT_CALLS:
            self.w(f"/* call {name} dropped */")
            return
        if name not in self.tr.p.routines:
            raise Refused(f"call to unknown {name}")
        r = self.tr.p.routines[name]
        self.tr.reach(name)
        args = [F.Parser(a).subscript() for a in F.split_top(m.group(2) or "")]
        callee = self.tr.routine_scope(r)
        self.w(f"nmp_{name}({self.actuals(r, callee, args)});")

    def assign(self, lhs, rhs):
        info = self.resolve(lhs)
        v = info["var"]
        if v.base == "char":
            c, k = self.expr(rhs)
            n = 256
            self.w(f"nmp_strcpy({info['code']}, {c}, {n});")
            return
        if v.base == "type":
            raise Refused("derived-type assignment")
        subs = info["subs"]
        array = (v.dims or v.deferred) and (subs is None or any(F_is_range(s) for s in subs))
        if not array and lhs[0] == "ref" and len(lhs[1]) == 1 and lhs[1][0][0] in self.cos_atan:
            # GCC folds cos(atan(x)) to 1/sqrt(x*x+1) (match.pd; Fortran is -fno-math-errno): the local holds
            # that value, and its one use, cos(local), reads it
            arg = rhs[1][0][1][0]
            c, k = self.expr(arg)
            target, kind = self.lvalue(lhs)
            self.w(f"{target} = nmp_cos_atan_{kind}({self.cast(c, k, kind)});")
            return
        if not array:
            target, kind = self.lvalue(lhs)
            c, k = self.expr(rhs)
            self.w(f"{target} = {self.cast(c, k, kind) if kind != 'bool' else self.cast(c, k, 'bool') if k == 'int' else c};")
            return
        # an array assignment: one loop per section dimension of the target
        rank_dims = []
        subs_full = subs if subs is not None else [("range", None, None, None)] * (v.rank or len(v.dims))
        for dim, s in enumerate(subs_full):
            if F_is_range(s):
                lo = self.cast(*self.expr(s[1]), "int") if s[1] is not None else self.bounds(v, dim)[0]
                hi = self.cast(*self.expr(s[2]), "int") if s[2] is not None else self.bounds(v, dim)[1]
                rank_dims.append((lo, hi))
        if names_in(rhs) & {lhs[1][0][0]} and len(lhs[1]) == 1 and self.scope.alias(lhs[1][0][0]) is None:
            for ref in refs_named(rhs, lhs[1][0][0]):
                if ref != lhs:
                    raise Refused(f"array assignment to {lhs[1][0][0]} reads it at other elements (overlap)")
        elem = [self.new_tmp("_e") for _ in rank_dims]
        for e, (lo, hi) in zip(elem, rank_dims):
            self.w(f"for (int {e} = 0; {e} <= ({hi}) - ({lo}); ++{e}) {{")
            self.indent += 1
        target, kind = self.lvalue(lhs, elem)
        c, k = self.expr(rhs, elem)
        self.w(f"{target} = {self.cast(c, k, kind) if kind != 'bool' else c};")
        for _ in elem:
            self.indent -= 1
            self.w("}")


INTRINSIC_NAMES = {"min", "max", "amin1", "amax1", "min0", "max0", "abs", "sqrt", "real", "float", "sngl", "dble",
                   "int", "nint", "mod", "sign", "trim", "allocated", "maxval", "minval", "any", "all", "size", *LIBM}


def refs_named(node, name):
    """Every designator in ``node`` whose root is ``name``."""
    out = []
    if isinstance(node, tuple):
        if node[0] == "ref" and node[1][0][0] == name:
            out.append(node)
        for x in node[1:]:
            out += refs_named(x, name)
    elif isinstance(node, list):
        for x in node:
            out += refs_named(x, name)
    return out


def names_in(node) -> set:
    out = set()
    if isinstance(node, tuple):
        if node[0] == "ref":
            out.add(node[1][0][0])
            for _n, a in node[1]:
                for x in a or []:
                    out |= names_in(x)
        else:
            for x in node[1:]:
                out |= names_in(x)
    elif isinstance(node, list):
        for x in node:
            out |= names_in(x)
    return out


def cos_atan_locals(r: F.Routine) -> set:
    """Locals assigned only ``x = atan(e)`` and read only as ``cos(x)``: gfortran -O3 never calls atanf or cosf for
    them (GCC's cos(atan(x)) -> 1/sqrt(x*x+1); measured on CanopyRadiationTwoStream's object, which calls neither)."""
    out = set()
    for name, d in r.decls.items():
        if d.base != "real" or d.dims or name in r.args:
            continue
        assigns, reads, cos_reads = 0, 0, 0
        for st in r.body:
            text = st.text
            eq = F.find_assign(text)
            body = text
            if eq >= 0 and re.match(rf"^\s*{name}\s*$", text[:eq], re.I):
                rhs = F.parse_expr(text[eq + 1:])
                if not (rhs[0] == "ref" and len(rhs[1]) == 1 and rhs[1][0][0] == "atan" and rhs[1][0][1]
                        and len(rhs[1][0][1]) == 1):
                    assigns = -10 ** 6
                assigns += 1
                body = text[eq + 1:]
            reads += len(re.findall(rf"\b{name}\b", body, re.I))
            cos_reads += len(re.findall(rf"\bcos\s*\(\s*{name}\s*\)", body, re.I))
        if assigns >= 1 and reads == cos_reads and cos_reads >= 1:
            out.add(name)
    return out


def F_is_range(node) -> bool:
    return isinstance(node, tuple) and node[0] == "range"


def matching_paren(text: str, start: int) -> int:
    depth, quote = 0, None
    for i in range(start, len(text)):
        ch = text[i]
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
            if depth == 0:
                return i
    raise SyntaxError(f"unbalanced parentheses in {text!r}")


def substitute(node, env: dict):
    if isinstance(node, tuple):
        if node[0] == "ref" and len(node[1]) == 1 and node[1][0][1] is None and node[1][0][0] in env:
            return env[node[1][0][0]]
        return tuple(substitute(x, env) for x in node)
    if isinstance(node, list):
        return [substitute(x, env) for x in node]
    return node


def powi_function(name: str, kind: str, m: int) -> str:
    """GCC's powi_as_mults for a constant exponent: each power from POWI_TABLE, computed once."""
    mul = "NMP_FMUL" if kind == "float" else "NMP_DMUL"
    ctype = kind
    lines = [f"NMP_DEVICE static inline {ctype} {name}({ctype} x) {{"]
    have = {1: "x"}

    def build(n):
        if n in have:
            return have[n]
        if n < len(POWI_TABLE):
            a = POWI_TABLE[n]
            b = n - a
        else:
            if n % 2:
                a, b = n - 1, 1
            else:
                a, b = n // 2, n // 2
        ca, cb = build(a), build(b)
        v = f"p{n}"
        lines.append(f"  {ctype} {v} = {mul}({ca}, {cb});")
        have[n] = v
        return v

    result = build(m)
    lines.append(f"  return {result};")
    lines.append("}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the header
PRELUDE = r"""// Generated by optional/noahmp_v5/tools/translate.py from @TREE@
// (@COMMIT@). UCAR's Noah-MP terms govern this file
// (optional/noahmp_v5/LICENSE): it may not be sold, licensed or transferred for a fee.  Do not edit; regenerate.
#pragma once
#ifndef NMP_DEVICE
#  ifdef __CUDACC__
#    define NMP_DEVICE __device__
#  else
#    define NMP_DEVICE
#  endif
#endif
// NMP_FADD.. NMP_EXPF.., nmp_streq and nmp_strcpy come from the build's math header
// (noahmp_v5_math_device.cuh or noahmp_v5_math_host.h), included before this file.
"""

HELPERS = r"""
// MAX/MIN select the words through integers: a float select is a min/max pattern a GPU compiler may turn into an
// fmin/fmax instruction, whose +0/-0 choice differs (Metal gave -0. where gfortran and CUDA give +0.).
#define NMP_SELF(c, x, y) NMP_I2F((c) ? NMP_F2I(x) : NMP_F2I(y))
NMP_DEVICE static inline float nmp_max_float(float a, float b) { return NMP_SELF(b > a, b, a); }
NMP_DEVICE static inline float nmp_min_float(float a, float b) { return NMP_SELF(b < a, b, a); }
NMP_DEVICE static inline double nmp_max_double(double a, double b) { return b > a ? b : a; }
NMP_DEVICE static inline double nmp_min_double(double a, double b) { return b < a ? b : a; }
NMP_DEVICE static inline float nmp_maxk_float(float a, float k) { return NMP_SELF(a > k, a, k); }
NMP_DEVICE static inline float nmp_mink_float(float a, float k) { return NMP_SELF(a < k, a, k); }
NMP_DEVICE static inline double nmp_maxk_double(double a, double k) { return a > k ? a : k; }
NMP_DEVICE static inline double nmp_mink_double(double a, double k) { return a < k ? a : k; }
NMP_DEVICE static inline int nmp_maxk_int(int a, int k) { return a > k ? a : k; }
NMP_DEVICE static inline int nmp_mink_int(int a, int k) { return a < k ? a : k; }
NMP_DEVICE static inline int nmp_max_int(int a, int b) { return b > a ? b : a; }
NMP_DEVICE static inline int nmp_min_int(int a, int b) { return b < a ? b : a; }
NMP_DEVICE static inline int nmp_iabs(int a) { return a < 0 ? -a : a; }
NMP_DEVICE static inline int nmp_isign(int a, int b) { int m = a < 0 ? -a : a; return b >= 0 ? m : -m; }
NMP_DEVICE static inline float nmp_sign_float(float a, float b) { float m = NMP_FABS(a); return NMP_SIGNBIT_F(b) ? -m : m; }
NMP_DEVICE static inline double nmp_sign_double(double a, double b) { double m = NMP_DABS(a); return NMP_SIGNBIT_D(b) ? -m : m; }
NMP_DEVICE static inline int nmp_nint_f(float x) { return (int)NMP_ROUNDF(x); }
NMP_DEVICE static inline int nmp_nint_d(double x) { return (int)NMP_ROUND(x); }
// GCC's cos(atan(x)): x*x+1 under sqrt below sqrt(FLT_MAX) (2^64 at binary32; build_sinatan_real), else +-0
NMP_DEVICE static inline float nmp_cos_atan_float(float x) {
  return NMP_FABS(x) < 18446744073709551616.0f ? NMP_FDIV(1.0f, NMP_FSQRT(NMP_FADD(NMP_FMUL(x, x), 1.0f)))
                                                : (NMP_SIGNBIT_F(x) ? -0.0f : 0.0f);
}
NMP_DEVICE static inline float nmp_id_float(float x) { return x; }
NMP_DEVICE static inline double nmp_id_double(double x) { return x; }
// libgcc __powisf2
NMP_DEVICE static inline float nmp_powi(float x, int m) {
  unsigned n = m < 0 ? -(unsigned)m : (unsigned)m;
  float y = (n % 2) ? x : 1.0f;
  while (n >>= 1) { x = NMP_FMUL(x, x); if (n % 2) y = NMP_FMUL(y, x); }
  return m < 0 ? NMP_FDIV(1.0f, y) : y;
}
"""


def driver_routines(program: Program) -> tuple[F.Routine, F.Routine]:
    """NoahmpDriverMain split into the step's prologue (one thread) and its column body (one thread per column).

    The prologue is everything before the column loops but the first-step ocean block; the column is that
    ocean block's loop body for this column, then the ``iloop`` body (``cycle iloop`` leaves the column).
    No statement is changed: the column runs each loop with ``do i = icol, icol``.
    """
    import copy
    r = program.routines["noahmpdrivermain"]
    body = r.body
    low = [st.text.lower().replace(" ", "") for st in body]
    a = low.index("if(noahmpio%itimestep==1)then")
    depth, b = 0, None
    for j in range(a + 1, len(body)):
        if re.match(r"^if\(.*\)then$", low[j]):
            depth += 1
        elif low[j] in ("endif", "endif!endofinitializationoverocean") or low[j].startswith("endif"):
            if depth == 0:
                b = j
                break
            depth -= 1
    c = next(j for j, t in enumerate(low) if t.startswith("iloop:do"))
    d = len(body) - 1
    while not low[d].startswith("enddo"):
        d -= 1
    if not low[a + 1].startswith("doi=noahmpio%its,noahmpio%ite") or not low[b - 1].startswith("enddo"):
        raise Refused("NoahmpDriverMain's first-step ocean block is not the loop it was")
    prologue = copy.deepcopy(r)
    prologue.name = "noahmpdriverprologue"
    prologue.args = ["noahmpio"]
    prologue.body = body[:a] + body[b + 1:c]
    column = copy.deepcopy(r)
    column.name = "noahmpdrivercolumn"
    column.args = ["noahmpio", "noahmp", "icol"]
    column.decls["noahmp"].intent = "inout"
    column.decls["icol"] = F.Decl("icol", "integer", intent="in")
    st = F.Stmt
    column.body = ([st(body[a].line, body[a].text), st(body[a + 1].line, "do i = icol, icol")] + body[a + 2:b - 1]
                   + [st(body[b - 1].line, "enddo"), st(body[b].line, "endif"),
                      st(body[c].line, "iloop : do i = icol, icol")] + body[c + 1:d] + [st(body[d].line, "enddo")])
    return prologue, column


#: RunoffSurfaceDynamicVic reads DepthYTmp before it sets it: on both branches where the infiltration capacity
#: (InfilSfcMax*TimeStep) is below the inflow, ``call RunoffSatExcessDynamicVic(..., DepthYTmp, RunoffSatExcTmp)``
#: runs first, and its result picks the branch (iteration 2 or iteration 3_0).  gfortran -O3 keeps the address-taken
#: local in one word of the routine's frame (0x64(%rsp)), stores it there before each call that takes it by
#: reference, and nothing initialises it, so the read gives whatever that stack word last held.  SoilWaterMain calls
#: the routine, SoilWaterDiffusionRichards and SoilMoistureSolver at one stack depth, so that word is measured
#: (gdb watchpoint on the oracle, gfortran 16.2 at the native flags) to be:
#:  * on SoilWaterMain's first call: what EnergyMain's and WaterMain's earlier routines spilled there, the high
#:    halves of array descriptor words (+0, or a pointer's high half: a positive subnormal, no word differs from +0);
#:  * on the first call of the iteration loop: the DepthYTmp the first call last passed by reference;
#:  * on every later call: SoilMoistureSolver's spill there, the high half of a descriptor's negative offset
#:    (0xffffffff, a NaN, which sends the branch to iteration 3_0).
#: The translation carries that word as ``depthytmpword``.  A NaN word can leave RunoffSatExcess, and then the routine's
#: ``RunoffSurface = min(RunoffSurface, SoilSfcInflowMean)`` meets it: gfortran emits ``minss SoilSfcInflowMean,
#: RunoffSurface`` there (RunoffSurface < SoilSfcInflowMean ? RunoffSurface : SoilSfcInflowMean), which returns the
#: inflow on a NaN, so that MIN keeps its second operand (nmp_mink_float's select).
DYNAMIC_VIC_WORD = "depthytmpword"
DYNAMIC_VIC_MIN = "nmp_min_float(noahmp.water.flux.runoffsurface, noahmp.water.flux.soilsfcinflowmean)"


def dynamic_vic_frame_word(functions: dict, prototypes: dict):
    """RunoffSurfaceDynamicVic's DepthYTmp stack word, as gfortran's frame leaves it (DYNAMIC_VIC_WORD)."""
    if "runoffsurfacedynamicvic" not in functions:
        return
    w = DYNAMIC_VIC_WORD
    sig = "NMP_DEVICE void nmp_runoffsurfacedynamicvic(NoahmpType& noahmp, float timestep, float& infilrateacc)"
    f = functions["runoffsurfacedynamicvic"]
    if not f.startswith(sig + " {") or f.count("\n  float depthytmp = 0;\n") != 1:
        raise Refused("RunoffSurfaceDynamicVic is not the routine its frame word was measured on")
    f = f.replace(sig, f"{sig[:-1]}, float& {w})", 1).replace("\n  float depthytmp = 0;\n",
                                                                f"\n  float depthytmp = {w};\n", 1)
    lines, stores = [], 0
    for line in f.split("\n"):
        if re.search(r"\bnmp_runoff(sat|infil)excessdynamicvic\(.*\bdepthytmp\b", line):
            lines.append(line[:len(line) - len(line.lstrip())] + f"{w} = depthytmp;")
            stores += 1
        lines.append(line)
    f = "\n".join(lines)
    if f.count(DYNAMIC_VIC_MIN) != 1:
        raise Refused("RunoffSurfaceDynamicVic's MIN of RunoffSurface is not the one measured")
    functions["runoffsurfacedynamicvic"] = f.replace(DYNAMIC_VIC_MIN, DYNAMIC_VIC_MIN.replace("nmp_min_", "nmp_mink_"))
    prototypes["nmp_runoffsurfacedynamicvic"] = prototypes["nmp_runoffsurfacedynamicvic"].replace(
        sig, f"{sig[:-1]}, float& {w})", 1)
    head = "NMP_DEVICE void nmp_soilwatermain(NoahmpType& noahmp) {"
    g = functions["soilwatermain"]
    calls = re.findall(r"nmp_runoffsurfacedynamicvic\(noahmp, [^;]*, infilsfcacc\);", g)
    solver = re.findall(r"\n( *)nmp_soilmoisturesolver\([^\n]*;", g)
    if not g.startswith(head) or len(calls) != 2 or g.count(", infilsfcacc);") != 2 or len(solver) != 1 \
            or stores < 10:
        raise Refused("SoilWaterMain is not the routine the dynamic VIC frame word was measured on")
    g = g.replace(head, f"{head}\n  float {w} = 0.0f;", 1)
    g = g.replace(", infilsfcacc);", f", infilsfcacc, {w});")
    g = re.sub(r"(\n( *)nmp_soilmoisturesolver\([^\n]*;)", rf"\1\n\2{w} = NMP_I2F(-1);", g, count=1)
    functions["soilwatermain"] = g


def generate(root: Path) -> str:
    program = Program(root)
    tr = Translator(program)
    tr.translate_all(["noahmpdrivercolumn"]) if "noahmpdrivercolumn" in program.routines else None
    return tr, program


def _code(text: str) -> str:
    """``text`` without its provenance lines, and its NmpPoolField enum with the values and unused names dropped."""
    body = text.split("\n", 2)[2]
    start = body.index("enum NmpPoolField {")
    end = body.index("};", start)
    rest = body[:start] + body[end:]
    names = sorted(m.group(1) for m in re.finditer(r"(NMPPOOL_\w+) = \d+,", body[start:end])
                   if re.search(rf"\b{m.group(1)}\b", rest))
    return rest + "\n".join(names)


def main(argv):
    root, out = Path(argv[1]), Path(argv[2])
    tree = argv[argv.index("--tree") + 1] if "--tree" in argv else "mpas-v842"
    what, commit = TREES[tree]
    if "--wrf-hydro" in argv:
        # physics_noahmp's WRF_HYDRO side (the WRF-Hydro exchange planes sfcheadrt, infxsrt, soldrain), as a
        # -DWRF_HYDRO build compiles it; MPAS itself never defines it
        F.DEFINES = (*F.DEFINES, "-DWRF_HYDRO")
        what += " built with -DWRF_HYDRO"
    program = Program(root)
    tr = Translator(program)
    entries = ["configvarinitdefault", "forcingvarinitdefault", "energyvarinitdefault", "watervarinitdefault",
               "biochemvarinitdefault", "configvarintransfer", "forcingvarintransfer", "energyvarintransfer",
               "watervarintransfer", "biochemvarintransfer", "noahmpmain", "noahmpmainglacier",
               "configvarouttransfer", "forcingvarouttransfer", "energyvarouttransfer", "watervarouttransfer",
               "biochemvarouttransfer"]
    prologue, column = driver_routines(program)
    program.routines[prologue.name] = prologue
    program.routines[column.name] = column
    import mpas_glue
    glue = mpas_glue.Glue(program, root)
    tr = mpas_glue.GlueTranslator(program, glue)
    tr.translate_all(entries + [prologue.name, column.name] + mpas_glue.entries())
    dynamic_vic_frame_word(tr.functions, tr.prototypes)
    glue.keep_used("\n".join(tr.functions.values()))
    text = PRELUDE.replace("@TREE@", what).replace("@COMMIT@", commit) + "\n" + tr.emit_structs() + "\n" + glue.emit_types() + "\n" + glue.table() + "\n" + HELPERS + "\n"
    text += "\n".join(tr.prototypes[k] for k in sorted(tr.prototypes) if not tr.prototypes[k].startswith("NMP_DEVICE static"))
    text += "\n\n" + "\n\n".join(v for k, v in sorted(tr.prototypes.items()) if v.startswith("NMP_DEVICE static"))
    text += "\n\n" + "\n".join(tr.functions[k] for k in tr.reached)
    if "--check-code" in argv:
        # the fork commit runs another tree's header: equal but for the provenance lines and the numbering of the
        # NmpPoolField enum (pool fields the fork binds and never reads are numbered in; no routine differs)
        if _code(out.read_text()) != _code(text):
            print(f"{out}'s routines differ from a fresh translation of {commit}", file=sys.stderr)
            return 1
        return 0
    if "--check" in argv:
        if out.read_text() != text:
            print(f"{out} differs from a fresh translation", file=sys.stderr)
            return 1
        return 0
    out.write_text(text)
    print(f"{out}: {len(tr.reached)} routines, {len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
