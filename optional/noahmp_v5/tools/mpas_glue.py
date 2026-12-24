# WOOF-OPTIN: noahmp-v5
"""MPAS v8.4.2's Noah-MP glue, translated with the column: from MPAS pools to NoahmpIO and back, and the init.

Part of the opt-in under UCAR's Noah-MP terms (../LICENSE); its output is too.  ``translate.py`` calls this after
the per-column driver, in the same translation unit, so the header carries both.

The glue is MPAS's own Fortran (MPAS-Model f34984b2c, BSD):

* ``mpas_atmphys_driver_lsm_noahmp.F``: lsm_noahmp_fromMPAS, lsm_noahmp_sounding_fromMPAS, lsm_noahmp_toMPAS,
  the copies around NoahmpDriverMain that driver_lsm_noahmp makes every land-surface step;
* ``mpas_atmphys_lsm_noahmpinit.F``: noahmp_init, the copies around NoahmpInitMain at init_lsm_noahmp, and
  physics_noahmp's NoahmpInitMain and NoahmpSnowInitMain, which it calls.

init_lsm_noahmp's other three steps (the dimensions, the namelist options with MPAS's refusals, and the table
reader NoahmpReadTable after NoahmpIOVarInitDefault) set NoahmpIO's scalars and tables once on the host
(woof_noahmp_v5.host_init).

How the Fortran becomes device code, statement for statement:

* ``mpas_pool_get_array(pool, 'name', ptr)`` binds ``ptr`` to that pool field, given to the kernels in the pool
  arenas (``NmpPools``, the NoahmpIO arena layout: Fortran order, lower bounds 1) as ``NMPPOOL_`` ids; the field
  list, kinds and which routine writes which field are recorded in the header (``NMP_GLUE_TABLE``).
  ``qv => scalars(index_qv,:,:)`` binds ``qv`` to that scalar's plane of ``state.scalars``.
* ``mpas_pool_get_config``/``mpas_pool_get_dimension`` and the MPAS module variables the glue reads
  (mpas_atmphys_manager's year, month, day, curr_julday; mpas_atmphys_vars' xice_threshold), the time step
  ``mpas_get_timeInterval(mpas_get_clock_timestep(clock))`` and the driver's itimestep and time_lev are members of
  ``NmpGlue``, set by the host from the same sources; mpas_atmphys_vars' ``mpas_noahmp`` is the kernels' NoahmpIO.
* MPAS's constants (mpas_constants, mpas_atmphys_constants) are folded as gfortran folds them.
* Every routine is split in two phases that run in program order: ``__one`` (one thread: the statements outside
  the cell loops ``do i = its,ite``, which set NoahmpIO's shared scalars and non-cell arrays) and ``__col`` (one
  thread per cell: every statement, each cell loop run for its own cell).  A cell's loop bodies touch only that
  cell; the ``__col`` phase's writes outside the cell loops repeat the ``__one`` phase's (the same words).
  A STOP sets the thread's ``nmp_stop`` (its source line hashed, as the column's) and returns.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import fortran as F
import translate as T

GLUE_FILES = ("src/core_atmosphere/physics/mpas_atmphys_driver_lsm_noahmp.F",
              "src/core_atmosphere/physics/mpas_atmphys_lsm_noahmpinit.F")
CONSTANT_FILES = ("src/framework/mpas_constants.F", "src/core_atmosphere/physics/mpas_atmphys_constants.F")
#: the glue routines the device runs (each as its two phases)
GLUE_ROUTINES = ("lsm_noahmp_frommpas", "lsm_noahmp_sounding_frommpas", "lsm_noahmp_tompas", "noahmp_init")
#: physics_noahmp routines the glue calls that loop over cells (each as its two phases)
NOAHMP_ROUTINES = ("noahmpinitmain", "noahmpsnowinitmain")
#: the entries: the glue's step (fromMPAS before NoahmpDriverMain, toMPAS after) and init (noahmp_init)
ENTRIES = ("lsm_noahmp_frommpas", "lsm_noahmp_tompas", "noahmp_init")
#: MPAS module variables the glue reads (mpas_atmphys_manager, mpas_atmphys_vars) -> C type
MODULE_VARIABLES = {"xice_threshold": "float", "year": "int", "month": "int", "day": "int", "curr_julday": "float"}
#: the driver's integer dummies that are the step's (mpas_atmphys_driver.F passes them)
STEP_DUMMIES = ("itimestep", "time_lev")
CHAR = 256
POOL_TYPES = ("mpas_pool_type", "mpas_clock_type")
_CELL_LOOP = re.compile(r"^do\s*i\s*=\s*(?:(?:mpas_noahmp|noahmpio)%)?its\s*,\s*(?:(?:mpas_noahmp|noahmpio)%)?ite$",
                        re.I)


def _implicit_locals(mod, imported) -> None:
    """Fortran's implicit typing (I-N integer, else default real) for the undeclared scalars a routine assigns or
    loops over, in a glue module without ``implicit none``.  The RRFS fork's noahmp_init (1d6e370e) drops ``n``
    from its declarations and still assigns it (gfortran types it integer); MPAS v8.4.2 declares every one."""
    for r in mod.routines.values():
        for st in r.body:
            m = re.match(r"^(?:do\s+)?(\w+)\s*=(?!=)", st.text, re.I)
            if not m:
                continue
            name = m.group(1).lower()
            if name in r.decls or name in mod.decls or name in r.args or name in imported:
                continue
            r.decls[name] = F.Decl(name, "integer" if name[0] in "ijklmn" else "real")


def _ctype(d: F.Decl) -> str:
    base = T._kind_base(d)
    return {"float": "float", "double": "double", "int": "int", "bool": "int", "char": "char"}[base]


class Glue:
    """Everything the glue binds: pool fields, NmpGlue members, constants; and its routines as phases."""

    def __init__(self, program: T.Program, root: Path):
        self.p, self.root = program, root
        self.constants = self._fold_constants()
        self.modules = {}
        self.uses: dict[str, dict[str, str]] = {}     # module -> local name -> original name (renames kept)
        for rel in GLUE_FILES:
            text = F.preprocess(root / rel)
            mod = F.parse_module(root / rel, text)
            self.modules[mod.name] = mod
            renames = {}
            for st in F.statements(text):
                m = re.match(r"^use\s+(\w+)\s*,\s*only\s*:\s*(.*)$", st.text, re.I)
                if m:
                    for item in F.split_top(m.group(2)):
                        local, _, original = item.partition("=>")
                        renames[local.strip().lower()] = (original or local).strip().lower()
            self.uses[mod.name] = renames
            if not re.search(r"^\s*implicit\s+none\b", text, re.I | re.M):
                _implicit_locals(mod, renames)
        self.routines = {name: r for mod in self.modules.values() for name, r in mod.routines.items()}
        self.pools: dict[str, dict] = {}            # NMPPOOL_ id -> {pool, field, component, kind, rank}
        self.glue: dict[str, str] = {}               # NmpGlue member -> C type
        for name, ctype in MODULE_VARIABLES.items():
            self.glue[name] = ctype
        for name in STEP_DUMMIES:
            self.glue[name] = "int"
        self.glue["dt"] = "float"
        self.written: dict[str, set] = {}            # entry routine -> pool ids it assigns

    # ------------------------------------------------------------------ constants
    def _fold_constants(self) -> dict:
        env: dict[str, tuple] = {}
        for rel in CONSTANT_FILES:
            text = F.preprocess(self.root / rel)
            mod = F.parse_module(self.root / rel, text)
            local = dict(env)
            for st in F.statements(text):
                m = re.match(r"^use\s+(\w+)\s*,\s*only\s*:\s*(.*)$", st.text, re.I)
                if m:
                    for item in F.split_top(m.group(2)):
                        name, _, original = item.partition("=>")
                        if (original or name).strip().lower() in env:    # (kinds such as RKIND are not values)
                            local[name.strip().lower()] = env[(original or name).strip().lower()]
            for name, d in mod.decls.items():
                if not d.parameter:
                    continue
                value, kind = T.ConstFolder(self.p, None, local).const(F.parse_expr(d.init))
                local[name] = (T.convert_const(value, kind, T._kind_base(d)), T._kind_base(d))
            env.update(local)     # its parameters and the names it imports (R_d => rgas), as its users see them
        return env

    # ------------------------------------------------------------------ routines as phases
    def pool_id(self, pool: str, name: str, component: str | None, d: F.Decl) -> str:
        ident = f"NMPPOOL_{pool}_{name}" + (f"_{component}" if component else "")
        kind = {"float": "f", "int": "i"}.get(T._kind_base(d))
        if kind is None:
            raise T.Refused(f"pool field {pool}.{name} of kind {T._kind_base(d)}")
        rank = len(d.dims or []) - (1 if component else 0)
        row = {"pool": pool, "field": name, "component": component, "kind": kind, "rank": rank}
        if self.pools.setdefault(ident, row) != row:
            raise T.Refused(f"pool field {pool}.{name} bound with two shapes")
        return ident

    def phase(self, name: str, mode: str) -> F.Routine:
        """Routine ``name`` as its ``mode`` phase ('one' or 'col'), named ``<name>__<mode>``."""
        glue = name in self.routines
        r = copy.deepcopy(self.routines[name] if glue else self.p.routines[name])
        external: dict[str, T.Var] = {}
        body = []
        module = r.module
        renames = self.uses.get(module, {})
        for st in r.body:
            text = st.text.strip()
            low = re.sub(r"\s+", "", text.lower())
            m = re.match(r"^callmpas_pool_get_array\((\w+),'([^']*)',(\w+)(?:,\w+)?\)$", re.sub(r"\s+", "", text),
                         re.I)
            if m:      # the pool field's name keeps its case (MPAS's Registry names: areaCell, uReconstructZonal)
                pool, field, var = m.group(1).lower(), m.group(2).strip(), m.group(3).lower()
                d = r.decls[var]
                if T._kind_base(d) == "char":
                    raise T.Refused(f"{name}: character pool field {field} (set on the host)")
                ident = self.pool_id(pool, field, None, d)
                external[var] = self._pool_var(var, d, ident, len(d.dims))
                continue
            m = re.match(r"^(\w+)=>(\w+)\((\w+),:,:\)$", low)
            if m:
                var, whole, comp = m.groups()
                if whole not in external or external[whole].io_id is None:
                    raise T.Refused(f"{name}: pointer {var} to an unbound {whole}")
                row = self.pools[external[whole].io_id]
                d = r.decls[var]
                ident = self.pool_id(row["pool"], row["field"], comp, r.decls[whole])
                external[var] = self._pool_var(var, d, ident, len(d.dims))
                continue
            m = re.match(r"^callmpas_pool_get_(config|dimension)\((\w+),'([^']*)',(\w+)\)$", low)
            if m:
                key, var = m.group(3).strip().lower(), m.group(4)
                d = r.decls[var]
                ctype = _ctype(d)
                if ctype == "char":
                    self.glue[key] = f"char[{CHAR}]"
                else:
                    self.glue.setdefault(key, ctype)
                external[var] = T.Var(var, T._kind_base(d), code=f"g.{key}")
                continue
            if low.startswith("callmpas_get_timeinterval("):
                if not re.fullmatch(r"callmpas_get_timeinterval\(mpas_get_clock_timestep\(clock,ierr\),dt=(\w+)\)",
                                    low):
                    raise T.Refused(f"{name}: time step call {text!r}")
                body.append(F.Stmt(st.line, f"{low.rsplit('dt=', 1)[1][:-1]} = nmp_glue_dt"))
                continue
            if low.startswith(("callmpas_timer", "callmpas_log_write")):
                continue
            m = re.match(r"^call(\w+)\((.*)\)$", low)
            if m and (m.group(1) in GLUE_ROUTINES or m.group(1) in NOAHMP_ROUTINES):
                io = "mpas_noahmp" if glue else "noahmpio"
                body.append(F.Stmt(st.line, f"call {m.group(1)}__{mode}({io})"))
                continue
            if m and (m.group(1) not in self.p.routines or m.group(1) == "noahmpdrivermain"):
                raise T.Refused(f"{name}: call {m.group(1)}")
            body.append(st)
        # the cell loops: each cell's own in the column phase, none in the single-thread phase
        out, k = [], 0
        while k < len(body):
            st = body[k]
            if _CELL_LOOP.match(st.text.strip()):
                end = _end_do(body, k)
                if mode == "col":
                    out.append(F.Stmt(st.line, "do i = icol, icol"))
                    out += body[k + 1:end + 1]
                k = end + 1
                continue
            out.append(st)
            k += 1
        r.body = out
        r.name = f"{name}__{mode}"
        if glue:
            for var in list(r.args):
                d = r.decls.get(var)
                if d is not None and d.base == "type" and d.typename in POOL_TYPES:
                    del r.decls[var]
                elif var in STEP_DUMMIES:
                    external[var] = T.Var(var, "int", code=f"g.{var}")
                    del r.decls[var]
                else:
                    raise T.Refused(f"{name}: dummy {var}")
            r.args = []
            for local, original in renames.items():
                if original == "mpas_noahmp":
                    v = T.Var(local, "type", typekey=self.p.type_key("noahmpio_type", "noahmpiovartype"),
                              code=local, dummy="struct")
                    external[local] = v
                elif original in MODULE_VARIABLES:
                    external[local] = T.Var(local, "float" if MODULE_VARIABLES[original] == "float" else "int",
                                            code=f"g.{original}")
            external["nmp_glue_dt"] = T.Var("nmp_glue_dt", "float", code="g.dt")
            for var in list(r.decls):
                d = r.decls[var]
                if d.pointer and var not in external:
                    if any(re.search(rf"\b{var}\b", st.text, re.I) for st in r.body):
                        raise T.Refused(f"{name}: pointer {var} never bound")
                    del r.decls[var]      # declared, never bound and never used (MPAS's isltyp in fromMPAS)
                    continue
                if var in external:
                    del r.decls[var]
                elif d.base == "type":
                    raise T.Refused(f"{name}: local of type {d.typename}")
            r.glue_constants = {local: self.constants[original] for local, original in renames.items()
                                if original in self.constants}
        else:
            r.glue_constants = {}
        external["icol"] = T.Var("icol", "int", code="icol")      # the phase's cell (the column phase's loops)
        r.glue_external = external
        r.glue_io = "mpas_noahmp" if glue else "noahmpio"
        r.glue_entry = name
        return r

    def _pool_var(self, var, d, ident, rank) -> T.Var:
        v = T.Var(var, T._kind_base(d), code="pools", deferred=True, rank=rank)
        v.io_id = ident
        v.arena = {"float": "_f", "int": "_i"}[T._kind_base(d)]
        return v

    # ------------------------------------------------------------------ emission
    def emit_types(self) -> str:
        lines = ["// MPAS pool fields the glue binds, in arenas laid out as NoahmpIO's (Fortran order, lower bounds 1)",
                 "struct NmpPools { float* _f; int* _i; double* _d; const NmpDesc* _desc; };",
                 "enum NmpPoolField {"]
        lines += [f"  {ident} = {k}," for k, ident in enumerate(self.pools)]
        lines += [f"  NMPPOOL_COUNT = {len(self.pools)}", "};",
                  "// MPAS configs, dimensions, module variables and the step's arguments the glue reads",
                  "struct NmpGlue {"]
        for name, ctype in self.glue.items():
            if ctype.startswith("char["):
                lines.append(f"  char {name}[{CHAR}];")
            else:
                lines.append(f"  {ctype} {name};")
        lines.append("};")
        return "\n".join(lines)

    def keep_used(self, functions: str):
        """Drop the pool fields no phase reads or writes (``scalars``, bound only to take ``qv``'s plane)."""
        self.pools = {k: v for k, v in self.pools.items() if re.search(rf"\b{k}\b", functions)}

    def table(self) -> str:
        record = {"pools": self.pools, "glue": self.glue,
                  "reads": {k: sorted(v) for k, v in sorted(self.reads.items())},
                  "written": {k: sorted(v) for k, v in sorted(self.written.items())}}
        return "// NMP_GLUE_TABLE " + json.dumps(record, sort_keys=True)


def _end_do(body, k):
    depth = 0
    for j in range(k + 1, len(body)):
        low = body[j].text.strip().lower()
        if re.match(r"^(\w+\s*:\s*)?do\b", low):
            depth += 1
        elif re.match(r"^end\s*do\b", low):
            if depth == 0:
                return j
            depth -= 1
    raise T.Refused(f"unclosed cell loop at line {body[k].line}")


class GlueEmitter(T.RoutineEmitter):
    """RoutineEmitter for a phase: external names are the kernel's, calls go to phases, STOP to ``nmp_stop``."""

    def __init__(self, tr, r, glue: Glue):
        self.glue = glue
        super().__init__(tr, r)
        self.scope.local_params.update(r.glue_constants)

    def emit(self) -> str:
        external = set(self.r.glue_external)
        saved = self.scope.vars
        self.scope.vars = {k: v for k, v in saved.items() if k not in external}
        try:
            # emit() declares every scope variable not a dummy: hide the external ones while it declares them
            sig = self.tr.signature(self.r, self.scope)
            self.tr.prototypes[f"nmp_{self.r.name}"] = sig + ";"
            for name, v in self.scope.vars.items():
                if name in self.r.args:
                    continue
                ctype = {"float": "float", "double": "double", "int": "int", "bool": "bool"}.get(v.base)
                if v.base == "char":
                    self.w(f"char {v.code}[{CHAR}] = {{0}};")
                elif v.dims:
                    size = 1
                    for _lo, ext in v.dims:
                        size *= ext
                    self.w(f"{ctype} {v.code}[{size}] = {{0}};")
                elif v.base == "type":
                    raise T.Refused(f"{self.r.name}: derived-type local {name}")
                else:
                    self.w(f"{ctype} {v.code} = 0;")
        finally:
            self.scope.vars = saved
        self.data_statements()
        self.block(self.r.body, 0, len(self.r.body))
        return f"{sig} {{\n" + "\n".join(self.lines) + "\n}\n"

    def simple(self, text, st):
        low = text.lower().strip()
        if re.match(r"^stop\b", low):
            import hashlib
            code = int(hashlib.sha1(f"{self.r.glue_entry}:{st.line}".encode()).hexdigest()[:6], 16) | 1
            self.w(f"if (nmp_stop == 0) nmp_stop = {code};   // {self.r.module}:{st.line} STOP")
            self.w("return;")
            return
        super().simple(text, st)

    def call(self, text):
        m = re.match(r"^(\w+)\s*\((\w+)\)\s*$", text)
        if m and "__" in m.group(1):
            callee = m.group(1).lower()
            io = self.resolve(F.parse_expr(m.group(2)))["code"]
            self.tr.reach(callee)
            self.w(f"nmp_{callee}({io}, pools, g, icol, nmp_stop);")
            self.w("if (nmp_stop) return;")
            return
        super().call(text)

    def lvalue(self, node, elem=None):
        info = self.resolve(node, want_lvalue=True)
        v = info["var"]
        if v.deferred and v.code == "pools":
            entry = self.r.glue_entry
            self.glue.written.setdefault(entry, set()).add(v.io_id)
        return super().lvalue(node, elem)


class GlueTranslator(T.Translator):
    """The column's Translator, also emitting the glue's phases (``<routine>__one`` / ``<routine>__col``)."""

    def __init__(self, program, glue: Glue):
        super().__init__(program)
        self.glue = glue

    def routine_scope(self, r):
        scope = super().routine_scope(r)
        for name, v in getattr(r, "glue_external", {}).items():
            scope.vars[name] = copy.copy(v)
        return scope

    def signature(self, r, scope):
        if not hasattr(r, "glue_external"):
            return super().signature(r, scope)
        return (f"NMP_DEVICE void nmp_{r.name}(NoahmpIOType& {r.glue_io}, const NmpPools& pools, const NmpGlue& g, "
                f"int icol, int& nmp_stop)")

    def translate_all(self, entries):
        for e in entries:
            self.reach(e)
        i = 0
        while i < len(self.reached):
            name = self.reached[i]
            if name not in self.p.routines and "__" in name:
                base, mode = name.rsplit("__", 1)
                self.p.routines[name] = self.glue.phase(base, mode)
            r = self.p.routines[name]
            try:
                emitter = GlueEmitter(self, r, self.glue) if hasattr(r, "glue_external") else T.RoutineEmitter(self, r)
                self.functions[name] = emitter.emit()
            except T.Refused as error:
                raise T.Refused(f"{r.module}.{r.name}: {error}") from None
            i += 1
        # which entry writes which pool field, through the phases it calls
        calls = {}
        for name in self.reached:
            if "__" in name:
                base = name.rsplit("__", 1)[0]
                calls.setdefault(base, set()).update(
                    c.rsplit("__", 1)[0] for c in re.findall(r"nmp_(\w+__(?:one|col))\(", self.functions[name]))
        written, reads = {}, {}
        for entry in ENTRIES:
            seen, todo = set(), [entry]
            while todo:
                x = todo.pop()
                if x in seen:
                    continue
                seen.add(x)
                todo += list(calls.get(x, ()))
            written[entry] = set().union(*(self.glue.written.get(x, set()) for x in seen))
            reads[entry] = {ident for name in self.reached if "__" in name and name.rsplit("__", 1)[0] in seen
                            for ident in re.findall(r"\bNMPPOOL_\w+", self.functions[name])}
        self.glue.written = written
        self.glue.reads = reads


def entries() -> list[str]:
    return [f"{name}__{mode}" for name in ENTRIES for mode in ("one", "col")]
