"""Functions no kernel reaches that call a math builtin Metal lacks.

CUDA compiles every function in a unit, and so does Metal, but Metal has no
binary64 ``sinh``, no ``asinhf``, ...: a function that calls one fails the
whole unit even when no kernel ever calls it (woof.ad's primal-math wrappers,
``p_sinh(double)`` beside ``p_sinh(float)``, in every generated unit).  Such a
function, and every function no kernel reaches that calls it, is dropped from
the translation.  A function a kernel does reach that calls one is refused by
name.

Reach is over-approximated: a call clang resolves follows its declaration; a
call it leaves unresolved (in a template) follows every function of that
name; a function's address taken counts as a call; a struct's destructor is
reached with its constructors.  A function dropped wrongly fails Metal's
compile with an undeclared name; it never changes a result.
"""

from __future__ import annotations

import functools
import re

_FUNCTIONS = ("FUNCTION_DECL", "CXX_METHOD", "FUNCTION_TEMPLATE", "CONSTRUCTOR", "CONVERSION_FUNCTION",
              "DESTRUCTOR")

#: a prelude definition: `<type> name(<first parameter type> ...`
_DEFINED = re.compile(r"\b(?:inline|static)\b[^;{()]*?\b([A-Za-z_]\w*)\s*\(\s*(?:const\s+)?"
                      r"(?:(?:device|thread|threadgroup|constant|AS)\s+)?(?:const\s+)?([A-Za-z_]\w*)")


_CONCRETE = frozenset({"float", "f32s", "f64", "half", "int", "uint", "long", "ulong", "short", "ushort",
                       "char", "uchar", "bool", "unsigned", "signed", "thread", "device", "constant",
                       "threadgroup", "void"})


#: a function-like macro: name, parameters, body (continuation lines joined)
_MACRO = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(([^)]*)\)((?:[^\n]*\\\n)*[^\n]*)", re.M)


def _expanded(text: str) -> str:
    """The definitions the prelude's function-like macros generate
    (``WOOF_F32S_VENDOR1(exp)``: ``static inline f32s expf(f32s a)``), each
    invocation outside a ``#define`` with its arguments substituted (``##``
    pasted), and the invocations those expand to, in turn."""
    macros, bodies = [], []
    for m in _MACRO.finditer(text):
        params = [p.strip() for p in m.group(2).split(",") if p.strip()]
        bodies.append((m.start(), m.end()))
        if params:
            macros.append((m.group(1), params, m.group(3).replace("\\\n", " ")))
    plain = list(text)
    for a, b in bodies:
        plain[a:b] = " " * (b - a)
    pending, out = "".join(plain), []
    for _ in range(4):
        made = []
        for name, params, body in macros:
            for call in re.finditer(rf"(?<![\w#])\b{name}\(([^()]*)\)", pending):
                args = [a.strip() for a in call.group(1).split(",")]
                if len(args) != len(params):
                    continue
                sub = body
                for p, a in zip(params, args):
                    sub = re.sub(rf"\b{p}\b", a, sub)
                made.append(sub.replace(" ## ", "").replace("##", ""))
        if not made:
            break
        out += made
        pending = "\n".join(made)
    return "\n".join(out)


@functools.lru_cache(maxsize=16)
def provided(prelude_text: str) -> dict:
    """name -> the first parameter types of the prelude's functions of that
    name (``*``: a macro, or a template's own parameter: any type), with the
    definitions its function-like macros generate."""
    out = {}
    for m in _DEFINED.finditer(prelude_text + "\n" + _expanded(prelude_text)):
        t = m.group(2)
        out.setdefault(m.group(1), set()).add(t if t in _CONCRETE else "*")
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", prelude_text, re.M):
        out.setdefault(m.group(1), set()).add("*")
    return out


def _has(have: dict, name: str, msl: str) -> bool:
    types = have.get(name, ())
    return msl in types or "*" in types


def _base_name(spelling: str) -> str:
    return spelling.split("<", 1)[0]


def _callee_name(call) -> str | None:
    kids = list(call.get_children())
    if not kids:
        return call.spelling or None
    callee = kids[0]
    while callee.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and list(callee.get_children()):
        callee = list(callee.get_children())[0]
    if callee.kind.name in ("MEMBER_REF_EXPR", "DECL_REF_EXPR", "OVERLOADED_DECL_REF"):
        if callee.spelling:
            return _base_name(callee.spelling)
        # a dependent member (`c.run(...)`, c a Col<N>): the name is the callee's last word
        words = [t.spelling for t in callee.get_tokens() if t.kind.name == "IDENTIFIER"]
        return words[-1] if words else None
    return _base_name(call.spelling) or None


class Reach:
    """Definitions in the unit and the calls between them."""

    def __init__(self, top, kernels):
        self.defs = {}                  # usr -> definition cursor
        self.by_name = {}               # name -> usrs
        self.dtors = {}                 # class usr -> destructor usrs
        stack = list(top)
        while stack:
            c = stack.pop()
            k = c.kind.name
            if k in _FUNCTIONS and c.is_definition():
                usr = c.get_usr()
                self.defs[usr] = c
                self.by_name.setdefault(_base_name(c.spelling), set()).add(usr)
                if k == "DESTRUCTOR" and c.semantic_parent is not None:
                    self.dtors.setdefault(c.semantic_parent.get_usr(), set()).add(usr)
            if k in ("LINKAGE_SPEC", "NAMESPACE", "STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE",
                     "CLASS_TEMPLATE_PARTIAL_SPECIALIZATION", "UNION_DECL"):
                stack.extend(c.get_children())
        #: names with a definition at global scope (``::name`` finds one)
        self.global_names = {c.spelling.split("<", 1)[0] for c in self.defs.values()
                             if c.semantic_parent is not None
                             and c.semantic_parent.kind.name in ("TRANSLATION_UNIT", "LINKAGE_SPEC")}
        #: usr -> what it may call (reach); usr -> the definitions its resolved calls name
        self.calls, self.exact = {}, {}
        for usr, c in self.defs.items():
            self.calls[usr], self.exact[usr] = self._callees(c)
        self.reached = self._close({k.get_usr() for k in kernels if k.get_usr() in self.defs})

    def _target(self, ref):
        if ref is None:
            return set()
        for d in (ref, ref.get_definition(), ref.canonical):
            if d is not None and d.get_usr() in self.defs:
                return {d.get_usr()}
        if ref.kind.name in _FUNCTIONS and not self._builtin(ref):
            # a template's specialization: its pattern, by name
            return set(self.by_name.get(_base_name(ref.spelling), ()))
        return set()

    @staticmethod
    def _builtin(ref) -> bool:
        """A global function declared, never defined, and no template's
        specialization (``sinh``, ``atomicAdd``): no definition of that
        name is reached through it."""
        if ref.kind.name != "FUNCTION_DECL" or ref.get_definition() is not None:
            return False
        if ref.semantic_parent is None or ref.semantic_parent.kind.name not in ("TRANSLATION_UNIT", "LINKAGE_SPEC"):
            return False
        return "<" not in ref.displayname.split("(", 1)[0]

    def _exact(self, ref):
        for d in (ref, ref.get_definition(), ref.canonical):
            if d is not None and d.get_usr() in self.defs:
                return {d.get_usr()}
        return set()

    def _callees(self, fn):
        out, exact = set(), set()
        for n in fn.walk_preorder():
            k = n.kind.name
            if k == "CALL_EXPR":
                ref = n.referenced
                if ref is not None:
                    found = self._target(ref)
                    out |= found
                    exact |= self._exact(ref)
                    if ref.kind.name == "CONSTRUCTOR" and ref.semantic_parent is not None:
                        out |= self.dtors.get(ref.semantic_parent.get_usr(), set())
                else:
                    name = _callee_name(n)
                    out |= set(self.by_name.get(name, ())) if name else set()
            elif k in ("DECL_REF_EXPR", "MEMBER_REF_EXPR") and n.referenced is not None \
                    and n.referenced.kind.name in _FUNCTIONS:
                out |= self._target(n.referenced)
                exact |= self._exact(n.referenced)
            elif k == "OVERLOADED_DECL_REF":
                out |= set(self.by_name.get(_base_name(n.spelling), ()))
        return out, exact

    def _close(self, seeds) -> set:
        seen, work = set(), list(seeds)
        while work:
            u = work.pop()
            if u in seen:
                continue
            seen.add(u)
            work.extend(self.calls.get(u, ()))
        return seen


def _first_param_type(t) -> str:
    """float or double for a float/double parameter, or a pointer to one
    (``atomicAdd(double*, double)``); else the canonical spelling."""
    c = t.get_canonical()
    if c.kind.name == "POINTER":
        c = c.get_pointee().get_canonical()
    return c.spelling.replace("const ", "").replace("volatile ", "").strip()


def missing_builtin_calls(fn, have: set, retain: bool, global_defs=frozenset()):
    """The calls in ``fn`` to a math builtin (declared, never defined in the
    unit) taking a float or double (or a pointer to one) that the prelude
    does not define: (call, name, MSL type).  A float argument with an
    unqualified call to a name without the C ``f`` suffix finds Metal's own
    overload (metal::sinh).  In a template, a dependent call qualified to the
    global namespace (``::sinh(x.v)``) needs a global function of that name
    when the template is parsed: none in the prelude or the unit
    (``global_defs``) is one Metal cannot build."""
    for n in fn.walk_preorder():
        if n.kind.name != "CALL_EXPR":
            continue
        if n.referenced is None:
            toks = [t.spelling for t in list(n.get_tokens())[:3]]
            if len(toks) == 3 and toks[0] == "::" and toks[2] == "(" and toks[1] not in have \
                    and toks[1] not in global_defs and re.fullmatch(r"[a-z]\w*", toks[1]):
                yield n, toks[1], "dependent"
            continue
        ref = n.referenced
        if ref.kind.name != "FUNCTION_DECL" or ref.get_definition() is not None:
            continue
        args = list(n.get_arguments())
        if not args:
            continue
        canon = _first_param_type(args[0].type)
        params = [p for p in ref.get_children() if p.kind.name == "PARM_DECL"]
        ptype = _first_param_type(params[0].type) if params else canon
        if ptype not in ("float", "double"):
            continue
        name = ref.spelling
        msl = "f64" if ptype == "double" else ("f32s" if retain else "float")
        if _has(have, name, msl) or (msl == "f32s" and _has(have, name, "float")):
            continue                # (a retain unit keeps some floats float: _keep_float_ranges)
        if ptype == "float" and not name.endswith("f") \
                and not any(t.spelling == "::" for t in list(n.get_tokens())[:2]):
            continue                # metal::name
        yield n, name, msl
