"""Metal address spaces for the pointers and references of a CUDA unit.

CUDA pointers are generic: one ``float*`` parameter may receive a global
buffer from one call and a per-thread array from another.  MSL requires an
address space on every pointer and reference (``device``, ``constant``,
``threadgroup``, ``thread``), and lets functions overload on them.  This pass
infers the spaces from how values actually flow, and gives each device
function one overload per distinct combination it is called with:

* seeds: a kernel's pointer parameters are ``device``; a local array or a
  local scalar bound to a reference is ``thread``; a ``__shared__`` array is
  ``threadgroup``; a program-scope table is ``constant``;
* flow: through pointer arithmetic, ``&x``/``*p``, subscripts, casts, local
  pointer variables (by their initialisers), and into callees' parameters
  (worklist over (function, parameter-spaces) instances, from the kernels);
* struct pointer fields are ``device`` (woof's accessor structs wrap kernel
  buffers), and a member function returning a reference or pointer into one
  returns ``device``;
* a *space-generic* struct (one whose pointer field is given pointers in two
  spaces: goddard's ``GArray`` wraps kernel buffers and local arrays) is a
  slot like a pointer: a parameter of its type takes the space of the
  argument's data, a local takes its initialiser's, and its methods return
  references into that space.  The translator gives the struct an address
  space template parameter (``__WS``).

A value whose space cannot be determined, or that receives two different
spaces where one is required, is a :class:`TranslationError` naming it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

DEVICE, CONSTANT, THREADGROUP, THREAD, NULL = "device", "constant", "threadgroup", "thread", "null"

_CASTS = ("CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR", "CXX_REINTERPRET_CAST_EXPR",
          "CXX_CONST_CAST_EXPR", "CXX_FUNCTIONAL_CAST_EXPR")
_INTEGER_KINDS = frozenset({"ULONG", "ULONGLONG", "LONG", "LONGLONG", "UINT", "INT", "USHORT",
                            "SHORT", "UCHAR", "CHAR_U", "CHAR_S", "SCHAR", "BOOL"})

#: arithmetic types: a value of one holds no data
_SCALAR_KINDS = _INTEGER_KINDS | {"FLOAT", "DOUBLE", "LONGDOUBLE", "HALF", "FLOAT16", "ENUM", "UINT128", "INT128",
                                  "CHAR16", "CHAR32", "WCHAR"}

_PASS_THROUGH = ("UNEXPOSED_EXPR", "PAREN_EXPR", "CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR",
                 "CXX_REINTERPRET_CAST_EXPR", "CXX_CONST_CAST_EXPR", "CXX_FUNCTIONAL_CAST_EXPR")


@dataclass
class FnInfo:
    cursor: object
    name: str
    #: (index, PARM_DECL cursor, "ptr" | "ref") for each pointer/reference parameter
    slots: list
    returns: str | None  # "ptr" | "ref" | None
    template: bool
    decls: list = field(default_factory=list)  # prototypes (non-definitions)


def _type_parameter(decl) -> bool:
    """``decl`` is declared as a template's type parameter itself (``_U a``), by value."""
    if decl.type.get_canonical().kind.name != "UNEXPOSED":
        return False
    refs = [c for c in decl.get_children() if c.kind.name == "TYPE_REF"]
    return len(refs) == 1 and refs[0].referenced is not None \
        and refs[0].referenced.kind.name == "TEMPLATE_TYPE_PARAMETER" \
        and decl.type.spelling.replace("const ", "").strip() == refs[0].referenced.spelling


def _is_this(e) -> bool:
    """The argument is ``this``, through casts and parentheses."""
    while e is not None and e.kind.name in _PASS_THROUGH:
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if len(kids) != 1:
            return False
        e = kids[0]
    return e is not None and e.kind.name == "CXX_THIS_EXPR"


def _is_deref_this(e) -> bool:
    """The argument is ``*this``, through casts and parentheses (a reference
    slot handed the object itself: woof.ad's ``rev_unary(*this, ...)``)."""
    while e is not None and e.kind.name in _PASS_THROUGH:
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if len(kids) != 1:
            return False
        e = kids[0]
    if e is None:
        return False
    toks = [t.spelling for t in e.get_tokens()]
    if e.kind.name == "UNARY_OPERATOR":
        kids = list(e.get_children())
        return toks[:1] == ["*"] and len(kids) == 1 and _is_this(kids[0])
    # in a template where the unit declares operator* overloads, the dependent `*this`
    # is a call to the unresolved operator (CALL_EXPR over `this` and an OVERLOADED_DECL_REF)
    return e.kind.name == "CALL_EXPR" and toks == ["*", "this"] \
        and any(c.kind.name == "CXX_THIS_EXPR" for c in e.get_children())


def _null_local(e):
    """The local variable an argument names, through implicit casts, or None."""
    while e is not None:
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if e.kind.name == "DECL_REF_EXPR":
            d = e.referenced
            return d if d is not None and d.kind.name == "VAR_DECL" else None
        if len(kids) == 1 and (e.kind.name.startswith("UNEXPOSED") or e.kind.name in (
                "PAREN_EXPR", "CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR")):
            e = kids[0]
            continue
        return None
    return None


def _null_literal(e) -> bool:
    """``nullptr`` (through implicit conversions and parentheses)."""
    for _ in range(8):
        if e.kind.name == "CXX_NULL_PTR_LITERAL_EXPR":
            return True
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if len(kids) != 1 or not (e.kind.name.startswith("UNEXPOSED") or e.kind.name in ("PAREN_EXPR", "CALL_EXPR")):
            return False
        if e.kind.name == "CALL_EXPR" and (e.referenced is None or e.referenced.kind.name != "CONSTRUCTOR"):
            return False
        e = kids[0]
    return False


def _empty_braces(e) -> bool:
    """An argument spelled ``{}``, or braces holding only numbers (RRFS NSSL's
    ``nssl_array<float, 1>(arena, {lo}, {hi})`` NsslIndices): a struct built
    over no data."""
    if [t.spelling for t in e.get_tokens()] == ["{", "}"]:
        return True
    while e.kind.name in ("UNEXPOSED_EXPR", "CALL_EXPR") and len(list(e.get_children())) == 1:
        e = next(e.get_children())
    return e.kind.name == "INIT_LIST_EXPR" and all(
        c.type.get_canonical().kind.name in _SCALAR_KINDS for c in e.get_children())


def _copied_local(e):
    """The local variable a by-value argument copies (through the implicit
    copy construction and casts), or None."""
    for _ in range(16):
        if e is None:
            return None
        if e.kind.name == "DECL_REF_EXPR":
            d = e.referenced
            return d if d is not None and d.kind.name == "VAR_DECL" else None
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if len(kids) != 1 or not (e.kind.name.startswith("UNEXPOSED") or e.kind.name in (
                "PAREN_EXPR", "CALL_EXPR", "CSTYLE_CAST_EXPR", "CXX_STATIC_CAST_EXPR")):
            return None
        if e.kind.name == "CALL_EXPR" and (e.referenced is None or e.referenced.kind.name != "CONSTRUCTOR"):
            return None
        e = kids[0]
    return None


def _indirection(t) -> str | None:
    kind = t.get_canonical().kind.name
    if kind == "POINTER":
        return "ptr"
    if kind in ("INCOMPLETEARRAY", "CONSTANTARRAY", "VARIABLEARRAY", "DEPENDENTSIZEDARRAY"):
        return "array"
    if kind == "LVALUEREFERENCE":
        return "ref"
    return None


def _subscripts_storage(base, depth) -> bool:
    """``base[k]`` indexes memory (an array or pointer), or an object whose
    ``operator[]`` hands out its own storage.  In a class template clang keeps
    ``(*this)[k]`` a subscript of the object: the operator decides."""
    kind = base.type.get_canonical().kind.name
    if kind in ("POINTER", "CONSTANTARRAY", "INCOMPLETEARRAY", "VARIABLEARRAY", "DEPENDENTSIZEDARRAY"):
        return True
    decl = base.type.get_canonical().get_declaration()
    if decl is None or decl.kind.name == "NO_DECL_FOUND":
        decl = base.type.get_declaration()
    if decl is None or decl.kind.name == "NO_DECL_FOUND":
        # in a class template `(*this)` has a dependent type: the class is this's pointee
        e = base
        while e is not None and e.kind.name in ("PAREN_EXPR", "UNEXPOSED_EXPR", "UNARY_OPERATOR"):
            if e.kind.name == "UNARY_OPERATOR" and next(e.get_tokens(), None) is not None \
                    and next(e.get_tokens()).spelling != "*":
                return False
            e = next(e.get_children(), None)
        if e is None or e.kind.name != "CXX_THIS_EXPR":
            return False
        decl = e.type.get_pointee().get_declaration()
    if decl is None or decl.kind.name == "NO_DECL_FOUND":
        return False
    ops = [m for m in decl.get_children() if m.spelling == "operator[]"
           and m.kind.name in ("CXX_METHOD", "FUNCTION_TEMPLATE")]
    for m in ops:
        values = [next(r.get_children(), None) for r in m.walk_preorder() if r.kind.name == "RETURN_STMT"]
        if not values or not all(v is not None and _this_rooted(v, depth + 1) for v in values):
            return False
    return bool(ops)


def _this_rooted(e, depth=0) -> bool:
    """Whether an expression addresses the object's own storage (a member
    array of ``this``, ``(*this)[k]`` through a reference-returning member
    operator that itself hands out own storage, ``raw + k``): a method
    qualified for an object in device memory sees that storage in device
    memory.  A pointer or reference member holds its own space and is not
    the object's (urban BEP's ``BepArray::operator()`` returns
    ``(*this)[index]``, whose ``operator[]`` returns ``p[i]``: the data's space)."""
    if depth > 4:
        return False
    for _ in range(32):
        if e is None:
            return False
        k = e.kind.name
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if k == "CXX_THIS_EXPR":
            return True
        if k == "MEMBER_REF_EXPR":
            d = e.referenced
            if d is not None and d.kind.name == "FIELD_DECL" and _indirection(d.type) in ("ptr", "ref"):
                return False
            if not kids:
                return d is not None and d.kind.name == "FIELD_DECL"   # implicit this
            e = kids[0]
        elif k in _PASS_THROUGH or k == "UNARY_OPERATOR" or k == "ARRAY_SUBSCRIPT_EXPR":
            if not kids:
                return False
            if k == "ARRAY_SUBSCRIPT_EXPR" and not _subscripts_storage(kids[0], depth):
                return False
            e = kids[0] if k == "ARRAY_SUBSCRIPT_EXPR" else kids[-1]
        elif k == "BINARY_OPERATOR" and len(kids) == 2:
            data = [c for c in kids if c.type.get_canonical().kind.name not in _INTEGER_KINDS]
            if len(data) != 1:
                return False
            e = data[0]                                     # `raw + k`
        elif k == "CALL_EXPR" and kids:
            ref = e.referenced
            if ref is None or ref.kind.name != "CXX_METHOD" or _indirection(ref.result_type) not in ("ptr", "ref"):
                return False
            body = ref.get_definition() or ref
            values = [next(r.get_children(), None) for r in body.walk_preorder() if r.kind.name == "RETURN_STMT"]
            if not values or not all(v is not None and _this_rooted(v, depth + 1) for v in values):
                return False                                # the member hands out what a pointer field holds
            head = kids[0]
            while head.kind.name == "UNEXPOSED_EXPR" and len(list(head.get_children())) == 1:
                head = next(head.get_children())
            if head.kind.name == "MEMBER_REF_EXPR" and head.referenced == ref:
                inner = list(head.get_children())
                if not inner:
                    return True                             # `at(k)` on this
                e = inner[0]
            else:
                e = kids[0]                                 # `(*this)[k]`: the object first
        else:
            return False
    return False


def _call_arguments(node) -> list:
    """A call's arguments, one per callee parameter: a member operator call
    (`s = "text"`, `a[i]`) lists its object first, before the parameters."""
    args = list(node.get_arguments())
    ref = node.referenced
    if ref is not None and ref.kind.name == "CXX_METHOD" and ref.spelling.startswith("operator") \
            and len(args) == len([p for p in ref.get_children() if p.kind.name == "PARM_DECL"]) + 1:
        return args[1:]
    return args


_VECTOR_TYPE = re.compile(r"(?:u?char|u?short|u?int|u?long|longlong|ulonglong|float|double)[1-4]")


def _record_name(t):
    """The struct a type names, through pointers, references, arrays and
    qualifiers, as its unqualified template name (``RevTape<T>*`` and
    ``ad::RevTape<float>&``: ``RevTape``); None for a non-struct."""
    for _ in range(8):
        c = t.get_canonical()
        if c.kind.name in ("POINTER", "LVALUEREFERENCE", "RVALUEREFERENCE"):
            t = t.get_pointee()
            continue
        if c.kind.name in ("CONSTANTARRAY", "INCOMPLETEARRAY", "VARIABLEARRAY", "DEPENDENTSIZEDARRAY"):
            t = c.element_type
            continue
        break
    c = t.get_canonical()
    if c.kind.name == "RECORD":
        d = c.get_declaration()
        return d.spelling.split("<", 1)[0] if d is not None and d.spelling else None
    if c.kind.name in ("UNEXPOSED", "ELABORATED", "DEPENDENT") or t.kind.name in ("UNEXPOSED", "ELABORATED"):
        m = re.search(r"(?:^|::|\s)([A-Za-z_]\w*)\s*<", t.spelling)
        return m.group(1) if m else None
    return None


def _null_operand(cast) -> bool:
    """The operand of ``cast`` is ``nullptr``, ``NULL`` or the literal 0."""
    kids = [k for k in cast.get_children() if k.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
    e = kids[-1] if kids else None
    while e is not None and e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(e.get_children())) == 1:
        e = next(e.get_children())
    if e is None:
        return False
    if e.kind.name in ("CXX_NULL_PTR_LITERAL_EXPR", "GNU_NULL_EXPR"):
        return True
    return e.kind.name == "INTEGER_LITERAL" and [t.spelling for t in e.get_tokens()] == ["0"]


def _dependent(t) -> bool:
    """A type known only at a template's instantiation (clang spells it
    ``<dependent type>``)."""
    return t.kind.name == "DEPENDENT" or "<dependent type>" in t.spelling


_ARRAY_KINDS = ("CONSTANTARRAY", "DEPENDENTSIZEDARRAY", "INCOMPLETEARRAY", "VARIABLEARRAY")


def _word_pointer(t) -> bool:
    """A pointer to 64-bit integers: a buffer of addresses as words."""
    c = t.get_canonical()
    return c.kind.name == "POINTER" and c.get_pointee().kind.name in ("LONG", "ULONG", "LONGLONG", "ULONGLONG")


def _pointer_valued(e) -> bool:
    """``e`` is a pointer: by its type (an array decays to one), or, in a
    template where ``&val`` has a dependent type, by an address-of."""
    if _indirection(e.type) in ("ptr", "array") or e.type.get_canonical().kind.name in _ARRAY_KINDS:
        return True
    while e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(e.get_children())) == 1:
        e = next(e.get_children())
    first = next(e.get_tokens(), None)
    return e.kind.name == "UNARY_OPERATOR" and first is not None and first.spelling == "&"


def _template_typed_name(e) -> bool:
    """``e`` names a variable or parameter of a template type parameter's
    type (woof.ad's generated ``YsuCol{ws_xkzh}`` with ``_AdP55 ws_xkzh``):
    whether it is a pointer, and into which space, is the instantiation's."""
    while e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(e.get_children())) == 1:
        e = next(e.get_children())
    if e.kind.name != "DECL_REF_EXPR" or e.referenced is None \
            or e.referenced.kind.name not in ("PARM_DECL", "VAR_DECL"):
        return False
    t = e.referenced.type
    if t.get_canonical().kind.name in _ARRAY_KINDS:
        return False    # ``T a[2]``: an array of them is an address the unit owns
    return t.get_canonical().spelling.startswith("type-parameter-") or t.kind.name == "AUTO" \
        and t.get_canonical().kind.name in ("UNEXPOSED", "DEPENDENT")


def holds_pointer(t, template_of=lambda name: None, depth=0) -> bool:
    """A struct, or an array of structs, with a pointer among its fields at any depth.

    ``template_of``: a name's class template, for a type clang has not instantiated."""
    c = t.get_canonical()
    while c.kind.name in _ARRAY_KINDS:
        c = c.element_type.get_canonical()
    if depth > 8 or _indirection(c) == "ref":
        return False
    fields = [f.type for f in c.get_fields()] if c.kind.name == "RECORD" else []
    if not fields:
        cls = template_of(_record_name(c) or "")
        fields = [f.type for f in cls.get_children() if f.kind.name == "FIELD_DECL"] if cls is not None else []
    for f in fields:
        inner = f.get_canonical()
        while inner.kind.name in _ARRAY_KINDS:
            inner = inner.element_type.get_canonical()
        if inner.kind.name == "POINTER" or holds_pointer(f, template_of, depth + 1):
            return True
    return False


def _pointer_record(t):
    """The struct a pointer type points to (``RevTape<T>*``: ``RevTape``), else None."""
    if _indirection(t) != "ptr":
        return None
    return _record_name(t.get_pointee())


class SpaceAnalysis:
    def __init__(self, rewriter):
        self.rw = rewriter
        self.ci = rewriter.ci
        self.functions: dict[str, FnInfo] = {}
        self.by_name: dict[str, list[FnInfo]] = {}
        self.instances: dict[str, set] = {}
        self.returns: dict[tuple, str | None] = {}
        self._work: list = []
        self._analysing: set = set()
        #: pointer locals initialised with nullptr (a fallback space when handed on)
        self.null_locals: set = set()
        #: (instance, usr) of space-generic locals declared over nullptr, given device until assigned
        self.null_generic_locals: set = set()
        #: (function usr, instance spaces) -> the data space a by-value space-generic return holds
        self.greturns: dict = {}
        #: (start, end) of a nullptr argument -> the cast's opening text
        self.null_casts: dict = {}
        #: function USR -> const pointer parameters read through __woof_vptr
        self.variant: dict = {}
        #: pointer field USR -> spaces aggregate initialisers give it
        self.field_spaces: dict = {}
        #: reference member key -> spaces its constructors bind it to
        self.ref_field_spaces: dict = {}
        #: field_key of a plain struct's space-generic member -> spaces of the data stored in it
        self.gfield_spaces: dict = {}
        #: ... -> {space: the line of its first store}, for a refusal to name
        self.gfield_sites: dict = {}
        #: field_key -> USRs of the function-local arrays that give the field thread pointers
        #: (None: a thread pointer from anything else); the translator's slot_arrays
        self.field_thread_arrays: dict = {}
        #: function-local arrays placed in their thread's device slot (the translator's slot_arrays)
        self.slot_arrays = frozenset(getattr(rewriter, "_slot_arrays", ()) or ())
        #: instance -> field_key -> the spaces the instance's walk stores in the field (see run)
        self.field_stores: dict = {}
        #: the instances run() assumes for functions no kernel reaches
        self._assumed: set = set()
        #: local pointer/reference variable usr -> spaces it took (all instances)
        self.var_spaces: dict = {}
        #: function usr -> PARM_DECLs copied to a thread local at entry
        self.localised: dict = {}
        #: (function usr, instance spaces) -> {(start, end) of a pointer cast:
        #: spaces its operand took}
        self.cast_spaces: dict = {}
        #: instance -> {local var usr: spaces it took in that instance}
        self.inst_var_spaces: dict = {}
        #: method usr -> non-thread spaces its object lives in at some call
        self.this_spaces: dict = {}
        #: method usr -> calls in it that pass ``this`` as a pointer:
        #: (instance, callee, argument spaces, the slots ``this`` fills)
        self.this_calls: dict = {}
        #: the unit dereferences integer addresses (host-built pointer tables)
        self.address_casts = False
        #: instances (function usr, spaces) whose bodies cast an integer to
        #: an address; None among them: a cast outside every instance
        self.casting_instances: set = set()
        #: instance -> the instances it requested (its calls)
        self.instance_calls: dict = {}
        #: space-generic struct names (the translator's detection pass)
        self.generic = set(getattr(rewriter, "generic_structs", ()) or ())
        self._instance = None
        self.kernel_cursors: list = []
        #: (function usr, parameter index) -> functions passed by name there (lazy)
        self._passed_functions = None
        #: struct names whose objects only live in a function's storage (local_only)
        self._local_only = None
        self._slotted = frozenset()

    def local_only(self) -> frozenset:
        """Structs whose objects only ever live in a function's own storage
        (woof.ad's ``RevTape<T> _ad_tape(...)``, a kernel local): declared as
        a local somewhere (or held by value in such a struct), and never a
        kernel parameter's pointee, a program-scope or ``__shared__``
        variable, held by value in a struct that is not one, pointed to from a
        struct in device memory, the target of a cast, or a CUDA vector type.
        A pointer to one points into thread memory."""
        if self._local_only is not None:
            return self._local_only
        locals_, barred, held, pointed = set(), set(), {}, {}
        stack = [c for c in self.rw.tu.cursor.get_children() if self.rw.main_file(c)]
        while stack:
            c = stack.pop()
            k = c.kind.name
            if k == "VAR_DECL":
                name = _record_name(c.type)
                parent = c.semantic_parent
                shared = any(a.kind.name == "ANNOTATE_ATTR" and a.spelling == "woof_shared" for a in c.get_children())
                if name is not None:
                    if shared or parent is None or parent.kind.name in (
                            "TRANSLATION_UNIT", "NAMESPACE", "LINKAGE_SPEC", "STRUCT_DECL", "CLASS_DECL",
                            "CLASS_TEMPLATE", "CLASS_TEMPLATE_PARTIAL_SPECIALIZATION"):
                        barred.add(name)
                    elif _indirection(c.type) is None:
                        locals_.add(name)
            elif k == "FIELD_DECL" and _indirection(c.type) in (None, "array"):
                name = _record_name(c.type)
                parent = c.semantic_parent
                if name is not None:
                    # held by value: as local as the struct holding it
                    holder = parent.spelling.split("<", 1)[0] if parent is not None and parent.spelling else None
                    if holder:
                        held.setdefault(name, set()).add(holder)
                    else:
                        barred.add(name)
            elif k == "FIELD_DECL" and _indirection(c.type) == "ptr":
                name = _pointer_record(c.type)
                parent = c.semantic_parent
                if name is not None:
                    # pointed to from a struct: not local when that struct lives in
                    # device memory (a kernel parameter's pointee and what it points to);
                    # woof.ad's RevInPtr{&tape, ...} wrappers, kernel temporaries, keep
                    # RevTape local
                    holder = parent.spelling.split("<", 1)[0] if parent is not None and parent.spelling else None
                    if holder:
                        pointed.setdefault(name, set()).add(holder)
                    else:
                        barred.add(name)
            elif k == "PARM_DECL" and c.semantic_parent is not None \
                    and c.semantic_parent.get_usr() in self._kernel_usrs():
                name = _record_name(c.type)
                if name is not None:
                    barred.add(name)
            elif k in ("CSTYLE_CAST_EXPR", "CXX_REINTERPRET_CAST_EXPR", "CXX_STATIC_CAST_EXPR"):
                name = _pointer_record(c.type)
                # a null pointer spelled with its type (woof.ad's generated
                # ``(ad_t*)nullptr``) points at no object anywhere
                if name is not None and not _null_operand(c):
                    barred.add(name)
            stack.extend(c.get_children())
        # CUDA's vector types (float2, uint4) are the element types of device
        # arrays: never local-only, whatever locals hold them
        barred |= {n for n in locals_ | set(held) if _VECTOR_TYPE.fullmatch(n)}
        # a template kernel's `T* buf` names no struct until a name expression
        # instantiates it (`k<S>`): the structs named there are kernel pointees
        for expr in getattr(self.rw, "name_expressions", ()) or ():
            barred |= set(re.findall(r"[A-Za-z_]\w*", expr.partition("<")[2]))
        # pointed to from a struct that lives in device memory (barred, or
        # itself pointed to from one): device memory too
        propagated = set()
        while True:
            more = {name for name, holders in pointed.items() if name not in barred and holders & barred}
            if not more:
                break
            barred |= more
            propagated |= more
        # declared as a local, but pointed to from a struct in device memory, and the
        # object hands its own address out: the local lives in a device slot (slotted)
        self._slotted = frozenset(n for n in propagated & locals_ if self._address_escapes(n))
        local = (locals_ | set(held)) - barred
        # a holder no translation unit declares (a header struct this unit never
        # instantiates: the compat header's ColCellRev4L in sfclay_ad) or makes
        # only as a temporary lives in thread memory: it bars nothing it holds
        known = locals_ | set(held) | barred
        while True:
            dropped = {name for name in local if any(h not in local and h in known for h in held.get(name, ()))}
            if not dropped:
                break
            local -= dropped
        self._local_only = frozenset(local)
        self._known_records = frozenset(known)
        return self._local_only

    def objectless(self, name) -> bool:
        """No object of struct ``name`` exists anywhere in the unit (no local, kernel
        parameter, program-scope variable, by-value field or cast target): a pointer to
        it holds nullptr on every path.  woof.ad's RevTape in a tangent-only unit, whose
        unused RevVar overloads still compile; thread memory is the space whose
        unqualified methods they call."""
        self.local_only()
        return name is not None and name not in self._known_records

    def slotted(self) -> frozenset:
        """Structs whose function locals live in a per-thread device slot
        (Metal only; the CUDA source is unchanged): a struct declared as a
        local whose objects are pointed to from a struct in device memory --
        woof.ad's ``RevTape<T> tape(...)`` in a kernel whose ``RevVar``
        values live in a device workspace (each holds ``&tape``).  A thread
        pointer cannot be stored in device memory, so the tape is placed in
        device memory instead (the translator's slot_locals)."""
        self.local_only()
        return self._slotted

    def _address_escapes(self, name) -> bool:
        """An object of struct ``name`` gives its address away: a method uses
        ``this`` as a pointer value (``RevVar<T>(v, i, this)``), or a local is
        addressed (``&tape``).  ``*this`` (``return *this;``) hands out a
        reference, not the address, and does not count."""
        stack = [(c, None) for c in self.rw.tu.cursor.get_children() if self.rw.main_file(c)]
        while stack:
            c, parent = stack.pop()
            k = c.kind.name
            # `this` as a pointer value (stored, passed): not a member access, and not
            # `*this` (a reference to the object, returned or passed by reference)
            if k == "CXX_THIS_EXPR" and parent is not None and parent.kind.name != "MEMBER_REF_EXPR" \
                    and not _is_deref_this(parent) and _pointer_record(c.type) == name:
                return True
            if k == "UNARY_OPERATOR" and _pointer_record(c.type) == name:
                toks = [t.spelling for t in c.get_tokens()]
                if toks[:1] == ["&"]:
                    return True
            stack.extend((x, c) for x in c.get_children())
        return False

    def _kernel_usrs(self) -> set:
        return {k.get_usr() for k in (self.kernel_cursors or getattr(self.rw, "_kernel_cursors", ()) or ())}

    # ---------------------------------------------------------- collection
    def collect(self, cursors):
        K = self.ci.CursorKind
        for c in cursors:
            if c.kind in (K.NAMESPACE, K.LINKAGE_SPEC, K.STRUCT_DECL, K.CLASS_DECL, K.CLASS_TEMPLATE,
                          K.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION):
                if c.spelling in self.generic:
                    continue        # its methods are templated on the space instead
                self.collect(list(c.get_children()))
                continue
            if c.kind not in (K.FUNCTION_DECL, K.FUNCTION_TEMPLATE, K.CXX_METHOD, K.CONSTRUCTOR,
                              K.CONVERSION_FUNCTION) \
                    or self.rw.is_kernel(c):
                continue
            params = [p for p in c.get_children() if p.kind == K.PARM_DECL]
            # An array parameter is a pointer (C's decay); it binds like one.
            # A pointer to pointers is a kernel's address table passed on
            # (__woof_addr_table, rewritten by the translator): no space slot.
            # A const reference to a space-generic struct binds as its value
            # (RRFS MYNN v6.1.1's mynn_col_view(const MynnArray<float,3>& a)):
            # the translator drops the `&` (const_generic_ref), so the slot is
            # the data's space, not the object's.
            slots = [(i, p, "ptr" if _indirection(p.type) == "array" else _indirection(p.type))
                     for i, p in enumerate(params) if _indirection(p.type) and not _is_table(p.type)
                     and not self.const_generic_ref(p.type)]
            slots += [(i, p, "gstruct") for i, p in enumerate(params)
                      if (not _indirection(p.type) or self.const_generic_ref(p.type))
                      and self.generic_name(p.type)]
            slots.sort(key=lambda slot: slot[0])
            if c.kind == K.CONSTRUCTOR:
                returns = None
            elif c.kind in (K.FUNCTION_DECL, K.CXX_METHOD, K.CONVERSION_FUNCTION):
                returns = _indirection(c.result_type)
            else:
                returns = _template_return(c)
            # Every function is collected, pointer-free ones too: their
            # bodies pass local addresses to the ones that are not.
            key = c.get_usr()
            info = self.functions.get(key)
            if info is None:
                info = FnInfo(c, c.spelling, slots, returns, c.kind == K.FUNCTION_TEMPLATE)
                self.functions[key] = info
                self.by_name.setdefault(c.spelling, []).append(info)
            if c.is_definition():
                if info.cursor is not c:
                    info.decls.append(info.cursor)
                info.cursor = c
                info.slots = slots
                self.localised[key] = self._reassigned_const_pointers(c, slots)
            else:
                info.decls.append(c)

    def _reassigned_const_pointers(self, fn, slots):
        """Pointer-to-const parameters the body assigns to.  Metal has no
        generic pointer, so `a = b` between parameters that arrive in
        different address spaces cannot compile; such a parameter is read
        through a thread-local copy of its one pointee instead (the pointee
        is const, so no write is lost).  A parameter indexed or offset
        beyond its first element is refused: one copied element would not
        hold the rest."""
        K = self.ci.CursorKind
        params = {p.get_usr(): p for _, p, ind in slots
                  if ind == "ptr" and p.type.get_pointee().is_const_qualified()}
        if not params:
            return []
        assigned = set()
        for node in fn.walk_preorder():
            if node.kind == K.BINARY_OPERATOR:
                kids = list(node.get_children())
                toks = [t.spelling for t in node.get_tokens()]
                if len(kids) == 2 and kids[0].kind == K.DECL_REF_EXPR and kids[0].referenced is not None:
                    usr = kids[0].referenced.get_usr()
                    lhs_end = kids[0].extent.end.offset
                    op = next((t.spelling for t in node.get_tokens()
                               if t.extent.start.offset >= lhs_end), None)
                    if usr in params and op == "=":
                        assigned.add(usr)
        indexed = set()
        for usr in assigned:
            for node in fn.walk_preorder():
                if node.kind == K.ARRAY_SUBSCRIPT_EXPR:
                    kids = list(node.get_children())
                    base = kids[0] if kids else None
                    while base is not None and base.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR"):
                        inner = list(base.get_children())
                        base = inner[0] if inner else None
                    if base is not None and base.kind == K.DECL_REF_EXPR and base.referenced is not None \
                            and base.referenced.get_usr() == usr:
                        if self.rw.src(kids[1]).strip() != "0":
                            indexed.add(usr)
        # Indexed past element 0: a variant pointer (one pointer per address
        # space and a tag, prelude __woof_vptr) -- what a CUDA generic pointer is.
        if indexed:
            self.variant[fn.get_usr()] = [params[u] for u in sorted(indexed)]
        return [params[u] for u in sorted(assigned - indexed)]

    def resolve(self, ref) -> FnInfo | None:
        if ref is None:
            return None
        info = self.functions.get(ref.get_usr())
        if info is not None:
            return info
        # A template specialisation: clang names its template (exactly,
        # among same-arity overloads: RRFS smoke's sd_sequence for
        # FPlumeVector and for FVector)...
        info = self.functions.get(self._pattern_usr(ref))
        if info is not None:
            return info
        # ... else its template by name and arity.
        nparams = len([a for a in ref.get_arguments()]) if hasattr(ref, "get_arguments") else None

        def by_arity(candidates):
            if len(candidates) > 1 and nparams is not None:
                candidates = [f for f in candidates
                              if len([p for p in f.cursor.get_children()
                                      if p.kind == self.ci.CursorKind.PARM_DECL]) == nparams]
            return candidates[0] if len(candidates) == 1 else None

        found = None
        if ref.kind.name in ("CXX_METHOD", "CONSTRUCTOR") and ref.semantic_parent is not None:
            # a method or constructor of a class template's specialisation
            # (deng's `DengArray<float>::operator()`, flg_column's
            # `FLGPtr<float>(T*, int)`): the class template's own
            owner = ref.semantic_parent.spelling.split("<", 1)[0]
            name = ref.spelling.split("<", 1)[0]     # a constructor is spelled `FLGPtr<T>`
            found = by_arity([f for f in self.functions.values()
                              if f.name.split("<", 1)[0] == name and f.cursor.semantic_parent is not None
                              and f.cursor.semantic_parent.kind.name == "CLASS_TEMPLATE"
                              and f.cursor.semantic_parent.spelling == owner])
        if found is None:
            found = by_arity([f for f in self.by_name.get(ref.spelling, []) if f.template])
        return found

    def _member_fitting(self, call) -> list:
        """The methods a dependent member call may name: by name and argument count."""
        kids = list(call.get_children())
        if not kids or kids[0].kind.name != "MEMBER_REF_EXPR":
            return []
        callee = kids[0]
        named = [c.spelling for c in callee.get_children() if c.kind.name == "OVERLOADED_DECL_REF"]
        words = [t.spelling for t in callee.get_tokens() if t.kind.name == "IDENTIFIER"]
        name = callee.spelling or (named[0] if named else words[-1] if words else "")
        nargs = len(list(call.get_arguments())) or (len(kids) - 1)
        fitting = []
        if "_generic_methods" not in self.__dict__:
            # a space-generic struct's methods are templated on the space, not collected (collect)
            self._generic_methods = {}
            for c in self.rw.tu.cursor.walk_preorder():
                if c.kind.name == "CLASS_TEMPLATE" and c.spelling in self.generic and c.is_definition():
                    for m in c.get_children():
                        if m.kind.name in ("CXX_METHOD", "FUNCTION_TEMPLATE"):
                            self._generic_methods.setdefault(m.spelling, []).append(
                                FnInfo(cursor=m, name=m.spelling, slots=[], returns=None, template=False))
        for info in self.by_name.get(name, []) + self._generic_methods.get(name, []):
            parent = info.cursor.semantic_parent
            if parent is None or parent.kind.name not in ("STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE"):
                continue
            params = [c for c in info.cursor.get_children() if c.kind.name == "PARM_DECL"]
            required = sum(1 for c in params if not any(t.spelling == "=" for t in c.get_tokens()))
            if required <= nargs <= len(params):
                fitting.append(info)
        return fitting

    def resolve_call(self, call) -> FnInfo | None:
        """The function a CALL_EXPR calls.  A call that depends on template
        parameters has no resolved declaration; then the callee expression's
        declaration, or the overload/template of that name whose parameter
        count fits the call's arguments."""
        if call.referenced is not None:
            # Resolved by clang: one of ours, or a method, operator or
            # builtin this pass does not track.
            return self.resolve(call.referenced)
        kids = list(call.get_children())
        if not kids:
            return None
        callee = kids[0]
        while callee.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and list(callee.get_children()):
            callee = list(callee.get_children())[0]
        nargs = len(list(call.get_arguments())) or (len(kids) - 1)
        candidates = []
        if callee.kind.name == "OVERLOADED_DECL_REF":
            for i in range(callee.get_num_overloaded_decls()):
                info = self.functions.get(callee.get_overloaded_decl(i).get_usr())
                if info is not None:
                    candidates.append(info)
        else:
            if callee.referenced is not None:
                info = self.functions.get(callee.referenced.get_usr())
                if info is not None:
                    return info
            tokens = list(callee.get_tokens())
            name = tokens[0].spelling if tokens else callee.spelling
            if callee.kind.name == "MEMBER_REF_EXPR":
                # a dependent member call (`tape->find_store(p, &i)`, tape a RevTape<T>*):
                # the member's name, the callee's last word
                words = [t.spelling for t in tokens if t.kind.name == "IDENTIFIER"]
                named = [c.spelling for c in callee.get_children() if c.kind.name == "OVERLOADED_DECL_REF"]
                # (with explicit template arguments, the name the OVERLOADED_DECL_REF holds:
                # `column.f_nssl_2mom_phase<Phase>(...)`'s last word is Phase)
                name = callee.spelling or (named[0] if named else words[-1] if words else name)
            candidates = list(self.by_name.get(name, []))
        fitting = []
        for info in candidates:
            params = [c for c in info.cursor.get_children() if c.kind.name == "PARM_DECL"]
            required = sum(1 for c in params if not any(t.spelling == "=" for t in c.get_tokens()))
            if required <= nargs <= len(params):
                fitting.append(info)
        if len(fitting) > 1 and callee.kind.name == "MEMBER_REF_EXPR":
            # a dependent member call names the method of its object's struct (a flattened base's
            # methods are copied into the derived struct: RRFS NSSL's
            # `column.f_nssl_2mom_phase<Phase>(...)` on an NsslColumn, not the NsslState original)
            obj = next((c for c in callee.get_children() if c.kind.name not in (
                "OVERLOADED_DECL_REF", "TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")), None)
            owner = _record_name(obj.type) if obj is not None else None
            own = [info for info in fitting if owner is not None and info.cursor.semantic_parent is not None
                   and info.cursor.semantic_parent.spelling.split("<", 1)[0] == owner]
            if own:
                fitting = own
        # the overloads a dependent free call may name (an unresolved lookup:
        # OVERLOADED_DECL_REF, or a DECL_REF_EXPR with no declaration)
        self._last_fitting = fitting if callee.kind.name in ("OVERLOADED_DECL_REF", "DECL_REF_EXPR") else []
        return fitting[0] if len(fitting) == 1 else None

    # ---------------------------------------------------------- analysis
    def run(self, kernels):
        self.kernel_cursors = list(kernels)
        for fn in self.kernel_cursors:
            self._instance = (fn.get_usr(), ())
            env = {}
            for p in fn.get_children():
                if p.kind == self.ci.CursorKind.PARM_DECL and _indirection(p.type) in ("ptr", "array"):
                    env[p.get_usr()] = DEVICE
            self.walk(fn, env)
        self.drain()
        self._slotted_this_spaces()
        self._implicit_this_spaces()
        self._this_arguments()
        # Functions no kernel reaches still have to compile: give them the
        # all-device instance and follow their calls too.
        self._instance = None
        pruned = getattr(self.rw, "pruned", {})
        for usr, info in list(self.functions.items()):
            if usr not in self.instances and usr not in pruned:
                # pointers default to buffers; references to objects (locals); a function
                # the translation drops (prune.py) is not compiled, so not analysed
                spaces = tuple(self._assumed_slot_space(info, parm, ind) for _, parm, ind in info.slots)
                self._assumed.add((usr, spaces))
                self.request(info, spaces, None)
        self.drain()
        self._implicit_this_spaces()
        self._this_arguments()
        # ... but a class template's member is compiled only where it is used: what an
        # assumed copy of the template's own member would store in its pointer field is
        # no evidence of the field's space (woof.ad's RevVar(T, uint32_t, RevTape<T>* t)
        # is handed only the kernel's local tape; RevInPtr's vout only by unused
        # converters).  What other code stores there is, kernel-reached or not: the walk
        # does not follow every call into a template (RRFS MYNN v6.1.1's kernels reach
        # MynnColumn<N>'s f_mynnedmf_diags2d, which hands MynnOptionalRef<float> its
        # thread locals, through rrfs_mynnedmf_column<N>)
        evidence = self._evidenced_field_spaces()
        for key in list(self.field_spaces):
            if self._class_template(key[0]) is not None:
                if evidence.get(key):
                    self.field_spaces[key] = set(evidence[key])
                else:
                    del self.field_spaces[key]      # a field nothing gives anything

    def _field_evidence(self, key, sp):
        """Note that the walk of the current instance stores a pointer into ``sp`` in field ``key``."""
        self.field_stores.setdefault(self._instance, {}).setdefault(key, set()).add(sp)

    def _evidenced_field_spaces(self) -> dict:
        """field_key -> the spaces stored in it by any instance but an assumed copy of a
        member of the field's own struct that only the assumption (or another such copy) calls."""
        def owner(inst):
            info = self.functions.get(inst[0]) if inst else None
            parent = info.cursor.semantic_parent if info is not None else None
            return parent.spelling.split("<", 1)[0] if parent is not None else None
        callers = {}
        for caller, calls in self.instance_calls.items():
            for inst in calls:
                callers.setdefault(inst, set()).add(caller)
        out = {}
        for inst, stores in self.field_stores.items():
            for key, spaces in stores.items():
                guessed = inst in self._assumed and owner(inst) == key[0] and all(
                    c is None or (c in self._assumed and owner(c) == key[0]) for c in callers.get(inst, ()))
                if not guessed:
                    out.setdefault(key, set()).update(spaces)
        return out

    def _this_arguments(self):
        """``f(this)`` in a method (woof.ad's ``AV::operator=`` tapes the
        store with ``record_store(this)``): the walk gave ``this`` the thread
        space; each copy of the method qualified for an object in another
        space passes a pointer into that space, so f needs that instance too."""
        changed = True
        while changed:
            changed = False
            for usr, rows in list(self.this_calls.items()):
                for space in sorted(self.this_spaces.get(usr, ())):
                    for instance, info, spaces, slots in list(rows):
                        want = tuple(space if k in slots else s for k, s in enumerate(spaces))
                        if want in self.instances.get(info.cursor.get_usr(), set()):
                            continue
                        outer, self._instance = self._instance, instance
                        self.request(info, want, None)
                        self._instance = outer
                        changed = True
            self.drain()
            self._implicit_this_spaces()

    def _assumed_slot_space(self, info, parm, ind):
        """The space assumed for a slot of a function no kernel reaches: a
        pointer the function stores in a field that the analysed code, or
        the field's own initialiser, gives one space takes that space (RRFS
        MYNN v6.1.1's ``MynnText(const char* s) : text(s)`` and
        ``operator=(const char* s)``, whose ``const char* text = ""`` holds
        literals); else a pointer is a buffer's and a reference names a local."""
        if ind in ("ref", "gstruct"):
            return THREAD
        if _pointer_record(parm.type) in self.local_only():
            return THREAD       # a pointer to a struct that lives only in functions' storage
        if self.objectless(_pointer_record(parm.type)):
            return THREAD       # a pointer to a struct no object of which exists (as _field_space)
        usr = parm.get_usr()
        held = set()
        for n in info.cursor.walk_preorder():
            kids = list(n.get_children())
            if n.kind.name == "CONSTRUCTOR":
                pairs = [(k, kids[i + 1]) for i, k in enumerate(kids[:-1]) if k.kind.name == "MEMBER_REF"]
            elif n.kind.name == "BINARY_OPERATOR" and len(kids) == 2 and kids[0].kind.name == "MEMBER_REF_EXPR":
                pairs = [(kids[0], kids[1])]
            else:
                continue
            for member, value in pairs:
                field = member.referenced
                if field is None or field.kind.name != "FIELD_DECL":
                    continue
                if any(c.kind.name == "DECL_REF_EXPR" and c.referenced is not None
                       and c.referenced.get_usr() == usr for c in value.walk_preorder()):
                    held |= self.field_spaces.get(field_key(field), set())
                    init = [c for c in field.get_children()
                            if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
                    if init and _indirection(field.type) == "ptr":
                        sp = self.space(init[-1], {})
                        if sp in (DEVICE, CONSTANT, THREADGROUP, THREAD):
                            held.add(sp)
        return next(iter(held)) if len(held) == 1 else DEVICE

    def kernels_reaching_address_casts(self, kernels):
        """The names of the kernels whose calls reach an integer-to-address
        cast, or None when that cannot be told kernel by kernel: a cast in a
        method (a sibling call through implicit ``this`` requests no
        instance), outside every instance, or in an instance no kernel's
        recorded calls reach."""
        K = self.ci.CursorKind
        if None in self.casting_instances:
            return None
        for usr, _ in self.casting_instances:
            info = self.functions.get(usr)
            if info is not None and info.cursor.kind in (K.CXX_METHOD, K.CONSTRUCTOR,
                                                         K.CONVERSION_FUNCTION, K.DESTRUCTOR):
                return None
        reached_by = {}
        for fn in kernels:
            seen, todo = set(), [(fn.get_usr(), ())]
            while todo:
                key = todo.pop()
                if key in seen:
                    continue
                seen.add(key)
                todo.extend(self.instance_calls.get(key, ()))
            reached_by[fn.spelling] = seen
        everything = set().union(*reached_by.values()) if reached_by else set()
        if not self.casting_instances <= everything:
            return None
        return {name for name, seen in reached_by.items() if seen & self.casting_instances}

    def _slotted_this_spaces(self):
        """Every object of a slotted struct lives in device memory (a
        kernel's slotted local, or the pointee of a ``device RevTape<T>*``
        field), so each of its methods needs the device-qualified variant.
        The calls that reach them are mostly dependent (``x.tape->push_unary``
        in a template over T), which name no method to record."""
        slotted = self.slotted()
        if not slotted:
            return
        for usr, info in self.functions.items():
            parent = info.cursor.semantic_parent
            if info.cursor.kind.name not in ("CXX_METHOD", "FUNCTION_TEMPLATE", "CONVERSION_FUNCTION") \
                    or parent is None or parent.kind.name not in ("STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE"):
                continue
            if parent.spelling.split("<", 1)[0] in slotted and not self._generic_method(info.cursor):
                self.this_spaces.setdefault(usr, set()).add(DEVICE)

    def _implicit_this_spaces(self):
        """A method qualified for an object in device memory calls its
        sibling methods on that same object (implicit ``this``): they need
        the same qualified variant (RRFS smoke's FPlumeVector conversion
        calls vector(), which hands out the member array)."""
        changed = True
        while changed:
            changed = False
            for usr, spaces in list(self.this_spaces.items()):
                info = self.functions.get(usr)
                if info is None:
                    continue
                owner = info.cursor.semantic_parent
                for node in info.cursor.walk_preorder():
                    if node.kind.name != "CALL_EXPR":
                        continue
                    ref = node.referenced
                    kids = list(node.get_children())
                    head = kids[0] if kids else None
                    while head is not None and head.kind.name == "UNEXPOSED_EXPR" and len(list(head.get_children())) == 1:
                        head = next(head.get_children())
                    name = node.spelling
                    if head is not None and head.kind.name == "MEMBER_REF_EXPR":
                        inner = list(head.get_children())
                        if len(inner) == 1 and inner[0].kind.name == "OVERLOADED_DECL_REF":
                            name = inner[0].spelling        # a dependent `f(...)` on this
                        elif inner:
                            continue    # a call on another object, recorded where it is made
                    elif head is None or head.kind.name != "OVERLOADED_DECL_REF":
                        continue
                    else:
                        name = head.spelling
                    if ref is not None and ref.kind.name in ("CXX_METHOD", "CONVERSION_FUNCTION"):
                        callees = [self._pattern_usr(ref)]
                    elif ref is None and owner is not None and name:
                        # a dependent call in a member template (FArray::section's
                        # add_section): every overload of that name in the class
                        callees = [u for u, f in self.functions.items()
                                   if f.name == name and f.cursor.semantic_parent is not None
                                   and f.cursor.semantic_parent == owner]
                    else:
                        continue
                    for callee in callees:
                        have = self.this_spaces.setdefault(callee, set())
                        if not spaces <= have:
                            have |= spaces
                            changed = True

    def drain(self):
        while self._work:
            info, spaces = self._work.pop()
            self.analyse_instance(info, spaces)

    def request(self, info: FnInfo, spaces: tuple, at) -> None:
        self.instance_calls.setdefault(self._instance, set()).add((info.cursor.get_usr(), spaces))
        bucket = self.instances.setdefault(info.cursor.get_usr(), set())
        if spaces not in bucket:
            bucket.add(spaces)
            self._work.append((info, spaces))

    def analyse_instance(self, info: FnInfo, spaces: tuple):
        key = (info.cursor.get_usr(), spaces)
        if key in self._analysing:
            self.rw.refuse(info.cursor, f"recursion through {info.name!r} has no Metal equivalent")
        self._analysing.add(key)
        outer, self._instance = self._instance, key
        env = {}
        local = {p.get_usr() for p in self.localised.get(info.cursor.get_usr(), [])}
        for (index, parm, _), space in zip(info.slots, spaces):
            env[parm.get_usr()] = THREAD if parm.get_usr() in local else space
        ret = self.walk(info.cursor, env, collect_returns=info.returns is not None)
        self.returns[key] = ret
        if info.returns is None and info.cursor.kind.name in ("FUNCTION_DECL", "FUNCTION_TEMPLATE") \
                and self.generic_name(info.cursor.result_type):
            # a factory returning a space-generic struct by value: its data's space,
            # with the locals as the walk left them (`v.data = ...; return v;`)
            held = set()
            for n in info.cursor.walk_preorder():
                kids = list(n.get_children())
                if n.kind.name == "RETURN_STMT" and kids:
                    held.add(self.gspace(kids[0], env))
            self.greturns[key] = next(iter(held)) if len(held) == 1 else None
        self._analysing.discard(key)
        self._instance = outer

    def walk(self, fn, env, collect_returns=False):
        K = self.ci.CursorKind
        returned = set()
        if fn.kind == K.CONSTRUCTOR:
            # `S(T* v) : p(v) {}`: a pointer field takes its initialiser's
            # space (flg_column's FLGPtr wraps local arrays and buffers); so
            # does a reference member (`S(const T& t) : g(t) {}`: Noah's
            # NoahThread binds the one device copy of its tables)
            kids = list(fn.get_children())
            for i, k in enumerate(kids[:-1]):
                if k.kind == K.MEMBER_REF and k.referenced is not None \
                        and k.referenced.kind == K.FIELD_DECL and _indirection(k.referenced.type) in ("ptr", "ref"):
                    ref = _indirection(k.referenced.type) == "ref"
                    sp = self.space(kids[i + 1], env, lvalue=ref)
                    if sp in (DEVICE, CONSTANT, THREADGROUP, THREAD):
                        spaces = self.ref_field_spaces if ref else self.field_spaces
                        spaces.setdefault(field_key(k.referenced), set()).add(sp)
                        if not ref:
                            self._field_evidence(field_key(k.referenced), sp)
                            self._note_thread_store(field_key(k.referenced), sp, kids[i + 1])
        stack = [fn]
        while stack:
            node = stack.pop()
            kind = node.kind
            if kind == K.VAR_DECL and node.type.get_canonical().kind.name == "CONSTANTARRAY" \
                    and node.type.get_canonical().element_type.get_canonical().kind.name == "POINTER":
                for il in node.get_children():
                    if il.kind == K.INIT_LIST_EXPR:
                        for e in il.get_children():
                            sp = self.space(e, env)
                            if sp not in (None, NULL):
                                self.var_spaces.setdefault(node.get_usr(), set()).add(sp)
                                self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                                    node.get_usr(), set()).add(sp)
            if kind == K.VAR_DECL and _indirection(node.type) in ("ptr", "ref"):
                init = [c for c in node.get_children() if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
                if init:
                    space = self.space(init[-1], env, lvalue=_indirection(node.type) == "ref")
                    if space == NULL:
                        self.null_locals.add(node.get_usr())
                    if space not in (None, NULL):
                        env[node.get_usr()] = space
                        self.var_spaces.setdefault(node.get_usr(), set()).add(space)
                        self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                            node.get_usr(), set()).add(space)
            elif kind == K.VAR_DECL and self.generic_name(node.type):
                init = [c for c in node.get_children() if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
                space = self.gspace(init[-1], env) if init else None
                if space == NULL:
                    space = DEVICE      # wraps no data (flg_column's `FLGPtr<float> tae(nullptr, 32)`)
                    # ... until assigned (TEMPO's `TSP<const float> ncsave = nullptr; ... ncsave = W.ncsave;`)
                    self.null_generic_locals.add((self._instance, node.get_usr()))
                if space not in (None, NULL):
                    env[node.get_usr()] = space
                    self.var_spaces.setdefault(node.get_usr(), set()).add(space)
                    self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                        node.get_usr(), set()).add(space)
            elif kind == K.CALL_EXPR:
                self._generic_local_assignment(node, env)
                self.call(node, env)
            elif kind == K.BINARY_OPERATOR and self.generic_name(node.type):
                self._generic_local_assignment(node, env)
            if kind in (K.BINARY_OPERATOR, K.COMPOUND_ASSIGNMENT_OPERATOR) and _dependent(node.type):
                self._dependent_assignment(node, env)
            if kind == K.CONDITIONAL_OPERATOR and _indirection(node.type) == "ptr":
                self.space(node, env)       # names a `(T*)0` branch after the other
            if kind == K.INIT_LIST_EXPR:
                self._aggregate_fields(node, env, node.type)
            if kind in (K.VAR_DECL, K.CALL_EXPR):
                # in a template the list itself is untyped: the variable's
                # type, or the type a braced construction names (woof.ad's
                # regional ``return ColScalarPtr<Dual<T>>{&val};``); a braced
                # temporary is evidence through its pointer elements only
                # (``D<U>{static_cast<U>(v)}`` holds a value, in no space)
                for il in node.get_children():
                    if il.kind == K.INIT_LIST_EXPR and il.type.get_canonical().kind.name == "VOID":
                        self._aggregate_fields(il, env, node.type, pointers_only=kind == K.CALL_EXPR)
            if kind.name in _CASTS and _indirection(node.type) == "ptr":
                operand = [c for c in node.get_children()
                           if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
                if operand:
                    o = operand[-1]
                    if self.integral(o):
                        space = NULL if o.kind.name == "INTEGER_LITERAL" else DEVICE  # an address
                        if space == DEVICE:
                            self.address_casts = True
                            self.casting_instances.add(self._instance)
                    elif _is_table(node.type) and _word_pointer(o.type):
                        # (T* const*)words: the addresses a host-built table holds
                        # are read where the kernel goes through them
                        space = DEVICE
                        self.address_casts = True
                        self.casting_instances.add(self._instance)
                    else:
                        space = self.space(o, env)
                        if space in (DEVICE, CONSTANT) and holds_pointer(node.type.get_pointee(), self._class_template):
                            # (const Work*)bytes: a buffer read as a struct of addresses
                            self.address_casts = True
                            self.casting_instances.add(self._instance)
                    key = (node.extent.start.offset, node.extent.end.offset)
                    bucket = self.cast_spaces.setdefault(self._instance, {}).setdefault(key, set())
                    if space not in (None, NULL):
                        bucket.add(space)
            # a template's `a[c] = p` on `T* a[NCAT]` is typed DEPENDENT in the pattern (p3); so is
            # `t = a.tape` on a pointer local declared over nullptr (param_ad's rf32_unary, RevF32<D>)
            if kind == K.BINARY_OPERATOR and (_indirection(node.type) == "ptr" or (
                    node.type.get_canonical().kind.name == "DEPENDENT"
                    and (lhs := next(iter(node.get_children()), None)) is not None
                    and (_pointer_array_element(lhs) or (
                        lhs.kind == K.DECL_REF_EXPR and lhs.referenced is not None
                        and lhs.referenced.kind.name == "VAR_DECL"
                        and _indirection(lhs.referenced.type) == "ptr")
                        # `v.data = p` on a template's space-generic local (_generic_dependent_store)
                        or (self.generic and lhs.kind == K.MEMBER_REF_EXPR and lhs.referenced is None)))):
                kids = list(node.get_children())
                if len(kids) == 2 and kids[0].kind == K.DECL_REF_EXPR and kids[0].referenced is not None \
                        and kids[0].referenced.kind.name == "VAR_DECL":
                    lhs_end = kids[0].extent.end.offset
                    op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= lhs_end), None)
                    if op == "=":
                        space = self.space(kids[1], env)
                        if space not in (None, NULL):
                            usr = kids[0].referenced.get_usr()
                            env.setdefault(usr, space)
                            self.var_spaces.setdefault(usr, set()).add(space)
                            self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                                usr, set()).add(space)
                elif len(kids) == 2 and kids[0].kind == K.ARRAY_SUBSCRIPT_EXPR:
                    # `a[i] = p` on a local array of pointers declared without
                    # an initialiser (nwp_windows' `float* out[12]` filled in a
                    # loop): the elements' space, as an initialiser gives it
                    arr = _local_pointer_array(kids[0])
                    lhs_end = kids[0].extent.end.offset
                    op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= lhs_end), None)
                    if arr is not None and op == "=":
                        space = self.space(kids[1], env)
                        if space not in (None, NULL):
                            self.var_spaces.setdefault(arr.get_usr(), set()).add(space)
                            self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                                arr.get_usr(), set()).add(space)
                    field = _pointer_array_field(kids[0])
                    if field is not None and op == "=":
                        # `s.ps[k] = p` into a field that is an array of pointers: the
                        # elements take the space of what is stored, as `s.p = p` does
                        sp = self.space(kids[1], env)
                        if sp in (CONSTANT, THREAD, THREADGROUP, DEVICE):
                            self.field_spaces.setdefault(field_key(field), set()).add(sp)
                            self._field_evidence(field_key(field), sp)
                elif len(kids) == 2 and kids[0].kind == K.MEMBER_REF_EXPR and kids[0].referenced is None \
                        and self.generic and self._generic_dependent_store(kids, node, env):
                    pass
                elif len(kids) == 2 and kids[0].kind == K.MEMBER_REF_EXPR and kids[0].referenced is not None \
                        and kids[0].referenced.kind.name == "FIELD_DECL":
                    # `s.text = "..."` outside the struct's own methods (WSM6's
                    # S.last_message): a field given constant data is constant
                    lhs_end = kids[0].extent.end.offset
                    op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= lhs_end), None)
                    if op == "=":
                        # a pointer field takes the space of what is stored in
                        # it: constant data (WSM6's S.last_message), or a local
                        # array (ssib's SsibTem p; p.www = www;)
                        sp = self.space(kids[1], env)
                        if sp in (CONSTANT, THREAD, THREADGROUP, DEVICE):
                            self.field_spaces.setdefault(field_key(kids[0].referenced), set()).add(sp)
                            self._field_evidence(field_key(kids[0].referenced), sp)
                            self._note_thread_store(field_key(kids[0].referenced), sp, kids[1])
                            # `a.data = p` on a space-generic local declared without an initialiser
                            # (MPAS MYNN's `MynnArray<float,2> a_dz; a_dz.data=dz;`): the local's data
                            # space, as an initialiser would give it
                            base = [c for c in kids[0].get_children()
                                    if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
                            if len(base) == 1 and base[0].kind == K.DECL_REF_EXPR and base[0].referenced is not None \
                                    and base[0].referenced.kind.name == "VAR_DECL" \
                                    and self.generic_name(base[0].referenced.type):
                                usr = base[0].referenced.get_usr()
                                env.setdefault(usr, sp)
                                self.var_spaces.setdefault(usr, set()).add(sp)
                                self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                                    usr, set()).add(sp)
            elif kind == K.RETURN_STMT and collect_returns:
                children = list(node.get_children())
                if children:
                    # a returned reference names an object (its space); a returned
                    # pointer is a value: the space it points into (``return (char*)q.p``
                    # on a struct whose field names its space)
                    s = self.space(children[0], env, lvalue=_indirection(fn.result_type) != "ptr")
                    if s not in (None, NULL):
                        returned.add(s)
            stack.extend(reversed(list(node.get_children())))
        if len(returned) > 1:
            self.rw.refuse(fn, f"{fn.spelling!r} returns pointers into different address spaces "
                               f"({', '.join(sorted(returned))})")
        return next(iter(returned), None)

    def _note_thread_store(self, key, sp, value):
        """A field given a thread pointer: which function-local array it points into (None: not one)."""
        if sp != THREAD:
            return
        e = value
        while True:
            kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
            kind = e.kind.name
            if kind in _PASS_THROUGH or kind == "ARRAY_SUBSCRIPT_EXPR" or (
                    kind == "UNARY_OPERATOR" and len(kids) == 1):
                if not kids:
                    break
                e = kids[0] if kind == "ARRAY_SUBSCRIPT_EXPR" or kind == "UNARY_OPERATOR" else kids[-1]
                continue
            if kind == "BINARY_OPERATOR" and len(kids) == 2:
                pointers = [k for k in kids if _indirection(k.type) in ("ptr", "array")]
                if len(pointers) == 1:
                    e = pointers[0]
                    continue
            break
        d = e.referenced if e.kind.name == "DECL_REF_EXPR" else None
        local_array = d is not None and d.kind.name == "VAR_DECL" \
            and d.type.get_canonical().kind.name == "CONSTANTARRAY" and d.semantic_parent is not None \
            and d.semantic_parent.kind.name in ("FUNCTION_DECL", "FUNCTION_TEMPLATE", "CXX_METHOD") \
            and not any(c.kind.name == "ANNOTATE_ATTR" and c.spelling == "woof_shared" for c in d.get_children())
        self.field_thread_arrays.setdefault(key, set()).add(d.get_usr() if local_array else None)

    def _generic_dependent_store(self, kids, node, env) -> bool:
        """`v.data = p` in a template on a space-generic local whose member clang leaves unresolved
        (RRFS NSSL's `NsslArray<T,R> result; ... result.data = static_cast<T*>(arena.allocate(...));
        return result;` in nssl_array): the local's data space, as `a.data = p` gives a resolved one."""
        K = self.ci.CursorKind
        base = [c for c in kids[0].get_children() if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
        if len(base) != 1 or base[0].kind != K.DECL_REF_EXPR or base[0].referenced is None \
                or base[0].referenced.kind.name != "VAR_DECL" or not self.generic_name(base[0].referenced.type):
            return False
        field = self._dependent_field(kids[0], base[0])
        if field is None or _indirection(field.type) != "ptr":
            return False
        op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= kids[0].extent.end.offset), None)
        if op != "=":
            return False
        sp = self.space(kids[1], env)
        if sp not in (CONSTANT, THREAD, THREADGROUP, DEVICE):
            return False
        usr = base[0].referenced.get_usr()
        env.setdefault(usr, sp)
        self.var_spaces.setdefault(usr, set()).add(sp)
        self.inst_var_spaces.setdefault(self._instance, {}).setdefault(usr, set()).add(sp)
        return True

    def _dependent_assignment(self, node, env):
        """``a = b`` in a template whose ``a`` has a dependent type (woof.ad's
        generated ``exch_h[k * st + col] = xkzh[k - 1]``, exch_h an output
        pointer the caller picks): clang leaves the operator unresolved, so no
        call names the space of ``b``.  Every assignment operator taking a
        reference to ``b``'s struct gets the copy for that space."""
        kids = list(node.get_children())
        if len(kids) != 2:
            return
        lhs_end = kids[0].extent.end.offset
        op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= lhs_end), None)
        if op not in ("=", "+=", "-=", "*=", "/="):
            return
        name = _record_name(kids[1].type)
        if name is None or _indirection(kids[1].type) == "ptr":
            return
        space = self.space(kids[1], env, lvalue=True)
        if space in (None, NULL):
            space = THREAD      # a temporary, as a call binds one to a const reference
        for info in self.by_name.get("operator" + op, []):
            if len(info.slots) == 1 and info.slots[0][2] == "ref" and _record_name(info.slots[0][1].type) == name:
                self.request(info, (space,), node)

    def _aggregate_fields(self, node, env, t, pointers_only=False):
        """``S s = {p, ...}``: the space each pointer field is given."""
        decl = t.get_canonical().get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            decl = t.get_declaration()
        if decl is None or decl.kind.name not in ("STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE"):
            return
        if decl.spelling.split("<", 1)[0] in self.generic:
            return              # the space rides in the type (gspace)
        fields = [c for c in decl.get_children() if c.kind.name == "FIELD_DECL"]
        if not fields:          # an implicit instantiation lists none: its template's
            pattern = self._class_template(decl.spelling.split("<", 1)[0])
            if pattern is not None:
                fields = [c for c in pattern.get_children() if c.kind.name == "FIELD_DECL"]
        elems = [c for c in node.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        for field, elem in zip(fields, elems):
            if _indirection(field.type) != "ptr" and "DEPENDENT" not in field.type.get_canonical().kind.name \
                    and field.type.get_canonical().kind.name != "UNEXPOSED":
                continue
            if _template_typed_name(elem):
                continue        # a value whose type the template's caller decides: no evidence
            if elem.type.get_canonical().kind.name in _SCALAR_KINDS:
                continue        # a number for a dependent field (RRFS NSSL's `NsslIndices<R>{lo}`): no data
            if pointers_only and not _pointer_valued(elem):
                continue
            sp = self.space(elem, env)
            if sp in (DEVICE, CONSTANT, THREADGROUP, THREAD):
                self.field_spaces.setdefault(field_key(field), set()).add(sp)
                self._field_evidence(field_key(field), sp)
                self._note_thread_store(field_key(field), sp, elem)

    def integral(self, e) -> bool:
        """``e`` is an integer: by its type, or, for a template's dependent
        member access (woof.ad's ``nd.leaf.global_idx`` on a ``RevNode<T>``,
        an address stored as a word), by the field it names."""
        kind = e.type.get_canonical().kind.name
        if kind in _INTEGER_KINDS:
            return True
        if kind not in ("DEPENDENT", "UNEXPOSED"):
            return False
        while e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(e.get_children())) == 1:
            e = next(e.get_children())
        f = self._member_field(e)
        return f is not None and f.type.get_canonical().kind.name in _INTEGER_KINDS

    def _member_field(self, e):
        """The field a member access names, through a template's dependent
        access (libclang leaves ``nd.leaf.global_idx`` unresolved there): the
        field of the base's class template; None when it cannot be told."""
        if e.kind.name != "MEMBER_REF_EXPR":
            return None
        r = e.referenced
        if r is not None and r.kind.name == "FIELD_DECL":
            return r
        kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        words = [t.spelling for t in e.get_tokens() if t.kind.name == "IDENTIFIER"]
        if len(kids) != 1 or not words:
            return None
        base = kids[0]
        while base.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(base.get_children())) == 1:
            base = next(base.get_children())
        if base.kind.name == "MEMBER_REF_EXPR":
            f = self._member_field(base)
            if f is None:
                return None
            t = f.type
        else:
            t = base.type
        return self._record_field(self._record_decl(t), words[-1])

    def _record_decl(self, t):
        """The struct declaration a (pointer to a) type names, with its
        fields: an implicit instantiation's or a dependent type's class
        template; an anonymous struct's own declaration."""
        while _indirection(t) in ("ptr", "ref"):
            t = t.get_pointee()
        d = t.get_canonical().get_declaration()
        if d is not None and d.kind.name in ("STRUCT_DECL", "UNION_DECL", "CLASS_DECL", "CLASS_TEMPLATE") \
                and any(c.kind.name in ("FIELD_DECL", "UNION_DECL", "STRUCT_DECL") for c in d.get_children()):
            return d
        name = _record_name(t)
        return self._class_template(name) if name else None

    @staticmethod
    def _record_field(record, name):
        """``record``'s field ``name``, through anonymous unions and structs."""
        if record is None:
            return None
        for c in record.get_children():
            if c.kind.name == "FIELD_DECL" and c.spelling == name:
                return c
            if c.kind.name in ("UNION_DECL", "STRUCT_DECL") and c.is_anonymous():
                f = SpaceAnalysis._record_field(c, name)
                if f is not None:
                    return f
        return None

    def _class_template(self, name):
        if not hasattr(self, "_templates"):
            self._templates = {}
            for c in self.rw.tu.cursor.walk_preorder():
                if c.kind.name == "CLASS_TEMPLATE" and c.is_definition():
                    self._templates.setdefault(c.spelling, c)
        return self._templates.get(name)

    def _null_cast_node(self, e):
        """The pointer cast of an integer literal ``e`` is, through parens."""
        while e.kind.name in ("PAREN_EXPR", "UNEXPOSED_EXPR"):
            kids = list(e.get_children())
            if len(kids) != 1:
                return None
            e = kids[0]
        if e.kind.name not in _CASTS or _indirection(e.type) != "ptr":
            return None
        operand = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        o = operand[-1] if operand else None
        while o is not None and o.kind.name in ("PAREN_EXPR", "UNEXPOSED_EXPR") and len(list(o.get_children())) == 1:
            o = next(o.get_children())
        if o is not None and o.kind.name == "INTEGER_LITERAL":
            return e
        return None

    def _name_cast(self, cast, space):
        key = (cast.extent.start.offset, cast.extent.end.offset)
        self.cast_spaces.setdefault(self._instance, {}).setdefault(key, set()).add(space)

    def _dependent_field(self, e, base):
        """The FIELD_DECL a dependent ``base.f`` / ``base->f`` names, by name."""
        toks = [t.spelling for t in e.get_tokens()]
        if not toks:
            return None
        t = base.type
        if t.get_canonical().kind.name in ("LVALUEREFERENCE", "RVALUEREFERENCE", "POINTER"):
            t = t.get_pointee()
        decl = t.get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            return None
        tmpl = getattr(decl, "specialized_template", None)
        for d in (decl, tmpl):
            if d is None:
                continue
            for c in d.get_children():
                if c.kind.name == "FIELD_DECL" and c.spelling == toks[-1]:
                    return c
        return None

    # ---------------------------------------------------------- generic structs
    def generic_name(self, t):
        """The space-generic struct ``t`` is (through const and references), or None."""
        if not self.generic:
            return None
        c = t.get_canonical()
        while c.kind.name in ("LVALUEREFERENCE", "RVALUEREFERENCE"):
            c = c.get_pointee().get_canonical()
        decl = c.get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            decl = t.get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            return None
        name = decl.spelling.split("<", 1)[0]
        return name if name in self.generic else None

    def const_generic_ref(self, t) -> bool:
        """``const S&`` for a space-generic struct S: read-only, so it binds as a copy of the value."""
        c = t.get_canonical()
        return c.kind.name == "LVALUEREFERENCE" and c.get_pointee().is_const_qualified() \
            and self.generic_name(t) is not None

    def _returns_own_storage(self, info) -> bool:
        """Every return of a pointer- or reference-returning method is the
        object's own storage (_this_rooted)."""
        cache = self.__dict__.setdefault("_own_storage", {})
        usr = info.cursor.get_usr()
        if usr not in cache:
            values = []
            for r in info.cursor.walk_preorder():
                if r.kind.name == "RETURN_STMT":
                    values.append(next(r.get_children(), None))
            cache[usr] = bool(values) and all(v is not None and _this_rooted(v) for v in values)
        return cache[usr]

    def _views_own_storage(self, method) -> bool:
        """Every return of ``method`` constructs a view over the object's own storage
        (``return TSP<T>(raw, 1);``), not over other data (a constant table)."""
        body = method.get_definition() or method
        values = [next(r.get_children(), None) for r in body.walk_preorder() if r.kind.name == "RETURN_STMT"]
        for v in values:
            while v is not None and v.kind.name == "UNEXPOSED_EXPR" and len(list(v.get_children())) == 1:
                v = next(v.get_children())
            args = [] if v is None else [c for c in v.get_children()
                                         if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
            if v is None or v.kind.name not in ("CALL_EXPR", "CXX_FUNCTIONAL_CAST_EXPR", "UNEXPOSED_EXPR") \
                    or not args or not _this_rooted(args[0]):
                return False
        return bool(values)

    def _holds_pointers(self, t) -> bool:
        """Whether the struct ``t`` (through references) has a pointer field, or cannot be told."""
        c = t.get_canonical()
        while c.kind.name in ("LVALUEREFERENCE", "RVALUEREFERENCE"):
            c = c.get_pointee().get_canonical()
        decl = c.get_declaration()
        if decl is None or decl.kind.name not in ("STRUCT_DECL", "CLASS_DECL"):
            return True
        fields = [f for f in decl.get_children() if f.kind.name == "FIELD_DECL"]
        if not fields:      # an implicit instantiation lists none: its template's
            pattern = self._class_template(decl.spelling.split("<", 1)[0])
            if pattern is None:
                return True
            fields = [f for f in pattern.get_children() if f.kind.name == "FIELD_DECL"]
        return any(_indirection(f.type) in ("ptr", "ref") or "DEPENDENT" in f.type.get_canonical().kind.name
                   or f.type.get_canonical().kind.name in ("RECORD", "UNEXPOSED") for f in fields)

    def _declared_dataless(self, var) -> bool:
        """A space-generic local declared with no initialiser or an empty ``{}``."""
        if not self.generic_name(var.type):
            return False
        init = [c for c in var.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if not init:
            return True
        e = init[-1]
        while e.kind.name in ("UNEXPOSED_EXPR", "CALL_EXPR") and len(list(e.get_children())) == 1:
            e = next(e.get_children())
        return e.kind.name == "INIT_LIST_EXPR" and not list(e.get_children()) or \
            (e.kind.name == "CALL_EXPR" and not list(e.get_children()))

    def _generic_method(self, ref) -> bool:
        parent = ref.semantic_parent
        return parent is not None and parent.spelling.split("<", 1)[0] in self.generic \
            and ref.kind.name in ("CXX_METHOD", "FUNCTION_TEMPLATE", "CONVERSION_FUNCTION", "CONSTRUCTOR")

    def _call_object(self, call):
        """The object a member or operator call is made on."""
        kids = list(call.get_children())
        if not kids:
            return call
        first = kids[0]
        if first.kind.name == "MEMBER_REF_EXPR":
            inner = list(first.get_children())
            return inner[0] if inner else first
        # an overloaded operator call (`a[i]`, `&r`) lists the operator
        # first, then the object it is called on
        callee = first
        while callee.kind.name == "UNEXPOSED_EXPR" and len(list(callee.get_children())) == 1:
            callee = next(callee.get_children())
        if callee.kind.name == "DECL_REF_EXPR" and call.referenced is not None \
                and callee.referenced is not None \
                and callee.referenced.get_usr() == call.referenced.get_usr() and len(kids) > 1:
            return kids[1]
        return first

    def _generic_local_assignment(self, node, env):
        """`g = e` on a space-generic local declared without an initialiser
        (Grell-Freitas's `GFP zo; ... zo = (GFP) D;`): the local's data space,
        as an initialiser would give it."""
        K = self.ci.CursorKind
        if node.kind == K.CALL_EXPR:
            ref = node.referenced
            if ref is None or ref.spelling != "operator=":
                return
        kids = [c for c in node.get_children() if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
        if node.kind == K.CALL_EXPR:
            args = list(node.get_arguments())
            if len(args) != 2:
                return
            lhs, rhs = args
        else:
            if len(kids) != 2:
                return
            lhs, rhs = kids
            op = next((t.spelling for t in node.get_tokens() if t.extent.start.offset >= lhs.extent.end.offset), None)
            if op != "=":
                return
        while lhs.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(lhs.get_children())) == 1:
            lhs = next(lhs.get_children())
        field = self.generic_field(lhs) if lhs.kind == K.MEMBER_REF_EXPR else None
        if field is not None:
            # `s.g = e` (or `g = e` in s's method) on a plain struct's space-generic member
            # (RRFS NSSL's `ido = nssl_array<int, 1>(arena, ...)`): the member's data space
            space = self.gspace(rhs, env)
            if space not in (None, NULL):
                self.gfield_spaces.setdefault(field_key(field), set()).add(space)
                self.gfield_sites.setdefault(field_key(field), {}).setdefault(space, node.location.line)
            return
        if lhs.kind != K.DECL_REF_EXPR or lhs.referenced is None or lhs.referenced.kind.name != "VAR_DECL" \
                or not self.generic_name(lhs.referenced.type):
            return
        space = self.gspace(rhs, env)
        if space == NULL:
            space = DEVICE
        if space in (None, NULL):
            return
        usr = lhs.referenced.get_usr()
        if (self._instance, usr) in self.null_generic_locals:
            # declared over nullptr: the device the declaration gave it stood in for "no data"
            self.null_generic_locals.discard((self._instance, usr))
            env[usr] = space
            self.inst_var_spaces.setdefault(self._instance, {})[usr] = {space}
            if not any(DEVICE in held.get(usr, ()) for held in self.inst_var_spaces.values()):
                self.var_spaces.get(usr, set()).discard(DEVICE)
        env.setdefault(usr, space)
        self.var_spaces.setdefault(usr, set()).add(space)
        self.inst_var_spaces.setdefault(self._instance, {}).setdefault(usr, set()).add(space)

    def generic_field(self, e):
        """The FIELD_DECL ``e`` names when it is a space-generic member of a struct
        that is not itself space-generic, else None."""
        d = e if e.kind.name == "FIELD_DECL" else e.referenced
        if d is None or d.kind.name != "FIELD_DECL" or not self.generic_name(d.type):
            return None
        owner = d.semantic_parent
        if owner is None or owner.spelling.split("<", 1)[0] in self.generic:
            return None             # inside a generic struct: the owner's __WS
        return d

    def generic_field_space(self, field, at=None):
        """The data space of a plain struct's space-generic member: the one space
        stored in it anywhere in the unit (the probe's record seeds the pass), else
        device -- as a plain struct's pointer field is."""
        held = self.gfield_spaces.get(field_key(field), set()) - {NULL}
        if len(held) > 1:
            sites = self.gfield_sites.get(field_key(field), {})
            self.rw.refuse(at if at is not None else field,
                           f"member {field.spelling!r} is given data in " + " and ".join(
                               f"{sp} memory (line {sites[sp]})" if sp in sites else f"{sp} memory"
                               for sp in sorted(held)))
        return next(iter(held), DEVICE)

    def _method_return_gspace(self, method):
        """The one data space a method's ``return S(...)`` statements give a space-generic value."""
        body = method.get_definition() or method
        spaces = set()
        for n in body.walk_preorder():
            if n.kind.name != "RETURN_STMT":
                continue
            kids = list(n.get_children())
            if kids:
                sp = self.gspace(kids[0], {})
                if sp not in (None, NULL):
                    spaces.add(sp)
        return next(iter(spaces)) if len(spaces) == 1 else None

    def _held_pointer_space(self, t):
        """The space of the one pointer field of the struct ``t`` (or ``t&``) names, when the
        analysis has given that field exactly one space; else None."""
        canonical = t.get_canonical()
        if canonical.kind.name == "LVALUEREFERENCE":
            canonical = canonical.get_pointee().get_canonical()
        decl = canonical.get_declaration()
        if decl is None or decl.kind.name not in ("STRUCT_DECL", "CLASS_DECL"):
            return None
        pointers = [f for f in decl.get_children() if f.kind.name == "FIELD_DECL" and _indirection(f.type) == "ptr"]
        if len(pointers) != 1:
            return None
        spaces = self.field_spaces.get(field_key(pointers[0]), set())
        if len(spaces) == 1:
            return next(iter(spaces))
        return self.rw._field_space(pointers[0]) if not spaces else None

    def gspace(self, e, env):
        """The space of a space-generic struct value's data: a parameter's
        or local's (env), an aggregate's first pointer, or the object a
        conversion or copy is made from."""
        while True:
            kind = e.kind.name
            kids = [c for c in e.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
            if kind == "DECL_REF_EXPR":
                d = e.referenced
                if d is None:
                    return None
                if d.get_usr() not in env and _indirection(d.type) in ("ptr", "array"):
                    # a pointer or array a constructor wraps (flg_column's
                    # `FLGPtr<float> a(a_local, 1)`)
                    return self.space(e, env)
                if d.get_usr() not in env and _type_parameter(d):
                    # a value of a template's type parameter converted (woof.ad's
                    # `template <typename _U, enable_if<is_arith<_U>>> FN(_U a, const RevVar& b)
                    # { return FN(RevVar(a), b); }`): a number, no data.  Handed a struct, the
                    # converted copy's space would not match and Metal says so.
                    return NULL
                return env.get(d.get_usr())
            if kind == "INIT_LIST_EXPR":
                return self.space(kids[0], env) if kids else None
            if _indirection(e.type) == "ptr":
                # the pointer a constructor wraps, made by a call or an expression
                # (satmedmf's `SMView<float> al(ws.alloc<float>(n), ...)`): its memory
                return self.space(e, env)
            if kind == "CONDITIONAL_OPERATOR" and len(kids) == 3:
                # `flag ? TSP<float>(col) : TSP<float>(nullptr)` (TEMPO's optional hail
                # columns): the one space of the branches that hold data
                branches = {self.gspace(k, env) for k in kids[1:]}
                if None in branches:
                    return None
                held = branches - {NULL}
                if len(held) > 1:
                    self.rw.refuse(e, f"the branches of a conditional hold data in "
                                      f"{' and '.join(sorted(held))} memory")
                return next(iter(held), NULL)
            if kind == "CALL_EXPR":
                ref = e.referenced
                raw = list(e.get_children())
                # `S<T>(x)` in a template, where clang leaves the construction unresolved
                # (no constructor referenced): the type is spelled, then the arguments
                dependent_construction = ref is None and raw and raw[0].kind.name in (
                    "NAMESPACE_REF", "TEMPLATE_REF", "TYPE_REF") and self.generic_name(e.type)
                if (ref is not None and ref.kind.name == "CONSTRUCTOR") or dependent_construction:
                    # (an implicit copy, `return v;`, lists its source as a child only)
                    args = list(e.get_arguments()) or kids
                    if not args:
                        return None
                    # the first argument that can hold data: woof.ad's RevVar(T val, uint32_t idx,
                    # RevTape<T>* t) holds the tape it is handed; RevVar(1.0) holds none
                    held = [a for a in args if a.type.get_canonical().kind.name not in _SCALAR_KINDS]
                    if not held:
                        return NULL
                    e = held[0]
                    continue
                if ref is not None and (self._generic_method(ref) or ref.kind.name in (
                        "CXX_METHOD", "CONVERSION_FUNCTION")):
                    # (also a method of a struct that is not itself generic:
                    # MYNN 4.7.1's M471Ref::operator& hands back the M471Ptr
                    # its M471Ptr::operator[] made)
                    obj = self._call_object(e)
                    if ref.kind.name in ("CXX_METHOD", "CONVERSION_FUNCTION") and obj is not None \
                            and not self.generic_name(obj.type) and not self._generic_method(ref):
                        # a plain struct's method making one (MPAS Thompson's TcWs::ff(i) wraps
                        # its own `float* f`): the data space its returns give
                        if not self._holds_pointers(obj.type) and self._views_own_storage(ref):
                            # ... and a view of the struct's own storage (TEMPO's
                            # TCol<T>::operator TSP<T>() views its raw bytes): the object's space
                            return self.space(obj, env, lvalue=True)
                        made = self._method_return_gspace(ref)
                        if made is not None:
                            return made
                    e = obj
                    continue
                # a factory returning the struct by value (MYNN 4.7.1's
                # m471_array(work, offset, n)): its data is the memory of
                # the pointer it is handed
                for a in e.get_arguments():
                    if _indirection(a.type) in ("ptr", "array"):
                        return self.space(a, env)
                # ... or the data of the space-generic struct it is handed (RRFS MYNN v6.1.1's
                # mynn_col_view(const MynnArray<float,3>& a, ...) views a column of a's data)
                handed = {self.gspace(a, env) for a in e.get_arguments() if self.generic_name(a.type)}
                handed.discard(None)
                if len(handed) == 1:
                    return DEVICE if handed == {NULL} else next(iter(handed))
                # ... or of the one pointer field of the object it is handed (MPAS MYNN's
                # mynn_array(arena, lo, hi) carves the struct's data out of arena.data)
                for a in e.get_arguments():
                    sp = self._held_pointer_space(a.type)
                    if sp is not None:
                        return sp
                # ... or, handed no data, what its body returns (RRFS MYNN v6.1.1's
                # mynn_zero_view(kts, kte) views a program-scope zero)
                info = self.resolve(ref) if ref is not None else None
                if info is not None and not info.slots and info.returns is None:
                    key = (info.cursor.get_usr(), ())
                    if key not in self.greturns and key not in self._analysing:
                        self.request(info, (), e)
                        self.greturns[key] = None
                        self.analyse_instance(info, ())
                    sp = self.greturns.get(key)
                    if sp is not None:
                        return DEVICE if sp == NULL else sp
                return None
            if kind == "MEMBER_REF_EXPR" and (field := self.generic_field(e)) is not None:
                # a plain struct's space-generic member, explicit or through the implicit
                # this (RRFS NSSL's NsslState::ido, carved out of the column's arena):
                # the one space its declaration carries
                return self.generic_field_space(field, e)
            if kind == "MEMBER_REF_EXPR" and kids:
                e = kids[0]
                continue
            if kids and kind in _PASS_THROUGH + ("CXX_FUNCTIONAL_CAST_EXPR", "MATERIALIZE_TEMPORARY_EXPR"):
                e = kids[-1]
                continue
            if len(kids) == 1 and kind.startswith("UNEXPOSED"):
                e = kids[0]
                continue
            if kind in ("CXX_NULL_PTR_LITERAL_EXPR", "GNU_NULL_EXPR"):
                return NULL
            if _indirection(e.type) == "ptr":
                # a pointer converted by the struct's constructor
                # (flg_column's `FLGPtr(T* v, int s = 1)`, given `albedo + col*6`)
                return self.space(e, env)
            if e.type.get_canonical().kind.name in _SCALAR_KINDS:
                return NULL     # a number converted (woof.ad's glibc_pow(10.0, x) on RevVars): no data
            return None

    def _subscript_operator(self, base):
        """The operator[] (one return space for every overload) of ``base``'s class."""
        t = base.type
        while t.get_canonical().kind.name == "DEPENDENT":
            # `(*this)[i]` in a class template: the type through the parens and the `*`
            kids = list(base.get_children())
            if base.kind.name == "PAREN_EXPR" and len(kids) == 1:
                base = kids[0]
            elif base.kind.name == "UNARY_OPERATOR" and len(kids) == 1 and \
                    kids[0].type.get_canonical().kind.name == "POINTER":
                t = kids[0].type.get_pointee()
                break
            else:
                return None
            t = base.type
        decl = t.get_canonical().get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            decl = t.get_declaration()
        if decl is None or decl.kind.name == "NO_DECL_FOUND":
            return None
        names = {decl.get_usr()}
        tmpl = getattr(decl, "specialized_template", None)   # a class template's instantiation
        if tmpl is not None:
            names.add(tmpl.get_usr())
        ops = [info for info in self.by_name.get("operator[]", [])
               if info.returns and not info.slots and info.cursor.semantic_parent is not None
               and info.cursor.semantic_parent.get_usr() in names]
        return ops[0] if ops else None

    def _record_this_space(self, node, env, ref=None):
        """A member call on an object in device/constant/threadgroup memory
        needs a method overload qualified for that space.  (``ref``: the method a
        dependent call names, resolve_call's.)"""
        ref = ref if ref is not None else node.referenced
        if ref is None or ref.kind.name not in ("CXX_METHOD", "CONVERSION_FUNCTION", "FUNCTION_TEMPLATE") \
                or (ref.kind.name == "FUNCTION_TEMPLATE" and ref.semantic_parent is not None
                    and ref.semantic_parent.kind.name not in ("STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE")):
            return
        if self._generic_method(ref) and not self._generic_object_held(node):
            return
        kids = list(node.get_children())
        if not kids:
            return
        obj = kids[0]
        if obj.kind.name == "MEMBER_REF_EXPR":
            inner = list(obj.get_children())
            if not inner:
                return  # implicit this: the caller's own space
            obj = inner[0]
            if _indirection(obj.type) == "ptr":   # p->f(): the pointee's space
                space = self.space(obj, env)
            else:
                space = self.space(obj, env, lvalue=True)
        else:                                      # an operator call: object first
            space = self.space(obj, env, lvalue=True)
        if space in (DEVICE, CONSTANT, THREADGROUP):
            self.this_spaces.setdefault(self.this_key(ref), set()).add(space)

    def this_key(self, method):
        """this_spaces' key for a method: its pattern's USR, or for a space-generic struct's
        (whose methods are not collected) the struct's and the method's names."""
        if self._generic_method(method):
            return ("generic", method.semantic_parent.spelling.split("<", 1)[0], method.spelling)
        return self._pattern_usr(method)

    def _generic_object_held(self, node) -> bool:
        """A space-generic struct's method called on an object a plain struct holds or a reference
        names, not a local the struct's own space rides on (RRFS NSSL's fast shadows read
        ``d.present()`` on a member of the parameters in device memory)."""
        kids = list(node.get_children())
        obj = kids[0] if kids else None
        if obj is None or obj.kind.name != "MEMBER_REF_EXPR":
            return False
        inner = [c for c in obj.get_children() if c.kind.name not in ("TYPE_REF", "TEMPLATE_REF", "NAMESPACE_REF")]
        if not inner:
            return False
        o = inner[0]
        while o.kind.name in _PASS_THROUGH and list(o.get_children()):
            o = list(o.get_children())[-1]
        if o.kind.name == "MEMBER_REF_EXPR":
            return self.generic_field(o) is not None
        d = o.referenced if o.kind.name == "DECL_REF_EXPR" else None
        return d is not None and _indirection(d.type) == "ref"

    def _pattern_usr(self, ref) -> str:
        """A member of a class template specialization (``FArray<float>::
        operator()``, RRFS smoke's descriptors) is the template's member, the
        one the translator qualifies."""
        usr = ref.get_usr()
        if usr in self.functions:
            return usr
        try:
            pattern = self.ci.conf.lib.clang_getSpecializedCursorTemplate(ref)
        except Exception:  # noqa: BLE001 -- an older binding: the usr as given
            return usr
        if pattern is not None and pattern.kind is not None and pattern.get_usr() in self.functions:
            return pattern.get_usr()
        # a member template of a class template's specialization (FArray<float>::
        # section<Slice, int>): the class template's one member of that name
        parent = ref.semantic_parent
        if parent is not None:
            owner, name = parent.spelling.split("<", 1)[0], ref.spelling.split("<", 1)[0]
            found = [u for u, f in self.functions.items()
                     if f.name.split("<", 1)[0] == name and f.cursor.semantic_parent is not None
                     and f.cursor.semantic_parent.spelling.split("<", 1)[0] == owner
                     and f.cursor.semantic_parent.kind.name == "CLASS_TEMPLATE" and f.template]
            if len(found) == 1:
                return found[0]
        return usr

    def _passed_function_map(self):
        """(function usr, parameter index) -> the functions passed by name as that
        argument somewhere (TEMPO's ``surface_diags_eval(P, C, adp_f::freezing_rain, ...)``)."""
        if self._passed_functions is not None:
            return self._passed_functions
        self._passed_functions = {}
        roots = [info.cursor for info in list(self.functions.values())] + list(self.kernel_cursors)
        for root in roots:
            for n in root.walk_preorder():
                if n.kind.name != "CALL_EXPR":
                    continue
                args = _call_arguments(n)
                passed = []
                for i, a in enumerate(args):
                    e = a
                    while e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR", "UNARY_OPERATOR") \
                            and len(list(e.get_children())) == 1:
                        e = list(e.get_children())[0]
                    if e.kind.name == "DECL_REF_EXPR" and e.referenced is not None \
                            and e.referenced.kind.name == "FUNCTION_DECL":
                        f = self.functions.get(e.referenced.get_usr())
                        if f is not None:
                            passed.append((i, f))
                if not passed:
                    continue
                target = self.resolve_call(n)
                if target is None:
                    continue
                for i, f in passed:
                    lst = self._passed_functions.setdefault((target.cursor.get_usr(), i), [])
                    if f not in lst:
                        lst.append(f)
        return self._passed_functions

    def _called_parameter(self, node):
        """The functions a call through a callable parameter (``frz_fn(...)``) may reach:
        those passed by name for that parameter."""
        kids = list(node.get_children())
        if not kids:
            return []
        callee = kids[0]
        while callee.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and list(callee.get_children()):
            callee = list(callee.get_children())[0]
        parm = callee.referenced if callee.kind.name == "DECL_REF_EXPR" else None
        if parm is None or parm.kind.name != "PARM_DECL":
            return []
        owner = parm.semantic_parent
        if owner is None:
            return []
        params = [c for c in owner.get_children() if c.kind.name == "PARM_DECL"]
        index = next((i for i, c in enumerate(params) if c.get_usr() == parm.get_usr()), None)
        if index is None:
            return []
        return self._passed_function_map().get((owner.get_usr(), index), [])

    def call(self, node, env):
        self._record_this_space(node, env)
        self._last_fitting = []
        info = self.resolve_call(node)
        overloads = self._last_fitting
        if node.referenced is None:
            # a dependent member call: the space of its object for the method it names, or for each
            # method that fits (`d.present()` on a template's `const D& d`)
            for method in self._member_fitting(node) or ([info] if info is not None else []):
                self._record_this_space(node, env, method.cursor)
        if info is None and len(overloads) > 1 \
                and all(ind == "ref" for o in overloads for _, _, ind in o.slots):
            # a dependent call that overload resolution settles only at the
            # instantiation (woof.ad's samf twin: ``samf_val(a)`` in a
            # ``template <typename A> s_sqrt(const A& a)``, over the double, Dual
            # and RevVar overloads): every overload that fits, with the call's spaces
            for overload in overloads:
                self._call_info(node, env, overload)
            return
        if info is None:
            # through a callable parameter: each function passed for it, with the call's spaces.
            # A nullptr argument keeps a cast only where every such function names the same one:
            # the body is shared by their instantiations (apply(f) and apply(g) over fn(nullptr))
            casts = {}
            for passed in self._called_parameter(node):
                before = dict(self.null_casts)
                self._call_info(node, env, passed)
                for span, text in self.null_casts.items():
                    if before.get(span) != text:
                        casts.setdefault(span, set()).add(text)
            for span, texts in casts.items():
                if len(texts) > 1:
                    del self.null_casts[span]
            return
        self._call_info(node, env, info)

    def _call_info(self, node, env, info):
        if not info.slots:
            self.request(info, (), node)
            return
        args = _call_arguments(node)
        spaces = []
        dataless = {}           # slot -> the dataless local handed there
        for index, parm, ind in info.slots:
            if ind == "gstruct":
                s = self.gspace(args[index], env) if index < len(args) else None
                if s is None and index < len(args):
                    # a local declared empty (`MynnArray<float,2> chem1{};`) and never given
                    # data: it wraps none (RRFS MYNN v6.1.1's absent chemistry), as nullptr does
                    d = _copied_local(args[index])
                    if d is not None and d.get_usr() not in env and self._declared_dataless(d):
                        s = NULL
                        dataless[len(spaces)] = d
                if s is None and index < len(args) and _empty_braces(args[index]):
                    # `{}` handed for a space-generic struct: it wraps no data, as nullptr
                    # (RRFS NSSL's absent optional arrays, f_nssl_collect_level(..., {}, ...))
                    s = NULL
                if s is None:
                    self.rw.refuse(args[index] if index < len(args) else node,
                                   f"cannot tell which address space the data of the argument for "
                                   f"{info.name}({parm.spelling}) lives in")
                spaces.append(s)
                continue
            if index >= len(args) or args[index].location.file is None \
                    or args[index].extent.start.offset == args[index].extent.end.offset:
                # a defaulted argument: the callee's own default (nullptr)
                spaces.append(THREAD if ind == "ref" else DEVICE)
                continue
            if ind == "ptr" and _is_this(args[index]):
                s = THREAD      # f(this): the method's own copy; a copy for another space: _this_arguments
            else:
                s = self.space(args[index], env, lvalue=(ind == "ref"))
            if ind == "ref" and s in (None, NULL):
                s = THREAD  # a temporary (a literal, an rvalue) bound to a const reference
            if s is None and ind != "ref":
                # a pointer local that only ever holds nullptr (satmedmf's
                # `double* dtend=(double*)nullptr` handed on unread): device
                d = _null_local(args[index])
                if d is not None and d.get_usr() in self.null_locals:
                    s = DEVICE
                    env[d.get_usr()] = s
                    self.var_spaces.setdefault(d.get_usr(), set()).add(s)
                    self.inst_var_spaces.setdefault(self._instance, {}).setdefault(
                        d.get_usr(), set()).add(s)
            if s is None:
                if ind == "ref":
                    s = THREAD
                else:
                    self.rw.refuse(args[index], f"cannot tell which address space the argument "
                                                f"for {info.name}({parm.spelling}) lives in")
            spaces.append(s)
        # nullptr converts to every address space: name one, or overloads
        # would be ambiguous.  The nearest pointer of the same parameter
        # type, preceding first (`f(q, nullptr)`: an optional second buffer
        # beside a first, which the callee may choose between), else device.
        def fill_for(k):
            spelled = info.slots[k][1].type.spelling
            order = list(range(k - 1, -1, -1)) + list(range(k + 1, len(spaces)))
            for j in order:
                if spaces[j] != NULL and info.slots[j][2] != "gstruct" \
                        and info.slots[j][1].type.spelling == spelled:
                    return spaces[j]
            return DEVICE
        # A space-generic struct holding no data (nullptr, a number converted: woof.ad's
        # RevVar(1.0); a local never given data) takes the space of the struct handed
        # beside it of the same type (rev_binary(a, RevVar(1.0)): one tape), else device.
        def gfill_for(k):
            spelled = info.slots[k][1].type.spelling
            order = list(range(k - 1, -1, -1)) + list(range(k + 1, len(spaces)))
            for j in order:
                if spaces[j] != NULL and info.slots[j][2] == "gstruct" \
                        and info.slots[j][1].type.spelling == spelled:
                    return spaces[j]
            return DEVICE
        for k, ((index, parm, ind), sp) in enumerate(zip(info.slots, spaces)):
            if sp != NULL or ind != "gstruct":
                continue
            s = spaces[k] = gfill_for(k)
            if k in dataless:
                d = dataless[k]
                env[d.get_usr()] = s
                self.var_spaces.setdefault(d.get_usr(), set()).add(s)
                self.inst_var_spaces.setdefault(self._instance, {}).setdefault(d.get_usr(), set()).add(s)
            elif _null_literal(args[index]) or _empty_braces(args[index]):
                # ... and nullptr is named as that struct, or a call that passes it would
                # match every instance (TEMPO's rain_fallspeed(..., nullptr, nullptr)
                # beside rain_fallspeed(..., &substeps, &ktop))
                t = parm.type.get_pointee() if _indirection(parm.type) == "ref" else parm.type
                # only the outer const goes: View<const float> stays a view of const data
                spelled = re.sub(r"^const\s+|\s+const$", "", self.rw._spell_type(t, drop_const=False).strip())
                if spelled.endswith(">"):
                    start, end = self.rw.span(args[index])
                    self.null_casts[(start, end)] = f"{spelled[:-1].rstrip()}, {self.rw.SPACE_INDEX[s]}>("
        for k, ((index, parm, ind), sp) in enumerate(zip(info.slots, spaces)):
            if sp == NULL and ind != "gstruct":
                fill = fill_for(k)
                cast = self._null_cast_node(args[index])
                if cast is not None:            # `(T*)0`: that cast names the space itself
                    self._name_cast(cast, fill)
                    spaces[k] = fill
                    continue
                pointee = self.rw._spell_type(parm.type.get_pointee(), drop_const=False)
                start, end = self.rw.span(args[index])
                self.null_casts[(start, end)] = f"static_cast<{fill} {pointee}*>("
                spaces[k] = fill
        this_slots = {k for k, (index, _, ind) in enumerate(info.slots)
                      if index < len(args) and ((ind == "ptr" and _is_this(args[index]))
                                                or (ind == "ref" and _is_deref_this(args[index])))}
        if this_slots and self._instance is not None:
            method = self.functions.get(self._instance[0])
            if method is not None:
                self.this_calls.setdefault(self._pattern_usr(method.cursor), []).append(
                    (self._instance, info, tuple(spaces), this_slots))
        self.request(info, tuple(spaces), node)

    def space(self, e, env, *, lvalue=False):
        K = self.ci.CursorKind
        kind = e.kind.name
        children = [c for c in e.get_children()
                    if c.kind not in (K.TYPE_REF, K.TEMPLATE_REF, K.NAMESPACE_REF)]
        if kind in _PASS_THROUGH:
            if not children:
                return None
            if kind in _CASTS and _indirection(e.type) == "ptr" and self.integral(children[-1]):
                return NULL if children[-1].kind.name == "INTEGER_LITERAL" else DEVICE
            return self.space(children[-1], env, lvalue=lvalue)
        if kind in ("CXX_NULL_PTR_LITERAL_EXPR", "GNU_NULL_EXPR", "INTEGER_LITERAL"):
            return NULL
        if kind == "CXX_THIS_EXPR" and _pointer_record(e.type) in self.local_only():
            return THREAD       # the object of a struct that lives only in functions' storage
        if kind == "STRING_LITERAL":
            return CONSTANT     # program-scope data, as Metal places a string literal
        if kind == "DECL_REF_EXPR":
            d = e.referenced
            if d is None:
                return None
            usr = d.get_usr()
            if d.kind.name == "VAR_DECL" and _indirection(d.type) is None and self.rw.slot_local(d):
                return DEVICE       # a slotted local lives in its thread's device slot
            if usr in self.slot_arrays:
                return DEVICE       # ... and so does a slotted local array (slot_arrays)
            if d.kind.name == "VAR_DECL" and _indirection(d.type) is None and self.generic_name(d.type) \
                    and d.semantic_parent is not None and d.semantic_parent.kind.name in (
                        "FUNCTION_DECL", "FUNCTION_TEMPLATE", "CXX_METHOD", "CONSTRUCTOR") \
                    and not any(c.kind == K.ANNOTATE_ATTR and c.spelling == "woof_shared" for c in d.get_children()):
                # a space-generic struct local (not __shared__) is a thread object; env holds the space of
                # its data (woof.ad's `RevTape<T> _ad_tape(...)` and `&_ad_tape`)
                return THREAD
            if usr in env:
                return env[usr]
            if d.kind.name == "VAR_DECL":
                if any(c.kind == K.ANNOTATE_ATTR and c.spelling == "woof_shared" for c in d.get_children()):
                    return THREADGROUP
                parent = d.semantic_parent
                if parent is not None and parent.kind.name in ("TRANSLATION_UNIT", "NAMESPACE", "LINKAGE_SPEC"):
                    return self.rw.program_var_space(d)    # a mutable global is a device buffer
                if parent is not None and parent.kind.name in ("STRUCT_DECL", "CLASS_DECL", "CLASS_TEMPLATE",
                                                               "CLASS_TEMPLATE_PARTIAL_SPECIALIZATION"):
                    return CONSTANT     # a static data member: program scope, so `constant`
                if _indirection(d.type) == "ptr":
                    return None  # a local pointer we could not resolve
                return THREAD
            if d.kind.name == "PARM_DECL":
                if _indirection(d.type):
                    return None
                return THREAD
            return None
        if kind == "ARRAY_SUBSCRIPT_EXPR":
            if children and _is_table(children[0].type) and not lvalue:
                return DEVICE           # an address table's entry: a device pointer
            if children and _indirection(children[0].type) is None:
                # `obj[i]` on a class object inside a template, where clang
                # leaves the operator call unresolved: its operator[]'s space
                op = self._subscript_operator(children[0])
                if op is not None:
                    key = (op.cursor.get_usr(), ())
                    if key not in self.returns and key not in self._analysing:
                        self.request(op, (), e)
                        self.analyse_instance(op, ())
                    return self.returns.get(key)
            return self.space(children[0], env) if children else None
        if kind == "MEMBER_REF_EXPR":
            member = e.referenced
            if member is None and children:
                member = self._dependent_field(e, children[0])   # `s.f` on a template's struct
            if member is not None and member.kind.name == "FIELD_DECL" and children \
                    and _indirection(member.type) == "ptr" and member.semantic_parent is not None \
                    and member.semantic_parent.spelling.split("<", 1)[0] in self.generic:
                return self.gspace(children[0], env)
            if member is not None and member.kind.name == "FIELD_DECL" and not lvalue \
                    and _indirection(member.type) == "ptr":
                return self.rw._field_space(member)
            if member is not None and member.kind.name == "FIELD_DECL" and _indirection(member.type) == "ref":
                # `s.r` names the object the reference member is bound to: its space, not s's
                return self.rw._reference_field_space(member)
            if not children:
                return THREAD  # implicit this->member inside a method
            base = children[0]
            if _indirection(base.type) == "ptr":
                return self.space(base, env)
            return self.space(base, env, lvalue=True)
        if kind == "UNARY_OPERATOR":
            if children and not lvalue and _is_table(children[0].type) and _operator(e, children) == "*":
                return DEVICE           # *table: its first entry
            if lvalue and _operator(e, children) in ("-", "+", "!", "~"):
                return THREAD           # a prvalue: a temporary binds the reference
            if children and _operator(e, children) == "*" and _pointer_field(children[0]):
                # `*p` on a pointer field (implicit this->p): the field's pointee space,
                # not the space of the object holding it
                return self.space(children[0], env)
            return self.space(children[0], env, lvalue=True) if children else None
        if kind == "BINARY_OPERATOR":
            if e.type.get_canonical().kind.name == "DEPENDENT" and not lvalue \
                    and _operator(e, children) in ("+", "-"):
                # pointer arithmetic in a template: the pointer operand's space
                for c in children:
                    if _indirection(c.type) == "ptr" or c.type.get_canonical().kind.name == "DEPENDENT":
                        sp = self.space(c, env)
                        if sp in (DEVICE, CONSTANT, THREADGROUP, THREAD):
                            return sp
            if _indirection(e.type) == "ptr":
                for c in children:
                    if _indirection(c.type) == "ptr" or c.type.get_canonical().kind.name.endswith("ARRAY"):
                        return self.space(c, env)
            if children and lvalue:
                op = _operator(e, children)
                if op == ",":
                    return self.space(children[-1], env, lvalue=True)
                if op is not None and (op == "=" or (op.endswith("=") and op not in ("==", "!=", "<=", ">="))):
                    return self.space(children[0], env, lvalue=True)
                return THREAD           # arithmetic: a prvalue temporary
            return None
        if kind == "CONDITIONAL_OPERATOR" and len(children) == 3:
            a, b = self.space(children[1], env, lvalue=lvalue), self.space(children[2], env, lvalue=lvalue)
            # `c ? p : (T*)0`: the null cast takes the other branch's space
            for null_side, other in ((children[1], b), (children[2], a)):
                cast = self._null_cast_node(null_side)
                if cast is not None and other not in (None, NULL):
                    self._name_cast(cast, other)
            if a in (None, NULL):
                return b
            if b in (None, NULL) or a == b:
                return a
            self.rw.refuse(e, f"a conditional chooses between {a} and {b} pointers")
        if kind == "CALL_EXPR":
            ref = e.referenced
            if ref is not None and self._generic_method(ref):
                # `a(i)` on a space-generic struct: a reference into its data
                return self.gspace(self._call_object(e), env)
            operands = [c for c in children if c.type.get_canonical().kind.name != "OVERLOAD"]
            if ref is None and len(operands) == 2 and len(children) == 3 \
                    and [t.spelling for t in e.get_tokens()][len(list(operands[0].get_tokens())):][:1] in (["+"], ["-"]):
                # `p + i` in a template where an operator+ is in scope (woof.ad's RevVar's):
                # clang keeps pointer arithmetic an unresolved operator call; the pointer's space.
                # An operand of dependent type (`(p - i) + 3`'s inner call) may be the pointer.
                ptrs = [c for c in operands if _indirection(c.type) == "ptr"
                        or c.type.get_canonical().kind.name in ("DEPENDENT", "UNEXPOSED")]
                if len(ptrs) == 1:
                    return self.space(ptrs[0], env)
            if len(children) == 2:
                # `*q` in a template where an operator* is in scope (GFReal's): clang keeps the
                # dereference an unresolved operator call whose children are the operand and
                # the overloaded operator* reference (libclang lists the operand first); a raw
                # pointer operand dereferences to the memory it points into
                operand = [c for c in children if c.referenced is None or c.referenced.spelling != "operator*"]
                if len(operand) == 1 and _indirection(operand[0].type) == "ptr":
                    return self.space(operand[0], env)
            info = self.resolve_call(e)
            if info is not None and info.returns and ref is not None and ref.kind.name == "CXX_METHOD" \
                    and self._returns_own_storage(info):
                # a member handing out the object's own storage (TEMPO's
                # TCol<T>::operator[] on its raw bytes): in the object's space
                obj = self._call_object(e)
                if obj is not None:
                    sp = self.space(obj, env, lvalue=True) if _indirection(obj.type) != "ptr" \
                        else self.space(obj, env)
                    if sp is not None:
                        return sp
            if info is not None and info.returns:
                args = _call_arguments(e)
                spaces = tuple(((self.gspace(args[i], env) if ind == "gstruct" else
                                 self.space(args[i], env, lvalue=(ind == "ref"))) if i < len(args) else None)
                               or (THREAD if ind in ("ref", "gstruct") else DEVICE)
                               for i, _, ind in info.slots)
                spaces = tuple(DEVICE if s == NULL else s for s in spaces)
                key = (info.cursor.get_usr(), spaces)
                if key not in self.returns:
                    self.request(info, spaces, e)
                    self.analyse_instance(info, spaces)
                return self.returns.get(key)
            return THREAD if lvalue else None
        if kind in ("COMPOUND_LITERAL_EXPR", "INIT_LIST_EXPR"):
            return THREAD
        return THREAD if lvalue else None


def _is_table(t) -> bool:
    """``T**`` / ``T* const*``: a pointer whose pointee is a pointer."""
    c = t.get_canonical()
    return c.kind.name == "POINTER" and c.get_pointee().get_canonical().kind.name == "POINTER"


def _pointer_array_field(node):
    """The field ``s.ps`` an element store ``s.ps[k] = ...`` writes, when the
    field is an array of pointers; else None."""
    kids = list(node.get_children())
    if not kids:
        return None
    base = kids[0]
    while base.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(list(base.get_children())) == 1:
        base = list(base.get_children())[0]
    ref = base.referenced if base.kind.name == "MEMBER_REF_EXPR" else None
    if ref is None or ref.kind.name != "FIELD_DECL":
        return None
    t = ref.type.get_canonical()
    if t.kind.name not in ("CONSTANTARRAY", "INCOMPLETEARRAY"):
        return None
    return ref if t.element_type.get_canonical().kind.name == "POINTER" else None


def _local_pointer_array(e):
    """The local ``T* a[N]`` an expression names (``a`` or ``a[i]``'s base,
    through parens and implicit casts), else None."""
    while True:
        kids = list(e.get_children())
        if e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR") and len(kids) == 1:
            e = kids[0]
        elif e.kind.name == "ARRAY_SUBSCRIPT_EXPR" and kids:
            e = kids[0]
        else:
            break
    d = e.referenced if e.kind.name == "DECL_REF_EXPR" else None
    if d is None or d.kind.name != "VAR_DECL":
        return None
    c = d.type.get_canonical()
    # DEPENDENTSIZEDARRAY: `T* a[NCAT]` in a template on NCAT (p3's qi_/ni_)
    if c.kind.name not in ("CONSTANTARRAY", "DEPENDENTSIZEDARRAY") \
            or c.element_type.get_canonical().kind.name != "POINTER":
        return None
    return d


def _pointer_array_element(e) -> bool:
    """``a[i]`` itself, one subscript of a local ``T* a[N]`` (not ``a[i][j]``,
    the float it points at)."""
    if e.kind.name != "ARRAY_SUBSCRIPT_EXPR":
        return False
    base = next(iter(e.get_children()), None)
    while base is not None and base.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR"):
        base = next(iter(base.get_children()), None)
    return base is not None and base.kind.name == "DECL_REF_EXPR" and _local_pointer_array(base) is not None


def field_key(field):
    """A field across a class template's pattern and its instantiations
    (whose FIELD_DECLs have their own USRs): owner name and field name."""
    parent = field.semantic_parent
    return ((parent.spelling.split("<", 1)[0] if parent is not None else ""), field.spelling)


def _pointer_field(e):
    """``e`` (through parentheses and implicit conversions) names a pointer field."""
    while e.kind.name in ("UNEXPOSED_EXPR", "PAREN_EXPR", "IMPLICIT_CAST_EXPR"):
        kids = list(e.get_children())
        if len(kids) != 1:
            return False
        e = kids[0]
    ref = e.referenced if e.kind.name == "MEMBER_REF_EXPR" else None
    return ref is not None and ref.kind.name == "FIELD_DECL" and _indirection(ref.type) == "ptr"


def _operator(e, children):
    """The operator token of a unary or binary expression."""
    toks = list(e.get_tokens())
    if not toks:
        return None
    if len(children) == 1:                      # unary: prefix or postfix
        inner = children[0].extent
        for t in toks:
            if t.extent.end.offset <= inner.start.offset or t.extent.start.offset >= inner.end.offset:
                return t.spelling
        return None
    lhs_end = children[0].extent.end.offset
    rhs_start = children[1].extent.start.offset
    for t in toks:
        if lhs_end <= t.extent.start.offset and t.extent.end.offset <= rhs_start:
            return t.spelling
    return None


def _template_return(cursor):
    # FUNCTION_TEMPLATE has no result_type; read the declared return type
    # from its type spelling ("W<T> (T *, int)" -> "W<T>").
    spelled = cursor.type.spelling
    head = spelled.split("(")[0].strip()
    if head.endswith("&"):
        return "ref"
    if head.endswith("*"):
        return "ptr"
    return None
