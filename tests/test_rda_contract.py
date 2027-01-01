"""WOOF-RDA's contract with `woof`: every `woof.*` name `recast-woof-rda/woof_rda` uses exists, and is called
with arguments the signature accepts.

THE BREAKAGE IT PREVENTS: WOOF-RDA (the `recast-woof-rda` distribution, imported only from a GPU lane that
this fork's CPU and Metal lanes never run) calls into the hex engine and the compiled adjoint engine by name,
private names included (`_BufToken`, `_DiskSnap`, `_gather_kernels`, `_FWD_BRANCH_OUT_INDICES`,
`NOOP_KERNELS`, `LINEAR_NO_PRIMAL_KERNELS`).  A fork edit that renames or re-signs one of them broke nothing
the fork tests: the first sign was an ImportError on a 96 GB card in the middle of a cycle.  Worse, some of
those imports sit inside `try/except ImportError` fallbacks in RDA (`hbm_adjoint_engine`), so a rename there
degrades the adjoint silently instead of stopping.  This file turns every such use into a failure here.

How it checks, on any host (no cupy, no GPU needed; `WOOF_BACKEND=host` is enough):

* an AST scan of every file under `recast-woof-rda/woof_rda` collects each `import woof...` and
  `from woof... import name`, each use of those names, and each CALL of one;
* each name is resolved on the live `woof` (attribute, or submodule when the name is a module);
* each call site is bound against `inspect.signature` of the resolved object with the call's positional count
  and keyword names (a starred call checks its keywords only), so a removed or renamed parameter fails;
* the private names are held to the shape RDA relies on (containers, dataclass fields, a zero-argument
  `_gather_kernels`), and the strided-RK kernels the `fast` cycle driver requires
  (`require_hex076_strided_rk`) are checked through RDA's own guard `verify_pinned_hexcore`;
* every `woof_rda` module is imported where it can be.  A module that needs cupy on a host without it is
  compiled instead (a syntax error still fails); with cupy (pb) every module must import.

The check reads RDA's source, it never edits it.  A deliberate change to one of these names on the `woof`
side is a change to RDA's call sites too: update both in one PR, never relax this file to fit.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RDA_ROOT = REPO_ROOT / "recast-woof-rda"
RDA_SRC = RDA_ROOT / "woof_rda"

pytestmark = pytest.mark.skipif(not RDA_SRC.is_dir(), reason="recast-woof-rda/ is not in this checkout")

# The names RDA is known to rely on that an AST scan sees only as imports.  Kept explicit so that dropping
# one from RDA's source (the scan then no longer lists it) cannot quietly shrink what this file holds.
PRIVATE_NAMES = (
    "_BufToken", "_DiskSnap", "_FWD_BRANCH_OUT_INDICES", "NOOP_KERNELS", "canonical_kernel",
    "LINEAR_NO_PRIMAL_KERNELS", "_gather_kernels",
)
# Imported by RDA under `try: ... except ImportError:` with a fallback (hbm_adjoint_engine).  `woof` does not
# define these two today (nor does upstream 1.2.4), so RDA runs on its fallbacks: an empty
# LINEAR_NO_PRIMAL_KERNELS and no gather-kernel table.  They are listed here so that the day one APPEARS
# the change in RDA's behaviour is a reviewed one: see test_optional_names_are_absent_or_correctly_shaped.
OPTIONAL_ABSENT_TODAY = frozenset({"LINEAR_NO_PRIMAL_KERNELS", "_gather_kernels"})
ENGINE = "woof.hex.ad.compiled.engine"


def _rda_files():
    return sorted(p for p in RDA_SRC.rglob("*.py"))


def _is_woof(name: str) -> bool:
    return name == "woof" or name.startswith("woof.")


class _Uses(ast.NodeVisitor):
    """The woof names a file imports, the dotted names it reads, and the calls it makes."""

    def __init__(self):
        self.alias = {}      # local name -> absolute dotted woof path
        self.refs = []       # (lineno, absolute dotted path) for every use of an imported name
        self.calls = []      # (lineno, absolute dotted path, n_positional, keywords, starred)
        self.optional = []   # (lineno, dotted path) imported under try/except ImportError: RDA has a fallback
        self._optional_depth = 0

    def visit_Try(self, node):
        guarded = any(
            h.type is None or any(isinstance(n, ast.Name) and n.id in ("ImportError", "ModuleNotFoundError")
                                  for n in ast.walk(h.type))
            for h in node.handlers)
        self._optional_depth += guarded
        for stmt in node.body:
            self.visit(stmt)
        self._optional_depth -= guarded
        for part in (node.handlers, node.orelse, node.finalbody):
            for stmt in part:
                self.visit(stmt)

    def visit_ImportFrom(self, node):
        if node.level == 0 and node.module and _is_woof(node.module):
            for a in node.names:
                self.alias[a.asname or a.name] = f"{node.module}.{a.name}"
                (self.optional if self._optional_depth else self.refs).append((node.lineno, f"{node.module}.{a.name}"))

    def visit_Import(self, node):
        for a in node.names:
            if _is_woof(a.name):
                self.alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                self.refs.append((node.lineno, a.name))

    def _dotted(self, node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in self.alias:
            return ".".join([self.alias[node.id], *reversed(parts)])
        return None

    def visit_Attribute(self, node):
        path = self._dotted(node)
        if path is not None and "." in path:
            self.refs.append((node.lineno, path))
        self.generic_visit(node)

    def visit_Call(self, node):
        path = self._dotted(node.func) if isinstance(node.func, (ast.Attribute, ast.Name)) else None
        if path is not None:
            starred = any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords)
            self.calls.append((node.lineno, path, len(node.args), [k.arg for k in node.keywords if k.arg], starred))
        self.generic_visit(node)


def _scan(path: Path) -> _Uses:
    u = _Uses()
    u.visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    return u


def _resolve(dotted: str):
    """(object, unresolved_tail) for `a.b.c`: the longest importable module prefix, then attributes while the
    object is a module.  Past the first non-module (a class or function attribute, such as a field RDA itself
    sets on a woof class) nothing is asserted and the tail is returned."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        mod = ".".join(parts[:i])
        try:
            obj = importlib.import_module(mod)
        except ModuleNotFoundError as exc:
            # only a missing prefix lets a shorter one try; a module that exists but needs a missing
            # dependency (cupy) is a real finding
            if exc.name and not (mod == exc.name or mod.startswith(exc.name + ".") or exc.name.startswith(mod + ".")):
                raise
            continue
        for k, attr in enumerate(parts[i:], start=i):
            if not inspect.ismodule(obj):
                return obj, parts[k:]
            try:
                obj = getattr(obj, attr)
            except AttributeError:
                try:
                    obj = importlib.import_module(f"{mod}.{attr}")
                except ModuleNotFoundError:
                    raise AttributeError(f"{mod} has no attribute {attr!r}") from None
            mod = f"{mod}.{attr}"
        return obj, []
    raise ImportError(dotted)


def _check_call(obj, npos, kwnames, starred):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    params = sig.parameters.values()
    has_varkw = any(p.kind is p.VAR_KEYWORD for p in params)
    if starred:
        accepted = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        bad = [k for k in kwnames if k not in accepted and not has_varkw]
        return f"unknown keyword(s) {bad} for {sig}" if bad else None
    try:
        sig.bind(*([None] * npos), **{k: None for k in kwnames})
    except TypeError as exc:
        return f"{exc} (signature {sig})"
    return None


@pytest.mark.parametrize("path", _rda_files(), ids=lambda p: str(p.relative_to(RDA_SRC)))
def test_every_woof_name_rda_uses_exists_and_its_calls_bind(path):
    uses = _scan(path)
    problems = []
    no_cupy = []   # names whose woof module imports cupy, on a host without it
    for lineno, dotted in sorted(set(uses.refs)):
        if dotted in ("woof",):
            continue
        try:
            _resolve(dotted)
        except ModuleNotFoundError as exc:
            if (exc.name or "").split(".")[0] == "cupy":
                no_cupy.append(f"{path.name}:{lineno}: {dotted}")
            else:
                problems.append(f"{path.name}:{lineno}: {dotted} -> {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - each is a finding, named below
            problems.append(f"{path.name}:{lineno}: {dotted} -> {type(exc).__name__}: {exc}")
    for lineno, dotted, npos, kwnames, starred in uses.calls:
        try:
            obj, tail = _resolve(dotted)
        except Exception:  # noqa: BLE001 - already reported above
            continue
        if tail:
            continue
        if not callable(obj):
            problems.append(f"{path.name}:{lineno}: {dotted} is called but is a {type(obj).__name__}")
            continue
        why = _check_call(obj, npos, kwnames, starred)
        if why:
            problems.append(f"{path.name}:{lineno}: call of {dotted}: {why}")
    assert not problems, "WOOF-RDA uses a woof name that is gone or re-signed:\n  " + "\n  ".join(problems)
    if no_cupy:
        # The same rule as tests/conftest.py's "SKIPPED at call: this install has no cupy": these modules
        # import cupy at module scope, so a host without it (the hosted CPU legs) cannot resolve them.  The
        # rest of the file was checked above; a host with cupy or WOOF_BACKEND=host checks these too.
        pytest.skip(f"no cupy in this install: {len(no_cupy)} name(s) need it to resolve, first {no_cupy[0]}")


def test_the_scan_sees_the_private_names_rda_relies_on():
    """If RDA stops importing one of these the guard below would silently stop covering it."""
    seen = set()
    for path in _rda_files():
        u = _scan(path)
        for _, dotted in u.refs + u.optional:
            if dotted.startswith(ENGINE + "."):
                seen.add(dotted[len(ENGINE) + 1:])
    missing = [n for n in PRIVATE_NAMES if n not in seen]
    assert not missing, f"RDA no longer imports {missing}: update PRIVATE_NAMES here with the RDA change"
    assert len(seen) >= len(PRIVATE_NAMES)


def test_private_adjoint_names_keep_the_shape_rda_reads():
    eng = importlib.import_module(ENGINE)
    assert isinstance(eng.NOOP_KERNELS, (set, frozenset)) and eng.NOOP_KERNELS
    assert all(isinstance(k, str) for k in eng.NOOP_KERNELS)
    br = eng._FWD_BRANCH_OUT_INDICES
    assert hasattr(br, "get") and br, "_FWD_BRANCH_OUT_INDICES must be a non-empty mapping with .get"
    for k, idx in br.items():
        assert isinstance(k, str) and all(isinstance(i, int) for i in idx), (k, idx)
    # canonical_kernel maps a name to a name and leaves a canonical one alone
    for k in sorted(eng.NOOP_KERNELS)[:3] + sorted(br)[:3]:
        c = eng.canonical_kernel(k)
        assert isinstance(c, str) and eng.canonical_kernel(c) == c
    # the tokens are built by keyword and read by field
    for cls, fields in ((eng._BufToken, ("bid", "elem_off", "shape", "dtype", "strides", "root_size", "size")),
                        (eng._DiskSnap, ("path", "shape", "dtype"))):
        got = set(inspect.signature(cls).parameters)
        assert set(fields) <= got, (cls.__name__, sorted(set(fields) - got))
    # RDA attaches `.device` to the token class when it lacks one: the class must accept the attribute
    assert not getattr(eng._BufToken, "__slots__", ()) or "device" in eng._BufToken.__slots__


def test_optional_names_are_absent_or_correctly_shaped():
    """RDA imports these inside try/except ImportError.  Absent they leave RDA on its fallbacks (the state
    pinned by OPTIONAL_ABSENT_TODAY); the day woof defines one, RDA's behaviour changes silently, so this
    fails until the shape RDA reads is checked and the list here is updated with that review."""
    eng = importlib.import_module(ENGINE)
    present = {n for n in OPTIONAL_ABSENT_TODAY if hasattr(eng, n)}
    assert not present, (f"{sorted(present)} now exist in {ENGINE}: RDA will stop using its fallbacks. "
                         "Check RDA's use (LINEAR_NO_PRIMAL_KERNELS: a set of kernel names; _gather_kernels: "
                         "a zero-argument callable) and drop the name from OPTIONAL_ABSENT_TODAY.")


def _skip_if_rda_dependency_missing(exc):
    """RDA's own third-party dependencies (eccodes, Pillow, requests...) come with `pixi -e rda-cpu`/`-e rda`;
    an environment without them cannot import RDA at all, which says nothing about the contract."""
    if exc.name and exc.name.split(".")[0] not in ("woof", "woof_rda"):
        pytest.skip(f"RDA dependency {exc.name!r} is not installed (run in the rda or rda-cpu pixi environment)")


def test_strided_rk_kernels_the_fast_driver_requires_are_in_the_hex_engine(monkeypatch):
    """`require_hex076_strided_rk` (true in the shipped fast recipe): the guard RDA runs before a cycle."""
    monkeypatch.syspath_prepend(str(RDA_ROOT))
    try:
        cycle_driver = importlib.import_module("woof_rda.engines.fast.cycle_driver")
    except ModuleNotFoundError as exc:
        _skip_if_rda_dependency_missing(exc)
        raise
    driver_rrfs = importlib.import_module("woof.hex.mpasphys.rrfs.driver_rrfs")
    src = inspect.getsource(driver_rrfs)
    for k in ("mpas_rk_cells_strided_v842_f32", "mpas_rk_edges_strided_v842_f32"):
        assert k in src, f"woof.hex lost the strided-RK kernel {k}"
        assert f"'{k}'" in src, f"{k} is defined but never launched by driver_rrfs"
    # RDA's own guard, on the recipe as shipped, must accept this tree
    import yaml

    recipe = next((RDA_SRC / "configs").glob("fast_*.yaml"))
    cfg = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    assert cfg["engine"].get("require_hex076_strided_rk") is True
    cycle_driver.verify_pinned_hexcore(cfg)


def _rda_modules():
    names = ["woof_rda"]
    for p in _rda_files():
        rel = p.relative_to(RDA_ROOT).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        names.append(".".join(parts))
    return sorted(set(names))


@pytest.mark.parametrize("modname", _rda_modules())
def test_every_woof_rda_module_imports_or_compiles(modname, monkeypatch):
    monkeypatch.syspath_prepend(str(RDA_ROOT))
    try:
        importlib.import_module(modname)
        return
    except ModuleNotFoundError as exc:
        if exc.name not in ("cupy", "cupyx"):
            _skip_if_rda_dependency_missing(exc)
            raise
        if importlib.util.find_spec("cupy") is not None:
            raise
    # a GPU module on a host without cupy: it must at least compile (the AST scan above has read it)
    rel = Path(*modname.split("."))
    src = RDA_ROOT / (str(rel) + ".py")
    if not src.is_file():
        src = RDA_ROOT / rel / "__init__.py"
    compile(src.read_text(encoding="utf-8"), str(src), "exec")
