# SPDX-License-Identifier: Apache-2.0
"""Every kernel launch written out in the package passes as many arguments as the kernel takes.

THE BREAKAGE THIS PREVENTS (1.2.13): three kernels got one more parameter and the hex diagnostics kept their old launches.
CUDA checks no count: the kernel read whatever lay behind the last argument, and nothing failed.
Counted: launches whose arguments stand in a tuple at the call. A ``*`` part is counted where it walks a name the module
gives a literal; otherwise the arguments written out must not be more than the kernel takes.
"""
import ast
import functools
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREES = ("woof", "recast-woof-rda/woof_rda")
#: (file, kernel): why the launch and the text differ.
REWRITTEN = {
    ("woof/core/rk3_graph.py", "pd_scale_field"): "the graph's text takes dt as a pointer and a slot",
    ("woof/ensemble/batch_ruc.py", "ruc_driver_epilogue"): "the member text adds three per-member arrays",
    ("woof/hex/ad/livetape/kernels.py", "satmedmf_column"): "the branch for engines without a tiled workspace",
    ("woof/core/rrtmg_lw.py", "rlw_rtrn_march_coalesced"): "the text's parameters come from macros",
    ("woof/hex/mpasphys/rrtmg_lw_v842.py", "rlw_rtrn_march_coalesced"): "the text's parameters come from macros",
    ("woof/grad/wrfplus/ducu.py", "ducu_base"): "the text's parameters come from macros",
}
#: A kernel's name, the end of the call that names it, and the launch.
_LAUNCH = re.compile(r"""["'](\w+)["'][^()"']*(?:\([^()]*\)[^()"']*)*\)\s*\(""")
_KERNEL = re.compile(r"__global__\s+void\s+(\w+)\s*\(")


def _files(*suffixes):
    return [p for tree in TREES for p in sorted((ROOT / tree).rglob("*")) if p.suffix in suffixes and "__pycache__" not in p.parts]


def _signatures():
    counts = {}
    for path in _files(".cu", ".cuh", ".py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "__global__" not in text:
            continue
        for match in _KERNEL.finditer(text):
            start = end = match.end()
            depth = 1
            while depth and end < len(text):
                depth += (text[end] == "(") - (text[end] == ")")
                end += 1
            inside = re.sub(r"//[^\n]*|/\*.*?\*/", "", text[start:end - 1], flags=re.S).strip()
            counts.setdefault(match[1], set()).add(0 if inside in ("", "void") else inside.count(",") + 1)
    return counts


def _starred(node, literals):
    """How many arguments a ``*`` part gives, or None when only a run can say."""
    walked = node.value
    if isinstance(walked, ast.GeneratorExp) and len(walked.generators) == 1 and not walked.generators[0].ifs:
        walked = walked.generators[0].iter
    if isinstance(walked, (ast.Tuple, ast.List)):
        return None if any(isinstance(e, ast.Starred) for e in walked.elts) else len(walked.elts)
    if isinstance(walked, ast.Subscript) and isinstance(walked.value, ast.Name) and walked.value.id in literals \
            and isinstance(walked.slice, ast.Slice) and walked.slice.lower is walked.slice.step is None \
            and isinstance(walked.slice.upper, ast.Constant) and walked.slice.upper.value >= 0:
        return min(walked.slice.upper.value, literals[walked.value.id])
    return literals.get(walked.id) if isinstance(walked, ast.Name) else None


def _literals(tree, imported=True):
    """The length of each tuple or list the module writes out or takes from a module of the package."""
    literals = {}
    for node in tree.body:
        if imported and isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").startswith("woof."):
            source = ROOT / (node.module.replace(".", "/") + ".py")
            if source.is_file():
                theirs = _module_literals(source)
                literals.update({a.asname or a.name: theirs[a.name] for a in node.names if a.name in theirs})
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = node.value
            if isinstance(value, (ast.Tuple, ast.List)) and not any(isinstance(e, ast.Starred) for e in value.elts):
                literals[node.targets[0].id] = len(value.elts)
    if imported:                                         # rates = [f(name) for name in NAMES], where rates is set once
        stored = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.ListComp) and isinstance(node.targets[0], ast.Name) \
                    and stored[node.targets[0].id] == 1 and len(node.value.generators) == 1 \
                    and not node.value.generators[0].ifs and getattr(node.value.generators[0].iter, "id", None) in literals:
                literals[node.targets[0].id] = literals[node.value.generators[0].iter.id]
    return literals


@functools.cache
def _module_literals(path):
    return _literals(ast.parse(path.read_text(encoding="utf-8")), imported=False)


def _launches(tree, kernels):
    literals = _literals(tree)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and len(node.args) >= 3
                and isinstance(node.args[2], ast.Tuple)):
            continue
        named = [a.value for a in node.func.args if isinstance(a, ast.Constant) and a.value in kernels]
        if named:
            parts = [_starred(e, literals) if isinstance(e, ast.Starred) else 1 for e in node.args[2].elts]
            yield node.lineno, named[-1], sum(p or 0 for p in parts), None not in parts


def test_every_written_out_launch_passes_what_its_kernel_takes():
    kernels, wrong, whole = _signatures(), [], 0
    for path in _files(".py"):
        text = path.read_text(encoding="utf-8")
        if not kernels.keys() & set(_LAUNCH.findall(text)):
            continue
        name = path.relative_to(ROOT).as_posix()
        for line, kernel, passed, known in _launches(ast.parse(text), kernels):
            whole += known
            takes = kernels[kernel]
            if (passed not in takes if known else passed > max(takes)) and (name, kernel) not in REWRITTEN:
                wrong.append(f"{name}:{line}: {kernel} is launched with {passed} arguments and takes {sorted(takes)}")
    assert not wrong, "\n".join(wrong)
    assert whole > 500, f"only {whole} launches were counted"


def test_a_launch_that_lacks_one_is_seen():
    tree = ast.parse("NAMES = ('a', 'b')\nget_kernel('u', 'k')((1,), (1,), (x, *(s[n] for n in NAMES), y))\n"
                     "get_kernel('u', 'k')((1,), (1,), (x, *rest))\n")
    assert [(k, n, known) for _, k, n, known in _launches(tree, {"k": {5}})] == [("k", 4, True), ("k", 1, False)]
