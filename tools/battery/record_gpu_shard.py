"""Give every test file with a device case its row in tools/battery/gpu_shard_files.txt.

    python -m tools.battery.record_gpu_shard            # write the missing rows
    python -m tools.battery.record_gpu_shard --check    # name them, exit 1, write nothing

Run it in a change that adds a GPU test file. The rules that find a device
case are the ones in tests/test_gpu_shard_manifest.py, loaded from that file.

A new row goes into the sorted "Recorded rows" block at the end of shard 1,
and the file's row in off_list_files.txt, if it has one, is dropped: a file on
a gate's list does not also say why no gate runs it. Rows written by hand
elsewhere in the list stay where they are.

Three kinds of file are named and not written, because a shard row would not
make a card run them: a file whose every test skips without the mlx package,
a file with no case under "gpu and not slow and not network", and a file that
skips without CUDA but has no gpu mark. A file that skips for want of data or
a setting still gets its row; say what it needs in must_run_gates.txt.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKEXPR = "gpu and not slow and not network"
BLOCK = "# Recorded rows (python -m tools.battery.record_gpu_shard): files with a device case that no shard ran."


def _guard():
    """The manifest test's own module, for its device rules."""
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    spec = importlib.util.spec_from_file_location(
        "_gpu_shard_guard", REPO_ROOT / "tests" / "test_gpu_shard_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def missing_files(guard) -> list[str]:
    """Files with a device case that the manifest test does not accept as listed."""
    manual = (REPO_ROOT / "tools/battery/must_run_gates.txt").read_text(encoding="utf-8")
    declared = set(guard.SLOW_DEVICE_FILES)
    declared.update(line.split()[0] for line in manual.splitlines()
                    if line.strip() and not line.startswith("#"))
    found = guard._unsharded_device_files(REPO_ROOT, set(guard._entries()) | guard.LIVE_INPUT_FILES)
    # A manual-gate or slow-file row does not account for a requires_gpu case under tests/.
    return sorted(entry for entry, rules in found.items()
                  if entry not in declared or ("requires_gpu" in rules and entry.startswith("tests/")))


def metal_only(path: Path) -> bool:
    """Whether every test of the module skips where the mlx package is absent."""
    def needs_mlx(node) -> bool:
        # The mark itself or a list of marks; a mark on one parametrized case leaves the others.
        if isinstance(node, (ast.List, ast.Tuple)):
            return any(needs_mlx(item) for item in node.elts)
        if isinstance(node, ast.Name):
            return node.id in marks
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "skipif" and bool(node.args)
                and "find_spec('mlx') is None" in ast.unparse(node.args[0])
                and not re.search(r"\b(and|not)\b", ast.unparse(node.args[0])))

    marks, tests = set(), []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Assign, ast.Expr)) and any(
                ast.unparse(call).startswith(("pytest.importorskip('mlx'", "pytest.importorskip('mlx."))
                for call in ast.walk(node) if isinstance(call, ast.Call)):
            return True
        if isinstance(node, ast.Assign) and needs_mlx(node.value):
            marks.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")
                or isinstance(node, ast.ClassDef) and node.name.startswith("Test")):
            tests.append(any(needs_mlx(d) for d in node.decorator_list))
    return "pytestmark" in marks or (bool(tests) and all(tests))


def collected(entries: list[str]) -> set[str]:
    """The entries from which the device leg's marker expression selects a case."""
    if not entries:
        return set()
    env = {k: v for k, v in os.environ.items() if k != "GPUWM_NO_LOCAL_GPU"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--collect-only",
         "-m", MARKEXPR, *entries],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode not in (0, 5):
        raise SystemExit(f"collection failed (rc={run.returncode})\n{run.stdout[-4000:]}{run.stderr[-4000:]}")
    return {line.split("::", 1)[0].replace("\\", "/") for line in run.stdout.splitlines() if "::" in line}


def with_rows(text: str, entries: list[str], marker: str) -> str:
    """The list's text with ``entries`` merged into the recorded block, before shard 2's marker."""
    lines = text.splitlines()
    end = next(i for i, line in enumerate(lines) if marker in line)
    if BLOCK in lines[:end]:
        start = lines.index(BLOCK) + 1
        stop = next(i for i in range(start, end + 1) if i == end or not lines[i].strip())
        rows, notes = {}, []  # each row keeps the comment lines above it
        for line in lines[start:stop]:
            notes.append(line)
            if not line.startswith("#"):
                rows[line], notes = notes, []
        for entry in entries:
            rows.setdefault(entry, [entry])
        lines[start:stop] = [line for entry in sorted(rows) for line in rows[entry]] + notes
    else:
        lines[end:end] = [BLOCK, *sorted(entries), ""]
    return "\n".join(lines) + "\n"


def without_rows(text: str, entries: list[str]) -> str:
    """The off-list's text without the rows of ``entries``."""
    drop = set(entries)
    return "".join(line for line in text.splitlines(keepends=True)
                   if line.split("#", 1)[0].strip() not in drop)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="name the missing rows; exit 1 if any, write nothing")
    args = parser.parse_args(argv)
    guard = _guard()
    missing = missing_files(guard)
    unmarked = guard._skip_only_device_files(REPO_ROOT)
    missing = [entry for entry in missing if entry not in unmarked]
    metal = [entry for entry in missing if metal_only(REPO_ROOT / entry)]
    rows = [entry for entry in missing if entry not in metal]
    selected = collected(rows)
    unselected = [entry for entry in rows if entry not in selected]
    rows = [entry for entry in rows if entry in selected]
    for entry in unmarked:
        print(f"NOT WRITTEN {entry}: skips without CUDA but has no gpu mark; mark each case pytest.mark.gpu")
    for entry in metal:
        print(f"NOT WRITTEN {entry}: needs the mlx package; give it a row in must_run_gates.txt")
    for entry in unselected:
        print(f"NOT WRITTEN {entry}: no case under {MARKEXPR!r}; "
              "give it a row in must_run_gates.txt or SLOW_DEVICE_FILES "
              "(LIVE_INPUT_FILES if it uses requires_gpu)")
    for entry in rows:
        print(f"{'missing' if args.check else 'added'} {entry}")
    if rows and not args.check:
        shard = guard.MANIFEST
        off = shard.with_name("off_list_files.txt")
        # The off-list first: if the second write fails, the files are still missing and a rerun repairs both.
        off.write_text(without_rows(off.read_text(encoding="utf-8"), rows), encoding="utf-8", newline="\n")
        shard.write_text(with_rows(shard.read_text(encoding="utf-8"), rows, guard.SHARD2_MARKER),
                         encoding="utf-8", newline="\n")
    print(f"gpu shard: {len(rows)} row(s) {'missing' if args.check else 'added'}, "
          f"{len(unmarked) + len(metal) + len(unselected)} file(s) need a change by hand")
    return 1 if unmarked or metal or unselected or (args.check and rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
