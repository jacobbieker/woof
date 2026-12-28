"""Does every kernel source woof ships translate to Metal?  Runs on any host; needs libclang, no Mac.

Three lists make up "every":

* the units the rounding audit composes (tools/cuda_rounding_check.py: the
  sources and options woof compiles) and the hex kernel pack's inventory;
* the same units as a default forecast composes them (``@forecast``), where
  they differ: its fast defaults are off in a plain process;
* a shipped ``.cu`` whose kernels are in none of those, translated from its
  own text;
* ``tools/metal_translation_unlisted.txt``: files that are only ever compiled
  with text their loader adds, and that no list composes yet, each with the
  reason.  They are NOT checked.  To take one off, give its factory to
  ``composed_units``.  A ``hex:`` row names a unit of the hex pack that Metal
  never compiles.

``tools/metal_translation_passed.json`` holds the digests of the units that
translated, in fast and in strict numerics, when the record was last written, so the test
(tests/test_metal_translation_gate.py) translates only what changed since: a
unit's text, options, name or headers.  The test does NOT notice a change of
the translator, its Metal headers or the loader's rules; after one, translate
everything again::

    python -m tools.metal_translation_gate --all --update

Translating is the first half: Apple's compiler can still refuse the result,
which only a run on a Mac shows.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PASSED = Path(__file__).with_name("metal_translation_passed.json")
UNLISTED = Path(__file__).with_name("metal_translation_unlisted.txt")
INCLUDE_DIRS = ("woof/core/kernels", "woof/ad/headers", "woof/hex/ad/compiled/kernels/include")
MODES = ("fast", "strict")
_KERNEL = re.compile(r"(?<!define )__global__\s+(?:\w+\s+)*?(\w+)\s*\(")
_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', re.M)
_BOUNDS = re.compile(r"__launch_bounds__\s*\([^)]*\)")


def digest(source: str, options) -> str:
    return hashlib.sha256(json.dumps([source, list(options)]).encode()).hexdigest()[:20]


def kernel_names(source: str) -> set[str]:
    return set(_KERNEL.findall(_BOUNDS.sub("", source)))


def unlisted() -> dict[str, str]:
    """name -> reason, of the files no list composes and that do not translate alone, and the units Metal has no use for."""
    rows = {}
    for line in UNLISTED.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            path, reason = line.split(None, 1)
            rows[path] = reason
    return rows


def shipped_files(root: Path = ROOT) -> dict[str, str]:
    """Every .cu of the package that defines a kernel."""
    found = {}
    for path in sorted((root / "woof").rglob("*.cu")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if kernel_names(text):
            found[path.relative_to(root).as_posix()] = text
    return found


def composed(root: Path = ROOT) -> list[tuple[str, str, tuple[str, ...]]]:
    """(key, source, options) of the audit's units and the hex pack's."""
    from tools import cuda_rounding_check as audit
    from woof.hex.cuda_backend import aot_build
    named = unlisted()
    units = [(u.key, u.source, tuple(u.options)) for u in audit.source_units(root)[0] + audit.composed_units(root)]
    for row in aot_build.pack_inventory():
        if "#include <cupy/" in row["source"]:
            continue  # CuPy's own generated kernels: the backend has its own
        names = sorted(kernel_names(row["source"]))
        options = tuple(o.replace("-I@SITE@/gpuwm/", f"-I{root}/woof/") for o in row["options"])
        name = row.get("physics_family") or "+".join(names)[:60]
        if "hex:" + name in named:
            continue
        units.append(("hex:" + name, row["source"],
                      tuple(o for o in options if not o.startswith("-I@SITE@/"))))
    return units


def composed_by_a_forecast(root: Path = ROOT) -> list[tuple[str, str, tuple[str, ...]]]:
    """The audit's units in a process of its own that has entered the forecast door (regional_speed.arwen_door_scope).

    THE BREAKAGE THIS PREVENTS (1.2.13): RUC's drainage fix is on in every default forecast and off in a plain process,
    so its text was never translated here, and no default forecast with RUC land started on Metal."""
    code = ("import json, sys; from pathlib import Path; from tools import cuda_rounding_check as audit; "
            "root = Path(sys.argv[1]); units = audit.source_units(root)[0] + audit.composed_units(root); "
            "Path(sys.argv[2]).write_text(json.dumps([[u.key, u.source, list(u.options)] for u in units]))")
    with tempfile.TemporaryDirectory() as folder:
        found = Path(folder) / "units.json"
        subprocess.run([sys.executable, "-c", code, str(root), str(found)], check=True, cwd=root,
                       env={**os.environ, "GPUWM_NUMERICS": "fast", "WOOF_FAST_DEFAULTS": "1",
                            "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])})
        rows = json.loads(found.read_text(encoding="utf-8"))
    return [(key, source, tuple(options)) for key, source, options in rows]


def every_unit(units=None, root: Path = ROOT) -> list[tuple[str, str, tuple[str, ...]]]:
    """The three lists (``units``: :func:`composed`'s), and what a forecast composes otherwise."""
    units = list(composed(root) if units is None else units)
    held = {source for _, source, _ in units}
    units += [(key + "@forecast", source, options) for key, source, options in composed_by_a_forecast(root)
              if source not in held]
    return units + standalone(uncovered(units, root), root)


def uncovered(units, root: Path = ROOT) -> dict[str, str]:
    """The shipped files with a kernel that is in no composed unit."""
    names = set().union(*(kernel_names(source) for _, source, _ in units))
    return {path: text for path, text in shipped_files(root).items() if not kernel_names(text) <= names}


def standalone(files, root: Path = ROOT) -> list[tuple[str, str, tuple[str, ...]]]:
    """The uncovered files that translate from their own text."""
    skip = unlisted()
    return [("file:" + path, text, tuple(f"-I{root / d}" for d in (Path(path).parent.as_posix(), Path(path).parent.parent.as_posix(), *INCLUDE_DIRS)))
            for path, text in files.items() if path not in skip]


def loaded_name(key: str) -> str:
    """The module name the loader is given: it decides which units keep subnormals."""
    name = key.split(":", 1)[-1].removesuffix("@forecast")
    return Path(name).stem if name.endswith(".cu") else name


@lru_cache(maxsize=None)
def _package_headers() -> dict[str, str]:
    """Header file name -> the text of every header of that name in the package."""
    found = {}
    for pattern in ("*.cuh", "*.h", "*.cu"):
        for path in sorted((ROOT / "woof").rglob(pattern)):
            found[path.name] = found.get(path.name, "") + path.read_text(encoding="utf-8", errors="replace")
    return found


def headers(source: str) -> list[str]:
    """The digests of the headers a unit includes, and of the headers those include."""
    seen, todo = {}, _INCLUDE.findall(source)
    while todo:
        name = Path(todo.pop()).name
        if name not in seen:
            text = _package_headers().get(name, "")
            seen[name] = hashlib.sha256(text.encode()).hexdigest()
            todo += _INCLUDE.findall(text)
    return [f"{name}={seen[name]}" for name in sorted(seen)]


def record_digest(unit, root: Path = ROOT) -> str:
    """A unit's digest, its headers included, the same wherever the tree is checked out."""
    key, source, options = unit
    return digest(source, [loaded_name(key), *(option.replace(str(root) + "/", "") for option in options),
                           *headers(source)])


def _start_worker(mode: str) -> None:
    """Runs before woof is imported, which reads these once: the mode asked for, and nothing inherited."""
    for name in list(os.environ):
        if name.startswith(("WOOF_METAL_", "GPUWM_WRF_EXACT", "WOOF_FMAD_OFF", "WOOF_MAC_NATIVE_LIBM", "WOOF_HEX_NUMERICS")) \
                and name != "WOOF_METAL_TRANSLATION_DIR":
            del os.environ[name]
    os.environ["GPUWM_NUMERICS"] = mode


def translate_unit(unit) -> tuple[str, str | None]:
    """What the Metal loader does before Apple's compiler: its workarounds, subnormal rule and binary64."""
    key, source, options = unit
    from woof.backend.metal import loader
    try:
        loader.translate_unit(loaded_name(key), source, options=options)
    except Exception as error:  # every refusal is a finding, whatever its class
        return key, f"{type(error).__name__}: {error}"
    return key, None


def failures(units, workers: int, on_unit=lambda unit, error: None) -> dict[str, str]:
    """The units that do not translate, in fast or in strict numerics, with the first error of each."""
    units, bad = list(units), {}
    for mode in MODES if units else ():
        with ProcessPoolExecutor(max(1, min(workers, len(units))), mp_context=get_context("spawn"),
                                 initializer=_start_worker, initargs=(mode,)) as pool:
            for key, error in pool.map(translate_unit, units):
                if error is not None:
                    bad.setdefault(key, f"{mode}: {error}")
    for unit in units:
        on_unit(unit, bad.get(unit[0]))
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--all", action="store_true", help="translate every unit, not only the unrecorded ones")
    parser.add_argument("--update", action="store_true", help="write the units that translate to the record")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    args = parser.parse_args(argv)
    units = every_unit()
    unique = {record_digest(unit): unit for unit in units}
    passed = set() if args.all or not PASSED.exists() else set(json.loads(PASSED.read_text())["passed"])
    todo = [unit for key, unit in unique.items() if key not in passed]
    print(f"{len(unique)} units, {len(todo)} to translate", flush=True)
    good = set(unique) & passed
    bad = failures(todo, args.workers,
                   lambda unit, error: good.add(record_digest(unit)) if error is None else print(
                       unit[0], error[:600], sep="\n  ", flush=True))
    if args.update:
        PASSED.write_text(json.dumps({"passed": sorted(good)}, indent=0) + "\n", encoding="utf-8")
    print(f"{len(good)} translate, {len(bad)} do not")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
