"""Run a command and write down every answer its processes gave to "does this run take the repairs?".

    python tools/repair_watch.py OUT -- python -m woof go exact.toml ...

Every process the command starts wraps the functions that decide (ASKED below) and the kernel text loader, and writes OUT/<pid>.json at its end. The report counts the answers by call site and names the repair
macros of the kernel texts it composed. Under ``physics.mode = "exact"`` no site may answer yes and no text may hold a
repair, whatever the numerics: the exit code is 1 when one does, or when nothing was asked at all. Under correct mode
the report only lists them (``--list``). docs/dev/option-smoke.md
"""
from __future__ import annotations

import atexit
import collections
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ENV = "WOOF_REPAIR_WATCH"
#: module: {function: whether its answer True means that a repair runs}
ASKED = {
    "woof.physics_repairs": {"repairs_on": True, "exact_words": False}, "woof.correct_mode": {"matched_text": False},
    "woof.core.ruc_tier": {"_land_fix_on": True}, "woof.core.noah_ice_snow": {"applies": True},
    "woof.core.noah_precip_heat": {"applies": True}, "woof.core.noah_rain": {"applies": True},
    "woof.core.pbl_budget": {"_on": True}, "woof.core.mynn_surface": {"zolri_solve_enabled": True},
    "woof.core.mynnsfc_b66187f": {"open_water_alone": True}, "woof.ingest.leaf_water": {"_exact": False},
    "woof.ingest.snow_analysis": {"_exact": False}}


def install() -> None:
    """Wrap the functions as their modules load, in this process."""
    yes, no, macros = collections.Counter(), collections.Counter(), collections.Counter()

    def asked(function, repaired):
        def answer(*args, **kwargs):
            value = function(*args, **kwargs)
            frame = sys._getframe(1)
            site = f"{function.__name__} for {Path(frame.f_code.co_filename).name}:{frame.f_code.co_name}"
            (yes if bool(value) is repaired else no)[site] += 1
            return value
        answer.__wrapped__ = function
        return answer

    def loaded(module):
        if module.__name__ == "woof.core.kernels":
            names = {macro for table in (module._FAST_FIX_DEFINES, module._FAST_FIX_HEADER_DEFINES)
                     for row in table.values() for macro in row}
            compose = module.module_source

            def module_source(name, *args, **kwargs):
                text = compose(name, *args, **kwargs)
                macros.update(f"{name}:{macro}" for macro in names if f"#define {macro} 1\n" in text)
                return text
            module.module_source = module_source
        else:
            for function, repaired in ASKED[module.__name__].items():
                setattr(module, function, asked(getattr(module, function), repaired))

    class Finder:
        def find_spec(self, name, path=None, target=None):
            if name not in ASKED and name != "woof.core.kernels":
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                loaded(module)
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Finder())

    def write():
        if yes or no or macros:
            Path(os.environ[ENV], f"{os.getpid()}.json").write_text(json.dumps(
                {"argv": sys.argv, "yes": yes, "no": no, "macros": macros}))
    atexit.register(write)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    only_list = "--list" in argv[:2]
    if only_list:
        argv.remove("--list")
    if len(argv) < 3 or argv[1] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as hook:
        Path(hook, "sitecustomize.py").write_text(
            f"import importlib.util as u\ns = u.spec_from_file_location('repair_watch', {str(Path(__file__).resolve())!r})\n"
            "m = u.module_from_spec(s); s.loader.exec_module(m); m.install()\n")
        path = os.pathsep.join(filter(None, (hook, os.environ.get("PYTHONPATH"))))
        code = subprocess.run(argv[2:], env={**os.environ, ENV: str(out), "PYTHONPATH": path}).returncode
    found = {key: collections.Counter() for key in ("yes", "no", "macros")}
    for file in out.glob("*.json"):
        for key, value in json.loads(file.read_text()).items():
            if key in found:
                found[key].update(value)
    print(f"command ended with {code}; {sum(found['no'].values())} answers without a repair at {len(found['no'])} "
          f"places, {sum(found['yes'].values())} with one at {len(found['yes'])}, {len(found['macros'])} repair macros")
    for key in ("yes", "macros"):
        for name in sorted(found[key]):
            print(f"  {key}: {name}")
    return 0 if only_list and not code else int(bool(code or found["yes"] or found["macros"] or not found["no"]))


if __name__ == "__main__":
    raise SystemExit(main())
