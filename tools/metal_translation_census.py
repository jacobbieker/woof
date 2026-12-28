"""Census: which CUDA kernel units translate to Metal and compile.

For every unit of ``woof/core/kernels`` (the exact text NVRTC would compile,
``woof.core.kernels.module_source``), translate it with
``woof.backend.translate`` and build it with Metal (``MetalModule``, every
kernel's pipeline).  Each unit lands in one class:

``compiled``        translated and every kernel's pipeline built;
``refused``         the translator refused a construct, by name;
``metal_error``     Metal rejected the translation (first error kept);
``source_error``    the unit does not preprocess/parse on its own (it needs
                    integer defines or companion headers its loader adds);
``translated``      (``--translate-only``) the MSL was produced; nothing was
                    compiled, so no Metal device is needed.

``--translate-only`` stops after translation: it is the half of the census a
machine without a Metal device (a GitHub macOS VM) can run.

``--hex`` takes the hex lane's units instead: every module the hex kernel
pack holds (``woof.hex.cuda_backend.aot_build.pack_inventory``: the
KernelCache declarations and the recorded direct and raw NVRTC compiles, in
strict and fast numerics), less CuPy's own generated kernels, which the
facade implements itself.  A unit is ``hex:<first kernel>:<digest>``; the
inventory is written beside ``--out`` (``.hex-units.json``) for the
isolated workers to read.  ``--gate`` exits
non-zero when any unit is ``refused``, ``metal_error``, ``crash`` or
``timeout``; ``source_error`` is the documented class of units that are only
ever compiled with their loader's defines, and does not fail the gate.

``--tiers`` takes each level-tiered unit at every depth it is compiled at
(:func:`tier_units`), named ``tier:<unit>[<define>=<value>,...]``: a kernel
that builds at its default depth can still crash Metal's compiler at a
deeper one.

Failures are grouped by a normalised message so the most common construct
is fixed first.  ``--retain`` translates with subnormal retention (``f32s``)
as GPUWM_WRF_EXACT=1 would.  Writes JSON (``--out``) and prints a summary.

Results are cached in ``--out`` (JSON lines) under a *toolchain
fingerprint*: the bytes of the translator, the Metal loader and headers,
and every kernel source.  A cached result whose fingerprint differs is
stale and the unit runs again, so the census reports the tree it runs in.
(It once kept results from before goto and writable globals were
translated, and listed goddard and lin as refused after both compiled.)
``source_error`` units are composed with companion headers by their own
loaders (``woof.core.p3_device`` ...); they are counted apart from the
standalone units.  ``timeout`` is no result in ``--timeout`` seconds, not a
failure: rerun those units alone with ``--only``.

Usage::

    pixi run -e mlx python tools/metal_translation_census.py --jobs 8 \
        --out /tmp/metal-census.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


#: The classes ``--gate`` fails on.  ``source_error`` is not one: those units
#: are only ever compiled with the defines their loaders add.
GATE_FAILURES = frozenset({"refused", "metal_error", "crash", "timeout"})


def _loader_unit(name: str):
    """(source, options) of a .cu unit its own loader reads raw, without the
    woof.core.kernels preamble (whose ``typedef float real`` such a unit
    redefines), as that loader composes it for strict numerics.  The texts
    and options mirror the loaders (pinned files, so they are not refactored
    to share them): GFS v17's woof/core/gfs_radiation.py (GfsRadiation,
    precision double, 64 layers), gfs_radiation_fast.py (init_fast_backend),
    gfs_radiation_inputs.py (_module(fast=False)) and woof/gfs_v17_start.py
    (_module("double")); and woof/core/open_pd_fct.py (_kernel: the
    pd_advection unit, preamble included, then open_pd_fct.cu).  None for
    any other unit."""
    k = ROOT / "woof" / "core" / "kernels"
    rrtmgp = ("-std=c++14", "-DMAXLAY=64", "-DNGPT_LW=128", "-DNGPT_SW=112")
    if name == "gfs_rrtmgp":
        return (k / "gfs_rrtmgp.cu").read_text(), rrtmgp + ("-DGFS_FP64", "--fmad=false")
    if name == "gfs_rrtmgp_fast":
        return (k / "gfs_rrtmgp_fast.cu").read_text(), rrtmgp
    if name == "gfs_radiation_inputs":
        return ((k / "glibc_flt64.cuh").read_text() + "\n#define GPUWM_STRICT 1\n"
                + (k / "gfs_radiation_inputs.cu").read_text(),
                ("-std=c++17", "-DREAL=double", "--fmad=false", "--ftz=false", "--prec-div=true",
                 "--prec-sqrt=true"))
    if name == "gfs_v17_start":
        return (k / "gfs_v17_start.cu").read_text(), ("-DGFS_V17_START_REAL=double", "--fmad=false")
    if name == "open_pd_fct":
        # GPUWM_OPEN_PD_FCT's unit (woof/core/open_pd_fct.py _kernel): appended to the pd_advection unit, never
        # alone, at the default fifth-order horizontal flux, with dycore_fast's options.
        from woof.core import open_pd_fct
        from woof.core.dycore_fast import FAST_UNIT_OPTIONS
        return "#define GPUWM_HORDER 5\n" + open_pd_fct.unit_source(), tuple(FAST_UNIT_OPTIONS)
    return None


def units() -> list[str]:
    kernels = ROOT / "woof" / "core" / "kernels"
    return sorted(p.stem for p in kernels.glob("*.cu")) + composed_units()


def composed_units() -> list[str]:
    """``composed:<module>``: a woof.core module that assembles its own
    unit (``module_source()``, compiled with its ``MODULE_OPTIONS`` through
    ``cupy.RawModule``) -- the text production compiles for the .cu files
    that do not stand alone."""
    out = []
    for path in sorted((ROOT / "woof" / "core").glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^def module_source\(", text, re.M) and re.search(r"^MODULE_OPTIONS\b", text, re.M):
            out.append(f"composed:{path.stem}")
    # the MPAS ocean/sea-ice/land-ice lanes compose their units the same way;
    # they are named by their path under woof (composed:hex.mpas_seaice.evp_v842)
    for path in sorted((ROOT / "woof" / "hex").glob("mpas_*/*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^def module_source\(", text, re.M) and re.search(r"^MODULE_OPTIONS\b", text, re.M):
            out.append("composed:" + ".".join(path.relative_to(ROOT / "woof").with_suffix("").parts))
    return out


#: Level macros a kernel declares that :func:`tier_units` leaves out, and why.
UNTIERED_LEVEL_MACROS = {
    "KF_KMAX": "the frames are sized by the run-time nz (woof/core/kf.py)",
    "MYJ_KMAX": "one build serves every admitted depth",
    "DENG_KMAX": "one build serves every admitted depth",
    "CAM_LEVELS": "CAM radiation is refused by name on Metal (woof/core/cam3.py)",
    "RUC_NZS": "soil levels, not atmosphere levels",
}


def tier_units() -> dict[str, tuple]:
    """``{name: (unit, defines)}``: every level-tiered unit at every depth its
    loader compiles, with the integer defines a default (correct-mode) run
    adds.  A unit compiled at exactly ``nz`` is taken at a few depths up to
    its cap, or up to 1024 when it has none."""
    from woof.core import column_workspace, ieva_constants, morrison_aero, ntu, sase_limits
    from woof.core import wdm6_constants as wdm, wsm_family, wsm3_constants as wsm3, wsm6_constants as wsm
    from woof.core.boulac import BOULAC_DOWN_SIGN_DEFINE
    from woof.core.flg_levels import nvx_defines
    from woof.core.kf import CAPPED_DOWNDRAFT_RAIN_FLOOR_DEFINES
    from woof.ingest import vert
    from woof.physics_vertical_contract import LEGACY_LONGWAVE_LAYER_TIERS
    exact = (64, 128, 256, 512, 1024)
    hail = (("WDM_HAIL", 1), ("WDM7_POSITIVE_RAIN_TRANSPORT", 1), ("WDM7_WRF481", 1),
            ("WDM7_CONSERVING_RAIN_FALL", 1))
    surface = {name: ((f"{name.upper()}_PLM_SURFACE", 1),) for name in ("wsm3", "wsm5", "wsm6", "wsm7", "wdm6")}
    mskf = (("GPUWM_MSKF_NO_AEROSOL", 1),) + CAPPED_DOWNDRAFT_RAIN_FLOOR_DEFINES
    rows = [
        ("acoustic", "WPHI_MAX_LEV", (129, 193, 257, 385, 513, 769, 1025), ()),
        ("ieva", "IEVA_KMAX", ieva_constants.IEVA_LEVEL_TIERS, ()),
        ("wsm3", "WSM3_KMAX", wsm3.WSM3_KERNEL_LEVEL_TIERS, surface["wsm3"]),
        ("wsm5", "WSM5_KMAX", wsm.WSM5_KERNEL_LEVEL_TIERS, surface["wsm5"]),
        ("wsm6", "WSM6_KMAX", (256, 1024), surface["wsm6"]),
        ("wsm7", "WSM7_KMAX", wsm_family.row(24).level_tiers, surface["wsm7"]),
        ("wdm5", "WDM5_KMAX", wdm.WDM5_KERNEL_LEVEL_TIERS, ()),
        ("wdm6", "WDM6_KMAX", (256, 1024), surface["wdm6"]),
        ("wdm7", "WDM6_KMAX", wdm.WDM6_KERNEL_LEVEL_TIERS, (("WDM_HAIL", 1),)),
        ("wdm7", "WDM6_KMAX", wdm.WDM6_KERNEL_LEVEL_TIERS, hail),
        ("refl", "REFL_KMAX", exact[:3], ()),
        ("wdm6_refl", "REFL_KMAX", exact[:3], ()),
        ("wdm7_refl", "REFL_KMAX", (256,), ()),
        ("gsfcgce_refl", "REFL_KMAX", exact, ()),
        ("thompson", "THOMPSON_KMAX_GENERIC", (256, 512, 1024), ()),
        ("thompson_aerosol_sed", "THOMPSON_AA_KMAX_GENERIC", (256, 512, 1024), ()),
        ("lin", "LIN_KMAX", (128, 256, 512), ()),
        ("lin_refl", "REFL_KMAX", (64, 256, 512), ()),
        ("morrison_aero", "MA_KMAX", morrison_aero.KMAX_TIERS, (("MA_T0_MILLIKELVIN", 300000),)),
        ("morrison_aero", "MA_KMAX", morrison_aero.KMAX_TIERS,
         (("MA_T0_MILLIKELVIN", 300000), ("MA_POSITIVE_SEDIMENTATION", 1))),
        ("morrison_aero", "MA_KMAX", morrison_aero.KMAX_TIERS,
         (("MA_T0_MILLIKELVIN", 300000), ("MA_VAPOUR_LIMIT", 1))),
        ("morrison_aero_refl", "REFL_KMAX", (64, 256), ()),
        ("ntu", "NTU_KMAX", ntu.KMAX_TIERS, ()),
        ("sbu_ylin", "SBU_KMAX", (64, 128, 256), ()),
        ("boulac", "BOULAC_KMAX", (128, 256), tuple(BOULAC_DOWN_SIGN_DEFINE)),
        ("qnsepbl", "QNSE_KMAX", (128, 256), ()),
        ("sase", "SASE_KMAX", sase_limits.KMAX_TIERS, (("SASE_TPB", sase_limits.THREADS_PER_BLOCK),)),
        ("ysu", "YSU_KMAX", (256, 512, 1024), ()),
        ("ysu_480", "YSU_KMAX", (256, 512, 1024), ()),
        ("eeps", "EEPS_NZ", exact, ()),
        ("mskf", "MSKF_KMAX", (160, 256, 512, 1024), mskf),
        ("gf", "GF_KMAX", (40,) + exact, (("GF_DEEP_EVAP_BOOKING", 1),)),
        ("gsfcsw", "GSFC_KMAX", (128, 256), ()),
        ("gsfcgce4ice_aux", "G4_AUX_KMAX", exact, ()),
        ("goddard", "GDD_MAX_LEVELS", (32, 64, 128, 256), ()),  # 256 in frame: CUDA only
        ("rrtmgp_rte", "RRTMGP_MAX_LAYERS", exact, ()),
        ("rrtmg_lw", "RLW_MAXLAY", LEGACY_LONGWAVE_LAYER_TIERS, ()),
        ("gfs_rrtmgp", "MAXLAY", (64, 128, 256), ()),
        ("chem_vertmx", "CHEM_NZ", (64, 128, 256), ()),
        ("vert_interp", vert._WRF_VI_DEFINE, vert.WRF_VERT_INTERP_LEVEL_TIERS, ()),
        ("tempo_v3.2.5", "TEMPO_NZ_MAX", (64, 128, 256), (("TEMPO_GEN", 325),)),
    ]
    units = [(unit, ((macro, int(depth)),) + tuple(extra)) for unit, macro, depths, extra in rows for depth in depths]
    units += [("flg_column", (("FLG_NV1", nz + 1),) + tuple(nvx_defines(nz))) for nz in (64, 100, 128, 256)]
    units += [(unit, column_workspace.unit_defines(unit, nz)) for unit in column_workspace.UNITS for nz in exact]
    units += [("temf_sfclay", (("TEMF_CALM_EXCHANGE_FLOOR", 1),))]
    units += [("goddard", (("GDD_MAX_LEVELS", nz), (column_workspace.WORKSPACE_DEFINE, 1)))
              for nz in (160, 256)]  # Metal takes the workspace above 128
    for unit, macro in column_workspace.FRAME_UNITS.items():
        for nz in exact[3:]:  # Metal keeps two of them in thread memory
            deep = (((macro, nz),) if unit in column_workspace.METAL_THREAD_MEMORY
                    else column_workspace.unit_defines(unit, nz))
            units.append((unit, deep + (hail if unit == "wdm7" else surface.get(unit, ()))))
    return {f"tier:{unit}[" + ",".join(f"{k}={v}" for k, v in defines) + "]": (unit, defines)
            for unit, defines in units}


def _tier_unit(name: str):
    """(source, options) of a :func:`tier_units` row, as its loader composes it."""
    unit, defines = tier_units()[name]
    from woof.core import kernels
    values = dict(defines)
    if unit in ("morrison_aero", "morrison_aero_refl", "mskf"):
        from woof.core.kernels.no_ftz import module_recipe_no_ftz
        return module_recipe_no_ftz(unit, defines)
    if unit == "ntu":
        from woof.core import ntu
        return ntu.module_source(values["NTU_KMAX"]), ntu.compile_options()
    if unit == "udm":
        from woof.core import udm
        return udm.module_source(values["UDM_COLUMN_KMAX"]), kernels.module_options("udm")
    if unit == "rrtmg_lw":
        from woof.core import rrtmg_lw
        return rrtmg_lw._float_math(rrtmg_lw._at_depth(rrtmg_lw._gpu_source(), values["RLW_MAXLAY"])), ("-std=c++17", "--ftz=false")
    if unit == "gfs_rrtmgp":
        source, options = _loader_unit(unit)
        return source, tuple(f"-DMAXLAY={values['MAXLAY']}" if o.startswith("-DMAXLAY") else o for o in options)
    if unit.startswith("tempo_"):
        from woof.core import tempo_fast, tempo_runtime
        directory = tempo_runtime.kernel_dir(unit.removeprefix("tempo_"))
        return tempo_fast.kernel_source(directory), (
            "-std=c++17", f"-I{Path(directory).resolve()}", *(f"-D{k}={v}" for k, v in defines), "--fmad=false")
    options = (kernels.UNFLUSHED_OPTIONS if unit in ("wsm5", "wsm7") else kernels.module_options(unit))
    return kernels.module_source_int_defines(unit, defines), options


def hex_inventory() -> list[dict]:
    """The hex lane's translation units: source and options, named."""
    import hashlib
    from woof.hex.cuda_backend import aot_build
    rows = {}
    for row in aot_build.pack_inventory(compiler_family=13):
        if row["source"].lstrip().startswith("#include <cupy/"):
            continue        # CuPy's own generated kernels: the facade's
        digest = hashlib.sha256(json.dumps([row["source"], list(row["options"])]).encode()).hexdigest()
        kernel = re.search(r'extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)',
                           row["source"])
        name = f"hex:{kernel.group(1) if kernel else 'unit'}:{digest[:10]}"
        rows[name] = {"unit": name, "source": row["source"], "options": list(row["options"])}
    return [rows[k] for k in sorted(rows)]


def _hex_row(name: str) -> dict:
    rows = json.loads(Path(os.environ["WOOF_CENSUS_HEX_UNITS"]).read_text())
    return next(r for r in rows if r["unit"] == name)


def fingerprint() -> str:
    """sha256 over what decides a unit's class: the translator, the Metal
    loader/launcher and headers, and every kernel source."""
    import hashlib
    h = hashlib.sha256()
    roots = [ROOT / "woof" / "backend" / "translate", ROOT / "woof" / "backend" / "metal",
             ROOT / "woof" / "core" / "kernels", ROOT / "woof" / "numerics.py",
             ROOT / "woof" / "wrf_exact.py", Path(__file__).resolve()]
    roots += sorted((ROOT / "woof" / "hex").glob("mpas_*"))
    files = []
    for root in roots:
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files += [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                      and p.suffix in (".py", ".h", ".cuh", ".cu", ".cpp", ".mm", ".m", ".json", ".txt")]
    for path in sorted(files):
        h.update(str(path.relative_to(ROOT)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _normalise(message: str) -> str:
    m = re.sub(r"program_source:\d+:\d+: ", "", message)
    m = re.sub(r"line \d+", "line N", m)
    m = re.sub(r"'[^']*'", "'X'", m)
    m = re.sub(r"\b\d+\b", "N", m)
    return m.strip()[:160]


def census_one(name: str, retain: bool, translate_only: bool = False) -> dict:
    if not translate_only:
        # translation alone touches no device: a Linux host keeps its backend
        os.environ.setdefault("WOOF_BACKEND", "mlx")
    if retain:
        os.environ["GPUWM_WRF_EXACT"] = "1"
    import woof  # noqa: F401  -- installs the facade
    from woof.backend.metal.loader import CompileError, load_unit, translate_unit
    from woof.backend.translate import TranslationError
    from woof.core import kernels
    t0 = time.perf_counter()
    label = name.replace(":", "_")
    try:
        if name.startswith("hex:"):
            row = _hex_row(name)
            source, options = row["source"], tuple(row["options"])
        elif name.startswith("tier:"):
            source, options = _tier_unit(name)
            # the unit's own name: the translator's per-unit policies read it
            label = name.split(":", 1)[1]
        elif name.startswith("composed:"):
            import importlib
            stem = name.split(":", 1)[1]
            mod = importlib.import_module(f"woof.{stem}" if "." in stem else f"woof.core.{stem}")
            source, options = mod.module_source(), tuple(mod.MODULE_OPTIONS)
        elif (loaded := _loader_unit(name)) is not None:
            source, options = loaded
        else:
            source, options = kernels.module_source(name), kernels.module_options(name)
    except Exception as exc:  # noqa: BLE001
        return {"unit": name, "class": "source_error", "message": f"{type(exc).__name__}: {exc}"[:400]}
    try:
        if translate_only:
            unit = translate_unit(label, source, options=options)
            return {"unit": name, "class": "translated", "kernels": sorted(unit.kernels),
                    "seconds": round(time.perf_counter() - t0, 2)}
        module = load_unit(label, source, options=options)
        module.build_all()
    except TranslationError as exc:
        text = str(exc)
        cls = "source_error" if "does not parse" in text or "preprocessing failed" in text else "refused"
        return {"unit": name, "class": cls, "message": text[:600], "key": _normalise(text.splitlines()[-1] if cls == "refused" else text.splitlines()[1] if len(text.splitlines()) > 1 else text)}
    except CompileError as exc:
        # no "error:" line: the compiler service died (XPC_ERROR_CONNECTION_INTERRUPTED)
        lines = [l for l in str(exc).splitlines() if "error:" in l] or str(exc).splitlines()[1:]
        first = lines[0] if lines else str(exc)
        return {"unit": name, "class": "metal_error", "message": "\n".join(lines[:6])[:800],
                "key": _normalise(first)}
    except Exception as exc:  # noqa: BLE001
        return {"unit": name, "class": "crash", "message": f"{type(exc).__name__}: {exc}"[:600],
                "key": f"{type(exc).__name__}: {_normalise(str(exc))}"}
    return {"unit": name, "class": "compiled", "kernels": sorted(module.unit.kernels),
            "seconds": round(time.perf_counter() - t0, 2)}


def _run_isolated(name: str, retain: bool, timeout: float, translate_only: bool = False) -> dict:
    """One unit in its own interpreter: a unit that hangs the translator or
    the Metal compiler is recorded as ``timeout`` instead of stalling."""
    import subprocess
    cmd = ([sys.executable, str(Path(__file__).resolve()), "--one", name] + (["--retain"] if retain else [])
           + (["--translate-only"] if translate_only else []))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return {"unit": name, "class": "timeout", "key": f"no result in {timeout:.0f} s"}
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    if not lines:
        tail = (proc.stderr or proc.stdout)[-600:]
        return {"unit": name, "class": "crash", "message": tail, "key": _normalise(tail.strip().splitlines()[-1] if tail.strip() else "no output")}
    return json.loads(lines[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--retain", action="store_true", help="translate as GPUWM_WRF_EXACT=1")
    parser.add_argument("--only", nargs="*", help="unit names to check")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per unit")
    parser.add_argument("--out", type=Path, default=Path("/tmp/metal-census.jsonl"),
                        help="JSON lines, appended as units finish; finished units are skipped on rerun")
    parser.add_argument("--fresh", action="store_true", help="ignore results already in --out")
    parser.add_argument("--translate-only", action="store_true",
                        help="translate to MSL and stop: no Metal device is touched")
    parser.add_argument("--hex", action="store_true",
                        help="the hex lane's kernel units (woof.hex's kernel pack inventory)")
    parser.add_argument("--tiers", action="store_true",
                        help="each level-tiered unit at every depth it is compiled at")
    parser.add_argument("--gate", action="store_true",
                        help="exit 1 if any unit is refused, metal_error, crash or timeout")
    args = parser.parse_args(argv)
    if args.one:
        print(json.dumps(census_one(args.one, args.retain, args.translate_only)))
        return 0
    done = {}
    stamp = fingerprint()
    all_units = list(tier_units()) if args.tiers else units()
    if args.hex:
        import hashlib
        rows = hex_inventory()
        listing = args.out.with_suffix(".hex-units.json")
        listing.write_text(json.dumps(rows))
        os.environ["WOOF_CENSUS_HEX_UNITS"] = str(listing.resolve())
        all_units = [r["unit"] for r in rows]
        # a hex unit's class depends on its text and options as well
        stamp = hashlib.sha256((stamp + listing.read_text()).encode()).hexdigest()[:16]
    current = set(all_units)
    stale = set()
    if args.out.exists() and not args.fresh:
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (r.get("retain", False) != args.retain
                        or r.get("translate_only", False) != args.translate_only
                        or r["unit"] not in current):
                    continue
                if r.get("fingerprint") != stamp:
                    stale.add(r["unit"])
                    done.pop(r["unit"], None)
                    continue
                done[r["unit"]] = r
    names = [n for n in (args.only or all_units) if args.only or n not in done]
    print(f"toolchain {stamp}: {len(done)} cached, {len(names)} to run"
          + (f" ({len(stale - set(done))} stale results ignored)" if stale else ""), flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.jobs) as pool, args.out.open("a") as sink:
        futures = {pool.submit(_run_isolated, n, args.retain, args.timeout, args.translate_only): n
                   for n in names}
        for f in as_completed(futures):
            r = f.result()
            r["retain"] = args.retain
            r["translate_only"] = args.translate_only
            r["fingerprint"] = stamp
            done[r["unit"]] = r
            sink.write(json.dumps(r) + "\n")
            sink.flush()
            print(f"{r['unit']:40s} {r['class']}", flush=True)
    results = sorted((r for r in done.values() if not args.only or r["unit"] in args.only),
                     key=lambda r: r["unit"])
    counts = collections.Counter(r["class"] for r in results)
    print(f"\n{len(results)} units: " + ", ".join(f"{k} {v}" for k, v in counts.most_common()))
    standalone = [r for r in results if r["class"] != "source_error"]
    print(f"standalone units: {counts['compiled']} of {len(standalone)} compile"
          + (f" ({counts['timeout']} timed out: rerun with --only)" if counts["timeout"] else "")
          + f"; {counts['source_error']} are composed by their own loaders")
    groups = collections.defaultdict(list)
    for r in results:
        if r["class"] not in ("compiled", "translated"):
            groups[(r["class"], r.get("key", r.get("message", "")[:120]))].append(r["unit"])
    for (cls, key), members in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"{len(members):4d}  {cls:12s} {key}\n        {', '.join(members[:8])}{' ...' if len(members) > 8 else ''}")
    failing = [r["unit"] for r in results if r["class"] in GATE_FAILURES]
    if args.gate and failing:
        print(f"\ngate: {len(failing)} unit(s) in {', '.join(sorted(GATE_FAILURES))}: {', '.join(failing)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
