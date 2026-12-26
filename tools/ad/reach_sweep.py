"""Sweep and check named kernel modules for tools/ad/reach_table.py.

    python tools/ad/reach_sweep.py --module rrtmgp_cloud [--module ...] --out-dir DIR
                                   [--generator PATH] [--seeds 7 13] [--static-arch sm_100 sm_120]

Writes DIR/sweep.json (one record per module: generated, refused with the construct and line, or
the first NVRTC error) and DIR/checks.json (one per-architecture record per generated kernel, from
the card this runs on: woof.ad.reach.check at every seed, the worst numbers kept).  Then:

    python tools/ad/reach_table.py --merge --sweep DIR/sweep.json --checks DIR/checks.json
    python tools/ad/regen.py

``--static-arch`` also compiles the generated tangent-linear and adjoint files with NVRTC for those
architectures without running them (records "static": true: they prove nothing and are kept as
checks.static_<arch>).  A developer tool: nothing here runs on a user's machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "ad"))


def generate(generator: Path, module: str, out: Path, kernels=None) -> tuple[list[str], list[str]]:
    """(generated kernel names, refusals) of cuda-ad-gen over the module's compiled text: all its
    kernels, or the named ones."""
    import regen
    text = regen.forward_text(module)
    src = out / f"{module}.cu"
    src.write_bytes(text.encode("utf-8"))
    cmd = [str(generator), "--input", str(src), "--out-dir", str(out), "--stem", module,
           "--source-label", f"gpuwm/core/kernels/{module}.cu",
           "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(),
           "--notice", regen.REACH_NOTICE, "--strip-comments"]
    for k in kernels or ():
        cmd += ["--kernel", k]
    if not kernels:
        cmd.append("--all")
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        lines = [x for x in (done.stderr + done.stdout).splitlines() if x.strip()]
        return [], lines or ["the generator failed"]
    meta = json.loads((out / f"{module}_ad_meta.json").read_text(encoding="utf-8"))
    return [k["name"] for k in meta["kernels"]], []


def compile_error(gen: Path, module: str, kernel: str) -> str | None:
    """The first NVRTC error of the generated tangent-linear or adjoint file (float32), or None."""
    from woof.ad.kernels import DerivativeKernels, forward_options
    for precision in ("float32", "float64"):   # the table offers both: the engine's and the same-source double
        dk = DerivativeKernels(module, options=forward_options(module), precision=precision, generated_dir=gen)
        for mode, label in (("tl", "tangent-linear"), ("ad", "adjoint")):
            try:
                dk._function(mode, kernel)
            except Exception as exc:  # noqa: BLE001
                return f"{label}: {first_error(exc)}" + ("" if precision == "float32" else " (float64)")
    return None


def first_error(exc) -> str:
    """The first compiler line that is an error (NVRTC logs warnings first), else the first line."""
    lines = [x.strip() for x in str(exc).splitlines() if x.strip()]
    line = next((x for x in lines if "error" in x.lower() and "warning" not in x.lower()), (lines or [""])[0])
    return re.sub(r"^\S*\.cu\((\d+)\): ", r"@L\1: ", line)[:300]   # NVRTC's temporary file name is no information


def verdict_of(rec: dict, ins, outs) -> str:
    if not ins or not outs:
        return "NOT TESTED"
    if not rec["G2"]["float64"]["both_nonzero"]:
        return "NOT EXERCISED"
    return "CORRECT" if rec["passed"] else "INCORRECT"


def check_kernel(module: str, kernel: str, gen: Path, seeds, arch: str, card: str, nvrtc: str) -> dict:
    from woof.ad import reach
    from woof.ad.kernels import DerivativeKernels, forward_options
    dk = DerivativeKernels(module, options=forward_options(module), precision="float64", generated_dir=gen)
    ins, outs = dk.active_inputs(kernel), dk.active_outputs(kernel)
    out = {"unit": f"woof/core/kernels/{module}.cu", "kernel": kernel, "inputs": "synthetic", "arch": arch,
           "seeds": list(seeds), "card": card, "nvrtc": nvrtc}
    if not ins or not outs:
        out["verdict"] = "NOT TESTED"
        out["reason"] = "nothing to differentiate: no active input or no active output in the generated signature"
        return out
    recs = [reach.check(module, kernel, seed=s, generated_dir=gen) for s in seeds]
    verdicts = [verdict_of(r, ins, outs) for r in recs]
    rank = {"CORRECT": 0, "NOT EXERCISED": 1, "NOT TESTED": 2, "INCORRECT": 3}   # the worst seed's verdict stands
    out["verdict"] = max(verdicts, key=lambda v: rank.get(v, 3))
    out["G1_words"] = max(r["G1"]["words_differing"] for r in recs)
    out["G1_max_relative"] = max(r["G1"]["max_relative"] for r in recs)
    out["G2_float64"] = max(r["G2"]["float64"]["relative"] for r in recs)
    out["G2_float32"] = None if recs[0]["G2"]["float32"] is None else max(r["G2"]["float32"]["relative"] for r in recs)
    outcomes = {r["G3"]["outcome"] for r in recs}
    out["G3"] = outcomes.pop() if len(outcomes) == 1 else "/".join(sorted(outcomes))
    out["G4"] = all(r["G4"]["holds"] for r in recs)
    out["grid"], out["block"] = recs[0]["grid"], recs[0]["block"]
    out["tape_peak_nodes"] = max(r["tape_peak_nodes"] for r in recs)
    if out["verdict"] != "CORRECT":
        bad = recs[verdicts.index(out["verdict"])]
        out["reason"] = json.dumps({k: bad[k] for k in ("G1", "G2", "G3", "G4")}, default=str)[:400]
    return out


def static_compile(module: str, gen: Path, arch: str, kernels) -> list[dict]:
    """NVRTC-compile the generated files for ``arch`` (an sm_NN the card here need not be): nothing runs."""
    import cupy as cp
    from cupy.cuda import compiler
    from woof.ad.kernels import HEADER_DIR, forward_options
    nvrtc = ".".join(map(str, cp.cuda.nvrtc.getVersion()))
    cc = int(arch.split("_")[1])
    result = {}
    for mode, real in (("tl", "float"), ("ad", "float"), ("tl", "double"), ("ad", "double")):
        code = (gen / f"{module}_{mode}.cu").read_text(encoding="utf-8")
        opts = tuple(forward_options(module)) + (f"-I{HEADER_DIR}", f"-DAD_REAL={real}")
        try:
            compiler.compile_using_nvrtc(code, options=opts, arch=cc, filename=f"{module}_{mode}.cu")
            result.setdefault(f"{mode} {real}", None)
        except Exception as exc:  # noqa: BLE001
            result[f"{mode} {real}"] = first_error(exc) or "compile failed"
    ok = all(v is None for v in result.values())
    unit = f"woof/core/kernels/{module}.cu"
    rec = {"verdict": "COMPILES" if ok else "COMPILE FAILS", "nvrtc": nvrtc}
    if not ok:
        rec["reason"] = "; ".join(f"{m}: {v}" for m, v in result.items() if v)
    return [{"unit": unit, "kernel": k, "inputs": "static", "arch": arch, "static": True, **rec} for k in kernels]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--module", action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--generator", type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13])
    ap.add_argument("--static-arch", nargs="*", default=[])
    ap.add_argument("--kernel", action="append", default=[],
                    help="check only these kernels of the named modules (the module is still generated whole); a "
                         "kernel that faults on the card leaves it unusable, so keep such a kernel out of the list")
    ap.add_argument("--keep", type=Path, help="keep the generated files of each module under this folder")
    args = ap.parse_args(argv)
    import cupy as cp
    from woof.ad.kernels import card_arch
    arch = card_arch()
    card = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    nvrtc = ".".join(map(str, cp.cuda.nvrtc.getVersion()))
    import regen
    sweep, checks = [], []
    with tempfile.TemporaryDirectory(prefix="woof-reach-sweep-") as tmp:
        generator = args.generator or regen.build_generator(Path(tmp) / "target")
        for module in args.module:
            gen = Path(tmp) / module
            gen.mkdir()
            unit = f"woof/core/kernels/{module}.cu"
            names, refusals = generate(generator, module, gen)
            if refusals:
                sweep.append({"unit": unit, "outcome": "refused", "refusals": refusals[:3]})
                print(f"{module}: refused: {refusals[0]}")
                continue
            rec = {"unit": unit, "generated": list(names), "outcome": "compiles"}
            if compile_error(gen, module, names[0]):
                # the file does not compile as a whole: find the kernels that do compile alone, then
                # generate those together (the module the table offers)
                fails, good = {}, []
                for k in list(names):
                    one = Path(tmp) / f"{module}-{k}"
                    one.mkdir()
                    _, why = generate(generator, module, one, [k])
                    err = f"generator: {why[0]}" if why else compile_error(one, module, k)
                    (fails.__setitem__(k, err) if err else good.append(k))
                if good:
                    for f in gen.iterdir():
                        f.unlink()
                    _, why = generate(generator, module, gen, good)
                    err = f"generator: {why[0]}" if why else compile_error(gen, module, good[0])
                    if err:
                        fails.update({k: err for k in good})
                        good = []
                rec["generated"], rec["compile_fails"] = good, fails
                if not good:
                    rec["outcome"] = "tl-compile-fails" if next(iter(fails.values())).startswith("tangent") else "ad-compile-fails"
                    rec["error"] = next(iter(fails.values())).split(": ", 1)[1]
            if args.keep and rec["generated"]:
                (args.keep / module).mkdir(parents=True, exist_ok=True)
                for f in gen.iterdir():
                    (args.keep / module / f.name).write_bytes(f.read_bytes())
            sweep.append(rec)
            print(f"{module}: {rec['outcome']} ({len(rec['generated'])} kernels, {len(rec.get('compile_fails', {}))} refused to compile)")
            if rec["outcome"] != "compiles":
                continue
            names = rec["generated"]
            for k in [n for n in names if not args.kernel or n in args.kernel]:
                try:
                    c = check_kernel(module, k, gen, args.seeds, arch, card, nvrtc)
                except Exception as exc:  # noqa: BLE001
                    c = {"unit": unit, "kernel": k, "inputs": "synthetic", "arch": arch, "seeds": args.seeds,
                         "card": card, "nvrtc": nvrtc, "verdict": "ERROR",
                         "reason": f"{type(exc).__name__}: {first_error(exc)}"}
                checks.append(c)
                print(f"  {k}: {c['verdict']} {c.get('reason', '')[:120]}")
            for sm in args.static_arch:
                checks += static_compile(module, gen, sm, [n for n in names if not args.kernel or n in args.kernel])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "sweep.json").write_text(json.dumps(sweep, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "checks.json").write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
