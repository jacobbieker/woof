"""Write woof/ad/kernels/reach/REACH.json from a generator sweep and its card checks.

    python tools/ad/reach_table.py --sweep SWEEP.json --checks RESULTS.json [--checks ...]
                                   [--before OLD_SWEEP.json] [--label TEXT] [--merge]

SWEEP.json is the per-unit record of one generator over woof's released kernel
modules (generated, refused with its first construct and line, or the first NVRTC
error); RESULTS.json are the per-kernel check receipts (G2 float64/float32, the
same-source double Taylor test, G4) on synthetic or captured inputs.  Only woof's
own core modules (woof/core/kernels/<module>.cu) enter the table: the other
engines' kernels belong to their own packages.

A kernel is offered when every check run on it passed (a kernel whose synthetic
inputs reached no active path is offered when its captured inputs passed), and
refused otherwise, with the reason.  "modules" lists, per module, the offered
kernels tools/ad/regen.py generates into woof/ad/kernels/reach/; "selftest" names
one offered kernel per physics family for ``woof adjoint-test --kernels --reach``,
newly reached ones first.  A developer tool: nothing here runs on a user's machine.

Check records are of two kinds.  The older kind (no "arch") is kept as checks.<inputs>.  A record that
names its "arch" (tools/ad/reach_sweep.py writes them) is kept as checks.<inputs>_<arch>, for example
checks.synthetic_sm_86, and an offered kernel's "proven_on" lists the architectures whose records all
passed.  A record with "static": true (NVRTC compile only, nothing executed) is kept as
checks.static_<arch> and proves nothing.

--merge keeps the rows of every module the sweep does not name from the table already written (the
original sweep is not in the repo) and replaces only the named modules' rows, so re-checking one
module on one card does not rewrite the others.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "woof" / "ad" / "kernels" / "reach" / "REACH.json"

FAMILIES = [
    ("microphysics", r"wsm|wdm|thompson|morrison|kessler|nssl|p3|tempo|fer_|_fer|gsfc|milbrandt|ntu|ishmael|sbu|"
                     r"etamp|udm|sase|ieva|(^|_)lin(_|$)|microph|hail|mp_|_mp|refl|rcon|ferrier|zhao"),
    ("pbl/turbulence", r"ysu|mynn|myj|acm2|boulac|qnse|gbm|shinhong|edmf|satmedmf|temf|pbl|keps|mrf|tke|smag|diff|"
                       r"mixing|les|deng"),
    ("surface layer", r"sfclay|sf_gfs|sfc|surface_layer|mo_|flux"),
    ("land/lake/urban", r"noah|ruc|clm|lake|pxlsm|ssib|urban|bep|soil|lsm|tmn|snow|hydro|owp|sfire|fire"),
    ("convection", r"kf|mskf|bmj|gf_|gf\.|^gf|gfl|sas|tiedtke|cu_|cumulus|grell|camzm|zm_|tdk|conv|shallow"),
    ("radiation", r"rrtm|cam3|goddard|gfdl|dudhia|swrad|lwrad|mcica|flg|aer_opt|solar|radiat|aerosol|co2|ozone|"
                  r"cloud_frac|rte|planck|gas"),
    ("gravity-wave drag", r"gwd|gwdo|terrain_drag|orog"),
    ("ocean/waves/ice", r"ocean|wave|surge|seaice|pwp|tc_|spray|mixed_layer"),
    ("diagnostics/output", r"afwa|diag|output|dbz|product|uh_|storm|record|validation|history|digest|tracking|"
                           r"interp|post|sound|vis|capture|manifest"),
    ("dynamics/transport", r"acoust|advect|coriolis|dyn|solve|horizontal|damp|semilag|spectral|pressure|rk|_w\b|w_|"
                           r"bdy|nudg|diverg|transport|tracer|halo|partition|chem|vert|moving|balance|pool|region|"
                           r"step|stochastic|spp|init|start|iau|fdda|relax|nest|terrain|smooth|pack|borrow|column|mass"),
]


_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^\s/\\()\"']+){2,}[/\\]([^\s/\\()\"']+)")


def clean(text: str) -> str:
    """A reason as it is kept: absolute paths of the machine that ran the check cut to the file name."""
    return _PATH.sub(lambda m: m.group(1), text or "")


def swept_known(base: dict, sweep: list) -> bool:
    have = {e["module"] for e in base["kernels"]}
    return all(r["unit"].split("/")[-1][:-3] in have for r in sweep)


def perarch(c: dict) -> dict:
    """A per-architecture check record as kept: the run's own fields, not the bookkeeping that routes it."""
    return {k: v for k, v in c.items() if k not in ("unit", "kernel", "inputs", "arch", "static")}


def family(module: str) -> str:
    for name, rx in FAMILIES:
        if re.search(rx, module.lower()):
            return name
    return "other"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--checks", type=Path, action="append", default=[])
    ap.add_argument("--before", type=Path, help="the earlier generator's sweep (marks newly reached kernels)")
    ap.add_argument("--label", default="", help="where the checks ran (card, CuPy, NVRTC)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--merge", action="store_true", help="keep the rows of modules the sweep does not name")
    args = ap.parse_args(argv)

    sweep = [r for r in json.loads(args.sweep.read_text()) if r["unit"].startswith("woof/core/kernels/")]
    before = {}
    if args.before:
        for r in json.loads(args.before.read_text()):
            if r["unit"].startswith("woof/core/kernels/"):
                before[r["unit"]] = r["outcome"]
    checks = {}
    for path in args.checks:
        for c in json.loads(path.read_text()):
            checks.setdefault((c["unit"], c["kernel"]), []).append(c)

    if args.merge and not args.out.exists():
        raise SystemExit(f"reach_table: --merge needs the table to merge into, and {args.out} does not exist")
    base = json.loads(args.out.read_text(encoding="utf-8")) if args.merge else None
    if base is not None and not swept_known(base, sweep):
        print("reach_table: the swept modules are new to the table (their rows are added)")
    swept = {r["unit"].split("/")[-1][:-3] for r in sweep}
    kernels, modules = [], []
    for r in sorted(sweep, key=lambda r: r["unit"]):
        module = r["unit"].split("/")[-1][:-3]
        compile_fails = r.get("compile_fails") or {}   # kernels that did not compile, in a module that did
        names = list(r.get("generated") or sorted(set(r.get("kernels") or []))) + [k for k in compile_fails
                                                                                  if k not in (r.get("generated") or ())]
        newly = before.get(r["unit"]) != "compiles"
        offered_here = []
        for k in names:
            e = {"module": module, "kernel": k, "family": family(module)}
            if k in compile_fails:
                label, _, why = compile_fails[k].partition(": ")
                e["status"] = "refused"
                e["reason"] = (f"the generator refuses the kernel: {why}" if label == "generator"
                               else f"the generated {label} file does not compile (NVRTC): {why}")
            elif r["outcome"] == "refused":
                e["status"], e["reason"] = "refused", "the generator refuses the module: " + (r.get("refusals") or ["?"])[0]
            elif r["outcome"] in ("tl-compile-fails", "ad-compile-fails"):
                mode = "tangent-linear" if r["outcome"].startswith("tl") else "adjoint"
                e["status"], e["reason"] = "refused", f"the generated {mode} file does not compile (NVRTC): {r.get('error', '')}"
            elif r["outcome"] != "compiles":
                e["status"], e["reason"] = "refused", f"{r['outcome']}: {r.get('error', '')}"
            else:
                allruns = checks.get((r["unit"], k), [])
                static = [c for c in allruns if c.get("static")]
                runs = [c for c in allruns if not c.get("static")]
                verdicts = {c.get("inputs", "synthetic") + (f"_{c['arch']}" if c.get("arch") else ""): c
                            for c in runs}
                passed = [c for c in runs if c["verdict"] == "CORRECT"]
                failing = [c for c in runs if c["verdict"] not in ("CORRECT", "NOT EXERCISED")]
                if passed and not failing:
                    e["status"], e["reason"] = "offered", ""
                    e["newly_reached"] = newly
                    offered_here.append(k)
                elif not runs:
                    e["status"], e["reason"] = "refused", "not checked"
                elif failing:
                    c = failing[0]
                    e["status"] = "refused"
                    e["reason"] = f"{c['verdict']} on {c.get('inputs', 'synthetic')} inputs: {c.get('reason', '')}"
                else:
                    e["status"] = "refused"
                    e["reason"] = ("NOT EXERCISED: the inputs checked reach no active path in this kernel "
                                   "(derivative exactly zero), so there is no evidence either way")
                e["checks"] = {
                    inp: perarch(c) if c.get("arch") else {"verdict": c["verdict"],
                          "G2_float64": (c.get("G2_float64") or {}).get("relative"),
                          "G2_float32": (c.get("G2_float32") or {}).get("relative"),
                          "G3": (c.get("G3") or {}).get("outcome"),
                          "G4": (c.get("G4") or {}).get("holds"),
                          "tie_float32_float64": c.get("tie_float32_float64"),
                          "grid": c.get("grid"), "block": c.get("block"),
                          "tape_peak_nodes": c.get("tape_peak_nodes")}
                    for inp, c in verdicts.items()}
                for c in static:
                    e["checks"][f"static_{c['arch']}"] = perarch(c)
                if e["status"] == "offered":
                    e["proven_on"] = sorted({c["arch"] for c in runs if c.get("arch") and c["verdict"] == "CORRECT"})
            e["reason"] = clean(e.get("reason", ""))
            kernels.append(e)
        if offered_here:
            modules.append({"module": module, "kernels": offered_here})

    selftest, seen = [], set()
    # newly reached first; then the most substantial (the longest tape) that a self-test runs quickly
    def record(e):
        c = e["checks"]
        return c.get("synthetic") or next((v for k, v in sorted(c.items()) if k.startswith("synthetic_")), {})

    def peak(e):
        return record(e).get("tape_peak_nodes") or 0
    pool = sorted((e for e in kernels if e["status"] == "offered" and 0 < peak(e) <= 4096
                   and "probe" not in e["kernel"]),
                  key=lambda e: (not e.get("newly_reached"), -peak(e), e["module"], e["kernel"]))
    for e in pool:
        if e["family"] not in seen and record(e):
            seen.add(e["family"])
            selftest.append({"family": e["family"], "module": e["module"], "kernel": e["kernel"]})
    if base is not None:
        kernels = sorted([e for e in base["kernels"] if e["module"] not in swept] + kernels,
                         key=lambda e: e["module"])
        modules = sorted([m for m in base["modules"] if m["module"] not in swept] + modules,
                         key=lambda m: m["module"])
        offered_now = {(e["module"], e["kernel"]) for e in kernels if e["status"] == "offered"}
        kept = [t for t in base["selftest"] if (t["module"], t["kernel"]) in offered_now]
        covered = {t["family"] for t in kept}
        selftest = kept + [t for t in selftest if t["family"] not in covered]   # a family left without one gets a pick
    counts = {}
    for e in kernels:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    table = {
        "what": ("woof's own kernels through woof.ad's generator, kernel by kernel: offered (derivative "
                 "kernels in this folder, every check passed) or refused (with the reason). Experimental, "
                 "opt-in: woof.ad.reach; docs/ad.md, Reach. Made by tools/ad/reach_table.py."),
        "checks": ("per kernel, in its own process: dot test float64 (<= 1e-12) and float32; same-source "
                   "double-precision Taylor test (woof.ad.gates, 15 sizes); two adjoint runs the same bytes; "
                   "zero in, zero out"),
        "checked_on": args.label,
        "counts": counts,
        "modules": modules,
        "selftest": sorted(selftest, key=lambda s: s["family"]),
        "kernels": kernels,
    }
    if base is not None:
        for key in ("what", "checks", "checked_on"):
            table[key] = base[key]
        if args.label:
            table["checked_on"] = base["checked_on"] + " " + args.label
        table.update({k: v for k, v in base.items() if k not in table})   # notes the writer does not own
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"reach_table: {counts}; {len(modules)} modules; selftest {len(selftest)} families -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
