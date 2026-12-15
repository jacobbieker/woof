"""``woof fire-whatif``: one fire case, a baseline and N suppression scenarios, run and compared.

A scenario file names the case (a woof config with SFIRE on, ``ifire = 2``), the route that runs it
(``fire-ideal`` or ``go``) and the scenarios. Each scenario is a suppression plan (docs/fire-suppression.md),
given as a file or inline. The driver writes one config per scenario with ``fire_suppression`` set, runs the
baseline (no plan) and every scenario as independent runs of the same route, and compares their fire
histories against the baseline:

* burnt area over time;
* the area each scenario saved or added;
* arrival-time delays;
* heat release;
* fire smoke;
* control-line nodes held and breached.

The comparison goes to ``whatif.json`` (per-frame series and final metrics) and ``whatif.nc`` (final burnt
masks, arrival times and line masks per scenario).

An optional ``[budget]`` caps what any scenario may use: resource units by type and retardant/water
gallons. A scenario over budget is refused before anything runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tomllib
from pathlib import Path

SCHEMA = "woof-fire-whatif-v1"
ROUTES = ("fire-ideal", "go")
PLAN_KEYS = ("line", "treatment", "drop", "resource")
BASELINE = "baseline"


# ------------------------------------------------------------------------------------------- scenario file

def _refuse(message):
    raise ValueError(f"fire-whatif: {message}")


def load_scenarios(path):
    """The validated scenario document, with paths resolved beside it."""
    path = Path(path).resolve()
    with path.open("rb") as handle:
        doc = tomllib.load(handle)
    unknown = set(doc) - {"schema", "config", "route", "sounding", "input_directory", "coordinates", "budget",
                          "scenario", "extra_args"}
    if unknown:
        _refuse(f"unknown keys {sorted(unknown)}")
    if doc.get("schema", SCHEMA) != SCHEMA:
        _refuse(f"schema must be {SCHEMA!r}")
    route = doc.get("route", "fire-ideal")
    if route not in ROUTES:
        _refuse(f"route must be one of {ROUTES}")
    if "config" not in doc:
        _refuse("config (the case's woof TOML) is required")
    here = path.parent
    config = (here / doc["config"]).resolve()
    scenarios = doc.get("scenario", [])
    if not scenarios:
        _refuse("at least one [[scenario]] is required")
    names = set()
    for k, row in enumerate(scenarios):
        name = row.get("name")
        if not isinstance(name, str) or not name or any(c in name for c in "/\\") or name.startswith("."):
            _refuse(f"[[scenario]] {k + 1}: name must be a plain, non-empty file name")
        if name == BASELINE or name in names:
            _refuse(f"[[scenario]] {k + 1}: name {name!r} is taken (the baseline is always {BASELINE!r})")
        names.add(name)
        extra = set(row) - {"name", "plan", "coordinates", *PLAN_KEYS}
        if extra:
            _refuse(f"[[scenario]] {name}: unknown keys {sorted(extra)}")
        inline = any(key in row for key in PLAN_KEYS)
        if ("plan" in row) == inline:
            _refuse(f"[[scenario]] {name}: give either plan = \"file.toml\" or inline line/treatment/drop/resource")
    from woof.core.sfire_suppression import AGENTS, RESOURCE_TYPES
    budget = doc.get("budget", {})
    if not isinstance(budget, dict):
        _refuse("[budget] must be a table")
    known = {*RESOURCE_TYPES, *(f"{agent}_gallons" for agent in AGENTS)}
    wrong = sorted(set(budget) - known)
    if wrong:
        _refuse(f"[budget]: unknown keys {wrong}; budget keys are resource types {sorted(RESOURCE_TYPES)} "
                f"or <agent>_gallons for {list(AGENTS)}")
    for key, amount in budget.items():
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not amount >= 0:
            _refuse(f"[budget] {key} must be a number of at least 0")
    resolved = dict(doc, config=config, route=route, scenario=scenarios, directory=here)
    for key in ("sounding", "input_directory"):
        if key in doc:
            resolved[key] = (here / doc[key]).resolve()
    return resolved


def scenario_plan(doc, row):
    """The scenario's suppression plan document (parsed TOML) and, for a file, its path."""
    if "plan" in row:
        plan_path = (doc["directory"] / row["plan"]).resolve()
        with plan_path.open("rb") as handle:
            return tomllib.load(handle), plan_path
    plan = {"schema": "woof-fire-suppression-v1",
            "coordinates": row.get("coordinates", doc.get("coordinates", "xy"))}
    plan.update({key: row[key] for key in PLAN_KEYS if key in row})
    return plan, None


def budget_use(plan) -> dict:
    """What a plan spends: resource units by type, and drop gallons by agent (gallons drops only)."""
    use = {}
    for res in plan.resources:
        use[res.type] = use.get(res.type, 0) + res.count
    for drop in plan.drops:
        key = f"{drop.agent}_gallons"
        if drop.gallons:
            gallons = drop.gallons
        elif plan.coordinates == "xy":
            gallons = drop.coverage_gpc * drop.footprint_m2() / 9.290304
        else:
            gallons = math.nan          # a lon/lat footprint has no area here; budget it in gallons
        use[key] = use.get(key, 0.0) + gallons
    return use


def check_budget(budget, use, name):
    for key, amount in use.items():
        if key in budget and math.isnan(amount):
            _refuse(f"scenario {name!r}: give its lon/lat drops in gallons to budget {key}")
        if key in budget and amount > budget[key] + 1e-9:
            _refuse(f"scenario {name!r} uses {amount:g} {key}, over the budget's {budget[key]:g}")


# ------------------------------------------------------------------------------------------- config writing

def _fire_tables(doc):
    """The tables of a config document that configure the fire (``[fire]``, or any table setting ifire)."""
    found = []

    def walk(table, name):
        if name == "fire" or "ifire" in table or "fire_static" in table:
            found.append(table)
        for key, value in table.items():
            if isinstance(value, dict):
                walk(value, key)
            elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
                for element in value:
                    walk(element, key)
    walk(doc, "")
    return found


def scenario_config(config_path, plan_path):
    """The case's config with relative input files anchored and ``fire_suppression`` set (or removed)."""
    from woof.config import CONFIG_RELATIVE_FILE_KEYS, _anchor_config_file_paths
    with Path(config_path).open("rb") as handle:
        doc = tomllib.load(handle)

    def anchor(table):
        _anchor_config_file_paths(table, config_path, keys=CONFIG_RELATIVE_FILE_KEYS)
        for value in table.values():
            if isinstance(value, dict):
                anchor(value)
            elif isinstance(value, list):
                for element in value:
                    if isinstance(element, dict):
                        anchor(element)
    anchor(doc)
    tables = _fire_tables(doc)
    if not tables:
        _refuse(f"{config_path} has no fire table ([fire], or a table setting ifire/fire_static)")
    for table in tables:
        table.pop("fire_suppression", None)
    if plan_path is not None:
        tables[0]["fire_suppression"] = str(plan_path)
    from woof.toml_document import emit_experiment_toml
    return emit_experiment_toml(doc)


# ------------------------------------------------------------------------------------------- running

def _command(doc, config, outdir):
    if doc["route"] == "fire-ideal":
        directory = doc.get("input_directory", doc["config"].parent)
        sounding = doc.get("sounding", directory / "input_sounding")
        return [sys.executable, "-m", "woof", "fire-ideal", str(config), "--sounding", str(sounding),
                "--input-directory", str(directory), "--outdir", str(outdir / "out"),
                *doc.get("extra_args", [])]
    # --products none comes first; a --products in extra_args overrides it (the last one wins).
    return [sys.executable, "-m", "woof", "go", str(config), "--products", "none", *doc.get("extra_args", [])]


def prepare(doc, outdir):
    """Write every scenario's plan and config; refuse bad plans and over-budget scenarios before any run."""
    from woof.core.sfire_suppression import parse_plan
    from woof.toml_document import emit_experiment_toml
    runs = [(BASELINE, None, {})]
    for row in doc["scenario"]:
        plan_doc, plan_path = scenario_plan(doc, row)
        plan = parse_plan(plan_doc)
        if plan.empty:
            _refuse(f"scenario {row['name']!r} has an empty plan; the baseline already runs without one")
        use = budget_use(plan)
        check_budget(doc.get("budget", {}), use, row["name"])
        use = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in use.items()}
        directory = outdir / row["name"]
        directory.mkdir(parents=True, exist_ok=True)
        if plan_path is None:
            plan_path = directory / "plan.toml"
            plan_path.write_text(emit_experiment_toml(plan_doc))
        runs.append((row["name"], plan_path, use))
    written = []
    for name, plan_path, use in runs:
        directory = outdir / name
        directory.mkdir(parents=True, exist_ok=True)
        config = directory / "config.toml"
        config.write_text(scenario_config(doc["config"], plan_path))
        written.append(dict(name=name, plan=None if plan_path is None else str(plan_path), config=str(config),
                            directory=str(directory), budget_use=use))
    return written


def inputs_sha256(doc, run):
    """Digest of what a run depends on here: its config, its plan and its command."""
    import hashlib
    digest = hashlib.sha256()
    digest.update(Path(run["config"]).read_bytes())
    if run.get("plan"):
        digest.update(Path(run["plan"]).read_bytes())
    digest.update(json.dumps(_command(doc, Path(run["config"]), Path(run["directory"]))).encode())
    return digest.hexdigest()


def finished(doc, run):
    """The done-marker of a finished run with these same inputs, or None (no run, or inputs changed since)."""
    done = Path(run["directory"]) / "whatif-run.json"
    if not done.exists():
        return None
    record = json.loads(done.read_text())
    return record if record.get("inputs_sha256") == inputs_sha256(doc, run) else None


def run_all(doc, runs, *, rerun=False):
    for run in runs:
        directory = Path(run["directory"])
        done = directory / "whatif-run.json"
        record = None if rerun else finished(doc, run)
        if record is not None:
            run.update(record)
            continue
        done.unlink(missing_ok=True)
        command = _command(doc, Path(run["config"]), directory)
        with (directory / "run.log").open("w") as log:
            rc = subprocess.call(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        record = dict(command=command, returncode=rc, inputs_sha256=inputs_sha256(doc, run))
        if rc == 0:
            done.write_text(json.dumps(record))
        run.update(record)
        print(f"fire-whatif: {run['name']}: {'done' if rc == 0 else f'FAILED (rc {rc}), see run.log'}",
              flush=True)


# ------------------------------------------------------------------------------------------- comparison

def history_files(directory):
    """The newest run's wrfout files under a scenario directory, in time order."""
    files = [p for p in Path(directory).rglob("wrfout_d01_*") if p.is_file() and p.suffix != ".json"]
    if not files:
        return []
    newest = max({p.parent for p in files}, key=lambda d: d.stat().st_mtime)
    return sorted(p for p in files if p.parent == newest)


def _frame(path):
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(path) as ds:
        def get(name):
            return np.asarray(ds[name][0], dtype=np.float64) if name in ds.variables else None
        area = get("FIRE_AREA")
        nx = len(ds.dimensions["west_east"])
        ny = len(ds.dimensions["south_north"])
        cell = (float(ds.DX) * nx / area.shape[1]) * (float(ds.DY) * ny / area.shape[0])
        times = "".join(c.decode() if isinstance(c, bytes) else str(c)
                        for c in np.asarray(ds["Times"][0]).tolist()) if "Times" in ds.variables else path.name
        out = dict(time=times.strip(), cell_m2=cell, fire_area=area, tign=get("TIGN_G"),
                   heat=sum((f for f in (get("FGRNHFX"), get("FCANHFX")) if f is not None), np.zeros_like(area)),
                   latent=sum((f for f in (get("FGRNQFX"), get("FCANQFX")) if f is not None), np.zeros_like(area)),
                   smoke=get("FIRE_SMOKE"), mask=get("FIRE_SUPP_MASK"), breach=get("FIRE_SUPP_BREACH_T"))
    return out


def compare(runs):
    """Per-frame series and final metrics for every run against the baseline."""
    import numpy as np
    frames = {run["name"]: [_frame(p) for p in history_files(run["directory"])] for run in runs}
    base = frames.get(BASELINE) or []
    if not base:
        _refuse("the baseline wrote no history, so there is nothing to compare against")
    report = {"schema": SCHEMA, "scenarios": {}}
    maps = {}
    b_last = base[-1]
    b_burnt = b_last["fire_area"] > 0
    for run in runs:
        name, series = run["name"], frames[run["name"]]
        entry = dict(plan=run.get("plan"), returncode=run.get("returncode"), budget_use=run.get("budget_use", {}),
                     frames=[])
        if run.get("stale"):
            entry["error"] = "no finished run with these inputs (run without --compare-only)"
            report["scenarios"][name] = entry
            continue
        if not series:
            entry["error"] = "no history written"
            report["scenarios"][name] = entry
            continue
        for f in series:
            entry["frames"].append(dict(
                time=f["time"], burnt_area_m2=float((f["fire_area"] * f["cell_m2"]).sum()),
                sensible_heat_w=float((f["heat"] * f["cell_m2"]).sum()),
                latent_heat_w=float((f["latent"] * f["cell_m2"]).sum()),
                fire_smoke_sum=None if f["smoke"] is None else float(f["smoke"].sum())))
        last = series[-1]
        burnt = last["fire_area"] > 0
        if burnt.shape != b_burnt.shape or len(series) != len(base):
            entry["error"] = "history does not match the baseline's grid or frames"
            report["scenarios"][name] = entry
            continue
        cell = last["cell_m2"]
        final = dict(
            burnt_area_m2=float((last["fire_area"] * cell).sum()),
            area_saved_m2=float(((b_burnt & ~burnt) * cell).sum()),
            area_added_m2=float(((burnt & ~b_burnt) * cell).sum()),
            burnt_fraction_of_baseline=(float(burnt.sum() / b_burnt.sum()) if b_burnt.any() else None),
            sensible_heat_j=_integrate(entry["frames"], "sensible_heat_w"),
            latent_heat_j=_integrate(entry["frames"], "latent_heat_w"))
        if last["tign"] is not None and b_last["tign"] is not None:
            both = burnt & b_burnt
            delay = last["tign"][both] - b_last["tign"][both]
            final.update(arrival_delay_mean_s=float(delay.mean()) if delay.size else None,
                         arrival_delay_max_s=float(delay.max()) if delay.size else None)
        if last["mask"] is not None:
            line = last["mask"] > 0
            breached = line & (last["breach"] >= 0)
            reached = bool((_next_to(line) & burnt).any())
            # held: True if the fire reached the line and broke it nowhere; None if it never reached it.
            final.update(line_nodes=int(line.sum()), breached_nodes=int(breached.sum()), line_reached=reached,
                         held=(False if breached.any() else True if reached else None) if line.any() else None,
                         first_breach_s=float(last["breach"][breached].min()) if breached.any() else None)
        entry["final"] = final
        report["scenarios"][name] = entry
        maps[name] = (burnt, last["tign"], last["mask"], last["breach"])
    return report, maps


def _next_to(mask):
    """Nodes touching ``mask`` (8 neighbours), including ``mask`` itself."""
    import numpy as np
    out = mask.copy()
    padded = np.pad(mask, 1)
    ny, nx = mask.shape
    for dj in (0, 1, 2):
        for di in (0, 1, 2):
            out |= padded[dj:dj + ny, di:di + nx]
    return out


def _integrate(frames, key):
    """Trapezoid over the history frames (frame times in seconds from the first)."""
    import datetime as dt
    try:
        times = [dt.datetime.strptime(f["time"][:19], "%Y-%m-%d_%H:%M:%S") for f in frames]
    except ValueError:
        return None
    seconds = [(t - times[0]).total_seconds() for t in times]
    values = [f[key] for f in frames]
    return float(sum(0.5 * (values[i] + values[i + 1]) * (seconds[i + 1] - seconds[i])
                     for i in range(len(frames) - 1)))


def write_maps(path, maps):
    import netCDF4
    import numpy as np
    names = list(maps)
    shape = next(iter(maps.values()))[0].shape
    with netCDF4.Dataset(path, "w") as ds:
        ds.schema = SCHEMA
        ds.createDimension("scenario", len(names))
        ds.createDimension("y", shape[0])
        ds.createDimension("x", shape[1])
        var = ds.createVariable("scenario", str, ("scenario",))
        for k, name in enumerate(names):
            var[k] = name
        burnt = ds.createVariable("burnt", "i1", ("scenario", "y", "x"))
        tign = ds.createVariable("tign", "f4", ("scenario", "y", "x"), fill_value=np.float32(np.nan))
        tign.units = "s"
        mask = ds.createVariable("supp_mask", "i1", ("scenario", "y", "x"))
        breach = ds.createVariable("supp_breach_t", "f4", ("scenario", "y", "x"), fill_value=np.float32(np.nan))
        for k, name in enumerate(names):
            b, t, m, br = maps[name]
            burnt[k] = b.astype(np.int8)
            if t is not None:
                tign[k] = np.where(b, t, np.nan).astype(np.float32)
            mask[k] = np.zeros(shape, np.int8) if m is None else (m > 0).astype(np.int8)
            if br is not None:
                breach[k] = np.where(br >= 0, br, np.nan).astype(np.float32)


def summary_lines(report):
    rows = [f"{'scenario':24s} {'burnt km2':>10s} {'saved km2':>10s} {'heat GJ':>10s} {'line held':>10s}"]
    for name, entry in report["scenarios"].items():
        final = entry.get("final")
        if final is None:
            rows.append(f"{name:24s} {entry.get('error', 'failed')}")
            continue
        heat = final["sensible_heat_j"]
        held = final.get("held")
        state = ("" if not final.get("line_nodes") else "untested" if held is None
                 else "yes" if held else "breached")
        rows.append(f"{name:24s} {final['burnt_area_m2'] / 1e6:10.4f} {final['area_saved_m2'] / 1e6:10.4f} "
                    f"{'' if heat is None else f'{heat / 1e9:10.2f}':>10s} "
                    f"{state:>10s}")
    return rows


# ------------------------------------------------------------------------------------------- CLI

def _arguments(parser):
    parser.add_argument("scenarios", type=Path, help="what-if scenario TOML (schema woof-fire-whatif-v1)")
    parser.add_argument("--outdir", type=Path, default=Path("out/fire-whatif"),
                        help="one directory per scenario plus whatif.json and whatif.nc")
    parser.add_argument("--prepare-only", action="store_true",
                        help="write and check the scenario plans and configs, run nothing")
    parser.add_argument("--compare-only", action="store_true", help="compare the runs already in --outdir")
    parser.add_argument("--rerun", action="store_true", help="run scenarios that already completed again")


def _run(args):
    doc = load_scenarios(args.scenarios)
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    runs = prepare(doc, outdir)
    if args.prepare_only:
        print(json.dumps({"outdir": str(outdir), "runs": runs}, indent=1))
        return 0
    if not args.compare_only:
        run_all(doc, runs, rerun=args.rerun)
    else:
        for run in runs:
            record = finished(doc, run)
            if record is None:
                run["stale"] = True
            else:
                run.update(record)
    report, maps = compare(runs)
    (outdir / "whatif.json").write_text(json.dumps(_finite(report), indent=1, allow_nan=False,
                                                   default=_json_default))
    if maps:
        write_maps(outdir / "whatif.nc", maps)
    print("\n".join(summary_lines(report)))
    failed = [run["name"] for run in runs if run.get("returncode") not in (0, None)]
    return 1 if failed else 0


def _finite(value):
    """The report with non-finite floats as null (json.dumps does not pass floats to ``default``)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _json_default(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, os.PathLike):
        return str(value)
    raise TypeError(f"not JSON: {type(value).__name__}")


def register_cli(subparsers):
    parser = subparsers.add_parser(
        "fire-whatif", help="run a fire case with no suppression and with each suppression scenario, and compare")
    _arguments(parser)
    parser.set_defaults(func=_run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    return _run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
