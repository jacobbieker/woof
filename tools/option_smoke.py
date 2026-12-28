"""Two or three steps of every physics option: does it compile, run and stay finite?

The rows are the column seam's own menu (``tests/mpas_column_physics_cases.selections``): one option changed at a time
from the default, with the partners its refusal names. ``--route wrf`` runs each as a small ARW forecast (dynamics and
physics through ``woof.core.dycore.step``); ``--route column`` runs each through the hex column seam. Each row then
writes what a run writes: a history file (WRF route) and a checkpoint, which a fresh start reads back. Both take one
more step, and every word of the two must agree. Nothing is compared with WRF or with another build: this finds a
kernel that does not compile, a call whose arguments no longer match, or a lost carrier, in minutes.
``--route door`` runs the real command instead, ``woof hex forecast`` with the case in ``--case``: the default suite
and one row per scheme family (:data:`DOOR_ROWS`, or ``--only``), each uninterrupted and resumed from its checkpoint;
the first four rows go on by ``woof resume`` and ``woof branch`` too.
docs/dev/option-smoke.md has the commands, and those for nests and maps.

    python tools/option_smoke.py --route wrf --numerics fast --out fast.jsonl [--only pbl. surface_layer.mynn]

One JSON line per row; a row already in the file is not run again, and a row that ended its process is reported as an
error. ``refused`` is a named refusal, not a pass: read those. The exit code is 1 when a row errs, is not finite or
resumes differently.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

REPO = Path(__file__).resolve().parents[1]
FAILED = ("error", "non-finite", "resume differs")
NX, NY, NZ, DX, DT, ZTOP = 10, 8, 30, 12000.0, 60.0, 20000.0


#: These closures are the boundary layer's own: each refuses to run beside a PBL scheme.  (km_opt = 0 is refused
#: without a scheme that mixes for itself; the ``pbl.sase`` row runs it.)
CLOSURES = ("turbulence.smagorinsky-3d", "turbulence.sms-3dtke", "turbulence.tke-1.5-order")


#: What ``--route door`` runs unless ``--only`` names rows: the default suite, the column default and one per family.
#: ``:fast-off`` writes the checkpoint without the fast path and resumes with no such word: the run must keep it off.
DOOR_ROWS = ("default", "column", "default:fast-off", "column:fast-off", "land_surface.noah", "land_surface.noah-mp", "surface_layer.mynn", "pbl.ysu",
             "microphysics.thompson-mp8", "microphysics.morrison-mp10", "cumulus.new-tiedtke", "cumulus.grell-freitas",
             "radiation.rrtmg-legacy", "radiation.wrf-rrtmg-k", "drag.gsl", "turbulence.smagorinsky-2d", "urban.bep")


def enter_door(route: str) -> None:
    """The process state of the command that runs this route: without it a plain process compiles other kernel texts."""
    if route == "column":
        from woof.hex.turbo_controls import apply_fast_default
        apply_fast_default()
    else:
        from woof.core.regional_speed import arwen_door_scope
        arwen_door_scope()


def settle_arwen_plus(cfg) -> None:
    """WOOF-ArWen+'s physics parts as a forecast's door settles them for this row.

    A default forecast runs them, and a row that steps the model itself never passes the door that decides it.  The
    dynamics' parts stay off: they take specified or nested boundaries, and this domain is periodic."""
    from types import SimpleNamespace
    from woof.core import arwen_plus
    os.environ.update(dict.fromkeys(arwen_plus.DYNAMICS, "0"), **{arwen_plus.ENV: arwen_plus.DEFAULT_WORD})
    arwen_plus._settle_parts(SimpleNamespace(domains=[cfg]))


def run_door(cases, name: str, numerics: str, case: dict, folder: Path) -> dict:
    """``woof hex forecast`` on ``case``, then again from its first checkpoint; the last histories must agree."""
    import netCDF4
    import numpy as np
    whole_door = name in DOOR_ROWS[:4]
    name, _, held_off = name.partition(":")
    args = [] if name == "default" else ["--physics-suite", "arwen_mpas_column"]
    if name not in ("default", "column"):
        base = cases.suite.MPAS_DEFAULT_PHYSICS
        for key, value in cases.selections()[name].items():
            if base.get(key) != value:
                args += ["--physics", f"{key}={value}"]
    env = {key: value for key, value in os.environ.items()
           if key not in ("GPUWM_NUMERICS", "WOOF_FAST_DEFAULTS", "GPUWM_FWD_SPEED", "WOOF_HEX_NUMERICS")}

    def command(called: str, *words: str) -> None:
        done = subprocess.run([sys.executable, "-m", "woof", *words], env=env, capture_output=True, text=True)
        if done.returncode:
            said = [line for line in (done.stdout + done.stderr).splitlines() if line.strip()]
            raise RuntimeError(f"{called} ended with {done.returncode}: " + " | ".join(said[-6:])[-850:])

    def last(out: Path) -> Path:
        return sorted(out.glob("*history*.nc"))[-1]

    def forecast(out: str, *more: str) -> Path:
        command("woof hex forecast", "hex", "forecast", *case["args"], *args, "--numerics", numerics, "--no-products",
                "--out", str(folder / out), "--scratch", str(folder / (out + "-scratch")), *more)
        return last(folder / out)
    whole = forecast("whole", "--checkpoint-hours", str(case["checkpoint_hours"]),
                     *(["--fast", "off"] if held_off else []))
    kept = str(sorted(path for path in (folder / "whole").glob("checkpoint*") if path.suffix != ".json")[0])
    legs = {"": forecast("resumed", "--restart-from", kept)}
    if whole_door:      # the two verbs that continue a run by its folder: the same door, another process state
        for verb, out in (("resume", "--leg-out"), ("branch", "--outdir")):
            command("woof " + verb, verb, str(folder / "whole"), "--from", kept, out, str(folder / verb))
            legs[verb + " "] = last(folder / verb)
    bad, moved = [], []
    with netCDF4.Dataset(whole) as first:
        held = {key: np.ma.filled(first[key][:]) for key in first.variables}
        units = {key: getattr(first[key], "units", "") for key in first.variables}
    bad = [f"history {key}" for key, value in held.items()
           if value.dtype.kind == "f" and not np.isfinite(value).all()]
    bad += [f"impossible {key}" for key, value in held.items() if impossible(units[key], value)]
    for leg, path in legs.items():
        with netCDF4.Dataset(path) as second:
            moved += [leg + key for key, value in held.items() if key not in second.variables
                      or value.tobytes() != np.ma.filled(second[key][:]).tobytes()]
    return {"bad": bad, "resume_moved": moved}


def build_wrf(cases, name: str):
    """A moist, sheared ARW state over land with one water column strip, and its physics driver."""
    import cupy as cp
    import numpy as np
    from woof.config import RunConfig
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.core.moist import init_moist_balanced
    from woof.core.physics import initialize_physics

    n = NX * NY
    physics = cases.selections()[name]
    plan = cases.suite.column_physics_plan(physics, n_levels=cases.NZ, dt=DT, radiation_seconds=120.0,
                                           surface_pbl_seconds=DT)
    settings = dict(physics)
    for row in cases.suite.COLUMN_SEAM_SETTINGS:
        if all(settings.get(k) == v for k, v in row["when"].items()):
            settings.setdefault(row["field"], row["value"])
    if plan.n_soil_levels:
        settings.setdefault("num_soil_layers", plan.n_soil_levels)
    cfg = RunConfig(nx=NX, ny=NY, nz=NZ, dx=DX, dy=DX, ztop=ZTOP, dt=DT, run_seconds=3 * DT, moist=True,
                    radt=2.0, bldt=0.0, **settings)
    settle_arwen_plus(cfg)
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 300.0 + 0.0035 * np.asarray(z, np.float64), p_surf=cfg.p_surf,
                           ztop=cfg.ztop)
    state = init_moist_balanced(cfg, coord, base, lambda z: 0.012 * np.exp(-np.asarray(z, np.float64) / 2500.0))
    rng = np.random.default_rng(3)
    state.u[...] = cp.float32(8.0)
    state.v[...] = cp.float32(-2.0)
    state.thp += cp.asarray(rng.uniform(-0.2, 0.2, state.thp.shape), state.thp.dtype)
    state.qc[:6] = cp.float32(2.0e-4)
    for species, value in (("nwfa", 3.0e8), ("nifa", 1.0e6)):
        if getattr(state, species, None) is not None:
            getattr(state, species)[...] = cp.float32(value)

    def grid(value):
        value = np.asarray(value)
        return value.reshape(value.shape[:-1] + (NY, NX)) if value.ndim and value.shape[-1] == n else value
    given = cases.surface(plan, n)
    given.update({key: np.repeat(value[:, :1], n, 1) if np.ndim(value) == 2 else value
                  for key, value in cases.SURFACE_PARTNERS.get(name, {}).items()})
    given = {key: grid(value) for key, value in given.items()}
    drag = {key: grid(value) for key, value in cases.statics(plan, n).items()}
    driver = initialize_physics(
        state, cfg, **given, radiation_start_time=cases.START,
        radiation_latitude=np.full((NY, NX), 38.0), radiation_longitude=np.full((NY, NX), -100.0),
        terrain_drag_static=dict(drag, HGT_M=np.zeros((NY, NX), np.float32)) if drag else None)
    return state, cfg, driver


#: What a history field of these units can hold, for memory nobody wrote that is finite all the same.
POSSIBLE = {"W": (-2000.0, 2000.0), "m s": (-400.0, 400.0), "kg kg": (-0.01, 1.0)}
#: What ``mark_fresh_memory`` puts in every new float array.
MARK = 1.0e30


def mark_fresh_memory() -> None:
    """``cp.empty`` and ``cp.empty_like`` hand out :data:`MARK` instead of what the memory held.

    1.2.13's fast RRTMGP never wrote SWDDIRC.  A forecast found 2e16 W/m2 there; a short run in a new process
    finds zeros, and looks right."""
    import cupy as cp
    from functools import wraps
    if hasattr(cp.empty, "__wrapped__"):
        return
    for name in ("empty", "empty_like"):
        make = getattr(cp, name)

        @wraps(make)
        def marked(*args, _make=make, **kwargs):
            array = _make(*args, **kwargs)
            if array.dtype.kind == "f" and array.size:
                array.fill(MARK)
            return array
        setattr(cp, name, marked)


def impossible(units: str, value) -> bool:
    import numpy as np
    value = np.asarray(value)
    if value.dtype.kind != "f" or not value.size:
        return False
    if (value == np.float32(MARK)).any() or (value == MARK).any():
        return True
    flat = units.replace("/", " ").replace("^", "").replace("{", "").replace("}", "").strip()
    kind = {"W m-2": "W", "W m2": "W", "m s-1": "m s", "m s": "m s", "kg kg-1": "kg kg", "kg kg": "kg kg"}.get(flat)
    return kind is not None and bool(((value < POSSIBLE[kind][0]) | (value > POSSIBLE[kind][1])).any())


def words(state, driver) -> dict:
    """Every array of the model state and of its physics fields, by name."""
    import cupy as cp
    held = {**vars(state), **{f"fields/{key}": value for key, value in driver.fields.items()}}
    return {key: value for key, value in held.items() if isinstance(value, cp.ndarray)}


def not_finite(held: dict) -> list[str]:
    import cupy as cp
    watched = ("u", "v", "w", "thp", "php", "mup", "p", "alt", "h_diabatic", "tke", "qke")
    return [key for key, value in held.items()
            if (key in watched or key.startswith(("q", "n", "fields/")))
            and value.dtype.kind == "f" and not bool(cp.isfinite(value).all())]


def run_wrf(cases, name: str, steps: int, folder: Path) -> dict:
    import cupy as cp
    import numpy as np
    from woof.core.dycore import step
    from woof.io.restart import restore_restart, write_restart
    from woof.io.wrfout import WrfoutWriter, state_frame
    from woof.runtime import soil_layer_count
    mark_fresh_memory()
    state, cfg, driver = build_wrf(cases, name)
    for _ in range(steps):
        step(state, cfg)
    bad = not_finite(words(state, driver))
    frame = state_frame(state, include_diagnostic_pressure=True)
    with WrfoutWriter(folder / "wrfout_d01_2026-10-03_18:03:00", nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy,
                      title="option smoke", global_attrs={}, field_schema=frame,
                      soil_layers=soil_layer_count(cfg)) as writer:
        writer.write_frame("2026-10-03_18:03:00", frame)
    bad += [f"history {key}" for key, value in frame.items()
            if np.asarray(value).dtype.kind == "f" and not np.isfinite(value).all()]
    from woof.io.wrf_output_schema import HISTORY_FIELDS_BY_NETCDF_NAME as fields
    bad += [f"impossible {key}" for key, value in frame.items()
            if impossible(fields[key].units if key in fields else "", value)]
    path = write_restart(folder / "restart.npz", state, cfg)
    again, _, fresh = build_wrf(cases, name)
    restore_restart(path, again, cfg)
    step(state, cfg)
    step(again, cfg)
    first, second = words(state, driver), words(again, fresh)
    moved = [key for key in first if key in second and first[key].shape == second[key].shape
             and cp.asnumpy(first[key]).tobytes() != cp.asnumpy(second[key]).tobytes()
             and key in ("u", "v", "w", "thp", "php", "mup", "p", "qv", "qc", "qr", "qi", "qs", "qg", "fields/tsk")]
    return {"bad": bad, "resume_moved": moved}


def run_column(cases, name: str, steps: int, folder: Path) -> dict:
    import cupy as cp
    mark_fresh_memory()
    seam = cases.build_named(name)
    frames = cases.run(cp, seam, steps)
    bad = cases._finite(frames)
    bad += sorted({f"impossible {key}" for frame in frames for key, value in frame.items()
                   for array in (value.values() if isinstance(value, dict) else (value,)) if impossible("", array)})
    again = cases.build_named(name)
    again.restore_state(seam.export_state())
    first, second = cases.run(cp, seam, 1)[0], cases.run(cp, again, 1)[0]
    moved = []
    for key, value in first.items():
        for part, array in (value.items() if isinstance(value, dict) else ((key, value),)):
            other = second[key][part] if isinstance(value, dict) else second[key]
            if not isinstance(array, bool) and array.tobytes() != other.tobytes():
                moved.append(f"{key}:{part}")
    return {"bad": bad, "resume_moved": moved}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=("wrf", "column", "door"), required=True)
    parser.add_argument("--numerics", choices=("fast", "strict"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=())
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--part", default="1/1", metavar="I/N", help="every N-th row, from the I-th; one --out each")
    parser.add_argument("--case", type=Path, help="door route: JSON with the command's own args (mesh, start, hours) "
                        "and checkpoint_hours")
    args = parser.parse_args(argv)
    if args.route == "door" and args.case is None:
        parser.error("--route door needs --case")
    os.environ["GPUWM_NUMERICS"] = args.numerics
    sys.path[:0] = [str(REPO / "tests"), str(REPO)]
    enter_door(args.route)
    import cupy as cp
    import mpas_column_physics_cases as cases
    for name in CLOSURES:
        cases.PARTNERS.setdefault(name, {"bl_pbl_physics": 0})
    rows = {}
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            row = json.loads(line)
            rows[row["option"]] = row
    names = [name for name in (DOOR_ROWS if args.route == "door" and not args.only else
                               (*DOOR_ROWS[:4], *cases.selections())) if not args.only or name.startswith(tuple(args.only))]
    if args.route != "door":
        names = [name for name in names if name not in DOOR_ROWS[:4]]
    first, parts = map(int, args.part.split("/"))
    names = names[first - 1::parts]
    run = run_wrf if args.route == "wrf" else run_column
    with args.out.open("a") as out:
        def write(row):
            rows[row["option"]] = row
            print(json.dumps(row, default=str), file=out, flush=True)
        for name in names:
            if name in rows:
                continue
            write({"option": name, "status": "error", "error": "the process ended in this row"})
            begun = time.monotonic()
            row = {"option": name}
            try:
                with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as folder:
                    found = (run_door(cases, name, args.numerics, json.loads(args.case.read_text()), Path(folder))
                             if args.route == "door" else run(cases, name, args.steps, Path(folder)))
                row.update(status="non-finite" if found["bad"] else "resume differs" if found["resume_moved"]
                           else "ran", **{key: value[:8] for key, value in found.items()})
            except Exception as error:  # noqa: BLE001 -- the row is the report
                kind = type(error).__name__
                row.update(status="refused" if "Refus" in kind else "error", error=f"{kind}: {str(error)[:900]}",
                           where=traceback.format_exc(limit=-4)[-1200:])
            row["seconds"] = round(time.monotonic() - begun, 1)
            write(row)
            cp.get_default_memory_pool().free_all_blocks()
    failed = [rows[name] for name in names if rows[name]["status"] in FAILED]
    count = {status: sum(rows[name]["status"] == status for name in names)
             for status in ("ran", "refused", *FAILED)}
    print(args.route, args.numerics, count)
    for row in failed:
        print(row["option"], row["status"], str(row.get("error") or row["bad"] or row["resume_moved"])[:300])
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
