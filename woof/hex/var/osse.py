"""OSSE harness for hex 3D-Var cycling (H5c): synthetic observations from a nature run, and O-B scores.

Everything here is synthetic and seeded: observation locations are drawn uniformly on the sphere
(kept where the mesh covers them), never read from a station list or a site.  The truth is a hex
forecast (the nature run); each observation is the nature state seen through the same UFO operator
the 3D-Var uses (:class:`woof.hex.var.obs.HexObsTerm`), plus Gaussian noise of the stated error.

* :func:`synthetic_obs` writes one IODA file per kind (``sonde``, ``aircraft``, ``surface``) valid at
  one time, from the nature run's JEDI background (``mpasout``) at that time.
* :func:`observer_config` is the matching ``observations`` block of a ``woof hex var`` configuration.
* :func:`departures` is O-B (or O-A) per obs space and variable about any state at that time: count,
  mean and RMS over the locations the operator accepts.
* :func:`truth_error` is the RMS difference of the analysed fields from the nature run.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

#: Mandatory sounding levels (Pa) every synthetic sonde reports.
SONDE_LEVELS = (100000.0, 92500.0, 85000.0, 70000.0, 50000.0, 40000.0, 30000.0, 25000.0, 20000.0, 15000.0,
                10000.0)
#: Observation errors (standard deviations) of the synthetic observations, by IODA variable.
ERRORS = {"airTemperature": 1.0, "windEastward": 2.0, "windNorthward": 2.0, "specificHumidity": 1.0e-3,
          "stationPressure": 100.0}
#: Each kind: obs space name, simulated variables, operator blocks.
KINDS: dict[str, dict[str, Any]] = {
    "sonde": {"name": "Radiosonde",
              "simulated": ["airTemperature", "windEastward", "windNorthward", "specificHumidity"],
              "operator": {"name": "VertInterp"}},
    "aircraft": {"name": "Aircraft", "simulated": ["airTemperature", "windEastward", "windNorthward"],
                 "operator": {"name": "VertInterp"}},
    "surface": {"name": "SfcPressure", "simulated": ["stationPressure"],
                "operator": {"name": "SfcCorrected", "correction scheme to use": "UKMO",
                             "station_altitude": "stationElevation"},
                "linear": {"name": "Identity"}},
}
EPOCH = "seconds since 1970-01-01T00:00:00Z"


class OsseRefusal(ValueError):
    """A synthetic-observation request this harness does not make."""


def read_state(path: str | Path, *, pressure_base: str | Path | None = None) -> dict[str, np.ndarray]:
    """A JEDI background (mpasout) as the 3D-Var reads it (``woof hex var``'s ``background``)."""

    from . import increment_io as io
    from . import varchange as vc
    from .threedvar import BACKGROUND_FIELDS

    names = [n for n in BACKGROUND_FIELDS if n != "pressure_base" or pressure_base is None]
    state = io.read_fields(Path(path), names, optional=("u10", "v10", *vc.HYDROMETEORS))
    if pressure_base is not None:
        state.update(io.read_fields(Path(pressure_base), ["pressure_base"]))
    return state


def _space(name: str, meta: Mapping[str, np.ndarray], simulated: Sequence[str], values=None, errors=None):
    from .ioda import ObsSpace

    n = len(next(iter(meta.values())))
    values = values or {v: np.full(n, 1.0e5 if v == "stationPressure" else 0.0) for v in simulated}
    errors = errors or {v: np.full(n, ERRORS[v]) for v in simulated}
    return ObsSpace(name=name, groups={"MetaData": {k: np.asarray(v) for k, v in meta.items()},
                                       "ObsValue": dict(values), "ObsError": dict(errors)},
                    n_locs_file=n, keep=np.ones(n, dtype=bool), times=np.asarray(meta["dateTime"]))


def _jedi(state: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
    from .threedvar import state_from_background

    return state_from_background(state) if "theta" in state else state


def _hofx(geom, state, space, kind: str, mode: str):
    """H(x) of ``state`` at ``space``'s locations (n, nvar), and which rows the operator accepted."""

    from .interp import MISSING
    from .obs import HexObsTerm, ObsSpaceConfig

    spec = KINDS[kind]
    term = HexObsTerm(geom, state, [ObsSpaceConfig(space, spec["simulated"], spec["operator"],
                                                   spec.get("linear"))], mode=mode)
    s = term.spaces[0]
    hx = np.asarray(s.hofx, dtype=np.float64).reshape(space.n_locs, len(spec["simulated"]))
    ok = s.interp.valid[:, None] & np.isfinite(hx) & (hx != MISSING)
    return hx, ok, s


def synthetic_obs(geom, nature: Mapping[str, np.ndarray], out_dir: str | Path, *, valid: datetime,
                  counts: Mapping[str, int], seed: int, mode: str = "correct",
                  errors: Mapping[str, float] | None = None, pattern: str = "{kind}_%Y%m%d%H%M.nc4") -> dict[str, Any]:
    """IODA files of synthetic observations of ``nature`` valid at ``valid``; returns their summary.

    The draws depend only on ``seed``, ``valid`` and ``counts`` (``numpy.random.default_rng``), so a
    rerun writes the same values."""

    errs = {**ERRORS, **dict(errors or {})}
    nature = _jedi(nature)
    unknown = sorted(set(counts) - set(KINDS))
    if unknown:
        raise OsseRefusal(f"unknown observation kinds {unknown} ({', '.join(KINDS)})")
    if int(seed) < 0 or any(int(n) < 0 for n in counts.values()):
        raise OsseRefusal("the seed and the counts are non-negative")
    when = valid.replace(tzinfo=timezone.utc) if valid.tzinfo is None else valid
    stamp = int(when.timestamp())
    if stamp < 0:
        raise OsseRefusal(f"{when:%Y-%m-%d %H:%M}: valid times before 1970 are not drawn")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"valid": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": int(seed), "errors": errs,
                               "files": {}}
    for kind in KINDS:  # a fixed order, so each kind's draws do not depend on which others are asked for
        n = int(counts.get(kind, 0))
        sub = np.random.default_rng([int(seed), stamp, list(KINDS).index(kind)])
        if n <= 0:
            continue
        lat = np.degrees(np.arcsin(sub.uniform(-1.0, 1.0, n)))
        lon = sub.uniform(-180.0, 180.0, n)
        meta: dict[str, np.ndarray] = {"latitude": lat, "longitude": lon}
        if kind == "sonde":
            nl = len(SONDE_LEVELS)
            meta = {"latitude": np.repeat(lat, nl), "longitude": np.repeat(lon, nl),
                    "pressure": np.tile(np.asarray(SONDE_LEVELS), n),
                    "stationIdentification": np.repeat(np.arange(n), nl)}
        elif kind == "aircraft":
            meta["pressure"] = sub.uniform(20000.0, 85000.0, n)
        else:
            meta["stationElevation"] = np.zeros(n)
        m = len(meta["latitude"])
        meta["dateTime"] = np.full(m, stamp, dtype=np.int64)
        spec = KINDS[kind]
        space = _space(spec["name"], meta, spec["simulated"])
        if kind == "surface":
            # stations at the model's surface height: SfcCorrected's correction is then zero and H(x) is
            # the surface pressure at the location
            _, _, s = _hofx(geom, nature, space, kind, mode)
            meta["stationElevation"] = np.asarray(s.geovals["height_above_mean_sea_level_at_surface"],
                                                  dtype=np.float64)[:, 0]
            space = _space(spec["name"], meta, spec["simulated"])
        hx, ok, _ = _hofx(geom, nature, space, kind, mode)
        keep = ok.all(axis=1)
        sig = np.asarray([errs[v] for v in spec["simulated"]])
        noise = sub.standard_normal(hx.shape) * sig
        y = hx + noise  # not clipped: a clip at zero would bias the dry upper-level humidity obs
        path = out_dir / when.strftime(pattern.replace("{kind}", kind))
        _write_ioda(path, {k: np.asarray(v)[keep] for k, v in meta.items()},
                    {v: y[keep, j] for j, v in enumerate(spec["simulated"])},
                    {v: np.full(int(keep.sum()), sig[j]) for j, v in enumerate(spec["simulated"])})
        summary["files"][kind] = {"path": str(path), "locations": int(keep.sum()), "drawn": int(m),
                                  "rms_noise": {v: float(np.sqrt(np.mean(noise[keep, j] ** 2))) if keep.any() else None
                                                for j, v in enumerate(spec["simulated"])}}
    return summary


def _write_ioda(path: Path, meta: Mapping[str, np.ndarray], values: Mapping[str, np.ndarray],
                errors: Mapping[str, np.ndarray]) -> None:
    """An IODA v3 ObsGroup file in the types IODA's own reader takes (MPAS-JEDI reads it too): a
    ``Location`` coordinate, float32 values, int32 integers, an int64 ``dateTime`` and string station
    identifiers.  IODA's reader refuses float64 variables (``is not of any supported type``)."""

    from netCDF4 import Dataset

    n = len(meta["latitude"])
    partial = path.with_name(path.name + ".partial")
    with Dataset(partial, "w") as ds:
        ds.createDimension("Location", n)
        ds.createVariable("Location", "i4", ("Location",))[:] = np.arange(n, dtype=np.int32)
        ds.setncattr("_ioda_layout", "ObsGroup")
        ds.setncattr("_ioda_layout_version", np.int32(0))
        ds.setncattr("source", "woof.hex.var.osse synthetic observations (seeded; no station data)")
        g = ds.createGroup("MetaData")
        for name, value in meta.items():
            value = np.asarray(value)
            if name == "dateTime":
                v = g.createVariable(name, "i8", ("Location",))
                v[:] = value.astype(np.int64)
                v.units = EPOCH
            elif name == "stationIdentification":
                v = g.createVariable(name, str, ("Location",))
                v[:] = np.asarray([str(int(x)) for x in value], dtype=object)
            elif value.dtype.kind in "iu":
                g.createVariable(name, "i4", ("Location",))[:] = value.astype(np.int32)
            else:
                g.createVariable(name, "f4", ("Location",))[:] = value.astype(np.float32)
        for group, columns in (("ObsValue", values), ("ObsError", errors)):
            gg = ds.createGroup(group)
            for name, value in columns.items():
                gg.createVariable(name, "f4", ("Location",))[:] = np.asarray(value, dtype=np.float32)
    partial.replace(path)


def observer_config(obs_dir: str | Path, kinds: Sequence[str], *,
                    pattern: str = "{kind}_%Y%m%d%H%M.nc4") -> list[dict[str, Any]]:
    """The ``observations`` block of a ``woof hex var`` configuration for these files (dated per cycle
    by ``woof hex var-cycle``'s strftime of each ``file``)."""

    rows = []
    for kind in kinds:
        spec = KINDS[kind]
        row = {"name": spec["name"], "file": str(Path(obs_dir) / pattern.replace("{kind}", kind)),
               "simulated variables": list(spec["simulated"]), "obs operator": dict(spec["operator"])}
        if spec.get("linear"):
            row["linear obs operator"] = dict(spec["linear"])
        rows.append(row)
    return rows


def departures(geom, state: Mapping[str, np.ndarray], files: Mapping[str, str | Path], *,
               begin: str, end: str, mode: str = "correct") -> dict[str, dict[str, dict[str, float]]]:
    """Observation minus ``state`` (O-B about a background, O-A about an analysis), per kind and
    variable: count, mean and RMS over the rows the operator accepts."""

    from .ioda import read_obs_space

    out: dict[str, dict[str, dict[str, float]]] = {}
    state = _jedi(state)
    for kind, path in files.items():
        spec = KINDS[kind]
        space = read_obs_space(path, begin, end, name=spec["name"])
        if not space.n_locs:
            continue
        hx, ok, _ = _hofx(geom, state, space, kind, mode)
        rows = {}
        for j, v in enumerate(spec["simulated"]):
            d = space.get_f64("ObsValue", v)[ok[:, j]] - hx[ok[:, j], j]
            rows[v] = {"n": int(d.size), "mean": float(d.mean()) if d.size else None,
                       "rms": float(np.sqrt(np.mean(d * d))) if d.size else None}
        out[kind] = rows
    return out


def truth_error(state: Mapping[str, np.ndarray], nature: Mapping[str, np.ndarray],
                fields: Sequence[str] = ("theta", "qv", "uReconstructZonal", "uReconstructMeridional",
                                         "surface_pressure")) -> dict[str, float]:
    """RMS of ``state`` minus ``nature`` over every cell (and level) of each field both hold."""

    out = {}
    for name in fields:
        if name in state and name in nature:
            d = np.asarray(state[name], dtype=np.float64) - np.asarray(nature[name], dtype=np.float64)
            out[name] = float(np.sqrt(np.mean(d * d)))
    return out


# -- the door: woof hex var-osse obs|score ------------------------------------------------------------

def _times(arguments) -> list[datetime]:
    from datetime import timedelta

    t0 = datetime.strptime(arguments.start_time, "%Y-%m-%d_%H:%M:%S")
    first = arguments.first_leg_hours if arguments.first_leg_hours is not None else arguments.cycle_hours
    if arguments.cycles < 1:
        raise OsseRefusal("--cycles: at least one cycle")
    for flag, hours in (("--cycle-hours", arguments.cycle_hours), ("--first-leg-hours", first)):
        if not 0 < hours < float("inf") or (hours * 3600.0) % 1.0:
            raise OsseRefusal(f"{flag} {hours}: a positive whole number of seconds")
    return [t0 + timedelta(hours=first + k * arguments.cycle_hours) for k in range(arguments.cycles)]


def _run_obs(arguments) -> int:
    import json

    import yaml

    from .cycle import valid_file
    from .geometry import HexVarGeometry

    counts = {"sonde": arguments.sondes, "aircraft": arguments.aircraft, "surface": arguments.surface}
    if any(v < 0 for v in counts.values()) or arguments.seed < 0:
        raise OsseRefusal("--seed, --sondes, --aircraft and --surface are non-negative")
    counts = {k: v for k, v in counts.items() if v}
    if not counts:
        raise OsseRefusal("ask for at least one kind (--sondes, --aircraft, --surface)")
    out = Path(arguments.out)
    if "%" in str(out.absolute()):
        raise OsseRefusal(f"--out {out}: no '%' (woof hex var-cycle strftimes the observation file names)")
    if out.exists() and any(out.iterdir()):
        raise OsseRefusal(f"--out {out} is not empty")
    times = _times(arguments)
    # every nature state first, so a gap refuses before any file is written
    natures = [valid_file(Path(arguments.nature), "mpasout.*.nc", valid) for valid in times]
    geom = HexVarGeometry.from_mpas_file(arguments.geometry)
    rows = []
    for valid, path in zip(times, natures):
        nature = read_state(path, pressure_base=arguments.pressure_base)
        rows.append(synthetic_obs(geom, nature, out, valid=valid, counts=counts, seed=arguments.seed,
                                  mode=arguments.mode))
        print(f"woof hex var-osse obs: {valid:%Y-%m-%d_%H:%M}: "
              + ", ".join(f"{k} {v['locations']}" for k, v in rows[-1]["files"].items()), flush=True)
    (out / "osse-obs.json").write_text(json.dumps({
        "schema": "woof-hex-var-osse.obs/v1", "nature": str(Path(arguments.nature).absolute()),
        "pressure_base": str(Path(arguments.pressure_base).absolute()) if arguments.pressure_base else None,
        "mode": arguments.mode, "seed": arguments.seed, "counts": counts, "errors": ERRORS, "cycles": rows},
        indent=2) + "\n")
    (out / "observations.yaml").write_text(yaml.safe_dump(
        {"observations": observer_config(out.absolute(), list(counts))}, sort_keys=False))
    return 0


def _run_score(arguments) -> int:
    import json
    from datetime import timedelta

    from .cycle import VarCycleRefusal, valid_file
    from .geometry import HexVarGeometry

    obs = json.loads((Path(arguments.obs) / "osse-obs.json").read_text())
    runs: dict[str, Path] = {}
    for item in arguments.run:
        name, sep, folder = item.partition("=")
        if not sep or not name or not folder or name in runs:
            raise OsseRefusal(f"--run {item!r}: NAME=DIR, each NAME once")
        runs[name] = Path(folder)
    nature_dir = Path(obs["nature"])
    pressure_base = obs.get("pressure_base")
    mode = obs.get("mode", "correct")
    geom = HexVarGeometry.from_mpas_file(arguments.geometry)
    table: dict[str, Any] = {"schema": "woof-hex-var-osse.score/v1", "obs": str(Path(arguments.obs).absolute()),
                             "runs": {}}
    for name, folder in runs.items():
        cycled = (folder / "var-cycle.json").is_file()
        steps = ({s["name"]: s for s in json.loads((folder / "var-cycle.json").read_text())["steps"]}
                 if cycled else {})
        rows = []
        for k, cycle in enumerate(obs["cycles"], start=1):
            valid = datetime.strptime(cycle["valid"], "%Y-%m-%dT%H:%M:%SZ")
            files = {kind: f["path"] for kind, f in cycle["files"].items()}
            # the observations sit at the valid time; the window (begin, end] holds exactly them
            window = dict(begin=(valid - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                          end=valid.strftime("%Y-%m-%dT%H:%M:%SZ"))
            if cycled:
                step = steps.get(f"var{k:02d}")
                if step is None:
                    break  # the cycle has not reached this analysis
                if step.get("rc") != 0:
                    raise OsseRefusal(f"{folder}: var{k:02d} did not finish (rc {step.get('rc')})")
                states = {"background": Path(step["background"]), "analysis": folder / f"var{k:02d}" / "analysis.nc"}
            else:
                if not any(folder.glob("mpasout.*.nc")):
                    raise OsseRefusal(f"{folder}: no mpasout files (run the forecast with --jedi-background)")
                try:
                    states = {"background": valid_file(folder, "mpasout.*.nc", valid)}
                except VarCycleRefusal as refusal:
                    if ": 0 files" not in str(refusal):
                        raise
                    break  # the forecast ends before this cycle
            nature = read_state(valid_file(nature_dir, "mpasout.*.nc", valid), pressure_base=pressure_base)
            row: dict[str, Any] = {"valid": cycle["valid"]}
            for role, path in states.items():
                state = read_state(path, pressure_base=pressure_base)
                row[role] = {"departures": departures(geom, state, files, mode=mode, **window),
                             "truth_rms": truth_error(state, nature)}
            rows.append(row)
        table["runs"][name] = rows
    Path(arguments.out).write_text(json.dumps(table, indent=2) + "\n")
    for name, rows in table["runs"].items():
        for row in rows:
            for role in ("background", "analysis"):
                if role not in row:
                    continue
                d = row[role]["departures"]
                cells = [f"{k}.{v} {r['rms']:.3g}" for k, vs in d.items() for v, r in vs.items() if r["rms"] is not None]
                label = "O-B" if role == "background" else "O-A"
                print(f"{name} {row['valid']} {label} rms: {'  '.join(cells)}  theta truth rms "
                      f"{row[role]['truth_rms'].get('theta', float('nan')):.3g}")
    return 0


def _door(handler):
    def run(arguments) -> int:
        import sys

        from .cycle import VarCycleRefusal

        try:
            return handler(arguments)
        except (OsseRefusal, VarCycleRefusal) as refusal:
            print(f"woof hex var-osse {arguments.osse_command}: {refusal}", file=sys.stderr)
            return 2
    return run


def add_var_osse_parser(commands: Any) -> None:
    import argparse

    parser = commands.add_parser("var-osse", help="OSSE harness for hex 3D-Var cycling: synthetic obs, O-B scores",
                                 description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="osse_command", required=True)

    obs = sub.add_parser("obs", help="write seeded synthetic IODA observations of the nature run at each cycle time")
    obs.add_argument("--start-time", required=True, metavar="YYYY-MM-DD_HH:MM:SS",
                     help="the cycle's --start-time (the first leg's start)")
    obs.add_argument("--cycles", type=int, required=True)
    obs.add_argument("--cycle-hours", type=float, required=True)
    obs.add_argument("--first-leg-hours", type=float, default=None)
    obs.add_argument("--geometry", type=Path, required=True, help="the mesh file with zgrid (the 3D-Var's geometry)")
    obs.add_argument("--nature", type=Path, required=True,
                     help="the nature run's output folder (its mpasout files: --jedi-background)")
    obs.add_argument("--pressure-base", type=Path, default=None)
    obs.add_argument("--mode", choices=("correct", "exact"), default="correct")
    obs.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    obs.add_argument("--seed", type=int, required=True)
    obs.add_argument("--sondes", type=int, default=0, help="sonde profiles per cycle (mandatory levels)")
    obs.add_argument("--aircraft", type=int, default=0, help="aircraft reports per cycle")
    obs.add_argument("--surface", type=int, default=0, help="surface pressure reports per cycle")
    obs.set_defaults(handler=_door(_run_obs))
    score = sub.add_parser("score", help="O-B / O-A and truth error of cycled and free runs at each cycle time "
                                         "(the cycle times, nature run and mode come from the obs folder)")
    score.add_argument("--geometry", type=Path, required=True, help="the mesh file with zgrid (the 3D-Var's geometry)")
    score.add_argument("--obs", type=Path, required=True, help="the folder `var-osse obs` wrote")
    score.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                       help="a var-cycle --out folder or a free forecast's --out (repeatable)")
    score.add_argument("--out", type=Path, required=True, help="the scores (JSON)")
    score.set_defaults(handler=_door(_run_score))
