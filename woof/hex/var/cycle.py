"""``woof hex var-cycle``: cycle hex 3D-Var with the hex forecast (H5b).

Each cycle is a forecast leg, then ``woof hex var`` on the leg's JEDI background at the cycle
time, then an analysis bundle the next leg starts from.  Every step runs as its own process
(``python -m woof hex forecast`` / ``python -m woof hex var``), so a leg's device memory is gone
before the next step starts; the driver itself reads only file headers.

Two routes:

* ``restart`` (MPAS's DA cycling): one run continued from its own checkpoints.  Every leg is
  ``--restart-from checkpoint.fHHH.pkl --analysis BUNDLE`` with the first leg's ``--init`` and
  ``--start-time``, and ``--hours`` grown by a cycle (``--hours`` names the original run's end).
  The bundle is mpasout-form; the analysis replaces the dycore state and the physics carries on
  from the checkpoint.  In correct mode an analysis equal to its background continues its own
  forecast word for word (``cycling_v842.recouple_analysis``).
* ``iau``: each leg is a cold start.  The background at the cycle time is put in init form
  (:func:`woof.hex.var.initform.init_form_background`, from the leg's history frame and its own
  init), the var bundle carries ``increment.nc`` over ``--iau-window`` seconds, and the next leg
  is ``--analysis BUNDLE`` with IAU on (the door's default for a bundle with an increment).

The 3D-Var configuration is a template: per cycle the driver writes a copy with ``background``
set to the leg's mpasout file, ``window`` centred on the cycle time (``--window-hours`` wide,
default one cycle), every relative path made absolute against the template's folder, and each
observation ``file`` passed through ``strftime`` of the cycle time (``obs_%Y%m%d%H.nc4``), so a
single file or one per cycle both work.

``--out`` holds ``fcNN/`` (leg NN), ``varNN/`` and ``anNN/`` (cycle NN's analysis and bundle),
``varNN.yaml``, ``logs/`` and ``var-cycle.json`` (each step's argv, return code and outputs).
``--resume`` skips the steps the receipt records as done.  ``--prune`` deletes, once a later leg
has finished, each finished cycle's checkpoints, bundle, door work and init-form background
(histories, mpasout files and var receipts stay).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROUTES = ("restart", "iau")
SCHEMA = "woof-hex-var-cycle/v1"
TIME = "%Y-%m-%d_%H:%M:%S"
#: Forecast flags the driver sets itself; naming them in --forecast-args is refused.
DRIVER_FLAGS = ("--out", "--init", "--start-time", "--hours", "--mesh", "--grid", "--static", "--analysis",
                "--restart-from", "--checkpoint-hours", "--history-every-minutes", "--da-analysis",
                "--iau-analysis", "--iau-increment", "--analysis-work", "--physics-suite", "--iau",
                "--iau-window-seconds", "--remap", "--remap-grid", "--remap-static", "--remap-template",
                "--remap-template-kind", "--remap-operator", "--remap-height", "--invariant", "--no-invariant",
                "--preflight", "--init-source")

Runner = Callable[[Sequence[str], Path], int]


class VarCycleRefusal(ValueError):
    """A ``woof hex var-cycle`` request this driver does not run."""


def _run_woof_hex(argv: Sequence[str], log: Path) -> int:
    """The default runner: ``python -m woof hex ARGV`` with its output in ``log``."""

    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as handle:
        return subprocess.run([sys.executable, "-m", "woof", "hex", *argv], stdout=handle,
                              stderr=subprocess.STDOUT, check=False).returncode


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _hours(value: float) -> str:
    return repr(float(value)) if float(value) != int(value) else str(int(value))


def _absolute(base: Path, value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else base / p)


def cycle_config(template: Path, *, background: Path, valid: datetime, window_hours: float,
                 out: Path) -> Path:
    """Cycle ``valid``'s 3D-Var configuration, written to ``out``, from ``template``."""

    import yaml

    from .door import _load

    cfg, _ = _load(template)
    base = template.resolve().parent
    for key in ("geometry", "pressure base"):
        if key in cfg:
            cfg[key] = _absolute(base, cfg[key])
    cov = cfg.get("covariance")
    if isinstance(cov, Mapping):
        cov = dict(cov)
        for key in ("nicas", "init"):
            if key in cov:
                cov[key] = _absolute(base, cov[key])
        if isinstance(cov.get("stddev"), str):
            cov["stddev"] = _absolute(base, cov["stddev"])
        vb = cov.get("vertical balance")
        if isinstance(vb, Mapping):
            cov["vertical balance"] = {**vb, **{k: _absolute(base, vb[k]) for k in ("sampling", "vbal") if k in vb}}
        cfg["covariance"] = cov
    observations = []
    for ob in cfg.get("observations") or ():
        if not isinstance(ob, Mapping):
            raise VarCycleRefusal("the configuration's observations are not mappings")
        ob = dict(ob)
        if isinstance(ob.get("file"), str):
            ob["file"] = _absolute(base, valid.strftime(ob["file"]))
        observations.append(ob)
    cfg["observations"] = observations
    half = timedelta(hours=window_hours / 2.0)
    cfg["window"] = {"begin": _iso(valid - half), "end": _iso(valid + half)}
    cfg["background"] = str(Path(background).absolute())
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def valid_file(folder: Path, pattern: str, valid: datetime) -> Path:
    """The one file in ``folder`` matching ``pattern`` whose xtime is ``valid``."""

    from netCDF4 import Dataset

    from woof.hex.analysis_bundle import _xtime

    want = valid.strftime(TIME)
    found = []
    for path in sorted(folder.glob(pattern)):
        with Dataset(path) as ds:
            if "xtime" in ds.variables and _xtime(ds)[:19] == want:
                found.append(path)
    if len(found) != 1:
        raise VarCycleRefusal(f"{folder}: {len(found)} files {pattern} valid at {want} (expected one)")
    return found[0]


class VarCycle:
    """The steps of one ``woof hex var-cycle`` request, run in order by :meth:`run`."""

    def __init__(self, arguments: argparse.Namespace, runner: Runner | None = None):
        a = arguments
        self.a = a
        self.runner = runner or _run_woof_hex
        self.out = Path(a.out).absolute()
        self.config = Path(a.config).absolute()
        if a.route not in ROUTES:
            raise VarCycleRefusal(f"--route {a.route!r} ({' or '.join(ROUTES)})")
        if a.cycles < 1:
            raise VarCycleRefusal("--cycles: at least one analysis")
        if not 0 < a.cycle_hours < float("inf"):
            raise VarCycleRefusal("--cycle-hours must be positive")
        try:
            self.t0 = datetime.strptime(a.start_time, TIME)
        except ValueError:
            raise VarCycleRefusal(f"--start-time {a.start_time!r} is not YYYY-MM-DD_HH:MM:SS") from None
        self.first = float(a.first_leg_hours if a.first_leg_hours is not None else a.cycle_hours)
        for flag, hours in (("--cycle-hours", a.cycle_hours), ("--first-leg-hours", self.first)):
            if not 0 < hours < float("inf") or hours * 3600 != int(hours * 3600):
                raise VarCycleRefusal(f"{flag} must be a positive whole number of seconds")
            if a.route == "restart" and hours != int(hours):
                raise VarCycleRefusal(f"--route restart: {flag} must be whole hours (checkpoint.fHHH.pkl)")
        self.history_minutes = float(a.history_every_minutes if a.history_every_minutes is not None
                                     else a.cycle_hours * 60.0)
        if self.history_minutes <= 0 or any((h * 60.0) % self.history_minutes for h in (a.cycle_hours, self.first)):
            raise VarCycleRefusal("--history-every-minutes must divide the cycle and the first leg (each cycle "
                                  "time is a frame)")
        if a.route == "iau":
            if a.iau_window is None or not 0 < a.iau_window <= a.cycle_hours * 3600:
                raise VarCycleRefusal("--route iau needs --iau-window S, 0 < S <= the cycle")
        elif a.iau_window is not None:
            raise VarCycleRefusal("--iau-window acts on the iau route; the restart route inserts the analysis "
                                  "at the restart")
        self.window_hours = float(a.window_hours if a.window_hours is not None else a.cycle_hours)
        if self.window_hours <= 0:
            raise VarCycleRefusal("--window-hours must be positive")
        self.extra = shlex.split(a.forecast_args or "")
        # exact names, and the abbreviations argparse would expand to one of them
        named = sorted({f.split("=", 1)[0] for f in self.extra if f.startswith("--")
                        and any(d.startswith(f.split("=", 1)[0]) for d in DRIVER_FLAGS)})

        if named:
            raise VarCycleRefusal(f"--forecast-args names {named}, which the driver sets per leg")
        if "--jedi-background" not in self.extra:
            self.extra.append("--jedi-background")
        for flag, value in (("--init", a.init), ("--grid", a.grid), ("--static", a.static), ("config", a.config)):
            if not Path(value).is_file():
                raise VarCycleRefusal(f"{flag}: {value} does not exist")
        from .door import _load

        self.config_sha256 = _load(self.config)[1]
        self.receipt_path = self.out / "var-cycle.json"
        self.done: dict[str, Any] = {}
        if a.resume:
            if not self.receipt_path.is_file():
                raise VarCycleRefusal(f"--resume: {self.receipt_path} does not exist")
            old = json.loads(self.receipt_path.read_text(encoding="utf-8"))
            if old.get("request") != self.request():
                raise VarCycleRefusal("--resume: the request differs from the receipt's; resume the same request")
            self.done = {s["name"]: s for s in old.get("steps", ()) if s.get("rc") == 0}
        elif self.out.exists() and any(self.out.iterdir()):
            raise VarCycleRefusal(f"--out {self.out} exists and is not empty (--resume continues a cycle)")
        self.steps: list[dict[str, Any]] = [s for s in self.done.values()]

    # -- the request, as the receipt records it -------------------------------------------------------
    def request(self) -> dict[str, Any]:
        a = self.a
        return {"config": str(self.config), "config_sha256": self.config_sha256, "route": a.route, "cycles": int(a.cycles),
                "cycle_hours": float(a.cycle_hours), "first_leg_hours": self.first, "start_time": a.start_time, "init": str(Path(a.init).absolute()),
                "mesh": a.mesh, "grid": str(Path(a.grid).absolute()), "static": str(Path(a.static).absolute()),
                "physics_suite": a.physics_suite, "mode": a.mode, "window_hours": self.window_hours,
                "iau_window": a.iau_window, "history_every_minutes": self.history_minutes,
                "forecast_args": self.extra}

    def _write(self, status: str) -> None:
        self.receipt_path.write_text(json.dumps({"schema": SCHEMA, "status": status, "request": self.request(),
                                                 "steps": self.steps}, indent=2, sort_keys=False) + "\n",
                                     encoding="utf-8")

    def _step(self, name: str, kind: str, argv: Sequence[str], outputs: Sequence[Path] = (),
              **record: Any) -> dict[str, Any]:
        if name in self.done:
            return self.done[name]
        for path in outputs:  # a step that did not finish left these; each step writes into fresh folders
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        log = self.out / "logs" / f"{name}.log"
        started = datetime.now()
        print(f"woof hex var-cycle: {name}: woof hex {shlex.join(argv)}", flush=True)
        rc = self.runner(list(argv), log)
        step = {"name": name, "kind": kind, "argv": list(argv), "rc": int(rc), "log": str(log),
                "seconds": round((datetime.now() - started).total_seconds(), 1), **record}
        self.steps.append(step)
        self._write("running" if rc == 0 else "failed")
        if rc != 0:
            raise VarCycleRefusal(f"{name} failed (rc {rc}); see {log}")
        return step

    # -- the legs -----------------------------------------------------------------------------------
    def leg_dir(self, k: int) -> Path:
        return self.out / f"fc{k:02d}"

    def _mesh_args(self) -> list[str]:
        a = self.a
        return ["--mesh", a.mesh, "--grid", str(Path(a.grid).absolute()), "--static", str(Path(a.static).absolute())]

    def forecast_argv(self, k: int) -> list[str]:
        """Leg ``k``'s forecast: leg 0 from --init; leg k > 0 from cycle k's bundle."""

        a, H = self.a, float(self.a.cycle_hours)
        argv = ["forecast", *self._mesh_args(), "--history-every-minutes", _hours(self.history_minutes)]
        if a.physics_suite:
            argv += ["--physics-suite", a.physics_suite]
        if a.route == "restart":
            argv += ["--init", str(Path(a.init).absolute()), "--start-time", a.start_time,
                     "--hours", _hours(self.lead(k + 1)), "--checkpoint-hours", _hours(self.lead(k + 1))]
            if k > 0:
                argv += ["--restart-from", str(self.leg_dir(k - 1) / f"checkpoint.f{int(self.lead(k)):03d}.pkl"),
                         "--analysis", str(self.out / f"an{k:02d}")]
        elif k == 0:
            argv += ["--init", str(Path(a.init).absolute()), "--start-time", a.start_time, "--hours", _hours(self.first)]
        else:
            argv += ["--analysis", str(self.out / f"an{k:02d}"), "--hours", _hours(H)]
        return [*argv, *self.extra, "--out", str(self.leg_dir(k))]

    def leg_init(self, k: int) -> Path:
        """The init leg ``k`` started from (the iau route's init-form template at its end)."""

        if k == 0:
            return Path(self.a.init).absolute()
        return self.out / f"fc{k:02d}.analysis-work" / "background.nc"

    def lead(self, k: int) -> float:
        """Hours from --start-time to cycle ``k``'s analysis (the end of leg k-1)."""

        return 0.0 if k == 0 else self.first + (k - 1) * float(self.a.cycle_hours)

    def valid(self, k: int) -> datetime:
        return self.t0 + timedelta(hours=self.lead(k))

    def analyse(self, k: int) -> None:
        """Cycle ``k`` (k >= 1): the 3D-Var on leg k-1's background at its end, and the bundle."""

        a = self.a
        valid = self.valid(k)
        leg = self.leg_dir(k - 1)
        background = valid_file(leg, "mpasout.*.nc", valid)
        config = cycle_config(self.config, background=background, valid=valid, window_hours=self.window_hours,
                              out=self.out / f"var{k:02d}.yaml")
        var, bundle = self.out / f"var{k:02d}", self.out / f"an{k:02d}"
        argv = ["var", str(config), "--out", str(var), "--bundle", str(bundle), "--mesh-id", a.mesh,
                "--grid", str(Path(a.grid).absolute()), "--static", str(Path(a.static).absolute()),
                *(["--physics-suite", a.physics_suite] if a.physics_suite else [])]
        if a.mode:
            argv += ["--mode", a.mode]
        record: dict[str, Any] = {"valid": valid.strftime(TIME), "background": str(background)}
        if a.route == "iau":
            name = f"init-form{k:02d}"
            bg = self.out / f"var{k:02d}.bg.init.nc"
            if name not in self.done:
                from .initform import init_form_background

                history = leg / f"history.{valid.strftime('%Y-%m-%d_%H.%M.%S')}.nc"
                if not history.is_file():
                    raise VarCycleRefusal(f"{history} is missing: the leg wrote no history frame at the cycle time")
                bg.unlink(missing_ok=True)
                report = init_form_background(init=self.leg_init(k - 1), history=history, grid=Path(a.grid),
                                              valid_time=valid, out=bg)
                self.steps.append({"name": name, "kind": "init-form", "rc": 0, "out": str(bg),
                                   "template": str(self.leg_init(k - 1)), "history": str(history),
                                   "not_carried": [r["field"] for r in report["not_carried"]]})
                self._write("running")
            argv += ["--iau-window", repr(float(a.iau_window)), "--iau-background", str(bg)]
            record["iau_background"] = str(bg)
        step = self._step(f"var{k:02d}", "var", argv, outputs=(var, bundle), config=str(config), **record)
        if "final_j" not in step and (var / "receipt.json").is_file():
            final = json.loads((var / "receipt.json").read_text(encoding="utf-8"))["final"]
            step.update(final_j=final["j"], final_jo=final["jo"], nobs=final["nobs"])
            self._write("running")

    def prune(self, k: int) -> None:
        """Once leg ``k`` has finished: delete leg k-1's checkpoints and door work, and cycle k's bundle and
        init-form background.  Leg k's own (its checkpoint, its init) are what cycle k+1 reads."""

        gone = []
        targets = [*self.leg_dir(k - 1).glob("checkpoint.*.pkl"), self.out / f"an{k:02d}",
                   self.out / f"var{k:02d}.bg.init.nc", self.out / f"fc{k - 1:02d}.analysis-work"]
        for path in targets:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            else:
                continue
            gone.append(str(path))
        if gone:
            self.steps.append({"name": f"prune{k:02d}", "kind": "prune", "rc": 0, "removed": gone})
            self._write("running")

    def run(self) -> dict[str, Any]:
        self.out.mkdir(parents=True, exist_ok=True)
        self._write("running")
        self._step("fc00", "forecast", self.forecast_argv(0), outputs=(self.leg_dir(0),))
        for k in range(1, int(self.a.cycles) + 1):
            self.analyse(k)
            work = self.out / f"fc{k:02d}.analysis-work"
            self._step(f"fc{k:02d}", "forecast", self.forecast_argv(k), outputs=(self.leg_dir(k), work),
                       valid=self.valid(k).strftime(TIME))
            if self.a.prune:
                self.prune(k)
        self._write("done")
        return json.loads(self.receipt_path.read_text(encoding="utf-8"))


def run_var_cycle(arguments: argparse.Namespace, runner: Runner | None = None) -> int:
    try:
        receipt = VarCycle(arguments, runner).run()
    except (VarCycleRefusal, OSError, ValueError, KeyError) as error:
        print(f"woof hex var-cycle: {error}", file=sys.stderr)
        return 2
    steps = [s for s in receipt["steps"] if s["kind"] == "var"]
    print(f"woof hex var-cycle: {len(steps)} analyses, {sum(s['kind'] == 'forecast' for s in receipt['steps'])} legs; "
          f"receipt {Path(arguments.out) / 'var-cycle.json'}")
    return 0


def add_var_cycle_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "var-cycle", help="cycle hex 3D-Var with the hex forecast (restart or IAU route)",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="the 3D-Var YAML configuration (a template; see above)")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    parser.add_argument("--route", choices=ROUTES, required=True,
                        help="restart: DA-cycling restarts of one run; iau: cold-start legs with IAU")
    parser.add_argument("--init", type=Path, required=True, help="the first leg's init (init-form)")
    parser.add_argument("--start-time", required=True, metavar="YYYY-MM-DD_HH:MM:SS")
    parser.add_argument("--cycles", type=int, required=True, help="analyses (legs = cycles + 1)")
    parser.add_argument("--cycle-hours", type=float, required=True, metavar="H")
    parser.add_argument("--mesh", required=True, help="the registered mesh row (also the bundles' mesh id)")
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--static", type=Path, required=True)
    parser.add_argument("--physics-suite", default=None,
                        help="passed to every leg and recorded in each bundle (without it each leg takes the "
                             "forecast door's suite and the bundles carry woof hex var's default label)")
    parser.add_argument("--mode", choices=("correct", "exact"), default=None,
                        help="the 3D-Var mode (default: the configuration's); the forecast's is in --forecast-args")
    parser.add_argument("--first-leg-hours", type=float, default=None, metavar="H",
                        help="the first leg's length, from --start-time to the first analysis (default: one "
                             "cycle); a longer one starts the cycle from an older analysis")
    parser.add_argument("--window-hours", type=float, default=None, metavar="H",
                        help="observation window, centred on each cycle time (default: one cycle)")
    parser.add_argument("--iau-window", type=float, default=None, metavar="S",
                        help="--route iau: the increment enters over S seconds from the cycle time")
    parser.add_argument("--history-every-minutes", type=float, default=None, metavar="M",
                        help="every leg's history interval; must divide the cycle (default: one cycle)")
    parser.add_argument("--forecast-args", default=None, metavar="'FLAGS'",
                        help="more forecast flags for every leg, one shell-quoted string written with '=' "
                             "(--forecast-args='--no-products --physics-mode exact'); --jedi-background is "
                             "always on")
    parser.add_argument("--resume", action="store_true", help="continue a cycle from its var-cycle.json")
    parser.add_argument("--prune", action="store_true",
                        help="delete each finished cycle's checkpoints, bundle and door work")
    parser.set_defaults(handler=run_var_cycle)
