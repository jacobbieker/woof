"""``woof hex var``: hex 3D-Var (MPAS-JEDI's incremental 3D-Var, DRPCG) from a YAML configuration.

The configuration (relative paths are taken from the configuration's folder)::

    window: {begin: '2018-04-14T21:00:00Z', end: '2018-04-15T03:00:00Z'}
    geometry: x1.2562.invariant.nc          # grid / static / init file with zgrid
    background: mpasout.2018-04-15_00.00.00.nc
    pressure base: x1.2562.invariant.nc     # optional: where pressure_base lives, if not in the background
    mode: correct                           # or exact (MPAS-JEDI word parity)
    covariance:
      kind: nicas                           # BUMP NICAS read from its local file (MPAS-JEDI parity;
                                            # the bump opt-in, WOOF_ENABLE_BUMP=1)
      nicas: bump/mpas_bumpcov_nicas_local_000001-000001.nc
      stddev: bump/mpas.stddev.2018-04-15_00.00.00.nc
      vertical balance:                     # optional BUMP_VerticalBalance outer block
        sampling: bump/mpas_vbal_sampling_local_000001-000001.nc
        vbal: bump/mpas_vbal_vbal_local_000001-000001.nc
        blocks: [[air_temperature, eastward_wind]]   # (balanced, unbalanced) pairs
        outside: true                       # [StdDev, VerticalBalance] (K Sigma C Sigma K^T)
      # kind: rda                           # WOOF-RDA MultiScaleMpasB on the GPU (production)
      # init: x1.2562.init.nc ; stddev: {air_temperature: 1.0, ...} or a control-stream file ;
      # options: {...}                      # MultiScaleMpasB keyword arguments
      # normalise: {samples: 256, seed: 0}  # default: unit-diagonal correlation (stddev is sigma);
                                            # normalise: false is the un-normalised B before 2026-12-17
      # synoptic: {weight: 0.5}             # opt-in (needs normalise): RDA's 240 km synoptic block
      # kind: mpas static                   # MPAS-JEDI's MPASstatic (the FGAT ctests): B = identity, or
      # var scaling: {air_temperature: 0.25}  # each named variable times its magnitude
    # cost type: 3dfgat                       # opt-in: 3dvar (default), 3dfgat or 4dfgat (woof.hex.var.fgat)
    # tstep: 2700                             # FGAT slot spacing in seconds (or an ISO duration, PT45M)
    # slot backgrounds: [bg.t0.nc, ...]       # FGAT: one file per slot, window start to end, begin and end
    #                                         # included; background defaults to the anchor slot (3dfgat: the
    #                                         # window midpoint, 4dfgat: the start)
    observations:
    - name: Radiosonde
      file: obs/sondes_obs_2018041500_m.nc4
      simulated variables: [airTemperature, windEastward, windNorthward, specificHumidity]
      obs operator: {name: VertInterp}
      linear obs operator: null             # optional
      obs filters:                          # optional: UFO filters (woof.hex.var.filters, H2c)
      - {filter: PreQC, maxvalue: 3}
      - {filter: Background Check, apply at iterations: '0,1,2', threshold: 3}
      varqc: {huber: 3.0}                   # optional, opt-in: Huber VarQC (woof's)
    outer loops:
    - {ninner: 10, gradient norm reduction: 1e-10}
    - {ninner: 10, gradient norm reduction: 1e-10}

It writes, in ``--out``: ``analysis.nc`` (the background with the analysed MPAS fields
rewritten), ``increment.loop<k>.nc`` per outer loop (MPAS-JEDI's control-stream increment) and
``receipt.json`` (the nonlinear and quadratic costs of every loop).  With ``--bundle DIR`` the
analysis also goes into an analysis bundle: form ``init`` when the background is an init file,
``mpasout`` otherwise (the bundle's copy then takes zgrid from the geometry, which the manifest
names the vertical grid by).

FGAT compares each observation with the slot state valid nearest its time.  3dfgat's analysis is
valid at the window midpoint and uses one outer loop's trajectory (later loops are 3D-Var there);
4dfgat's is valid at the window start, the identity linear model carrying it to every slot.  MPAS-JEDI
reruns MPAS between 4dfgat's outer loops; this door has no model, so the trajectory after the first
loop is each slot background plus the increments through ``add_incr`` (the first loop is exact either
way).  Without ``cost type`` nothing changes: the 3D-Var above.

Without ``obs filters`` no QC runs: every observation with a value, an error and an H(x) enters
Jo.  The receipt records each obs space's QC flag counts after the final evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any


class VarConfigRefusal(ValueError):
    """A ``woof hex var`` configuration this door does not run."""


def _path(base: Path, value: Any, key: str) -> Path:
    if not isinstance(value, str) or not value:
        raise VarConfigRefusal(f"{key}: expected a file path")
    p = Path(value).expanduser()
    p = p if p.is_absolute() else base / p
    if not p.exists():
        raise VarConfigRefusal(f"{key}: {p} does not exist")
    return p


def _seconds(begin: str, end: str) -> float:
    def parse(s: str) -> datetime:
        try:
            t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        except ValueError as exc:
            raise VarConfigRefusal(f"window: {s!r} is not an ISO 8601 time") from exc
        if t.tzinfo is None:
            raise VarConfigRefusal(f"window: {s!r} has no time zone (write it as ...Z)")
        return t

    return (parse(end) - parse(begin)).total_seconds()


def _duration(value: Any, key: str) -> int:
    """Whole seconds from a number or an ISO 8601 time duration (PT45M, PT1H30M, PT90S)."""

    import re

    if isinstance(value, bool):
        raise VarConfigRefusal(f"{key}: {value!r} is not a duration")
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", str(value))
        if not m or not any(m.groups()):
            raise VarConfigRefusal(f"{key}: {value!r} is not seconds or an ISO 8601 duration")
        d, h, mi, sec = (int(g or 0) for g in m.groups())
        seconds = float(((d * 24 + h) * 60 + mi) * 60 + sec)
    if seconds <= 0 or seconds != int(seconds):
        raise VarConfigRefusal(f"{key}: {value!r} is not a positive whole number of seconds")
    return int(seconds)


def _load(config: Path) -> tuple[dict[str, Any], str]:
    """The configuration as a mapping, and the SHA-256 of its bytes."""

    import yaml

    try:
        raw = config.read_bytes()
        cfg = yaml.safe_load(raw.decode("utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise VarConfigRefusal(f"{config}: cannot read the configuration ({exc})") from exc
    if not isinstance(cfg, dict):
        raise VarConfigRefusal(f"{config}: the configuration is not a mapping")
    return cfg, hashlib.sha256(raw).hexdigest()


def _empty_dir(path: Path, flag: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise VarConfigRefusal(f"{flag}: {path} exists and is not an empty directory")


def build_covariance(cfg: Mapping[str, Any], base: Path, geom, variables, mode: str = "correct"):
    """The :class:`~woof.hex.var.bmatrix.HexB` a ``covariance`` block names."""

    from . import bmatrix as bm

    if not isinstance(cfg, Mapping):
        raise VarConfigRefusal("covariance: expected a mapping")
    kind = cfg.get("kind", "nicas")
    if kind == "nicas":
        bump = bm.bump()  # the opt-in refuses before any file is looked at
        vbal = None
        vb = cfg.get("vertical balance")
        outside = True
        if vb:
            import numpy as np

            if not isinstance(vb, Mapping):
                raise VarConfigRefusal("vertical balance: expected a mapping")
            blocks = [tuple(b) for b in vb.get("blocks", ())]
            if not blocks or any(len(b) != 2 for b in blocks):
                raise VarConfigRefusal("vertical balance: blocks are (balanced, unbalanced) pairs")
            unknown = sorted({n for b in blocks for n in b} - set(variables))
            if unknown:
                raise VarConfigRefusal(f"vertical balance: {unknown} are not analysis variables")
            outside = vb.get("outside", True)
            if not isinstance(outside, bool):
                raise VarConfigRefusal("vertical balance: outside is true or false")
            vbal = bump.VerticalBalance(_path(base, vb.get("sampling"), "vertical balance: sampling"),
                                   _path(base, vb.get("vbal"), "vertical balance: vbal"),
                                   np.asarray(geom["lonCell"]), np.asarray(geom["latCell"]), blocks,
                                   interpolation=vb.get("interpolation", "si"),
                                   averaging_length_scale=float(vb.get("averaging length-scale", 0.0)))
        return bm.NicasB.from_files(_path(base, cfg.get("nicas"), "covariance: nicas"),
                                    _path(base, cfg.get("stddev"), "covariance: stddev"), vbal=vbal,
                                    variables=variables, vbal_outside=outside)
    if kind == "rda":
        stddev = cfg.get("stddev")
        if isinstance(stddev, str):
            from .increment_io import read_analysis_increment

            stddev = read_analysis_increment(_path(base, stddev, "covariance: stddev"), variables)
        options = dict(cfg.get("options") or {})
        clash = sorted({"normalise", "synoptic", "stddev"} & set(options))
        if clash:
            raise VarConfigRefusal(f"covariance: {clash} go in the covariance block, not in options")
        return bm.RdaB(_path(base, cfg.get("init"), "covariance: init"), variables, stddev=stddev,
                       normalise=cfg.get("normalise"), synoptic=cfg.get("synoptic"), **options)
    if kind == "mpas static":
        stray = sorted(set(cfg) - {"kind", "var scaling"})
        if stray:
            raise VarConfigRefusal(f"covariance: kind mpas static takes only var scaling, not {stray}")
        scaling = cfg.get("var scaling") or {}
        if not isinstance(scaling, Mapping):
            raise VarConfigRefusal("covariance: var scaling is a mapping of variable to magnitude")
        unknown = sorted(set(scaling) - set(variables))
        if unknown:
            raise VarConfigRefusal(f"covariance: var scaling names {unknown}, which are not analysis variables")
        try:
            return bm.MpasStaticB(variables, scaling, mode=mode)
        except bm.BRefusal as error:
            raise VarConfigRefusal(f"covariance: {error}") from error
    raise VarConfigRefusal(f"covariance: kind {kind!r} (nicas, rda or mpas static)")


def run_config(config: str | Path, out: str | Path, *, mode: str | None = None, log=print) -> dict[str, Any]:
    """Run the 3D-Var a configuration describes; returns the receipt it writes."""

    import numpy as np

    from . import increment_io as io
    from . import ioda
    from . import varchange as vc
    from .geometry import HexVarGeometry
    from .obs import ObsSpaceConfig
    from .threedvar import BACKGROUND_FIELDS, HexThreeDVar, analysis_fields, state_from_background

    config = Path(config)
    base = config.resolve().parent
    cfg, cfg_sha = _load(config)
    out = Path(out)
    _empty_dir(out, "--out")
    mode = mode or cfg.get("mode", "correct")
    if mode not in ("correct", "exact"):
        raise VarConfigRefusal(f"mode: {mode!r} (correct or exact)")
    window = cfg.get("window") or {}
    if not isinstance(window, Mapping) or "begin" not in window or "end" not in window:
        raise VarConfigRefusal("window: give begin and end")
    begin, end = str(window["begin"]), str(window["end"])
    if _seconds(begin, end) <= 0:
        raise VarConfigRefusal("window: end must come after begin")
    geom = HexVarGeometry.from_mpas_file(_path(base, cfg.get("geometry"), "geometry"))
    cost = cfg.get("cost type", "3dvar")
    if cost not in ("3dvar", "3dfgat", "4dfgat"):
        raise VarConfigRefusal(f"cost type: {cost!r} (3dvar, 3dfgat or 4dfgat)")
    names = [n for n in BACKGROUND_FIELDS if n != "pressure_base" or "pressure base" not in cfg]

    def read_background(path: Path) -> dict:
        fields = io.read_fields(path, names, optional=("u10", "v10", *vc.HYDROMETEORS))
        if "pressure base" in cfg:
            fields.update(io.read_fields(_path(base, cfg["pressure base"], "pressure base"), ["pressure_base"]))
        return fields

    slots = trajectory = None
    if cost == "3dvar":
        stray = [k for k in ("tstep", "slot backgrounds") if k in cfg]
        if stray:
            raise VarConfigRefusal(f"{stray} belong to cost type 3dfgat or 4dfgat")
        background = _path(base, cfg.get("background"), "background")
        bg = read_background(background)
    else:
        from .fgat import FgatRefusal, Slots

        if "tstep" not in cfg:
            raise VarConfigRefusal(f"cost type {cost}: give tstep, the slot spacing")
        try:
            slots = Slots.make(begin, end, _duration(cfg["tstep"], "tstep"))
            anchor = slots.midpoint if cost == "3dfgat" else 0
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
        files = cfg.get("slot backgrounds")
        if not isinstance(files, (list, tuple)) or len(files) != slots.n:
            raise VarConfigRefusal(f"slot backgrounds: {slots.n} files are needed (one per {slots.tstep} s slot, "
                                   f"window start to end), got {files if not isinstance(files, (list, tuple)) else len(files)}")
        paths = [_path(base, f, f"slot backgrounds[{i}]") for i, f in enumerate(files)]
        trajectory = [read_background(f) for f in paths]
        background = _path(base, cfg["background"], "background") if "background" in cfg else paths[anchor]
        bg = read_background(background) if "background" in cfg else trajectory[anchor]
    variables = tuple(cfg.get("analysis variables", vc.ANALYSIS_VARIABLES))
    cov = cfg.get("covariance") or {}
    B = build_covariance(cov, base, geom, variables,
                         **({"mode": mode} if isinstance(cov, Mapping) and cov.get("kind") == "mpas static" else {}))
    spaces = []
    for i, ob in enumerate(cfg.get("observations") or ()):
        if not isinstance(ob, Mapping):
            raise VarConfigRefusal(f"observations: entry {i} is not a mapping")
        name = ob.get("name") or f"obs{i}"
        missing = [k for k in ("simulated variables", "obs operator") if not ob.get(k)]
        if missing:
            raise VarConfigRefusal(f"observations: {name}: give {missing}")
        space = ioda.read_obs_space(_path(base, ob.get("file"), f"observations: {name}: file"), begin, end,
                                    name=name)
        filters = ob.get("obs filters") or ()
        if not isinstance(filters, (list, tuple)) or not all(isinstance(f, Mapping) for f in filters):
            raise VarConfigRefusal(f"observations: {name}: obs filters is a list of mappings")
        spaces.append(ObsSpaceConfig(space, list(ob["simulated variables"]), dict(ob["obs operator"]),
                                     dict(ob["linear obs operator"]) if ob.get("linear obs operator") else None,
                                     filters=[dict(f) for f in filters], varqc=ob.get("varqc")))
    if not spaces:
        raise VarConfigRefusal("observations: none given")
    loops = cfg.get("outer loops") or [{"ninner": 10}]
    if not all(isinstance(lp, Mapping) for lp in loops):
        raise VarConfigRefusal("outer loops: each loop is a mapping (ninner, gradient norm reduction)")
    ninner = [int(lp.get("ninner", 10)) for lp in loops]
    tolerance = [float(lp.get("gradient norm reduction", 1.0e-10)) for lp in loops]

    if cost == "3dvar":
        var = HexThreeDVar(geom, bg, B, spaces, mode=mode, variables=variables)
    else:
        from .fgat import FgatRefusal, HexFGAT

        try:
            var = HexFGAT(geom, trajectory, B, spaces, slots=slots, kind=cost, background=state_from_background(bg),
                          mode=mode, variables=variables)
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
    result = var.run(ninner, tolerance=tolerance, log=log)

    out.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"config": str(config.resolve()), "config_sha256": cfg_sha, "mode": mode,
                               "window": [begin, end], "background": str(background),
                               **({"cost_type": cost, "tstep_s": slots.tstep} if slots else {}),
                               "geometry": str(_path(base, cfg.get("geometry"), "geometry")), "loops": []}
    for k, lp in enumerate(result.loops):
        inc = out / f"increment.loop{k + 1}.nc"
        io.write_analysis_increment(inc, lp.dx, n_edges=geom.n_edges)
        ev = lp.evaluation
        receipt["loops"].append({"jo": ev.jo, "nobs": ev.nobs, "jb": ev.jb, "j": ev.j,
                                 "quadratic_j": [float(c) for c in lp.solve.cost],
                                 "iterations": int(lp.solve.iterations),
                                 "norm_reduction": [float(x) for x in lp.solve.norm_reduction], "increment": inc.name})
    f = result.final
    receipt["final"] = {"jo": f.jo, "nobs": f.nobs, "jb": f.jb, "j": f.j}
    qc_counts = {}
    for sp, qc in zip(spaces, result.qc or ()):
        if qc is not None:
            flags, counts = np.unique(qc.flags, return_counts=True)
            qc_counts[sp.obs.name] = {str(int(k)): int(c) for k, c in zip(flags, counts)}
    if qc_counts:
        receipt["qc_flags"] = qc_counts
    fields = {k: np.asarray(v) for k, v in analysis_fields(result.state).items()}
    receipt["rewritten"] = io.write_analysis(background, fields, out / "analysis.nc")
    receipt["analysis"] = "analysis.nc"
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                      encoding="utf-8")
    return receipt


def _bundle(arguments: argparse.Namespace, out: Path, receipt: Mapping[str, Any]) -> None:
    import numpy as np

    from woof.hex.analysis_bundle import make_bundle

    geometry = Path(receipt["geometry"])
    static = arguments.static or geometry
    begin, end = receipt["window"]
    from netCDF4 import Dataset

    from woof.hex.analysis_bundle import INIT_FORM_REQUIRED

    analysis = out / "analysis.nc"
    with Dataset(analysis) as ds:
        names = set(ds.variables)
    if "zgrid" not in names:
        # the manifest names the vertical grid by the analysis's zgrid; an mpasout background
        # carries none, so the bundle's copy takes the geometry's (the analysed fields are untouched)
        import shutil

        with Dataset(geometry) as g:
            if "zgrid" not in g.variables:
                raise VarConfigRefusal("--bundle: neither the background nor the geometry carries zgrid")
            z = g.variables["zgrid"]
            zdims = {d: len(g.dimensions[d]) for d in z.dimensions}
            zval = np.asarray(z[:])
            ztype = z.dtype
        analysis = out / "analysis.bundle.nc"
        shutil.copyfile(out / "analysis.nc", analysis)
        with Dataset(analysis, "r+") as ds:
            for d, n in zdims.items():
                if d not in ds.dimensions:
                    ds.createDimension(d, n)
                elif len(ds.dimensions[d]) != n:
                    raise VarConfigRefusal(f"--bundle: the geometry's {d} is {n}, the analysis's "
                                           f"{len(ds.dimensions[d])}")
            ds.createVariable("zgrid", ztype, tuple(zdims))[:] = zval
        names.add("zgrid")
    form = "init" if set(INIT_FORM_REQUIRED) <= names else "mpasout"
    iau: dict[str, Any] = {}
    window = getattr(arguments, "iau_window", None)
    if window is not None:
        background = Path(receipt["background"])
        if form == "init":
            if arguments.iau_background is not None:
                raise VarConfigRefusal("--iau-background: the background is init-form already, and it is the "
                                       "IAU background")
            iau = {"background": background}
        else:
            if arguments.iau_background is None:
                raise VarConfigRefusal("--iau-window: an mpasout background needs --iau-background, its state in "
                                       "init form (woof.hex.var.initform.init_form_background)")
            from .initform import init_form_analysis

            analysis = out / "analysis.init.nc"
            made = init_form_analysis(template=arguments.iau_background, background=background,
                                      analysis=out / "analysis.nc", out=analysis)
            form = "init"
            iau = {"background": Path(arguments.iau_background), "init_form": made}
    make_bundle(arguments.bundle, analysis=analysis, grid=arguments.grid or geometry, static=static,
                mesh_id=arguments.mesh_id or geometry.stem, static_builder=arguments.static_builder,
                physics_suite=arguments.physics_suite, physics_mode=receipt["mode"], kind="control", members=1,
                recipe_id="hex-" + receipt.get("cost_type", "3dvar"), recipe_sha256=receipt["config_sha256"], cycles=1, window=_seconds(begin, end),
                producer="woof hex var", form=form, background=iau.get("background"), iau_window_s=window,
                notes={"3dvar": {"final_j": receipt["final"]["j"], "loops": len(receipt["loops"]),
                                 **({"init_form": iau["init_form"]} if "init_form" in iau else {})}})


def run_var(arguments: argparse.Namespace) -> int:
    import sys

    out = Path(arguments.out)
    try:
        if arguments.bundle is not None:  # what the bundle needs is checked before the minimisation
            _empty_dir(Path(arguments.bundle), "--bundle")
            if arguments.iau_background is not None and arguments.iau_window is None:
                raise VarConfigRefusal("--iau-background without --iau-window: give the window the increment enters over")
            if arguments.iau_window is not None and not 0 < arguments.iau_window < float("inf"):
                raise VarConfigRefusal(f"--iau-window: {arguments.iau_window} s is not a positive window")
            for flag, value in (("--grid", arguments.grid), ("--static", arguments.static),
                                ("--iau-background", arguments.iau_background)):
                if value is not None and not Path(value).is_file():
                    raise VarConfigRefusal(f"{flag}: {value} does not exist")
        elif arguments.iau_window is not None or arguments.iau_background is not None:
            raise VarConfigRefusal("--iau-window and --iau-background shape the bundle's increment: give --bundle")
        receipt = run_config(arguments.config, out, mode=arguments.mode)
    except (VarConfigRefusal, ValueError, KeyError, OSError) as error:
        print(f"woof hex var: {error}", file=sys.stderr)
        return 2
    if arguments.bundle is not None:
        try:
            _bundle(arguments, out, receipt)
        except (VarConfigRefusal, ValueError, KeyError, OSError) as error:
            print(f"woof hex var: the analysis is in {out}, but the bundle was not written: {error}",
                  file=sys.stderr)
            return 2
        finally:
            for name in ("analysis.bundle.nc", "analysis.init.nc", "analysis.init.nc.partial"):
                (out / name).unlink(missing_ok=True)
    print(f"woof hex var: analysis {Path(arguments.out) / 'analysis.nc'}; final J {receipt['final']['j']!r}")
    return 0


def add_var_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "var", help="hex 3D-Var (MPAS-JEDI's incremental 3D-Var, DRPCG) from a YAML configuration",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="the 3D-Var YAML configuration")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR",
                        help="analysis.nc, the per-loop increments and receipt.json go here")
    parser.add_argument("--mode", choices=("correct", "exact"), default=None,
                        help="overrides the configuration's mode (exact: MPAS-JEDI word parity)")
    parser.add_argument("--bundle", type=Path, default=None, metavar="DIR",
                        help="also write an analysis bundle here")
    parser.add_argument("--mesh-id", default=None, help="bundle mesh id (default: the geometry file's stem)")
    parser.add_argument("--grid", type=Path, default=None, help="bundle grid file (default: the geometry)")
    parser.add_argument("--static", type=Path, default=None, help="bundle static file (default: the geometry)")
    parser.add_argument("--static-builder", default="given", help="bundle static builder (default: given)")
    parser.add_argument("--physics-suite", default="mesoscale_reference",
                        help="bundle physics suite (default: mesoscale_reference)")
    parser.add_argument("--iau-window", type=float, default=None, metavar="S",
                        help="with --bundle: also write increment.nc (analysis minus background) to enter over "
                             "S seconds of IAU (woof hex forecast --analysis, --iau on)")
    parser.add_argument("--iau-background", type=Path, default=None, metavar="NC",
                        help="with --iau-window and an mpasout background: the same state in init form "
                             "(woof.hex.var.initform.init_form_background); the bundle's analysis is then "
                             "that file with the analysed fields rewritten")
    parser.set_defaults(handler=run_var)
