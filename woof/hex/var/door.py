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
    # cost type: 3dfgat                       # opt-in: 3dvar (default), 3dfgat, 4dfgat (woof.hex.var.fgat) or 4denvar
    #                                         # or 4dvar (woof.hex.var.var4d; window model: {dt: 600}; CUDA)
    # tstep: 2700                             # FGAT slot spacing in seconds (or an ISO duration, PT45M)
    # slot backgrounds: [bg.t0.nc, ...]       # FGAT: one file per slot, window start to end, begin and end
    #                                         # included; background defaults to the anchor slot (3dfgat: the
    #                                         # window midpoint, 4dfgat: the start)
    # 10 m winds: {roughness: 0.1}            # opt-in: a background without u10/v10 gets the lowest level's
    #                                         # wind on a neutral profile (metres, or znt: the background's)
    # linearisation: full                     # opt-in: ufo (default, UFO's linear operators) or full, the
    #                                         # derivative of the nonlinear H(x) (woof.hex.var.fulltl)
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

Ensemble and hybrid covariances (opt-in; MPAS-JEDI's ``covariance model: ensemble|hybrid``), 3DEnVar under
``cost type: 3dvar`` and 4DEnVar under ``cost type: 4denvar``::

    covariance:
      kind: ensemble                        # OOPS EnsembleCovariance (the MPAS-JEDI parity form)
      members:                              # >= 2; a 4D run reads each at every slot time (the template)
      - {filename: ens/mem01/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}   # 3D: the window midpoint's date
      - {filename: ens/mem02/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}   # or a list: one file per slot
      localization: {kind: nicas, nicas: bump/mpas_bumploc_nicas_local_000001-000001.nc}   # optional; bump opt-in
      # inflation value: 1.0
      # kind: rda ensemble                  # WOOF-RDA HybridEnsembleB on the GPU (production):
      #   members: [...] ; options: {n_loc_nodes: 320, L_h_km: 1000.0, L_v_levels: 6.0}
      # kind: hybrid                        # OOPS HybridCovariance, weight: {value: w} per component
      #   components:                       # any covariance kind; a static 3D B is duplicated in time in 4D
      #   - {covariance: {kind: nicas, ...}, weight: {value: 0.5}}
      #   - {covariance: {kind: ensemble, ...}, weight: {value: 0.5}}
      # kind: rda hybrid                    # (1 - beta_ens) RdaB + beta_ens RdaEnsembleB
      #   static: {init: ..., stddev: ...}  ; ensemble: {members: [...]} ; beta_ens: 0.5
    # cost type: 4denvar                    # needs subwindow (seconds or PT3H; not tstep) and slot backgrounds,
    # subwindow: PT3H                       # one per slot, window start to end inclusive; no background key

4denvar writes ``increment.loop<k>.slot<t>.nc`` and ``analysis.slot<t>.nc`` per slot; ``analysis.nc`` is the
midpoint slot's (the first when the midpoint is no slot) and is what ``--bundle`` takes.  Without these keys
nothing changes.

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


def _starts_at(path: Path, begin: str) -> None:
    """Refuse a 4D-Var background that says it is not valid at the window's start (its forecast would be mistimed)."""

    from datetime import timezone

    from netCDF4 import Dataset

    from ..analysis_bundle import _xtime

    def utc(text: str) -> datetime:
        t = datetime.fromisoformat(text.replace("_", "T").replace("Z", "+00:00"))
        return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)

    with Dataset(path) as ds:
        got = _xtime(ds)[:19].strip() if "xtime" in ds.variables else None
    if not got:
        print(f"woof hex var: cost type 4dvar: {path} has no xtime; taken as valid at the window's start, {begin}", flush=True)
    elif utc(got) != utc(begin):
        raise VarConfigRefusal(f"cost type 4dvar: the background is valid at {got}, the window starts at {begin}")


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


ENSEMBLE_KINDS = ("ensemble", "rda ensemble", "hybrid", "rda hybrid")


class _EnsembleContext:
    """What an ensemble or hybrid ``covariance`` needs of its run: 3D (one member state at ``date``) or
    4D (one per slot time, ``n_slots`` of them), and the run's mode."""

    def __init__(self, mode: str, date: int, times=None) -> None:
        self.mode, self.date = mode, int(date)
        self.times = None if times is None else [int(t) for t in times]

    @property
    def four_d(self) -> bool:
        return self.times is not None

    @property
    def n_slots(self) -> int:
        return len(self.times)


def _expand(template: str, epoch: int) -> str:
    """MPAS-JEDI's ``$Y-$M-$D_$h.$m.$s`` date template in a file name."""

    from datetime import timezone

    t = datetime.fromtimestamp(epoch, tz=timezone.utc)
    for key, value in (("$Y", f"{t.year:04d}"), ("$M", f"{t.month:02d}"), ("$D", f"{t.day:02d}"),
                       ("$h", f"{t.hour:02d}"), ("$m", f"{t.minute:02d}"), ("$s", f"{t.second:02d}")):
        template = template.replace(key, value)
    return template


def _no_stray(cfg: Mapping[str, Any], allowed, where: str) -> None:
    stray = sorted(set(cfg) - set(allowed))
    if stray:
        raise VarConfigRefusal(f"{where}: {stray} is not a key of this covariance (takes {sorted(allowed)})")


def _read_members(cfg: Mapping[str, Any], base: Path, variables, ctx: _EnsembleContext, where: str):
    """The ensemble's member states: ``members: [{filename: ens/mem01/EnsForCov.$Y-$M-$D_$h.$m.$s.nc}, ...]``.
    A 4D run reads each member at every slot time (the template), or from ``filename`` as a list of one
    file per slot."""

    from . import ensemble as ens

    members = cfg.get("members")
    if not isinstance(members, (list, tuple)) or len(members) < 2:
        raise VarConfigRefusal(f"{where}: members is a list of at least 2 members (each {{filename: ...}})")
    out = []
    for i, m in enumerate(members):
        if isinstance(m, Mapping):
            _no_stray(m, ("filename",), f"{where}: members[{i}]")
            spec = m.get("filename")
        else:
            spec = m
        if isinstance(spec, (list, tuple)):
            if not ctx.four_d or len(spec) != ctx.n_slots:
                raise VarConfigRefusal(f"{where}: members[{i}]: a list of files is one per slot of a 4D run "
                                       f"({ctx.n_slots if ctx.four_d else 'no'} slots here)")
            names = [str(f) for f in spec]
        elif isinstance(spec, str) and spec:
            names = [_expand(spec, t) for t in ctx.times] if ctx.four_d else [_expand(spec, ctx.date)]
        else:
            raise VarConfigRefusal(f"{where}: members[{i}]: give a filename")
        states = [ens.read_member(_path(base, f, f"{where}: members[{i}]"), variables) for f in names]
        out.append(states if ctx.four_d else states[0])
    return out


def _localization(cfg: Any, base: Path, variables, where: str):
    from . import bmatrix as bm
    from . import ensemble as ens

    if cfg is None:
        return None
    if not isinstance(cfg, Mapping):
        raise VarConfigRefusal(f"{where}: localization is a mapping")
    _no_stray(cfg, ("kind", "nicas"), f"{where}: localization")
    if cfg.get("kind", "nicas") != "nicas":
        raise VarConfigRefusal(f"{where}: localization kind {cfg['kind']!r} (nicas: BUMP NICAS, multivariate duplicated)")
    bm.bump()  # the opt-in refuses before any file is looked at
    return ens.NicasLocalization.from_file(_path(base, cfg.get("nicas"), f"{where}: localization: nicas"), variables)


def _weight(value: Any, where: str) -> float:
    if isinstance(value, Mapping):
        if "increment" in value:
            raise VarConfigRefusal(f"{where}: weight: increment (field weights) is not ported; use weight: {{value: w}}")
        _no_stray(value, ("value",), f"{where}: weight")
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) < float("inf"):
        raise VarConfigRefusal(f"{where}: weight is a finite non-negative number ({{value: 0.5}})")
    return float(value)


def _build_ensemble_family(cfg: Mapping[str, Any], base: Path, geom, variables, mode: str, ctx: _EnsembleContext):
    from . import bmatrix as bm
    from . import ensemble as ens
    from . import hybrid as hy

    kind = cfg["kind"]
    where = f"covariance: kind {kind}"
    try:
        if kind == "ensemble":
            _no_stray(cfg, ("kind", "members", "localization", "inflation value"), where)
            inflation = cfg.get("inflation value")
            if inflation is not None and (isinstance(inflation, bool) or not isinstance(inflation, (int, float))
                                          or not 0.0 < float(inflation) < float("inf")):
                raise VarConfigRefusal(f"{where}: inflation value is a finite number above 0")
            return ens.EnsembleB(_read_members(cfg, base, variables, ctx, where),
                                 _localization(cfg.get("localization"), base, variables, where), variables,
                                 inflation=inflation)
        if kind == "rda ensemble":
            _no_stray(cfg, ("kind", "members", "options"), where)
            options = cfg.get("options") or {}
            if not isinstance(options, Mapping):
                raise VarConfigRefusal(f"{where}: options is a mapping")
            options = dict(options)
            _no_stray(options, ("n_loc_nodes", "L_h_km", "L_v_levels", "device", "dtype"), f"{where}: options")
            if "dtype" in options:
                import numpy as np

                try:
                    options["dtype"] = np.dtype(options["dtype"])
                except (TypeError, ValueError) as error:
                    raise VarConfigRefusal(f"{where}: options: dtype {options['dtype']!r} is not a numpy dtype") from error
            return ens.RdaEnsembleB(ens.unit_xyz(geom["latCell"], geom["lonCell"]),
                                    _read_members(cfg, base, variables, ctx, where), variables, **options)
        if kind == "hybrid":
            _no_stray(cfg, ("kind", "components"), where)
            parts = cfg.get("components")
            if not isinstance(parts, (list, tuple)) or not parts:
                raise VarConfigRefusal(f"{where}: components is a list of {{covariance: ..., weight: {{value: w}}}}")
            comps = []
            for i, comp in enumerate(parts):
                if not isinstance(comp, Mapping) or "covariance" not in comp or "weight" not in comp:
                    raise VarConfigRefusal(f"{where}: components[{i}]: give covariance and weight")
                _no_stray(comp, ("covariance", "weight"), f"{where}: components[{i}]")
                inner = comp["covariance"]
                if isinstance(inner, Mapping) and inner.get("kind") == "hybrid":
                    raise VarConfigRefusal(f"{where}: components[{i}]: a hybrid inside a hybrid is not run")
                comps.append((_weight(comp["weight"], f"{where}: components[{i}]"),
                              _static_or_ensemble(inner, base, geom, variables, mode, ctx)))
            return hy.HybridB(comps)
        # rda hybrid: WOOF-RDA's static B + WOOF-RDA's ensemble B, weights (1 - beta_ens, beta_ens)
        _no_stray(cfg, ("kind", "static", "ensemble", "beta_ens"), where)
        static, ensemble = cfg.get("static"), cfg.get("ensemble")
        if not isinstance(static, Mapping) or not isinstance(ensemble, Mapping):
            raise VarConfigRefusal(f"{where}: give static (an rda covariance block) and ensemble (an rda ensemble block)")
        if dict(static).setdefault("kind", "rda") != "rda" or dict(ensemble).setdefault("kind", "rda ensemble") != "rda ensemble":
            raise VarConfigRefusal(f"{where}: static is kind rda and ensemble kind rda ensemble")
        beta = cfg.get("beta_ens", 0.5)
        if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not 0.0 <= float(beta) <= 1.0:
            raise VarConfigRefusal(f"{where}: beta_ens is a number in [0, 1]")
        return hy.rda_hybrid_b(build_covariance({**static, "kind": "rda"}, base, geom, variables, mode),
                               _build_ensemble_family({**ensemble, "kind": "rda ensemble"}, base, geom, variables, mode,
                                                      ctx), beta_ens=float(beta))
    except bm.BRefusal as error:
        raise VarConfigRefusal(f"{where}: {error}") from error


def _static_or_ensemble(cfg: Any, base: Path, geom, variables, mode: str, ctx: _EnsembleContext):
    """A hybrid component: an ensemble B, or a static B (a 3D one is duplicated in time for a 4D run)."""

    from . import bmatrix as bm
    from . import hybrid as hy

    if not isinstance(cfg, Mapping):
        raise VarConfigRefusal("covariance: a hybrid component's covariance is a mapping")
    if cfg.get("kind") in ENSEMBLE_KINDS:
        return _build_ensemble_family(cfg, base, geom, variables, mode, ctx)
    B = build_covariance(cfg, base, geom, variables, **({"mode": mode} if cfg.get("kind") == "mpas static" else {}))
    if ctx.four_d:
        try:
            B = hy.TimeDuplicatedB(B, ctx.n_slots)
        except bm.BRefusal as error:
            raise VarConfigRefusal(f"covariance: {error}") from error
    return B


def build_covariance(cfg: Mapping[str, Any], base: Path, geom, variables, mode: str = "correct", *,
                     ensemble: _EnsembleContext | None = None):
    """The :class:`~woof.hex.var.bmatrix.HexB` a ``covariance`` block names."""

    from . import bmatrix as bm

    if not isinstance(cfg, Mapping):
        raise VarConfigRefusal("covariance: expected a mapping")
    kind = cfg.get("kind", "nicas")
    if kind in ENSEMBLE_KINDS:
        if ensemble is None:
            raise VarConfigRefusal(f"covariance: kind {kind} needs its run's context (the door supplies it)")
        return _build_ensemble_family(cfg, base, geom, variables, mode, ensemble)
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
        # (user 2026-12-19) every analysed variable needs its standard deviation: RdaB's 1.0 for a variable left
        # out is 1 kg/kg for specific humidity and 1 Pa for surface pressure, which no one means
        if not isinstance(stddev, Mapping):
            raise VarConfigRefusal(f"covariance: kind rda needs stddev for every analysed variable ({', '.join(variables)})"
                                   ": a mapping of variable to standard deviation, or a control-stream file")
        missing = [n for n in variables if stddev.get(n) is None]
        if missing:
            raise VarConfigRefusal(f"covariance: kind rda needs stddev for every analysed variable; missing {missing}")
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
    raise VarConfigRefusal(f"covariance: kind {kind!r} (nicas, rda, mpas static, ensemble, rda ensemble, hybrid "
                           f"or rda hybrid)")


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
    if cost not in ("3dvar", "3dfgat", "4dfgat", "4denvar", "4dvar"):
        raise VarConfigRefusal(f"cost type: {cost!r} (3dvar, 3dfgat, 4dfgat, 4denvar or 4dvar)")
    if "window model" in cfg and cost != "4dvar":
        raise VarConfigRefusal("window model belongs to cost type 4dvar")
    names = [n for n in BACKGROUND_FIELDS if n != "pressure_base" or "pressure base" not in cfg]

    roughness = None
    if "10 m winds" in cfg:
        ten = cfg["10 m winds"]
        roughness = ten.get("roughness") if isinstance(ten, Mapping) and set(ten) == {"roughness"} else None
        if roughness != "znt":
            try:   # YAML 1.1 reads 1e-4 as a string
                roughness = None if isinstance(roughness, bool) else float(roughness)
            except (TypeError, ValueError):
                roughness = None
        if roughness is None:
            raise VarConfigRefusal("10 m winds: give {roughness: znt} (the background's) or {roughness: metres}")
        if mode == "exact":
            raise VarConfigRefusal("10 m winds: MPAS-JEDI does not make them, so this does not run in mode exact")
    made = []

    def read_background(path: Path) -> dict:
        fields = io.read_fields(path, names, optional=("u10", "v10", *vc.HYDROMETEORS))
        if "pressure base" in cfg:
            fields.update(io.read_fields(_path(base, cfg["pressure base"], "pressure base"), ["pressure_base"]))
        half = {"u10", "v10"} & set(fields)
        if roughness is not None and len(half) == 1:
            raise VarConfigRefusal(f"10 m winds: {path} has {half.pop()} alone")
        if roughness is not None and not half:
            from .geovals import neutral_10m_winds

            z0 = io.read_fields(path, ["znt"])["znt"] if roughness == "znt" else roughness
            fields.update(neutral_10m_winds(geom, fields, z0))
            made.append(str(path))
        return fields

    slots = trajectory = None
    if cost == "4dvar":
        from .fgat import FgatRefusal, Slots

        if mode == "exact":
            raise VarConfigRefusal("cost type 4dvar: MPAS-JEDI has no tangent-linear MPAS, so there is no mode exact")
        stray = [k for k in ("slot backgrounds", "subwindow") if k in cfg]
        if stray:
            raise VarConfigRefusal(f"cost type 4dvar: {stray} belong to the other cost types (its model makes the slots)")
        wm = cfg.get("window model")
        if not isinstance(wm, Mapping) or "dt" not in wm:
            raise VarConfigRefusal("cost type 4dvar: give window model: {dt: seconds}")
        if set(wm) - {"dt", "config"} or not isinstance(wm.get("config", {}), Mapping):
            raise VarConfigRefusal(f"window model takes dt and config (a mapping), got {sorted(wm)}")
        if isinstance(wm["dt"], bool) or not isinstance(wm["dt"], (int, float)):
            raise VarConfigRefusal(f"window model: dt is a number of seconds, got {wm['dt']!r}")
        if "tstep" not in cfg:
            raise VarConfigRefusal("cost type 4dvar: give tstep, the slot spacing")
        try:
            slots = Slots.make(begin, end, _duration(cfg["tstep"], "tstep"))
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type 4dvar: {error}") from error
        names.append("w")
        background = _path(base, cfg.get("background"), "background")
        _starts_at(background, begin)
        bg = read_background(background)
    elif cost == "3dvar":
        stray = [k for k in ("tstep", "slot backgrounds") if k in cfg]
        if stray:
            raise VarConfigRefusal(f"{stray} belong to cost type 3dfgat or 4dfgat")
        if "subwindow" in cfg:
            raise VarConfigRefusal("subwindow belongs to cost type 4denvar")
        background = _path(base, cfg.get("background"), "background")
        bg = read_background(background)
    else:
        from .fgat import FgatRefusal, Slots

        step_key, other = ("subwindow", "tstep") if cost == "4denvar" else ("tstep", "subwindow")
        if other in cfg:
            raise VarConfigRefusal(f"cost type {cost}: {other} belongs to the other cost types (this one takes {step_key})")
        if step_key not in cfg:
            raise VarConfigRefusal(f"cost type {cost}: give {step_key}, the slot spacing")
        try:
            slots = Slots.make(begin, end, _duration(cfg[step_key], step_key))
            if cost == "4denvar":
                try:
                    anchor = slots.midpoint
                except FgatRefusal:
                    anchor = 0
            else:
                anchor = slots.midpoint if cost == "3dfgat" else 0
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
        if cost == "4denvar" and "background" in cfg:
            raise VarConfigRefusal("cost type 4denvar: the slot backgrounds are the backgrounds (no background key)")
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
    ckind = cov.get("kind") if isinstance(cov, Mapping) else None
    if cost in ("3dfgat", "4dfgat", "4dvar") and ckind in ENSEMBLE_KINDS:
        raise VarConfigRefusal(f"cost type {cost}: an ensemble covariance is 3DEnVar (cost type 3dvar) or "
                               f"4DEnVar (cost type 4denvar)")
    if cost == "4denvar" and ckind not in ENSEMBLE_KINDS:
        raise VarConfigRefusal(f"cost type 4denvar: covariance kind {ckind or 'nicas'} is 3D; give kind ensemble, "
                               f"rda ensemble, hybrid or rda hybrid (a hybrid's static part is duplicated in time)")
    if ckind in ENSEMBLE_KINDS:
        from datetime import timezone

        def epoch(t: str) -> int:
            return int(datetime.fromisoformat(t.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp())

        ctx = _EnsembleContext(mode, (epoch(begin) + epoch(end)) // 2, slots.times if cost == "4denvar" else None)
        B = build_covariance(cov, base, geom, variables, mode, ensemble=ctx)
    else:
        B = build_covariance(cov, base, geom, variables,
                             **({"mode": mode} if ckind == "mpas static" else {}))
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
    linearisation = cfg.get("linearisation", "ufo")
    if linearisation not in ("ufo", "full"):
        raise VarConfigRefusal(f"linearisation: {linearisation!r} (ufo or full)")
    if linearisation == "full" and mode == "exact":
        raise VarConfigRefusal("linearisation: full has no MPAS-JEDI counterpart, so it does not run in mode exact")
    loops = cfg.get("outer loops") or [{"ninner": 10}]
    if not all(isinstance(lp, Mapping) for lp in loops):
        raise VarConfigRefusal("outer loops: each loop is a mapping (ninner, gradient norm reduction)")
    ninner = [int(lp.get("ninner", 10)) for lp in loops]
    tolerance = [float(lp.get("gradient norm reduction", 1.0e-10)) for lp in loops]

    if cost == "3dvar":
        var = HexThreeDVar(geom, bg, B, spaces, mode=mode, variables=variables, linearisation=linearisation)
    elif cost == "4dvar":
        from ..errors import MpasPortError
        from .fgat import FgatRefusal
        from .var4d import HexVar4D
        from .window import HexWindowModel

        try:
            model = HexWindowModel(geom, _path(base, cfg.get("geometry"), "geometry"), background, slots,
                                   dt=float(wm["dt"]), config=wm.get("config"))
            var = HexVar4D(geom, bg, B, spaces, model=model, mode=mode, variables=variables,
                           linearisation=linearisation)
        except (FgatRefusal, MpasPortError) as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
    elif cost == "4denvar":
        from .envar import HexEnVar4D
        from .fgat import FgatRefusal

        try:
            var = HexEnVar4D(geom, trajectory, B, spaces, slots=slots, mode=mode, variables=variables,
                             linearisation=linearisation)
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
    else:
        from .fgat import FgatRefusal, HexFGAT

        try:
            var = HexFGAT(geom, trajectory, B, spaces, slots=slots, kind=cost, background=state_from_background(bg),
                          mode=mode, variables=variables, linearisation=linearisation)
        except FgatRefusal as error:
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
    if cost == "4dvar":
        try:
            result = var.run(ninner, tolerance=tolerance, log=log)
        except (FgatRefusal, MpasPortError) as error:   # an outer loop's forecast may fail
            raise VarConfigRefusal(f"cost type {cost}: {error}") from error
    else:
        result = var.run(ninner, tolerance=tolerance, log=log)

    out.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"config": str(config.resolve()), "config_sha256": cfg_sha, "mode": mode,
                               "window": [begin, end], "background": str(background),
                               **({"cost_type": cost, "tstep_s": slots.tstep} if slots else {}),
                               **({"linearisation": linearisation} if linearisation != "ufo" else {}),
                               **({"window_model": {"dt_s": model.dt, "settings": model.settings}}
                                  if cost == "4dvar" else {}),
                               **({"neutral_10m_winds": {"roughness": roughness, "files": sorted(set(made))}} if made else {}),
                               **({"covariance": {"kind": ckind, **({"n_slots": slots.n} if cost == "4denvar" else {})}}
                                  if ckind in ENSEMBLE_KINDS else {}),
                               "geometry": str(_path(base, cfg.get("geometry"), "geometry")), "loops": []}
    for k, lp in enumerate(result.loops):
        if cost == "4denvar":   # one increment per slot
            inc = [out / f"increment.loop{k + 1}.slot{t}.nc" for t in range(slots.n)]
            for f, dx in zip(inc, var.slot_states(lp.dx)):
                io.write_analysis_increment(f, dx, n_edges=geom.n_edges)
        else:
            inc = out / f"increment.loop{k + 1}.nc"
            io.write_analysis_increment(inc, lp.dx, n_edges=geom.n_edges)
        ev = lp.evaluation
        receipt["loops"].append({"jo": ev.jo, "nobs": ev.nobs, "jb": ev.jb, "j": ev.j,
                                 "quadratic_j": [float(c) for c in lp.solve.cost],
                                 "iterations": int(lp.solve.iterations),
                                 "norm_reduction": [float(x) for x in lp.solve.norm_reduction],
                                 "increment": [f.name for f in inc] if cost == "4denvar" else inc.name})
    if cost == "4dvar":
        from .var4d import outer_change

        after = [lp.evaluation for lp in result.loops[1:]] + [result.final]
        for entry, lp, ev in zip(receipt["loops"], result.loops, after):
            entry["predicted_j_change"], entry["j_change"] = outer_change(lp, ev)
    f = result.final
    receipt["final"] = {"jo": f.jo, "nobs": f.nobs, "jb": f.jb, "j": f.j}
    from woof.hex.var.obs import space_keys
    qc_counts = {}
    for key, qc in zip(space_keys([sp.obs for sp in spaces]), result.qc or ()):
        if qc is not None:
            flags, counts = np.unique(qc.flags, return_counts=True)
            qc_counts[key] = {str(int(k)): int(c) for k, c in zip(flags, counts)}
    if qc_counts:
        receipt["qc_flags"] = qc_counts
    if cost == "4denvar":   # one analysis per slot (each rewrites its slot background); analysis.nc is the anchor's
        import shutil

        names = []
        for t, (state, bgfile) in enumerate(zip(var.slot_states(result.state), paths)):
            fields = {k: np.asarray(v) for k, v in analysis_fields(state).items()}
            rewritten = io.write_analysis(bgfile, fields, out / f"analysis.slot{t}.nc")
            names.append(f"analysis.slot{t}.nc")
            if t == anchor:
                shutil.copyfile(out / f"analysis.slot{t}.nc", out / "analysis.nc")
                receipt["rewritten"] = rewritten
        receipt["slot_analyses"] = names
    else:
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
                notes={receipt.get("cost_type", "3dvar"): {"final_j": receipt["final"]["j"], "loops": len(receipt["loops"]),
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
