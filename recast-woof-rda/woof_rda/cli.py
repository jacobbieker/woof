#!/usr/bin/env python3
"""Command line of WOOF-RDA (rapid data assimilation on GPUs; experimental).

Reached as ``woof rda ...`` (the WOOF door, present only when recast-woof-rda is installed) or as
``woof-rda ...``; the two are the same program.

Subcommands:
  - woof-rda run --engine 4dvar|fast [--background rrfs|hrrr|ifs|ifs-0p1|gfs|era5|auto] [--config ...] [--physics-mode correct|exact]
    [--area box:W,E,S,N|circle:LAT,LON,RADIUS_KM|cap:N|S,LAT|global]
  - woof-rda run --engine 4dvar --area global --start T0 --out-dir D (--hex-work-dir W | --grid-nc G --init-nc I)
    (--raw-dir GDAS | --obs-dir NPZ) [--gpu N] [--window-minutes 30] [--max-iters 6]   (woof_rda.global_run)
  - woof-rda coverage --area ... [--start ...] [--json]
  - woof-rda doctor [--engine 4dvar|fast] [--gpu 0] [--mesh-receipt PATH] [--strict] [--json]
  - woof-rda verify-receipt <cycle_receipt.json> [--json]
  - woof-rda build-obs ...
  - woof-rda mesh-receipt ...
  - woof-rda build-mtg li|fci-wv|fit-wv ...
  - woof-rda build-geo-wv --t0 ... --area ... [--satellite goes-east|goes-west|himawari|gk2a|mtg-fci|seviri]
  - woof-rda build-glm --t0 ... --area ... [--satellite goes-east|goes-west]
  - woof-rda build-wis2 ...
  - woof-rda build-prepbufr --t0 ... --area ... [--kinds prepbufr,gpsro] [--sources nomads,nodd,gdex]
  - woof-rda build-composite --t0 ... --area ... [--source auto|opera|norway|uk|fmi|sweden]

Exit codes (a refusal is one line on stderr, with no traceback):
  0 = success
  3 = refused input (invalid args, out-of-CONUS, xtime mismatch, config SHA-256 mismatch, MRMS guard, overlap lock)
  4 = missing required data (mesh receipt, init/obs files, bridges, no covering radar)
  5 = insufficient GPU VRAM
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

warnings.filterwarnings(
    "ignore",
    message=r"The global interpreter lock \(GIL\) has been enabled.*",
    category=RuntimeWarning,
)

from . import __version__
from .config import is_upstream_recipe, load_and_validate_config, resolve_config_path
from .doctor import format_doctor_report, run_doctor
from .errors import (
    EXIT_INSUFFICIENT_VRAM,
    EXIT_MISSING_DATA,
    EXIT_OK,
    EXIT_REFUSED_INPUT,
    InsufficientVramError,
    MissingDataError,
    RefusedInputError,
)
from . import backgrounds as rda_backgrounds
from .backgrounds import AUTO, BACKGROUNDS, FORK_BACKGROUNDS
from .configs import FORK_RECIPES
from .physics_mode import DEFAULT_PHYSICS_MODE, PHYSICS_MODES
from . import area as rda_area
from . import forecast_suite as rda_forecast_suite
from . import levels as rda_levels
from . import regions
from .receipt import verify_cycle_receipt


def _prog() -> str:
    """`woof rda` when the WOOF door started this, else `woof-rda`."""
    return "woof rda" if (sys.argv and sys.argv[0] == "woof rda") else "woof-rda"


class _SingleLineArgumentParser(argparse.ArgumentParser):
    """Refuse invalid CLI arguments cleanly with a single-line RefusedInputError (rc=3)."""

    def error(self, message: str) -> None:
        raise RefusedInputError(f"INVALID ARGUMENT: {message}")


#: The background of a 4dvar ``--area`` run given none (the any-area recipe's own).
AREA_DEFAULT_BACKGROUND = "ifs"

#: The 4dvar engine's auxiliary observation files (woof_rda.engines.fourdvar.runner and all7_obs_operators_gpu).
_AUX_OBS_GLOBS = ("surface_dense_*.npz", "raob_*.npz", "acars_*.npz", "vad_winds*.npz", "goes*_abi_*.npz",
                  "goes*_glm_*.npz", "mtg_fci_wv_*.npz", "geo_wv_*.npz", "mtg_li_fed_*.npz", "ro_*.npz",
                  "composite_dbz_*.npz")


#: An auxiliary observation counts toward a cycle at T0 when its time lies in [T0 - before, T0 + after] (seconds):
#: wider than any of the engine's own windows (upper air 90 min, surface and imagery 20-60 min), so this check
#: never refuses what the engine would read, and a file from another day does not count.
_AUX_OBS_SPAN_S = (3.0 * 3600.0, 1800.0)


def _npz_rows(path: Path, t0_ep: Optional[float] = None) -> int:
    """Observations in one auxiliary file: its rows (surface: the assimilated ones), or a lightning grid's cells,
    near T0 (:data:`_AUX_OBS_SPAN_S`) when the file carries times and ``t0_ep`` is given."""
    import numpy as np

    def near(ep) -> "np.ndarray":
        ep = np.asarray(ep, dtype=np.float64)
        if t0_ep is None:
            return np.ones(ep.shape, dtype=bool)
        return (ep >= t0_ep - _AUX_OBS_SPAN_S[0]) & (ep <= t0_ep + _AUX_OBS_SPAN_S[1])

    try:
        with np.load(path, allow_pickle=False) as z:
            if "no_echo" in z.files and "dbz" in z.files:  # a radar composite (woof_rda.obs.composite)
                dbz = np.asarray(z["dbz"])
                eps = np.asarray(z["slot_epoch"]) if "slot_epoch" in z.files else None
                if eps is not None and dbz.ndim == 3 and eps.shape == dbz.shape[:1]:
                    dbz = dbz[near(eps)]
                return int(np.isfinite(dbz).sum())
            if "fed_5min_10km" in z.files:
                fed = np.asarray(z["fed_5min_10km"])
                bins = np.asarray(z["bin_start_epoch"]) if "bin_start_epoch" in z.files else None
                if bins is not None and fed.ndim >= 1 and bins.shape == fed.shape[:1]:
                    fed = fed[near(bins)]
                return int(fed.size)
            if "lat" not in z.files:
                return 0
            keep = np.ones(np.asarray(z["lat"]).shape[0], dtype=bool)
            if "split_withheld" in z.files:
                keep &= np.asarray(z["split_withheld"]) == 0
            for key in ("epoch", "slot_epoch"):
                if key in z.files and np.asarray(z[key]).shape == keep.shape:
                    keep &= near(z[key])
            return int(keep.sum())
    except (OSError, ValueError, KeyError):
        return 0


def _refuse_empty_window(obs_dir: Path, aux_obs_dir: Optional[Path], t0_dt: dt.datetime,
                         region: regions.RegionProfile, gnss_ro: bool = False, composite: bool = False) -> None:
    """Outside CONUS: refuse a cycle with nothing to assimilate (the minimiser would get an empty cost), naming
    what was looked for.  Occultation and radar-composite files count only for a recipe that reads them
    (``gnss_ro``, ``composite``); a recipe that reads a composite is refused without one."""
    counts = {k: v for k, v in _fourdvar_obs_counts(obs_dir, t0_dt).items() if v}
    globs = tuple(g for g in _AUX_OBS_GLOBS if (gnss_ro or g != "ro_*.npz")
                  and (composite or g != "composite_dbz_*.npz"))
    if composite and not (aux_obs_dir is not None and any(Path(aux_obs_dir).glob("composite_dbz_*.npz"))):
        raise MissingDataError(
            f"NO RADAR COMPOSITE for the {region.name} cycle at {t0_dt:%Y-%m-%dT%H:%MZ}: the recipe assimilates "
            f"composite reflectivity and --aux-obs-dir {aux_obs_dir if aux_obs_dir is not None else '(not given)'} "
            "has no composite_dbz_*.npz; build one with `woof rda build-composite` (OPERA, Nordic or UK composite; "
            "`woof rda coverage` names the composites over an area) or drop --composite-radar")
    if aux_obs_dir is not None and Path(aux_obs_dir).is_dir():
        for pat in globs:
            for p in sorted(Path(aux_obs_dir).glob(pat)):
                if "verif" not in p.name.lower():
                    n = _npz_rows(p, t0_dt.timestamp())
                    if n:
                        counts[p.name] = n
    if not counts:
        raise MissingDataError(
            f"NO OBSERVATIONS for the {region.name} cycle at {t0_dt:%Y-%m-%dT%H:%MZ}: no radar or surface file under "
            f"--obs-dir {obs_dir} and no {', '.join(globs)} with rows under --aux-obs-dir "
            f"{aux_obs_dir if aux_obs_dir is not None else '(not given)'}; build them with `woof rda build-wis2` or "
            "`woof rda build-prepbufr` (NCEP GDAS, every date since 1997) "
            "(and build-geo-wv / build-mtg / build-glm where a geostationary imager sees the area), or see "
            "`woof rda coverage`")


def _parse_iso_utc(s: str) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)      # without a zone it is UTC, as --help says
    except Exception as exc:
        raise RefusedInputError(f"INVALID UTC TIME '{s}': {exc}") from exc


def _cmd_doctor(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(prog=f"{_prog()} doctor", description="Check WOOF-RDA installation, config locks, and GPUs")
    ap.add_argument("--engine", choices=("4dvar", "fast"), default=None)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--mesh-receipt", type=Path, default=None,
                    help="size the 4dvar card check from this mesh receipt (cells and levels)")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    rep = run_doctor(engine=args.engine, gpu_id=args.gpu, strict=args.strict, mesh_receipt=args.mesh_receipt)
    print(format_doctor_report(rep, as_json=args.as_json))
    return EXIT_OK if rep["ok"] else EXIT_REFUSED_INPUT


def _cmd_verify_receipt(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(prog=f"{_prog()} verify-receipt", description="Verify WOOF-RDA cycle_receipt.json invariants")
    ap.add_argument("receipt", type=Path, help="Path to cycle_receipt.json")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    res = verify_cycle_receipt(args.receipt)
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"OK ({res['engine']}): {res['receipt_path']} [mrms_files_opened_analysis=[], checks_passed=True]")
    return EXIT_OK


def _cmd_run(argv: Sequence[str]) -> int:
    ap = _SingleLineArgumentParser(
        prog=f"{_prog()} run",
        description="Run one WOOF-RDA analysis and forecast cycle (engine 4dvar or fast)",
    )
    ap.add_argument("--engine", choices=("4dvar", "fast"), required=True)
    ap.add_argument("--background", choices=BACKGROUNDS + (AUTO,), default=None,
                    help="start and boundary source (4dvar: rrfs by default, or hrrr, or the fork's ifs, ifs-0p1, "
                         "gfs and era5 with a recipe that admits them, or auto: the best of them valid on the "
                         "date, ifs-0p1 > ifs-gfs-top > gfs > era5, which the mesh receipt must be built from; "
                         "fast: hrrr, or ifs, ifs-0p1 and gfs on the fork's any-WSR-88D recipe, picked when "
                         "--config is left out)")
    ap.add_argument("--config", type=str, default=None, help="Config YAML path, builtin config filename, or measured-spread (experimental: its "
                                                                 "morning or daytime file by the UTC hour of --start)")
    ap.add_argument("--expected-config-sha256", type=str, default=None)
    ap.add_argument("--mesh-receipt", type=Path, default=None)
    ap.add_argument("--obs-dir", type=Path, default=None)
    ap.add_argument("--aux-obs-dir", type=Path, default=None)
    ap.add_argument("--ctrl-dir", type=Path, default=None)
    ap.add_argument("--bg-beg", type=Path, default=None)
    ap.add_argument("--bg-end", type=Path, default=None)
    ap.add_argument("--restart-from", type=Path, default=None)
    ap.add_argument("--spinup-hours", type=float, default=None, metavar="H",
                    help="4dvar engine, --background ifs|ifs-0p1|gfs (fork): the mesh receipt's init is valid H "
                         "hours before the window starts, and RDA runs the hex forecast from there through the "
                         "window into OUT_DIR/spinup and takes the window's background from it (as --ctrl-dir); H "
                         "is a whole number of windows. Default 12 in correct mode, 0 (the cold start in the "
                         "window) with --physics-mode exact, an upstream background, or --ctrl-dir, --bg-beg, "
                         "--bg-end or --restart-from; --spinup-hours 0 opts out")
    ap.add_argument("--checkpoint-hours", type=float, default=None)
    ap.add_argument("--hourly-anchor-nc", type=Path, default=None)
    ap.add_argument("--warm-start", type=str, default=None, help="4dvar engine: 'true' or the previous cycle's directory; fast engine: the previous cycle's directory")
    ap.add_argument("--start", type=str, default=None, help="UTC ISO analysis time T0 (e.g. 2026-12-06T19:00:00Z)")
    ap.add_argument("--center", type=str, default=None, help="Domain center LAT,LON")
    ap.add_argument("--bounds", type=str, default=None, help="Domain bounds W,E,S,N")
    ap.add_argument("--area", type=str, default=None,
                    help="the run's area instead of --center/--bounds: box:W,E,S,N, circle:LAT,LON,RADIUS_KM, "
                         "cap:N|S,LAT or global (woof_rda.area). With --engine 4dvar and no --config it takes the "
                         "fork's any-area recipe (region: area, no radar) on --background ifs (the default here), "
                         "ifs-0p1 or gfs, also inside CONUS; pass --background rrfs|hrrr for upstream's CONUS recipe. "
                         "--engine 4dvar --area global runs the single-device global 4D-Var (woof_rda.global_run)")
    ap.add_argument("--radio-occultation", action="store_true",
                    help="with --area, --engine 4dvar and no --config: take the any-area recipe that also "
                         "assimilates GNSS radio occultation (ro_*.npz) and reads observations.sources (WIS2, then "
                         "GDAS PrepBUFR; woof rda build-wis2 / build-prepbufr), 4dvar_area[_spherical]_ifs_2026-12-14")
    ap.add_argument("--composite-radar", action="store_true",
                    help="with --area, --engine 4dvar and no --config: take the any-area recipe that also "
                         "assimilates a 2-D radar composite (composite_dbz_*.npz from woof rda build-composite: "
                         "OPERA, Nordic, UK), 4dvar_area[_spherical]_radar_ifs_2026-12-15 (with --radio-occultation too: "
                         "4dvar_area[_spherical]_ro_radar_ifs_2026-12-15)")
    ap.add_argument("--column-levels", type=str, default=None, metavar="MODE",
                    help="4dvar engine, not on upstream's recipes: observations.column_levels for this run (woof_rda.levels): "
                         "pressure (the any-area recipes' own) or pressure_agl, the water-vapour and lightning "
                         "layers relative to the ground, for high plateaus (Tibet, the Andes, the ice sheets) where "
                         "pressure refuses; recorded in the receipt's run_selections")
    ap.add_argument("--forecast-suite", type=str, default=None, metavar="NAME",
                    help="4dvar engine, not on upstream's recipes: the free forecast's and spin-up's physics "
                         "(woof_rda.forecast_suite): hrrrv5 (every recipe's default, no convection scheme), "
                         "hrrrv5-gf or its alias cumulus (Grell-Freitas, for coarse meshes, dx above about 8 km, "
                         "e.g. in the tropics) or hrrrv5-ntiedtke (New Tiedtke); recorded in the receipt")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (4dvar engine)")
    ap.add_argument("--gpus", type=str, default=None, help="Comma-separated GPU list (fast engine)")
    ap.add_argument("--max-vram-gib", type=float, default=None,
                    help="GPU memory budget in GiB. The 4dvar engine refuses one too small for the mesh and "
                         "card and names the smallest; it does not hold for two ranks on one card (README, Limits)")
    ap.add_argument("--profile", type=str, default="3km")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--skip-forecast", action="store_true")
    ap.add_argument("--skip-ctrl", action="store_true")
    ap.add_argument("--keep-warm-states", type=int, default=2)
    # fast engine only, forwarded to its cycle driver
    ap.add_argument("--cold-window-min", type=int, default=None)
    ap.add_argument("--public-label", type=str, default=None)
    ap.add_argument("--checkpoint-mode", choices=("warm", "cold", "none"), default=None)
    ap.add_argument("--no-control-maps", action="store_true")
    ap.add_argument("--physics-mode", choices=PHYSICS_MODES, default=DEFAULT_PHYSICS_MODE,
                    help="the forecast legs' physics mode: correct (the fork's correct mode, default) or exact "
                         "(upstream WOOF-RDA 1.2.4's forecast words; refused where this tree cannot reproduce them)")
    # --engine 4dvar --area global only (woof_rda.global_run, the single-device global 4D-Var)
    ap.add_argument("--hex-work-dir", type=Path, default=None,
                    help="--area global: a `woof hex global ... --stage init` work directory (its grid and init)")
    ap.add_argument("--grid-nc", type=Path, default=None, help="--area global: the global MPAS grid (with --init-nc)")
    ap.add_argument("--init-nc", type=Path, default=None, help="--area global: the init valid at --start")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="--area global: GDAS *prepbufr* / *gpsro* BUFR files, ingested into OUT_DIR/obs "
                         "(instead of --obs-dir holding the global_*.npz files)")
    ap.add_argument("--window-minutes", type=float, default=None, help="--area global: the 4D-Var window (30)")
    ap.add_argument("--dt-s", type=float, default=None,
                    help="--area global: the model step (6 s per km of mesh spacing, at most 300 s)")
    ap.add_argument("--max-iters", type=int, default=None, help="--area global: L-BFGS iterations (6)")
    args, extra = ap.parse_known_args(argv)

    if args.column_levels is not None:
        rda_levels.mode({"column_levels": args.column_levels})          # refuses an unknown mode by name
    if args.forecast_suite is not None:
        rda_forecast_suite.resolve(args.forecast_suite)                  # refuses a name outside the allowlist
    if args.engine == "fast" or (args.area is not None and args.area.strip().lower() == "global"):
        for flag_name, flag_val in (("--column-levels", args.column_levels), ("--forecast-suite", args.forecast_suite)):
            if flag_val is not None:
                raise RefusedInputError(f"UNSUPPORTED FLAG {flag_name}: only with the regional --engine 4dvar")
    if args.engine == "4dvar" and args.area is not None and args.area.strip().lower() == "global":
        if extra:
            raise RefusedInputError(f"UNKNOWN ARGUMENTS: {' '.join(extra)}")
        from . import global_run

        return global_run.run(args, rda_area.parse(args.area))
    for flag_name, flag_val in (("--hex-work-dir", args.hex_work_dir), ("--grid-nc", args.grid_nc),
                                ("--init-nc", args.init_nc), ("--raw-dir", args.raw_dir),
                                ("--window-minutes", args.window_minutes is not None),
                                ("--dt-s", args.dt_s is not None), ("--max-iters", args.max_iters is not None)):
        if flag_val:
            raise RefusedInputError(f"UNSUPPORTED FLAG {flag_name}: only with --engine 4dvar --area global")

    area = None
    ro_recipe = False
    radar_recipe = False
    if args.area is not None:
        if args.center or args.bounds:
            raise RefusedInputError("--area replaces --center and --bounds: pass one or the other")
        area = rda_area.parse(args.area)
        # the recipe's locator decides the rest (woof_rda.regions.resolve); a global area never runs here
        why = area.regional_refusal("spherical")
        if why:
            raise RefusedInputError(f"AREA NOT SUPPORTED ({area.spec}): {why}")
        args.center, args.bounds = area.center_text(), area.bounds_text()
        if args.engine == "4dvar" and args.config is None:
            if args.background is None:
                args.background = AREA_DEFAULT_BACKGROUND
            if args.background in FORK_BACKGROUNDS or args.background == AUTO:
                # an area across the 180th meridian, over every longitude or near a pole takes the spherical
                # any-area recipe (woof_rda.locator); every other area the planar one, as before
                key = regions.AREA_SPHERICAL_RECIPE if area.needs_spherical else regions.AREA_REGION
                args.config = FORK_RECIPES[("4dvar", key + ("_ro" if args.radio_occultation else "")
                                            + ("_radar" if args.composite_radar else ""))]
                ro_recipe = args.radio_occultation
                radar_recipe = args.composite_radar
    if args.radio_occultation and not ro_recipe:
        raise RefusedInputError("--radio-occultation picks the any-area recipe with radio occultation: it needs "
                                "--engine 4dvar, --area, a fork background (ifs, ifs-0p1, gfs) and no --config "
                                "(or --config naming an observations.gnss_ro recipe yourself, without this flag)")
    if args.composite_radar and not radar_recipe:
        raise RefusedInputError("--composite-radar picks the any-area recipe with composite radar: it needs "
                                "--engine 4dvar, --area, a fork background (ifs, ifs-0p1, gfs, era5) and no --config "
                                "(or --config naming an observations.composite_dbz recipe yourself, without this flag)")

    if args.engine == "fast":
        if args.background is None and args.config is not None:
            # fork (A9): a recipe listing backgrounds starts from its own background when none is named
            import yaml

            peek = yaml.safe_load(resolve_config_path("fast", background="hrrr", config_arg=args.config)
                                  .read_text(encoding="utf-8")) or {}
            if isinstance(peek, dict) and peek.get("backgrounds"):
                args.background = str(peek.get("background", "")).strip().lower() or None
        if args.background == "rrfs":
            raise RefusedInputError("UNSUPPORTED --background rrfs FOR --engine fast: the fast engine's recipe "
                                    "starts from HRRR only (pass --background hrrr or leave it out)")
        if args.background in FORK_BACKGROUNDS:
            # fork (A9): a global background runs the fast engine through the hex regional door on the fork's
            # any-WSR-88D recipe (the lower 48 and the sites outside it); HRRR stays upstream's fast default
            if args.config is None:
                args.config = FORK_RECIPES[("fast", regions.NEXRAD_REGION)]
        elif args.background is not None and args.background != "hrrr":
            raise RefusedInputError(f"UNSUPPORTED --background {args.background} FOR --engine fast: the fast engine "
                                    "assimilates radar first and starts from HRRR (or, on the fork's any-WSR-88D "
                                    "recipe, from ifs, ifs-0p1 or gfs)")
        else:
            args.background = "hrrr"
    elif args.background is None:
        args.background = "rrfs"

    auto_choice = None
    if args.background == AUTO:
        auto_choice = _resolve_auto_background(args)
        args.background = auto_choice.background

    cfg_path = resolve_config_path(args.engine, background=args.background, config_arg=args.config,
                                   start=_parse_iso_utc(args.start) if args.start else None)
    cfg, cfg_path, _ = load_and_validate_config(
        args.engine,
        background=args.background,
        config_arg=cfg_path,
        expected_sha256=args.expected_config_sha256,
        verify_lock=True,
    )
    region = regions.resolve(cfg, args.engine, area=area)

    if args.engine == "fast":
        if extra:
            raise RefusedInputError(f"UNKNOWN ARGUMENTS: {' '.join(extra)}")
        for flag_name, flag_val in (
            ("--skip-forecast", args.skip_forecast),
            ("--restart-from", args.restart_from),
            ("--spinup-hours", args.spinup_hours is not None),
            ("--checkpoint-hours", args.checkpoint_hours),
            ("--aux-obs-dir", args.aux_obs_dir),
            ("--ctrl-dir", args.ctrl_dir),
            ("--bg-beg", args.bg_beg),
            ("--bg-end", args.bg_end),
            ("--hourly-anchor-nc", args.hourly_anchor_nc),
        ):
            if flag_val:
                raise RefusedInputError(f"UNSUPPORTED FLAG FOR --engine fast: {flag_name}")
        from .engines.fast import cycle_driver as fast_driver

        fwd: List[str] = ["--config", str(cfg_path), "--profile", args.profile, "--keep-warm-states", str(args.keep_warm_states)]
        if args.start:
            fwd.extend(["--start", args.start])
        if args.center:
            fwd.append(f"--center={args.center}")
        if args.bounds:
            fwd.append(f"--bounds={args.bounds}")
        if args.mesh_receipt:
            fwd.extend(["--mesh-receipt", str(args.mesh_receipt)])
        if args.obs_dir:
            fwd.extend(["--obs-dir", str(args.obs_dir)])
        if args.gpus:
            fwd.extend(["--gpus", args.gpus])
        elif args.gpu is not None:
            fwd.extend(["--gpus", str(args.gpu)])
        if args.max_vram_gib is not None:
            fwd.extend(["--max-vram-gib", str(args.max_vram_gib)])
        if args.out_dir:
            fwd.extend(["--out-dir", str(args.out_dir)])
        if args.warm_start:
            fwd.extend(["--warm-start", args.warm_start])
        if args.skip_ctrl:
            fwd.append("--skip-ctrl")
        if args.cold_window_min is not None:
            fwd.extend(["--cold-window-min", str(args.cold_window_min)])
        if args.public_label is not None:
            fwd.extend(["--public-label", args.public_label])
        if args.checkpoint_mode is not None:
            fwd.extend(["--checkpoint-mode", args.checkpoint_mode])
        if args.no_control_maps:
            fwd.append("--no-control-maps")
        fwd.extend(["--physics-mode", args.physics_mode])
        if args.background in FORK_BACKGROUNDS:
            fwd.extend(["--background", args.background])
        return int(fast_driver.main(fwd))

    # 4dvar engine
    if extra:
        raise RefusedInputError(f"UNKNOWN ARGUMENTS: {' '.join(extra)}")
    for flag_name, flag_val in (("--skip-ctrl", args.skip_ctrl), ("--cold-window-min", args.cold_window_min),
                                ("--public-label", args.public_label), ("--checkpoint-mode", args.checkpoint_mode),
                                ("--no-control-maps", args.no_control_maps)):
        if flag_val:
            raise RefusedInputError(f"UNSUPPORTED FLAG FOR --engine 4dvar: {flag_name}")
    if args.gpus:
        raise RefusedInputError("UNSUPPORTED FLAG FOR --engine 4dvar: use --gpu N (the engine runs on one card)")
    if (args.column_levels is not None or args.forecast_suite is not None) and is_upstream_recipe(cfg_path):
        raise RefusedInputError(f"--column-levels and --forecast-suite: {cfg_path.name} is upstream's recipe, which "
                                "keeps upstream's words (take a fork recipe: --area, or --config naming one)")
    if not args.start:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --start (UTC ISO analysis time T0)")
    t0_dt = _parse_iso_utc(args.start)

    # Optional 4-corner domain check of the recipe's region (woof_rda.regions; CONUS when it names none) if
    # center/bounds supplied
    if area is not None:
        regions.assert_domain_and_radars(area.center_lat, area.center_lon, area.bounds_wesn(), region)
    elif args.center and args.bounds:
        from .engines.fast.cycle_driver import parse_bounds_wesn, parse_center_latlon

        clat, clon = parse_center_latlon(args.center)
        bounds = parse_bounds_wesn(args.bounds)
        regions.assert_domain_and_radars(clat, clon, bounds, region)

    if args.mesh_receipt is None:
        raise MissingDataError("Missing required --mesh-receipt path")
    if auto_choice is not None:
        rda_backgrounds.check_auto_receipt(auto_choice, args.mesh_receipt)
    if args.obs_dir is None:
        raise MissingDataError("Missing required --obs-dir path")
    if args.out_dir is None:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --out-dir")

    from .engines.fourdvar.runner import run_full_cycle

    warm_flag = False
    restart_path = args.restart_from
    if args.warm_start is not None:
        ws_low = args.warm_start.strip().lower()
        if ws_low in ("false", "0", "no", "none", ""):
            warm_flag = False
        elif ws_low in ("true", "1", "yes"):
            warm_flag = True
        else:
            ws_dir = Path(args.warm_start)
            if not ws_dir.exists():
                raise MissingDataError(f"Warm-start path not found: {ws_dir}")
            warm_flag = True
            if restart_path is None:
                ckpt_cand = ws_dir / "restart_checkpoint.pkl"
                if ckpt_cand.is_file():
                    restart_path = ckpt_cand

    if region.name != "conus":
        _refuse_empty_window(args.obs_dir, args.aux_obs_dir, t0_dt, region,
                             gnss_ro=bool((cfg.get("observations") or {}).get("gnss_ro", False)),
                             composite=bool((cfg.get("observations") or {}).get("composite_dbz", False)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if auto_choice is not None:
        (args.out_dir / "background_auto.json").write_text(json.dumps(auto_choice.as_record(), indent=2) + "\n",
                                                           encoding="utf-8")
    try:
        receipt = run_full_cycle(
            background=args.background,
            config_path=cfg_path,
            mesh_receipt_path=args.mesh_receipt,
            obs_win_dir=args.obs_dir,
            aux_obs_root=args.aux_obs_dir,
            ctrl_dir=args.ctrl_dir,
            bg_beg_nc=args.bg_beg,
            bg_end_nc=args.bg_end,
            restart_from=restart_path,
            checkpoint_hours=args.checkpoint_hours,
            hourly_anchor_nc=args.hourly_anchor_nc,
            warm_start=warm_flag,
            t0_dt=t0_dt,
            gpu_id=args.gpu,
            max_vram_gib=args.max_vram_gib,
            out_dir=args.out_dir,
            skip_forecast=args.skip_forecast,
            expected_config_sha256=args.expected_config_sha256,
            physics_mode=args.physics_mode,
            area=area,
            spinup_hours=args.spinup_hours,
            column_levels=args.column_levels,
            forecast_suite=args.forecast_suite,
        )
    except Exception as exc:
        _fourdvar_failed(args.out_dir, t0_dt, " ".join(str(exc).split()) or type(exc).__name__, region=region)
        raise
    if not args.skip_forecast:
        _fourdvar_publish(args.out_dir, args.mesh_receipt, args.obs_dir, t0_dt, args.bounds, receipt or {},
                          region=region)
    return EXIT_OK


def _resolve_auto_background(args: argparse.Namespace) -> "rda_backgrounds.AutoChoice":
    """``--background auto`` (fork, "RDA anywhere" item A6): the background valid on the run's date among those its
    recipe admits (woof_rda.backgrounds.choose_auto), from the same spin-up the runner will use."""
    if args.config is None:
        raise RefusedInputError("--background auto needs --area (the any-area recipe) or --config naming a recipe "
                                "on the fork's backgrounds")
    if not args.start:
        raise RefusedInputError("MISSING REQUIRED ARGUMENT: --start (UTC ISO analysis time T0)")
    import yaml

    path = resolve_config_path(args.engine, background=AREA_DEFAULT_BACKGROUND, config_arg=args.config)
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise RefusedInputError(f"Failed to parse YAML config {path}: {exc}") from exc
    src = str(cfg.get("background", "")).strip().lower()
    if src not in FORK_BACKGROUNDS:
        raise RefusedInputError(f"--background auto chooses among the fork's backgrounds {list(FORK_BACKGROUNDS)}; "
                                f"{path.name} is a {src or 'background-less'} recipe")
    admitted = [src] + [str(b).strip().lower() for b in (cfg.get("backgrounds") or [])]
    model = cfg.get("model") or {}
    if args.spinup_hours is not None:
        spin = float(args.spinup_hours)
    elif any(v is not None for v in (args.ctrl_dir, args.bg_beg, args.bg_end, args.restart_from)):
        spin = 0.0
    else:
        spin = rda_backgrounds.default_spinup_hours(src, args.physics_mode)
    return rda_backgrounds.choose_auto(
        _parse_iso_utc(args.start), admitted=admitted, window_minutes=float(model.get("window_minutes", 15)),
        spinup_hours=spin, forecast_hours=0.0 if args.skip_forecast else float(model.get("free_forecast_hours", 0)))


def _count_locations(paths) -> int:
    import netCDF4 as nc

    total = 0
    for p in paths:
        try:
            with nc.Dataset(str(p), "r") as ds:
                total += len(ds.dimensions["Location"]) if "Location" in ds.dimensions else 0
        except (OSError, KeyError):
            continue
    return total


def _fourdvar_obs_counts(obs_dir: Path, t0_dt: dt.datetime, receipt: Optional[dict] = None) -> dict:
    """Observations by kind that a 4dvar cycle at T0 used: the 15-minute radar window (its folder under
    --obs-dir, or --obs-dir itself) and the surface stations its analysis read, as its receipt counts them
    (0 when it read none; before 1.2.7 this counted the stations of build-obs's file, which the analysis
    did not read)."""
    from .engines.fourdvar.runner import resolve_radar_window_dir

    radar = resolve_radar_window_dir(obs_dir, t0_dt, 15)
    stations = int(((receipt or {}).get("surface_stations") or {}).get("stations_used") or 0)
    return {
        "radar_z": _count_locations([radar / "radar_z.nc4"]),
        "radar_vr": _count_locations([radar / "radar_vr.nc4"]),
        "radar_wind_profile_obs": 0,
        "asos": stations,
    }


FOURDVAR_LEADS_MIN = tuple(range(0, 181, 15))


def _fourdvar_publish(out_dir: Path, mesh_receipt: Path, obs_dir: Path, t0_dt: dt.datetime, bounds: Optional[str],
                      receipt: dict, region: regions.RegionProfile = regions.CONUS) -> None:
    """Maps, manifest, done marker and status of one finished 4dvar cycle (the fast engine's writers and names);
    the public word guard is the region's (woof_rda.regions)."""
    from .engines.fast import cycle_driver as fd

    cycle_id = f"c_{t0_dt:%Y%m%dT%H%MZ}"
    label = fd.DEFAULT_PUBLIC_BRAND
    fast_cfg, _, _ = load_and_validate_config("fast", background="hrrr", verify_lock=True)
    products = list(fast_cfg["site_output"]["products"])
    fc_dir = Path(receipt.get("forecast_dir") or (out_dir / "fc_3h"))
    leads = [m for m in FOURDVAR_LEADS_MIN
             if (fc_dir / f"history.{t0_dt + dt.timedelta(minutes=m):%Y-%m-%d_%H.%M.%S}.nc").is_file()]
    rendered = {"products": [], "observed_vs_forecast_sheets": []}
    if bounds and leads:
        grid_nc = Path(json.loads(mesh_receipt.read_text(encoding="utf-8"))["grid_nc"])
        rendered = fd.render_site_products_parallel(fc_dir, grid_nc, out_dir, t0_dt, bounds, leads, products,
                                                    obs_dir=None, public_label=label, out_subdir="forecast",
                                                    render_observed_sheets=False)
    elif not bounds:
        print("[4dvar] maps not drawn: pass --bounds=W,E,S,N (the map window)", file=sys.stderr, flush=True)
    ready = fd.utc_now_iso()
    manifest = {
        "schema": "rapid-update-forecast-manifest/2",
        "product": label,
        "cycle_id": cycle_id,
        "init_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_ready_utc": ready,
        "bounds_wesn": bounds,
        "products": rendered["products"],
        "control_maps": None,
        "observed_vs_forecast_sheets": [],
    }
    text = json.dumps(manifest, indent=2) + "\n"
    regions.check_public_words(text, "public/manifest.json", region)
    (out_dir / "public").mkdir(parents=True, exist_ok=True)
    (out_dir / "public" / "manifest.json").write_text(text, encoding="utf-8")
    done = {"cycle_id": cycle_id, "status": "done", "forecast_ready_utc": ready,
            "cycle_wall_s": receipt.get("total_wall_s"), "degraded": bool(receipt.get("degraded", False)),
            "maps": len(rendered["products"]), "notes": list(receipt.get("notes") or [])}
    (out_dir / "done.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    fd.write_status_files(out_dir, cycle_id, t0_dt, "complete", receipt.get("stage_wall_times_s", {}),
                          _fourdvar_obs_counts(obs_dir, t0_dt, receipt),
                          "National hourly analysis" if region.name == "conus" else "Hourly analysis", done=True,
                          public_label=label, forecast_ready_utc=ready,
                          measured_cycle_s=receipt.get("total_wall_s"), notes=receipt.get("notes"))


def _fourdvar_failed(out_dir: Path, t0_dt: dt.datetime, reason: str,
                     region: regions.RegionProfile = regions.CONUS) -> None:
    from .engines.fast import cycle_driver as fd

    try:
        fd.write_status_files(out_dir, f"c_{t0_dt:%Y%m%dT%H%MZ}", t0_dt, "failed", {}, {},
                              "National hourly analysis" if region.name == "conus" else "Hourly analysis",
                              done=False, failure_reason=regions.scrub_failure_reason(reason, region))
    except Exception:  # the failure itself is what the caller reports
        pass


def _cmd_build_obs(argv: Sequence[str]) -> int:
    from .obs import build_cycle_obs

    old_argv = sys.argv
    try:
        sys.argv = [f"{_prog()} build-obs", *argv]
        return int(build_cycle_obs.main())
    finally:
        sys.argv = old_argv


def _cmd_mesh_receipt(argv: Sequence[str]) -> int:
    from .obs import mesh_receipt

    old_argv = sys.argv
    try:
        sys.argv = [f"{_prog()} mesh-receipt", *argv]
        return int(mesh_receipt.main())
    finally:
        sys.argv = old_argv


def _cmd_sharp_acars(argv: Sequence[str]) -> int:
    from .obs import sharp_acars

    return int(sharp_acars.main(list(argv)))


def _cmd_torch_4dvar(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_4dvar

    return int(main_4dvar(argv, prog=f"{_prog()} torch-4dvar"))


def _cmd_torch_maps(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_maps

    return int(main_maps(argv, prog=f"{_prog()} torch-maps"))


def _cmd_torch_frames(argv: Sequence[str]) -> int:
    from .torch_model.cli import main_frames

    return int(main_frames(argv, prog=f"{_prog()} torch-frames"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args_list or args_list[0] in ("-h", "--help"):
            print(
                f"WOOF-RDA {__version__}: rapid data assimilation on GPUs (experimental)\n"
                f"Usage: {_prog()} <command> [options]\n"
                "Commands:\n"
                "  run             Run one analysis and forecast cycle (--engine 4dvar|fast --background rrfs|hrrr; --area global: global 4D-Var)\n"
                "  doctor          Check recipe SHA-256 locks, dependencies and free GPU memory\n"
                "  verify-receipt  Check a cycle_receipt.json (no MRMS opened, subprocess isolation, hashes)\n"
                "  build-obs       Fetch Level-II radar and ASOS surface observations for one analysis window (no MRMS)\n"
                "  mesh-receipt    Write mesh_receipt.json from a WOOF-HEX-A regional work directory\n"
                "  build-mtg       Build MTG LI flash extent density / FCI water-vapour files for the 4dvar engine\n"
                "  build-geo-wv    Build a geostationary water-vapour file (GOES, Himawari, GK-2A, MTG, SEVIRI) for the 4dvar engine\n"
                "  build-glm       Build a GOES GLM lightning flash extent density file (GOES-East or -West) for the 4dvar engine\n"
                "  build-wis2      Build surface, sounding, aircraft and radio-occultation files from the WIS2 archive for the 4dvar engine\n"
                "  build-prepbufr  Build the same files from NCEP GDAS PrepBUFR and GNSS-RO (any date since 1997)\n"
                "  build-composite Build a 2-D radar composite reflectivity file (OPERA, Nordic, UK) for the 4dvar engine\n"
                "  coverage        What the engines can run and assimilate over an --area (box, circle, cap, global)\n"
                "  sharp-acars     Aircraft ascent/descent soundings from the OU SHARP archive into an aux folder (opt-in;\n"
                "                  research and verification, cases older than 48 hours; the site states no terms)\n"
                "  torch-4dvar     4D-Var with a PyTorch forecast model, e.g. WeatherNext 2 (opt-in, experimental;\n"
                "                  needs the torch extra)\n"
                "  torch-frames    ERA5 frames on a PyTorch model's grid from the public ARCO-ERA5 store (torch extra)\n"
                "  torch-maps      Maps of a torch-4dvar run (background, analysis, increment)"
            )
            return EXIT_OK
        if args_list[0] in ("-V", "--version"):
            print(f"recast-woof-rda {__version__}")
            return EXIT_OK

        sub = args_list[0]
        rest = args_list[1:]
        if sub == "doctor":
            return _cmd_doctor(rest)
        if sub == "verify-receipt":
            return _cmd_verify_receipt(rest)
        if sub == "run":
            return _cmd_run(rest)
        if sub == "build-obs":
            return _cmd_build_obs(rest)
        if sub == "mesh-receipt":
            return _cmd_mesh_receipt(rest)
        if sub == "build-mtg":
            from .obs import mtg

            return mtg.main(rest)
        if sub == "build-geo-wv":
            from .obs import geo_wv

            return geo_wv.main(rest)
        if sub == "build-glm":
            from .obs import glm

            return glm.main(rest)
        if sub == "coverage":
            from . import coverage

            return coverage.main(rest)
        if sub == "build-wis2":
            from .obs import wis2_obs

            return wis2_obs.main(rest)
        if sub == "build-prepbufr":
            from .obs import prepbufr_obs

            return prepbufr_obs.main(rest)
        if sub == "build-composite":
            from .obs import composite

            return composite.main(rest)
        if sub == "sharp-acars":
            return _cmd_sharp_acars(rest)
        if sub == "torch-4dvar":
            return _cmd_torch_4dvar(rest)
        if sub == "torch-frames":
            return _cmd_torch_frames(rest)
        if sub == "torch-maps":
            return _cmd_torch_maps(rest)
        raise RefusedInputError(f"UNKNOWN COMMAND '{sub}': expected one of run, doctor, verify-receipt, build-obs, "
                                "mesh-receipt, build-mtg, build-geo-wv, build-glm, build-wis2, build-prepbufr, "
                                "build-composite, coverage, sharp-acars, torch-4dvar, torch-frames, torch-maps")
    except (RefusedInputError, MissingDataError, InsufficientVramError) as exc:
        print(f"REFUSED (rc={exc.exit_code}): {exc}", file=sys.stderr, flush=True)
        return int(exc.exit_code)
    except SystemExit as exc:
        if exc.code is None:
            return EXIT_OK
        return int(exc.code) if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        print("ERROR (rc=130): interrupted", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        reason = " ".join(str(exc).split())[:600] or "no message"
        code = int(getattr(exc, "exit_code", 1))          # 6: the 4D-Var window was unstable at every step
        print(f"ERROR (rc={code}): {type(exc).__name__}: {reason}", file=sys.stderr, flush=True)
        return code


if __name__ == "__main__":
    sys.exit(main())
