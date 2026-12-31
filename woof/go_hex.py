"""``woof go`` on the hex model: ``[model] engine = "hex"`` in the experiment TOML.

WHY THIS ROUTE EXISTS.  ``woof go`` is the WRF path's end-to-end workflow
(fetch, prepare, forecast, render), and it could not run the hex model at all:
a hex forecast had only its own doors (``woof hex regional``/``global``).  This
module is the hex half of ``go``.  It reads the same experiment TOML, refuses
what hex cannot do yet by name, and drives the shipped hex regional door
(:mod:`woof.hex.regional_door`) with the region the TOML draws.  It changes no
hex door and adds no preparation of its own.

THE STAGES.  Each go stage maps onto the hex regional door's stages
(:data:`STAGE_MAP`):

* ``fetch``    -> ``intermediate``: the source's files through hex's source
                  table (``woof hex sources``; the table sources fetch through
                  woof's own acquisition), decoded to WPS intermediates;
* ``prepare``  -> ``mesh``, ``init``, ``lbc``: the WPS/real.exe
                  replacement (variable-resolution mesh and static over the
                  region, initial state, boundary series; the door's
                  ``contract`` deck is on request only, ``--stage contract``);
* ``forecast`` -> ``forecast``;
* ``render``   -> ``products``.

WHAT THE TOML MEANS ON HEX.  The single ``[[domain]]`` on ``[projection]`` is
the region: its outline (the projected rectangle, through the same WRF grid
:mod:`woof.source_coverage` places for coverage) becomes the drawn fine core,
and ``dx`` the fine spacing.  ``[fetch]`` names the source and cycle, checked
by go's own :func:`woof.go_cli.checked_config_fetch_cycle`; ``run_seconds``
and ``history_interval_s`` are the forecast length and history cadence.
Physics selectors written in ``[shared]`` or the ``[[domain]]``
(``mp_physics``, ``cu_physics``, ... and the hex generation selectors) go to
``hex physics resolve`` as ``--physics KEY=VALUE``, so WRF namelist names work
unchanged; with none written the run takes the hex default (the MPAS v8.4.2
suite route, by mesh spacing and regional recipe).  WRF's digital-filter keys
(``dfi_opt``, ``dfi_nfilter``, ...) go to the forecast door's ``--dfi-*``
flags (:mod:`woof.hex.dfi`): DFL on the region, the MPAS suite route.

The forecast door's opt-ins go to the same door flags, each checked here by
the door's own reading (its refusals, word for word) before anything is
built:

* ``[nudging]`` (or its legacy alias ``[spectral_nudging]``; go's
  ``--nudging off|grid|spectral`` switches it as on the WRF engine) ->
  ``--nudging`` (:mod:`woof.hex.fdda_nudging`), whose analyses the regional door
  takes from the region's own boundary series, every ``gfdda_interval_m``;
* ``[wrf_hydro]`` (and go's ``--wrf-hydro*`` flags, which win over it) ->
  ``--wrf-hydro*`` (:mod:`woof.wrf_hydro_route`);
* ``use_adaptive_time_step`` with WRF's ``target_cfl``, ``target_hcfl``,
  ``max_step_increase_pct`` and ``starting/max/min_time_step`` ->
  ``--adaptive-timestep on`` and its ``--adaptive-*`` flags
  (:mod:`woof.hex.adaptive_dt`; WRF's -1 takes hex's defaults from the mesh
  row's step);
* ``w_damping`` / ``w_crit_cfl`` -> ``--w-damping`` / ``--w-crit-cfl``;
* ``inflow_perturbation`` and its seed, amplitude scale and faces ->
  ``--inflow-perturbation*``;
* ``spp_pbl`` (and ``spp_conv``, ``spp_lsm``) -> ``--physics spp_*=1`` on
  the WOOF column route when physics selectors are written, else the MPAS
  suite route's ``&spp`` group (:mod:`woof.hex.mpasphys.spp_v842`) in the
  route namelist beside ``&diagnostics``.

A run that writes none of them makes the regional command it always made.

WHAT IS REFUSED.  Every other key and table is refused by name, with the
parity-matrix item (``HEX-WRF-PARITY.md``) that will add it: a key hex does
not read would otherwise run the hex defaults under the name of your setting.
The default engine stays WRF: a TOML without ``[model]`` never reaches here.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

#: go stage -> the hex regional door's stages that do its work.
STAGE_MAP: Mapping[str, tuple[str, ...]] = {
    "fetch": ("intermediate",),
    "prepare": ("mesh", "init", "lbc"),
    "forecast": ("forecast",),
    "render": ("products",),
}

#: Tables the hex route reads.  ``[output]`` is read for its format keys only.
READ_TABLES = ("model", "experiment", "projection", "domain", "shared", "fetch", "output", "static", "nudging",
               "spectral_nudging", "wrf_hydro")

#: Tables with no hex equivalent on the go route yet, each with the matrix item that adds it.
REFUSED_TABLES: Mapping[str, str] = {
    "ensemble": "go ensembles on hex are matrix item 3.3 (stream, multi-run and go-job for hex); "
                "`woof hex global --members` runs hex members today",
    "relocation": "a moving nest on hex is `woof hex moving` (matrix A.9); its go route is matrix item 3.3",
    "perturbation": "initial theta bubbles are WRF idealized-case inputs; hex ideal cases are matrix A.8 "
                    "(partial, no user door)",
    "tiles": "out-of-core tiles are N/A on the mesh (matrix A.17): the mesh partitions instead",
    "devices": "multi-card hex runs are `woof hex regional --samehost-devices`; the go mapping is matrix item 3.3",
    "simulated_radar": "the simulated-radar door for hex is matrix item 2.7",
    "radar_heating": "radar latent heating has no hex item yet (matrix A.10, missing)",
    "spectral_numerics": "WRF spectral numerics have no hex equivalent (hex runs MPAS dynamics, matrix A.8)",
    "physics_params": "per-scheme parameter tables have no hex go mapping yet (matrix item 1.3)",
    "case_data": "[case_data] is the WRF preparation's input table; hex prepares through its own "
                 "mesh/init doors from [fetch]",
    "ingest": "[ingest] is WRF ingest policy; hex ingests through its source table",
    "lineage": "cyclone lineage is a WRF go provenance table; hex storm workflows are `woof hex moving`",
}

#: [experiment] keys the hex route reads.
EXPERIMENT_KEYS = ("name", "start_time", "run_seconds")
#: [experiment] keys accepted only at the value that makes them inert on hex.
EXPERIMENT_INERT = {"restart_interval_s": 0.0}
#: [[domain]] keys the hex route reads.
DOMAIN_KEYS = ("nx", "ny", "dx", "dy", "history_interval_s")
#: [[domain]] keys accepted only at their root-domain values (one domain, no parent).
DOMAIN_ROOT = {"grid_id": 1, "parent_id": 0, "i_parent_start": 1, "j_parent_start": 1,
               "parent_grid_ratio": 1, "parent_time_step_ratio": 1, "specified": True, "nested": False}
#: [fetch] keys hex reads (source, cycle, forecast_start_hour; initial_source, an Earth-2 analysis row the run starts
#: from at [experiment].start_time, to the minute, with source and cycle its boundaries) or that are WRF go's
#: advisory download hints: hex's own source door decides what to fetch.
FETCH_KEYS = ("source", "cycle", "forecast_start_hour", "hours", "area", "out", "cadence", "initial_source")
#: [projection] keys the region outline reads (the WRF root grid :mod:`woof.source_coverage` places).
PROJECTION_KEYS = ("map_proj", "ref_lat", "ref_lon", "truelat1", "truelat2", "stand_lon")
#: [output] keys the hex forecast door reads (``woof.output_formats``).
OUTPUT_KEYS = ("formats", "icechunk_store", "icechunk_delete_after_commit")

#: Keys refused by name with their reason, wherever they are written.
_VERTICAL = ("hex takes its vertical grid from the regional row's vertical_spec (countries/tc55-v1.json); "
             "a WRF eta ladder has no hex mapping yet (3.1 follow-up)")
_STEP = ("hex steps at the mesh row's dt (`--dt row`), the step its regional class is minted at; "
         "use_adaptive_time_step = true runs WRF's adaptive step from it (`--adaptive-timestep on`)")
KEY_REASONS: Mapping[str, str] = {
    **{key: _VERTICAL for key in ("nz", "e_vert", "eta_levels", "ztop", "p_top", "hybrid_opt", "etac",
                                  "auto_levels_opt", "max_dz", "dzbot", "dzstretch_s", "dzstretch_u")},
    **{key: _STEP for key in ("time_step", "time_step_fract_num", "time_step_fract_den")},
    "max_dom": "nests are N/A on the mesh (matrix A.9): one variable-resolution mesh",
    "partial_nest": "a partial nest on hex is matrix item 5.6",
    "spec_bdy_width": "hex's regional zones are MPAS's fixed nSpecZone=2/nRelaxZone=5 (matrix A.9)",
    "spec_zone": "hex's regional zones are MPAS's fixed nSpecZone=2/nRelaxZone=5 (matrix A.9)",
    "relax_zone": "hex's regional zones are MPAS's fixed nSpecZone=2/nRelaxZone=5 (matrix A.9)",
    "blend_width": "hex's regional zones are MPAS's fixed nSpecZone=2/nRelaxZone=5 (matrix A.9)",
    "feedback": "nest feedback is N/A on the mesh (matrix item 5.8)",
    "smooth_option": "nest feedback smoothing is N/A on the mesh (matrix item 5.8)",
    "multi_perturb": "WRF-Solar EPS on hex is the MPAS suite route's &wrfsolar_eps (`woof hex forecast --physics config_multi_perturb=true ...`, global and regional, matrix item 5.5); the go route has no mapping yet",
    "grid_fdda": ("WRF's &fdda controls on the go route are the [nudging] table (mode = \"grid\" for grid_fdda = 1, "
                  "\"spectral\" for 2), which hex reads"),
}

#: [shared]/[[domain]] keys that become forecast-door flags (_forecast_options), each read at the door's own words.
W_DAMPING_KEYS = ("w_damping", "w_crit_cfl")
INFLOW_KEYS = ("inflow_perturbation", "inflow_perturbation_seed", "inflow_perturbation_amplitude_scale",
               "inflow_perturbation_faces")
#: WRF's adaptive-step keys -> the forecast door's --adaptive-* flags; WRF's -1 (and an unwritten key) is hex's
#: default from the mesh row's step.  Read with use_adaptive_time_step = false only at their WRF defaults.
ADAPTIVE_FLAGS = {"target_cfl": "--adaptive-target-cfl", "target_hcfl": "--adaptive-target-hcfl",
                  "max_step_increase_pct": "--adaptive-max-increase-pct"}
ADAPTIVE_STEPS = {"starting_time_step": "--adaptive-starting-dt", "max_time_step": "--adaptive-max-dt",
                  "min_time_step": "--adaptive-min-dt"}
ADAPTIVE_DEFAULTS: Mapping[str, Any] = {"target_cfl": 1.2, "target_hcfl": 0.84, "max_step_increase_pct": 5,
                                        "starting_time_step": -1, "starting_time_step_den": 0, "max_time_step": -1,
                                        "max_time_step_den": 0, "min_time_step": -1, "min_time_step_den": 0,
                                        "step_to_output_time": True, "adaptation_domain": 1}
ADAPTIVE_KEYS = ("use_adaptive_time_step", *ADAPTIVE_DEFAULTS)
SPP_KEYS = ("spp_conv", "spp_pbl", "spp_lsm")
FORECAST_KEYS = (*W_DAMPING_KEYS, *INFLOW_KEYS, *ADAPTIVE_KEYS, *SPP_KEYS)
#: The [nudging] table a go run hands the forecast door's --nudging, beside the region outline.
NUDGING_CONFIG = "go-nudging.toml"
#: go's --wrf-hydro flags, read as the WRF engine reads them (the command line wins over a [wrf_hydro] table).
WRF_HYDRO_FLAGS = ("wrf_hydro", "wrf_hydro_output", "wrf_hydro_gpu_exchange", "wrf_hydro_version")


#: [static.highres] terrain_source values -> ``woof hex regional --terrain-source``.  The WRF registry ids
#: and the hex door's names are both accepted; "auto", 3DEP and SRTM have no hex fetcher.
TERRAIN_SOURCE_NAMES: Mapping[str, str] = {"glo30": "glo30", "copernicus-dem-glo30": "glo30",
                                           "gem15-dtm": "gem15-dtm", "gem15-dsm": "gem15-dsm"}
#: [static.highres] keys accepted only at the value that makes them inert when only terrain is replaced.
STATIC_INERT: Mapping[str, Any] = {"fields": "terrain", "landcover_source": "auto", "soil_source": "soilgrids",
                                   "lcz_pervious": "urban", "on_refuse": "error"}


#: WRF's digital-filter keys the hex forecast door runs (``woof hex forecast --dfi-*``, woof.hex.dfi), written in
#: [shared] or the [[domain]]; WRF's other DFI keys are read at the values a hex run matches (woof.hex.dfi.INERT_KEYS).
DFI_FLAG_KEYS = ("dfi_opt", "dfi_nfilter", "dfi_cutoff_seconds", "dfi_bckstop_seconds", "dfi_fwdstop_seconds",
                 "dfi_savehydmeteors")
DFI_OTHER_KEYS = ("time_step_dfi", "moist_adv_dfi_opt", "dfi_constant_bc", "dfi_write_filtered_input",
                  "dfi_write_dfi_history", "dfi_time_dim")


def _dfi_request(dfi: Mapping[str, Any], *, hours: Any, physics: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """The --dfi-* flags a go TOML's DFI keys become, and the refusals (empty, with dfi_opt 0 or absent)."""

    from woof.hex.dfi import DfiOptions, inert_refusal, validate

    selector = dfi.get("dfi_opt", 0)
    if not selector:
        return {}, []
    refusals = [f"[shared]/[[domain]] {message}" for key, value in dfi.items()
                if key in DFI_OTHER_KEYS and (message := inert_refusal(key, value)) is not None]
    if type(selector) is not int or selector not in (1, 2, 3):
        return {}, refusals + [f"dfi_opt = {selector!r}: WRF's dfi_opt is 0, 1 (DFL), 2 (DDFI) or 3 (TDFI)"]
    if selector in (2, 3):
        refusals.append(f"dfi_opt = {selector}: DDFI and TDFI integrate backward from the analysis, and a hex go "
                        "run is a limited-area region with no boundary values before it; use dfi_opt = 1 (DFL), "
                        "or `woof hex forecast --dfi-opt 2|3` on a global mesh")
    if physics:
        refusals.append(f"dfi_opt with physics selectors ({', '.join(physics)}): the digital filter runs on the "
                        "MPAS v8.4.2 suite route only, and physics selectors on the go route take the WOOF column "
                        "route; drop the selectors (the region runs the hex default MPAS suite)")
    flags = {key: dfi[key] for key in DFI_FLAG_KEYS if key in dfi}
    if selector == 1 and not flags.get("dfi_bckstop_seconds"):
        # WRF's go configuration carries a zero backward stop; DFL reads none.
        flags.pop("dfi_bckstop_seconds", None)
    if not refusals:
        try:
            options = DfiOptions(**{key: value for key, value in flags.items()})
            validate(options, run_seconds=None if hours is None else float(hours))
        except (TypeError, ValueError) as error:
            refusals.append(f"[shared]/[[domain]] DFI keys: {error}")
    return flags, refusals


class HexGoRefusal(ValueError):
    """A go request the hex route will not half-run; the message names the matrix item."""


# ---------------------------------------------------------------------------
# the engine switch
# ---------------------------------------------------------------------------
def read_document(config) -> dict | None:
    """The TOML at ``config``, or None when it is not a readable TOML file.

    None leaves the launch to the WRF path, which reports an unreadable file in
    its own words exactly as before this route existed."""

    if config is None:
        return None
    path = Path(config)
    if path.name == "namelist.input" or not path.is_file():
        return None
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    return document if isinstance(document, dict) else None


def configured_engine(config) -> str:
    """``"hex"`` when CONFIG's ``[model]`` table names hex; ``"wrf"`` otherwise (and when it has none)."""

    document = read_document(config)
    if document is None or "model" not in document:
        return "wrf"
    from woof.config import model_engine
    try:
        return model_engine(document["model"], where=f"[model] of {config}")
    except ValueError as error:
        raise HexGoRefusal(str(error)) from None


# ---------------------------------------------------------------------------
# the go flags
# ---------------------------------------------------------------------------
#: go flags the hex route reads.  ``prepare_only`` stops after the prepare stages;
#: ``render_products`` takes ``none`` (end at the history frames).
READ_FLAGS = frozenset({"config", "outdir", "dry_run", "cycle", "card", "prepare_only", "render_products",
                        "output_config", "output_format", "icechunk_store", "icechunk_delete_after_commit",
                        "explain", "command", "handler", "func", "nudging", *WRF_HYDRO_FLAGS})

#: go flags with no hex route yet, by the matrix item that adds them.
FLAG_ITEMS: Mapping[str, str] = {
    "restart": "3.2 (`woof resume` / `woof branch` for hex checkpoints)",
    "members": "3.3 (go ensembles for hex; `woof hex global --members` today)",
    "storm_nests": "A.9 (nests are N/A on the mesh; `woof hex moving` follows storms)",
    "nest_at": "A.9 (nests are N/A on the mesh; `woof hex add-nest` hangs a WRF child)",
    "hydro": "NextGen hydro has no hex coupling (WRF-Hydro routing on hex is [wrf_hydro] or --wrf-hydro)",
    "lakes": "1.4 follow-up (hex lakes: `--physics sf_lake_physics=1` with `--surface-statics` on the WOOF column route)",
    "wind_farms": "3.1 follow-up (`woof hex forecast --wind-farms` exists; go does not forward it yet)",
    "tiles": "A.17 (out-of-core tiles are N/A on the mesh)",
    "smoke": "3.1 follow-up (smoke runs on the hrrrv5 suite through `woof hex regional`)",
    "prepared_root": "3.3 (go-job and prepared bundles for hex)",
    "branch_from": "3.2 (`woof branch` for hex)",
    "resume_ensemble": "3.3",
    "restart_roster": "3.3",
    "readiness": "3.3",
    "grib2": "2.8 (hex GRIB2 export)",
    "render_section": "2.7 / 3.1 follow-up (hex products draw no vertical section)",
}


def _go_defaults() -> dict[str, Any]:
    from woof.go_cli import register_cli

    parser = argparse.ArgumentParser(add_help=False)
    register_cli(parser.add_subparsers(dest="command"))
    go = parser._subparsers._group_actions[0].choices["go"]
    return {action.dest: action.default for action in go._actions if action.dest != "help"}


def refuse_flags(args) -> None:
    """Refuse, by name, every go flag set away from its default that the hex route does not read."""

    defaults = _go_defaults()
    named = []
    if getattr(args, "command", None) == "ensemble":
        named.append("woof ensemble (3.3: go ensembles for hex; `woof hex global --members` today)")
    for dest, default in defaults.items():
        if dest in READ_FLAGS or not hasattr(args, dest):
            continue
        value = getattr(args, dest)
        if value == default:
            continue
        flag = "--" + dest.replace("_", "-")
        item = FLAG_ITEMS.get(dest, "3.3 (the rest of go's workflow flags for hex)")
        named.append(f"{flag} ({item})")
    products = getattr(args, "render_products", None)
    if products is not None and str(products).strip().lower() != "none":
        named.append("--products other than 'none' (hex draws its own product set; "
                     "a go product list on hex is a 3.1 follow-up)")
    if named:
        raise HexGoRefusal("[model] engine = 'hex' does not run these woof go flags yet: "
                           + "; ".join(named) + ".  Drop them, or run the WRF engine.")


# ---------------------------------------------------------------------------
# the TOML
# ---------------------------------------------------------------------------
def _physics_keys() -> frozenset[str]:
    from woof.hex.physics_suites import engine_selector_aliases, generation_keys

    return frozenset(engine_selector_aliases()) | frozenset(generation_keys())


def _diagnostics_keys() -> dict[str, tuple[str, bool]]:
    """WRF's severe-weather diagnostic keys -> (the MPAS v8.4.2 suite route's &diagnostics option, logical?).

    The route (woof.hex.mpasdiag) reads WRF's options under ``config_<wrf name>`` in &diagnostics: AFWA,
    lightning, HAILCAST and nwp_diagnostics.  WRF writes the switches as integers 0/1, the route as logicals."""
    from woof.hex.mpasdiag import afwa_diag_v842 as afwa, hailcast_diag_v842 as hailcast
    from woof.hex.mpasdiag import lightning_diag_v842 as lightning, nwp_diag_v842 as nwp

    logical = {*afwa.OPTION.values(), afwa.QNG_GATE_OPTION, afwa.ICING_OPT_IN, hailcast.OPTION, nwp.OPTION}
    options = (*afwa.OPTIONS, *lightning.OPTIONS, *hailcast.OPTIONS, nwp.OPTION)
    return {option[len("config_"):]: (option, option in logical) for option in options}


def _diagnostics_literal(key: str, value: Any, logical: bool) -> tuple[str | None, str | None]:
    """The Fortran literal of one diagnostics value, or a refusal."""
    if logical:
        if isinstance(value, bool) or value in (0, 1):
            return (".true." if bool(value) else ".false."), None
        return None, f"{key} = {value!r}: a switch, 0/1 or true/false"
    if isinstance(value, bool):
        return None, f"{key} = {value!r}: a number, not a switch"
    if isinstance(value, (int, float)):
        return repr(value), None
    return "'" + str(value).replace("'", "") + "'", None


def diagnostics_namelist(diagnostics: Mapping[str, str], spp: Mapping[str, str] | None = None) -> str:
    """The route namelist a go run's severe-weather keys (&diagnostics) and MPAS-suite SPP switches (&spp) become;
    a run without SPP writes the &diagnostics group alone, as it always did."""
    text = ""
    for group, options in (("diagnostics", diagnostics), ("spp", spp or {})):
        if options:
            text += f"&{group}\n" + "".join(f" {option} = {value}\n" for option, value in options.items()) + "/\n"
    return text


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _forecast_options(features: Mapping[str, Any], *, physics: Mapping[str, Any]
                      ) -> tuple[list[str], dict[str, str], list[str]]:
    """The forecast-door flags WRF's w_damping, inflow perturbation, adaptive-step and SPP keys become, the &spp
    options for the MPAS suite route, and the refusals, read through the door's own resolvers (their words)."""
    from types import SimpleNamespace

    from woof.hex.forecast_door import ForecastDoorRefusal, _resolve_inflow_perturbation, _resolve_w_damping

    where = "[shared]/[[domain]]"
    flags: list[str] = []
    spp_options: dict[str, str] = {}
    refusals: list[str] = []
    # w_damping / w_crit_cfl -> --w-damping / --w-crit-cfl
    if any(key in features for key in W_DAMPING_KEYS):
        switch, crit = features.get("w_damping", 0), features.get("w_crit_cfl")
        if not _number(switch) or switch not in (0, 1):
            refusals.append(f"{where} w_damping = {switch!r}: WRF's w_damping is 0 or 1")
        elif crit is not None and not _number(crit):
            refusals.append(f"{where} w_crit_cfl = {crit!r}: a Courant number")
        else:
            try:
                limit = _resolve_w_damping(SimpleNamespace(w_damping=bool(switch), w_crit_cfl=crit))
            except ForecastDoorRefusal as error:
                refusals.append(f"{where} w_damping/w_crit_cfl: {error}")
            else:
                if limit is not None:
                    flags.append("--w-damping")
                    if crit is not None:
                        flags.append(f"--w-crit-cfl={float(crit)!r}")
    # inflow_perturbation and its controls -> --inflow-perturbation*
    if any(key in features for key in INFLOW_KEYS):
        switch = features.get("inflow_perturbation", False)
        seed = features.get("inflow_perturbation_seed")
        scale = features.get("inflow_perturbation_amplitude_scale")
        faces = features.get("inflow_perturbation_faces")
        if not isinstance(switch, bool):
            refusals.append(f"{where} inflow_perturbation = {switch!r}: true or false")
        elif seed is not None and (not _number(seed) or not isinstance(seed, int)):
            refusals.append(f"{where} inflow_perturbation_seed = {seed!r}: a non-negative integer")
        elif scale is not None and not _number(scale):
            refusals.append(f"{where} inflow_perturbation_amplitude_scale = {scale!r}: a number")
        else:
            try:
                options = _resolve_inflow_perturbation(SimpleNamespace(
                    inflow_perturbation=switch, inflow_perturbation_seed=seed,
                    inflow_perturbation_amplitude_scale=scale, inflow_perturbation_faces=faces))
            except ForecastDoorRefusal as error:
                refusals.append(f"{where} inflow_perturbation: {error}")
            else:
                if options is not None:
                    flags.append("--inflow-perturbation")
                    for key, value in (("seed", seed), ("amplitude-scale", scale), ("faces", faces)):
                        if value is not None:
                            flags.append(f"--inflow-perturbation-{key}={value!r}" if key == "amplitude-scale"
                                         else f"--inflow-perturbation-{key}={value}")
    # use_adaptive_time_step and WRF's adaptive controls -> --adaptive-timestep on and --adaptive-*
    adaptive = features.get("use_adaptive_time_step", False)
    if not isinstance(adaptive, bool):
        refusals.append(f"{where} use_adaptive_time_step = {adaptive!r}: true or false")
    elif not adaptive:
        for key, default in ADAPTIVE_DEFAULTS.items():
            if key in features and (features[key] != default
                                     or isinstance(features[key], bool) != isinstance(default, bool)):
                refusals.append(f"{where} {key} = {features[key]!r}: read only with use_adaptive_time_step = true "
                                "(it would be accepted and never read)")
    else:
        flags.append("--adaptive-timestep=on")
        for key, flag in ADAPTIVE_FLAGS.items():
            if key in features:
                value = features[key]
                if not _number(value) or (key == "max_step_increase_pct" and not isinstance(value, int)):
                    refusals.append(f"{where} {key} = {value!r}: a number")
                else:
                    flags.append(f"{flag}={value!r}" if isinstance(value, float) else f"{flag}={value}")
        from fractions import Fraction
        for key, flag in ADAPTIVE_STEPS.items():
            whole, den = features.get(key, -1), features.get(key + "_den", 0)
            if not (_number(whole) and isinstance(whole, int) and _number(den) and isinstance(den, int)):
                refusals.append(f"{where} {key} = {whole!r} / {key}_den = {den!r}: whole numbers (WRF's rational "
                                "pair)")
            elif whole == -1 and den == 0:
                continue  # WRF's unset: hex's default from the mesh row's step (woof.hex.adaptive_dt)
            elif whole <= 0 or den < 0:
                refusals.append(f"{where} {key} = {whole} / {key}_den = {den}: a step is a positive number of "
                                "seconds (or -1 for hex's default from the mesh row's step)")
            else:
                flags.append(f"{flag}={Fraction(whole, den) if den else Fraction(whole)}")
        if features.get("step_to_output_time", True) is not True:
            refusals.append(f"{where} step_to_output_time = {features['step_to_output_time']!r}: hex's adaptive "
                            "step always lands on every history frame (woof.hex.adaptive_dt has no frame "
                            "interpolation)")
        if features.get("adaptation_domain", 1) != 1:
            refusals.append(f"{where} adaptation_domain = {features['adaptation_domain']!r}: a hex go run is one "
                            "domain (1)")
    # spp_conv / spp_pbl / spp_lsm -> --physics spp_*=1 (WOOF column route) or &spp (MPAS suite route)
    chosen = []
    for key in SPP_KEYS:
        if key in features:
            value = features[key]
            if not _number(value) or value not in (0, 1):
                refusals.append(f"{where} {key} = {value!r}: WRF's {key} is 0 or 1")
            elif value:
                chosen.append(key)
    if chosen and physics:
        flags += [f"--physics={key}=1" for key in chosen]
    elif chosen:
        from woof.hex.mpasphys.spp_v842 import GROUP, resolve
        try:
            resolve({GROUP: {f"config_{key}": True for key in chosen}})
        except ValueError as error:
            refusals.append(f"{where} {', '.join(chosen)}: {error}")
        else:
            spp_options = {f"config_{key}": ".true." for key in chosen}
    return flags, spp_options, refusals


def nudging_table(row: Mapping[str, Any]) -> str:
    """The [nudging] TOML the forecast door's --nudging reads (woof.hex.fdda_nudging.load_config)."""
    lines = ["[nudging]"]
    nested = {}
    for key in sorted(row):
        if isinstance(row[key], dict):
            nested[key] = row[key]
        else:
            lines.append(f"{key} = {json.dumps(row[key])}")
    for key, table in nested.items():
        for name in sorted(table, key=str):
            lines.append(f"\n[nudging.{key}.{json.dumps(str(name))}]")
            value = table[name]
            for inner in sorted(value) if isinstance(value, dict) else ():
                lines.append(f"{inner} = {json.dumps(value[inner])}")
    return "\n".join(lines) + "\n"


def _nudging_request(document: Mapping[str, Any], mode: str | None) -> tuple[str | None, list[str]]:
    """The [nudging] table (go's --nudging switch applied as the WRF engine applies it) the forecast door reads, or
    None when nudging is off; refused, before anything is built, in woof.hex.fdda_nudging's own words."""
    if "nudging" in document and "spectral_nudging" in document:
        return None, ["[nudging] and [spectral_nudging]: choose one [nudging] table; [spectral_nudging] is its "
                      "legacy alias"]
    row = document.get("nudging", document.get("spectral_nudging"))
    if mode == "off":
        return None, []
    if mode is not None:
        row = dict(row or {})
        row.update(enabled=True, mode=mode)
        if mode == "grid":
            row["convention"] = "wrf"
    if row is None:
        return None, []
    if not isinstance(row, dict):
        return None, [f"[nudging]: must be a table, got {row!r}"]
    try:
        table = nudging_table(row)
    except (TypeError, ValueError) as error:
        return None, [f"[nudging]: {error}"]
    import tempfile

    from woof.hex.fdda_nudging import load_config, refusals

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / NUDGING_CONFIG
        path.write_text(table, encoding="utf-8")
        try:
            controls = load_config(path)
        except (ValueError, TypeError) as error:
            return None, [f"[nudging]: {error}"]
    if controls is None:
        return None, []  # enabled = false: off, as on the WRF engine
    problems = refusals(controls, limited_area=True)
    if problems:
        return None, [f"[nudging]: {problem}" for problem in problems]
    return table, []


def _wrf_hydro_request(document: Mapping[str, Any], args, source: str) -> tuple[dict[str, Any] | None, list[str]]:
    """WRF-Hydro's settings: go's --wrf-hydro* flags over the [wrf_hydro] table (woof.wrf_hydro_route), or None."""
    from woof.wrf_hydro_route import VERSIONS, read_table

    table = None
    if "wrf_hydro" in document:
        try:
            table = read_table(Path(source))
        except ValueError as error:
            return None, [str(error)]
        if table is None:
            return None, [f"[wrf_hydro] in {source}: the table is read from the TOML file itself, which could not be "
                          "read"]

    def flag(name):
        return None if args is None else getattr(args, name, None)

    namelist, output = flag("wrf_hydro"), flag("wrf_hydro_output")
    gpu, version = flag("wrf_hydro_gpu_exchange"), flag("wrf_hydro_version")
    if namelist is None and table is not None:
        namelist, output = table["namelist"], output or table.get("output_dir")
    if gpu is None and table is not None:
        gpu = table["gpu_exchange"]
    if version is None and table is not None:
        version = table["version"]
    if namelist is None:
        refusals = []
        if gpu is not None:
            refusals.append("--[no-]wrf-hydro-gpu-exchange without --wrf-hydro: there is no exchange to place")
        if version is not None:
            refusals.append("--wrf-hydro-version without --wrf-hydro: there is no routing to select")
        if output is not None:
            refusals.append("--wrf-hydro-output without --wrf-hydro: there is no routing to write")
        return None, refusals
    if version is not None and version not in VERSIONS:
        return None, [f"--wrf-hydro-version {version!r}: use one of {list(VERSIONS)}"]
    return {"namelist": str(Path(namelist).expanduser().absolute()),
            "output": None if output is None else str(Path(output).expanduser().absolute()),
            "gpu_exchange": gpu, "version": version}, []


def _chem_reason(key: str) -> str | None:
    from woof.config import CHEM_RUN_FIELDS, FIRE_RUN_FIELDS

    if key in FIRE_RUN_FIELDS or key == "ifire":
        return "SFIRE on hex is matrix item 6.1"
    if key in CHEM_RUN_FIELDS or key.startswith(("chem", "emiss", "bio_emiss")):
        return ("chemistry from go on hex waits on the hex chem route on the default suite "
                "(P4, in flight) and GOCART oxidants on the mesh (matrix item 6.2)")
    return None


#: WRF observation-nudging keys (RunConfig's obs_* and their window), which a hex go run hands to the forecast
#: door's --obs-nudging as an [fdda] table (woof.hex.obs_nudging).
OBS_NUDGING_EXTRA_KEYS = ("max_obs", "fdda_start", "fdda_end")
OBS_NUDGING_CONFIG = "go-obs-nudging.toml"


def _obs_nudging_key(key: str) -> bool:
    return key.startswith("obs_") or key in OBS_NUDGING_EXTRA_KEYS


def obs_nudging_table(controls: Mapping[str, Any], *, base_dir: Path) -> str:
    """The [fdda] TOML the forecast door reads, obs_inputfile (default OBS_DOMAIN101) anchored beside the config."""

    row = dict(controls)
    name = Path(str(row.get("obs_inputfile") or "OBS_DOMAIN101")).expanduser()
    row["obs_inputfile"] = str(name if name.is_absolute() else (base_dir / name).absolute())
    lines = ["[fdda]"]
    for key in sorted(row):
        lines.append(f"{key} = {json.dumps(row[key])}")
    return "\n".join(lines) + "\n"


def _check_obs_nudging_table(table: str) -> None:
    """The forecast door's own reading of the table (unknown keys, refused controls), before any preparation."""
    import tempfile

    from woof.hex.obs_nudging import load_config, refusals

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / OBS_NUDGING_CONFIG
        path.write_text(table, encoding="utf-8")
        try:
            problems = refusals(load_config(path))
        except ValueError as error:
            raise HexGoRefusal(f"obs_nudge_* keys: {error}") from None
    if problems:
        raise HexGoRefusal("obs_nudge_* keys: " + "; ".join(str(problem) for problem in problems))


def _key_refusal(table: str, key: str) -> str:
    reason = KEY_REASONS.get(key) or _chem_reason(key) or (
        "it has no hex mapping on the go route (hex runs MPAS dynamics and its own namelist; "
        "a WRF dynamics or namelist key would be silently dropped)")
    return f"[{table}] {key}: {reason}"


def _terrain_request(static: Any, *, source: str, base_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """The ``[static.highres]`` block as a hex terrain request (or None), and what it asks that hex cannot do.

    The block is validated by the WRF path's own parser (:func:`woof.static.highres_production.
    parse_static_table`); hex then accepts the part its mesh stage runs (``woof hex static-highres``
    terrain: GLO-30, GEM-15) and refuses the rest by name."""

    if not isinstance(static, dict):
        return None, [f"[static]: must be a table, got {static!r}"]
    refusals = [f"[static] {key}: hex builds its static from WPS_GEOG in the mesh stage and takes no "
                "external static or geography root on the go route" for key in static if key != "highres"]
    table = static.get("highres")
    if table is None or not isinstance(table, dict):
        return None, refusals or ["[static] declares no [static.highres] table"]
    table = dict(table)
    wanted = table.get("terrain_source")
    if wanted == "glo30":
        table["terrain_source"] = "copernicus-dem-glo30"  # the WRF registry id, which its parser knows
    from woof.static.highres_production import parse_static_table
    try:
        config = parse_static_table({"highres": table}, source=source, base_dir=base_dir)
    except ValueError as error:
        return None, refusals + [str(error)]
    if refusals or config is None or not config.enabled:
        return None, refusals
    for key, inert in STATIC_INERT.items():
        value = table.get(key, inert)  # unwritten is the terrain-only run the hex mesh stage makes
        if value != inert:
            refusals.append(f"[static.highres] {key} = {value!r}: the hex mesh stage replaces terrain only "
                            f"(`woof hex static-highres --terrain`); {key} is accepted only as {inert!r}, "
                            "so it is not silently dropped (hex land use is `woof hex static-highres --landuse`)")
    if "terrain_source" not in table:
        refusals.append("[static.highres] terrain_source: name it (glo30, gem15-dtm, gem15-dsm); hex has no 'auto'")
    elif TERRAIN_SOURCE_NAMES.get(str(wanted)) is None:
        refusals.append(f"[static.highres] terrain_source = {wanted!r}: hex static-highres serves "
                        f"{', '.join(sorted(set(TERRAIN_SOURCE_NAMES.values())))} (3DEP, SRTM and 'auto' "
                        "have no hex fetcher)")
    if refusals:
        return None, refusals
    return {"source": TERRAIN_SOURCE_NAMES[str(wanted)], "cache_root": str(config.cache_root),
            "max_dx_m": config.max_dx_m}, []


def read_request(document: Mapping[str, Any], *, source: str = "CONFIG", args=None) -> dict[str, Any]:
    """The hex request a go TOML makes, every unread key refused by name (all at once).

    ``args`` are go's parsed flags: ``--nudging`` and ``--wrf-hydro*`` change what the tables ask, as on the WRF
    engine."""

    refusals: list[str] = []
    for name in document:
        if name in READ_TABLES:
            continue
        reason = REFUSED_TABLES.get(name, "it has no hex equivalent on the go route yet")
        refusals.append(f"[{name}]: {reason}")
    experiment = document.get("experiment")
    if not isinstance(experiment, dict):
        raise HexGoRefusal(f"{source} must carry an [experiment] table (name, start_time, run_seconds)")
    for key, value in experiment.items():
        if key in EXPERIMENT_KEYS or (key in EXPERIMENT_INERT and value == EXPERIMENT_INERT[key]):
            continue
        refusals.append(_key_refusal("experiment", key) if key not in EXPERIMENT_INERT else
                        f"[experiment] {key} = {value!r}: hex checkpoints from go are matrix item 3.2")
    domains = document.get("domain")
    if not isinstance(domains, list) or not domains:
        raise HexGoRefusal(f"{source} must carry one [[domain]] table: the region the hex mesh refines")
    if len(domains) > 1:
        refusals.append(f"{len(domains)} [[domain]] tables: nests are N/A on the mesh (matrix A.9, "
                        "'multi-domain trees in woof go'): one variable-resolution mesh carries the "
                        "refinement, so draw the fine region as the one [[domain]]; `woof hex add-nest` "
                        "hangs a WRF child under a hex run")
    domain = domains[0]
    physics: dict[str, Any] = {}
    observation: dict[str, Any] = {}
    dfi: dict[str, Any] = {}
    features: dict[str, Any] = {}  # FORECAST_KEYS: forecast-door opt-ins (_forecast_options)
    physics_keys = _physics_keys()
    # WRF's severe-weather diagnostics (AFWA, lightning, HAILCAST, nwp_diagnostics) run on the MPAS v8.4.2 suite
    # route's &diagnostics; the go run hands them to the regional door as a --physics-namelist holding only that
    # group, so the region keeps its default MPAS suite (woof.hex.physics_default.ROUTE_ONLY_GROUPS).
    diagnostics_keys = _diagnostics_keys()
    diagnostics: dict[str, str] = {}
    diagnostic_values: dict[str, Any] = {}  # compared by value: haildt = 60 and 60.0 are one setting

    def diagnostic(table: str, key: str, value: Any) -> None:
        option, logical = diagnostics_keys[key]
        text, refusal = _diagnostics_literal(key, value, logical)
        same = text if logical or isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)
        if refusal is not None:
            refusals.append(f"[{table}] {refusal}")
        elif option in diagnostic_values and diagnostic_values[option] != same:
            refusals.append(f"{key} differs between [shared] and [[domain]]; a hex mesh runs one setting")
        elif option not in diagnostics:
            diagnostics[option] = text
            diagnostic_values[option] = same

    for key, value in domain.items():
        if key in DOMAIN_KEYS:
            continue
        if _obs_nudging_key(key):
            observation[key] = value
            continue
        if key in DOMAIN_ROOT:
            if value != DOMAIN_ROOT[key]:
                refusals.append(f"[[domain]] {key} = {value!r}: a hex go run is one root domain (matrix A.9)")
            continue
        if key in physics_keys:
            physics[key] = value
            continue
        if key in diagnostics_keys:
            diagnostic("domain", key, value)
            continue
        if key in DFI_FLAG_KEYS or key in DFI_OTHER_KEYS:
            dfi[key] = value
            continue
        if key in FORECAST_KEYS:
            features[key] = value
            continue
        refusals.append(_key_refusal("domain", key))
    shared = document.get("shared") or {}
    for key, value in shared.items():
        if _obs_nudging_key(key):
            if key in observation and observation[key] != value:
                refusals.append(f"{key} is {value!r} in [shared] and {observation[key]!r} in [[domain]]; "
                                "a hex mesh runs one observation-nudging configuration")
            observation.setdefault(key, value)
            continue
        if key in diagnostics_keys and key not in physics_keys:
            diagnostic("shared", key, value)
            continue
        if key in physics_keys:
            if key in physics and physics[key] != value:
                refusals.append(f"{key} is {value!r} in [shared] and {physics[key]!r} in [[domain]]; "
                                "a hex mesh runs one physics selection")
            physics.setdefault(key, value)
            continue
        if key in DFI_FLAG_KEYS or key in DFI_OTHER_KEYS:
            if key in dfi and dfi[key] != value:
                refusals.append(f"{key} is {value!r} in [shared] and {dfi[key]!r} in [[domain]]; "
                                "a hex mesh runs one digital filter")
            dfi.setdefault(key, value)
            continue
        if key in FORECAST_KEYS:
            if key in features and features[key] != value:
                refusals.append(f"{key} is {value!r} in [shared] and {features[key]!r} in [[domain]]; "
                                "a hex mesh runs one setting")
            features.setdefault(key, value)
            continue
        refusals.append(_key_refusal("shared", key))
    output = document.get("output") or {}
    for key in output:
        if key not in OUTPUT_KEYS:
            refusals.append(f"[output] {key}: hex history writes its own streams; a go field selection on "
                            "hex has no matrix item yet (3.1 follow-up)")
    terrain = None
    if "static" in document:
        terrain, static_refusals = _terrain_request(document["static"], source=source,
                                                    base_dir=Path(source).expanduser().absolute().parent)
        refusals.extend(static_refusals)
    fetch = document.get("fetch")
    if not isinstance(fetch, dict) or "source" not in fetch or "cycle" not in fetch:
        refusals.append("[fetch] source and cycle: the hex route fetches the named source's cycle and "
                        "starts from it")
        fetch = {}
    for key in fetch:
        if key not in FETCH_KEYS:
            refusals.append(f"[fetch] {key}: the hex source door has no such request "
                            "(hex fetches through `woof hex sources`; 3.1 follow-up)")
    projection = document.get("projection")
    if not isinstance(projection, dict):
        refusals.append("[projection]: the hex route draws its region from the [[domain]] on this projection")
    else:
        for key in projection:
            if key not in PROJECTION_KEYS:
                refusals.append(f"[projection] {key}: the hex region outline reads only "
                                f"{', '.join(PROJECTION_KEYS)}")
        for key in PROJECTION_KEYS:
            if key not in projection:
                refusals.append(f"[projection] {key}: the hex route needs it to place the region")
    for key in ("nx", "ny", "dx", "history_interval_s"):
        if key not in domain:
            refusals.append(f"[[domain]] {key}: the hex route needs it (region size, fine spacing, "
                            "history cadence)")
    if "dy" in domain and "dx" in domain and float(domain["dy"]) != float(domain["dx"]):
        refusals.append("[[domain]] dy differs from dx: the hex fine spacing is one number")
    for key in ("start_time", "run_seconds"):
        if key not in experiment:
            refusals.append(f"[experiment] {key}: the hex route needs it")
    dfi_flags, dfi_refusals = _dfi_request(dfi, physics=physics, hours=experiment.get("run_seconds"))
    refusals.extend(dfi_refusals)
    forecast_flags, spp, option_refusals = _forecast_options(features, physics=physics)
    refusals.extend(option_refusals)
    nudging, nudging_refusals = _nudging_request(document, getattr(args, "nudging", None))
    refusals.extend(nudging_refusals)
    wrf_hydro, hydro_refusals = _wrf_hydro_request(document, args, source)
    refusals.extend(hydro_refusals)
    if "--adaptive-timestep=on" in forecast_flags:
        # The forecast door's own list of what the adaptive step cannot run with (woof.hex.adaptive_dt.INCOMPATIBLE).
        from types import SimpleNamespace

        from woof.hex.adaptive_dt import refusal as adaptive_refusal
        problem = adaptive_refusal(SimpleNamespace(
            adaptive_timestep="on", nudging=nudging, wrf_hydro=None if wrf_hydro is None else wrf_hydro["namelist"],
            obs_nudging=dict(observation) if observation.get("obs_nudge_opt", 0) else None))
        if problem is not None:
            refusals.append(f"use_adaptive_time_step = true: {problem}")
    if diagnostics and physics:
        refusals.append(
            f"{', '.join(o[len('config_'):] for o in diagnostics)} with physics selectors "
            f"({', '.join(physics)}): the severe-weather diagnostics run on the MPAS v8.4.2 suite route only, and "
            "physics selectors on the go route take the WOOF column route, which has no &diagnostics writer. "
            "Drop the selectors (the region runs the hex default MPAS suite), or run `woof hex regional` with "
            "--forecast-arg=--physics-namelist=F where F names an MPAS suite in &physics and holds &diagnostics")
    if refusals:
        raise HexGoRefusal(f"{source} asks the hex engine for what it cannot run yet:\n  - "
                           + "\n  - ".join(refusals))
    start = experiment["start_time"]
    if not isinstance(start, datetime) or start.tzinfo is not None:
        raise HexGoRefusal(f"[experiment] start_time = {start!r}: write an offset-free TOML datetime "
                           "(UTC, e.g. 2025-05-30T12:00:00), as the WRF experiment loader requires")
    if start.second or start.microsecond:
        raise HexGoRefusal(f"[experiment] start_time = {start.isoformat()}: the hex route starts at a whole minute "
                           "(the regional door's --cycle is YYYY-MM-DDTHH or, for an Earth-2 analysis row, "
                           "YYYY-MM-DDTHH:MM)")
    run_seconds = float(experiment["run_seconds"])
    if run_seconds <= 0 or run_seconds % 3600:
        raise HexGoRefusal(f"[experiment] run_seconds = {run_seconds:g}: a hex regional run lasts whole hours "
                           "(one boundary file per source hour)")
    history = float(domain["history_interval_s"])
    if history <= 0 or history % 60:
        raise HexGoRefusal(f"[[domain]] history_interval_s = {history:g}: hex history is in whole minutes")
    return {"name": str(experiment.get("name") or Path(source).stem),
            "start_time": experiment["start_time"], "hours": int(run_seconds // 3600),
            "history_every_minutes": int(history // 60), "projection": dict(projection),
            "nx": int(domain["nx"]), "ny": int(domain["ny"]), "dx_m": float(domain["dx"]),
            "fetch": dict(fetch), "physics": physics, "terrain": _scoped(terrain, float(domain["dx"])),
            # obs_nudge_opt = 1 runs WRF observation nudging on the mesh (matrix 5.2) on either route: the WOOF
            # column route when physics keys are written, else the hex default MPAS suite; off, the obs_* keys are
            # inert, as they are on the WRF path.
            "obs_nudging": (dict(observation) if observation.get("obs_nudge_opt", 0) else None),
            "output_table": bool(output), "output": dict(output),
            # Only a run that asks for a severe-weather diagnostic carries the key: every other request is unchanged.
            **({"diagnostics": diagnostics} if diagnostics else {}),
            # Only a run that turns the digital filter on carries the key.
            **({"dfi": dfi_flags} if dfi_flags else {}),
            # Only a run that asks for a forecast-door opt-in carries its key: every other request is unchanged.
            **({"forecast_flags": forecast_flags} if forecast_flags else {}),
            **({"spp": spp} if spp else {}),
            **({"nudging": nudging} if nudging is not None else {}),
            **({"wrf_hydro": wrf_hydro} if wrf_hydro is not None else {})}


def _scoped(terrain: dict[str, Any] | None, dx_m: float) -> dict[str, Any] | None:
    """``max_dx_m`` scopes the block to domains at or below that spacing, as it does on the WRF path."""

    if terrain is None:
        return None
    limit = terrain.get("max_dx_m")
    if limit is not None and dx_m > float(limit):
        return None
    return {key: value for key, value in terrain.items() if key != "max_dx_m"}


def region_polygon(projection: Mapping[str, Any], nx: int, ny: int, dx_m: float, *,
                   per_side: int = 16) -> dict[str, Any]:
    """The [[domain]]'s outline on its projection, as a hex drawn-shape polygon row.

    The grid is the one :func:`woof.source_coverage._root_grid` places for go's
    coverage checks (centred on ref_lat/ref_lon as WPS places a root), and the
    outline runs along its mass-cell edges, so the hex fine core covers every
    cell the WRF domain would."""

    from woof.static.projection import is_latlon_map_proj
    from woof.source_coverage import _root_grid

    if is_latlon_map_proj(projection.get("map_proj")):
        raise HexGoRefusal("[projection] map_proj is lat-lon: a global or lat-lon run on hex is "
                           "`woof hex global`; its go route is a 3.1 follow-up")
    grid = _root_grid(dict(projection), nx, ny, dx_m)
    lo_x, hi_x, lo_y, hi_y = 0.5, nx + 0.5, 0.5, ny + 0.5
    path = []
    for k in range(per_side):
        path.append((lo_x + (hi_x - lo_x) * k / per_side, lo_y))
    for k in range(per_side):
        path.append((hi_x, lo_y + (hi_y - lo_y) * k / per_side))
    for k in range(per_side):
        path.append((hi_x - (hi_x - lo_x) * k / per_side, hi_y))
    for k in range(per_side):
        path.append((lo_x, hi_y - (hi_y - lo_y) * k / per_side))
    vertices = []
    for x, y in path:
        lat, lon = grid.ij_to_latlon(x, y)
        vertices.append([round(float(lat), 6), round(((float(lon) + 180.0) % 360.0) - 180.0, 6)])
    return {"kind": "polygon", "vertices_deg": vertices}


def background_km(fine_dx_m: float, *, target_km: float = 120.0) -> float:
    """The halving ladder that holds ``fine_dx_m`` as a rung: fine * 2^k nearest the mesh door's 120 km."""

    fine_km = float(fine_dx_m) / 1000.0
    if fine_km <= 0:
        raise HexGoRefusal(f"[[domain]] dx = {fine_dx_m!r} is not a spacing")
    k = max(0, round(math.log2(target_km / fine_km)))
    return fine_km * 2 ** k


def _cycle_and_lead(request: Mapping[str, Any], args) -> tuple[datetime, int]:
    from woof.go_cli import GoRefusal, checked_config_fetch_cycle

    fetch = dict(request["fetch"])
    lead = fetch.get("forecast_start_hour", 0)
    if isinstance(lead, bool) or not isinstance(lead, int) or lead < 0:
        # Checked here for every run: with --cycle the shared check below skips its own lead check.
        raise HexGoRefusal(f"[fetch] forecast_start_hour = {lead!r} must be a nonnegative integer")
    flag = getattr(args, "cycle", None)
    if flag is not None:
        fetch["cycle"] = flag
    # A --cycle re-times the run as go's own --cycle does: the start becomes the cycle plus its
    # lead, so the saved start_time is checked against the saved cycle only.
    start = request["start_time"] if flag is None else None
    initial = fetch.get("initial_source")
    if initial is not None:
        from woof.fetch import source_takes_minute_cycle
        if not isinstance(initial, str) or not source_takes_minute_cycle(initial):
            raise HexGoRefusal(
                f"[fetch].initial_source = {initial!r}: the hex route starts from an Earth-2 analysis row made at the "
                "start time (earth2-aida, earth2-healda-v2), with [fetch].source and cycle its boundaries; "
                "remove initial_source to start from the source's own cycle")
    try:
        cycle = checked_config_fetch_cycle(fetch, start_time=start, analysis_start=initial is not None)
    except GoRefusal as error:
        raise HexGoRefusal(str(error)) from None
    return cycle, lead


def _analysis_start(request: Mapping[str, Any], args, cycle: datetime, lead: int) -> datetime:
    """The start an ``initial_source`` run takes its analysis at: ``[experiment].start_time`` (any minute inside the
    hour after the boundary cycle plus its lead, checked by checked_config_fetch_cycle), or with a ``--cycle``
    flag that re-times the run, the flag's cycle plus the lead."""
    from datetime import timedelta

    if getattr(args, "cycle", None) is not None:
        return cycle + timedelta(hours=lead)
    return request["start_time"]


def work_dir(args, config: Path) -> Path:
    """go's output root: ``--outdir``, else ``<config-stem>-go`` beside the config (go's own default)."""

    outdir = getattr(args, "outdir", None)
    return Path(outdir).expanduser().absolute() if outdir is not None else \
        config.expanduser().absolute().with_name(f"{config.stem}-go")


def diagnostics_path(shape: Path) -> Path:
    """The &diagnostics namelist a go run writes beside its region outline."""
    return Path(shape).with_name("go-diagnostics.namelist")


def regional_argv(request: Mapping[str, Any], args, config: Path, *, shape: Path) -> list[str]:
    """The ``woof hex regional`` command this go run is."""

    cycle, lead = _cycle_and_lead(request, args)
    initial = request["fetch"].get("initial_source")
    if initial is None and cycle.minute:
        raise HexGoRefusal(
            f"cycle {cycle:%Y-%m-%dT%H:%M} is off the hour: the hex regional door starts a source at a whole-hour "
            "cycle; to start at the minute, name the Earth-2 analysis row as [fetch].initial_source "
            "(earth2-aida, earth2-healda-v2) with a whole-hour boundary source and cycle")
    if initial is not None:
        # The start is the analysis row's own analysis at the start time (to the minute); [fetch].source and cycle
        # are the boundaries, read on their own clock by the door (regional_door.boundary_plan).
        from woof.fetch import cycle_text
        from woof.source_adapters import canonical_source_token

        start = _analysis_start(request, args, cycle, lead)
        head = ["--cycle", cycle_text(start), "--source", canonical_source_token(str(initial)),
                "--boundary-source", str(request["fetch"]["source"]), "--boundary-cycle", cycle_text(cycle)]
    else:
        head = ["--cycle", cycle.strftime("%Y-%m-%dT%H"), "--source", str(request["fetch"]["source"])]
    argv = ["regional", "--shape", str(shape), *head, "--hours", str(request["hours"]),
            "--history-every-minutes", str(request["history_every_minutes"]),
            "--fine-dx-m", repr(request["dx_m"]), "--background-km", repr(background_km(request["dx_m"])),
            "--work-dir", str(work_dir(args, config))]
    if lead and initial is None:
        argv += ["--lead-hours", str(lead)]
    if getattr(args, "card", None):
        argv += ["--card", str(args.card)]
    terrain = request.get("terrain")
    if terrain is not None:
        argv += ["--terrain-source", terrain["source"], "--terrain-cache-root", terrain["cache_root"]]
    for key, value in request["physics"].items():
        text = str(value).lower() if isinstance(value, bool) else str(value)
        argv += [f"--forecast-arg=--physics={key}={text}"]
    if request.get("obs_nudging") is not None:
        argv += [f"--forecast-arg=--obs-nudging={work_dir(args, config) / OBS_NUDGING_CONFIG}"]
    if request.get("diagnostics") or request.get("spp"):
        argv += [f"--forecast-arg=--physics-namelist={diagnostics_path(shape)}"]
    for key, value in (request.get("dfi") or {}).items():
        argv += [f"--forecast-arg=--{key.replace('_', '-')}={value}"]
    argv += [f"--forecast-arg={flag}" for flag in request.get("forecast_flags") or ()]
    if request.get("nudging") is not None:
        # The regional door nudges toward the region's own boundary series (no --nudging-analysis named).
        argv += [f"--forecast-arg=--nudging={work_dir(args, config) / NUDGING_CONFIG}"]
    hydro = request.get("wrf_hydro")
    if hydro is not None:
        output = hydro["output"] or str(work_dir(args, config) / "wrf_hydro_output")
        argv += [f"--forecast-arg=--wrf-hydro={hydro['namelist']}", f"--forecast-arg=--wrf-hydro-output={output}"]
        if hydro["gpu_exchange"] is not None:
            argv += ["--forecast-arg=--" + ("" if hydro["gpu_exchange"] else "no-") + "wrf-hydro-gpu-exchange"]
        if hydro["version"] is not None:
            argv += [f"--forecast-arg=--wrf-hydro-version={hydro['version']}"]
    from woof.output_formats import argument_values
    argv += argument_values(args)
    if request.get("output_table") and getattr(args, "output_config", None) is None:
        argv += ["--output-config", str(config)]
    products = getattr(args, "render_products", None)
    if getattr(args, "prepare_only", False):
        argv += ["--skip", "forecast", "--skip", "products"]
    elif products is not None and str(products).strip().lower() == "none":
        argv += ["--no-products"]
    else:
        deletes = (getattr(args, "icechunk_delete_after_commit", None)
                   or (request.get("output") or {}).get("icechunk_delete_after_commit") is True)
        if deletes:
            # The products stage reads the history frames after the forecast; deleting each frame
            # once the store commits it would leave the products nothing to draw.
            raise HexGoRefusal("icechunk_delete_after_commit deletes the history frames the hex products "
                               "stage reads after the forecast; add --products none, or keep the frames")
    return argv


def plan(args, *, config: Path | None = None, document: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The hex go plan: the stage map, the region and the regional command (no files written)."""

    config = Path(config if config is not None else args.config)
    document = document if document is not None else read_document(config)
    if document is None:
        raise HexGoRefusal(f"{config} is not a readable experiment TOML")
    refuse_flags(args)
    request = read_request(document, source=str(config), args=args)
    root = work_dir(args, config)
    shape = root / "go-region.json"
    polygon = region_polygon(request["projection"], request["nx"], request["ny"], request["dx_m"])
    argv = regional_argv(request, args, config, shape=shape)
    table = None
    if request.get("obs_nudging") is not None:
        table = obs_nudging_table(request["obs_nudging"], base_dir=config.expanduser().absolute().parent)
        _check_obs_nudging_table(table)
    stages = {go: [hex_stage for hex_stage in hex_stages
                   if not (getattr(args, "prepare_only", False) and hex_stage in ("forecast", "products"))
                   and not ("--no-products" in argv and hex_stage == "products")]
              for go, hex_stages in STAGE_MAP.items()}
    return {"schema": "woof.go-hex-plan/v1", "engine": "hex", "config": str(config),
            "name": request["name"], "stages": stages, "region": polygon,
            "fine_dx_m": request["dx_m"], "hours": request["hours"], "physics": request["physics"],
            # Only a [static.highres] terrain block adds the key: every other go plan is unchanged.
            **({"terrain": request["terrain"]} if request.get("terrain") else {}),
            **({"diagnostics_namelist": diagnostics_namelist(request.get("diagnostics") or {}, request.get("spp"))}
               if request.get("diagnostics") or request.get("spp") else {}),
            **({"obs_nudging": table} if table is not None else {}),
            **({"nudging": request["nudging"]} if request.get("nudging") is not None else {}),
            "work_dir": str(root), "regional_argv": argv,
            "command": "woof hex " + " ".join(shlex.quote(part) for part in argv)}


def launch(args, *, observer=None) -> int:
    """Run ``woof go CONFIG`` on the hex engine through the hex regional door."""

    if observer is not None:
        raise HexGoRefusal("the run-plan event stream for a hex go run is matrix item 3.3; "
                           "run `woof go CONFIG` directly")
    value = plan(args)
    if getattr(args, "dry_run", False):
        print(json.dumps(value, indent=2))
        return 0
    root = Path(value["work_dir"])
    root.mkdir(parents=True, exist_ok=True)
    shape = root / "go-region.json"
    shape.write_text(json.dumps(value["region"], indent=2) + "\n", encoding="utf-8")
    if value.get("diagnostics_namelist"):
        diagnostics_path(shape).write_text(value["diagnostics_namelist"], encoding="utf-8")
    (root / "go-hex-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    if "obs_nudging" in value:
        (root / OBS_NUDGING_CONFIG).write_text(value["obs_nudging"], encoding="utf-8")
    if "nudging" in value:
        (root / NUDGING_CONFIG).write_text(value["nudging"], encoding="utf-8")
    print(f"go: engine hex, {value['name']}: {value['command']}", flush=True)
    from woof.hex.cli import main as hex_main

    started = time.monotonic()
    code = int(hex_main(list(value["regional_argv"])) or 0)
    elapsed = time.monotonic() - started
    print(f"go: engine hex finished with exit {code} in {elapsed:.1f} s; receipt "
          f"{root / 'regional-receipt.json'}", file=sys.stderr if code else sys.stdout, flush=True)
    return code


__all__ = ["HexGoRefusal", "STAGE_MAP", "background_km", "configured_engine", "launch", "plan",
           "read_request", "refuse_flags", "region_polygon"]
