"""MPAS-Ocean v8.4.2's analysis members in the forward mode (``ocn_analysis_*``).

What ``mpas_ocn_analysis_driver.F`` does around the forward mode's steps, for
the members the port carries (:data:`PORTED`), word for word against v8.4.2's
own ``ocean_model`` (``tools/mpas_ocean_native``,
``tests/test_mpas_ocean_analysis_members.py``):

- set-up (``ocn_analysis_init``): each enabled member's pool (its Registry
  var_struct, ``globalStatsAM``: every field zero, as MPAS allocates it) and
  its init (``ocn_init_global_stats`` writes ``stats_readme.txt``); its
  compute alarm (``config_AM_<name>_compute_interval``: ``'output_interval'``
  computes when its output stream's alarm rings; ``'dt'`` or an interval
  rings from the output stream's ``reference_time``, or
  ``config_start_time`` without a stream);
- startup (``ocn_analysis_compute_startup``): ``compute_on_startup``, then
  ``write_on_startup`` (only after a startup compute, as v8.4.2 skips it
  otherwise);
- after each step (``ocn_analysis_compute`` then ``ocn_analysis_write``):
  every member whose alarm rings computes, then every member's output
  stream whose alarm rings is written (one ``Time`` record each,
  :mod:`woof.hex.mpas_ocean.stream_io_v842`).

A member enabled but not ported is refused by name
(:func:`woof.hex.mpas_ocean.stream_io_v842.read_namelist`), as is a set-up
v8.4.2 stops on (``MPAS_LOG_CRIT``: a named stream that does not exist,
``'output_interval'`` without a stream).

globalStats (``ocn_compute_global_stats``, one block: ``nCellsSolve =
nCells``): area- and volume-weighted sums, sums of squares, minima, maxima,
column-sum extrema, averages and rms of 31 fields, the global areas and
volumes, the CFL number, the volume change and the fresh-water conservation
check; with ``config_AM_globalStats_text_file`` the ``stats_*.txt`` rows
(gfortran's ``ES24.14``). Every reduction is a sequential loop in MPAS's
block-local element order on the device (``analysis_v842.cu``); a field of
an inactive package (MPAS's unassociated pointer) contributes zeros.

Quirk (``woof_global_stats_land_ice_area``, QUIRKS.md): v8.4.2 divides the
land-ice fields' sums by ``landIceFloatingAreaSum`` whenever the land-ice
fluxes are on, so a run with them on and no floating ice writes 0/0 (NaN)
averages and rms. ``'v842'`` (exact mode) keeps it; ``'zero'`` (correct mode)
writes 0 over no floating area.

surfaceAreaWeightedAverages and layerVolumeWeightedAverage
(``ocn_compute_surface_area_weighted_averages``,
``ocn_compute_layer_volume_weighted_averages``): compute_mask's seven
latitude/longitude regions, the area-weighted averages, minima and maxima of
30 surface fields and the volume-weighted ones of 26 fields at each layer
and over the column (the active-tracer budget rows with
``config_compute_active_tracer_budgets`` and activeTracers on), one
sequential loop per region, level and field.

Quirk (``woof_layer_volume_max``, QUIRKS.md): v8.4.2 writes each region's
volume maxima as the maximum of the layer MINIMA. ``'v842'`` (exact mode)
keeps it; ``'max'`` (correct mode) takes the maximum of the layer maxima.

mixedLayerDepths (``ocn_compute_mixed_layer_depths``, one thread per cell):
the temperature- and density-threshold depths (the reference value
interpolated in pressure at ``config_AM_mixedLayerDepths_reference_pressure``,
then the first level departing from it by the threshold) and the
temperature- and density-gradient depths (|dv/dp|, smoothed in place, then
the first level reaching the threshold), through interp_bw_levels' linear,
quadratic or cubic fit. A column that never reaches a threshold falls back
to the deepest level (thresholds) or the largest gradient's zTop.

Quirk (``woof_mld_density_gradient_fallback``, QUIRKS.md): v8.4.2's
density-gradient fallback takes ``maxloc`` of the level-index column, so it
is always the deepest level filled. ``'v842'`` (exact mode) keeps it;
``'gradient'`` (correct mode) takes the largest gradient, as the temperature
path does.

Quirk (``woof_mld_quadratic_endpoints``, QUIRKS.md): interp_bw_levels'
quadratic (``config_AM_mixedLayerDepths_interp_method = 2``) builds its
inverse for the right-hand side (y1, y0, slope) but fills it (y0, y1,
slope), so the curve takes y1 at x0 and y0 at x1 (the cubic fills it in the
inverse's order). ``'v842'`` (exact mode) keeps it; ``'endpoints'`` (correct
mode) fills it in the inverse's order, so the curve passes through both
points with the slope at x0.

timeSeriesStats, the Custom instance (:class:`TimeSeriesStats`):
``ocn_bootstrap_time_series_stats`` right after the input read (each real
field with a Time dimension in the member's output stream becomes one
buffer per reference time, ``time<instance>_<op>_<field>[_<b>]``, a copy of
the field as the read left it; the counters, ``xtime_start`` and
``xtime_end`` join the stream; other fields stay as they are), then at the
analysis init ``get_alarms`` and ``set_alarms`` (MPAS's clock alarms
emulated on whole seconds), and at each compute the counters and times,
``operateNr_<op>`` (avg, min, max, sum, sos; elementwise on the device) and
``timer_checking``, whose flags take effect at the next compute. The
restart stream, months or years in an interval, a var_struct in the
stream and a port restart are refused, as are the Daily, Monthly and
Climatology instances (not ported).

transectTransport (``ocn_init_transect_transport``,
``ocn_compute_transect_transport``): the masks, signs and groups of the
``transects`` var_struct, read from an input stream of the streams file
(the file's edges in global order, taken to the block-local order), then
per computed transect and level the sum over its masked edges, in MPAS's
block-local order, of sign * normalVelocity * dvEdge * 0.5 * (h1 + h2) *
1e-6 (Sv) down to maxLevelEdgeTop, and the column's total (one thread per
transect and level, the edges looped in order). A transect whose masks'
maximum is not positive is skipped (its rows stay 0).

Quirk (``woof_transect_transport_group``, QUIRKS.md): v8.4.2's Registry
fixes nTransects, nTransectGroups and maxTransectsInGroup to 1; its SMIOL
cannot read the 1-d text fields transectNames and transectGroupNames (it
logs "1-d char variables not yet implemented in SMIOL" and stops, SIGSEGV),
so the group names stay blank and only ``transect_group = ''`` names a
group; with no group of the configured name (the default ``'all'``) it
reads an unset group index (SIGSEGV); and it adds a transect's sums at its
position in the group, not its own index. ``'refuse'`` (exact mode)
refuses a file with more than one transect or group, a stream reading the
text fields and a group name no entry has; ``'all'`` (correct mode) reads
the names and the file's counts, takes every transect for ``'all'`` or
``''`` when no group has that name, and writes each transect's sums in its
own row.

Quirks (QUIRKS.md), each ``'v842'`` in exact mode:
``woof_time_series_stats_first_window`` ('reset' in correct mode: a cold
start's first window starts at its first sample; v8.4.2 accumulates it onto
the bootstrap copy, so min, max, sum and sos take in words the counter does
not count); ``woof_time_series_stats_duration_truncation`` ('duration': a
duration longer than its repeat is truncated to it; v8.4.2 sets the repeat
to the reset interval); ``woof_time_series_stats_reset_xtime_end`` ('end': a
window's first sample sets xtime_end; v8.4.2 leaves the previous window's).
"""
from __future__ import annotations

import math
import warnings
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

from . import stream_io_v842 as sio
from .tend_v842 import COMPILE_OPTIONS, PRECISIONS, _precision_of, launch_options

SOURCE_FILES = (
    "src/core_ocean/analysis_members/mpas_ocn_analysis_driver.F:388-929",
    "src/core_ocean/analysis_members/mpas_ocn_global_stats.F:75-1575",
    "src/core_ocean/analysis_members/mpas_ocn_surface_area_weighted_averages.F:124-547",
    "src/core_ocean/analysis_members/mpas_ocn_layer_volume_weighted_averages.F:131-586",
    "src/core_ocean/analysis_members/mpas_ocn_mixed_layer_depths.F:124-559",
    "src/core_ocean/analysis_members/mpas_ocn_time_series_stats.F:183-2317",
    "src/core_ocean/analysis_members/mpas_ocn_transect_transport.F:75-324",
    "src/core_ocean/mode_forward/mpas_ocn_forward_mode.F:509-613",
)
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
#: the analysis members the port runs (their Registry names)
PORTED = ("globalStats", "surfaceAreaWeightedAverages", "layerVolumeWeightedAverage", "mixedLayerDepths",
          "timeSeriesStatsCustom", "transectTransport")
#: each ported member's Registry var_struct
STRUCTS = {"globalStats": "globalStatsAM", "surfaceAreaWeightedAverages": "surfaceAreaWeightedAveragesAM",
           "layerVolumeWeightedAverage": "layerVolumeWeightedAverageAM", "mixedLayerDepths": "mixedLayerDepthsAM",
           "timeSeriesStatsCustom": "timeSeriesStatsAM", "transectTransport": "transectTransportAM"}
LAND_ICE_AREA_KEY = "woof_global_stats_land_ice_area"
LAND_ICE_AREA_VALUES = ("v842", "zero")
VOLUME_MAX_KEY = "woof_layer_volume_max"
VOLUME_MAX_VALUES = ("v842", "max")
MLD_FALLBACK_KEY = "woof_mld_density_gradient_fallback"
MLD_FALLBACK_VALUES = ("v842", "gradient")
MLD_QUADRATIC_KEY = "woof_mld_quadratic_endpoints"
MLD_QUADRATIC_VALUES = ("v842", "endpoints")


def module_source(precision: str = "r4") -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {sorted(PRECISIONS)}")
    body = files("woof.hex.mpas_ocean").joinpath("analysis_v842.cu").read_text(encoding="utf-8")
    return ("#define MPAS_RKIND8 1\n" if precision == "r8" else "") + body


@lru_cache(maxsize=None)
def _module_on(device: int, precision: str, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(precision), options, None, f"ocn_analysis_v842_{precision}.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _launch(precision: str, name: str, n: int, args: tuple) -> None:
    import cupy as cp
    if n > 0:
        _module_on(cp.cuda.Device().id, precision, launch_options()).get_function(name)(
            ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), args)


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def _key(member: str, option: str) -> str:
    return f"config_AM_{member}_{option}"


def enabled(config: dict) -> tuple[str, ...]:
    """The ported members ``config`` enables."""
    return tuple(m for m in PORTED if config.get(_key(m, "enable")))


def land_ice_area_zero(configs: dict) -> bool:
    """``woof_global_stats_land_ice_area``: 'zero' (correct mode) averages the
    land-ice fields to 0 over no floating area; 'v842' (exact mode) divides by it."""
    value = quirk_corrections.option(configs, LAND_ICE_AREA_KEY)
    if value not in LAND_ICE_AREA_VALUES:
        _refuse(LAND_ICE_AREA_KEY, value, "globalStats averages the land-ice fields over no floating area as "
                "v8.4.2 does (0/0) or as zero", f"{LAND_ICE_AREA_KEY} = 'v842' | 'zero'")
    return value == "zero"


def _associated(name: str, active: set[str]) -> bool:
    """Whether v8.4.2 allocates ``name`` (its pointer is associated) under the active packages."""
    packages = sio.registry()["fields"][name]["packages"]
    return not packages or bool(set(packages.split(";")) & active)


# ---------------------------------------------------------------- the schedule


class Analysis:
    """The enabled members of one run: their pools in ``pools``, their
    alarms on ``clock``, their output streams and text files under ``out``."""

    def __init__(self, *, pools: dict, config: dict, configs: dict, clock, streams: dict | None, out,
                 attributes: dict, interval_seconds, restart: bool = False, bootstrap: dict | None = None,
                 inputs: dict | None = None):
        """``streams``: the streams file's analysis output streams (None
        without a streams file); ``inputs``: its other input streams (the
        transects); ``restart``: a continued run, whose member
        files in ``out`` are appended to; ``bootstrap``: :func:`tss_bootstrap`'s
        copies (a timeSeriesStats instance's buffers start from them)."""
        self.pools, self.config, self.configs, self.clock = pools, config, configs, clock
        self.restart = restart
        self.out = Path(out)
        self.attributes = attributes
        self.members = enabled(config)
        self.written: set[str] = set()
        self.alarms: dict[str, tuple[str, int | None, int]] = {}
        self.streams: dict[str, dict | None] = {}
        self.series: dict[str, TimeSeriesStats] = {}
        self.transects: dict | None = None
        precision = _precision_of(pools["state"]["layerThickness"])
        owners: dict[str, str] = {}
        for member in self.members:
            name = config[_key(member, "output_stream")]
            stream = None
            if _tss_instance(member) is not None:
                if name == "none":
                    _refuse(_key(member, "output_stream"), name, "v8.4.2 stops: a time series stats stream cannot "
                            "be 'none' (MPAS_LOG_CRIT)", f"{_key(member, 'output_stream')} = '<stream>'")
                if restart:
                    _refuse(_key(member, "enable"), True, "a timeSeriesStats instance's windows are not carried "
                            "across the port's restart", f"{_key(member, 'enable')} = .false. in a continued run")
            if name != "none":
                if name in owners:
                    _refuse(_key(member, "output_stream"), name, f"{owners[name]} already writes this stream; "
                            "members sharing one stream (one write per alarm, each startup write forced) are not "
                            "ported", "a <stream> of each member's own in streams.ocean")
                owners[name] = member
                if streams is None:
                    _refuse(_key(member, "output_stream"), name, "without a streams file only the output stream "
                            "is written; a member's stream needs its <stream> in streams.ocean",
                            "--streams streams.ocean, or 'none'")
                if name in ("output", "restart", "input", "mesh"):
                    _refuse(_key(member, "output_stream"), name, "a member written into the forward mode's own "
                            "streams is not ported", "a <stream> of the member's own in streams.ocean, or 'none'")
                stream = streams.get(name)
                if stream is None:
                    _refuse(_key(member, "output_stream"), name, "v8.4.2 stops: the stream does not exist "
                            "(MPAS_LOG_CRIT)", f"a <stream name=\"{name}\"> in streams.ocean, or 'none'")
                if not stream["file"]:
                    _refuse(f"streams.{name}.filename_template", None, "the stream names no file",
                            'filename_template="<name>.nc"')
                if "$" in stream["file"]:
                    _refuse(f"streams.{name}.filename_template", stream["file"],
                            "one output file is written; a template with time stamps is not expanded",
                            'filename_template="<name>.nc" (and filename_interval="none")')
            if stream is not None:
                stream = {**stream, "name": name,
                          "every": interval_seconds(stream["interval"], f"streams.{name}.output_interval")}
                stream["reference"] = (clock.seconds(stream["reference_time"], f"streams.{name}.reference_time")
                                       if stream.get("reference_time") else clock.start)
                _on_steps(clock, stream["every"], stream["reference"], f"streams.{name}.output_interval")
            self.streams[member] = stream
            interval = config[_key(member, "compute_interval")]
            if interval == "output_interval":
                if stream is None:
                    _refuse(_key(member, "compute_interval"), interval, "v8.4.2 stops: 'output_interval' "
                            "without an output stream (MPAS_LOG_CRIT)", f"{_key(member, 'output_stream')} = "
                            "'<stream>', or a compute interval")
                self.alarms[member] = ("stream", None, 0)
            else:
                # (the 'dt' alarm, too, rings from the stream's reference time, as ocn_analysis_init sets it)
                every = clock.step if interval == "dt" else interval_seconds(interval, _key(member,
                                                                                            "compute_interval"))
                if every is None:
                    _refuse(_key(member, "compute_interval"), interval, "the member needs a compute alarm",
                            f"{_key(member, 'compute_interval')} = 'output_interval', 'dt' or '[DDDD_]hh:mm:ss'")
                reference = clock.start if stream is None else stream["reference"]
                _on_steps(clock, every, reference, _key(member, "compute_interval"))
                self.alarms[member] = ("clock", every, reference)
            if _tss_instance(member) is not None:
                self.series[member] = TimeSeriesStats(member, config=config, configs=configs, clock=clock,
                                                      stream=stream, pools=pools, bootstrap=bootstrap or {},
                                                      interval_seconds=interval_seconds, precision=precision)
                continue
            if member == "transectTransport":
                # ocn_init_transect_transport (the transects input stream is read at every start, as MPAS
                # reads its initial_only streams, so a continued run reads it again)
                transects = read_transects(inputs, pools, configs)
                pools["transectTransportAM"], self.transects = transect_pool(
                    transects, precision, int(pools["mesh"]["nVertLevels"]))
                continue
            struct = STRUCTS[member]
            if struct not in pools:
                pools[struct] = _member_pool(struct, precision, int(pools["mesh"]["nVertLevels"]),
                                             int(pools["mesh"]["nCells"]))
            if member == "globalStats":
                check_global_stats(pools, configs)
            elif member == "surfaceAreaWeightedAverages":
                _surface_rows(pools, configs)
            elif member == "layerVolumeWeightedAverage":
                _layer_rows(pools, configs)
                layer_volume_max_of_maxes(configs)
            elif member == "mixedLayerDepths":
                _mld_settings(config, configs)
                _mld_inputs(pools)
        if "globalStats" in self.members and config[_key("globalStats", "text_file")]:
            self._text_dir().mkdir(parents=True, exist_ok=True)
            (self._text_dir() / "stats_readme.txt").write_text(_README, encoding="utf-8")

    def _text_dir(self) -> Path:
        return self.out / self.config[_key("globalStats", "directory")]

    def _stream_rings(self, member: str) -> bool:
        stream = self.streams[member]
        if stream is None:
            return False
        every = stream["every"]
        return every is not None and (self.clock.now - stream["reference"]) % every == 0

    def compute(self, member: str) -> None:
        if member in self.series:
            self.series[member].compute(self.clock)
        elif member == "surfaceAreaWeightedAverages":
            compute_surface_area_weighted_averages(pools=self.pools, configs=self.configs)
        elif member == "layerVolumeWeightedAverage":
            compute_layer_volume_weighted_averages(pools=self.pools, configs=self.configs)
        elif member == "mixedLayerDepths":
            compute_mixed_layer_depths(pools=self.pools, config=self.config, configs=self.configs)
        elif member == "transectTransport":
            compute_transect_transport(pools=self.pools, work=self.transects)
        elif member == "globalStats":
            compute_global_stats(pools=self.pools, configs=self.configs, dt=self.clock.step)
            if self.config[_key(member, "text_file")]:
                self._write_text()

    def write(self, member: str) -> None:
        stream = self.streams[member]
        target = self.out / Path(stream["file"]).name
        if member in self.series:
            target.parent.mkdir(parents=True, exist_ok=True)
            self.series[member].write(target, pools=self.pools, attributes=self.attributes, config=self.config,
                                      first=member not in self.written)
            self.written.add(member)
            return
        if member in self.written or (self.restart and target.exists()):
            sio.append_output(target, pools=self.pools)
            self.written.add(member)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            sio.write_output(target, pools=self.pools, members=stream["members"], attributes=self.attributes,
                             config=self.config, stream=True)
            self.written.add(member)

    def startup(self) -> None:
        """``ocn_analysis_compute_startup``."""
        for member in self.members:
            on_startup = self.config[_key(member, "compute_on_startup")]
            if on_startup:
                self.compute(member)
            if self.config[_key(member, "write_on_startup")]:
                if not on_startup:
                    warnings.warn(f"write_on_startup called without compute_on_startup for analysis member: "
                                  f"{member}. Skipping output...", stacklevel=2)
                elif self.streams[member] is not None:
                    self.write(member)

    def after_step(self) -> None:
        """``ocn_analysis_compute`` then ``ocn_analysis_write``, after a step (and the time-level shift)."""
        for member in self.members:
            kind, every, reference = self.alarms[member]
            rings = self._stream_rings(member) if kind == "stream" else (self.clock.now - reference) % every == 0
            if rings:
                self.compute(member)
        for member in self.members:
            if self._stream_rings(member):
                self.write(member)

    def _write_text(self) -> None:
        am, d = self.pools["globalStatsAM"], self.pools["diagnostics"]
        host = {k: np.asarray(sio._host(am[k])) for k in ("minGlobalStats", "maxGlobalStats", "sumGlobalStats",
                                                          "rmsGlobalStats", "avgGlobalStats",
                                                          "vertSumMinGlobalStats", "vertSumMaxGlobalStats",
                                                          "CFLNumberGlobal")}
        days = np.asarray(sio._host(d["daysSinceStartOfSim"]))
        n = _n_variables(self.pools)
        folder = self._text_dir()
        rows = (("stats_min.txt", "minGlobalStats"), ("stats_max.txt", "maxGlobalStats"),
                ("stats_sum.txt", "sumGlobalStats"), ("stats_rms.txt", "rmsGlobalStats"),
                ("stats_avg.txt", "avgGlobalStats"))
        for name, key in rows:
            _append(folder / name, _record([days, *host[key][:n]]))
        _append(folder / "stats_time.txt", str(d["xtime"]).rstrip() + _record([days, host["CFLNumberGlobal"]]))
        _append(folder / "stats_colmin.txt", _record(host["vertSumMinGlobalStats"][:n]))
        _append(folder / "stats_colmax.txt", _record(host["vertSumMaxGlobalStats"][:n]))


def _on_steps(clock, every, reference: int, knob: str) -> None:
    """Refuse an alarm that rings between steps: the port rings it on the
    steps it falls on, where MPAS rings it at the first step past it."""
    if every is not None and (every % clock.step or (clock.start - reference) % clock.step):
        _refuse(knob, every, f"an alarm that is not on the {clock.step} s step grid (its interval and its "
                "reference time whole steps from the start) is not ported", f"{knob}: a multiple of config_dt")


def _append(path: Path, line: str) -> None:
    with open(path, "a", encoding="ascii") as f:
        f.write(line + "\n")


def es(value, width: int = 24, digits: int = 14) -> str:
    """gfortran's ``ESw.d`` edit of one real (correctly rounded; an exponent
    beyond two digits drops its ``E``, as the standard's ``Ew.d`` form does)."""
    x = float(value)
    if math.isnan(x):
        text = "NaN"
    elif math.isinf(x):
        text = "Infinity" if x > 0 else "-Infinity"
    else:
        mantissa, exponent = f"{x:.{digits}E}".split("E")
        e = int(exponent)
        text = f"{mantissa}E{e:+03d}" if abs(e) <= 99 else f"{mantissa}{e:+04d}"
    return text.rjust(width)


def _record(values) -> str:
    return "".join(es(v) for v in values)


def _member_pool(struct: str, precision: str, n_levels: int, n_cells: int | None = None) -> dict:
    """A member's Registry var_struct as MPAS allocates it: every real field
    zero, C order (the Fortran dimensions reversed, without Time; a var_array's
    constituents last; nCells with the missing-neighbour element)."""
    import cupy as cp
    real = PRECISIONS[precision]
    fixed = {d["name"]: d.get("definition") for d in sio.registry()["dims"]}
    pool = {}
    for name, entry in sio.registry()["fields"].items():
        if entry["struct"] != struct or "array" in entry:
            continue
        dims = entry["dims"].split()
        if dims[-1:] != ["Time"] or entry["type"] != "real":
            raise ValueError(f"{struct}/{name}: only real fields with a Time dimension are allocated here")
        if "nCells" in dims and n_cells is None:
            raise ValueError(f"{struct}/{name}: nCells needed")
        shape = tuple(n_levels if d == "nVertLevels" else n_cells + 1 if d == "nCells" else int(fixed[d])
                      for d in reversed(dims[:-1]))
        if "constituents" in entry:
            shape += (len(entry["constituents"]),)
        pool[name] = cp.zeros(shape, real)
    return pool


# ---------------------------------------------------------------- globalStats


def _n_variables(pools: dict) -> int:
    return 29 + int(pools["tracers"]["activeTracers"].shape[-1])


def _variables(pools: dict, configs: dict) -> list:
    """ocn_compute_global_stats's variables in order: (name, spec or None for
    a field v8.4.2 leaves unassociated, average kind)."""
    m, st, d, tr = pools["mesh"], pools["state"], pools["diagnostics"], pools["tracers"]
    nl = int(m["nVertLevels"])
    n_cells, n_edges, n_vertices = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"])
    active = sio.active_packages(configs)
    filt = bool(configs.get("config_use_freq_filtered_thickness"))

    def column(field, *, h=None, cells=True, edges=False, vertices=False, g=None, op=0, stride=None,
               level=1, offset=0):
        if edges:
            n, top, area = n_edges, m["maxLevelEdgeTop"], "areaEdge"
        elif vertices:
            n, top, area = n_vertices, m["maxLevelVertexBot"], m["areaTriangle"]
        else:
            n, top, area = n_cells, m["maxLevelCell"], m["areaCell"]
        return {"f": field, "g": g, "op": op, "h": h, "top": top, "n": n, "stride": stride or nl, "level": level,
                "offset": offset, "area": area, "surface": 0}

    def surface(field, *, area=None, g=None, op=0, stride=1, offset=0):
        return {"f": field, "g": g, "op": op, "h": None, "top": None, "n": n_cells, "stride": stride, "level": 0,
                "offset": offset, "area": m["areaCell"] if area is None else area, "surface": 1}

    def locate(name):
        if not _associated(name, active):
            return None
        hit = sio._locate(name, pools)
        if hit is None:
            _refuse("config_AM_globalStats_enable", True, f"globalStats reads {name}, which this configuration "
                    "allocates and the port's pools do not carry", "config_AM_globalStats_enable = .false.")
        return hit

    he, h = d["layerThicknessEdge"], st["layerThickness"]
    out = [
        ("layerThickness", column(h), 0),
        ("normalVelocity", column(st["normalVelocity"], h=he, edges=True), 1),
        ("tangentialVelocity", column(d["tangentialVelocity"], h=he, edges=True), 1),
        ("layerThicknessEdge", column(he, edges=True), 2),
        ("relativeVorticity", column(d["relativeVorticity"], vertices=True), 3),
        ("enstrophy", column(d["relativeVorticity"], vertices=True, op=1), 3),
        ("kineticEnergyCell", column(d["kineticEnergyCell"], h=h), 4),
        ("normalizedAbsoluteVorticity", column(d["normalizedRelativeVorticityEdge"], h=he, edges=True,
                                               g=d["normalizedPlanetaryVorticityEdge"], op=2), 1),
        ("pressure", column(d["pressure"], h=h), 4),
        ("montgomeryPotential", column(d["montgomeryPotential"], h=h), 4),
        ("vertVelocityTop", column(d["vertVelocityTop"], h=h, stride=nl + 1), 4),
        ("vertAleTransportTop", column(d["vertAleTransportTop"], h=h, stride=nl + 1), 4),
        ("lowFreqDivergence", column(st["lowFreqDivergence"], h=h) if filt else None, 4 if filt else 7),
        ("highFreqThickness", column(st["highFreqThickness"], h=h) if filt else None, 4 if filt else 7),
    ]
    tracers = tr["activeTracers"]
    n_tracers = int(tracers.shape[-1])
    for i in range(n_tracers):
        out.append((f"tracer{i + 1}", column(tracers, h=h, stride=nl * n_tracers, level=n_tracers, offset=i), 4))
    out.append(("layerThicknessPreviousTimestep", column(st["layerThickness@2"]), 0))
    frazil = locate("frazilLayerThicknessTendency")
    out.append(("frazilLayerThicknessTendency", None if frazil is None else column(frazil[0]), 0))
    for name in ("evaporationFlux", "rainFlux", "snowFlux", "seaIceFreshWaterFlux", "riverRunoffFlux",
                 "iceRunoffFlux"):
        hit = locate(name)
        out.append((name, None if hit is None else surface(hit[0]), 5))
    flux = locate("activeTracersSurfaceFlux")
    for i, name in enumerate(("temperatureFlux", "salinityFlux")):
        out.append((name, None if flux is None else surface(flux[0], stride=n_tracers, offset=i), 5))
    piston, value = locate("activeTracersPistonVelocity"), locate("activeTracersSurfaceRestoringValue")
    restoring = None
    if piston is not None and value is not None:
        restoring = surface(piston[0], g=value[0], op=3, stride=n_tracers, offset=1)
    out.append(("salinityRestoringFlux", restoring, 5))
    fluxes_on = "landIceFluxesPKG" in active
    for name in ("landIceFreshwaterFlux", "accumulatedLandIceMass", "accumulatedLandIceHeat"):
        hit = locate(name)
        out.append((name, None if hit is None else surface(hit[0], area="landIceArea"), 6 if hit else 7))
    frazil_mass = None
    if fluxes_on and "frazilIce" in active:
        frazil_mass = surface(locate("accumulatedLandIceFrazilMass")[0], area="landIceArea")
    out.append(("accumulatedLandIceFrazilMass", frazil_mass, 6 if frazil_mass else 7))
    return out


def _land_ice_mask(pools: dict, configs: dict):
    """landIceMask when v8.4.2 allocates it (refused if the pools do not carry it), else None."""
    if not _associated("landIceMask", sio.active_packages(configs)):
        return None
    hit = sio._locate("landIceMask", pools)
    if hit is None:
        _refuse("config_AM_globalStats_enable", True, "globalStats reads landIceMask, which this configuration "
                "allocates and the port's pools do not carry", "config_AM_globalStats_enable = .false.")
    return hit[0]


def check_global_stats(pools: dict, configs: dict) -> None:
    """What globalStats refuses, checked at set-up (not at its first compute)."""
    n_var = len(_variables(pools, configs))
    if n_var != len(sio.registry()["fields"]["minGlobalStats"]["constituents"]):
        _refuse("num_activeTracers", n_var - 29, "globalStats's arrays hold the two active tracers",
                "temperature and salinity")
    land_ice_area_zero(configs)
    _land_ice_mask(pools, configs)


def compute_global_stats(*, pools: dict, configs: dict, dt: int) -> None:
    """``ocn_compute_global_stats`` for one block (time level 1; the previous
    thickness time level 2), in place on ``pools['globalStatsAM']``."""
    import cupy as cp
    m = pools["mesh"]
    h = pools["state"]["layerThickness"]
    precision = _precision_of(h)
    real = PRECISIONS[precision]
    nl = int(m["nVertLevels"])
    n_cells, n_edges, n_vertices = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"])
    variables = _variables(pools, configs)
    n_var = len(variables)
    n_max = max(n_cells, n_edges, n_vertices)
    col = [cp.empty(n_max + 1, real) for _ in range(4)]
    area_edge = cp.empty(n_edges + 1, real)
    _launch(precision, "ocn_am_product_v842", n_edges, (area_edge, m["dcEdge"], m["maxLevelCell"], m["dvEdge"],
                                                       np.int32(0), np.int32(n_edges)))
    land_ice_area = cp.empty(n_cells + 1, real)
    mask = _land_ice_mask(pools, configs)
    _launch(precision, "ocn_am_product_v842", n_cells, (land_ice_area, m["areaCell"],
                                                       m["maxLevelCell"] if mask is None else mask, m["areaCell"],
                                                       np.int32(2 if mask is None else 1), np.int32(n_cells)))
    areas = {"areaEdge": area_edge, "landIceArea": land_ice_area}
    stats = cp.zeros(n_var * 6, real)
    kinds = np.zeros(n_var, np.int32)
    for v, (_, spec, kind) in enumerate(variables):
        kinds[v] = kind
        if spec is None:
            continue
        n = spec["n"]
        _launch(precision, "ocn_am_columns_v842", n, (
            *col, spec["f"], spec["f"] if spec["g"] is None else spec["g"], np.int32(spec["op"]),
            spec["f"] if spec["h"] is None else spec["h"], np.int32(spec["h"] is not None),
            m["maxLevelCell"] if spec["top"] is None else spec["top"], np.int32(spec["surface"]), np.int32(n),
            np.int32(spec["stride"]), np.int32(spec["level"]), np.int32(spec["offset"]), np.int32(nl)))
        area = areas.get(spec["area"], spec["area"]) if isinstance(spec["area"], str) else spec["area"]
        _launch(precision, "ocn_am_variable_v842", 1, (stats, np.int32(v), *col, area, np.int32(n),
                                                       np.int32(spec["surface"])))
    edge_cfl = cp.empty(n_edges + 1, real)
    _launch(precision, "ocn_am_cfl_edges_v842", n_edges, (
        edge_cfl, pools["state"]["normalVelocity"], m["dcEdge"], m["maxLevelEdgeTop"], real(dt), np.int32(n_edges),
        np.int32(nl)))
    names = [n for n, _, _ in variables]
    am = pools["globalStatsAM"]
    _launch(precision, "ocn_am_global_stats_finish_v842", 1, (
        am["minGlobalStats"], am["maxGlobalStats"], am["sumGlobalStats"], am["rmsGlobalStats"],
        am["avgGlobalStats"], am["vertSumMinGlobalStats"], am["vertSumMaxGlobalStats"],
        am["areaCellGlobal"], am["areaEdgeGlobal"], am["areaTriangleGlobal"], am["volumeCellGlobal"],
        am["volumeEdgeGlobal"], am["CFLNumberGlobal"], am["landIceFloatingAreaSum"], am["totalVolumeChange"],
        am["netFreshwaterInput"], am["absoluteFreshWaterConservation"], am["relativeFreshWaterConservation"],
        stats, cp.asarray(kinds), np.int32(n_var), m["areaCell"], area_edge, m["areaTriangle"], land_ice_area,
        edge_cfl, np.int32(n_cells), np.int32(n_edges), np.int32(n_vertices), np.int32(nl), real(dt),
        real(configs["config_density0"]), np.int32(names.index("layerThicknessPreviousTimestep")),
        np.int32(names.index("frazilLayerThicknessTendency")), np.int32(land_ice_area_zero(configs))))


# ---------------------------------------------------------------- the weighted averages


def layer_volume_max_of_maxes(configs: dict) -> bool:
    """``woof_layer_volume_max``: 'max' (correct mode) writes the volume
    maxima as the maximum of the layer maxima; 'v842' (exact mode) as v8.4.2
    does, the maximum of the layer minima."""
    value = quirk_corrections.option(configs, VOLUME_MAX_KEY)
    if value not in VOLUME_MAX_VALUES:
        _refuse(VOLUME_MAX_KEY, value, "layerVolumeWeightedAverage's volume maxima are v8.4.2's (the maximum of the "
                "layer minima) or the maximum of the layer maxima", f"{VOLUME_MAX_KEY} = 'v842' | 'max'")
    return value == "max"


def _region_bounds(precision: str):
    """compute_mask's seven regions: (bounds, tests), bounds[r*4 + 0..3] the
    latitude maximum and minimum and longitude minimum and maximum times dtr
    (``4.0*atan(1.0)/180.0`` at RKIND, as gfortran folds it), tests whether
    each is tested; region 7 none."""
    import cupy as cp
    real = PRECISIONS[precision]
    dtr = real(real(4.0) * real(math.pi / 4)) / real(180.0)
    table = {0: (None, 60.0, None, None), 1: (15.0, -15.0, None, None), 2: (-50.0, None, None, None),
             3: (5.0, -5.0, 210.0, 270.0), 4: (5.0, -5.0, 160.0, 210.0), 5: (5.0, -5.0, 190.0, 240.0)}
    bounds, tests = np.zeros(28, real), np.zeros(28, np.int32)
    for r, (lat_hi, lat_lo, lon_lo, lon_hi) in table.items():
        for j, v in enumerate((lat_hi, lat_lo, lon_lo, lon_hi)):
            if v is not None:
                bounds[r * 4 + j], tests[r * 4 + j] = real(real(v) * dtr), 1
    return cp.asarray(bounds), cp.asarray(tests)


def _access(name: str, pools: dict, active: set, *, level: bool, member: str):
    """(array, elemStride, levelStride, offset) of a field (a constituent at
    its tracer index), or None when v8.4.2 leaves it unassociated."""
    if not _associated(name, active):
        return None
    hit = sio._locate(name, pools)
    if hit is None:
        _refuse(f"config_AM_{member}_enable", True, f"the member reads {name}, which this configuration allocates "
                "and the port's pools do not carry", "the member disabled")
    array, index = hit
    shape = tuple(array.shape)
    n_t, offset = (shape[-1], index - 1) if index is not None else (1, 0)
    inner = shape[:-1] if index is not None else shape
    if len(inner) == 2:
        return array, inner[1] * n_t, (n_t if level else 0), offset
    return array, n_t, 0, offset


def _surface_rows(pools: dict, configs: dict) -> list:
    """ocn_compute_surface_area_weighted_averages's workArray rows 2..30 (0-based
    1..29): (row, [(field access, op)] summed left to right) for the rows it
    fills; the rest stay 0."""
    active = sio.active_packages(configs)
    bulk = "activeTracersBulkRestoringPKG" in active
    frazil = "frazilIce" in active

    def get(name, **kw):
        hit = _access(name, pools, active, level=False, member="surfaceAreaWeightedAverages", **kw)
        if hit is None:
            _refuse("config_AM_surfaceAreaWeightedAverages_enable", True, f"v8.4.2 reads {name}, which this "
                    "configuration does not allocate", "the member disabled")
        return hit

    rows = [(1, [get("areaCell")])]
    heat = ("latentHeatFlux", "sensibleHeatFlux", "longWaveHeatFluxUp", "longWaveHeatFluxDown", "seaIceHeatFlux",
            "shortWaveHeatFlux")
    water = ("evaporationFlux", "seaIceFreshWaterFlux", "riverRunoffFlux", "iceRunoffFlux", "rainFlux", "snowFlux")
    if bulk:
        rows += [(2 + i, [get(n)]) for i, n in enumerate(heat + water)]
    if frazil:
        rows.append((14, [get("seaIceEnergy")]))
    rows += [(15, [get("surfaceThicknessFlux")]), (16, [get("temperatureSurfaceFlux")]),
             (17, [get("salinitySurfaceFlux")])]
    if bulk:
        rows.append((18, [get("seaIceSalinityFlux")]))
    rows.append((19, [get("surfaceStressMagnitude")]))
    if bulk:
        rows += [(20, [get("windStressZonal")]), (21, [get("windStressMeridional")])]
    rows += [(22, [get("atmosphericPressure")]), (23, [get("ssh")])]
    if "activeTracersPKG" not in active:
        _refuse("config_AM_surfaceAreaWeightedAverages_enable", True, "v8.4.2 reads activeTracers, which this "
                "configuration does not allocate", "the member disabled")
    tracers = pools["tracers"]["activeTracers"]
    n_l, n_t = int(tracers.shape[1]), int(tracers.shape[2])
    rows += [(24, [(tracers, n_l * n_t, 0, 0)]), (25, [(tracers, n_l * n_t, 0, 1)]),
             (26, [get("boundaryLayerDepth")])]
    if bulk:
        rows += [(27, [get(n) for n in ("latentHeatFlux", "sensibleHeatFlux", "longWaveHeatFluxUp",
                                         "longWaveHeatFluxDown", "shortWaveHeatFlux", "seaIceHeatFlux")]),
                 (28, [get("seaIceSalinityFlux")]), (29, [get(n) for n in water])]
    return rows


def _layer_rows(pools: dict, configs: dict) -> list:
    """ocn_compute_layer_volume_weighted_averages's workArray rows 2..26
    (0-based 1..25) at every level, as _surface_rows; temperature, salinity
    and the budget rows only with activeTracers associated, as v8.4.2."""
    active = sio.active_packages(configs)
    tracers = "activeTracersPKG" in active

    def get(name, *, level=True):
        hit = _access(name, pools, active, level=level, member="layerVolumeWeightedAverage")
        if hit is None:
            _refuse("config_AM_layerVolumeWeightedAverage_enable", True, f"v8.4.2 reads {name}, which this "
                    "configuration does not allocate", "the member disabled")
        return hit

    rows = [(1, [get("areaCell", level=False)])]
    names = ("layerThickness", "density", "potentialDensity", "BruntVaisalaFreqTop", "velocityZonal",
             "velocityMeridional", "vertVelocityTop", "temperature", "salinity", "kineticEnergyCell",
             "relativeVorticityCell", "divergence")
    rows += [(2 + i, [get(n)]) for i, n in enumerate(names) if tracers or n not in ("temperature", "salinity")]
    rows.append((14, [(*get("relativeVorticityCell"), 1)]))
    if tracers and configs.get("config_compute_active_tracer_budgets"):
        budget = ("temperatureHorizontalAdvectionTendency", "salinityHorizontalAdvectionTendency",
                  "temperatureVerticalAdvectionTendency", "salinityVerticalAdvectionTendency",
                  "temperatureSurfaceFluxTendency", "salinitySurfaceFluxTendency", "temperatureShortWaveTendency",
                  "temperatureNonLocalTendency", "salinityNonLocalTendency", "temperatureVertMixTendency",
                  "salinityVertMixTendency")
        rows += [(15 + i, [get(n)]) for i, n in enumerate(budget)]
    return rows


def _work_array(pools: dict, rows: list, n_rows: int, levels: int):
    import cupy as cp
    h = pools["state"]["layerThickness"]
    precision = _precision_of(h)
    n = int(pools["mesh"]["nCells"])
    work = cp.zeros((levels, n_rows, n), PRECISIONS[precision])
    for row, terms in rows:
        for j, term in enumerate(terms):
            array, elem, lev, offset, *op = term
            op = 4 if j else (op[0] if op else 0)
            _launch(precision, "ocn_am_rows_v842", n * levels, (
                work, np.int32(row), np.int32(n_rows), array, array, np.int32(op), np.int32(elem), np.int32(lev),
                np.int32(offset), np.int32(n), np.int32(levels)))
    return work


def _region_stats(pools: dict, work, n_fields: int, levels: int, layer: bool):
    import cupy as cp
    m = pools["mesh"]
    precision = _precision_of(pools["state"]["layerThickness"])
    real = PRECISIONS[precision]
    n = int(m["nCells"])
    bounds, tests = _region_bounds(precision)
    out = [cp.empty((7, levels, n_fields), real) for _ in range(3)]
    _launch(precision, "ocn_am_region_stats_v842", 7 * levels * n_fields, (
        *out, work, m["latCell"], m["lonCell"], m["maxLevelCell"], bounds, tests, np.int32(work.shape[1]),
        np.int32(n_fields), np.int32(n), np.int32(levels), np.int32(7), np.int32(layer)))
    return out


def compute_surface_area_weighted_averages(*, pools: dict, configs: dict) -> None:
    """``ocn_compute_surface_area_weighted_averages`` for one block, in place
    on ``pools['surfaceAreaWeightedAveragesAM']``."""
    am = pools["surfaceAreaWeightedAveragesAM"]
    n_fields = int(am["avgValueWithinOceanRegion"].shape[-1])
    work = _work_array(pools, _surface_rows(pools, configs), n_fields, 1)
    sums, lows, highs = _region_stats(pools, work, n_fields, 1, False)
    precision = _precision_of(pools["state"]["layerThickness"])
    _launch(precision, "ocn_am_surface_finish_v842", 1, (
        am["avgValueWithinOceanRegion"], am["minValueWithinOceanRegion"], am["maxValueWithinOceanRegion"], sums,
        lows, highs, np.int32(7), np.int32(n_fields)))


def compute_layer_volume_weighted_averages(*, pools: dict, configs: dict) -> None:
    """``ocn_compute_layer_volume_weighted_averages`` for one block, in place
    on ``pools['layerVolumeWeightedAverageAM']``."""
    am = pools["layerVolumeWeightedAverageAM"]
    n_fields = int(am["avgValueWithinOceanLayerRegion"].shape[-1])
    nl = int(pools["mesh"]["nVertLevels"])
    work = _work_array(pools, _layer_rows(pools, configs), n_fields, nl)
    sums, lows, highs = _region_stats(pools, work, n_fields, nl, True)
    precision = _precision_of(pools["state"]["layerThickness"])
    _launch(precision, "ocn_am_layer_finish_v842", 1, (
        am["avgValueWithinOceanLayerRegion"], am["minValueWithinOceanLayerRegion"],
        am["maxValueWithinOceanLayerRegion"], am["avgValueWithinOceanVolumeRegion"],
        am["minValueWithinOceanVolumeRegion"], am["maxValueWithinOceanVolumeRegion"], sums, lows, highs,
        np.int32(7), np.int32(nl), np.int32(n_fields), np.int32(layer_volume_max_of_maxes(configs))))


# ---------------------------------------------------------------- mixedLayerDepths


def mld_density_index_fallback(configs: dict) -> bool:
    """``woof_mld_density_gradient_fallback``: 'gradient' (correct mode) takes
    a column with no density-gradient MLD at zTop of its largest smoothed
    gradient, as the temperature path does; 'v842' (exact mode) at maxloc of
    the level-index column, the deepest level filled (maxLevelCell - 1)."""
    value = quirk_corrections.option(configs, MLD_FALLBACK_KEY)
    if value not in MLD_FALLBACK_VALUES:
        _refuse(MLD_FALLBACK_KEY, value, "a column with no density-gradient mixed layer depth falls back to v8.4.2's "
                "deepest filled level or to the largest gradient", f"{MLD_FALLBACK_KEY} = 'v842' | 'gradient'")
    return value == "v842"


def mld_quadratic_endpoints(configs: dict) -> bool:
    """``woof_mld_quadratic_endpoints``: 'endpoints' (correct mode) fits the
    quadratic through (x0, y0) and (x1, y1); 'v842' (exact mode) keeps
    v8.4.2's reversed right-hand side (y1 at x0, y0 at x1)."""
    value = quirk_corrections.option(configs, MLD_QUADRATIC_KEY)
    if value not in MLD_QUADRATIC_VALUES:
        _refuse(MLD_QUADRATIC_KEY, value, "the quadratic interpolation takes v8.4.2's reversed endpoints or passes "
                "through both", f"{MLD_QUADRATIC_KEY} = 'v842' | 'endpoints'")
    return value == "endpoints"


def _mld_settings(config: dict, configs: dict) -> dict:
    """The member's namelist settings, refused where v8.4.2 is undefined."""
    key = _key("mixedLayerDepths", "interp_method")
    interp = config[key]
    if interp not in (1, 2, 3):
        _refuse(key, interp, "v8.4.2 leaves its interpolation flag unset (an undefined read) for other values",
                f"{key} = 1 (linear) | 2 (quadratic) | 3 (cubic)")
    flags = [bool(config[_key("mixedLayerDepths", n)]) for n in ("Tthreshold", "Dthreshold", "Tgradient",
                                                                  "Dgradient")]
    thresholds = [config[_key("mixedLayerDepths", n)] for n in ("crit_temp_threshold", "crit_dens_threshold",
                                                                "temp_gradient_threshold", "den_gradient_threshold")]
    # the kernel's interp 4 is the quadratic through both endpoints
    endpoints = mld_quadratic_endpoints(configs)
    interp = 4 if interp == 2 and endpoints else int(interp)
    return {"interp": interp, "flags": flags, "thresholds": thresholds,
            "reference_pressure": config[_key("mixedLayerDepths", "reference_pressure")],
            "index_fallback": mld_density_index_fallback(configs)}


def _mld_inputs(pools: dict) -> tuple:
    """(activeTracers, temperature's 0-based index), refused at set-up where
    the member cannot run: no temperature, or a cell with no level (v8.4.2
    reads zMid(0, iCell))."""
    d, m = pools["diagnostics"], pools["mesh"]
    tracers = pools["tracers"].get("activeTracers")
    hit = sio._locate("temperature", pools)
    if tracers is None or hit is None or hit[0] is not tracers:
        _refuse("config_AM_mixedLayerDepths_enable", True, "v8.4.2 reads the temperature of activeTracers, "
                "which this configuration does not allocate", "the member disabled")
    n, nl = int(m["nCells"]), int(m["nVertLevels"])
    if int(sio._host(m["maxLevelCell"])[:n].min(initial=1)) < 1:
        _refuse("config_AM_mixedLayerDepths_enable", True, "a cell has no level (maxLevelCell < 1): v8.4.2 reads "
                "zMid(0, iCell) for its depths", "a mesh whose cells all have a level, or the member disabled")
    for name in ("potentialDensity", "pressure", "zMid", "zTop"):
        if tuple(d[name].shape) != (n + 1, nl):
            raise ValueError(f"diagnostics/{name}: shape {tuple(d[name].shape)}, expected {(n + 1, nl)}")
    return tracers, hit[1] - 1


def compute_mixed_layer_depths(*, pools: dict, config: dict, configs: dict) -> None:
    """``ocn_compute_mixed_layer_depths`` for one block (nCellsSolve = nCells),
    in place on ``pools['mixedLayerDepthsAM']``."""
    import cupy as cp
    settings = _mld_settings(config, configs)
    am, d, m = pools["mixedLayerDepthsAM"], pools["diagnostics"], pools["mesh"]
    tracers, temperature = _mld_inputs(pools)
    precision = _precision_of(tracers)
    real = PRECISIONS[precision]
    n, nl = int(m["nCells"]), int(m["nVertLevels"])
    scratch = cp.zeros((n, nl), real)
    _launch(precision, "ocn_am_mixed_layer_depths_v842", n, (
        am["tThreshMLD"], am["dThreshMLD"], am["tGradMLD"], am["dGradMLD"], scratch, tracers,
        d["potentialDensity"], d["pressure"], d["zMid"], d["zTop"], m["maxLevelCell"],
        cp.asarray(np.array(settings["flags"], np.int32)),
        cp.asarray(np.array([real(t) for t in settings["thresholds"]], real)), real(settings["reference_pressure"]),
        np.int32(settings["interp"]), np.int32(settings["index_fallback"]), np.int32(n), np.int32(nl),
        np.int32(tracers.shape[-1]), np.int32(temperature)))


#: stats_readme.txt as ocn_init_global_stats writes it
_README = """readme file for MPAS-Ocean global statistics

stats_time.txt. contains: timestamp, time (in days), CFLNumberGlobal

All other stats_*.txt. contain the following columns.  Rows correspond to timestamps in rows of stats_time.txt
See user's guide for units associated with these variables.
    1. time, in days
    2. layerThickness
    3. normalVelocity
    4. tangentialVelocity
    5. layerThicknessEdge
    6. relativeVorticity
    7. enstrophy = relativeVorticity**2
    8. kineticEnergyCell
    9. normalizedAbsoluteVorticity = (relative vorticity + planetary vorticity)/layer thickness
   10. pressure
   11. montgomeryPotential
   12. vertVelocityTop vertical velocity
   13. vertAleTransportTop vertical transport
   14. lowFreqDivergence
   15. highFreqThickness
   16. Tracers: usually T, S, then others in remaining columns

A chain of simple unix commands may be used to access a specific part of the data. For example,
to view the last three values of column eight (KE) in the global average, use:
cat stats_avg.txt | awk '{print $8}' | tail -n3
cat stats_max.txt | awk '{print $8}' | tail -n3
"""


# ---------------------------------------------------------------- transectTransport

TRANSECT_GROUP_KEY = "woof_transect_transport_group"
TRANSECT_GROUP_VALUES = ("refuse", "all")
#: the transects var_struct's fields (the Registry's ``transects``)
TRANSECT_FIELDS = ("transectEdgeMasks", "transectEdgeMaskSigns", "transectNames", "transectGroupNames",
                   "nTransectsInGroup", "transectsInGroup")
#: the transect dimensions v8.4.2's Registry fixes to 1
TRANSECT_DIMS = ("nTransects", "nTransectGroups", "maxTransectsInGroup")


def transect_group_all(configs: dict) -> bool:
    """``woof_transect_transport_group``: 'all' (correct mode) reads the
    transect file's own dimensions, takes every transect when no group has
    the configured name ('all' or '') and writes each transect's sums in its
    own row; 'refuse' (exact mode) refuses what v8.4.2 cannot run."""
    value = quirk_corrections.option(configs, TRANSECT_GROUP_KEY)
    if value not in TRANSECT_GROUP_VALUES:
        _refuse(TRANSECT_GROUP_KEY, value, "transectTransport's transect groups and counts as v8.4.2 runs them "
                "or every transect of the file", f"{TRANSECT_GROUP_KEY} = 'refuse' | 'all'")
    return value == "all"


def _transect_stream(inputs: dict | None) -> dict:
    knob = _key("transectTransport", "enable")
    declaration = ('<stream name="transects" type="input" filename_template="transects.nc" '
                   'input_interval="initial_only"> with <var name="..."/> entries transectEdgeMasks, '
                   'transectEdgeMaskSigns, nTransectsInGroup and transectsInGroup (exact mode), or '
                   '<var_struct name="transects"/> (correct mode), in streams.ocean')
    found = [s for s in (inputs or {}).values()
             if set(TRANSECT_FIELDS) & set(sio.input_members(s["members"]))]
    if not found:
        _refuse(knob, True, "transectTransport reads its masks from the transects var_struct, which no input "
                "stream reads (v8.4.2 then reads an unset group index)", declaration)
    if len(found) > 1:
        _refuse(knob, True, "more than one input stream reads the transects", "one transects input stream")
    stream = found[0]
    if stream["interval"] != "initial_only":
        _refuse(f"streams.{stream['name']}.input_interval", stream["interval"],
                "the transects are read once, at the start", 'input_interval="initial_only"')
    return stream


def read_transects(inputs: dict | None, pools: dict, configs: dict) -> dict:
    """The transects input stream's fields (absent ones at MPAS's 0 and
    blank), the edge masks and signs in the block-local edge order, and the
    computed transects: ``slots`` (each one's 0-based transect), ``rows``
    (the transectVolumeTransportZ row its sums go to) and ``masks_max``."""
    every = transect_group_all(configs)
    stream = _transect_stream(inputs)
    wanted = set(sio.input_members(stream["members"]))
    text = sorted(wanted & {"transectNames", "transectGroupNames"})
    if text and not every:
        _refuse(f"streams.{stream['name']}", ", ".join(text), "v8.4.2's SMIOL cannot read the transects' 1-d text "
                "fields ('1-d char variables not yet implemented in SMIOL') and then stops (SIGSEGV)",
                "the stream's <var> entries transectEdgeMasks, transectEdgeMaskSigns, nTransectsInGroup and "
                f"transectsInGroup (the group names stay blank: transect_group = ''), or {TRANSECT_GROUP_KEY} = 'all'")
    path = Path(stream["file"])
    if not path.is_file():
        _refuse(f"streams.{stream['name']}.filename_template", str(path), "the transects file does not exist",
                "a transects file (mpas_tools' compute_mpas_transect_masks, with its group fields)")
    m = pools["mesh"]
    n_edges = int(m["nEdges"])
    with sio._Source(path) as ds:
        sizes = {d: len(ds.dimensions[d]) if d in ds.dimensions else 1 for d in TRANSECT_DIMS}
        if not every:
            wrong = {d: n for d, n in sizes.items() if n != 1}
            if wrong:
                _refuse(TRANSECT_GROUP_KEY, "refuse", f"v8.4.2's Registry fixes {', '.join(wrong)} to 1 "
                        f"(the file has {wrong}); more than one transect or group is not v8.4.2's",
                        f"{TRANSECT_GROUP_KEY} = 'all' (correct mode), or a file with one transect and group")
        if "nEdges" in ds.dimensions and len(ds.dimensions["nEdges"]) != n_edges:
            _refuse(f"streams.{stream['name']}", str(path), "the transects file is not on the run's mesh "
                    f"(nEdges {len(ds.dimensions['nEdges'])}, not {n_edges})", "masks on the run's mesh")

        def read(name, shape, dtype):
            if name not in wanted or name not in ds.variables:
                return np.zeros(shape, dtype)
            return np.asarray(ds.variables[name][...]).astype(dtype).reshape(shape)

        nt, ng, mt = sizes["nTransects"], sizes["nTransectGroups"], sizes["maxTransectsInGroup"]
        masks = read("transectEdgeMasks", (n_edges, nt), np.int32)
        signs = read("transectEdgeMaskSigns", (n_edges, nt), np.int32)
        n_in_group = read("nTransectsInGroup", (ng,), np.int32)
        in_group = read("transectsInGroup", (ng, mt), np.int32)
        group_names = ([sio._text(v) for v in np.asarray(ds.variables["transectGroupNames"][...]).reshape(ng, -1)]
                       if "transectGroupNames" in wanted and "transectGroupNames" in ds.variables else [""] * ng)
    # the file's edges are in global order: the local edge i is the file's edge indexToEdgeID(i)
    ids = np.asarray(sio._host(m["indexToEdgeID"]))[:n_edges].astype(np.int64) - 1
    masks, signs = masks[ids], signs[ids]
    # ocn_init_transect_transport: max(0, maxval(transectEdgeMasks(iTransect, :)))
    masks_max = np.maximum(masks.max(axis=0, initial=0), 0).astype(np.int32)
    group = str(configs[_key("transectTransport", "transect_group")]).rstrip()
    # the last group of that name (the Fortran loop does not stop at the first)
    number = max((g for g in range(ng) if group_names[g] == group), default=None)
    knob = _key("transectTransport", "transect_group")
    if number is None:
        if not every:
            _refuse(knob, group, "no transect group has this name: v8.4.2 then reads an unset group index",
                    f"a transectGroupNames entry '{group}' in the transects file, or {TRANSECT_GROUP_KEY} = 'all'")
        if group not in ("all", ""):
            _refuse(knob, group, "no transect group has this name", "'all', '' or a group of the transects file")
        slots = list(range(nt))
    else:
        count = int(n_in_group[number])
        if not 0 <= count <= mt:
            _refuse("transects.nTransectsInGroup", count, f"group '{group}' holds {count} transects of at most "
                    f"{mt}", "0 ... maxTransectsInGroup")
        slots = [int(t) - 1 for t in in_group[number, :count]]
        if any(not 0 <= t < nt for t in slots) or len(set(slots)) != len(slots):
            _refuse("transects.transectsInGroup", [t + 1 for t in slots], f"group '{group}' names a transect "
                    f"outside 1 ... {nt} or one twice", "distinct transects 1 ... nTransects")
    # v8.4.2 adds a transect's sums at its position in the group; 'all' at its own index
    rows = slots if every else list(range(len(slots)))
    return {"masks": masks, "signs": signs, "masks_max": masks_max, "slots": slots, "rows": rows,
            "n_transects": nt}


def transect_pool(transects: dict, precision: str, n_levels: int) -> tuple[dict, dict]:
    """The transectTransportAM var_struct (its sums zero) and the computed
    transects' masked edges on the device."""
    import cupy as cp
    real = PRECISIONS[precision]
    nt = transects["n_transects"]
    edges, signs, start, rows = [], [], [0], []
    for slot, row in zip(transects["slots"], transects["rows"]):
        if transects["masks_max"][slot] == 0:
            continue
        on = np.flatnonzero(transects["masks"][:, slot])
        edges.append(on)
        signs.append(transects["signs"][on, slot])
        start.append(start[-1] + len(on))
        rows.append(row)
    pool = {"transectEdgeMasksMax": cp.asarray(transects["masks_max"]),
            "transectVolumeTransport": cp.zeros((nt,), real),
            "transectVolumeTransportZ": cp.zeros((nt, n_levels), real)}

    def device(parts):
        return cp.asarray(np.concatenate(parts).astype(np.int32) if parts else np.zeros(1, np.int32))

    work = {"edges": device(edges), "signs": device(signs), "start": cp.asarray(np.array(start, np.int32)),
            "rows": device([np.array(rows, np.int32)]), "n_slots": len(rows)}
    return pool, work


def compute_transect_transport(*, pools: dict, work: dict) -> None:
    """``ocn_compute_transect_transport`` for one block (nEdgesSolve =
    nEdges), in place on ``pools['transectTransportAM']``."""
    am, st, m = pools["transectTransportAM"], pools["state"], pools["mesh"]
    precision = _precision_of(st["layerThickness"])
    nt, nl = am["transectVolumeTransportZ"].shape
    am["transectVolumeTransportZ"][...] = 0
    n = work["n_slots"]
    _launch(precision, "ocn_am_transect_transport_v842", n * nl, (
        am["transectVolumeTransportZ"], st["normalVelocity"], st["layerThickness"], m["dvEdge"], m["cellsOnEdge"],
        m["maxLevelEdgeTop"], work["edges"], work["signs"], work["start"], work["rows"], np.int32(n),
        np.int32(nl)))
    _launch(precision, "ocn_am_transect_total_v842", nt, (
        am["transectVolumeTransport"], am["transectVolumeTransportZ"], np.int32(nt), np.int32(nl)))


# ---------------------------------------------------------------- timeSeriesStats

#: the timeSeriesStats instances the port runs (Daily, Monthly and Climatology are refused as not ported)
TSS_INSTANCES = ("Custom",)
TSS_OPERATIONS = ("avg", "min", "max", "sum", "sos")
TSS_FIRST_WINDOW_KEY = "woof_time_series_stats_first_window"
TSS_FIRST_WINDOW_VALUES = ("v842", "reset")
TSS_DURATION_KEY = "woof_time_series_stats_duration_truncation"
TSS_DURATION_VALUES = ("v842", "duration")
TSS_XTIME_END_KEY = "woof_time_series_stats_reset_xtime_end"
TSS_XTIME_END_VALUES = ("v842", "end")


def _tss_instance(member: str) -> str | None:
    return member[len("timeSeriesStats"):] if member.startswith("timeSeriesStats") else None


def _tss_option(configs: dict, key: str, values: tuple, reason: str) -> str:
    value = quirk_corrections.option(configs, key)
    if value not in values:
        _refuse(key, value, reason, f"{key} = " + " | ".join(repr(v) for v in values))
    return value


def tss_first_window_resets(configs: dict) -> bool:
    """``woof_time_series_stats_first_window``: 'reset' (correct mode) starts
    each buffer's first window of a cold start at its first sample; 'v842'
    (exact mode) accumulates it onto the bootstrap copy of the field (the
    input's words, or the Registry default for a field the input does not
    hold), uncounted."""
    return _tss_option(configs, TSS_FIRST_WINDOW_KEY, TSS_FIRST_WINDOW_VALUES,
                       "timeSeriesStats' first window starts at its first sample or, as v8.4.2, accumulates onto "
                       "the bootstrap copy") == "reset"


def tss_duration_truncated(configs: dict) -> bool:
    """``woof_time_series_stats_duration_truncation``: 'duration' (correct
    mode) truncates a duration interval longer than its repeat interval to
    the repeat interval, as v8.4.2's warning says; 'v842' (exact mode) sets
    the repeat interval to the reset interval instead."""
    return _tss_option(configs, TSS_DURATION_KEY, TSS_DURATION_VALUES,
                       "a duration interval longer than its repeat interval is truncated to it, or as v8.4.2 "
                       "the repeat interval is set to the reset interval") == "duration"


def tss_reset_sets_xtime_end(configs: dict) -> bool:
    """``woof_time_series_stats_reset_xtime_end``: 'end' (correct mode) sets
    a window's xtime_end at its first sample too; 'v842' (exact mode) leaves
    the previous window's (or a blank) until the second sample."""
    return _tss_option(configs, TSS_XTIME_END_KEY, TSS_XTIME_END_VALUES,
                       "a window's first sample sets xtime_end too, or as v8.4.2 leaves the previous "
                       "window's") == "end"


def _interval_division(num: int, den: int) -> tuple[int, int]:
    """``mpas_interval_division`` on whole seconds: (n, remainder)."""
    if den == 0:
        return 0, 0
    if num == den:
        return 1, 0
    if num < den:
        return 0, num
    return num // den, num % den


class _Alarm:
    """An MPAS clock alarm (``mpas_add_clock_alarm``, ``mpas_is_alarm_ringing``,
    ``mpas_reset_clock_alarm``) on whole seconds, forward clock."""

    def __init__(self, time: int, interval: int | None = None):
        self.ring, self.interval, self.set = time, interval, True
        self.prev = time - interval if interval is not None else time

    def ringing(self, now: int) -> bool:
        if not self.set:
            return False
        threshold = self.ring if self.interval is None else self.prev + self.interval
        return threshold <= now

    def reset(self, now: int) -> None:
        if self.ringing(now):
            if self.interval is None:
                self.set = False
            else:
                _, rem = _interval_division(now - self.prev, self.interval)
                self.prev = now - rem


def _walk_string(rest: str) -> tuple[str | None, str]:
    """``walk_string``: the first ';'-separated token of ``rest`` (None when
    only blanks are left) and what follows it."""
    if not rest.strip(" "):
        return None, rest
    copy = rest.lstrip(" ").rstrip(" ")
    i = copy.find(";")
    if i >= 0:
        return copy[:i].rstrip(" "), copy[i + 1:]
    return copy, ""


def _tokens(text: str, n: int) -> tuple[list[str], bool]:
    """``set_times``' walk: the tokens (at most n) and whether there were exactly n."""
    out, count = [], 0
    token, rest = _walk_string(text)
    while token is not None:
        count += 1
        if count > n:
            break
        out.append(token)
        token, rest = _walk_string(rest)
    return out, count == n


class TimeSeriesStats:
    """One timeSeriesStats instance (``mpas_ocn_time_series_stats.F``):
    bootstrap (``start_state``, ``modify_stream``: each real field with a
    Time dimension in the output stream becomes one buffer per reference
    time, ``time<instance>_<op>_<field>[_<b>]``, a copy of the field as the
    input stream left it), init (``get_alarms``, ``set_alarms``), compute
    (the counters and times, ``operateNr_<op>``, ``timer_checking``) and the
    output stream's records."""

    def __init__(self, member: str, *, config: dict, configs: dict, clock, stream: dict, pools: dict,
                 bootstrap: dict, interval_seconds, precision: str):
        self.instance = _tss_instance(member)
        self.precision = precision
        self.first_window = tss_first_window_resets(configs)
        self.xtime_end_on_reset = tss_reset_sets_xtime_end(configs)
        truncate_duration = tss_duration_truncated(configs)
        key = lambda option: _key(member, option)  # noqa: E731
        restart = config[key("restart_stream")]
        if restart != "none":
            _refuse(key("restart_stream"), restart, "the member's restart stream (its state across an MPAS "
                    "restart) is not ported", f"{key('restart_stream')} = 'none'")
        operation = config[key("operation")]
        if operation not in TSS_OPERATIONS:
            _refuse(key("operation"), operation, "v8.4.2 stops: an unknown operation (MPAS_LOG_CRIT)",
                    f"{key('operation')} = " + " | ".join(f"'{o}'" for o in TSS_OPERATIONS))
        self.op = operation
        self.prefix = f"time{self.instance}"
        self._pools = pools
        fields = sio.registry()["fields"]
        # start_state: the stream's fields, those time series stats apply to (check_real_time)
        self.raw: list[tuple[str, str]] = []
        self.variables: list[str] = []
        for kind, name in stream["members"]:
            if kind not in ("var", "var_array"):
                _refuse(f"streams.{stream['name']}", f"<{kind} name=\"{name}\">", "a timeSeriesStats stream of "
                        "var and var_array members runs; a var_struct or nested stream is not expanded here",
                        "<var name=...> and <var_array name=...> members")
            entry = fields.get(name)
            if name in self.variables or (kind, name) in self.raw:
                _refuse(f"streams.{stream['name']}", name, "a field listed twice in the stream",
                        "each field once")
            if entry is None or (kind == "var_array") != ("constituents" in entry):
                _refuse(f"streams.{stream['name']}", name, "not a v8.4.2 field of that kind",
                        "a Registry var or var_array")
            if entry["type"] == "real" and "Time" in entry["dims"].split():
                if sio._locate(name, pools) is None or sio._locate(name, bootstrap) is None:
                    _refuse(f"streams.{stream['name']}", name, "a field the run does not carry (its package "
                            "off, or not ported)", "a field of the run's active packages")
                self.variables.append(name)
            elif name == "xtime":
                continue
            elif entry["type"] == "text":
                _refuse(f"streams.{stream['name']}", name, "a text field other than xtime is not written here",
                        "xtime and real or integer fields")
            else:
                self.raw.append((kind, name))
        if not self.variables:
            _refuse(f"streams.{stream['name']}", None, "v8.4.2 stops: no field time series stats apply to "
                    "(MPAS_LOG_CRIT)", "a real field with a Time dimension in the stream")
        n = 1 + config[key("reference_times")].count(";")
        self.n = n
        # modify_stream: the buffers, each a copy of its field as the bootstrap saw it
        import cupy as cp
        self.buffers: list[list] = []
        for name in self.variables:
            value, _ = sio._locate(name, bootstrap)
            live, _ = sio._locate(name, pools)
            if tuple(np.shape(value)) != tuple(live.shape):
                _refuse(f"streams.{stream['name']}", name, "the field's run array is not its input shape",
                        "a field the input stream reads at its Registry shape")
            self.buffers.append([cp.asarray(np.array(sio._host(value), copy=True)) for _ in range(n)])
        self.counter = [0] * n
        self.xtime_start = [""] * n
        self.xtime_end = [""] * n
        self.fresh = [True] * n
        # get_alarms
        start, ok = _tokens(config[key("reference_times")], n)
        if not ok:
            _refuse(key("reference_times"), config[key("reference_times")], "a reference time per buffer "
                    "(v8.4.2 leaves a missing one unset)", "one time (or initial_time) per ';'-separated token")
        self.start = [clock.start if t == "initial_time" else clock.seconds(t, key("reference_times"))
                      for t in start]
        reset, repeat, duration = [None] * n, [None] * n, [None] * n
        for option, target in (("reset_intervals", reset), ("repeat_intervals", repeat),
                               ("duration_intervals", duration)):
            tokens, ok = _tokens(config[key(option)], n)
            if not ok:
                _refuse(key(option), config[key(option)], "v8.4.2 stops: not one interval per reference time "
                        "(MPAS_LOG_CRIT)", "one interval per ';'-separated reference time")
            for b, t in enumerate(tokens):
                if option == "repeat_intervals" and t == "reset_interval":
                    target[b] = reset[b]
                elif option == "duration_intervals" and t == "repeat_interval":
                    target[b] = repeat[b]
                else:
                    target[b] = interval_seconds(t, key(option))
                    if target[b] is None:
                        _refuse(key(option), t, "an interval runs", f"{key(option)}: '[DDDD_]hh:mm:ss' tokens")
        for b in range(n):
            q, rem = _interval_division(repeat[b], reset[b])
            if q > 1 or (q == 1 and rem != 0):
                warnings.warn(f"MPAS-OceanWARNING: repeat_interval > reset_interval in time series stats "
                              f"analysis member configuration. Truncating repeat_interval.", stacklevel=2)
                repeat[b] = reset[b]
            q, rem = _interval_division(duration[b], repeat[b])
            if q > 1 or (q == 1 and rem != 0):
                warnings.warn(f"MPAS-OceanWARNING: duration_interval > repeat_interval in time series stats "
                              f"analysis member configuration. Truncating duration_interval.", stacklevel=2)
                if truncate_duration:
                    duration[b] = repeat[b]
                else:
                    repeat[b] = reset[b]      # v8.4.2: the repeat interval, not the duration
        # set_alarms
        now = clock.now
        self.started, self.reset, self.accumulate = [0] * n, [0] * n, [0] * n
        self.start_alarm: list = [None] * n
        self.alarms: list = []
        for b in range(n):
            if now >= self.start[b]:
                self.started[b] = 1
            else:
                self.start_alarm[b] = _Alarm(self.start[b])
            when = self.start[b] + reset[b]
            if now >= when:
                _, rem = _interval_division(now - when, reset[b])
                if rem == 0:
                    reset_time = now + reset[b]
                    self.reset[b] = 1
                else:
                    reset_time = now + (reset[b] - rem)
            else:
                reset_time = when
            times = []
            for offset in (duration[b], repeat[b]):
                when = self.start[b] + offset
                if now >= when:
                    k, rem = _interval_division(now - when, repeat[b])
                    times.append((now + repeat[b] if rem == 0 else now + (repeat[b] - rem), k))
                else:
                    times.append((when, -1))
            (duration_time, duration_n), (repeat_time, repeat_n) = times
            if duration_n == repeat_n and self.started[b] == 1:
                self.accumulate[b] = 1
            self.alarms.append({"duration": _Alarm(duration_time, repeat[b]), "repeat": _Alarm(repeat_time, repeat[b]),
                                "reset": _Alarm(reset_time, reset[b])})
            # ocn_init_time_series_stats: xtime_start of a cold start
            self.xtime_start[b] = clock.time_stamp
        self.step = clock.step
        self.calendar = clock.calendar

    def compute(self, clock) -> None:
        """``ocn_compute_time_series_stats`` at the clock's time."""
        from .forward_v842 import format_time
        stamps = None
        for b in range(self.n):
            if self.accumulate[b] != 1:
                continue
            if stamps is None:
                stamps = (format_time(clock.now - self.step, self.calendar), format_time(clock.now, self.calendar))
            if self.first_window and self.fresh[b]:
                self.reset[b] = 1
            self.fresh[b] = False
            if self.reset[b] == 1:
                self.xtime_start[b] = stamps[0]
                self.counter[b] = 1
                if self.xtime_end_on_reset:
                    self.xtime_end[b] = stamps[1]
            else:
                self.xtime_end[b] = stamps[1]
                self.counter[b] += 1
        import cupy as cp  # noqa: F401
        for v, name in enumerate(self.variables):
            value, _ = sio._locate(name, self._pools)
            for b in range(self.n):
                if self.accumulate[b] != 1:
                    continue
                out = self.buffers[v][b]
                _launch(self.precision, "ocn_am_time_series_v842", int(out.size),
                        (out, value, np.int32(TSS_OPERATIONS.index(self.op) + 1), np.int32(self.reset[b]),
                         np.int32(self.counter[b]), np.int64(out.size)))
        self._timer_checking(clock.now)

    def _timer_checking(self, now: int) -> None:
        for b in range(self.n):
            if self.reset[b] == 1 and self.accumulate[b] == 1:
                self.reset[b] = 0
            alarm = self.start_alarm[b]
            if alarm is not None and alarm.ringing(now):
                alarm.reset(now)
                self.started[b] = self.reset[b] = self.accumulate[b] = 1
                self.start_alarm[b] = None
            if self.started[b] == 0:
                continue
            alarms = self.alarms[b]
            if alarms["reset"].ringing(now):
                alarms["reset"].reset(now)
                self.reset[b] = 1
            if alarms["duration"].ringing(now):
                alarms["duration"].reset(now)
                self.accumulate[b] = 0
            if alarms["repeat"].ringing(now):
                alarms["repeat"].reset(now)
                self.accumulate[b] = 1

    # the output stream (modify_stream's fields)

    def _suffix(self, b: int) -> str:
        return f"_{b + 1}" if self.n > 1 else ""

    def _names(self):
        """(netCDF name, kind, payload): the counters, xtime_start/_end and
        the buffers (a var_array's constituents each), in modify_stream's order."""
        fields = sio.registry()["fields"]
        out = []
        for b in range(self.n):
            s = self._suffix(b)
            out.append((f"{self.prefix}_counter{s}", "counter", b))
            out.append((f"xtime_start{self.instance}{s}", "start", b))
            out.append((f"xtime_end{self.instance}{s}", "end", b))
        for v, name in enumerate(self.variables):
            entry = fields[name]
            for b in range(self.n):
                base = f"{self.prefix}_{self.op}_{name}{self._suffix(b)}"
                if "constituents" in entry:
                    for i, c in enumerate(entry["constituents"]):
                        out.append((f"{base}_{c}", "real", (v, b, c, i + 1)))
                else:
                    out.append((base, "real", (v, b, name, None)))
        return out

    def _value(self, kind: str, payload, pools: dict, dims: dict):
        if kind == "counter":
            return np.int32(self.counter[payload])
        if kind in ("start", "end"):
            text = (self.xtime_start if kind == "start" else self.xtime_end)[payload]
            return np.frombuffer(text.ljust(sio.STRLEN)[:sio.STRLEN].encode("ascii"), "S1")
        v, b, name, index = payload
        return sio._file_value(name, pools, dims, located=(self.buffers[v][b], index))

    def write(self, path: Path, *, pools: dict, attributes: dict, config: dict, first: bool) -> None:
        """One record of the output stream: xtime, the fields time series
        stats do not apply to as they are, then the instance's fields."""
        dims = sio._out_dims(pools)
        extra = []
        for name, kind, payload in self._names():
            value = self._value(kind, payload, pools, dims)
            if kind == "counter":
                extra.append((name, ("Time",), value))
            elif kind in ("start", "end"):
                extra.append((name, ("Time", "StrLen"), value))
            else:
                extra.append((name, ("Time",) + sio._netcdf_dims(sio._field(payload[2])), value))
        sio.write_record(path, pools=pools, members=self.raw, extra=extra, attributes=attributes, config=config,
                         first=first)


def tss_bootstrap(host: dict, config: dict, streams: dict | None) -> dict:
    """What ``ocn_analysis_bootstrap`` copies for each enabled timeSeriesStats
    instance, right after the input stream's read: the host pools' arrays of
    the instance's stream fields (copies, before the forward mode's set-up
    touches them)."""
    copies: dict = {}
    for member in enabled(config):
        if _tss_instance(member) is None or streams is None:
            continue
        stream = streams.get(config[_key(member, "output_stream")])
        if stream is None:
            continue
        for _, name in stream["members"]:
            located = sio._locate(name, host)
            entry = sio._field(name)
            if located is None or entry is None or "array" in entry:
                continue
            # the pool _locate found it in (so that _locate finds the copy the same way)
            pool = next(p for p in (sio._pool_of(entry), *host)
                        if p not in ("scratch", "tend") and host.get(p, {}).get(name) is located[0])
            copies.setdefault(pool, {})[name] = np.array(sio._host(located[0]), copy=True)
    return copies
