"""The native MPAS-Ocean v8.4.2 analysis-member fixture (tests/data/oracles/mpas_ocean_native_am).

For each analysis-member group, case and precision: MPAS-Model v8.4.2's own
``ocean_model`` (``build.sh``) runs its forward mode on the init file of the
stream fixture (``tests/data/oracles/mpas_ocean_native/<mesh>/<precision>/init.nc``,
which MPAS's init mode wrote) for three 5-minute steps with the group's
analysis members enabled, each writing its output stream to one file
(``filename_interval="none"``) and, where the member has one, its text
files. The forward ``output`` stream is not written (the stream fixture
holds it). The fixture keeps the namelist, the streams, each member's output
file byte for byte as MPAS wrote it (CDF-5; its ``file_id`` and
``parent_id`` attributes are random per run, every word is reproducible) and
the text files as written.

Groups and cases (``GROUPS``):

- ``global_stats``: ``globalStats`` with its text files.
  - ``channel``: computed and written on startup and at each output (every step);
  - ``varres``: computed on startup and every 10 minutes, written every
    5 minutes but not on startup (the record at 15 minutes holds the
    10-minute words);
  - ``channel_filter_frazil``: the channel with the frequency-filtered
    thickness and frazil formation on (their fields are read).
- ``weighted_averages``: ``surfaceAreaWeightedAverages`` and
  ``layerVolumeWeightedAverage`` (no text files).
  - ``channel``: both computed and written on startup and every step, the
    active-tracer budgets off (their rows stay 0);
  - ``varres``: computed on startup and every 10 minutes, written every
    5 minutes but not on startup, the budgets off;
  - ``channel_budgets``: as ``channel`` with the active-tracer budgets on
    (their fields are read).
- ``mixed_layer_depths``: ``mixedLayerDepths`` (no text files).
  - ``channel``: the default thresholds, linear interpolation;
  - ``channel_sensitive``: thresholds small enough that the columns find
    their mixed layer;
  - ``varres_quadratic``: quadratic interpolation, small thresholds,
    computed on startup and every 10 minutes, not written on startup;
  - ``channel_cubic``: cubic interpolation, small thresholds;
  - ``channel_unreached``: thresholds no column reaches (every fallback,
    v8.4.2's density-gradient level-index column among them).
- ``time_series_stats``: ``timeSeriesStatsCustom`` over six steps
  (``RUN_DURATIONS``), its stream holding xtime, ssh, normalVelocity,
  layerThickness, activeTracers (a var_array), vertVelocityTop,
  kineticEnergyCell, areaCell (no Time: written as it is) and maxLevelCell
  (an integer: written as it is); no restart stream.
  - ``channel_avg``: avg, computed every step and on startup (written on
    startup), one window reset every 10 minutes;
  - ``channel_min``, ``channel_max``, ``channel_sum``, ``channel_sos``: the
    other operations, no startup compute;
  - ``varres_windows``: two buffers (from the start and from 5 minutes),
    computed every 10 minutes, durations shorter than their repeats;
  - ``channel_truncated``: a duration longer than its repeat interval,
    which v8.4.2 "truncates" by setting the repeat to the reset interval.
- ``transect_transport``: ``transectTransport``, its masks, signs and group
  read from an input stream (``transects.nc``, written here: one transect
  and one group, as v8.4.2's Registry fixes their counts to 1; the masked
  edges are those across the mesh's middle whose normal has an x part, the
  sign that part's; the file is kept in the fixture). The stream reads the
  four integer fields only: v8.4.2's SMIOL cannot read the var_struct's 1-d
  text fields (``transectNames``, ``transectGroupNames``: "1-d char
  variables not yet implemented in SMIOL", then SIGSEGV), so the group
  names stay blank and the namelist's group is ``''`` (the default
  ``'all'`` matches no group and v8.4.2 reads an unset index: SIGSEGV).
  - ``channel``: computed and written on startup and every step;
  - ``varres``: computed on startup and every 10 minutes, not written on
    startup;
  - ``channel_skipped``: every mask 0 (the transect is skipped: its sums
    stay 0).

Run on pb inside the ``mesh`` environment, with the native builds made by
``build.sh`` (the stream fixture's ``make_fixture.py`` sits beside this file):

    pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e mesh \\
        python tools/mpas_ocean_native/make_am_fixture.py <build dir> <work dir> \\
        tests/data/oracles/mpas_ocean_native tests/data/oracles/mpas_ocean_native_am
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fixture as mf  # noqa: E402

RUN_DURATION = "00:15:00"
#: groups that run longer than RUN_DURATION (their windows need more steps)
RUN_DURATIONS = {"time_series_stats": "00:30:00"}
STEP = "00:05:00"

#: each member's namelist switches and output stream (its file, interval and members)
_GLOBAL_STATS_STREAM = ("globalStatsOutput", "globalStats.nc",
                        ('<var_struct name="globalStatsAM"/>', '<var name="xtime"/>',
                         '<var name="daysSinceStartOfSim"/>'))


def _global_stats(compute_interval: str = "output_interval", on_startup: bool = True,
                  write_on_startup: bool = True) -> dict:
    return {"config_AM_globalStats_enable": ".true.",
            "config_AM_globalStats_compute_interval": f"'{compute_interval}'",
            "config_AM_globalStats_compute_on_startup": ".true." if on_startup else ".false.",
            "config_AM_globalStats_write_on_startup": ".true." if write_on_startup else ".false.",
            "config_AM_globalStats_text_file": ".true.",
            "config_AM_globalStats_directory": "'analysis_members'"}

_SURFACE_STREAM = ("surfaceAreaWeightedAveragesOutput", "surfaceAreaWeightedAverages.nc",
                   ('<var_struct name="surfaceAreaWeightedAveragesAM"/>', '<var name="xtime"/>'))
_LAYER_STREAM = ("layerVolumeWeightedAverageOutput", "layerVolumeWeightedAverage.nc",
                 ('<var_struct name="layerVolumeWeightedAverageAM"/>', '<var name="xtime"/>'))
_MLD_STREAM = ("mixedLayerDepthsOutput", "mixedLayerDepths.nc",
               ('<var_struct name="mixedLayerDepthsAM"/>', '<var name="xtime"/>'))


def _member(name: str, compute_interval: str = "output_interval", on_startup: bool = True,
            write_on_startup: bool = True) -> dict:
    return {f"config_AM_{name}_enable": ".true.",
            f"config_AM_{name}_compute_interval": f"'{compute_interval}'",
            f"config_AM_{name}_compute_on_startup": ".true." if on_startup else ".false.",
            f"config_AM_{name}_write_on_startup": ".true." if write_on_startup else ".false."}


def _weighted(compute_interval: str = "output_interval", write_on_startup: bool = True) -> dict:
    return {**_member("surfaceAreaWeightedAverages", compute_interval, write_on_startup=write_on_startup),
            **_member("layerVolumeWeightedAverage", compute_interval, write_on_startup=write_on_startup)}


def _mld(interp: int = 1, sensitive: bool = False, compute_interval: str = "output_interval",
         write_on_startup: bool = True, unreached: bool = False) -> dict:
    """mixedLayerDepths; ``sensitive``: thresholds small enough that the
    columns find their mixed layer; ``unreached``: thresholds no column
    reaches (every depth takes its fallback)."""
    settings = {**_member("mixedLayerDepths", compute_interval, write_on_startup=write_on_startup),
                "config_AM_mixedLayerDepths_interp_method": str(interp)}
    if sensitive:
        settings.update({"config_AM_mixedLayerDepths_crit_temp_threshold": "1.0e-6",
                         "config_AM_mixedLayerDepths_crit_dens_threshold": "1.0e-7",
                         "config_AM_mixedLayerDepths_temp_gradient_threshold": "1.0e-12",
                         "config_AM_mixedLayerDepths_den_gradient_threshold": "1.0e-13"})
    if unreached:
        settings.update({"config_AM_mixedLayerDepths_crit_temp_threshold": "1.0e3",
                         "config_AM_mixedLayerDepths_crit_dens_threshold": "1.0e3",
                         "config_AM_mixedLayerDepths_temp_gradient_threshold": "1.0",
                         "config_AM_mixedLayerDepths_den_gradient_threshold": "1.0"})
    return settings


_TSS_STREAM = ("timeSeriesStatsCustomOutput", "timeSeriesStatsCustom.nc",
               ('<var name="xtime"/>', '<var name="ssh"/>', '<var name="normalVelocity"/>',
                '<var name="layerThickness"/>', '<var_array name="activeTracers"/>', '<var name="vertVelocityTop"/>',
                '<var name="kineticEnergyCell"/>', '<var name="areaCell"/>', '<var name="maxLevelCell"/>'))


def _tss(operation: str = "avg", compute_interval: str = "dt", on_startup: bool = False,
         reference_times: str = "initial_time", duration_intervals: str = "repeat_interval",
         repeat_intervals: str = "reset_interval", reset_intervals: str = "00:10:00") -> dict:
    return {**_member("timeSeriesStatsCustom", compute_interval, on_startup, on_startup),
            "config_AM_timeSeriesStatsCustom_restart_stream": "'none'",
            "config_AM_timeSeriesStatsCustom_operation": f"'{operation}'",
            "config_AM_timeSeriesStatsCustom_reference_times": f"'{reference_times}'",
            "config_AM_timeSeriesStatsCustom_duration_intervals": f"'{duration_intervals}'",
            "config_AM_timeSeriesStatsCustom_repeat_intervals": f"'{repeat_intervals}'",
            "config_AM_timeSeriesStatsCustom_reset_intervals": f"'{reset_intervals}'"}


_TRANSECT_STREAM = ("transectTransportOutput", "transectTransport.nc",
                    ('<var name="xtime"/>', '<var name="transectVolumeTransport"/>',
                     '<var name="transectVolumeTransportZ"/>'))
#: the transects input stream (its file written by _transects_file)
_TRANSECTS_INPUT = ('<stream name="transects" type="input" filename_template="transects.nc" '
                    'input_interval="initial_only" >\n'
                    + "".join(f'\t<var name="{n}"/>\n' for n in ("transectEdgeMasks", "transectEdgeMaskSigns",
                                                                 "nTransectsInGroup", "transectsInGroup"))
                    + '</stream>\n')


def _transect(group: str = "", compute_interval: str = "output_interval", write_on_startup: bool = True) -> dict:
    return {**_member("transectTransport", compute_interval, write_on_startup=write_on_startup),
            "config_AM_transectTransport_transect_group": f"'{group}'"}


def _transects_file(init: Path, out: Path, group: str, skipped: bool = False) -> None:
    """One transect in one group: the edges across the mesh's middle whose
    normal has an x part (|cos angleEdge| > 0.4), within a quarter of their
    dcEdge of the middle edge column, each signed as that part; masks all 0
    when ``skipped``. CDF-2 (PnetCDF reads it)."""
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(init) as ds:
        x = ds.variables["xEdge"][:].astype(np.float64)
        angle = ds.variables["angleEdge"][:].astype(np.float64)
        dc = ds.variables["dcEdge"][:].astype(np.float64)
    across = np.abs(np.cos(angle)) > 0.4
    middle = 0.5 * (x.min() + x.max())
    target = x[across][np.argmin(np.abs(x[across] - middle))]
    on = across & (np.abs(x - target) < 0.25 * dc) & (not skipped)
    signs = np.where(on, np.where(np.cos(angle) > 0, 1, -1), 0).astype(np.int32)
    n = len(x)
    with netCDF4.Dataset(out, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        for name, size in (("nEdges", n), ("nTransects", 1), ("nTransectGroups", 1), ("maxTransectsInGroup", 1),
                           ("StrLen", 64)):
            ds.createDimension(name, size)
        ds.createVariable("transectEdgeMasks", "i4", ("nEdges", "nTransects"))[:] = on.astype(np.int32)[:, None]
        ds.createVariable("transectEdgeMaskSigns", "i4", ("nEdges", "nTransects"))[:] = signs[:, None]
        for name, dim, text in (("transectNames", "nTransects", "middle"),
                                ("transectGroupNames", "nTransectGroups", group)):
            var = ds.createVariable(name, "S1", (dim, "StrLen"))
            var[:] = netCDF4.stringtochar(np.array([text], "S64"))
        ds.createVariable("nTransectsInGroup", "i4", ("nTransectGroups",))[:] = [1]
        ds.createVariable("transectsInGroup", "i4", ("nTransectGroups", "maxTransectsInGroup"))[:] = [[1]]


#: transect_transport cases: case -> (the group name in the file (not read), every mask 0)
TRANSECT_FILES = {"channel": ("all", False), "varres": ("all", False), "channel_skipped": ("all", True)}

#: group -> case -> (mesh, namelist settings, AM streams)
GROUPS = {
    "global_stats": {
        "channel": ("channel", _global_stats(), (_GLOBAL_STATS_STREAM,)),
        "varres": ("varres", _global_stats("00:10:00", write_on_startup=False), (_GLOBAL_STATS_STREAM,)),
        "channel_filter_frazil": ("channel", {**_global_stats(), "config_use_freq_filtered_thickness": ".true.",
                                              "config_use_frazil_ice_formation": ".true."},
                                  (_GLOBAL_STATS_STREAM,)),
    },
    "weighted_averages": {
        "channel": ("channel", {**_weighted(), "config_compute_active_tracer_budgets": ".false."},
                    (_SURFACE_STREAM, _LAYER_STREAM)),
        "varres": ("varres", {**_weighted("00:10:00", write_on_startup=False),
                              "config_compute_active_tracer_budgets": ".false."}, (_SURFACE_STREAM, _LAYER_STREAM)),
        "channel_budgets": ("channel", {**_weighted(), "config_compute_active_tracer_budgets": ".true."},
                            (_SURFACE_STREAM, _LAYER_STREAM)),
    },
    "mixed_layer_depths": {
        "channel": ("channel", _mld(), (_MLD_STREAM,)),
        "channel_sensitive": ("channel", _mld(sensitive=True), (_MLD_STREAM,)),
        "varres_quadratic": ("varres", _mld(2, True, "00:10:00", write_on_startup=False), (_MLD_STREAM,)),
        "channel_cubic": ("channel", _mld(3, True), (_MLD_STREAM,)),
        "channel_unreached": ("channel", _mld(unreached=True), (_MLD_STREAM,)),
    },
    "time_series_stats": {
        "channel_avg": ("channel", _tss(on_startup=True), (_TSS_STREAM,)),
        "channel_min": ("channel", _tss("min"), (_TSS_STREAM,)),
        "channel_max": ("channel", _tss("max"), (_TSS_STREAM,)),
        "channel_sum": ("channel", _tss("sum"), (_TSS_STREAM,)),
        "channel_sos": ("channel", _tss("sos"), (_TSS_STREAM,)),
        "varres_windows": ("varres", _tss(compute_interval="00:10:00",
                                          reference_times="initial_time;0001-01-01_00:05:00",
                                          duration_intervals="00:10:00;repeat_interval",
                                          repeat_intervals="00:15:00;reset_interval",
                                          reset_intervals="00:15:00;00:20:00"), (_TSS_STREAM,)),
        "channel_truncated": ("channel", _tss(duration_intervals="00:15:00", repeat_intervals="00:10:00",
                                              reset_intervals="00:20:00"), (_TSS_STREAM,)),
    },
    "transect_transport": {
        "channel": ("channel", _transect(), (_TRANSECT_STREAM,)),
        "varres": ("varres", _transect(compute_interval="00:10:00", write_on_startup=False), (_TRANSECT_STREAM,)),
        "channel_skipped": ("channel", _transect(), (_TRANSECT_STREAM,)),
    },
}


def _streams(am_streams, duration: str = RUN_DURATION, inputs: str = "") -> str:
    text = ('<streams>\n'
            '<immutable_stream name="mesh" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="input" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="restart" type="input;output" filename_template="restart.$Y-$M-$D_$h.$m.$s.nc" '
            'filename_interval="output_interval" reference_time="0001-01-01_00:00:00" clobber_mode="truncate" '
            f'input_interval="initial_only" output_interval="{duration}" />\n' + inputs)
    for name, filename, members in am_streams:
        text += (f'<stream name="{name}" type="output" filename_template="{filename}" filename_interval="none" '
                 f'reference_time="0001-01-01_00:00:00" clobber_mode="truncate" output_interval="{STEP}" >\n')
        text += "".join(f"\t{m}\n" for m in members)
        text += '</stream>\n'
    return text + '</streams>\n'


def make(build: Path, work: Path, stream_fixture: Path, fixture: Path, groups=None) -> None:
    for group in groups or GROUPS:
        for case, (mesh, settings, am_streams) in GROUPS[group].items():
            for precision in mf.PRECISIONS:
                run = work / group / case / precision
                shutil.rmtree(run, ignore_errors=True)
                (run / "analysis_members").mkdir(parents=True)
                shutil.copy(stream_fixture / mesh / precision / "init.nc", run / "init.nc")
                native = build / mf.PRECISIONS[precision]
                duration = RUN_DURATIONS.get(group, RUN_DURATION)
                text = mf._set((native / "namelist.ocean.forward").read_text(), "config_run_duration",
                               f"'{duration}'")
                for name, value in settings.items():
                    text = mf._set(text, name, value)
                (run / "namelist.ocean").write_text(text)
                transects = group == "transect_transport"
                if transects:
                    _transects_file(run / "init.nc", run / "transects.nc", *TRANSECT_FILES[case])
                (run / "streams.ocean").write_text(_streams(am_streams, duration,
                                                            _TRANSECTS_INPUT if transects else ""))
                mf._model(build, precision, run)
                out = fixture / group / case / precision
                shutil.rmtree(out, ignore_errors=True)
                out.mkdir(parents=True)
                for name in ("namelist.ocean", "streams.ocean"):
                    shutil.copy(run / name, out / name)
                for _, filename, _ in am_streams:
                    shutil.copy(run / filename, out / filename)
                if transects:
                    shutil.copy(run / "transects.nc", out / "transects.nc")
                for path in sorted((run / "analysis_members").glob("*.txt")):
                    shutil.copy(path, out / path.name)
                print(group, case, precision, sorted(p.name for p in out.iterdir()))
    lines = []
    for path in sorted(fixture.glob("*/*/*/*")):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(fixture)}")
    # the init files each case ran on
    for mesh in sorted({m for g in GROUPS.values() for m, _, _ in g.values()}):
        for precision in mf.PRECISIONS:
            path = stream_fixture / mesh / precision / "init.nc"
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  ../mpas_ocean_native/{mesh}/{precision}/init.nc")
    (fixture / "inputs.sha256").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    make(*(Path(a).resolve() for a in sys.argv[1:5]), groups=sys.argv[5:] or None)
