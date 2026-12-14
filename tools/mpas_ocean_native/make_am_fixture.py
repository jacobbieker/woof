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
}


def _streams(am_streams) -> str:
    text = ('<streams>\n'
            '<immutable_stream name="mesh" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="input" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="restart" type="input;output" filename_template="restart.$Y-$M-$D_$h.$m.$s.nc" '
            'filename_interval="output_interval" reference_time="0001-01-01_00:00:00" clobber_mode="truncate" '
            f'input_interval="initial_only" output_interval="{RUN_DURATION}" />\n')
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
                text = mf._set((native / "namelist.ocean.forward").read_text(), "config_run_duration",
                               f"'{RUN_DURATION}'")
                for name, value in settings.items():
                    text = mf._set(text, name, value)
                (run / "namelist.ocean").write_text(text)
                (run / "streams.ocean").write_text(_streams(am_streams))
                mf._model(build, precision, run)
                out = fixture / group / case / precision
                shutil.rmtree(out, ignore_errors=True)
                out.mkdir(parents=True)
                for name in ("namelist.ocean", "streams.ocean"):
                    shutil.copy(run / name, out / name)
                for _, filename, _ in am_streams:
                    shutil.copy(run / filename, out / filename)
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
