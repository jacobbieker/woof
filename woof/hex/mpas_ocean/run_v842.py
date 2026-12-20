"""``woof hex ocean run``: MPAS-Ocean v8.4.2's forward mode on an MPAS init file.

Reads an ocean namelist (``namelist.ocean``), optionally a ``streams.ocean``,
and an MPAS-Ocean init file (with its mesh, as ``ocean_model``'s ``mesh`` and
``input`` streams read them; :mod:`woof.hex.mpas_ocean.stream_io_v842`),
then runs what ``ocn_forward_mode_init`` and ``ocn_forward_mode_run`` do:

- :func:`woof.hex.mpas_ocean.mesh_init_v842.forward_mode_init`: the mesh
  fields the forward mode derives, the cold start
  (:func:`woof.hex.mpas_ocean.forward_v842.cold_start`) and the startup
  velocity reconstruction; ``xtime``, ``simulationStartTime`` and
  ``daysSinceStartOfSim`` set as ``ocn_forward_mode_init`` sets them;
- the output stream on startup (``config_write_output_on_startup``) and at
  each ring of its ``output_interval`` (``streams.ocean``'s ``output``
  stream: its members and interval; without a streams file, the mesh,
  state, diagnostics and tracers every step; a streams file without an
  ``output`` stream, none), one ``Time`` record each, to ``out/output.nc``;
  the intervals count from the stream's ``reference_time``;
- the time steps (:func:`woof.hex.mpas_ocean.forward_v842.advance`) until
  ``config_run_duration`` (or ``config_stop_time``) or ``--steps``;
- the enabled analysis members (:mod:`woof.hex.mpas_ocean.analysis_v842`):
  computed on startup and after each step as their alarms ring, their
  output streams written to ``out/<file>`` and their text files under
  ``out/<directory>``;
- ``out/restart.npz`` (:func:`woof.hex.mpas_ocean.forward_v842.write_restart`,
  bitwise): ``--restart`` continues the run as if never stopped.

The precision is the init file's (binary64 words: RKIND 8) unless
``--precision`` names one. At RKIND 8 the run is MPAS's double build, which
promotes the default real (``-fdefault-real-8``): its default-real literals
are binary64 (the land levels' ``-1e34`` after the vertical mixing,
:data:`woof.hex.mpas_ocean.vmix_v842.DEFAULT_REAL_8`). Every word is held to the native v8.4.2
``ocean_model`` (``tools/mpas_ocean_native``) in exact mode
(``tests/test_mpas_ocean_stream_io.py``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from . import analysis_v842, forward_v842, mesh_init_v842, stream_io_v842, vmix_v842

#: the output stream without a streams file: the default streams.ocean's
DEFAULT_OUTPUT = (("var_struct", "mesh"), ("var_struct", "state"), ("var_struct", "diagnostics"),
                  ("var_struct", "tracers"))


def _interval(text: str, knob: str) -> int | None:
    """An MPAS interval in seconds (None for 'none'); a non-zero months or years part is refused."""
    if text in ("none", "", None):
        return None
    if "-" in text:
        # the full form YYYY-MM-DD_hh:mm:ss: a fixed span only without years or months
        date, _, clock = text.partition("_")
        parts = date.split("-")
        if len(parts) != 3 or not all(p.isdigit() for p in parts) or int(parts[0]) or int(parts[1]):
            _refuse_interval(knob, text)
        text = f"{parts[2]}_{clock or '00:00:00'}"
    seconds = forward_v842.interval_seconds(text)
    if seconds <= 0:
        _refuse_interval(knob, text)
    return seconds


def _refuse_interval(knob: str, text: str):
    raise ConfigurationRefusal(knob=knob, value=text, reason="an interval in days, hours, minutes and seconds runs",
                               declaration=f"{knob} = '[DDDD_]hh:mm:ss'")


def _steps(config: dict, clock: forward_v842.Clock) -> int:
    """The steps until the stop time (``mpas_is_clock_stop_time``: the
    first step at or past it)."""
    duration = config.get("config_run_duration", "none")
    if duration not in ("none", ""):
        span = _interval(duration, "config_run_duration")
    elif config.get("config_stop_time", "none") not in ("none", ""):
        span = clock.seconds(config["config_stop_time"], "config_stop_time") - clock.now
    else:
        raise ConfigurationRefusal(knob="config_run_duration", value=duration,
                                   reason="the run needs a stop: a duration or a stop time",
                                   declaration="config_run_duration = '[DDDD_]hh:mm:ss', or config_stop_time")
    return max(0, -(-span // clock.step))


def _days_since_start(pools: dict, clock: forward_v842.Clock, configs: dict) -> None:
    """``daysSinceStartOfSim`` at startup (as each step sets it)."""
    import cupy as cp
    d = pools["diagnostics"]
    real = d["daysSinceStartOfSim"].dtype.type
    start = clock.seconds(configs["diagnostics:simulationStartTime"], "diagnostics:simulationStartTime")
    d["daysSinceStartOfSim"][...] = cp.asarray(real(real(clock.now - start) * real(real(1.0) / real(86400.0))))


def _sidecar(restart) -> Path:
    return Path(str(restart) + ".configs.json")


def run(**kwargs) -> forward_v842.Clock:
    """A run from ``input`` (a cold start) or ``restart`` (continued);
    writes ``out/output.nc`` and ``out/restart.npz``. Returns the clock.

    Keywords: ``namelist``, ``input``, ``streams``, ``out``, ``precision``, ``restart``, ``n_steps``.
    The output files are written through the Rust NetCDF writer, open across the records and
    closed here (the records written so far stay when the run raises)."""
    try:
        clock = _run(**kwargs)
    except BaseException:
        try:
            stream_io_v842.finish_outputs()
        except Exception:
            stream_io_v842.finish_outputs(abort=True)
        raise
    stream_io_v842.finish_outputs()
    return clock


def _run(*, namelist, input=None, streams=None, out, precision: str | None = None, restart=None,
         n_steps: int | None = None) -> forward_v842.Clock:
    out = Path(out)
    if input is not None and restart is not None:
        raise ValueError("a run starts from an init file (input) or a restart, not both")
    config = stream_io_v842.read_namelist(namelist)
    if restart is None and config["config_do_restart"]:
        raise ConfigurationRefusal(knob="config_do_restart", value=True,
                                   reason="MPAS restart files are not read; a run continues from a restart.npz",
                                   declaration="config_do_restart = .false. (and --restart restart.npz to continue)")
    if restart is None and config["config_start_time"] == "file":
        raise ConfigurationRefusal(knob="config_start_time", value="file",
                                   reason="'file' names the restart timestamp file; a cold start needs a time",
                                   declaration="config_start_time = 'YYYY-MM-DD_hh:mm:ss'")
    if streams is None:
        stream_files = {"mesh": None, "input": None, "inputs": {},
                        "output": {"file": "output.nc", "interval": config["config_dt"], "reference_time": None,
                                   "members": list(DEFAULT_OUTPUT)}}
    else:
        stream_files = stream_io_v842.read_streams(streams)
    # a streams file without an output stream writes none, as ocean_model does
    output = stream_files["output"]
    every = None if output is None else _interval(output["interval"], "streams.output.output_interval")
    if restart is not None:
        saved = json.loads(_sidecar(restart).read_text(encoding="utf-8"))
        configs = {**config, **saved["geometry"], "diagnostics:simulationStartTime": saved["simulationStartTime"],
                   "package:thicknessFilterActive": bool(config["config_use_freq_filtered_thickness"]),
                   vmix_v842.DEFAULT_REAL_8: True}
        like = {p: {n: None for n in fields} for p, fields in saved["layout"].items()}
        pools, clock = forward_v842.read_restart(restart, like=like, configs=configs)
        if precision is not None and mesh_init_v842._precision_of(pools["state"]["layerThickness"]) != precision:
            raise ConfigurationRefusal(knob="--precision", value=precision, reason="a restart runs at its own precision",
                                       declaration="--precision as the restart was written, or none")
        geometry, start_text = saved["geometry"], saved["simulationStartTime"]
    else:
        # an init file given explicitly is the mesh stream's file too; otherwise the streams file's
        mesh_path = None if input is not None else stream_files["mesh"]
        input = input or stream_files["input"]
        if input is None:
            raise ValueError("a cold start needs --input (or a streams file naming the input stream's file)")
        if precision is None:
            precision = _file_precision(input)
        host, geometry = stream_io_v842.read_input(input, config=config, precision=precision, mesh_path=mesh_path)
        start_text = host["diagnostics"]["simulationStartTime"]
        # ocn_analysis_bootstrap runs after the input read, before the forward mode's set-up
        bootstrap = analysis_v842.tss_bootstrap(host, config, None if streams is None else stream_files["streams"])
        # then the remaining initial_only input streams: forcing_data
        if stream_files.get("forcing") is not None:
            stream_io_v842.read_forcing(host, stream_files["forcing"], config=config)
        configs = {**config, **geometry, "diagnostics:simulationStartTime": start_text,
                   "package:thicknessFilterActive": bool(config["config_use_freq_filtered_thickness"]),
                   vmix_v842.DEFAULT_REAL_8: True}
        pools = stream_io_v842.device_pools(host)
        clock = mesh_init_v842.forward_mode_init(pools=pools, configs=configs)
        pools["diagnostics"]["xtime"] = clock.time_stamp
        _days_since_start(pools, clock, configs)
    out.mkdir(parents=True, exist_ok=True)
    target = None if output is None else out / Path(output["file"]).name
    attributes = {"model_name": "woof hex ocean", "core_name": "ocean", "version": "8.4.2",
                  "on_a_sphere": "YES" if geometry["mesh:on_a_sphere"] else "NO",
                  "sphere_radius": geometry["mesh:sphere_radius"],
                  "is_periodic": "YES" if geometry["mesh:is_periodic"] else "NO",
                  "x_period": geometry["mesh:x_period"], "y_period": geometry["mesh:y_period"]}
    # MPAS rings the output alarm at the stream's reference_time plus whole intervals
    reference = clock.start
    if output is not None and output.get("reference_time"):
        reference = clock.seconds(output["reference_time"], "streams.output.reference_time")
    analysis = None
    if analysis_v842.enabled(config):
        analysis = analysis_v842.Analysis(pools=pools, config=config, configs=configs, clock=clock,
                                          streams=None if streams is None else stream_files["streams"], out=out,
                                          attributes=attributes, interval_seconds=_interval,
                                          restart=restart is not None,
                                          bootstrap=None if restart is not None else bootstrap,
                                          inputs=None if streams is None else stream_files["inputs"])
        analysis.startup()
    written = False
    if output is not None and config["config_write_output_on_startup"]:
        stream_io_v842.write_output(target, pools=pools, members=output["members"], attributes=attributes,
                                    config=config, stream=True)
        written = True
    total = _steps(config, clock) if n_steps is None else n_steps
    for _ in range(total):
        forward_v842.advance(pools=pools, configs=configs, clock=clock, n_steps=1)
        if analysis is not None:
            analysis.after_step()
        if every is not None and (clock.now - reference) % every == 0:
            if written:
                stream_io_v842.append_output(target, pools=pools)
            else:
                stream_io_v842.write_output(target, pools=pools, members=output["members"], attributes=attributes,
                                            config=config, stream=True)
                written = True
    forward_v842.write_restart(out / "restart.npz", pools=pools, clock=clock)
    layout = {p: list(fields) for p, fields in pools.items()}
    _sidecar(out / "restart.npz").write_text(json.dumps(
        {"geometry": geometry, "simulationStartTime": start_text, "layout": layout}) + "\n", encoding="utf-8")
    return clock


def _file_precision(path) -> str:
    with stream_io_v842._Source(path) as ds:
        for name in ("layerThickness", "areaCell", "dcEdge"):
            if name in ds.variables:
                return "r8" if np.dtype(ds.variables[name].dtype).itemsize == 8 else "r4"
    return "r8"


def main(args) -> int:
    clock = run(namelist=args.namelist, input=args.input, streams=args.streams, out=args.out,
                precision=args.precision, restart=args.restart, n_steps=args.steps)
    print(json.dumps({"model": "ocean", "clock": clock.time_stamp, "out": str(args.out)}))
    return 0
