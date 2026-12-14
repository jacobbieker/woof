"""The ``woof hex ocean`` door: the MPAS-Ocean port, and ``run``, its forward mode on an MPAS init file."""

from __future__ import annotations

from woof.hex.coupled import registry
from woof.hex.mpas_model_door import add_model_parser

_ROW = {
    "word": "ocean",
    "name": "ocean",
    "module": "woof.hex.mpas_ocean",
    "attr": "registry-options.json",
    # the E3SM v3.2.0 lane's inventory (Lane B); `woof hex ocean options --lane e3sm`
    "lanes": {"e3sm": "registry-options-e3sm.json"},
    "verify": "woof.hex.mpas_ocean.verify:verify",
}


def add_ocean_parser(commands) -> None:
    info = registry.component(_ROW["name"])
    sub = add_model_parser(
        commands,
        word="ocean",
        help_text=f"the MPAS-Ocean port (core {info.core_dir}; status: {info.status})",
        row=_ROW,
    )
    run = sub.add_parser("run", help="MPAS-Ocean v8.4.2's forward mode on an MPAS init file "
                                     "(woof.hex.mpas_ocean.run_v842)")
    run.add_argument("--namelist", required=True, help="the ocean namelist (namelist.ocean)")
    run.add_argument("--streams", default=None,
                     help="the streams file (streams.ocean): the mesh and input files, the output stream")
    run.add_argument("--input", default=None, help="the MPAS-Ocean init file (a cold start)")
    run.add_argument("--restart", default=None, help="a restart.npz a run wrote (continue it)")
    run.add_argument("--out", required=True, help="the folder for output.nc and restart.npz")
    run.add_argument("--precision", choices=("r4", "r8"), default=None,
                     help="MPAS's RKIND: r4 or r8 (a cold start's default: the init file's words); a restart "
                          "runs at its stored precision")
    run.add_argument("--steps", type=int, default=None,
                     help="stop after this many steps (default: config_run_duration or config_stop_time)")
    run.set_defaults(handler=_run)


def _run(args) -> int:
    from woof.hex.mpas_ocean import run_v842
    if args.restart is not None and args.input is not None:
        raise SystemExit("woof hex ocean run: give --input (a cold start) or --restart, not both")
    if args.restart is None and args.input is None and args.streams is None:
        raise SystemExit("woof hex ocean run: give --input or --streams (a cold start), or --restart")
    return run_v842.main(args)
