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

    cfl = sub.add_parser("cfl", help="the binding cells of the barotropic, internal-wave and advective CFLs of "
                                     "an MPAS mesh or init file; suggested config_dt and config_btr_dt "
                                     "(woof.hex.mpas_ocean.geography)")
    cfl.add_argument("mesh", help="an MPAS-Ocean mesh or init file (bottomDepth, or give --depth-m)")
    cfl.add_argument("--depth-m", type=float, default=None, help="assume this depth everywhere (m)")
    cfl.add_argument("--u-max", type=float, default=None, help="advective speed (m/s, default 2)")
    cfl.add_argument("--c-internal", type=float, default=None,
                     help="first baroclinic gravity-wave speed (m/s, default 3)")
    cfl.add_argument("--safety", type=float, default=None, help="fraction of each raw limit (default 0.5)")
    cfl.set_defaults(handler=_cfl)

    preset = sub.add_parser("preset", help="scale-aware settings per mesh (plan S2): E3SM v3.2.0's own row for one "
                                           "of its meshes, or WOOF's fit to an MPAS mesh (woof.hex.mpas_ocean.presets)")
    which = preset.add_mutually_exclusive_group(required=True)
    which.add_argument("name", nargs="?", help="an E3SM mesh name (oRRS18to6v3, EC30to60E2r2, ...)")
    which.add_argument("--list", action="store_true", help="list E3SM's meshes with a row")
    which.add_argument("--fit", metavar="MESH", help="fit settings to an MPAS mesh or init file")
    preset.add_argument("--lane", choices=("v842", "e3sm"), default="v842",
                        help="v842: a namelist for woof hex ocean run (default); e3sm: the E3SM lane's options as "
                             "JSON")
    preset.add_argument("--depth-m", type=float, default=None, help="--fit: assume this depth everywhere (m)")
    preset.set_defaults(handler=_preset)

    quality = sub.add_parser("quality", help="the ocean mesh-quality gates (triangle quality, edge "
                                             "orthogonality, neighbour spacing ratio, one-neighbour cells)")
    quality.add_argument("mesh", help="an MPAS mesh file")
    quality.set_defaults(handler=_quality)

    density = sub.add_parser("density", help="a woof-hex.density.v1 raster from ocean builders (coast, "
                                             "bathymetry slope, Rossby radius, straits) for woof mesh "
                                             "--density-raster")
    density.add_argument("--output", required=True, help="the density raster (.nc)")
    density.add_argument("--background-km", type=float, required=True)
    density.add_argument("--bathymetry", default=None,
                         help="bathymetry .npz (tools/fetch_mpas_ocean_init_data.py): coast, slope, physical Rossby")
    density.add_argument("--region", default=None, help="W,S,E,N (degrees) the bathymetry builders judge")
    density.add_argument("--coast-km", type=float, default=None, help="coast: spacing at the shoreline (km)")
    density.add_argument("--coast-within-km", type=float, default=None,
                         help="coast: how far offshore the coast spacing holds (default 2 x --coast-km)")
    density.add_argument("--slope-km", type=float, default=None,
                         help="bathymetry slope: the finest spacing (km); coarsest is --background-km")
    density.add_argument("--rossby", choices=("rrs", "physical"), default=None, help="Rossby-radius scaling")
    density.add_argument("--rossby-fine-km", type=float, default=None,
                         help="Rossby: the finest spacing (rrs: at the poles; km)")
    density.add_argument("--straits", nargs="?", const="", default=None,
                         help="refine the straits of a table (no value: the shipped table)")
    density.add_argument("--strait", action="append", default=None, help="only this strait (repeatable)")
    density.add_argument("--n-across", type=int, default=3, help="cells across a strait (>= 3; critical: >= 1)")
    density.add_argument("--critical-n-across", type=int, default=1,
                         help="cells across a declared critical passage (default 1; Bosporus, Dardanelles, "
                              "Kerch in the shipped table)")
    density.add_argument("--max-raster-cells", type=int, default=None)
    density.set_defaults(handler=_density)


def _run(args) -> int:
    from woof.hex.mpas_ocean import run_v842
    if args.restart is not None and args.input is not None:
        raise SystemExit("woof hex ocean run: give --input (a cold start) or --restart, not both")
    if args.restart is None and args.input is None and args.streams is None:
        raise SystemExit("woof hex ocean run: give --input or --streams (a cold start), or --restart")
    return run_v842.main(args)


def _cfl(args) -> int:
    from woof.hex.density import DensityRefusal
    try:
        return _cfl_body(args)
    except DensityRefusal as error:
        raise SystemExit(f"woof hex ocean: {error}") from None


def _cfl_body(args) -> int:
    import json

    from woof.hex.mpas_ocean import geography
    options = {k: v for k, v in (("u_max", args.u_max), ("c_internal", args.c_internal),
                                 ("safety", args.safety)) if v is not None}
    print(json.dumps(geography.cfl_from_file(args.mesh, depth_m=args.depth_m, **options), indent=2))
    return 0


def _preset(args) -> int:
    import json

    from woof.hex.density import DensityRefusal
    from woof.hex.mpas_ocean import presets
    try:
        if args.list:
            print("\n".join(presets.names()))
            return 0
        result = presets.fit(args.fit, args.lane, depth_m=args.depth_m) if args.fit else \
            presets.preset(args.name, args.lane)
    except (presets.PresetRefusal, DensityRefusal) as error:
        raise SystemExit(f"woof hex ocean: {error}") from None
    if args.lane == "v842":
        print(presets.namelist_text(result), end="")
    else:
        print(json.dumps({k: v for k, v in result.items() if k != "cfl"}, indent=2))
    return 0


def _quality(args) -> int:
    from woof.hex.density import DensityRefusal
    try:
        return _quality_body(args)
    except DensityRefusal as error:
        raise SystemExit(f"woof hex ocean: {error}") from None


def _quality_body(args) -> int:
    import json

    from woof.hex.mpas_ocean import geography, stream_io_v842
    names = ("cellsOnVertex", "cellsOnEdge", "verticesOnEdge", "cellsOnCell", "nEdgesOnCell", "areaCell",
             "latCell", "lonCell", "latVertex", "lonVertex", "maxLevelCell")
    v, _, _ = stream_io_v842.read_mesh_file(args.mesh, names)
    keep = (v["maxLevelCell"].reshape(-1) > 0) if "maxLevelCell" in v else None
    report = geography.mesh_quality(v, keep=keep)
    print(json.dumps(report.as_dict(), indent=2))
    return 0 if report.ok else 1


def _density(args) -> int:
    from woof.hex.density import DensityRefusal
    try:
        return _density_body(args)
    except DensityRefusal as error:
        raise SystemExit(f"woof hex ocean: {error}") from None


def _density_body(args) -> int:
    import json

    from woof.hex import density as dens
    from woof.hex.mpas_ocean import geography as geo
    region = None
    if args.region is not None:
        region = tuple(float(x) for x in args.region.split(","))
        if len(region) != 4:
            raise SystemExit("--region is W,S,E,N")
    bathymetry = None
    if args.bathymetry is not None:
        from woof.hex.mpas_ocean.global_init_v842 import load_bathymetry
        bathymetry = load_bathymetry(args.bathymetry)
    needs = [flag for flag, given in (("--coast-km", args.coast_km), ("--slope-km", args.slope_km),
                                      ("--rossby physical", args.rossby == "physical")) if given]
    if needs and bathymetry is None:
        raise SystemExit(f"{', '.join(needs)} need --bathymetry")
    sources = []
    if args.coast_km is not None:
        sources.append(geo.coast_source(bathymetry, fine_km=args.coast_km, within_km=args.coast_within_km,
                                        region=region))
    if args.slope_km is not None:
        sources.append(geo.slope_source(bathymetry, fine_km=args.slope_km, coarse_km=args.background_km,
                                        region=region))
    if args.rossby is not None:
        if args.rossby_fine_km is None:
            raise SystemExit("--rossby needs --rossby-fine-km")
        sources.append(geo.rossby_source(fine_km=args.rossby_fine_km, coarse_km=args.background_km,
                                         method=args.rossby, bathymetry=bathymetry, region=region))
    if args.straits is not None:
        table = geo.load_straits(args.straits or None)
        sources.extend(geo.strait_sources(table, n_across=args.n_across,
                                          critical_n_across=args.critical_n_across, names=args.strait))
    if not sources:
        raise SystemExit("name at least one builder: --coast-km, --slope-km, --rossby or --straits")
    options = {} if args.max_raster_cells is None else {"max_raster_cells": args.max_raster_cells}
    raster = geo.ocean_density(sources, background_km=args.background_km, **options)
    path = raster.write(args.output)
    print(json.dumps(raster.summary(path), indent=2, sort_keys=True, default=dens._json_default))
    return 0
