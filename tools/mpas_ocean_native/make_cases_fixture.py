"""The native MPAS-Ocean v8.4.2 standard-case fixture (tests/data/oracles/mpas_ocean_native_cases).

Plan item C6: the idealised standard cases of MPAS-Model v8.4.2's own
``testing_and_setup/compass/ocean`` run by v8.4.2's ``ocean_model``
(``build.sh``) at their compass resolution and with their compass forward
namelists, for ``N_STEPS`` steps, so that ``woof hex ocean run`` is held word
for word to them over a long run.

For each case (``CASES``), as compass's ``init_step1``, ``init_step2`` and
``forward`` do:

1. a doubly periodic planar hexagonal mesh of the compass mesh database's
   size (``mpas_tools.planar_hex``; the database files themselves are
   ``make_planar_hex_mesh`` meshes of these sizes), converted; for soma and
   ziso, the compass mesh database's own file (``MESH_DATABASE``: soma's
   spherical SOMA_32km_grid, ziso's doubly periodic 20 km plane), converted;
2. the init mode on it with ``config_vert_levels = 1`` (100, the case's
   own grid, on the database meshes, as compass's init_step1 there),
   writing the cull mask; ``MpasCellCuller.x`` culls the marked cells;
3. the init mode on the culled mesh with the case's own levels and the
   compass ``init_step2`` options (``init.nc``, kept byte for byte; soma's
   and ziso's ``forcing.nc`` too, the forcing_data_init stream: the wind
   stress and ziso's restoring fields; on the database meshes both are
   re-stored losslessly, as 4., from tens of MB);
4. the forward mode with the compass forward options for ``N_STEPS`` steps,
   the output stream (``OUTPUT_MEMBERS``) every ``SHORT_STEPS`` steps; the
   fixture keeps the records at ``SHORT_STEPS`` (the short gate: Metal and
   host) and ``N_STEPS`` (the full gate: CUDA), re-stored losslessly
   (netCDF-4, zlib: every word as written); for ``DIGESTED`` (soma, ziso:
   68 and 19 MB of records after zlib) their words' SHA-256 digests instead,
   each field whole and level by level (``words.json``);
5. for the cases in ``LONG``, the forward mode for the long run (the output
   on startup and every interval): its last record (``long.nc``, as 4.;
   ``words.json``'s ``long`` for ``DIGESTED``) and
   the physical metrics of :func:`woof.verify.mpas_ocean_cases.case_metrics`
   on its records (``long.json``).

RKIND 8 only (the C6 gate).

Run on pb inside the ``mesh`` environment, with the native builds made by
``build.sh``:

    pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e mesh \\
        python tools/mpas_ocean_native/make_cases_fixture.py <build dir> <work dir> \\
        tests/data/oracles/mpas_ocean_native_cases [case ...]

(The scripts may run from a copy beside an existing ``pixi.toml`` with its
environments; ``WOOF_CHECKOUT`` then names the checkout whose
``woof/verify/mpas_ocean_cases.py`` computes the long runs' metrics.)
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_fixture as mf  # noqa: E402

PRECISION = "r8"
N_STEPS = 100
SHORT_STEPS = 10
OUTPUT_MEMBERS = ('<var name="xtime"/>', '<var name="ssh"/>', '<var name="normalVelocity"/>',
                  '<var name="layerThickness"/>', '<var_struct name="tracers"/>', '<var name="density"/>',
                  '<var name="vertVelocityTop"/>', '<var name="kineticEnergyCell"/>')

#: the long runs: case -> (duration, output interval)
LONG = {"lock_exchange": ("0000_18:00:00", "00:30:00"), "baroclinic_channel": ("0015_00:00:00", "0001_00:00:00"),
        "sea_mount": ("0030_00:00:00", "0001_00:00:00"), "soma": ("0010_00:00:00", "0001_00:00:00"),
        "ziso": ("0000_12:00:00", "01:00:00")}

#: case -> (init configuration, planar_hex (nx, ny, dc) or a mesh database file, init_step2 options,
#: forward options);
#: compass/ocean/<case>/<res>/default (internal_waves: ten-day) at v8.4.2
CASES = {
    "baroclinic_channel": (
        "baroclinic_channel", (16, 50, 10e3), {},
        {"config_dt": "'00:05:00'", "config_btr_dt": "'00:00:15'", "config_time_integrator": "'split_explicit'",
         "config_use_mom_del2": ".true.", "config_mom_del2": "10.0", "config_convective_visc": "1.0",
         "config_convective_diff": "1.0", "config_implicit_bottom_drag_coeff": "1.0e-2",
         "config_use_const_visc": ".true.", "config_vert_visc": "1.0e-4"}),
    "lock_exchange": (
        "lock_exchange", (4, 128, 0.5e3), {},
        {"config_dt": "'0000_00:02:00'", "config_btr_dt": "'0000_00:00:06'", "config_use_const_visc": ".true.",
         "config_implicit_bottom_drag_coeff": "0.0", "config_use_mom_del2": ".true.", "config_mom_del2": "10.0"}),
    "overflow": (
        "overflow", (4, 24, 10e3), {"config_overflow_use_distances": ".true."},
        {"config_dt": "'0000_00:03:00'", "config_btr_dt": "'0000_00:00:09'", "config_use_const_visc": ".true.",
         "config_implicit_bottom_drag_coeff": "1.0e-2", "config_use_mom_del2": ".true.",
         "config_mom_del2": "1.0e3"}),
    "internal_waves": (
        "internal_waves", (4, 50, 5e3), {},
        {"config_dt": "'00:05:00'", "config_btr_dt": "'00:00:15'", "config_time_integrator": "'split_explicit'",
         "config_use_mom_del2": ".true.", "config_mom_del2": "10.0", "config_convective_visc": "1.0",
         "config_convective_diff": "1.0", "config_implicit_bottom_drag_coeff": "1.0e-2",
         "config_use_const_visc": ".true.", "config_vert_visc": "1.0e-4"}),
    "sea_mount": (
        "sea_mount", (48, 48, 6.7e3), {"config_sea_mount_radius": "0.0"},
        {"config_dt": "'00:03:00'", "config_btr_dt": "'00:00:09'", "config_time_integrator": "'split_explicit'",
         "config_use_mom_del2": ".true.", "config_mom_del2": "50.0", "config_implicit_bottom_drag_coeff": "1.0e-2",
         "config_eos_type": "'jm'", "config_pressure_gradient_type": "'Jacobian_from_TS'"}),
    # C6b: compass soma/32km/default and ziso/20km/default at v8.4.2 (soma_run.xml, ziso_run.xml), on the
    # compass mesh database's base meshes (MESH_DATABASE); ziso_run's config_n_btr_subcycles = 28 is not a
    # v8.4.2 option (ocean_model ignores it) and is left out
    "soma": (
        "soma", "SOMA_32km_grid.161202.nc",
        {"config_use_bulk_wind_stress": ".true.", "config_vertical_grid": "'100layerACMEv1'",
         "config_eos_linear_alpha": "0.25", "config_soma_density_difference": "5.0",
         "config_soma_surface_temperature": "15.0", "config_soma_surface_salinity": "34.0",
         "config_realistic_coriolis_parameter": ".true."},
        {"config_dt": "'00:10:00'", "config_btr_dt": "'0000_00:00:25'", "config_mom_del4": "2.0e11",
         "config_use_mom_del4": ".true.", "config_mom_del4_div_factor": "10.0", "config_convective_visc": "1.0",
         "config_convective_diff": "1.0", "config_use_rich_visc": ".true.", "config_use_rich_diff": ".true.",
         "config_use_cvmix": ".true.", "config_use_cvmix_background": ".true.",
         "config_use_cvmix_convection": ".true.", "config_cvmix_background_diffusion": "5.0e-6",
         "config_cvmix_convective_basedOnBVF": ".true.", "config_use_cvmix_shear": ".true.",
         "config_cvmix_shear_mixing_scheme": "'KPP'", "config_use_cvmix_kpp": ".true.",
         "config_use_bulk_wind_stress": ".true.", "config_density0": "1014.65", "config_eos_type": "'jm'",
         "config_eos_linear_alpha": "0.255", "config_eos_linear_beta": "0.764", "config_eos_linear_Tref": "19.0",
         "config_eos_linear_Sref": "35.0", "config_eos_linear_densityref": "1025.022",
         "config_implicit_bottom_drag_coeff": "1.0e-3", "config_use_activeTracers_surface_bulk_forcing": ".false.",
         "config_use_activeTracers_surface_restoring": ".false.",
         "config_use_activeTracers_interior_restoring": ".false."}),
    "ziso": (
        "ziso", "doubly_periodic_20km_1000x2000km_planar.151117.nc",
        {"config_ziso_add_easterly_wind_stress_ASF": ".true.", "config_ziso_use_slopping_bathymetry": ".true.",
         "config_use_activeTracers_surface_bulk_forcing": ".true.",
         "config_use_activeTracers_surface_restoring": ".true.",
         "config_use_activeTracers_interior_restoring": ".true.", "config_use_bulk_wind_stress": ".true.",
         "config_vertical_grid": "'100layerACMEv1'"},
        {"config_dt": "'00:00:30'", "config_mom_del4": "5.0e10", "config_use_mom_del4": ".true.",
         "config_mom_del4_div_factor": "10.0", "config_convective_visc": "1.0", "config_convective_diff": "1.0",
         "config_use_cvmix": ".true.", "config_use_cvmix_background": ".true.",
         "config_use_cvmix_convection": ".true.", "config_cvmix_background_diffusion": "5.0e-6",
         "config_cvmix_convective_basedOnBVF": ".true.", "config_use_cvmix_shear": ".true.",
         "config_cvmix_shear_mixing_scheme": "'KPP'", "config_use_cvmix_kpp": ".true.",
         "config_use_bulk_wind_stress": ".true.", "config_eos_linear_alpha": "0.255",
         "config_eos_linear_Tref": "19.0", "config_eos_linear_Sref": "34.0",
         "config_eos_linear_densityref": "1025.0", "config_implicit_bottom_drag_coeff": "3.0e-3",
         "config_use_activeTracers_surface_bulk_forcing": ".false.",
         "config_use_activeTracers_surface_restoring": ".true.",
         "config_use_activeTracers_interior_restoring": ".true."}),
}

#: the cases whose output records the fixture keeps as word digests (words.json), not as output.nc and long.nc
DIGESTED = ("soma", "ziso")

#: the init mode's forcing_data_init members (compass init_step2), written to forcing.nc and read back by
#: the forward mode's forcing_data stream (FORCING_MEMBERS, compass's forcing_data.xml template)
FORCING_INIT = {
    "soma": ('<var name="windStressZonal"/>', '<var name="windStressMeridional"/>'),
    "ziso": ('<var_array name="activeTracersPistonVelocity"/>',
             '<var_array name="activeTracersSurfaceRestoringValue"/>',
             '<var_array name="activeTracersInteriorRestoringRate"/>',
             '<var_array name="activeTracersInteriorRestoringValue"/>',
             '<var name="windStressZonal"/>', '<var name="windStressMeridional"/>'),
}
FORCING_MEMBERS = ('<var_struct name="tracersSurfaceRestoringFields"/>',
                   '<var_struct name="tracersInteriorRestoringFields"/>',
                   '<var_struct name="tracersExponentialDecayFields"/>', '<var_struct name="tracersIdealAgeFields"/>',
                   '<var_struct name="tracersTTDFields"/>', '<var name="windStressZonal"/>',
                   '<var name="windStressMeridional"/>', '<var name="landIceSurfaceTemperature"/>',
                   '<var name="atmosphericPressure"/>', '<var name="latentHeatFlux"/>',
                   '<var name="sensibleHeatFlux"/>', '<var name="shortWaveHeatFlux"/>',
                   '<var name="evaporationFlux"/>', '<var name="rainFlux"/>')


def planar_mesh(path: Path, nx: int, ny: int, dc: float) -> None:
    from mpas_tools.io import write_netcdf
    from mpas_tools.mesh.conversion import convert
    from mpas_tools.planar_hex import make_planar_hex_mesh
    ds = make_planar_hex_mesh(nx=nx, ny=ny, dc=dc, nonperiodic_x=False, nonperiodic_y=False)
    write_netcdf(convert(ds), str(path))


#: the compass mesh database files (web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-ocean/mesh_database)
DATABASE_SHA256 = {
    "SOMA_32km_grid.161202.nc": "942b292260f8bee05a37dec616b4c5a7c78535674995339dace17b8cf0bef734",
    "doubly_periodic_20km_1000x2000km_planar.151117.nc":
        "8575f672aca9252c8fdc2f7e6fe4c0fa8e80f53dbadbd105a1b5b0e5b7364aae",
}


def database_mesh(path: Path, name: str) -> None:
    """A compass mesh database file (in ``MESH_DATABASE``, its bytes pinned by
    :data:`DATABASE_SHA256`), converted as compass's ``MpasMeshConverter.x
    base_mesh.nc mesh.nc`` does."""
    import xarray as xr
    from mpas_tools.io import write_netcdf
    from mpas_tools.mesh.conversion import convert
    database = os.environ.get("MESH_DATABASE")
    if not database:
        raise SystemExit(f"MESH_DATABASE: the folder holding {name}")
    digest = hashlib.sha256((Path(database) / name).read_bytes()).hexdigest()
    if digest != DATABASE_SHA256[name]:
        raise SystemExit(f"{name}: sha256 {digest}, not the pinned {DATABASE_SHA256[name]}")
    with xr.open_dataset(Path(database) / name) as ds:
        write_netcdf(convert(ds.load()), str(path))


def _netcdf3(src: Path, dst: Path) -> None:
    """The culler's netCDF-4 file rewritten as mpas_tools writes meshes (PnetCDF reads no HDF5)."""
    import xarray as xr
    from mpas_tools.io import write_netcdf
    with xr.open_dataset(src) as ds:
        write_netcdf(ds.load(), str(dst))


def _seconds(text: str) -> int:
    """An MPAS interval ``[DDDD_]hh:mm:ss`` in seconds."""
    text = text.strip("'")
    days, _, clock = text.rpartition("_")
    h, m, sec = (float(x) for x in clock.split(":"))
    return int(days or 0) * 86400 + int(round(h * 3600 + m * 60 + sec))


def _clock(seconds: int) -> str:
    days, rest = divmod(seconds, 86400)
    return f"{days:04d}_{rest // 3600:02d}:{rest % 3600 // 60:02d}:{rest % 60:02d}"


def _streams(every: str, duration: str, forcing: bool = False) -> str:
    stream = ('<stream name="forcing_data" type="input" filename_template="forcing.nc" '
              'input_interval="initial_only" >\n' + "".join(f"\t{m}\n" for m in FORCING_MEMBERS) + '</stream>\n')
    return ('<streams>\n'
            '<immutable_stream name="mesh" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="input" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
            '<immutable_stream name="restart" type="input;output" filename_template="restart.$Y-$M-$D_$h.$m.$s.nc" '
            'filename_interval="output_interval" reference_time="0001-01-01_00:00:00" clobber_mode="truncate" '
            f'input_interval="initial_only" output_interval="{duration}" />\n'
            '<stream name="output" type="output" filename_template="output.nc" filename_interval="none" '
            f'reference_time="0001-01-01_00:00:00" clobber_mode="truncate" output_interval="{every}" >\n'
            + "".join(f"\t{m}\n" for m in OUTPUT_MEMBERS) + '</stream>\n'
            + (stream if forcing else "") + '</streams>\n')


def _forcing_init(streams: str, members) -> str:
    """The init streams with the forcing_data_init stream writing ``members`` to forcing.nc."""
    import re
    block = ('<stream name="forcing_data_init"\n        type="output"\n        filename_template="forcing.nc"\n'
             '        clobber_mode="truncate"\n        output_interval="0000-00-00_00:00:01" >\n\n'
             + "".join(f"\t{m}\n" for m in members) + '</stream>')
    new, n = re.subn(r'<stream name="forcing_data_init".*?</stream>', block, streams, flags=re.S)
    if n != 1:
        raise SystemExit(f"forcing_data_init: {n} matches")
    return new


def _init(build: Path, cwd: Path, configuration: str, levels: int, options: dict, mesh: str,
          forcing=None) -> None:
    native = build / mf.PRECISIONS[PRECISION]
    text = mf._set((native / "namelist.ocean.init").read_text(), "config_init_configuration", f"'{configuration}'")
    text = mf._set(text, "config_vert_levels", str(levels))
    text = mf._set(text, "config_write_cull_cell_mask", ".true." if levels != -1 else ".false.")
    for name, value in options.items():
        text = mf._set(text, name, value)
    (cwd / "namelist.ocean").write_text(text)
    streams = (native / "streams.ocean.init").read_text().replace('filename_template="mesh.nc"',
                                                                   f'filename_template="{mesh}"')
    if forcing:
        streams = _forcing_init(streams, forcing)
    (cwd / "streams.ocean").write_text(streams)
    mf._model(build, PRECISION, cwd)


def _keep_records(src: Path, dst: Path, records: tuple[int, ...]) -> None:
    """``src``'s records ``records`` (Time indices), re-stored as netCDF-4 with zlib: the same words."""
    import netCDF4
    with netCDF4.Dataset(src) as a, netCDF4.Dataset(dst, "w", format="NETCDF4") as b:
        b.setncatts({k: a.getncattr(k) for k in a.ncattrs()})
        for name, dim in a.dimensions.items():
            b.createDimension(name, None if dim.isunlimited() else len(dim))
        for name, var in a.variables.items():
            v = b.createVariable(name, var.dtype, var.dimensions, zlib=True, complevel=9, shuffle=True)
            v.setncatts({k: var.getncattr(k) for k in var.ncattrs()})
            var.set_auto_maskandscale(False)
            v.set_auto_maskandscale(False)
            if var.dimensions and var.dimensions[0] == "Time":
                for i, r in enumerate(records):
                    v[i, ...] = var[r, ...]
            else:
                v[...] = var[...]


def _words(src: Path, records: tuple[int, ...]) -> list[dict]:
    """``src``'s records ``records`` as word digests (mpas_ocean_cases.record_words): the database-mesh
    cases' gate, whose records (tens of MB each, the words of a model state do not compress) are not kept."""
    import netCDF4
    cases = _cases_module()
    out = []
    with netCDF4.Dataset(src) as ds:
        ds.set_auto_mask(False)
        for r in records:
            xtime = b"".join(ds.variables["xtime"][r]).decode().rstrip("\x00 ")
            fields = {name: np.asarray(var[r]) for name, var in ds.variables.items()
                      if var.dimensions[:1] == ("Time",) and var.dtype.kind in "fiu"}
            out.append({"xtime": xtime, "fields": cases.record_words(fields)})
    return out


def _write_words(out: Path, key: str, words: list[dict]) -> None:
    import json
    path = out / "words.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = words
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def _cases_module():
    """woof/verify/mpas_ocean_cases.py, loaded by path (it imports numpy alone): from this
    checkout, or from ``WOOF_CHECKOUT`` when the script runs from a copy."""
    import importlib.util
    root = Path(os.environ.get("WOOF_CHECKOUT", HERE.parents[1]))
    path = root / "woof" / "verify" / "mpas_ocean_cases.py"
    spec = importlib.util.spec_from_file_location("mpas_ocean_cases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _long(build: Path, case: str, run: Path, out: Path) -> None:
    import json
    import netCDF4
    duration, every = LONG[case]
    long = run / "long"
    long.mkdir()
    shutil.copy(run / "fwd" / "init.nc", long / "init.nc")
    if (run / "fwd" / "forcing.nc").exists():
        shutil.copy(run / "fwd" / "forcing.nc", long / "forcing.nc")
    text = mf._set((run / "fwd" / "namelist.ocean").read_text(), "config_run_duration", f"'{duration}'")
    (long / "namelist.ocean").write_text(mf._set(text, "config_write_output_on_startup", ".true."))
    (long / "streams.ocean").write_text(_streams(every, duration, case in FORCING_INIT))
    mf._model(build, PRECISION, long)
    cases = _cases_module()
    with netCDF4.Dataset(long / "output.nc") as ds:
        n = len(ds.dimensions["Time"])
        records = {k: ds.variables[k][:].data for k in cases.RECORD_KEYS}
    with netCDF4.Dataset(long / "init.nc") as ds:
        init = {k: ds.variables[k][:].data for k in cases.INIT_KEYS}
    if (long / "forcing.nc").exists():
        with netCDF4.Dataset(long / "forcing.nc") as ds:
            init |= {k: ds.variables[k][0].data for k in cases.FORCING_KEYS}
    times = _seconds(every) * np.arange(n, dtype=np.float64)
    metrics = cases.case_metrics(case, records, times, init)
    if case in DIGESTED:
        _write_words(out, "long", _words(long / "output.nc", (n - 1,)))
    else:
        _keep_records(long / "output.nc", out / "long.nc", (n - 1,))
    (out / "long.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    print(case, "long", metrics, flush=True)


def make(build: Path, work: Path, fixture: Path, cases=None) -> None:
    for case in cases or CASES:
        configuration, mesh, init_options, forward_options = CASES[case]
        run = work / case
        shutil.rmtree(run, ignore_errors=True)
        for step in ("init1", "init2", "fwd"):
            (run / step).mkdir(parents=True)
        if isinstance(mesh, str):
            database_mesh(run / "init1" / "base_mesh.nc", mesh)
        else:
            planar_mesh(run / "init1" / "base_mesh.nc", *mesh)
        # compass's init_step1 marks land with the case's own vertical grid on the database meshes
        _init(build, run / "init1", configuration, 100 if isinstance(mesh, str) else 1, init_options,
              "base_mesh.nc")
        subprocess.run(["MpasCellCuller.x", "ocean.nc", "culled_mesh.nc"], cwd=run / "init1", check=True,
                       stdout=subprocess.DEVNULL)
        _netcdf3(run / "init1" / "culled_mesh.nc", run / "init2" / "culled_mesh.nc")
        _init(build, run / "init2", configuration, -1, init_options, "culled_mesh.nc", FORCING_INIT.get(case))
        fwd = run / "fwd"
        shutil.copy(run / "init2" / "ocean.nc", fwd / "init.nc")
        if case in FORCING_INIT:
            shutil.copy(run / "init2" / "forcing.nc", fwd / "forcing.nc")
        native = build / mf.PRECISIONS[PRECISION]
        dt = _seconds(forward_options["config_dt"])
        duration = _clock(dt * N_STEPS)
        text = mf._set((native / "namelist.ocean.forward").read_text(), "config_run_duration", f"'{duration}'")
        # the records are every SHORT_STEPS steps from the first (none on startup)
        text = mf._set(text, "config_write_output_on_startup", ".false.")
        for name, value in forward_options.items():
            text = mf._set(text, name, value)
        (fwd / "namelist.ocean").write_text(text)
        (fwd / "streams.ocean").write_text(_streams(_clock(dt * SHORT_STEPS), duration, case in FORCING_INIT))
        mf._model(build, PRECISION, fwd)
        out = fixture / case
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        for name in ("init.nc", "namelist.ocean", "streams.ocean", "forcing.nc"):
            if not (fwd / name).exists():
                continue
            if isinstance(mesh, str) and name.endswith(".nc"):
                # the database meshes' init and forcing files (tens of MB as written), re-stored with zlib
                _keep_records(fwd / name, out / name, (0,))
            else:
                shutil.copy(fwd / name, out / name)
        if case in DIGESTED:
            _write_words(out, "output", _words(fwd / "output.nc", (0, N_STEPS // SHORT_STEPS - 1)))
        else:
            _keep_records(fwd / "output.nc", out / "output.nc", (0, N_STEPS // SHORT_STEPS - 1))
        if case in LONG:
            _long(build, case, run, out)
        print(case, sorted(p.name for p in out.iterdir()), flush=True)
    lines = []
    for path in sorted(fixture.glob("*/*")):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(fixture)}")
    (fixture / "inputs.sha256").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    make(*(Path(a).resolve() for a in sys.argv[1:4]), cases=sys.argv[4:] or None)
