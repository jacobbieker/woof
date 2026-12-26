"""Native MPAS-Ocean v8.4.2 ISOMIP+ Ocean0 (5 km) run, for the C6c gate (tests/test_mpas_ocean_isomip_ocean0.py).

The ISOMIP+ input geometry (Ocean1_input_geom_v1.01.nc; Cornford and
Asay-Davis 2016, GFZ Data Services, doi:10.5880/PIK.2016.002) is licensed
CC BY-SA 4.0. Nothing derived from it is committed or shipped: this script
writes its run into a work folder outside the repository (the test caches it
under ``~/.cache/woof/isomip_plus``), from a geometry file the caller names.

As v8.4.2's legacy compass ``ocean/isomip_plus/5km/Ocean0`` does
(``config_init1.xml``, ``config_init2.xml``, ``config_adjust_ssh.xml``,
``config_forward.xml`` with the configuration's and the resolution's
``template_*.xml``):

1. ``processInputGeometry.py input_geometry.nc input_geometry_processed.nc 5.0 100.0``
   (:func:`process_geometry`, the compass script as a function: the domain
   from x0 = 320 km with a one-cell buffer, the calving criterion, the
   Gaussian smoothing of bed and draft over the ocean; written as 64-bit
   offset netCDF-3, which the native build's PnetCDF reads, where compass
   writes netCDF-4: the same words);
2. ``init1``: the compass mesh database's doubly periodic 5 km plane
   (``doubly_periodic_5km_100x20km_planar.160926.nc``, converted), the init
   mode writing the cull mask, ``MpasCellCuller.x``;
3. ``init2``: the init mode on the culled mesh (``ocean.nc`` and the
   forcing_data_init stream's ``init_mode_forcing_data.nc``);
4. ``adjust``: ``iterate_init.py --iteration_count 10 --variable_to_modify
   landIcePressure``: ten one-hour forward runs with the land-ice pressure
   only, each followed by the land-ice pressure update (:func:`update_pressure`,
   compass's numpy arithmetic); ``adjust/0`` .. ``adjust/9`` keep each
   iteration's namelist, streams, init and output;
5. ``forward``: the compass forward options from the adjusted init and the
   forcing file, ``N_STEPS`` steps of 5 min with the output stream
   (``OUTPUT_MEMBERS``) every ``SHORT_STEPS`` steps.

RKIND 8. Run inside the ``mesh`` environment, with the native build of
``build.sh``:

    pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e mesh \\
        python tools/mpas_ocean_native/make_isomip_ocean0.py <build dir> <work dir> <geometry> <base mesh>

``<base mesh>`` is the compass database file (its bytes pinned below); both
inputs are downloaded by the test (``ISOMIP_URLS``). ``done.json`` marks a
complete run.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_cases_fixture as mcf  # noqa: E402
import make_fixture as mf  # noqa: E402

PRECISION = "r8"
N_STEPS = 100
SHORT_STEPS = 10
ITERATIONS = 10
GEOMETRY = "Ocean1_input_geom_v1.01.nc"
BASE_MESH = "doubly_periodic_5km_100x20km_planar.160926.nc"
SHA256 = {GEOMETRY: "765735a954e8b89e8845a2a11fc205e67514def3ab9f6319ab5be79a20e12be9",
          BASE_MESH: "30b97a7a68a17d5ac39f21d0726a661a8b6efe2dfcb87f5e5897fe2a89bb716b"}
_DATABASE = "https://web.lcrc.anl.gov/public/e3sm/mpas_standalonedata/mpas-ocean"
#: where the test fetches the two inputs (the E3SM standalone data server's copies)
ISOMIP_URLS = {GEOMETRY: f"{_DATABASE}/initial_condition_database/{GEOMETRY}",
               BASE_MESH: f"{_DATABASE}/mesh_database/{BASE_MESH}"}
#: processInputGeometry.py's arguments in config_init1.xml (5 km): the filter sigma and the minimum ice thickness
FILTER_SIGMA, MIN_ICE_THICKNESS = 5.0, 100.0

#: template_init.xml plus config_init1/2.xml's options
INIT = {
    "config_init_configuration": "'isomip_plus'", "config_vert_levels": "-1",
    "config_use_bulk_thickness_flux": ".true.", "config_land_ice_flux_mode": "'standalone'",
    "config_eos_type": "'linear'", "config_eos_linear_alpha": "0.03836", "config_eos_linear_beta": "0.8059",
    "config_eos_linear_Tref": "-1.0", "config_eos_linear_Sref": "34.2", "config_eos_linear_densityref": "1027.51",
    "config_iterative_init_variable": "'landIcePressure_from_top_density'", "config_use_rx1_constraint": ".true.",
    "config_rx1_max": "5.0", "config_isomip_plus_min_column_thickness": "10.0",
    "config_isomip_plus_topography_file": "'input_geometry_processed.nc'",
    "config_use_activeTracers_interior_restoring": ".true.",
    "config_use_activeTracers_surface_bulk_forcing": ".true.",
    "config_isomip_plus_init_bot_temp": "1.0", "config_isomip_plus_init_bot_sal": "34.7",
    "config_isomip_plus_restore_evap_rate": "200.0",
}
#: template_init.xml's output_init members (iterate_init.py reads ssh, modifySSHMask, landIcePressure)
INIT_MEMBERS = ("refZMid", "zMid", "normalVelocity", "layerThickness", "restingThickness", "boundaryLayerDepth",
                "refBottomDepth", "bottomDepth", "bottomDepthObserved", "oceanFracObserved", "maxLevelCell",
                "vertCoordMovementWeights", "edgeMask", "cullCell", "ssh", "rx1Cell", "rx1Edge", "rx1MaxCell",
                "rx1MaxEdge", "globalRx1Max", "landIceFraction", "landIceMask", "landIcePressure", "landIceDraft",
                "modifySSHMask", "rx1InitSmoothingMask", "verticalStretch")
#: template_init.xml's forcing_data_init members, read back by the forward mode's forcing_data stream
FORCING_MEMBERS = ('<var_struct name="tracersInteriorRestoringFields"/>', '<var name="evaporationFlux"/>',
                   '<var name="seaIceHeatFlux"/>', '<var name="seaIceSalinityFlux"/>',
                   '<var name="landIceSurfaceTemperature"/>', '<var name="seaIcePressure"/>',
                   '<var name="atmosphericPressure"/>')
#: isomip_plus/template_forward.xml, then isomip_plus/5km/template_forward.xml over it (compass's order)
FORWARD = {
    "config_dt": "'00:04:00'", "config_btr_dt": "'00:00:10'", "config_write_output_on_startup": ".false.",
    "config_time_integrator": "'split_explicit'", "config_use_mom_del2": ".true.",
    "config_use_tracer_del2": ".true.", "config_mom_del2": "6.0", "config_tracer_del2": "1.0",
    "config_use_cvmix": ".true.", "config_use_cvmix_background": ".true.",
    "config_cvmix_background_diffusion": "5.0e-5", "config_cvmix_background_viscosity": "1.0e-3",
    "config_use_cvmix_convection": ".true.", "config_cvmix_convective_diffusion": "0.1",
    "config_cvmix_convective_viscosity": "0.1", "config_use_cvmix_shear": ".true.",
    "config_use_bulk_thickness_flux": ".true.", "config_land_ice_flux_mode": "'standalone'",
    "config_land_ice_flux_attenuation_coefficient": "10.0", "config_land_ice_flux_boundaryLayerThickness": "10.0",
    "config_land_ice_flux_topDragCoeff": "2.5e-3", "config_land_ice_flux_rms_tidal_velocity": "1e-2",
    "config_land_ice_flux_jenkins_heat_transfer_coefficient": "0.0146",
    "config_land_ice_flux_jenkins_salt_transfer_coefficient": "0.00041785579",
    "config_implicit_bottom_drag_coeff": "2.5e-3", "config_eos_type": "'linear'",
    "config_eos_linear_alpha": "0.03836", "config_eos_linear_beta": "0.8059", "config_eos_linear_Tref": "-1.0",
    "config_eos_linear_Sref": "34.2", "config_eos_linear_densityref": "1027.51",
    "config_pressure_gradient_type": "'pressure_and_zmid'",
    "config_use_activeTracers_interior_restoring": ".true.",
    "config_use_activeTracers_surface_bulk_forcing": ".true.", "config_check_ssh_consistency": ".false.",
}
FORWARD.update({
    "config_dt": "'00:05:00'", "config_btr_dt": "'00:00:10'", "config_use_mom_del2": ".false.",
    "config_use_tracer_del2": ".false.", "config_use_mom_del4": ".true.", "config_use_tracer_del4": ".false.",
    "config_mom_del4": "1.9e09", "config_mom_del4_div_factor": "1.0", "config_tracer_del4": "0.0",
    "config_use_cvmix": ".true.", "config_use_cvmix_background": ".true.",
    "config_cvmix_background_diffusion": "1.0e-5", "config_cvmix_background_viscosity": "1.0e-4",
    "config_use_cvmix_convection": ".true.", "config_cvmix_convective_diffusion": "1.0",
    "config_cvmix_convective_viscosity": "1.0", "config_use_cvmix_shear": ".true.",
    "config_cvmix_shear_mixing_scheme": "'KPP'", "config_use_bulk_thickness_flux": ".true.",
    "config_land_ice_flux_mode": "'standalone'", "config_land_ice_flux_attenuation_coefficient": "10.0",
    "config_land_ice_flux_boundaryLayerThickness": "10.0", "config_land_ice_flux_topDragCoeff": "2.5e-3",
    "config_land_ice_flux_rms_tidal_velocity": "5e-2",
    "config_land_ice_flux_jenkins_heat_transfer_coefficient": "0.011",
    "config_land_ice_flux_jenkins_salt_transfer_coefficient": "0.00031",
    "config_implicit_bottom_drag_coeff": "1e-3", "config_eos_type": "'jm'",
    "config_pressure_gradient_type": "'Jacobian_from_TS'",
})
#: template_adjust_ssh.xml over the forward options (one hour, the land-ice pressure only)
ADJUST = {**FORWARD, "config_run_duration": "'0000_01:00:00'", "config_land_ice_flux_mode": "'pressure_only'",
          "config_use_activeTracers_interior_restoring": ".false.",
          "config_use_activeTracers_surface_bulk_forcing": ".false.", "config_use_bulk_thickness_flux": ".false."}
#: the gate's output stream (the C6 members and the land-ice fluxes)
OUTPUT_MEMBERS = mcf.OUTPUT_MEMBERS + ('<var name="landIcePressure"/>', '<var name="landIceFreshwaterFlux"/>',
                                       '<var name="landIceHeatFlux"/>', '<var name="heatFluxToLandIce"/>',
                                       '<var name="landIceFrictionVelocity"/>')
#: iterate_init.py's gravity
GRAVITY = 9.80616


def recipe() -> str:
    """The digest of this script and the scripts it imports: a cached run made by other code is stale."""
    h = hashlib.sha256()
    for name in ("make_isomip_ocean0.py", "make_cases_fixture.py", "make_fixture.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def check(path: Path, name: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise SystemExit(f"{path}: sha256 {digest}, not the pinned {SHA256[name]}")


def process_geometry(src: Path, dst: Path, filter_sigma: float, min_ice_thickness: float) -> None:
    """compass ``ocean/isomip_plus/processInputGeometry.py`` at v8.4.2, as a function (same arithmetic)."""
    from netCDF4 import Dataset
    from scipy.ndimage import gaussian_filter
    buffer, x0 = 1, 320e3
    with Dataset(src, "r") as inf:
        x = np.array(inf.variables["x"])[:]
        y = np.array(inf.variables["y"])[:]
        dx, dy = x[1] - x[0], y[1] - y[0]
        lo = np.nonzero(x >= x0)[0][0]
        nx, ny = len(x) - lo + 2 * buffer, len(y) + 2 * buffer
        out_x = x[lo] + dx * (-buffer + np.arange(nx))
        out_y = y[0] + dy * (-buffer + np.arange(ny))

        def read(name, default=0.0):
            field = default * np.ones((ny, nx), float)
            field[buffer:-buffer, buffer:-buffer] = np.array(inf.variables[name])[:, lo:]
            return field

        surf, draft, bed = read("upperSurface"), read("lowerSurface"), read("bedrockTopography")
        floating, grounded, open_ocean = read("floatingMask"), read("groundedMask", 1.0), read("openOceanMask")
        thickness = surf - draft
        mask = np.logical_and(floating > 0.1, thickness < min_ice_thickness)
        surf[mask] = 0.0
        draft[mask] = 0.0
        floating[mask] = 0.0
        open_ocean[mask] = 1.0 - grounded[mask]
        # smoothGeometry
        ocean = 1.0 - grounded
        smoothed = gaussian_filter(ocean, filter_sigma, mode="constant", cval=0.0)
        keep = smoothed > 0.01
        draft = gaussian_filter(draft * ocean, filter_sigma, mode="constant", cval=0.0)
        draft[keep] /= smoothed[keep]
        bed = gaussian_filter(bed * ocean, filter_sigma, mode="constant", cval=0.0)
        bed[keep] /= smoothed[keep]
        draft_mask = gaussian_filter(floating, filter_sigma, mode="constant", cval=0.0)
        draft_mask[keep] /= smoothed[keep]
        with Dataset(dst, "w", format="NETCDF3_64BIT_OFFSET") as out:
            out.createDimension("x", nx)
            out.createDimension("y", ny)
            for name, values in (("x", out_x), ("y", out_y)):
                v = out.createVariable(name, "f8", (name,))
                v[:] = values
                v.setncatts({k: inf.variables[name].getncattr(k) for k in inf.variables[name].ncattrs()})
            for name, source, field in (("Z_ice_surface", "upperSurface", surf), ("Z_ice_draft", "lowerSurface", draft),
                                        ("Z_bed", "bedrockTopography", bed),
                                        ("floatingIceFraction", "floatingMask", floating),
                                        ("landFraction", "groundedMask", grounded),
                                        ("openOceanFraction", "openOceanMask", open_ocean),
                                        ("smoothedDraftMask", "openOceanMask", draft_mask)):
                v = out.createVariable(name, "f8", ("y", "x"))
                v[:, :] = field
                v.setncatts({k: inf.variables[source].getncattr(k) for k in inf.variables[source].ncattrs()})


def update_pressure(init: Path, output: Path) -> float:
    """iterate_init.py's landIcePressure branch on ``init`` in place, from the
    run's last record in ``output``; returns the largest |deltaSSH| under land ice."""
    from netCDF4 import Dataset
    with Dataset(init, "r+") as f:
        init_ssh = f.variables["ssh"][0, :]
        mask_ssh = f.variables["modifySSHMask"][0, :]
        pressure = f.variables["landIcePressure"][0, :]
        max_level = f.variables["maxLevelCell"][:]
        with Dataset(output, "r") as o:
            n = len(o.dimensions["Time"])
            final_ssh = o.variables["ssh"][n - 1, :]
            top_density = o.variables["density"][n - 1, :, 0]
        mask = np.logical_and(max_level > 0, mask_ssh == 1)
        delta = mask * (final_ssh - init_ssh)
        pressure = np.maximum(0.0, pressure + top_density * GRAVITY * delta)
        f.variables["landIcePressure"][0, :] = pressure
    under = np.nonzero(pressure)[0]
    return float(np.max(np.abs(np.asarray(delta)[under]))) if under.size else 0.0


def _init(build: Path, cwd: Path, mesh: str, cull: bool) -> None:
    import re
    native = build / mf.PRECISIONS[PRECISION]
    text = (native / "namelist.ocean.init").read_text()
    for name, value in {**INIT, "config_write_cull_cell_mask": ".true." if cull else ".false."}.items():
        text = mf._set(text, name, value)
    (cwd / "namelist.ocean").write_text(text)
    streams = (native / "streams.ocean.init").read_text().replace('filename_template="mesh.nc"',
                                                                   f'filename_template="{mesh}"')
    block = re.search(r'<stream name="output_init".*?</stream>', streams, flags=re.S).group(0)
    present = set(re.findall(r'<var name="([^"]+)"/>', block))
    extra = "".join(f'\t<var name="{m}"/>\n' for m in INIT_MEMBERS if m not in present)
    streams, n = re.subn(r'(<stream name="output_init".*?)(</stream>)', lambda m: m.group(1) + extra + m.group(2),
                         streams, count=1, flags=re.S)
    if n != 1:
        raise SystemExit("output_init: not found")
    streams = mcf._forcing_init(streams, FORCING_MEMBERS).replace('filename_template="forcing.nc"',
                                                                 'filename_template="init_mode_forcing_data.nc"')
    (cwd / "streams.ocean").write_text(streams)
    mf._model(build, PRECISION, cwd)


def _streams(every: str, duration: str, forcing: bool) -> str:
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


def _forward(build: Path, cwd: Path, options: dict, every: str, duration: str, forcing: bool) -> None:
    native = build / mf.PRECISIONS[PRECISION]
    text = (native / "namelist.ocean.forward").read_text()
    for name, value in {**options, "config_run_duration": f"'{duration}'"}.items():
        text = mf._set(text, name, value)
    (cwd / "namelist.ocean").write_text(text)
    (cwd / "streams.ocean").write_text(_streams(every, duration, forcing))
    mf._model(build, PRECISION, cwd)


def make(build: Path, work: Path, geometry: Path, base_mesh: Path) -> None:
    check(geometry, GEOMETRY)
    check(base_mesh, BASE_MESH)
    shutil.rmtree(work, ignore_errors=True)
    init1, init2, adjust, forward = (work / s for s in ("init1", "init2", "adjust", "forward"))
    for d in (init1, init2, adjust, forward):
        d.mkdir(parents=True)
    process_geometry(geometry, work / "input_geometry_processed.nc", FILTER_SIGMA, MIN_ICE_THICKNESS)
    for d in (init1, init2):
        shutil.copy(work / "input_geometry_processed.nc", d / "input_geometry_processed.nc")
    import xarray as xr
    from mpas_tools.io import write_netcdf
    from mpas_tools.mesh.conversion import convert
    with xr.open_dataset(base_mesh) as ds:
        write_netcdf(convert(ds.load()), str(init1 / "base_mesh.nc"))
    _init(build, init1, "base_mesh.nc", cull=True)
    subprocess.run(["MpasCellCuller.x", "ocean.nc", "culled_mesh.nc"], cwd=init1, check=True,
                   stdout=subprocess.DEVNULL)
    mcf._netcdf3(init1 / "culled_mesh.nc", init2 / "culled_mesh.nc")
    _init(build, init2, "culled_mesh.nc", cull=False)
    shutil.copy(init2 / "ocean.nc", work / "init0.nc")
    deltas = []
    for i in range(ITERATIONS):
        run = adjust / str(i)
        run.mkdir()
        shutil.copy(work / f"init{i}.nc", run / "init.nc")
        _forward(build, run, ADJUST, "01:00:00", "0000_01:00:00", False)
        shutil.copy(work / f"init{i}.nc", work / f"init{i + 1}.nc")
        deltas.append(update_pressure(work / f"init{i + 1}.nc", run / "output.nc"))
        print("adjust", i, deltas[-1], flush=True)
    shutil.copy(work / f"init{ITERATIONS}.nc", forward / "init.nc")
    shutil.copy(init2 / "init_mode_forcing_data.nc", forward / "forcing.nc")
    dt = mcf._seconds(FORWARD["config_dt"])
    _forward(build, forward, FORWARD, mcf._clock(dt * SHORT_STEPS), mcf._clock(dt * N_STEPS), True)
    (work / "done.json").write_text(json.dumps({
        "geometry_sha256": SHA256[GEOMETRY], "base_mesh_sha256": SHA256[BASE_MESH], "max_delta_ssh": deltas,
        "n_steps": N_STEPS, "short_steps": SHORT_STEPS, "iterations": ITERATIONS, "recipe": recipe(),
        "ocean_model_sha256": hashlib.sha256((build / mf.PRECISIONS[PRECISION] / "ocean_model").read_bytes())
        .hexdigest()}, indent=1) + "\n")
    print("done", work, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    make(*(Path(a).resolve() for a in sys.argv[1:5]))
