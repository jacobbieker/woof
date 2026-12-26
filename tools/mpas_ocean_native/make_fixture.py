"""The native MPAS-Ocean v8.4.2 stream fixture (tests/data/oracles/mpas_ocean_native).

For each case and precision: a planar mesh (``mesh.nc``), MPAS's own init
mode on it (``ocean_model`` with ``config_init_configuration =
'baroclinic_channel'``, writing ``ocean.nc`` through its stream layer), then
its forward mode on that file (``init.nc``) for three 5-minute steps, the
output stream written on startup and every step (``output.nc``). The fixture
keeps the init file byte for byte as MPAS wrote it, the forward namelist and
streams, and the output re-stored losslessly (netCDF-4, zlib: every word as
written).

Cases:

- ``channel``: ``planar_hex`` 6 x 12 at 10 km, periodic in x, culled and
  converted (72 cells, all hexagons);
- ``varres``: a JIGSAW planar mesh of an 80 x 140 km box, 8 km cells in the
  middle band to 16 km at the walls, not periodic (82 cells with five, six
  and seven sides).

Run on pb inside the ``mesh`` environment, with the native builds made by
``build.sh``:

    pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e mesh \\
        python tools/mpas_ocean_native/make_fixture.py <build dir> <work dir> \\
        tests/data/oracles/mpas_ocean_native
"""
from __future__ import annotations

import collections
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRECISIONS = {"r8": "double", "r4": "single"}
CASES = ("channel", "varres")
#: the forward run: three steps, the output on startup and every step
RUN_DURATION = "00:15:00"
OUTPUT_INTERVAL = "00:05:00"
VERT_LEVELS = 10


def channel_mesh(path: Path) -> None:
    from mpas_tools.io import write_netcdf
    from mpas_tools.mesh.conversion import convert, cull
    from mpas_tools.planar_hex import make_planar_hex_mesh
    ds = make_planar_hex_mesh(nx=6, ny=12, dc=10e3, nonperiodic_x=False, nonperiodic_y=True)
    write_netcdf(convert(cull(ds)), str(path))


def varres_mesh(path: Path) -> None:
    import xarray as xr
    from jigsawpy import jigsaw_msh_t
    from mpas_tools.io import write_netcdf
    from mpas_tools.mesh.conversion import convert, cull
    from mpas_tools.mesh.creation.build_mesh import build_planar_mesh
    lx, ly = 80e3, 140e3
    x, y = np.linspace(0, lx, 41), np.linspace(0, ly, 71)
    _, yy = np.meshgrid(x, y)
    # metres: a planar JIGSAW size function is absolute, in x's and y's units
    width = 1e3 * 16.0 - 1e3 * 8.0 * np.exp(-((yy - ly / 2) / 30e3) ** 2)
    points = np.array([((0, 0), 0), ((lx, 0), 0), ((lx, ly), 0), ((0, ly), 0)], dtype=jigsaw_msh_t.VERT2_t)
    edges = np.array([((0, 1), 0), ((1, 2), 0), ((2, 3), 0), ((3, 0), 0)], dtype=jigsaw_msh_t.EDGE2_t)
    work = path.parent
    build_planar_mesh(width, x, y, points, edges, out_filename=str(work / "base_mesh.nc"))
    with xr.open_dataset(work / "base_mesh.nc") as base:
        write_netcdf(convert(cull(base.load())), str(path))


def _set(text: str, name: str, value: str) -> str:
    new, n = re.subn(rf"^(\s*{name}\s*=).*$", rf"\g<1> {value}", text, flags=re.M)
    if n != 1:
        raise SystemExit(f"{name}: {n} matches")
    return new


def _model(build: Path, precision: str, cwd: Path) -> None:
    # WOOF_MPAS_OCEAN_NATIVE_ENV: a folder whose pixi.toml has this one's environments installed
    manifest = Path(os.environ.get("WOOF_MPAS_OCEAN_NATIVE_ENV", HERE)) / "pixi.toml"
    cmd = ["pixi", "run", "--manifest-path", str(manifest), "-e", "build", "mpirun", "-n", "1",
           str(build / PRECISIONS[precision] / "ocean_model")]
    with open(cwd / "run.out", "w") as log:
        subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)
    if "Logging complete" not in (cwd / "log.ocean.0000.out").read_text():
        raise SystemExit(f"{cwd}: ocean_model did not finish")


def _forward_streams() -> str:
    return (
        '<streams>\n'
        '<immutable_stream name="mesh" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
        '<immutable_stream name="input" type="input" filename_template="init.nc" input_interval="initial_only" />\n'
        '<immutable_stream name="restart" type="input;output" filename_template="restart.$Y-$M-$D_$h.$m.$s.nc" '
        'filename_interval="output_interval" reference_time="0001-01-01_00:00:00" clobber_mode="truncate" '
        f'input_interval="initial_only" output_interval="{RUN_DURATION}" />\n'
        '<stream name="output" type="output" filename_template="output.nc" filename_interval="none" '
        f'reference_time="0001-01-01_00:00:00" clobber_mode="truncate" output_interval="{OUTPUT_INTERVAL}" >\n'
        '\t<var_struct name="mesh"/>\n\t<var_struct name="state"/>\n\t<var_struct name="diagnostics"/>\n'
        '\t<var_struct name="tracers"/>\n'
        '</stream>\n'
        '</streams>\n')


def _restore(src: Path, dst: Path) -> None:
    """``src`` re-stored as netCDF-4 with zlib: the same words."""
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
            v[...] = var[...]


def make(build: Path, work: Path, fixture: Path) -> None:
    for case in CASES:
        for precision in PRECISIONS:
            run = work / case / precision
            shutil.rmtree(run, ignore_errors=True)
            (run / "fwd").mkdir(parents=True)
            (channel_mesh if case == "channel" else varres_mesh)(run / "mesh.nc")
            native = build / PRECISIONS[precision]
            init = (native / "namelist.ocean.init").read_text()
            init = _set(init, "config_init_configuration", "'baroclinic_channel'")
            init = _set(init, "config_baroclinic_channel_vert_levels", str(VERT_LEVELS))
            (run / "namelist.ocean").write_text(init)
            shutil.copy(native / "streams.ocean.init", run / "streams.ocean")
            _model(build, precision, run)
            fwd = run / "fwd"
            shutil.copy(run / "ocean.nc", fwd / "init.nc")
            forward = _set((native / "namelist.ocean.forward").read_text(), "config_run_duration", f"'{RUN_DURATION}'")
            (fwd / "namelist.ocean").write_text(forward)
            (fwd / "streams.ocean").write_text(_forward_streams())
            _model(build, precision, fwd)
            out = fixture / case / precision
            out.mkdir(parents=True, exist_ok=True)
            for name in ("init.nc", "namelist.ocean", "streams.ocean"):
                shutil.copy(fwd / name, out / name)
            _restore(fwd / "output.nc", out / "output.nc")
            print(case, precision, collections.Counter(_sides(out / "init.nc")))
    lines = []
    for path in sorted(fixture.glob("*/*/*")):
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(fixture)}")
    (fixture / "inputs.sha256").write_text("\n".join(lines) + "\n")


def _sides(path: Path) -> list[int]:
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        return ds.variables["nEdgesOnCell"][:].tolist()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    make(*(Path(a).resolve() for a in sys.argv[1:]))
