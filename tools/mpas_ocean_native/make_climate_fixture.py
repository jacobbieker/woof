"""The native MPAS-Ocean v8.4.2 fixture of the climate analysis members (tests/data/oracles/mpas_ocean_native_climate).

As ``make_am_fixture.py`` (the same native builds, one output file per member), on a mesh those members need: a
column past 2000 m with uneven layers, cells of different depths, a flow and stratification at the start, and
latitudes. ``basin``: the stream fixture's variable-resolution planar mesh; MPAS's init mode writes the baroclinic
channel on its 42-layer WOCE grid scaled to 4000 m; :func:`basin_init` then gives the cells depths of 12 to 42
levels, a sheared normal velocity on the wet edges, a salinity gradient, and latitudes and longitudes (the mesh
stays planar: ``on_a_sphere = NO``). MPAS's forward mode runs on that file.

Groups and cases (``GROUPS``):

- ``high_frequency``: ``highFrequencyOutput``, every field of its var_struct.
  - ``basin``: standard GM on (600 m2/s), computed and written on startup and every step;
  - ``varres``: the stream fixture's 1000 m mesh (no level reaches 2000 m), computed on startup and every
    10 minutes, not written on startup;
  - ``channel_rk4``: RK4 with 10 s steps (the barotropic and baroclinic fields stay 0).

Run as ``make_am_fixture.py``:

    pixi run --manifest-path tools/mpas_ocean_native/pixi.toml -e mesh \\
        python tools/mpas_ocean_native/make_climate_fixture.py <build dir> <work dir> \\
        tests/data/oracles/mpas_ocean_native tests/data/oracles/mpas_ocean_native_climate [init] [group ...]

Without names everything is made; ``init`` remakes the basin's input files.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_am_fixture as am  # noqa: E402
import make_fixture as mf  # noqa: E402

BASIN_LEVELS = 42
BASIN_DEPTH = 4000.0


def basin_init(path: Path) -> None:
    """MPAS's channel init file as the basin (see the module's text), in place."""
    import netCDF4
    with netCDF4.Dataset(path, "r+") as ds:
        ds.set_auto_mask(False)
        x, y = ds["xCell"][:].astype("f8"), ds["yCell"][:].astype("f8")
        s, t = (x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)
        nl = len(ds.dimensions["nVertLevels"])
        levels = np.clip(np.rint(12 + (nl - 12) * np.sin(np.pi * np.clip(0.15 + 0.8 * t, 0, 1)) * (0.55 + 0.45 * s)),
                         12, nl).astype("i4")
        ref = ds["refBottomDepth"][:]
        ds["maxLevelCell"][:] = levels
        ds["bottomDepth"][:] = ref[levels - 1]
        ds["latCell"][:] = -1.1 + 2.1 * t
        ds["lonCell"][:] = 0.5 + 1.5 * s
        z = np.arange(nl) / nl
        salinity = ds["salinity"][0]
        ds["salinity"][0] = salinity + 0.8 * z[None, :] + 0.3 * s[:, None]
        cells = ds["cellsOnEdge"][:] - 1
        wet = np.where((cells >= 0).all(axis=1), levels[np.maximum(cells, 0)].min(axis=1), 0)
        angle, ye = ds["angleEdge"][:].astype("f8"), ds["yEdge"][:].astype("f8")
        shear = np.exp(-3.0 * z)[None, :]
        u = 0.3 * np.cos(angle - 0.4 - ye[:] / np.ptp(ye))[:, None] * shear
        ds["normalVelocity"][0] = np.where(np.arange(nl)[None, :] < wet[:, None], u, 0.0)


def make_init(build: Path, work: Path, stream_fixture: Path, fixture: Path) -> None:
    for precision in mf.PRECISIONS:
        run = work / "init" / precision
        shutil.rmtree(run, ignore_errors=True)
        run.mkdir(parents=True)
        native = build / mf.PRECISIONS[precision]
        # the init mode reads the mesh fields of the stream fixture's init file
        shutil.copy(stream_fixture / "varres" / precision / "init.nc", run / "mesh.nc")
        text = (native / "namelist.ocean.init").read_text()
        for name, value in (("config_init_configuration", "'baroclinic_channel'"),
                            ("config_vertical_grid", "'42layerWOCE'"),
                            ("config_baroclinic_channel_vert_levels", str(BASIN_LEVELS)),
                            ("config_baroclinic_channel_bottom_depth", str(BASIN_DEPTH)),
                            ("config_baroclinic_channel_bottom_temperature", "2.0")):
            text = mf._set(text, name, value)
        (run / "namelist.ocean").write_text(text)
        shutil.copy(native / "streams.ocean.init", run / "streams.ocean")
        mf._model(build, precision, run)
        basin_init(run / "ocean.nc")
        out = fixture / "init" / "basin" / precision
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(run / "ocean.nc", out / "init.nc")    # CDF-5: the native build reads no netCDF-4
        print("init", precision, sorted(p.name for p in out.iterdir()))


_HF_STREAM = ("highFrequencyOutput", "highFrequencyOutput.nc",
              ('<var_struct name="highFrequencyOutputAM"/>', '<var name="xtime"/>'))
_RK4 = {"config_time_integrator": "'RK4'", "config_dt": "'00:00:10'"}

#: group -> case -> (mesh, namelist settings, AM streams, {step, duration})
GROUPS = {
    "high_frequency": {
        "basin": ("basin", {**am._member("highFrequencyOutput"), "config_use_standardGM": ".true.",
                             "config_standardGM_tracer_kappa": "600.0"},
                  (_HF_STREAM,), {}),
        "varres": ("varres", am._member("highFrequencyOutput", "00:10:00", write_on_startup=False),
                   (_HF_STREAM,), {}),
        "channel_rk4": ("channel", {**am._member("highFrequencyOutput"), **_RK4}, (_HF_STREAM,),
                        {"step": "00:00:10", "duration": "00:00:20"}),
    },
}


def init_file(mesh: str, precision: str, stream_fixture: Path, fixture: Path) -> Path:
    root = fixture / "init" if mesh == "basin" else stream_fixture
    return root / mesh / precision / "init.nc"


def make(build: Path, work: Path, stream_fixture: Path, fixture: Path, names=None) -> None:
    if not names or "init" in names:
        make_init(build, work, stream_fixture, fixture)
    for group in [g for g in GROUPS if not names or g in names]:
        for case, (mesh, settings, streams, times) in GROUPS[group].items():
            duration = times.get("duration", am.RUN_DURATION)
            for precision in mf.PRECISIONS:
                run = work / group / case / precision
                shutil.rmtree(run, ignore_errors=True)
                run.mkdir(parents=True)
                shutil.copy(init_file(mesh, precision, stream_fixture, fixture), run / "init.nc")
                text = mf._set((build / mf.PRECISIONS[precision] / "namelist.ocean.forward").read_text(),
                               "config_run_duration", f"'{duration}'")
                for name, value in settings.items():
                    text = mf._set(text, name, value)
                (run / "namelist.ocean").write_text(text)
                (run / "streams.ocean").write_text(am._streams(streams, duration).replace(
                    f'output_interval="{am.STEP}"', f'output_interval="{times.get("step", am.STEP)}"'))
                mf._model(build, precision, run)
                out = fixture / group / case / precision
                shutil.rmtree(out, ignore_errors=True)
                out.mkdir(parents=True)
                for name in ("namelist.ocean", "streams.ocean"):
                    shutil.copy(run / name, out / name)
                for _, filename, _ in streams:
                    mf._restore(run / filename, out / filename)
                print(group, case, precision, sorted(p.name for p in out.iterdir()))
    files = sorted(p for p in fixture.glob("*/*/*/*") if p.is_file())
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(fixture)}" for p in files]
    (fixture / "inputs.sha256").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)
    make(*(Path(a).resolve() for a in sys.argv[1:5]), names=sys.argv[5:] or None)
