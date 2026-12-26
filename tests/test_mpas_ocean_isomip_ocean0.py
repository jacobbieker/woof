"""ISOMIP+ Ocean0 (plan item C6c), word for word against native MPAS-Ocean v8.4.2.

ISOMIP+ (Asay-Davis et al. 2016, GMD 9, 2471) Ocean0: a 5 km ice-shelf cavity
in a 480 x 80 km channel, the ocean under a steady ice shelf (Cornford and
Asay-Davis 2016's ``Ocean1_input_geom_v1.01.nc``, GFZ Data Services,
doi:10.5880/PIK.2016.002), warm deep water restored at the open end, the
Jenkins three-equation melt, KPP and the Jackett-McDougall EOS.

The geometry is CC BY-SA 4.0: NOTHING derived from it is committed. The test
downloads it (and compass's 5 km base mesh) into a cache outside the
repository (``WOOF_ISOMIP_PLUS_CACHE``, default ``~/.cache/woof/isomip_plus``),
and runs v8.4.2's own compass pipeline there with the native build
(``tools/mpas_ocean_native/make_isomip_ocean0.py``: the geometry processed,
two init steps with the cull, ten land-ice-pressure adjustment iterations,
the forward run). Without a cached run, it needs ``WOOF_MPAS_OCEAN_NATIVE``
(the build folder of ``tools/mpas_ocean_native/build.sh``, holding
``double/ocean_model``), ``MpasCellCuller.x`` and pixi (the folder whose
``pixi.toml`` has the ``mesh`` and ``build`` environments installed:
``WOOF_MPAS_OCEAN_NATIVE_ENV``, default ``tools/mpas_ocean_native``); else it
skips. A cached run (``done.json``) copied to another host is used as is.

Gates:

- the isomip_plus init mode (``init_v842``, C6c part 1) on the real geometry
  and the culled mesh, every cell field of v8.4.2's init file and forcing
  file word for word (C6c part 1 holds it on synthetic geometry only);
- each of the ten one-hour ``pressure_only`` adjustment runs from v8.4.2's own
  iterate, the output word for word (the first on every backend, all ten on
  CUDA or with ``WOOF_OCEAN_C6_FULL=1``);
- the forward run from the adjusted state: the 10th step on every backend, the
  100th on CUDA (or ``WOOF_OCEAN_C6_FULL=1``), every field word for word;
- physics (gated on v8.4.2's own values, which the port then equals word for
  word): the adjustment converges (v8.4.2's largest sea-surface change under
  the ice falls by four orders over the ten iterations), and the shelf melts:
  after 100 steps (8 h 20 min) v8.4.2's mean melt rate under the ice is
  7.44 m/yr of fresh water (ISOMIP+ tunes Ocean0's to about 30 m/yr in
  steady state, months later), the port's the same word for word.

RKIND 8 in exact mode; the forward mode's ``mpas_initialize_deriv_two``
calls glibc's binary64 ``sin`` and ``cos``: ``WOOF_GLIBC239_LIBM64=1``, else
skipped.

THE BREAKAGES THESE PREVENT
---------------------------
1. An isomip_plus init port that matches on synthetic topography but not on
   the real cavity (its interpolation, smoothing masks, minimum column and
   land-ice pressure on a culled mesh with land edges).
2. A forward step that is word-exact on the box cases but drifts under an
   ice shelf: the land-ice pressure gradient, the top drag, the Jenkins
   fluxes, the bulk thickness flux and interior restoring together with KPP.
3. Geometry-derived data slipping into the repository (none is written there).
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu
from woof.verify.mpas_ocean_stream import word_mismatches

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "mpas_ocean_native"
sys.path.insert(0, str(TOOLS))
import make_isomip_ocean0 as mio  # noqa: E402

SHORT_STEPS, N_STEPS, ITERATIONS = mio.SHORT_STEPS, mio.N_STEPS, mio.ITERATIONS
#: the output stream's fields compared (all of the forward stream's; the adjustment runs carry no land-ice fluxes)
FIELDS = ("ssh", "normalVelocity", "layerThickness", "temperature", "salinity", "density", "vertVelocityTop",
          "kineticEnergyCell", "landIcePressure")
FLUX_FIELDS = ("landIceFreshwaterFlux", "landIceHeatFlux", "heatFluxToLandIce", "landIceFrictionVelocity")
#: the init file's cell fields compared (C order (nCells[, nVertLevels]) as written)
INIT_FIELDS = ("ssh", "layerThickness", "temperature", "salinity", "bottomDepth", "bottomDepthObserved",
               "oceanFracObserved", "maxLevelCell", "restingThickness", "zMid", "landIcePressure",
               "landIceFraction", "landIceDraft", "modifySSHMask", "rx1Cell", "rx1MaxCell", "rx1InitSmoothingMask",
               "verticalStretch", "fCell", "refBottomDepth", "refZMid")
FORCING_FIELDS = ("evaporationFlux", "seaIceHeatFlux", "seaIceSalinityFlux", "temperatureInteriorRestoringRate",
                  "salinityInteriorRestoringRate", "temperatureInteriorRestoringValue",
                  "salinityInteriorRestoringValue")
#: seconds per year (melt rates in m/yr of fresh water at 1000 kg/m^3)
YEAR = 365.0 * 86400.0


def _cache() -> Path:
    env = os.environ.get("WOOF_ISOMIP_PLUS_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "woof" / "isomip_plus"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _done(run: Path) -> bool:
    done = run / "done.json"
    if not done.exists():
        return False
    meta = json.loads(done.read_text(encoding="utf-8"))
    files = [run / "init2" / "ocean.nc", run / "forward" / "output.nc"] + [
        run / "adjust" / str(i) / "output.nc" for i in range(ITERATIONS)]
    return (meta.get("geometry_sha256") == mio.SHA256[mio.GEOMETRY]
            and meta.get("base_mesh_sha256") == mio.SHA256[mio.BASE_MESH] and meta.get("n_steps") == N_STEPS
            and meta.get("short_steps") == SHORT_STEPS and meta.get("iterations") == ITERATIONS
            and meta.get("recipe") == mio.recipe() and all(p.exists() for p in files))


def _fetch(cache: Path, name: str) -> Path:
    path = cache / name
    if path.exists() and _sha(path) == mio.SHA256[name]:
        return path
    part = path.with_suffix(".part")
    try:
        # the server refuses Python's default User-Agent (HTTP 403)
        request = urllib.request.Request(mio.ISOMIP_URLS[name], headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(request, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as exc:
        pytest.skip(f"cannot download {name}: {exc}")
    if _sha(part) != mio.SHA256[name]:
        part.unlink()
        pytest.fail(f"{name}: the download is not the pinned bytes")
    part.replace(path)
    return path


@contextlib.contextmanager
def _locked(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@pytest.fixture(scope="module")
def native() -> Path:
    """v8.4.2's Ocean0 run in the cache, made on first use where the native build is."""
    cache = _cache()
    if cache.resolve().is_relative_to(ROOT.resolve()):
        pytest.fail(f"WOOF_ISOMIP_PLUS_CACHE={cache} is inside the repository; the CC BY-SA geometry stays out")
    run = cache / "ocean0-v842"
    if _done(run):
        return run
    build = os.environ.get("WOOF_MPAS_OCEAN_NATIVE")
    if not build or not (Path(build) / "double" / "ocean_model").exists():
        pytest.skip("no native v8.4.2 Ocean0 run cached and no native build (WOOF_MPAS_OCEAN_NATIVE)")
    if shutil.which("pixi") is None:
        pytest.skip("pixi is needed to run the native pipeline")
    env = Path(os.environ.get("WOOF_MPAS_OCEAN_NATIVE_ENV", TOOLS))
    with _locked(cache):
        if not _done(run):
            geometry, mesh = _fetch(cache, mio.GEOMETRY), _fetch(cache, mio.BASE_MESH)
            # the outer pixi environment's variables would leak into the nested ones
            clean = {k: v for k, v in os.environ.items()
                     if not k.startswith(("PIXI_", "CONDA", "VIRTUAL_ENV", "PYTHON", "INIT_CWD"))}
            done = subprocess.run(["pixi", "run", "--manifest-path", str(env / "pixi.toml"), "-e", "mesh", "python",
                                   str(TOOLS / "make_isomip_ocean0.py"), str(Path(build).resolve()), str(run),
                                   str(geometry), str(mesh)], capture_output=True, text=True,
                                  env={**clean, "WOOF_MPAS_OCEAN_NATIVE_ENV": str(env.resolve())})
            if done.returncode:
                pytest.fail(f"the native Ocean0 pipeline failed:\n{(done.stdout + done.stderr)[-4000:]}")
    assert _done(run)
    return run


def _backend() -> str:
    from woof import backend
    return backend.requested()


def _full() -> bool:
    return _backend() == "cuda" or os.environ.get("WOOF_OCEAN_C6_FULL", "") == "1"


def _needs_trig() -> None:
    from woof.hex.mpas_ice import rkind
    if not rkind.trig64():
        pytest.skip("RKIND 8 deriv_two: exact mode needs WOOF_GLIBC239_LIBM64=1")


def _read(path: Path) -> dict:
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    return sio.read_output(path)


def _run(src: Path, tmp_path: Path, steps: int) -> dict:
    """woof's forward mode in ``src``'s configuration (v8.4.2's namelist and
    streams there, exact mode) from ``src/init.nc`` for ``steps`` steps."""
    from woof.hex.mpas_ocean import run_v842
    namelist = tmp_path / "namelist.ocean"
    namelist.write_text((src / "namelist.ocean").read_text(encoding="utf-8")
                        + "&woof\n    config_physics_mode = 'exact'\n/\n", encoding="utf-8")
    streams = tmp_path / "streams.ocean"
    streams.write_text((src / "streams.ocean").read_text(encoding="utf-8").replace(
        'filename_template="forcing.nc"', f'filename_template="{src / "forcing.nc"}"'), encoding="utf-8")
    run_v842.run(namelist=namelist, input=src / "init.nc", streams=streams, out=tmp_path / "out", n_steps=steps)
    return _read(tmp_path / "out" / "output.nc")


def _mismatches(got: dict, g: int, want: dict, w: int, fields) -> dict:
    bad = {}
    for name in fields:
        if name not in want:
            continue
        n = word_mismatches(np.asarray(got[name][g]), np.asarray(want[name][w]))
        if n:
            bad[name] = n
    return bad


def _steps(namelist: Path) -> int:
    from woof.hex.mpas_ocean import run_v842
    text = namelist.read_text(encoding="utf-8")
    dt = run_v842._interval(re.search(r"config_dt\s*=\s*'([^']*)'", text).group(1), "config_dt")
    duration = run_v842._interval(re.search(r"config_run_duration\s*=\s*'([^']*)'", text).group(1), "duration")
    return duration // dt


# ---------------------------------------------------------------- the init mode


def _value(text: str):
    if text.startswith("'"):
        return text.strip("'")
    if text in (".true.", ".false."):
        return text == ".true."
    return float(text) if any(c in text for c in ".eE") else int(text)


def _block_mesh(path: Path) -> dict:
    """The mesh's connectivity as v8.4.2's one block holds it (stream_io_v842.read_input's
    order: cells as in the file, edges in their first appearance on the cells, every
    index local, ``n+1`` where it names none), each array with its garbage element."""
    import netCDF4
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        raw = {k: np.asarray(ds.variables[k][...]) for k in
               ("nEdgesOnCell", "cellsOnCell", "edgesOnCell", "cellsOnEdge", "xCell", "yCell")}
        dims = {k: len(ds.dimensions[k]) for k in ("nCells", "nEdges", "nVertices", "maxEdges")}
    pad = {k: np.concatenate([v, np.zeros((1,) + v.shape[1:], v.dtype)]) for k, v in raw.items()}
    m = {**dims, **pad}
    nc, ne = dims["nCells"], dims["nEdges"]
    perm = sio.local_order(nc, raw["nEdgesOnCell"], raw["edgesOnCell"], ne, "edges")
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(ne)
    m["cellsOnEdge"] = m["cellsOnEdge"][np.concatenate([perm, [ne]])]
    local = {"nCells": np.arange(nc), "nEdges": inverse}
    for name in ("cellsOnCell", "edgesOnCell", "cellsOnEdge"):
        m[name] = sio._reindex(name, m[name].astype(np.int32), dims, {"mesh": m}, local)
    m["edge_order"] = perm
    return m


def _init_case(run: Path) -> tuple[dict, dict]:
    """The isomip_plus init case on v8.4.2's culled mesh (init2/culled_mesh.nc)
    and processed geometry, as the init oracle's tables lay it out: the mesh
    as v8.4.2's block holds it (stream_io_v842.read_input), every other field zero."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    from woof.verify import mpas_ocean_init_oracle as oo
    from woof.verify import mpas_ocean_stream as st
    config = {**oo.ISOMIP_CONFIG, "oracle_init_piece": "isomip_plus",
              **{k: _value(v) for k, v in mio.INIT.items()}, "config_write_cull_cell_mask": False,
              "config_physics_mode": "exact"}
    nl = int(config["config_isomip_plus_vert_levels"])
    m = _block_mesh(run / "init2" / "culled_mesh.nc")
    topo = sio.read_isomip_plus_topography(run / "init2" / "input_geometry_processed.nc", precision="r8")
    nc, ne, nv = int(m["nCells"]), int(m["nEdges"]), int(m["nVertices"])
    dims = {"nCells": nc, "nEdges": ne, "nVertices": nv, "nVertLevels": nl, "maxEdges": int(m["maxEdges"]),
            "nTracers": 2, "nxTopo": len(topo["x"]), "nyTopo": len(topo["y"])}
    case = {"name": "ocean0", "precision": "r8", "dims": dims, "config": config, "dt": 0.0}
    values = {"nCells": nc, "nEdges": ne, "nVertices": nv, "maxEdges": dims["maxEdges"], "nVertLevels": nl,
              "index_temperature": 1, "index_salinity": 2, "index_tracer1": 1, **topo,
              **{k: m[k] for k in ("nEdgesOnCell", "cellsOnCell", "edgesOnCell", "cellsOnEdge", "xCell", "yCell")}}
    pools: dict[str, dict] = {}
    for pool, name, kind, fshape in oo.ISOMIP_FIELDS:
        if name == "debugTracers" or kind == st.SCRATCH:
            value = None
        elif kind in (st.DIM, st.DIMS) or name in values:
            value = values[name]
        else:
            value = np.zeros(st.shape(case, fshape), np.int32 if kind == st.INT else np.float64)
        if kind in (st.REAL, st.INT) and value is not None:
            value = np.ascontiguousarray(value, np.int32 if kind == st.INT else np.float64).reshape(
                st.shape(case, fshape))
        pools.setdefault(pool, {})[name] = value
    case["pools"] = pools
    return case, m


def _init_words(out: dict) -> dict[str, np.ndarray]:
    """woof's init pools as v8.4.2 writes them (cells in file order; the
    tracers and restoring fields split by tracer)."""
    t = out["tracers/activeTracers"]
    words = {"temperature": t[:-1, :, 0], "salinity": t[:-1, :, 1]}
    for name in INIT_FIELDS + FORCING_FIELDS:
        for key, value in out.items():
            if key.split("/")[1] == name:
                words[name] = value if value.ndim == 1 and name.startswith("ref") else value[:-1]
    for kind in ("Rate", "Value"):
        r = out[f"tracersInteriorRestoringFields/activeTracersInteriorRestoring{kind}"]
        words[f"temperatureInteriorRestoring{kind}"] = r[:-1, :, 0]
        words[f"salinityInteriorRestoring{kind}"] = r[:-1, :, 1]
    return words


@requires_gpu
def test_the_init_mode_is_v842_on_the_real_geometry(native):
    """init_v842's isomip_plus on v8.4.2's culled mesh and processed geometry:
    every cell field of v8.4.2's ocean.nc and init_mode_forcing_data.nc word for word."""
    import cupy as cp
    from woof.hex.mpas_ocean import init_v842
    from woof.verify import mpas_ocean_init_oracle as oo
    from woof.verify import mpas_ocean_stream as st
    case, _ = _init_case(native)
    dev = st.on_device(oo.ISOMIP_FIELDS, case)
    init_v842.init_mode_run(pools=dev, configs=case["config"])
    out = {f"{pool}/{name}": cp.asnumpy(v) for pool, fields in dev.items() for name, v in fields.items()
           if isinstance(v, cp.ndarray)}
    got = _init_words(out)
    want = _read(native / "init2" / "ocean.nc") | _read(native / "init2" / "init_mode_forcing_data.nc")
    bad, compared = {}, []
    for name in INIT_FIELDS + FORCING_FIELDS:
        if name not in want or name not in got:
            continue
        w = np.asarray(want[name])
        w = w[0] if w.shape[0] == 1 and w.ndim > np.asarray(got[name]).ndim else w
        compared.append(name)
        n = word_mismatches(np.asarray(got[name]).astype(w.dtype) if w.dtype.kind == "i" else np.asarray(got[name]),
                            w)
        if n:
            bad[name] = n
    assert set(compared) == set(INIT_FIELDS + FORCING_FIELDS), sorted(compared)
    assert not bad, bad


# ---------------------------------------------------------------- the forward mode


@requires_gpu
@pytest.mark.parametrize("iteration", range(ITERATIONS))
def test_each_ssh_adjustment_run_is_v842_word_for_word(native, tmp_path, iteration):
    """iterate_init.py's one-hour pressure_only run from v8.4.2's own iterate."""
    if iteration and not _full():
        pytest.skip("iterations after the first run on CUDA (or WOOF_OCEAN_C6_FULL=1)")
    _needs_trig()
    src = native / "adjust" / str(iteration)
    steps = _steps(src / "namelist.ocean")
    assert steps == 12
    got = _run(src, tmp_path, steps)
    want = _read(src / "output.nc")
    assert set(FIELDS) <= set(want)
    assert got["xtime"] == want["xtime"]
    bad = _mismatches(got, -1, want, -1, FIELDS)
    assert not bad, bad


def _forward(native: Path, tmp_path: Path, steps: int) -> tuple[dict, dict]:
    got = _run(native / "forward", tmp_path, steps)
    return got, _read(native / "forward" / "output.nc")


@requires_gpu
def test_the_short_forward_run_is_v842_word_for_word(native, tmp_path):
    _needs_trig()
    got, want = _forward(native, tmp_path, SHORT_STEPS)
    assert set(FIELDS + FLUX_FIELDS) <= set(want) and np.any(np.asarray(want["landIceFreshwaterFlux"]) != 0.0)
    assert got["xtime"] == want["xtime"][:1]
    bad = _mismatches(got, 0, want, 0, FIELDS + FLUX_FIELDS)
    assert not bad, bad


def _melt(record: dict, g: int, init: dict) -> float:
    """The mean melt rate under the ice (m/yr of fresh water), area-weighted
    over the cells with land ice."""
    flux = np.asarray(record["landIceFreshwaterFlux"][g], np.float64)
    ice = np.asarray(init["landIceFraction"][0]) > 0.0  # the init mode leaves landIceMask to the forward mode
    area = np.asarray(init["areaCell"], np.float64)
    return float(np.sum(flux[ice] * area[ice]) / np.sum(area[ice]) / 1000.0 * YEAR)


@requires_gpu
def test_the_full_forward_run_is_v842_and_the_shelf_melts(native, tmp_path):
    if not _full():
        pytest.skip("the 100-step gate runs on CUDA (or WOOF_OCEAN_C6_FULL=1)")
    _needs_trig()
    got, want = _forward(native, tmp_path, N_STEPS)
    assert len(got["xtime"]) == N_STEPS // SHORT_STEPS == len(want["xtime"])
    for g in (0, N_STEPS // SHORT_STEPS - 1):
        assert got["xtime"][g] == want["xtime"][g]
        bad = _mismatches(got, g, want, g, FIELDS + FLUX_FIELDS)
        assert not bad, (want["xtime"][g], bad)
    init = _read(native / "forward" / "init.nc")
    melt, native_melt = _melt(got, -1, init), _melt(want, -1, init)
    assert melt == native_melt
    assert 1.0 < melt < 100.0, melt


def test_the_ssh_adjustment_converges(native):
    """v8.4.2's own iterate_init: the largest sea-surface change under the ice
    falls from tens of cm to under a mm over the ten iterations (the port's
    runs are word for word above, so its iterates are these)."""
    deltas = json.loads((native / "done.json").read_text(encoding="utf-8"))["max_delta_ssh"]
    assert len(deltas) == ITERATIONS
    assert deltas[0] > 1e-2 and deltas[-1] < 1e-3 and deltas[-1] < deltas[0] * 1e-3, deltas


def test_the_pressure_update_is_iterate_inits(tmp_path):
    """update_pressure is iterate_init.py's landIcePressure branch: the
    pressure moves by rho_top g dSSH where the mask allows, never below 0."""
    netCDF4 = pytest.importorskip("netCDF4")
    init, out = tmp_path / "init.nc", tmp_path / "out.nc"
    with netCDF4.Dataset(init, "w") as f:
        f.createDimension("Time", None)
        f.createDimension("nCells", 4)
        f.createDimension("nVertLevels", 2)
        f.createVariable("ssh", "f8", ("Time", "nCells"))[0, :] = [-1.0, -2.0, -3.0, 0.0]
        f.createVariable("modifySSHMask", "i4", ("Time", "nCells"))[0, :] = [1, 1, 0, 1]
        f.createVariable("landIcePressure", "f8", ("Time", "nCells"))[0, :] = [1e4, 10.0, 1e4, 0.0]
        f.createVariable("maxLevelCell", "i4", ("nCells",))[:] = [2, 2, 2, 0]
    with netCDF4.Dataset(out, "w") as f:
        f.createDimension("Time", None)
        f.createDimension("nCells", 4)
        f.createDimension("nVertLevels", 2)
        f.createVariable("ssh", "f8", ("Time", "nCells"))[0, :] = [-0.9, -2.5, -2.0, 1.0]
        f.createVariable("density", "f8", ("Time", "nCells", "nVertLevels"))[0, :, :] = 1000.0
    mio.update_pressure(init, out)
    with netCDF4.Dataset(init) as f:
        p = f.variables["landIcePressure"][0, :].data
    assert p[0] == pytest.approx(1e4 + 1000.0 * mio.GRAVITY * 0.1)
    assert p[1] == 0.0  # 10 - 1000 g 0.5 < 0
    assert p[2] == 1e4  # masked
    assert p[3] == 0.0  # dry


def test_nothing_from_the_geometry_is_in_the_repository():
    """The CC BY-SA geometry and anything derived from it stay out of the tree."""
    names = {mio.GEOMETRY, mio.BASE_MESH, "input_geometry_processed.nc"}
    hits = [p for p in (ROOT / "tests").rglob("*.nc") if p.name in names]
    assert not hits, hits
    assert not (ROOT / "tests" / "data" / "oracles" / "mpas_ocean_native_cases" / "isomip_plus").exists()


def test_the_run_door_admits_bulk_forcing_only_with_the_thickness_flux():
    """Surface bulk forcing runs (held to v8.4.2 by Ocean0) with the bulk
    thickness flux; without it the combination is refused by name."""
    from woof.hex.errors import ConfigurationRefusal
    from woof.hex.mpas_ocean import stream_io_v842 as sio
    on = {"config_use_activeTracers_surface_bulk_forcing": True, "config_use_bulk_thickness_flux": True}
    sio._checked(on)
    with pytest.raises(ConfigurationRefusal, match="config_use_activeTracers_surface_bulk_forcing"):
        sio._checked({**on, "config_use_bulk_thickness_flux": False})
