"""WOOF-RDA's DA tables without CuPy, and the NumPy word reference of ``MultiScaleMpasB``.

``data/rdab_l2_cuda.npz`` holds the words of the CuPy kernels on an NVIDIA card; regenerate it
on a CUDA host with ``python tests/test_rda_host_tables.py``."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("woof_rda")
from woof_rda.engines.fast.rdab_reference import MultiScaleMpasBReference  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data" / "rdab_l2_cuda.npz"
LEVELS = 6
SCALES = ((0.45, 3, 1), (0.35, 12, 2), (0.20, 16, 4))
ARRAYS = ("cellsOnCell", "nEdgesOnCell", "invSqrtDeg", "bdyWeight")
DEGREE = 24


def _write_init(path: Path, *, regional: bool) -> None:
    import netCDF4 as nc

    from woof.hex.graded_mesh import graded_sphere_mesh

    a = graded_sphere_mesh(level=2, dtype=np.float64).arrays
    cells, edges = a["latCell"].size, a["dvEdge"].size
    rng = np.random.default_rng(3)
    with nc.Dataset(str(path), "w") as ds:
        for name, size in (("nCells", cells), ("maxEdges", a["cellsOnCell"].shape[1]), ("nEdges", edges),
                           ("TWO", 2), ("nVertLevels", LEVELS), ("nVertLevelsP1", LEVELS + 1)):
            ds.createDimension(name, size)

        def put(name, value, dims, dtype):
            ds.createVariable(name, dtype, dims)[:] = value

        for name in ("cellsOnCell", "edgesOnCell"):
            put(name, a[name] + 1, ("nCells", "maxEdges"), "i4")
        put("nEdgesOnCell", a["nEdgesOnCell"], ("nCells",), "i4")
        put("cellsOnEdge", a["cellsOnEdge"] + 1, ("nEdges", "TWO"), "i4")
        put("dvEdge", a["dvEdge"], ("nEdges",), "f8")
        put("angleEdge", rng.uniform(0.0, 2.0 * np.pi, edges), ("nEdges",), "f8")
        for name in ("areaCell", "latCell", "lonCell"):
            put(name, a[name], ("nCells",), "f8")
        ground = 500.0 * rng.random(cells)[:, None]
        put("zgrid", ground + np.linspace(0.0, 1.0, LEVELS + 1) ** 1.5 * (20000.0 - ground),
            ("nCells", "nVertLevelsP1"), "f8")
        if regional:
            rim = np.clip((np.abs(np.degrees(a["latCell"])) - 30.0) // 8, 0, 7)
            put("bdyMaskCell", rim.astype(np.int32), ("nCells",), "i4")


def _inputs(cells: int) -> dict:
    """Unit-sized fields and fields spread down into the subnormals."""
    rng = np.random.default_rng(11)
    unit = rng.standard_normal((cells, LEVELS)).astype(np.float32)
    wide = unit * np.power(np.float32(10), rng.integers(-42, 8, unit.shape).astype(np.float32))
    return {"unit": unit, "wide": wide}


def _geometry(stored) -> SimpleNamespace:
    cells, edges = stored["cellsOnCell"].shape
    return SimpleNamespace(nCells=cells, nVert=LEVELS, maxEdges=edges, **{k: stored[k] for k in ARRAYS})


def _points():
    rng = np.random.default_rng(5)
    lat = np.arcsin(rng.uniform(-1.0, 1.0, 200))
    lon = rng.uniform(-np.pi, np.pi, 200)
    lat[:2] = (np.pi / 2, -np.pi / 2)
    return lat, lon


def _same(got, want) -> None:
    got, want = np.asarray(got), np.asarray(want)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert int(np.sum(got.view(np.uint32) != want.view(np.uint32))) == 0


@pytest.mark.parametrize("case", ("global", "regional"))
@pytest.mark.parametrize("kind", ("unit", "wide"))
def test_reference_words_equal_the_stored_card_words(case, kind):
    with np.load(DATA) as stored:
        tables = {k: stored[f"{case}|{k}"] for k in ARRAYS}
        x, want = stored[f"{case}|{kind}|in"], stored[f"{case}|{kind}|out"]
    _same(MultiScaleMpasBReference(_geometry(tables), scales=SCALES).apply_sqrt(x), want)


def test_host_harmonics_agree_with_the_card():
    """The stored sample agreed word for word when it was written; NumPy's libm is not the
    card's, so only a tolerance of a few binary32 units is asked."""
    from woof.hex.stochastic import PointHarmonics

    lat, lon = _points()
    resource = PointHarmonics(lat, lon, DEGREE, xp=np)
    with np.load(DATA) as stored:
        want = stored["basis"]
    assert resource.basis.dtype == np.float32 and resource.basis.shape == want.shape
    assert float(np.max(np.abs(resource.basis - want))) <= 2e-6
    with pytest.raises(ValueError, match="device kernel"):
        resource.synthesize(None, None, 1, 1, 1)


def test_tables_and_reference_run_without_cupy(tmp_path):
    """A child process in which ``import cupy`` fails, as on a machine without it."""
    init = tmp_path / "init.nc"
    _write_init(init, regional=False)
    script = textwrap.dedent(f"""
        import sys

        class NoCuPy:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("cupy", "cupyx"):
                    raise ModuleNotFoundError("No module named 'cupy'")

        sys.meta_path.insert(0, NoCuPy())
        import numpy as np
        from woof.hex.stochastic import PointHarmonics
        from woof.hex.var.bmatrix import BRefusal, RdaB
        from woof_rda.engines.fast.mpas_tables import mpas_geometry_tables, regional_synoptic_tables
        from woof_rda.engines.fourdvar import global_vr_support
        from woof_rda.engines.global_4dvar import balanced_hybrid_b
        from types import SimpleNamespace

        tables = mpas_geometry_tables({str(init)!r})
        regional_synoptic_tables(SimpleNamespace(**tables), dx_km=900.0)
        PointHarmonics(tables["lat_deg"] / 90.0, tables["lon_deg"] / 90.0, 4, xp=np).basis
        b = RdaB({str(init)!r}, variables=("t",), normalise={{"samples": 4}}, reference=True)
        assert np.all(np.isfinite(b.multiply({{"t": np.ones((tables["nCells"], {LEVELS}))}})["t"]))
        try:
            RdaB({str(init)!r}, reference=True, synoptic={{}})
        except BRefusal:
            pass
        else:
            raise AssertionError("the reference took a synoptic block")
        # On macOS woof's Metal stand-in is `cupy` from `import woof` on, so only a
        # machine with neither can show the refusals.
        if sys.platform != "darwin":
            try:
                PointHarmonics([0.0], [0.0], 4)
            except ImportError as exc:
                assert "xp=numpy" in str(exc)
            else:
                raise AssertionError("the default ran without CuPy")
            try:
                RdaB({str(init)!r})
            except BRefusal:
                pass
            else:
                raise AssertionError("RdaB ran without CuPy")
            assert "cupy" not in sys.modules
    """)
    env = {k: v for k, v in os.environ.items() if k != "WOOF_BACKEND"}
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "recast-woof-rda")))
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-4000:]


def _device_words(init: Path, x: np.ndarray):
    import cupy as cp

    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB

    geometry = MpasGpuGeometry.from_mpas_nc(str(init))
    out = cp.asnumpy(MultiScaleMpasB(geometry, scales=SCALES).apply_sqrt(cp.asarray(x)))
    tables = {f.name: cp.asnumpy(getattr(geometry, f.name)) for f in dataclasses.fields(geometry)
              if f.name in ARRAYS}
    return tables, out


@pytest.mark.gpu
@pytest.mark.parametrize("regional", (False, True))
def test_rdab_reference_equals_the_card(tmp_path, regional):
    """The whole covariance, probes and all, word for word.  CUDA only: the reference is
    written to the NVIDIA compiler's fusing."""
    pytest.importorskip("cupy")
    from woof import backend

    if backend.active() != "cuda":
        pytest.skip("the reference holds the words of the CUDA kernels")
    from woof.hex.var.bmatrix import RdaB

    init = tmp_path / "init.nc"
    _write_init(init, regional=regional)
    kwargs = dict(variables=("t",), stddev={"t": 1.5}, normalise={"samples": 8, "seed": 2}, scales=SCALES)
    device, reference = RdaB(init, **kwargs), RdaB(init, reference=True, **kwargs)
    cells = device.geom.nCells
    for x in _inputs(cells).values():
        for field in (x.astype(np.float64), x[:, 0].astype(np.float64)):
            got, want = reference.multiply({"t": field})["t"], device.multiply({"t": field})["t"]
            assert got.tobytes() == want.tobytes()


def _write_card_words() -> None:
    import tempfile

    import cupy as cp

    from woof.hex.stochastic import PointHarmonics

    stored = {}
    with tempfile.TemporaryDirectory() as tmp:
        for case, regional in (("global", False), ("regional", True)):
            init = Path(tmp) / f"{case}.nc"
            _write_init(init, regional=regional)
            import netCDF4 as nc

            with nc.Dataset(str(init)) as ds:
                cells = len(ds.dimensions["nCells"])
            for kind, x in _inputs(cells).items():
                tables, out = _device_words(init, x)
                stored.update({f"{case}|{k}": v for k, v in tables.items()})
                stored[f"{case}|{kind}|in"], stored[f"{case}|{kind}|out"] = x, out
    lat, lon = _points()
    stored["basis"] = cp.asnumpy(PointHarmonics(lat, lon, DEGREE).basis)
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **stored)
    print(DATA, DATA.stat().st_size, "bytes on", cp.cuda.Device().attributes.get("ComputeCapability"),
          "CuPy", cp.__version__)


if __name__ == "__main__":
    _write_card_words()
