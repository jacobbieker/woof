"""woof.hex.var (H5c): the OSSE harness: seeded synthetic observations of a nature state, O-B scores.

Synthetic mesh and states, CPU only.  Locations are uniform random draws on the sphere; no station
or site data.  Checks: a seed and a time fix every draw; with vanishing errors the observations are
the nature state's H(x) (departures about the nature run ~ 0); with the stated errors the RMS
departure about the nature run is the error; and a 3D-Var of those observations from a perturbed
background moves the analysis toward the nature run (O-A below O-B, truth error down).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import osse
from woof.hex.var import varchange as vc

NLEV = 8
WHEN = datetime(2018, 4, 15, 0)


@pytest.fixture(scope="module")
def mesh():
    from woof.hex.graded_mesh import graded_sphere_mesh

    return graded_sphere_mesh(level=3, dtype=np.float64)


def _write(path: Path, mesh, fields: dict) -> Path:
    from netCDF4 import Dataset

    from woof.hex.var.geometry import CONNECTIVITY, MESH_FIELDS

    a = mesh.arrays
    n_cells, n_edges = len(a["latCell"]), len(a["latEdge"])
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        for dim, n in (("nCells", n_cells), ("nEdges", n_edges), ("nVertices", len(a["latVertex"])),
                       ("maxEdges", a["edgesOnCell"].shape[1]), ("TWO", 2), ("vertexDegree", 3),
                       ("nVertLevels", NLEV), ("nVertLevelsP1", NLEV + 1), ("StrLen", 64)):
            ds.createDimension(dim, n)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(
            list(WHEN.strftime("%Y-%m-%d_%H:%M:%S").ljust(64)), dtype="S1")
        for name in (*MESH_FIELDS, "latEdge", "lonEdge"):
            v = np.asarray(a[name])
            dims = {1: {n_cells: ("nCells",), n_edges: ("nEdges",), len(a["latVertex"]): ("nVertices",)}[v.shape[0]]}
            if v.ndim == 2:
                second = {a["edgesOnCell"].shape[1]: "maxEdges", 2: "TWO", 3: "vertexDegree"}[v.shape[1]]
                dims = {2: dims[1] + (second,)}
            if name in CONNECTIVITY:
                v = v + 1
            ds.createVariable(name, "i4" if v.dtype.kind == "i" else "f8", dims[v.ndim])[:] = v
        for name, value in fields.items():
            value = np.asarray(value)
            entity = "nEdges" if value.shape[0] == n_edges else "nCells"
            level = {NLEV: ("nVertLevels",), NLEV + 1: ("nVertLevelsP1",)}
            dims = (entity,) + (level[value.shape[1]] if value.ndim == 2 else ())
            time = () if name == "zgrid" else ("Time",)
            ds.createVariable(name, "f8", time + dims)[...] = value[None] if time else value
    return path


def _mpasout(mesh, zgrid, *, warm: float, seed: int) -> dict:
    a = mesh.arrays
    lat, lon = a["latCell"], a["lonCell"]
    zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
    rng = np.random.default_rng(seed)
    p = 101325.0 * np.exp(-zmid / 7600.0) * (1.0 + 0.01 * np.cos(lat[:, None]))
    t = np.maximum(288.0 - 0.0065 * zmid, 216.0) + warm * np.cos(2 * lon)[:, None]
    qv = 0.012 * np.exp(-zmid / 2200.0) * (1.0 + 0.1 * rng.random(zmid.shape))
    base = 101325.0 * np.exp(-zmid / 7500.0)
    uz = 10.0 * np.cos(lat)[:, None] + 0.0 * zmid
    return {"theta": t * (vc.P0 / p) ** vc.KAPPA, "qv": qv, "rho": p / (vc.RGAS * t * (1.0 + 1.61 * qv)),
            "u": np.zeros((len(a["latEdge"]), NLEV)), "surface_pressure": 1.003 * p[:, 0],
            "pressure_base": base, "pressure_p": p - base, "uReconstructZonal": uz,
            "uReconstructMeridional": np.zeros_like(uz)}


@pytest.fixture(scope="module")
def case(mesh, tmp_path_factory):
    root = tmp_path_factory.mktemp("h5c")
    a = mesh.arrays
    terrain = 1200.0 * np.maximum(0.0, np.cos(3 * a["latCell"]) * np.sin(2 * a["lonCell"]))
    zgrid = terrain[:, None] + (np.linspace(0.0, 1.0, NLEV + 1) ** 1.3)[None, :] * (22000.0 - terrain[:, None])
    return {"root": root, "geometry": _write(root / "geometry.nc", mesh, {"zgrid": zgrid}),
            "nature": _write(root / "nature.nc", mesh, _mpasout(mesh, zgrid, warm=2.0, seed=1)),
            "background": _write(root / "background.nc", mesh, _mpasout(mesh, zgrid, warm=0.0, seed=1))}


@pytest.fixture(scope="module")
def geom(case):
    from woof.hex.var.geometry import HexVarGeometry

    return HexVarGeometry.from_mpas_file(case["geometry"])


COUNTS = {"sonde": 40, "aircraft": 200, "surface": 150}


def _files(summary):
    return {k: v["path"] for k, v in summary["files"].items()}


def test_a_seed_and_a_time_fix_every_draw(case, geom, tmp_path):
    from netCDF4 import Dataset

    nature = osse.read_state(case["nature"])
    one = osse.synthetic_obs(geom, nature, tmp_path / "a", valid=WHEN, counts=COUNTS, seed=7)
    two = osse.synthetic_obs(geom, nature, tmp_path / "b", valid=WHEN, counts=COUNTS, seed=7)
    other = osse.synthetic_obs(geom, nature, tmp_path / "c", valid=WHEN, counts=COUNTS, seed=8)
    for kind in COUNTS:
        assert Path(one["files"][kind]["path"]).name == f"{kind}_201804150000.nc4"
        with Dataset(one["files"][kind]["path"]) as x, Dataset(two["files"][kind]["path"]) as y, \
                Dataset(other["files"][kind]["path"]) as z:
            v = osse.KINDS[kind]["simulated"][0]
            assert np.array_equal(x["ObsValue"][v][:], y["ObsValue"][v][:])
            assert not np.array_equal(x["MetaData"]["latitude"][:], z["MetaData"]["latitude"][:])
            assert len(x.dimensions["Location"]) == one["files"][kind]["locations"] > 0
    assert one["files"]["sonde"]["drawn"] == 40 * len(osse.SONDE_LEVELS)


def test_the_files_are_in_iodas_own_types(case, geom, tmp_path):
    """IODA's reader (MPAS-JEDI's) refuses float64 variables: values float32, integers int32, a Location
    coordinate, an int64 dateTime, string station identifiers and the ObsGroup layout attributes."""
    from netCDF4 import Dataset

    summary = osse.synthetic_obs(geom, osse.read_state(case["nature"]), tmp_path, valid=WHEN, counts=COUNTS, seed=3)
    for kind, row in summary["files"].items():
        with Dataset(row["path"]) as ds:
            assert ds.getncattr("_ioda_layout") == "ObsGroup" and int(ds.getncattr("_ioda_layout_version")) == 0
            assert ds["Location"].dtype == np.int32 and len(ds["Location"]) == row["locations"]
            meta = ds["MetaData"]
            assert meta["dateTime"].dtype == np.int64 and meta["latitude"].dtype == np.float32
            if kind == "sonde":
                assert meta["stationIdentification"].dtype == str
            for group in ("ObsValue", "ObsError"):
                assert {v.dtype for v in ds[group].variables.values()} == {np.dtype(np.float32)}


def test_observations_are_the_nature_state_plus_their_error(case, geom, tmp_path):
    nature = osse.read_state(case["nature"])
    window = dict(begin="2018-04-14T21:00:00Z", end="2018-04-15T03:00:00Z")
    tiny = {v: 1e-9 for v in osse.ERRORS}
    exact = osse.synthetic_obs(geom, nature, tmp_path / "t", valid=WHEN, counts=COUNTS, seed=1, errors=tiny)
    # the files hold float32 (IODA's types): an exact observation is the nature state rounded to float32
    bound = {"airTemperature": 400.0, "windEastward": 150.0, "windNorthward": 150.0, "specificHumidity": 0.05,
             "stationPressure": 1.1e5}
    for kind, rows in osse.departures(geom, nature, _files(exact), **window).items():
        for v, r in rows.items():
            assert r["n"] > 0 and r["rms"] < bound[v] * 2.0 ** -24 + 1e-8, (kind, v, r)
    noisy = osse.synthetic_obs(geom, nature, tmp_path / "n", valid=WHEN, counts=COUNTS, seed=1)
    for kind, rows in osse.departures(geom, nature, _files(noisy), **window).items():
        for v, r in rows.items():
            if v == "specificHumidity":
                continue  # clipped at zero aloft
            assert 0.75 < r["rms"] / osse.ERRORS[v] < 1.25, (kind, v, r)


def test_a_3dvar_of_the_synthetic_obs_moves_the_background_toward_the_nature_run(case, geom, tmp_path, monkeypatch):
    import yaml

    from woof.hex.var import bmatrix as bm
    from woof.hex.var import door

    class _Scaled:
        def __init__(self, variables):
            self.variables = tuple(variables)

        def multiply(self, x):
            return {n: 4.0 * x[n] for n in self.variables}

    monkeypatch.setattr(door, "build_covariance", lambda cfg, base, geom, variables: bm.NicasB(_Scaled(variables), []))
    nature = osse.read_state(case["nature"])
    obs_dir = tmp_path / "obs"
    summary = osse.synthetic_obs(geom, nature, obs_dir, valid=WHEN, counts={"sonde": 60, "aircraft": 300},
                                 seed=3)
    cfg = tmp_path / "var.yaml"
    cfg.write_text(yaml.safe_dump({
        "window": {"begin": "2018-04-14T21:00:00Z", "end": "2018-04-15T03:00:00Z"},
        "geometry": str(case["geometry"]), "background": str(case["background"]), "covariance": {"kind": "rda"},
        # temperature only: B = 4 I suits it (it would not suit humidity or the stream function)
        "observations": [dict(o, file=WHEN.strftime(o["file"]), **{"simulated variables": ["airTemperature"]})
                         for o in osse.observer_config(obs_dir, ["sonde", "aircraft"])],
        "outer loops": [{"ninner": 10}]}))
    receipt = door.run_config(cfg, tmp_path / "out")
    assert receipt["final"]["j"] < receipt["loops"][0]["quadratic_j"][0]
    window = dict(begin="2018-04-14T21:00:00Z", end="2018-04-15T03:00:00Z")
    bg = osse.read_state(case["background"])
    an = osse.read_state(tmp_path / "out" / "analysis.nc")
    omb = osse.departures(geom, bg, _files(summary), **window)
    oma = osse.departures(geom, an, _files(summary), **window)
    assert oma["sonde"]["airTemperature"]["rms"] < 0.8 * omb["sonde"]["airTemperature"]["rms"]
    assert osse.truth_error(an, nature)["theta"] < osse.truth_error(bg, nature)["theta"]


def test_unknown_kinds_are_refused(case, geom, tmp_path):
    with pytest.raises(osse.OsseRefusal, match="unknown"):
        osse.synthetic_obs(geom, osse.read_state(case["nature"]), tmp_path, valid=WHEN, counts={"gnss": 3}, seed=0)


def test_the_door_writes_obs_then_scores_a_free_run_against_them(case, tmp_path):
    import json
    import shutil
    import subprocess
    import sys
    from datetime import timedelta

    import yaml

    nature, free = tmp_path / "nature", tmp_path / "free"
    nature.mkdir(), free.mkdir()
    shutil.copyfile(case["nature"], nature / "mpasout.f006.nc")
    shutil.copyfile(case["background"], free / "mpasout.f006.nc")
    times = ["--start-time", (WHEN - timedelta(hours=6)).strftime("%Y-%m-%d_%H:%M:%S"), "--cycles", "1",
             "--cycle-hours", "6", "--nature", str(nature)]
    geometry = ["--geometry", str(case["geometry"])]

    def door(*argv):
        return subprocess.run([sys.executable, "-m", "woof", "hex", "var-osse", *argv], capture_output=True,
                              text=True, check=False)

    obs = tmp_path / "obs"
    made = door("obs", *times, *geometry, "--out", str(obs), "--seed", "5", "--sondes", "20", "--surface", "30")
    assert made.returncode == 0, made.stderr
    written = json.loads((obs / "osse-obs.json").read_text())
    assert set(written["counts"]) == {"sonde", "surface"} and written["cycles"][0]["valid"] == "2018-04-15T00:00:00Z"
    rows = yaml.safe_load((obs / "observations.yaml").read_text())["observations"]
    assert [r["name"] for r in rows] == ["Radiosonde", "SfcPressure"] and rows[0]["file"].endswith("%Y%m%d%H%M.nc4")
    scored = door("score", *geometry, "--obs", str(obs), "--run", f"nature={nature}", "--run", f"free={free}",
                  "--out", str(tmp_path / "score.json"))
    assert scored.returncode == 0, scored.stderr
    table = json.loads((tmp_path / "score.json").read_text())["runs"]
    truth, bg = table["nature"][0]["background"], table["free"][0]["background"]
    assert truth["truth_rms"]["theta"] == 0.0 and bg["truth_rms"]["theta"] > 0.0
    assert truth["departures"]["sonde"]["airTemperature"]["n"] > 0
    assert truth["departures"]["sonde"]["airTemperature"]["rms"] < bg["departures"]["sonde"]["airTemperature"]["rms"]

    refused = {
        "no kind": ("obs", *times, *geometry, "--out", str(tmp_path / "a"), "--seed", "5"),
        "negative count": ("obs", *times, *geometry, "--out", str(tmp_path / "b"), "--seed", "5", "--sondes", "-3"),
        "no cycles": ("obs", *times[:2], "--cycles", "0", *times[4:], *geometry, "--out", str(tmp_path / "c"),
                      "--seed", "5", "--sondes", "3"),
        "not empty": ("obs", *times, *geometry, "--out", str(obs), "--seed", "5", "--sondes", "3"),
        "no nature at the time": ("obs", *times[:5], "3", *times[6:], *geometry, "--out", str(tmp_path / "d"),
                                  "--seed", "5", "--sondes", "3"),
        "a run without a name": ("score", *geometry, "--obs", str(obs), "--run", str(free),
                                 "--out", str(tmp_path / "s.json")),
    }
    for why, argv in refused.items():
        got = door(*argv)
        assert got.returncode == 2 and "woof hex var-osse" in got.stderr, (why, got.stderr)
    assert not (tmp_path / "d").exists()
