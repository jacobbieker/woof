"""woof.hex.var (H5a): ``woof hex var --bundle --iau-window`` and the init-form states it needs.

Synthetic mesh and files, CPU only.  The gates: a 3D-Var with zero observations writes an
analysis that is its background byte for byte and a bundle whose increment is zero, through both
an init-form and an mpasout background; the init-form analysis is refused against an init-form
background that holds another state.  The forecast half of the gate (IAU of that zero increment
equals the free forecast word for word) needs a card and runs as a forecast pair, not here.
"""
from __future__ import annotations

import filecmp
import json
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import varchange as vc

NLEV = 6
WHEN = "2018-04-15_00:00:00"


@pytest.fixture(scope="module")
def mesh():
    from woof.hex.graded_mesh import graded_sphere_mesh

    return graded_sphere_mesh(level=2, dtype=np.float64)


def _xtime(ds, when=WHEN):
    if "StrLen" not in ds.dimensions:
        ds.createDimension("StrLen", 64)
    ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(list(when.ljust(64)), dtype="S1")


def _write(path: Path, mesh, fields: dict, *, when=WHEN) -> Path:
    """An MPAS file: the mesh (one-based connectivity), zgrid, and ``fields`` (one record)."""

    from netCDF4 import Dataset

    from woof.hex.var.geometry import CONNECTIVITY, MESH_FIELDS

    a = mesh.arrays
    n_cells, n_edges = len(a["latCell"]), len(a["latEdge"])
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        for dim, n in (("nCells", n_cells), ("nEdges", n_edges), ("nVertices", len(a["latVertex"])),
                       ("maxEdges", a["edgesOnCell"].shape[1]), ("TWO", 2), ("vertexDegree", 3),
                       ("nVertLevels", NLEV), ("nVertLevelsP1", NLEV + 1)):
            ds.createDimension(dim, n)
        _xtime(ds, when)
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
            time = () if name in ("zgrid", "zz", "rho_base", "theta_base") else ("Time",)
            var = ds.createVariable(name, "f4", time + dims)
            var[...] = value[None] if time else value
    return path


@pytest.fixture(scope="module")
def case(mesh, tmp_path_factory):
    """A geometry, an mpasout background, the same state in init form, and an IODA file whose one
    report lies outside the window (zero observations)."""

    from netCDF4 import Dataset

    root = tmp_path_factory.mktemp("h5a")
    a = mesh.arrays
    lat, lon = a["latCell"], a["lonCell"]
    n_cells, n_edges = len(lat), len(a["latEdge"])
    terrain = 1500.0 * np.maximum(0.0, np.cos(3 * lat) * np.sin(2 * lon))
    zgrid = terrain[:, None] + (np.linspace(0.0, 1.0, NLEV + 1) ** 1.3)[None, :] * (22000.0 - terrain[:, None])
    zmid = 0.5 * (zgrid[:, 1:] + zgrid[:, :-1])
    rng = np.random.default_rng(3)
    p = 101325.0 * np.exp(-zmid / 7600.0) * (1.0 + 0.01 * np.cos(lat[:, None]))
    t = np.maximum(288.0 - 0.0065 * zmid, 216.0)
    qv = 0.012 * np.exp(-zmid / 2200.0) * (1.0 + 0.3 * rng.random(zmid.shape))
    base = 101325.0 * np.exp(-zmid / 7500.0)
    state = {"theta": t * (vc.P0 / p) ** vc.KAPPA, "qv": qv, "rho": p / (vc.RGAS * t * (1.0 + 1.61 * qv)),
             "u": 10.0 * rng.standard_normal((n_edges, NLEV)), "surface_pressure": 1.003 * p[:, 0],
             "qc": 1e-5 * rng.random(zmid.shape)}
    mpasout = dict(state, pressure_base=base, pressure_p=p - base,
                   uReconstructZonal=10.0 * rng.standard_normal(zmid.shape),
                   uReconstructMeridional=10.0 * rng.standard_normal(zmid.shape))
    state["qi"] = 1e-6 * rng.random(zmid.shape)
    init = dict(state, w=np.zeros((n_cells, NLEV + 1)), zgrid=zgrid, zz=np.ones((n_cells, NLEV + 1)),
                rho_base=base / (vc.RGAS * t), theta_base=t)
    files = {"geometry": _write(root / "geometry.nc", mesh, {"zgrid": zgrid}),
             "mpasout": _write(root / "mpasout.nc", mesh, mpasout),
             "init": _write(root / "init.nc", mesh, init),
             "init_with_pressure": _write(root / "init_p.nc", mesh, dict(init, **mpasout))}
    ioda = root / "sondes.nc4"
    with Dataset(ioda, "w") as ds:
        ds.createDimension("Location", 1)
        g = ds.createGroup("MetaData")
        var = g.createVariable("dateTime", "i8", ("Location",))
        var.units = "seconds since 2018-04-14T00:00:00Z"   # a day before the window
        var[:] = np.array([0], np.int64)
        for name, value in (("latitude", 10.0), ("longitude", 20.0), ("pressure", 50000.0)):
            g.createVariable(name, "f8", ("Location",))[:] = np.array([value])
        for group, value in (("ObsValue", 250.0), ("ObsError", 1.0)):
            ds.createGroup(group).createVariable("airTemperature", "f8", ("Location",))[:] = np.array([value])
    files["ioda"] = ioda
    return files


def _config(root: Path, case, background: str) -> Path:
    cfg = root / f"var-{background}.yaml"
    cfg.write_text(f"""
window: {{begin: '2018-04-14T21:00:00Z', end: '2018-04-15T03:00:00Z'}}
geometry: {case['geometry']}
background: {case[background]}
mode: correct
covariance: {{kind: rda, stddev: {{air_temperature: 1.0, water_vapor_mixing_ratio_wrt_moist_air: 0.001,
  eastward_wind: 2.5, northward_wind: 2.5, air_pressure_at_surface: 100.0}}}}
observations:
- name: Radiosonde
  file: {case['ioda']}
  simulated variables: [airTemperature]
  obs operator: {{name: VertInterp}}
outer loops:
- {{ninner: 3}}
""", encoding="utf-8")
    return cfg


@pytest.fixture()
def unit_b(monkeypatch):
    """B = 4 I (the B does not matter with zero observations; this one runs everywhere)."""

    from woof.hex.var import bmatrix as bm
    from woof.hex.var import door

    class _Scaled:
        def __init__(self, variables):
            self.variables = tuple(variables)

        def multiply(self, x):
            return {n: 4.0 * x[n] for n in self.variables}

    monkeypatch.setattr(door, "build_covariance", lambda cfg, base, geom, variables: bm.NicasB(_Scaled(variables), []))


def _run(root: Path, cfg: Path, *flags: str) -> tuple[int, Path, Path]:
    from woof.hex.cli import main

    out, bundle = root / "out", root / "bundle"
    return main(["var", str(cfg), "--out", str(out), "--bundle", str(bundle), "--mesh-id", "synthetic", *flags]), out, bundle


def _zero_increment(bundle: Path) -> None:
    from netCDF4 import Dataset

    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["analysis"]["form"] == "init" and manifest["iau"] == {"window_s": 3600.0}
    with Dataset(bundle / "increment.nc") as ds:
        names = [n for n in ds.variables if n.endswith("_amb")]
        assert {"u_amb", "rho_amb", "theta_amb", "qv_amb"} <= set(names)
        for name in names:
            assert not np.any(np.asarray(ds[name][:])), name


def test_zero_observations_through_an_mpasout_background(tmp_path, case, unit_b):
    rc, out, bundle = _run(tmp_path, _config(tmp_path, case, "mpasout"), "--iau-window", "3600",
                           "--iau-background", str(case["init"]))
    assert rc == 0
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["final"]["nobs"] == {"Radiosonde": 0} and receipt["rewritten"] == []
    assert filecmp.cmp(out / "analysis.nc", case["mpasout"], shallow=False)
    assert filecmp.cmp(bundle / "analysis.nc", case["init"], shallow=False)
    assert not (out / "analysis.init.nc").exists()
    _zero_increment(bundle)
    notes = json.loads((bundle / "manifest.json").read_text())["notes"]["3dvar"]["init_form"]
    assert notes["rewritten"] == [] and {"rho", "theta", "qv", "u"} <= set(notes["checked_equal"])


def test_zero_observations_through_an_init_form_background(tmp_path, case, unit_b):
    rc, out, bundle = _run(tmp_path, _config(tmp_path, case, "init_with_pressure"), "--iau-window", "3600")
    assert rc == 0
    assert filecmp.cmp(bundle / "analysis.nc", case["init_with_pressure"], shallow=False)
    _zero_increment(bundle)


def test_iau_flag_refusals(tmp_path, case, unit_b, capsys):
    cfg = _config(tmp_path, case, "mpasout")
    assert _run(tmp_path / "a", cfg, "--iau-window", "3600")[0] == 2
    assert "needs --iau-background" in capsys.readouterr().err
    assert _run(tmp_path / "b", cfg, "--iau-window", "0")[0] == 2
    assert "not a positive window" in capsys.readouterr().err
    assert _run(tmp_path / "e", cfg, "--iau-background", str(case["init"]))[0] == 2
    assert "without --iau-window" in capsys.readouterr().err
    from woof.hex.cli import main

    assert main(["var", str(cfg), "--out", str(tmp_path / "c"), "--iau-window", "60"]) == 2
    assert "give --bundle" in capsys.readouterr().err
    cfg2 = _config(tmp_path, case, "init_with_pressure")
    assert _run(tmp_path / "d", cfg2, "--iau-window", "3600", "--iau-background", str(case["init"]))[0] == 2
    assert "init-form already" in capsys.readouterr().err


def test_init_form_analysis_rewrites_what_changed_and_refuses_another_state(tmp_path, mesh, case):
    from netCDF4 import Dataset

    from woof.hex.var.initform import InitFormRefusal, init_form_analysis

    analysis = tmp_path / "an.nc"
    analysis.write_bytes(Path(case["mpasout"]).read_bytes())
    with Dataset(analysis, "a") as ds:
        ds["theta"][0, 0, :] = ds["theta"][0, 0, :] + 1.0
        ds["pressure_p"][0, 0, :] = ds["pressure_p"][0, 0, :] + 5.0
    made = init_form_analysis(template=case["init"], background=case["mpasout"], analysis=analysis,
                              out=tmp_path / "an.init.nc")
    assert made["rewritten"] == ["theta"] and made["dropped"] == ["pressure_p"]
    with Dataset(tmp_path / "an.init.nc") as ds, Dataset(analysis) as a:
        assert np.array_equal(ds["theta"][0], a["theta"][0])
    # an init-form file that holds another state is refused, and nothing is written
    other = tmp_path / "other.init.nc"
    other.write_bytes(Path(case["init"]).read_bytes())
    with Dataset(other, "a") as ds:
        ds["rho"][0, 3, 2] = ds["rho"][0, 3, 2] * 1.001
    with pytest.raises(InitFormRefusal, match="rho is not the background's"):
        init_form_analysis(template=other, background=case["mpasout"], analysis=analysis, out=tmp_path / "x.nc")
    assert not (tmp_path / "x.nc").exists()
    with pytest.raises(InitFormRefusal, match="not an init-form state"):
        init_form_analysis(template=case["mpasout"], background=case["mpasout"], analysis=analysis,
                           out=tmp_path / "y.nc")


def test_init_form_background_is_the_frame_on_the_runs_init(tmp_path, mesh, case):
    from datetime import datetime

    from netCDF4 import Dataset

    from woof.hex.var.initform import InitFormRefusal, init_form_background

    rng = np.random.default_rng(9)
    with Dataset(case["init"]) as ds:
        frame = {n: np.asarray(ds[n][0]) + np.float32(0.5) * rng.random(ds[n][0].shape).astype(np.float32)
                 for n in ("u", "w", "theta", "rho", "qv", "qc", "qi", "surface_pressure")}
    history = _write(tmp_path / "history.nc", mesh, frame, when="2018-04-15_06:00:00")
    out = tmp_path / "bg.init.nc"
    receipt = init_form_background(init=case["init"], history=history, grid=case["geometry"],
                                   valid_time=datetime(2018, 4, 15, 6), out=out,
                                   receipt_path=tmp_path / "bg.json")
    carried = {r["field"] for r in receipt["carried"]}
    assert {"u", "w", "theta", "rho", "qv", "qc", "qi", "surface_pressure"} <= carried
    assert "qi" not in {r["field"] for r in receipt["not_carried"]}
    with Dataset(out) as ds, Dataset(case["init"]) as init:
        for name, value in frame.items():
            assert np.array_equal(np.asarray(ds[name][0]), value), name
        for name in ("zgrid", "zz", "rho_base", "theta_base"):
            assert np.array_equal(np.asarray(ds[name][:]), np.asarray(init[name][:])), name
        assert bytes(np.asarray(ds["xtime"][0])).decode().startswith("2018-04-15_06:00:00")
    assert json.loads((tmp_path / "bg.json").read_text())["schema"] == "woof-hex-var.init-form-background/v1"
    with pytest.raises(InitFormRefusal, match="written once"):
        init_form_background(init=case["init"], history=history, grid=case["geometry"],
                             valid_time=datetime(2018, 4, 15, 6), out=out)
    with pytest.raises(InitFormRefusal, match="not an init-form state"):
        init_form_background(init=case["mpasout"], history=history, grid=case["geometry"],
                             valid_time=datetime(2018, 4, 15, 6), out=tmp_path / "x.nc")
    assert not (tmp_path / "x.nc").exists() and not (tmp_path / "x.nc.partial").exists()
