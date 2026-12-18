"""RH1: ``woof rda run --engine 4dvar --area global --bundle-in/--bundle-out`` (woof/rda_bundle.py).

Synthetic mesh and files, CPU only.  RDA itself is replaced by a stand-in entry that writes what the global
front door writes (``analysis.nc``: its init with theta moved, and ``global_cycle_receipt.json``), so these
tests hold the wrapper: what RDA is handed, the bundle that comes back, and the refusals.  The real run is a
gate (docs/var.md, RH1).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from woof import rda_bundle as rb

NLEV = 4
WHEN = "2022-09-24_06:00:00"
ISO = "2022-09-24T06:00:00Z"
SHIFT = 0.5


@pytest.fixture(scope="module")
def mesh():
    from woof.hex.graded_mesh import graded_sphere_mesh

    return graded_sphere_mesh(level=1, dtype=np.float64)


def _write(path: Path, mesh, fields: dict, *, when=WHEN) -> Path:
    from netCDF4 import Dataset

    from woof.hex.var.geometry import CONNECTIVITY, MESH_FIELDS

    a = mesh.arrays
    n_cells, n_edges, n_vert = len(a["latCell"]), len(a["latEdge"]), len(a["latVertex"])
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        for dim, n in (("nCells", n_cells), ("nEdges", n_edges), ("nVertices", n_vert),
                       ("maxEdges", a["edgesOnCell"].shape[1]), ("TWO", 2), ("vertexDegree", 3),
                       ("nVertLevels", NLEV), ("nVertLevelsP1", NLEV + 1), ("StrLen", 64)):
            ds.createDimension(dim, n)
        ds.createVariable("xtime", "S1", ("Time", "StrLen"))[0] = np.array(list(when.ljust(64)), dtype="S1")
        for name in (*MESH_FIELDS, "latEdge", "lonEdge"):
            v = np.asarray(a[name])
            dims = {n_cells: ("nCells",), n_edges: ("nEdges",), n_vert: ("nVertices",)}[v.shape[0]]
            if v.ndim == 2:
                dims = dims + ({a["edgesOnCell"].shape[1]: "maxEdges", 2: "TWO", 3: "vertexDegree"}[v.shape[1]],)
            if name in CONNECTIVITY:
                v = v + 1
            ds.createVariable(name, "i4" if v.dtype.kind == "i" else "f8", dims)[:] = v
        for name, value in fields.items():
            value = np.asarray(value)
            entity = "nEdges" if value.shape[0] == n_edges else "nCells"
            dims = (entity,) + ({NLEV: ("nVertLevels",), NLEV + 1: ("nVertLevelsP1",)}[value.shape[1]]
                                if value.ndim == 2 else ())
            time = () if name in ("zgrid", "zz", "rho_base", "theta_base") else ("Time",)
            ds.createVariable(name, "f4", time + dims)[...] = value[None] if time else value
    return path


@pytest.fixture(scope="module")
def case(mesh, tmp_path_factory):
    """A grid (also the static), an init-form state at WHEN, and an init-form bundle of it carrying its mesh."""

    from woof.hex.analysis_bundle import make_bundle

    root = tmp_path_factory.mktemp("rh1")
    a = mesh.arrays
    n_cells, n_edges = len(a["latCell"]), len(a["latEdge"])
    zgrid = np.linspace(0.0, 20000.0, NLEV + 1)[None, :].repeat(n_cells, 0)
    shape = (n_cells, NLEV)
    init = {"theta": np.full(shape, 300.0), "rho": np.full(shape, 1.0), "qv": np.full(shape, 0.005),
            "u": np.full((n_edges, NLEV), 5.0), "w": np.zeros((n_cells, NLEV + 1)), "zgrid": zgrid,
            "zz": np.ones((n_cells, NLEV + 1)), "rho_base": np.full(shape, 1.0), "theta_base": np.full(shape, 300.0)}
    grid = _write(root / "x1.42.grid.nc", mesh, {"zgrid": zgrid})
    init_nc = _write(root / "init.nc", mesh, init)
    bundle = make_bundle(root / "bundle-in", analysis=init_nc, grid=grid, static=grid, mesh_id="x1.42",
                         static_builder="given", physics_suite="mesoscale_reference", physics_mode="correct",
                         kind="control", members=1, recipe_id="hex-3dvar", recipe_sha256="0" * 64, cycles=3,
                         window=21600.0, producer="test", form="init", carry_mesh=True)
    mp = make_bundle(root / "bundle-mpasout", analysis=init_nc, grid=grid, static=grid, mesh_id="x1.42",
                     static_builder="given", physics_suite="mesoscale_reference", physics_mode="correct",
                     kind="control", members=1, recipe_id="hex-3dvar", recipe_sha256="0" * 64, cycles=1,
                     window=21600.0, producer="test", form="mpasout")
    return {"root": root, "grid": grid, "init": init_nc, "bundle": bundle.root, "mpasout_bundle": mp.root}


class FakeRda:
    """Stands in for ``woof_rda.cli.main``: writes the global front door's analysis.nc and receipt."""

    def __init__(self, rc: int = 0):
        self.calls: list[list[str]] = []
        self.rc = rc

    def __call__(self, argv):
        from netCDF4 import Dataset

        self.calls.append(list(argv))
        get = lambda flag: argv[argv.index(flag) + 1]  # noqa: E731
        out = Path(get("--out-dir"))
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(get("--init-nc"), out / "analysis.nc")
        with Dataset(out / "analysis.nc", "r+") as ds:
            ds["theta"][0] = ds["theta"][0] + SHIFT
        (out / "global_cycle_receipt.json").write_text(json.dumps({
            "engine": "global_4dvar", "woof_rda_version": "1.2.7", "driver": "fake --gpus 0",
            "window": {"minutes": 30.0, "dt_s": 300.0, "n_steps": 6, "max_iters": 6},
            "cost": {"J_init": 10.0, "J_final": 4.0, "J_reduction_pct": 60.0}}), encoding="utf-8")
        return self.rc


def _argv(*extra):
    return ["run", "--engine", "4dvar", "--area", "global", "--raw-dir", "/nonexistent/gdas", *extra]


def test_a_bundle_goes_in_and_an_analysis_bundle_comes_out(case, tmp_path):
    from netCDF4 import Dataset

    from woof.hex.analysis_bundle import load_bundle

    fake = FakeRda()
    out = tmp_path / "bundle-out"
    rc = rb.run(_argv("--out-dir", str(tmp_path / "w"), "--bundle-in", str(case["bundle"]), "--bundle-out", str(out),
                      "--bundle-iau-window", "1800"), fake)
    assert rc == 0
    (call,) = fake.calls
    src = load_bundle(case["bundle"])
    assert call[:7] == _argv()[:7] and call[call.index("--init-nc") + 1] == str(src.analysis)
    assert call[call.index("--grid-nc") + 1] == str(src.carried_grid)
    assert call[call.index("--start") + 1] == ISO
    assert not any(a.startswith("--bundle") for a in call)
    got = load_bundle(out)
    assert got.form == "init" and got.valid_time == WHEN and got.iau_window_seconds == 1800.0
    assert got.manifest["mesh"] == src.manifest["mesh"] and got.manifest["static"] == src.manifest["static"]
    assert got.manifest["physics"] == src.manifest["physics"]
    assert got.manifest["analysis"]["recipe_id"] == rb.RECIPE_ID and got.manifest["analysis"]["cycles"] == 4
    assert got.manifest["analysis"]["window"] == 1800.0
    assert got.manifest["notes"]["rda"]["J_final"] == 4.0
    with Dataset(got.analysis) as a, Dataset(got.increment) as inc:
        assert np.allclose(a["theta"][0], 300.0 + SHIFT)
        assert np.allclose(inc["theta_amb"][0], SHIFT) and np.all(inc["u_amb"][0][:] == 0.0)


def test_a_state_and_its_mesh_give_a_bundle_without_one_going_in(case, tmp_path):
    from woof.hex.analysis_bundle import load_bundle

    fake = FakeRda()
    out = tmp_path / "o"
    assert rb.run(_argv("--out-dir", str(tmp_path / "w"), "--start", ISO, "--grid-nc", str(case["grid"]),
                        "--init-nc", str(case["init"]), "--bundle-out", str(out)), fake) == 0
    got = load_bundle(out)
    assert got.manifest["mesh"]["id"] == "x1.42" and got.manifest["physics"] == {"suite": "gfs_v17", "mode": "correct"}
    assert got.increment is None and got.manifest["analysis"]["cycles"] == 1


def test_rdas_failure_writes_no_bundle(case, tmp_path):
    out = tmp_path / "o"
    assert rb.run(_argv("--out-dir", str(tmp_path / "w"), "--bundle-in", str(case["bundle"]),
                        "--bundle-out", str(out)), FakeRda(rc=3)) == 3
    assert not out.exists() or not any(out.iterdir())


@pytest.mark.parametrize("extra, words", [
    (("--bundle-in", "{bundle}", "--start", "2022-09-24T00:00:00Z"), "valid at"),
    (("--bundle-in", "{bundle}", "--init-nc", "{init}"), "--init-nc with --bundle-in"),
    (("--bundle-in", "{mpasout}"), "mpasout-form"),
    (("--bundle-in", "{bundle}", "--bundle-iau-window", "60"), "give --bundle-out"),
    (("--bundle-out", "{root}/o", "--grid-nc", "{grid}"), "needs --grid-nc and --init-nc"),
    (("--bundle-in", "{bundle}", "--bundle-out", "{root}/o", "--bundle-mesh-id", "x"), "keeps the input"),
    (("--bundle-in", "{bundle}", "--bundle-out", "{root}/o", "--bundle-iau-window", "-1"), "not a positive"),
    (("--bundle-in", "{bundle}", "--sta", "2022-09-24T00:00:00Z"), "--start in full"),
    (("--bundle-in", "{bundle}", "--init=x.nc"), "--init-nc in full"),
])
def test_refusals(case, tmp_path, capsys, extra, words):
    fill = {"bundle": case["bundle"], "init": case["init"], "mpasout": case["mpasout_bundle"], "grid": case["grid"],
            "root": tmp_path}
    fake = FakeRda()
    assert rb.run(_argv("--out-dir", str(tmp_path / "w"), *(e.format(**fill) for e in extra)), fake) == 2
    assert not fake.calls and words in capsys.readouterr().err


def test_the_regional_engines_are_refused(case, tmp_path, capsys):
    fake = FakeRda()
    argv = ["run", "--engine", "4dvar", "--area", "circle:50,8,250", "--out-dir", str(tmp_path),
            "--bundle-in", str(case["bundle"])]
    assert rb.run(argv, fake) == 2 and not fake.calls
    assert "--area global only" in capsys.readouterr().err


def test_a_non_empty_bundle_out_is_refused_before_rda_runs(case, tmp_path, capsys):
    out = tmp_path / "o"
    out.mkdir()
    (out / "x").write_text("")
    fake = FakeRda()
    assert rb.run(_argv("--out-dir", str(tmp_path / "w"), "--bundle-in", str(case["bundle"]),
                        "--bundle-out", str(out)), fake) == 2
    assert not fake.calls and "not empty" in capsys.readouterr().err


def test_only_a_run_with_bundle_flags_is_wrapped():
    assert rb.wants_bundle(["run", "--engine", "4dvar", "--bundle-out=x"])
    assert not rb.wants_bundle(["run", "--engine", "4dvar", "--area", "global"])
    assert not rb.wants_bundle(["doctor", "--bundle-out", "x"])


def test_the_front_door_routes_bundle_runs_through_the_wrapper(case, tmp_path, monkeypatch):
    pytest.importorskip("woof_rda")
    import woof_rda.cli

    from woof import components

    fake = FakeRda()
    monkeypatch.setattr(woof_rda.cli, "main", fake)
    out = tmp_path / "o"
    rc = components.dispatch_component(["rda", *_argv("--out-dir", str(tmp_path / "w"),
                                                       "--bundle-in", str(case["bundle"]), "--bundle-out", str(out))])
    assert rc == 0 and len(fake.calls) == 1 and (out / "manifest.json").is_file()


def test_a_failed_bundle_write_leaves_no_partial_bundle(case, tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"

    def broken(facts):
        Path(facts["bundle_out"]).mkdir(parents=True, exist_ok=True)
        (Path(facts["bundle_out"]) / "analysis.nc").write_text("partial")
        raise OSError("disk full")

    monkeypatch.setattr(rb, "write_bundle", broken)
    assert rb.run(_argv("--out-dir", str(tmp_path / "w"), "--bundle-in", str(case["bundle"]),
                        "--bundle-out", str(out)), FakeRda()) == 2
    assert not out.exists() and "disk full" in capsys.readouterr().err
