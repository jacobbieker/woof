"""woof.hex.var (H1): geometry, psi/chi, variable changes, analysis update and increment I/O.

The synthetic tests run everywhere.  The MPAS-JEDI 4.0.1 parity tests run when
``WOOF_MPASJEDI_H1_DATA`` names a directory holding ``x1.2562.invariant.nc``, the background
``mpasout.2018-04-15_00.00.00.nc`` and the ``states/`` that ``tools/mpasjedi_oracle/dump_h1.sh``
writes (pb: /mnt/NVME1/woof-work/mpasjedi/dumps/h1 plus the ctest Data/480km files).
"""
from __future__ import annotations

import filecmp
import os
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import increment_io as io
from woof.hex.var import psichi as pc
from woof.hex.var import varchange as vc
from woof.hex.var.geometry import HexVarGeometry

DOT_TOL = 1e-14
ORACLE_TOL = 1e-13
NLEV = 24


def _dot(a, b) -> float:
    if isinstance(a, dict):
        return sum(float(np.sum(a[k] * b[k])) for k in a)
    return float(np.sum(a * b))


def _dot_ok(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs))


@pytest.fixture(scope="module")
def geom() -> HexVarGeometry:
    from woof.hex.graded_mesh import graded_sphere_mesh

    mesh = graded_sphere_mesh(level=3, dtype=np.float64)
    lat, lon = mesh.arrays["latCell"], mesh.arrays["lonCell"]
    terrain = 1500.0 * np.maximum(0.0, np.cos(3 * lat) * np.sin(2 * lon))
    eta = np.linspace(0.0, 1.0, NLEV + 1) ** 1.3
    top = 22000.0
    zgrid = terrain[:, None] + eta[None, :] * (top - terrain[:, None])
    return HexVarGeometry.from_mesh(mesh, zgrid=zgrid)


@pytest.fixture(scope="module")
def background(geom) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    zmid = geom.zmid
    lat = geom["latCell"][:, None]
    p = 101325.0 * np.exp(-zmid / 7600.0) * (1.0 + 0.01 * np.cos(lat))
    temperature = np.maximum(288.0 - 0.0065 * zmid, 216.0) + 5.0 * np.cos(lat)
    theta = temperature * (vc.P0 / p) ** vc.KAPPA
    qv = 0.015 * np.exp(-zmid / 2200.0) * (1.0 + 0.3 * rng.random(zmid.shape))
    base = 101325.0 * np.exp(-zmid / 7500.0)
    f32 = lambda a: np.asarray(a, dtype=np.float32).astype(np.float64)  # noqa: E731  (file values)
    bg = {
        "theta": f32(theta), "qv": f32(qv), "pressure_base": f32(base), "pressure_p": f32(p - base),
        "rho": f32(p / (vc.RGAS * temperature * (1.0 + 1.61 * qv))),
        "surface_pressure": f32(101325.0 * (1.0 + 0.01 * np.cos(geom["latCell"]))),
        "u": f32(10.0 * rng.standard_normal((geom.n_edges, NLEV))),
        "uReconstructZonal": f32(10.0 * rng.standard_normal(zmid.shape)),
        "uReconstructMeridional": f32(10.0 * rng.standard_normal(zmid.shape)),
        "qc": f32(np.where(rng.random(zmid.shape) < 0.1, -1e-9, 1e-5 * rng.random(zmid.shape))),
    }
    return bg


def _random_increment(geom, rng, names=vc.ANALYSIS_VARIABLES) -> dict[str, np.ndarray]:
    return {n: rng.standard_normal(geom.n_cells if n in vc.SURFACE else (geom.n_cells, NLEV)) for n in names}


# ---------------------------------------------------------------------------------------------
# adjoints (dot tests)
# ---------------------------------------------------------------------------------------------
def test_psichi_steps_dot(geom):
    rng = np.random.default_rng(1)
    psi, chi = rng.standard_normal((2, geom.n_cells, NLEV))
    psi_v = rng.standard_normal((geom.n_vertices, NLEV))
    ue = rng.standard_normal((geom.n_edges, NLEV))
    u, v = rng.standard_normal((2, geom.n_cells, NLEV))
    assert _dot_ok(_dot(pc.step1(geom, psi), psi_v), _dot(psi, pc.step1_ad(geom, psi_v))) < DOT_TOL
    a_psi_v, a_chi = pc.step2_ad(geom, ue)
    assert _dot_ok(_dot(pc.step2(geom, psi_v, chi), ue), _dot(psi_v, a_psi_v) + _dot(chi, a_chi)) < DOT_TOL
    z, m = pc.step3(geom, ue)
    assert _dot_ok(_dot(z, u) + _dot(m, v), _dot(ue, pc.step3_ad(geom, u, v))) < DOT_TOL
    au, av = pc.uv_cell_to_edges_ad(geom, ue)
    assert _dot_ok(_dot(pc.uv_cell_to_edges(geom, u, v), ue), _dot(u, au) + _dot(v, av)) < DOT_TOL


@pytest.mark.parametrize("control", [
    (vc.PSI, vc.CHI, vc.T, vc.SH, vc.PS),
    (vc.PSI, vc.CHI, vc.T, vc.RH, vc.PS),
    (vc.UZ, vc.UM, vc.T, vc.RH, vc.PS),
    vc.ANALYSIS_VARIABLES,
])
def test_control2analysis_dot(geom, background, control):
    rng = np.random.default_rng(2)
    traj = vc.model_to_analysis(background)
    K = vc.Control2Analysis(geom, control, first_guess={vc.T: traj[vc.T], vc.P: traj[vc.P]})
    x = _random_increment(geom, rng, control)
    y = _random_increment(geom, rng)
    assert _dot_ok(_dot(K.multiply(x), y), _dot(x, K.multiply_ad(y))) < DOT_TOL


def test_balance_and_analysis_to_model_dot(geom, background):
    rng = np.random.default_rng(3)
    a2m = vc.AnalysisToModel(geom, background)
    assert a2m.sh_cut.any() and not a2m.sh_cut.all()       # the stratospheric humidity cut is exercised
    dt, dqv, ap, arho, ath = rng.standard_normal((5, geom.n_cells, NLEV))
    dps = rng.standard_normal(geom.n_cells)
    dp, drho, dth = a2m.balance.tl(dt, dqv, dps)
    at, aqv, aps = a2m.balance.ad(ap, arho, ath)
    assert _dot_ok(_dot(dp, ap) + _dot(drho, arho) + _dot(dth, ath),
                   _dot(dt, at) + _dot(dqv, aqv) + _dot(dps, aps)) < DOT_TOL
    dx = _random_increment(geom, rng)
    dm = a2m.tl(dx)
    ym = {k: rng.standard_normal(v.shape) for k, v in dm.items()}
    assert _dot_ok(_dot(dm, ym), _dot(dx, a2m.ad(ym))) < DOT_TOL


# ---------------------------------------------------------------------------------------------
# the analysis update
# ---------------------------------------------------------------------------------------------
def test_add_increment_is_the_tangent_linear_where_add_incr_is_linear(geom, background):
    rng = np.random.default_rng(4)
    dx = _random_increment(geom, rng)
    dx[vc.SH] *= 1e-5
    dm = vc.AnalysisToModel(geom, background).tl(dx)
    for mode in vc.MODES:
        a = vc.add_increment(geom, background, dx, mode=mode)
        for name in ("theta", "rho", "u", "surface_pressure", "uReconstructZonal"):
            scale = np.abs(dm[name]).max()
            rounding = 2 * np.finfo(float).eps * (np.abs(background[name]).max() + scale)
            assert np.abs((a[name] - background[name]) - dm[name]).max() <= rounding, (mode, name)


def test_zero_increment_and_modes(geom, background):
    zero = {n: np.zeros(geom.n_cells if n in vc.SURFACE else (geom.n_cells, NLEV)) for n in vc.ANALYSIS_VARIABLES}
    a = vc.add_increment(geom, background, zero)
    for name, value in a.items():
        assert np.array_equal(value, background[name]), name
    exact = vc.add_increment(geom, background, zero, mode="exact")
    assert not np.array_equal(exact["qv"], background["qv"])          # MPAS-JEDI's w -> q -> w round trip
    assert np.abs(exact["qv"] - background["qv"]).max() < 1e-15
    assert exact["qc"].min() == 0.0 and background["qc"].min() < 0.0   # posdef on fields it did not analyse
    assert "qc" not in a


def test_humidity_cut(geom, background):
    dx = {vc.SH: np.full((geom.n_cells, NLEV), 1e-4)}
    a2m = vc.AnalysisToModel(geom, background)
    a = vc.add_increment(geom, background, dx)
    assert np.array_equal(a["qv"][a2m.sh_cut], background["qv"][a2m.sh_cut])
    assert np.all(a["qv"][~a2m.sh_cut] > background["qv"][~a2m.sh_cut])


def test_refusals(geom, background):
    with pytest.raises(vc.VarChangeRefusal):
        vc.Control2Analysis(geom, (vc.T, vc.RH))
    with pytest.raises(vc.VarChangeRefusal):
        vc.Control2Analysis(geom, (vc.PSI, vc.T))
    K = vc.Control2Analysis(geom, (vc.PSI, vc.CHI, vc.T))
    y = _random_increment(geom, np.random.default_rng(5))
    with pytest.raises(vc.VarChangeRefusal):
        K.multiply_inverse(y)
    dummy = vc.Control2Analysis(geom, (vc.PSI, vc.CHI, vc.T), mode="exact").multiply_inverse(y)
    assert np.array_equal(dummy[vc.PSI], y[vc.UZ])
    with pytest.raises(vc.VarChangeRefusal):
        vc.add_increment(geom, background, y, mode="loose")


# ---------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------
def _write_background(path: Path, geom, background) -> None:
    from netCDF4 import Dataset

    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        for dim, n in (("nCells", geom.n_cells), ("nEdges", geom.n_edges), ("nVertLevels", NLEV)):
            ds.createDimension(dim, n)
        xtime = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        xtime[0] = np.array(list("2018-04-15_00:00:00".ljust(64)), dtype="S1")
        for name, value in background.items():
            entity = "nEdges" if name == "u" else "nCells"
            dims = ("Time", entity) if value.ndim == 1 else ("Time", entity, "nVertLevels")
            ds.createVariable(name, "f4", dims)[0] = value.astype(np.float32)


def test_files_zero_increment_is_byte_identical(tmp_path, geom, background):
    bg_path = tmp_path / "bg.nc"
    _write_background(bg_path, geom, background)
    zero = {n: np.zeros(geom.n_cells if n in vc.SURFACE else (geom.n_cells, NLEV)) for n in vc.ANALYSIS_VARIABLES}
    io.write_analysis_increment(tmp_path / "dx0.nc", zero)
    receipt = io.update_files(geom, bg_path, tmp_path / "dx0.nc", tmp_path / "an0.nc")
    assert receipt["rewritten"] == []
    assert filecmp.cmp(bg_path, tmp_path / "an0.nc", shallow=False)

    rng = np.random.default_rng(6)
    dx = _random_increment(geom, rng)
    dx[vc.SH] *= 1e-5
    io.write_analysis_increment(tmp_path / "dx.nc", dx)
    assert all(np.array_equal(v, dx[k]) for k, v in io.read_analysis_increment(tmp_path / "dx.nc").items())
    receipt = io.update_files(geom, bg_path, tmp_path / "dx.nc", tmp_path / "an.nc", increment_out=tmp_path / "inc.nc")
    assert {"theta", "rho", "qv", "u"} <= set(receipt["rewritten"])
    assert receipt["increment"]["exact_background_all"]
    from woof.hex.analysis_bundle import read_increment

    inc = read_increment(tmp_path / "inc.nc", n_cells=geom.n_cells, n_edges=geom.n_edges, n_levels=NLEV)
    assert {"u_amb", "rho_amb", "theta_amb", "qv_amb"} <= set(inc)


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (x1.2562, tools/mpasjedi_oracle/dump_h1.sh)
# ---------------------------------------------------------------------------------------------
ORACLE = os.environ.get("WOOF_MPASJEDI_H1_DATA")
oracle = pytest.mark.skipif(not ORACLE, reason="WOOF_MPASJEDI_H1_DATA is not set (MPAS-JEDI H1 dumps)")
STAMP = "2018-04-15_00.00.00"


@pytest.fixture(scope="module")
def x1():
    root = Path(ORACLE)
    geom = HexVarGeometry.from_mpas_file(root / "x1.2562.invariant.nc")
    background = io.read_background(root / f"mpasout.{STAMP}.nc")
    return root, geom, background


def _rel(a, ref) -> float:
    scale = np.abs(ref).max()
    return float(np.abs(a - ref).max() / scale) if scale else float(np.abs(a).max())


@oracle
def test_oracle_runtime_tables(x1):
    """The invariant file stores edgeNormalVectors and coeffs_reconstruct as zeros; MPAS recomputes
    them at start-up, and so does the geometry (the Dirac gates check the result)."""

    _, geom, _ = x1
    n = geom.edge_normal_vectors
    r = np.stack([geom["xEdge"], geom["yEdge"], geom["zEdge"]], axis=1)
    assert np.abs(np.linalg.norm(n, axis=1) - 1.0).max() < 1e-14
    assert np.abs(np.sum(n * r, axis=1)).max() < 1e-5 * np.abs(r).max()  # cell-to-cell chords of float32 points
    assert np.isfinite(geom.coeffs_reconstruct).all() and np.abs(geom.coeffs_reconstruct).max() > 0


@oracle
@pytest.mark.parametrize("case,control,var", [
    ("c2a_psichi_u", (vc.PSI, vc.CHI, vc.T, vc.SH, vc.PS), vc.UZ),
    ("c2a_psichi_v", (vc.PSI, vc.CHI, vc.T, vc.SH, vc.PS), vc.UM),
    ("c2a_psichi_rh", (vc.PSI, vc.CHI, vc.T, vc.RH, vc.PS), vc.SH),
    ("c2a_uv_rh", (vc.UZ, vc.UM, vc.T, vc.RH, vc.PS), vc.SH),
])
def test_oracle_dirac(x1, case, control, var):
    """K K^T delta against MPAS-JEDI's Dirac (B = Control2Analysis . I . Control2Analysis^T)."""

    root, geom, background = x1
    traj = vc.model_to_analysis(background)
    delta = io.read_analysis_increment(root / "states" / f"mpas.h1_dirac_id_MPASstatic.{STAMP}.nc")
    K = vc.Control2Analysis(geom, control, first_guess={vc.T: traj[vc.T], vc.P: traj[vc.P]})
    x = {k: np.zeros_like(v) for k, v in delta.items()}
    x[var] = delta[vc.UZ]                                     # dirac_id puts the 22 deltas in u
    ours = K.multiply(K.multiply_ad(x))
    ref = io.read_analysis_increment(root / "states" / f"mpas.h1_dirac_{case}_MPASstatic.{STAMP}.nc")
    assert np.abs(ref[var]).max() > 0
    for name in ref:
        assert _rel(ours[name], ref[name]) < ORACLE_TOL, name
    y = {k: np.random.default_rng(8).standard_normal(v.shape) for k, v in delta.items()}
    xc = {k: np.random.default_rng(9).standard_normal(v.shape) for k, v in K.multiply_ad(y).items()}
    assert _dot_ok(_dot(K.multiply(xc), y), _dot(xc, K.multiply_ad(y))) < DOT_TOL


@oracle
def test_oracle_add_incr(x1):
    """add_increment(background, MPAS-JEDI's increment) against the analysis MPAS-JEDI wrote."""

    root, geom, background = x1
    dx = io.read_analysis_increment(root / "states" / f"mpas.h1_3dvar_bumpcov.inc.{STAMP}.nc")
    names = ("theta", "rho", "qv", "u", "pressure_p", "surface_pressure", "uReconstructZonal",
             "uReconstructMeridional")
    ref = io.read_fields(root / "states" / f"mpas.h1_3dvar_bumpcov.{STAMP}.nc", names)
    for mode in vc.MODES:
        ours = vc.add_increment(geom, background, dx, mode=mode)
        for name in names:
            increment = ref[name] - background[name]
            assert np.abs(increment).max() > 0, name
            assert _rel(ours[name] - background[name], increment) < ORACLE_TOL, (mode, name)
    a2m = vc.AnalysisToModel(geom, background)
    rng = np.random.default_rng(10)
    dm = a2m.tl(dx)
    ym = {k: rng.standard_normal(v.shape) for k, v in dm.items()}
    assert _dot_ok(_dot(dm, ym), _dot(dx, a2m.ad(ym))) < DOT_TOL


def test_review_contracts(tmp_path, geom, background):
    """Overlapping controls are refused; partial increments round-trip; the background is never
    overwritten in place; a -0.0 background survives a zero increment; planar winds are x/y."""

    fg = {vc.T: np.full((geom.n_cells, NLEV), 280.0), vc.P: np.full((geom.n_cells, NLEV), 8e4)}
    with pytest.raises(vc.VarChangeRefusal):
        vc.Control2Analysis(geom, (vc.SH, vc.RH), first_guess=fg)
    with pytest.raises(vc.VarChangeRefusal):
        vc.Control2Analysis(geom, (vc.PSI, vc.CHI, vc.UZ))

    bg = dict(background)
    bg["uReconstructZonal"] = bg["uReconstructZonal"].copy()
    bg["uReconstructZonal"][0, 0] = -0.0
    bg_path = tmp_path / "bg.nc"
    _write_background(bg_path, geom, bg)
    dt = {vc.T: np.random.default_rng(11).standard_normal((geom.n_cells, NLEV))}
    io.write_analysis_increment(tmp_path / "dt.nc", dt)
    assert set(io.read_analysis_increment(tmp_path / "dt.nc")) == {vc.T}
    receipt = io.update_files(geom, bg_path, tmp_path / "dt.nc", tmp_path / "an.nc")
    assert "uReconstructZonal" not in receipt["rewritten"] and "theta" in receipt["rewritten"]
    with pytest.raises(io.IncrementIORefusal):
        io.update_files(geom, bg_path, tmp_path / "dt.nc", bg_path)

    planar = HexVarGeometry(arrays=geom.arrays, on_a_sphere=False)
    east, north = pc._east_north(planar)
    assert np.array_equal(east[:, 0], np.ones(geom.n_cells)) and np.array_equal(north[:, 1], np.ones(geom.n_cells))
