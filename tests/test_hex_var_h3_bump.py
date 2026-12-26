"""woof.hex.var (H3) with the bump opt-in: BUMP NICAS and VerticalBalance, and hex 3D-Var with
SABER's B against MPAS-JEDI 4.0.1.

The BUMP readers are the ``bump`` opt-in (``optional/bump``, CeCILL-C), so this module runs only
with ``WOOF_ENABLE_BUMP=1`` in a source checkout; tests/test_hex_var_h3.py holds what runs
without it.  The synthetic tests then run everywhere.  The MPAS-JEDI 4.0.1 parity tests run when
``WOOF_MPASJEDI_H3_DATA`` names a directory holding ``x1.2562.invariant.nc``, the background
``mpasout.2018-04-15_00.00.00.nc``, the ctest IODA files under ``obs/``
(``sondes_obs_2018041500_m.nc4``, ``gnssro_obs_2018041500_s.nc4``, ``sfc_obs_2018041500_m.nc4``),
the ctest BUMP files under ``bump/`` (``mpas_bumpcov_nicas_local_000001-000001.nc``,
``mpas.stddev.2018-04-15_00.00.00.nc``) and what ``tools/mpasjedi_oracle/dump_h3.sh`` writes
under ``h3/`` (``states/``, ``bump/`` and ``h3_3dvar.run.ref``).  On pb:
/mnt/NVME1/woof-work/mpasjedi/dumps/h3.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from woof import optin
from woof.hex.var import bmatrix as bm
from woof.hex.var import varchange as vc

if optin.unavailable_reason("bump") is not None:
    pytest.skip(optin.unavailable_reason("bump"), allow_module_level=True)
_bump = optin.load("bump")
Com, Linop, NicasCorrelation = _bump.Com, _bump.Linop, _bump.NicasCorrelation
VerticalBalance, c2_to_c0_nearest = _bump.VerticalBalance, _bump.c2_to_c0_nearest

DIRAC_TOL = 1e-12
J0_TOL = 1e-12
J_TOL = 1e-10
INC_TOL = 1e-10


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale > 0 else float(np.abs(a).max())


def _dot(a, b) -> float:
    return sum(float(np.sum(a[k] * b[k])) for k in a)


# ---------------------------------------------------------------------------------------------
# synthetic
# ---------------------------------------------------------------------------------------------
def _linop(rng, n_src, n_dst, n_s, nvec=0) -> Linop:
    row = np.sort(rng.integers(0, n_dst, n_s))
    col = rng.integers(0, n_src, n_s)
    if nvec:
        return Linop(row, col, None, rng.standard_normal((nvec, n_s)), n_src, n_dst)
    return Linop(row, col, rng.standard_normal(n_s), None, n_src, n_dst)


def test_linop_adjoints():
    rng = np.random.default_rng(1)
    op = _linop(rng, 40, 30, 200)
    x, y = rng.standard_normal(40), rng.standard_normal(30)
    lhs, rhs = float(op.apply(x) @ y), float(x @ op.apply_ad(y))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)
    vop = _linop(rng, 6, 5, 25, nvec=7)
    X, Y = rng.standard_normal((7, 6)), rng.standard_normal((7, 5))
    lhs, rhs = float(np.sum(vop.apply_vec(X) * Y)), float(np.sum(X * vop.apply_vec_ad(Y)))
    assert abs(lhs - rhs) <= 1e-13 * abs(lhs)
    # operator order: entries for one row are summed in file order
    one = Linop(np.array([0, 0, 0]), np.array([0, 1, 2]), np.array([1.0, 1e-16, -1.0]), None, 3, 1)
    assert one.apply(np.array([1.0, 1.0, 1.0]))[0] == (1.0 + 1e-16) - 1.0


def test_com_one_task():
    com = Com(own_to_ext=np.array([2, 0, 1]), own_to_red=np.array([0, 1, 2]), nred=3, next=4)
    ext = com.ext(np.array([1.0, 2.0, 3.0]))
    assert ext.tolist() == [2.0, 3.0, 1.0, 0.0]
    assert com.red(ext).tolist() == [1.0, 2.0, 3.0]


def test_bump_layout_round_trip():
    f = np.arange(12.0).reshape(4, 3)
    b = NicasCorrelation.to_bump(f)
    assert b[:, 0].tolist() == f[:, -1].tolist()
    assert np.array_equal(NicasCorrelation.from_bump(b, f), f)
    s = np.arange(4.0)
    assert np.array_equal(NicasCorrelation.from_bump(NicasCorrelation.to_bump(s), s), s)


def _vbal(rng, ncell=9, nlev=4) -> VerticalBalance:
    v = VerticalBalance.__new__(VerticalBalance)
    v.col = rng.integers(0, 3, ncell)
    v.order = ["T", "ps", "q", "u", "v"]
    v.reg = {(b, u): rng.standard_normal((nlev, nlev, 3)) for b, u in (("q", "T"), ("u", "T"), ("v", "u"))}
    v.blocks = [("q", "T"), ("u", "T"), ("v", "u")]
    return v


def test_vbal_inverse_and_adjoints():
    rng = np.random.default_rng(4)
    v = _vbal(rng)
    x = {n: rng.standard_normal((9, 4)) for n in v.order}
    y = {n: rng.standard_normal((9, 4)) for n in v.order}
    for n in v.order:
        assert _rel(v.apply_inv(v.apply(x))[n], x[n]) < 1e-12
        assert _rel(v.apply(v.apply_inv(x))[n], x[n]) < 1e-12
    assert abs(_dot(v.apply(x), y) - _dot(x, v.apply_ad(y))) < 1e-12 * abs(_dot(v.apply(x), y))
    assert abs(_dot(v.apply_inv(x), y) - _dot(x, v.apply_inv_ad(y))) < 1e-12 * abs(_dot(x, y)) + 1e-12
    for n in v.order:
        assert _rel(v.apply_inv_ad(v.apply_ad(x))[n], x[n]) < 1e-12


def test_nearest_c2():
    lon = np.radians([0.0, 90.0, 180.0])
    lat = np.zeros(3)
    assert c2_to_c0_nearest(lon, lat, np.radians([10.0, 100.0, -170.0, 45.0]), np.zeros(4)).tolist() == [0, 1, 2, 0]


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity
# ---------------------------------------------------------------------------------------------
DATA = os.environ.get("WOOF_MPASJEDI_H3_DATA")
needs_data = pytest.mark.skipif(not DATA, reason="WOOF_MPASJEDI_H3_DATA is not set (MPAS-JEDI 4.0.1 H3 dumps)")
ORACLE = Path(__file__).resolve().parents[1] / "tools" / "mpasjedi_oracle" / "h3"
DATE = "2018-04-15_00.00.00"
WINDOW = ("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z")


@pytest.fixture(scope="module")
def data() -> Path:
    return Path(DATA)


@pytest.fixture(scope="module")
def mesh(data):
    from netCDF4 import Dataset

    with Dataset(data / "x1.2562.invariant.nc") as ds:
        return (np.asarray(ds.variables["lonCell"][:], np.float64), np.asarray(ds.variables["latCell"][:], np.float64))


@pytest.fixture(scope="module")
def stddev(data):
    from woof.hex.var.increment_io import read_analysis_increment

    return read_analysis_increment(data / "bump" / f"mpas.stddev.{DATE}.nc")


def _dirac(mesh, name: str) -> tuple[np.ndarray, str, int]:
    import yaml

    d = yaml.safe_load((ORACLE / f"{name}.yaml").read_text())["dirac"]
    lon, lat = mesh
    cells = c2_to_c0_nearest(lon, lat, np.radians(d["dirLons"]), np.radians(d["dirLats"]))
    return np.unique(cells), d["dirvar"], int(d["ildir"]) - 1


def _ref(data, name):
    from woof.hex.var.increment_io import read_analysis_increment

    return read_analysis_increment(data / "h3" / "states" / f"mpas.{name}_SABER.{DATE}.nc")


def _apply_dirac(B, stddev, cells, var, lev):
    dx = {n: np.zeros_like(stddev[n]) for n in stddev}
    if dx[var].ndim == 1:
        dx[var][cells] = 1.0
    else:
        dx[var][cells, lev] = 1.0
    return B.multiply(dx)


@needs_data
@pytest.mark.parametrize("tag", ["t", "q", "u", "v", "ps"])
def test_dirac_bumpcov(data, mesh, stddev, tag):
    B = bm.NicasB.from_files(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                             data / "bump" / f"mpas.stddev.{DATE}.nc")
    cells, var, lev = _dirac(mesh, f"dirac_bumpcov_{tag}")
    out = _apply_dirac(B, stddev, cells, var, lev)
    ref = _ref(data, f"h3_dirac_bumpcov_{tag}")
    for n in out:
        assert _rel(out[n], ref[n]) <= DIRAC_TOL, n


@needs_data
@pytest.mark.parametrize("tag", ["t", "u"])
def test_dirac_vbal(data, mesh, stddev, tag):
    lon, lat = mesh
    vb = VerticalBalance(data / "h3" / "bump" / "mpas_h3_vbal_sampling_local_000001-000001.nc",
                         data / "h3" / "bump" / "mpas_h3_vbal_vbal_local_000001-000001.nc", lon, lat,
                         [(vc.SH, vc.T), (vc.UZ, vc.T), (vc.UM, vc.UZ)])
    # the oracle YAML lists [BUMP_VerticalBalance, StdDev]: B = Sigma K C K^T Sigma
    B = bm.NicasB.from_files(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                             data / "bump" / f"mpas.stddev.{DATE}.nc", vbal=vb, vbal_outside=False)
    cells, var, lev = _dirac(mesh, f"dirac_vbal_{tag}")
    out = _apply_dirac(B, stddev, cells, var, lev)
    ref = _ref(data, f"h3_dirac_vbal_{tag}")
    for n in out:
        assert _rel(out[n], ref[n]) <= DIRAC_TOL, n


@needs_data
def test_nicas_adjoint(data):
    C = NicasCorrelation(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc")
    rng = np.random.default_rng(6)
    for name, blk in C.blocks.items():
        cv = rng.standard_normal(blk.nsa)
        f = rng.standard_normal((blk.nc0a, blk.nl0))
        lhs, rhs = float(np.sum(blk.sqrt(cv) * f)), float(cv @ blk.sqrt_ad(f))
        assert abs(lhs - rhs) <= 1e-12 * abs(lhs), name


def _oracle_log(data) -> dict:
    text = (data / "h3" / "h3_3dvar.run.ref").read_text()
    num = r"([-+0-9.eE]+)"
    return {"j": [float(x) for x in re.findall(r"Nonlinear J = " + num, text)],
            "jb": [float(x) for x in re.findall(r"Nonlinear Jb = " + num, text)],
            "jo": re.findall(r"Nonlinear Jo\((\w+)\) = " + num + r", nobs = (\d+)", text)}


@pytest.fixture(scope="module")
def threedvar(data):
    from woof.hex.var import increment_io as io
    from woof.hex.var import ioda
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.obs import ObsSpaceConfig
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, HexThreeDVar

    geom = HexVarGeometry.from_mpas_file(data / "x1.2562.invariant.nc")
    bg = io.read_fields(data / f"mpasout.{DATE}.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    obs = data / "obs"
    spaces = [
        ObsSpaceConfig(ioda.read_obs_space(obs / "sondes_obs_2018041500_m.nc4", *WINDOW, name="Radiosonde"),
                       ["airTemperature", "windEastward", "windNorthward", "specificHumidity"],
                       {"name": "VertInterp"}),
        ObsSpaceConfig(ioda.read_obs_space(obs / "gnssro_obs_2018041500_s.nc4", *WINDOW, name="GnssroRefNCEP"),
                       ["atmosphericRefractivity"], {"name": "GnssroRefNCEP", "obs options": {"use_compress": 0}}),
        ObsSpaceConfig(ioda.read_obs_space(obs / "sfc_obs_2018041500_m.nc4", *WINDOW, name="SfcCorrected"),
                       ["stationPressure"], {"name": "SfcCorrected", "correction scheme to use": "UKMO"},
                       {"name": "Identity"}),
    ]
    B = bm.NicasB.from_files(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                             data / "bump" / f"mpas.stddev.{DATE}.nc")
    return HexThreeDVar(geom, bg, B, spaces, mode="exact").run((10, 10), tolerance=1e-10)


@needs_data
def test_3dvar_costs(data, threedvar):
    ref = _oracle_log(data)
    evs = [lp.evaluation for lp in threedvar.loops] + [threedvar.final]
    assert len(ref["j"]) == len(evs) == 3
    assert abs(evs[0].j - ref["j"][0]) <= J0_TOL * abs(ref["j"][0])
    for ev, j, jb in zip(evs, ref["j"], ref["jb"]):
        assert abs(ev.j - j) <= J_TOL * abs(j)
        assert abs(ev.jb - jb) <= J_TOL * abs(j)
    for k, ev in enumerate(evs):
        for name, jo, nobs in ref["jo"][3 * k:3 * k + 3]:
            assert ev.nobs[name] == int(nobs)
            assert abs(ev.jo[name] - float(jo)) <= J_TOL * abs(float(jo)), name
    # the same number of DRPCG iterations (ninner 10 each, no early stop in the oracle)
    assert [lp.solve.iterations for lp in threedvar.loops] == [10, 10]


@needs_data
def test_3dvar_increments_and_analysis(data, threedvar):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    states = data / "h3" / "states"
    for k, lp in enumerate(threedvar.loops):
        ref = read_analysis_increment(states / f"mpas.h3_3dvar.inc{k + 1}.{DATE}.nc")
        for n, v in lp.dx.items():
            assert _rel(v, ref[n]) <= INC_TOL, (k, n)
    with Dataset(states / f"mpas.h3_3dvar.{DATE}.nc") as ds:
        for n, v in analysis_fields(threedvar.state).items():
            if n in ds.variables:
                ref = np.asarray(ds.variables[n][0], np.float64)
                assert _rel(np.asarray(v).reshape(ref.shape), ref) <= INC_TOL, n


@needs_data
def test_var_door_end_to_end(data, tmp_path):
    from woof.hex.cli import main

    cfg = tmp_path / "h3var.yaml"
    cfg.write_text(f"""
window: {{begin: '{WINDOW[0]}', end: '{WINDOW[1]}'}}
geometry: {data / 'x1.2562.invariant.nc'}
background: {data / f'mpasout.{DATE}.nc'}
mode: exact
covariance:
  kind: nicas
  nicas: {data / 'bump' / 'mpas_bumpcov_nicas_local_000001-000001.nc'}
  stddev: {data / 'bump' / f'mpas.stddev.{DATE}.nc'}
observations:
- name: Radiosonde
  file: {data / 'obs' / 'sondes_obs_2018041500_m.nc4'}
  simulated variables: [airTemperature, windEastward, windNorthward, specificHumidity]
  obs operator: {{name: VertInterp}}
- name: GnssroRefNCEP
  file: {data / 'obs' / 'gnssro_obs_2018041500_s.nc4'}
  simulated variables: [atmosphericRefractivity]
  obs operator: {{name: GnssroRefNCEP, obs options: {{use_compress: 0}}}}
- name: SfcCorrected
  file: {data / 'obs' / 'sfc_obs_2018041500_m.nc4'}
  simulated variables: [stationPressure]
  obs operator: {{name: SfcCorrected, correction scheme to use: UKMO}}
  linear obs operator: {{name: Identity}}
outer loops:
- {{ninner: 10, gradient norm reduction: 1e-10}}
- {{ninner: 10, gradient norm reduction: 1e-10}}
""", encoding="utf-8")
    out, bundle = tmp_path / "out", tmp_path / "bundle"
    assert main(["var", str(cfg), "--out", str(out), "--bundle", str(bundle)]) == 0
    receipt = json.loads((out / "receipt.json").read_text())
    ref = _oracle_log(data)
    assert abs(receipt["final"]["j"] - ref["j"][-1]) <= J_TOL * abs(ref["j"][-1])
    assert (out / "increment.loop1.nc").is_file() and (out / "increment.loop2.nc").is_file()
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["analysis"]["recipe_id"] == "hex-3dvar" and manifest["analysis"]["form"] == "mpasout"
