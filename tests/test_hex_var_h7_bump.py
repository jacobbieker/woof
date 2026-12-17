"""woof.hex.var (H7) with the bump opt-in: BUMP NICAS localisation (``duplicated``) and hex 3DEnVar
against MPAS-JEDI 4.0.1.

The BUMP readers are the ``bump`` opt-in (``optional/bump``, CeCILL-C), so this module runs only
with ``WOOF_ENABLE_BUMP=1`` in a source checkout; tests/test_hex_var_h7.py holds what runs without
it.  The synthetic tests then run everywhere.  The parity tests run when ``WOOF_MPASJEDI_H7_DATA``
names a directory holding ``x1.2562.invariant.nc``, the ctest backgrounds ``mpasout.<date>.nc``,
the ensemble ``ens/mem0{1..5}/EnsForCov.<date>.nc``, the ctest IODA files under ``obs/``, the BUMP
files under ``bump/`` (``mpas_bumploc_nicas_local_000001-000001.nc``) and what
``tools/mpasjedi_oracle/dump_h7.sh`` writes under ``h7/`` (pb:
/mnt/NVME2/woof-work/scratch/hexvarb/h7data).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from woof import optin
from woof.hex.var import ensemble as ens
from woof.hex.var import varchange as vc

if optin.unavailable_reason("bump") is not None:
    pytest.skip(optin.unavailable_reason("bump"), allow_module_level=True)
_bump = optin.load("bump")

DATE = "2018-04-15_00.00.00"
WINDOW = ("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z")
FILES = {"Radiosonde": "sondes_obs_2018041500_m.nc4", "GnssroRefNCEP": "gnssro_obs_2018041500_s.nc4",
         "SfcCorrected": "sfc_obs_2018041500_m.nc4", "Satwind": "satwind_obs_2018041500_m.nc4"}
TAGS = {"Radiosonde": "sondes", "GnssroRefNCEP": "gnssroref", "SfcCorrected": "sfc", "Satwind": "satwind"}
H7_DATA = os.environ.get("WOOF_MPASJEDI_H7_DATA")


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = np.abs(b).max()
    return float(np.abs(a - b).max() / scale) if scale > 0 else float(np.abs(a).max())


class _Block:
    """A stand-in NICAS component: U a random (nc0a * nl0, ns) matrix in BUMP layout."""

    def __init__(self, nc0a, nl0, ns, rng):
        self.nc0a, self.nl0, self.nsa = nc0a, nl0, ns
        self.u = rng.standard_normal((nc0a * nl0, ns))

    def sqrt(self, cv):
        return (self.u @ cv).reshape(self.nc0a, self.nl0)

    def sqrt_ad(self, fld):
        return self.u.T @ fld.reshape(-1)


def test_duplicated_nicas_couples_the_variables():
    rng = np.random.default_rng(1)
    nc, nl = 7, 4
    dup = object.__new__(_bump.DuplicatedNicas)
    dup.variables = vc.ANALYSIS_VARIABLES
    dup.block = _Block(nc, nl, 9, rng)
    x = {v: rng.standard_normal(nc if v in vc.SURFACE else (nc, nl)) for v in vc.ANALYSIS_VARIABLES}
    # U^T sums the variables in BUMP layout (top level first; the surface field on the bottom level)
    fld = sum(x[v][:, ::-1] for v in vc.ANALYSIS_VARIABLES if v not in vc.SURFACE)
    fld[:, nl - 1] += x[vc.PS]
    assert np.allclose(dup.sqrt_ad(x), dup.block.u.T @ fld.ravel(), rtol=1e-13)
    cx = dup.multiply(x)
    full = (dup.block.u @ dup.block.sqrt_ad(fld)).reshape(nc, nl)
    for v in vc.ANALYSIS_VARIABLES:
        want = full[:, nl - 1] if v in vc.SURFACE else full[:, ::-1]
        assert np.allclose(cx[v], want, rtol=1e-13), v
    y = {v: rng.standard_normal(np.shape(a)) for v, a in x.items()}
    cy = dup.multiply(y)
    d1 = sum(float(np.dot(cx[v].ravel(), y[v].ravel())) for v in x)
    d2 = sum(float(np.dot(x[v].ravel(), cy[v].ravel())) for v in x)
    assert abs(d1 - d2) <= 1e-12 * abs(d1)


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (the 3denvar_bumploc ctest)
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def oracle() -> Path:
    if not H7_DATA:
        pytest.skip("WOOF_MPASJEDI_H7_DATA is not set")
    return Path(H7_DATA)


def _spaces(lane: str, data: Path):
    import yaml

    from woof.hex.var import ioda
    from woof.hex.var.obs import ObsSpaceConfig

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / f"tools/mpasjedi_oracle/h7/{lane}_h7.yaml").read_text())
    out = []
    for o in cfg["cost function"]["observations"]["observers"]:
        name = o["obs space"]["name"]
        space = ioda.read_obs_space(data / "obs" / FILES[name], *WINDOW, name=name)
        op = {k: v for k, v in o["obs operator"].items() if k != "observation alias file"}
        lin = o.get("linear obs operator")
        lin = {k: v for k, v in lin.items() if k != "observation alias file"} if lin else None
        out.append(ObsSpaceConfig(space, o["obs space"]["simulated variables"], op, lin,
                                  filters=o.get("obs filters") or []))
    return out


def _members(data: Path, date: str) -> list[dict[str, np.ndarray]]:
    return [ens.read_member(data / "ens" / f"mem{m:02d}" / f"EnsForCov.{date}.nc") for m in range(1, 6)]


def _localization(data: Path) -> ens.NicasLocalization:
    return ens.NicasLocalization.from_file(data / "bump" / "mpas_bumploc_nicas_local_000001-000001.nc")


@pytest.fixture(scope="module")
def run3d(oracle):
    from woof.hex.var import increment_io as io
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, HexThreeDVar

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bg = io.read_fields(oracle / f"mpasout.{DATE}.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    spaces = _spaces("3denvar", oracle)
    B = ens.EnsembleB(_members(oracle, DATE), _localization(oracle))
    var = HexThreeDVar(geom, bg, B, spaces, mode="exact")
    return spaces, var.run((10, 10), tolerance=1e-10), var.xb


def _jo_log(path: Path, nspaces: int):
    num = r"([-+0-9.eE]+)"
    text = path.read_text()
    rows = re.findall(r"Nonlinear Jo\((\w+)\) = " + num + r", nobs = (\d+)", text)
    jb = [float(v) for v in re.findall(r"Nonlinear Jb = " + num, text)]
    j = [float(v) for v in re.findall(r"Nonlinear J = " + num, text)]
    return [({n: (float(a), int(k)) for n, a, k in rows[i:i + nspaces]}, jb[i // nspaces], j[i // nspaces])
            for i in range(0, len(rows), nspaces)]


def test_3denvar_costs(oracle, run3d):
    spaces, res, _xb = run3d
    ref = _jo_log(oracle / "h7" / "h7_3denvar.run.ref", len(spaces))
    ours = [lp.evaluation for lp in res.loops] + [res.final]
    assert len(ref) == len(ours) == 3
    for (r, jb, j), e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e.nobs[name] == nobs, name
            assert abs(e.jo[name] - jo) <= 1e-10 * max(1.0, abs(jo)), (name, e.jo[name], jo)
        assert abs(e.jb - jb) <= 1e-10 * max(1e-6, abs(jb)), (e.jb, jb)
        assert abs(e.j - j) <= 1e-10 * abs(j), (e.j, j)
    # the first outer loop's J0 to 1e-12
    assert abs(ours[0].j - ref[0][2]) <= 1e-12 * abs(ref[0][2])


def test_3denvar_qc_flags(oracle, run3d):
    from netCDF4 import Dataset

    spaces, res, _xb = run3d
    for sp, qc in zip(spaces, res.qc):
        with Dataset(oracle / "h7" / "os" / f"obsout_h7_3denvar_{TAGS[sp.obs.name]}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sp.simulated):
                assert np.array_equal(qc.flags[:, j], np.asarray(ds[f"EffectiveQC{len(res.loops)}"][v][:])), \
                    (sp.obs.name, v)


def test_3denvar_increments_and_analysis(oracle, run3d):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    _spaces_, res, xb = run3d
    states = oracle / "h7" / "states"
    for k, lp in enumerate(res.loops):
        ref = read_analysis_increment(states / f"mpas.h7_3denvar.inc{k + 1}.{DATE}.nc")
        for n, v in lp.dx.items():
            assert _rel(v, ref[n]) <= 1e-10, (k, n)
    # the total increment is the analysis minus the background (after add_incr's humidity cut)
    total = read_analysis_increment(states / f"mpas.h7_3denvar.inc.{DATE}.nc")
    for n in total:
        assert _rel(res.state[n] - xb[n], total[n]) <= 1e-10, n
    with Dataset(states / f"mpas.h7_3denvar.{DATE}.nc") as ds:
        for name, v in analysis_fields(res.state).items():
            if name in ds.variables:
                assert _rel(v, np.asarray(ds[name][0], dtype=np.float64)) <= 1e-12, name


# ---------------------------------------------------------------------------------------------
# MPAS-JEDI 4.0.1 parity (the 4denvar_bumploc ctest): 3 slots of PT3H
# ---------------------------------------------------------------------------------------------
DATES4D = ("2018-04-14_21.00.00", "2018-04-15_00.00.00", "2018-04-15_03.00.00")


def _members4d(data: Path) -> list[list[dict[str, np.ndarray]]]:
    return [[ens.read_member(data / "ens" / f"mem{m:02d}" / f"EnsForCov.{d}.nc") for d in DATES4D]
            for m in range(1, 6)]


@pytest.fixture(scope="module")
def run4d(oracle):
    from woof.hex.var import increment_io as io
    from woof.hex.var.envar import HexEnVar4D
    from woof.hex.var.fgat import Slots
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.threedvar import BACKGROUND_FIELDS

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bgs = [io.read_fields(oracle / f"mpasout.{d}.nc", BACKGROUND_FIELDS, optional=("u10", "v10")) for d in DATES4D]
    spaces = _spaces("4denvar", oracle)
    B = ens.EnsembleB(_members4d(oracle), _localization(oracle))
    var = HexEnVar4D(geom, bgs, B, spaces, slots=Slots.make(*WINDOW, 10800), mode="exact")
    return spaces, var.run((10, 10), tolerance=1e-10), var


def test_4denvar_costs(oracle, run4d):
    spaces, res, _var = run4d
    ref = _jo_log(oracle / "h7" / "h7_4denvar.run.ref", len(spaces))
    ours = [lp.evaluation for lp in res.loops] + [res.final]
    assert len(ref) == len(ours) == 3
    for (r, jb, j), e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e.nobs[name] == nobs, name
            assert abs(e.jo[name] - jo) <= 1e-10 * max(1.0, abs(jo)), (name, e.jo[name], jo)
        assert abs(e.jb - jb) <= 1e-10 * max(1e-6, abs(jb)), (e.jb, jb)
        assert abs(e.j - j) <= 1e-10 * abs(j), (e.j, j)
    assert ours[0].j == pytest.approx(1448.8655366631601, rel=1e-12)


def test_4denvar_qc_flags(oracle, run4d):
    from netCDF4 import Dataset

    spaces, res, _var = run4d
    for sp, qc in zip(spaces, res.qc):
        with Dataset(oracle / "h7" / "os" / f"obsout_h7_4denvar_{TAGS[sp.obs.name]}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sp.simulated):
                assert np.array_equal(qc.flags[:, j], np.asarray(ds[f"EffectiveQC{len(res.loops)}"][v][:])), \
                    (sp.obs.name, v)


def test_4denvar_increments_and_analysis(oracle, run4d):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    _spaces_, res, var = run4d
    states = oracle / "h7" / "states"
    for k, lp in enumerate(res.loops):
        for t, (d, dx) in enumerate(zip(DATES4D, var.slot_states(lp.dx))):
            ref = read_analysis_increment(states / f"mpas.h7_4denvar.inc{k + 1}.{d}.nc")
            for n, v in dx.items():
                assert _rel(v, ref[n]) <= 1e-10, (k, t, n)
    xb, xa = var.slot_states(var.xb), var.slot_states(res.state)
    for t, d in enumerate(DATES4D):
        total = read_analysis_increment(states / f"mpas.h7_4denvar.inc.{d}.nc")
        for n in total:
            assert _rel(xa[t][n] - xb[t][n], total[n]) <= 1e-10, (t, n)
        with Dataset(states / f"mpas.h7_4denvar.{d}.nc") as ds:
            for name, v in analysis_fields(xa[t]).items():
                if name in ds.variables:
                    assert _rel(v, np.asarray(ds[name][0], dtype=np.float64)) <= 1e-12, (t, name)


# ---------------------------------------------------------------------------------------------
# H7c: MPAS-JEDI 4.0.1 parity of the hybrids (3dhybrid_bumpcov_bumploc, 4dhybrid_bumpcov_bumploc):
# 0.5 x SABER univariate BUMP NICAS in StdDev + 0.5 x the localised ensemble B
# ---------------------------------------------------------------------------------------------
def _static(data: Path):
    from woof.hex.var import bmatrix as bm

    return bm.NicasB.from_files(data / "bump" / "mpas_bumpcov_nicas_local_000001-000001.nc",
                                data / "bump" / f"mpas.stddev.{DATE}.nc")


@pytest.fixture(scope="module")
def run3dhybrid(oracle):
    from woof.hex.var import increment_io as io
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.hybrid import HybridB
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, HexThreeDVar

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bg = io.read_fields(oracle / f"mpasout.{DATE}.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    spaces = _spaces("3dhybrid", oracle)
    B = HybridB([(0.5, _static(oracle)), (0.5, ens.EnsembleB(_members(oracle, DATE), _localization(oracle)))])
    var = HexThreeDVar(geom, bg, B, spaces, mode="exact")
    return spaces, var.run((10, 10), tolerance=1e-10), var


@pytest.fixture(scope="module")
def run4dhybrid(oracle):
    from woof.hex.var import increment_io as io
    from woof.hex.var.envar import HexEnVar4D
    from woof.hex.var.fgat import Slots
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.hybrid import HybridB, TimeDuplicatedB
    from woof.hex.var.threedvar import BACKGROUND_FIELDS

    geom = HexVarGeometry.from_mpas_file(oracle / "x1.2562.invariant.nc")
    bgs = [io.read_fields(oracle / f"mpasout.{d}.nc", BACKGROUND_FIELDS, optional=("u10", "v10")) for d in DATES4D]
    spaces = _spaces("4dhybrid", oracle)
    B = HybridB([(0.5, TimeDuplicatedB(_static(oracle), len(DATES4D))),
                 (0.5, ens.EnsembleB(_members4d(oracle), _localization(oracle)))])
    var = HexEnVar4D(geom, bgs, B, spaces, slots=Slots.make(*WINDOW, 10800), mode="exact")
    return spaces, var.run((10, 10), tolerance=1e-10), var


def _lane(request, name):
    return request.getfixturevalue({"3dhybrid": "run3dhybrid", "4dhybrid": "run4dhybrid"}[name])


@pytest.mark.parametrize("lane", ["3dhybrid", "4dhybrid"])
def test_hybrid_costs(oracle, request, lane):
    spaces, res, _var = _lane(request, lane)
    ref = _jo_log(oracle / "h7" / f"h7_{lane}.run.ref", len(spaces))
    ours = [lp.evaluation for lp in res.loops] + [res.final]
    assert len(ref) == len(ours) == 3
    for (r, jb, j), e in zip(ref, ours):
        for name, (jo, nobs) in r.items():
            assert e.nobs[name] == nobs, name
            assert abs(e.jo[name] - jo) <= 1e-10 * max(1.0, abs(jo)), (name, e.jo[name], jo)
        assert abs(e.jb - jb) <= 1e-10 * max(1e-6, abs(jb)), (e.jb, jb)
        assert abs(e.j - j) <= 1e-10 * abs(j), (e.j, j)
    assert abs(ours[0].j - ref[0][2]) <= 1e-12 * abs(ref[0][2])


@pytest.mark.parametrize("lane", ["3dhybrid", "4dhybrid"])
def test_hybrid_qc_flags(oracle, request, lane):
    from netCDF4 import Dataset

    spaces, res, _var = _lane(request, lane)
    for sp, qc in zip(spaces, res.qc):
        with Dataset(oracle / "h7" / "os" / f"obsout_h7_{lane}_{TAGS[sp.obs.name]}.nc4") as ds:
            ds.set_auto_mask(False)
            for j, v in enumerate(sp.simulated):
                assert np.array_equal(qc.flags[:, j], np.asarray(ds[f"EffectiveQC{len(res.loops)}"][v][:])), \
                    (sp.obs.name, v)


@pytest.mark.parametrize("lane", ["3dhybrid", "4dhybrid"])
def test_hybrid_increments_and_analysis(oracle, request, lane):
    from netCDF4 import Dataset

    from woof.hex.var.increment_io import read_analysis_increment
    from woof.hex.var.threedvar import analysis_fields

    _spaces_, res, var = _lane(request, lane)
    four_d = lane == "4dhybrid"
    dates = DATES4D if four_d else (DATE,)

    def split(d):
        return var.slot_states(d) if four_d else [d]

    states = oracle / "h7" / "states"
    for k, lp in enumerate(res.loops):
        for t, (d, dx) in enumerate(zip(dates, split(lp.dx))):
            ref = read_analysis_increment(states / f"mpas.h7_{lane}.inc{k + 1}.{d}.nc")
            for n, v in dx.items():
                assert _rel(v, ref[n]) <= 1e-10, (k, t, n)
    xb, xa = split(var.xb), split(res.state)
    for t, d in enumerate(dates):
        total = read_analysis_increment(states / f"mpas.h7_{lane}.inc.{d}.nc")
        for n in total:
            assert _rel(xa[t][n] - xb[t][n], total[n]) <= 1e-10, (t, n)
        with Dataset(states / f"mpas.h7_{lane}.{d}.nc") as ds:
            for name, v in analysis_fields(xa[t]).items():
                if name in ds.variables:
                    assert _rel(v, np.asarray(ds[name][0], dtype=np.float64)) <= 1e-12, (t, name)
