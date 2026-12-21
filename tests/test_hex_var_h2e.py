"""woof.hex.var (H2e): exact mode's linear VertInterp with a GeoVaL scaling field (scaled 10 m winds).

UFO's ``settraj`` reads the scaling GeoVaL at ``vals(0, :)``, so location i is scaled by location i-1's factor
and the first by the word before the array.  The parity tests run when ``WOOF_MPASJEDI_H2E_DATA`` names a
directory with ``x1.2562.invariant.nc``, ``mpasout.2018-04-15_00.00.00.nc``, the ``obs/`` files (sfc, sondes, satwind) and
the output of ``tools/mpasjedi_oracle/dump_h2e.sh`` under ``h2e/``: MPAS-JEDI 4.0.1 minimising with that operator.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from woof.hex.var import ufo
from woof.hex.var import varchange as vc
from woof.hex.var.interp import MISSING
from tests.test_hex_var_h5a import case, mesh  # noqa: F401  (fixtures)

DATA = os.environ.get("WOOF_MPASJEDI_H2E_DATA")
needs_data = pytest.mark.skipif(not DATA, reason="WOOF_MPASJEDI_H2E_DATA is not set (MPAS-JEDI H2e dumps)")
DATE = "2018-04-15_00.00.00"
WINDOW = ("2018-04-14T21:00:00Z", "2018-04-15T03:00:00Z")
OPERATOR = {"name": "VertInterp", "vertical coordinate": "height_above_mean_sea_level",
            "observation vertical coordinate": "height", "interpolation method": "linear",
            "hofx scaling field": "wind_reduction_factor_at_10m", "hofx scaling field group": "GeoVaLs"}


def _operator(mode, factor):
    from woof.hex.var.ioda import ObsSpace

    n = factor.size
    obs = ObsSpace("wind", {"MetaData": {"height": np.linspace(20.0, 900.0, n)}}, n, np.ones(n, dtype=bool))
    z = np.broadcast_to(np.array([2000.0, 1000.0, 10.0]), (n, 3))
    rng = np.random.default_rng(0)
    gv = {"height_above_mean_sea_level": z, vc.UZ: rng.standard_normal((n, 3)),
          "wind_reduction_factor_at_10m": factor[:, None]}
    op = ufo.make_operator(OPERATOR, ["windEastward"], mode=mode)
    op.set_trajectory(gv, obs)
    return op, op.simulate(gv, obs)[:, 0], gv


def test_exact_mode_scales_by_the_location_before():
    factor = np.array([0.5, 0.6, 0.7, 0.8])
    right, h, gv = _operator("correct", factor)
    exact, h_exact, _ = _operator("exact", factor)
    np.testing.assert_array_equal(h, h_exact)                      # the nonlinear operator reads vals(1, :)
    dgv = {vc.UZ: gv[vc.UZ]}
    np.testing.assert_array_equal(right.tl(dgv)[:, 0], h)
    np.testing.assert_allclose(exact.tl(dgv)[:, 0], h / factor * np.array([0.0, 0.5, 0.6, 0.7]), rtol=1e-15)
    y = np.random.default_rng(1).standard_normal((4, 1))
    lhs, rhs = float(np.sum(exact.tl(dgv) * y)), float(np.sum(dgv[vc.UZ] * exact.ad(y)[vc.UZ]))
    assert abs(lhs - rhs) <= 1e-14 * abs(lhs)
    with pytest.raises(ufo.OperatorRefusal, match="neighbour's missing factor"):
        _operator("exact", np.array([0.5, MISSING, 0.7]))
    # a neighbour of a missing factor that has no H(x) itself does not matter
    last, _, gv = _operator("exact", np.array([0.5, 0.6, MISSING, MISSING]))
    assert list(last.tl({vc.UZ: gv[vc.UZ]})[:, 0] == MISSING) == [False, False, False, True]


def test_neutral_10m_winds(case):  # noqa: F811
    from netCDF4 import Dataset

    from woof.hex.var import geovals as gvm
    from woof.hex.var.geometry import HexVarGeometry

    with Dataset(case["init_with_pressure"]) as ds:
        assert "u10" not in ds.variables
    geom = HexVarGeometry.from_mpas_file(case["geometry"])
    ones = {"uReconstructZonal": np.ones((geom.n_cells, geom.n_levels)),
            "uReconstructMeridional": np.full((geom.n_cells, geom.n_levels), 2.0)}
    w = gvm.neutral_10m_winds(geom, ones, 0.1)
    z1 = geom.zmid[:, 0] - geom.zgrid[:, 0]
    np.testing.assert_allclose(w["u10"], np.log(100.0) / np.log(10.0 * z1), rtol=1e-14)
    np.testing.assert_allclose(w["v10"], 2.0 * w["u10"], rtol=1e-14)
    for bad in (0.0, -1.0, 10.0):
        with pytest.raises(gvm.GeoVaLsRefusal, match="roughness"):
            gvm.neutral_10m_winds(geom, ones, bad)


def test_the_door_makes_10m_winds_when_asked(tmp_path, case, monkeypatch, capsys):  # noqa: F811
    """Refused by default; with the key, every slot background gets them, and the receipt says so."""

    import json
    import shutil

    from netCDF4 import Dataset

    from woof.hex.var import geovals as gvm
    from tests.test_hex_var_h6b import _config, _ioda, _main

    bg = tmp_path / "bg.nc"
    shutil.copyfile(case["init_with_pressure"], bg)
    with Dataset(bg, "r+") as ds:
        theta = ds["theta"]
        ds.createVariable("znt", "f8", theta.dimensions[:-1])[:] = 0.03
    given = []
    real = gvm.neutral_10m_winds

    def spy(geom, fields, z0):
        given.append(np.unique(z0).tolist())
        return real(geom, fields, z0)

    monkeypatch.setattr(gvm, "neutral_10m_winds", spy)
    cfg = _config(tmp_path, {**case, "bg": bg}, _ioda(tmp_path, case, 86400 + 1200), form="bg", cost="4dfgat", tstep="10800",
                  slots=3)
    text = cfg.read_text().replace("mode: exact", "mode: correct").replace(
        "{name: VertInterp}", "{name: VertInterp, hofx scaling field: wind_reduction_factor_at_10m, "
        "hofx scaling field group: GeoVaLs}")

    def run(key, out, text=text):
        given.clear()
        cfg.write_text(text + key, encoding="utf-8")
        capsys.readouterr()
        return _main(str(cfg), "--out", str(tmp_path / out)), capsys.readouterr().err

    code, err = run("", "none")
    assert code == 2 and "10m" in err
    for key, z0 in (("znt", 0.03), ("0.1", 0.1), ("1e-4", 1e-4)):
        code, err = run(f"10 m winds: {{roughness: {key}}}\n", f"z{key}")
        assert code == 0, err
        assert len(given) >= 3 and all(g == [z0] for g in given)          # the slots' files
        got = json.loads((tmp_path / f"z{key}" / "receipt.json").read_text())["neutral_10m_winds"]
        assert got == {"roughness": "znt" if key == "znt" else z0, "files": [str(bg)]}
    assert run("10 m winds: neutral\n", "bad")[0] == 2
    code, err = run("10 m winds: {roughness: 0.1}\n", "exact", text.replace("mode: correct", "mode: exact"))
    assert code == 2 and "mode exact" in err
    with Dataset(bg, "r+") as ds:
        ds.createVariable("u10", "f8", ds["theta"].dimensions[:-1])[:] = 1.0
    code, err = run("10 m winds: {roughness: 0.1}\n", "half")
    assert code == 2 and "u10 alone" in err


@pytest.fixture(scope="module")
def runs():
    from woof.hex.var import bmatrix as bm
    from woof.hex.var import increment_io as io
    from woof.hex.var import ioda
    from woof.hex.var.geometry import HexVarGeometry
    from woof.hex.var.obs import ObsSpaceConfig
    from woof.hex.var.threedvar import BACKGROUND_FIELDS, HexThreeDVar
    from woof.hex.var.threedvar import state_from_background as bg_state

    root = Path(DATA)
    geom = HexVarGeometry.from_mpas_file(root / "x1.2562.invariant.nc")
    bg = io.read_fields(root / f"mpasout.{DATE}.nc", BACKGROUND_FIELDS, optional=("u10", "v10"))
    scaled = {k: v for k, v in OPERATOR.items() if k == "name" or k.startswith("hofx")}
    space = [ObsSpaceConfig(ioda.read_obs_space(root / f"obs/{f}_obs_2018041500_m.nc4", *WINDOW, name=name),
                            ["windEastward", "windNorthward"], op)
             for name, f, op in (("Surface U,V", "sfc", OPERATOR), ("Radiosonde", "sondes", scaled),
                                 ("Satwind", "satwind", scaled))]
    # these first locations carry an observation, so the word before the array does enter the costs
    from woof.hex.var.obs import HexObsTerm

    for sp in space[1:]:
        assert HexObsTerm(geom, bg_state(bg), [sp]).mask[:2].all()
    return {mode: HexThreeDVar(geom, bg, bm.MpasStaticB(mode=mode), space, mode=mode).run((10, 10), tolerance=1e-10)
            for mode in ("exact", "correct")}


def _costs(text):
    """The quadratic J of each iteration, per outer loop."""

    loops = []
    for k, j in re.findall(r"Quadratic cost function: J\s+\(\s*(\d+)\) = (\S+)", text):
        if int(k) == 0:
            loops.append([])
        loops[-1].append(float(j))
    return loops


@needs_data
def test_the_costs_are_mpas_jedis(runs):
    ref = _costs((Path(DATA) / "h2e/h2e_3dvar.run").read_text())
    assert len(ref) == 4 and ref[:2] == ref[2:]                     # the log holds dump_h2e.sh's two runs
    ref = ref[:2]
    for mode in ("exact", "correct"):
        assert [len(lp.solve.cost) for lp in runs[mode].loops] == [len(r) for r in ref] == [11, 11]
        off = [max(abs(a / b - 1) for a, b in zip(lp.solve.cost, r)) for lp, r in zip(runs[mode].loops, ref)]
        print(mode, off, [len(r) for r in ref], [len(lp.solve.cost) for lp in runs[mode].loops])
        if mode == "exact":
            assert max(off) < 1e-13
        else:                                                       # the lane tells the two operators apart
            assert max(off) > 1e-3


@needs_data
def test_the_increments_are_mpas_jedis(runs):
    from woof.hex.var.increment_io import read_analysis_increment

    for k, lp in enumerate(runs["exact"].loops):
        ref = read_analysis_increment(Path(DATA) / f"h2e/states/mpas.h2e_3dvar.inc{k + 1}.{DATE}.nc")
        for v in (vc.UZ, vc.UM):
            gap = np.abs(lp.dx[v] - ref[v]).max() / np.abs(ref[v]).max()
            print(k, v, gap)
            assert gap < 1e-7, (k, v)                               # the file is binary32
