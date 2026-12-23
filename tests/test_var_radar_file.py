"""``ob.radar`` from woof's radar grid file and the MRMS 3-D mosaic (``woof var-radar-obs``)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.da.var import radar_file as rf
from woof.da.var import radar_wrfda as rw

DATE = "2026-08-01_11:30:00"


@pytest.fixture(autouse=True)
def _python_grid_file(monkeypatch):
    """The grid file is an input here: no compiled library is needed to write it."""
    monkeypatch.setenv("WOOF_SUPEROB_PYTHON", "1")
    monkeypatch.setenv("WOOF_OBS_GRID_WRITER", "python")


def _file(tmp_path):
    import test_obs_radar_grid_v2 as v2

    grid, params = v2._grid(), v2._params()
    v2._write(tmp_path / "grid.nc", v2._merged(grid, params, dense=False), grid, params)
    return grid, tmp_path / "grid.nc"


def _by_block(grid, cells, edge):
    for jb in range((grid.ny - 2 * edge) // cells):
        for ib in range((grid.nx - 2 * edge) // cells):
            j, i = edge + jb * cells, edge + ib * cells
            yield np.s_[:, j:j + cells, i:i + cells], (j + (cells - 1) // 2, i + (cells - 1) // 2)


def test_grid_file_blocks_are_plain_means(tmp_path):
    from woof.obs.radar_grid import radar_plane, read_radar_grid

    grid, path = _file(tmp_path)
    doc = read_radar_grid(path)
    cells, edge = 3, 1
    sites = rf.grid_sites(path, grid, DATE, cells=cells, edge=edge)
    assert [s.name for s in sites[:-1]] == [r["id"] for r in doc["radars"]] and sites[-1].name == "MERGED"
    z = 0.5 * (grid.z_w[:-1] + grid.z_w[1:])
    for r, s in enumerate(sites[:-1]):
        vr, mask, err = (np.asarray(radar_plane(doc, k, r), dtype=np.float64) for k in ("vr_obs", "vr_mask", "vr_err"))
        want = []
        for sl, (jc, ic) in _by_block(grid, cells, edge):
            m = mask[sl] == 1
            k = np.flatnonzero(m.sum(axis=(1, 2)) >= 5)   # half of 9, rounded up
            if k.size:
                mean = [[a[sl][n][m[n]].mean() for n in k] for a in (z, vr, err ** 2)]
                want.append((grid.lat[jc, ic], grid.lon[jc, ic], mean))
        assert want and len(want) == len(s.reports)
        assert (s.lat, s.lon, s.elv) == tuple(doc["radars"][r][k] for k in ("lat_deg", "lon_deg", "alt_m"))
        for rep, (lat, lon, (h, v, e2)) in zip(s.reports, want):
            assert (rep.lat, rep.lon, rep.date) == (lat, lon, DATE)
            np.testing.assert_allclose(rep.height, h, rtol=1e-12)
            np.testing.assert_allclose(rep.rv, v, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(rep.rv_error, np.sqrt(e2), rtol=1e-12)
            assert (rep.rf == rf.MISSING).all() and (rep.rv_qc == 0).all()
    with pytest.raises(ValueError):
        rf.grid_sites(path, _shifted(grid), DATE)
    with pytest.raises(ValueError, match="minutes from"):
        rf.grid_sites(path, grid, "2026-08-01_12:30:00")


def _shifted(grid):
    import dataclasses

    return dataclasses.replace(grid, z_w=grid.z_w + 10.0, terrain_m=grid.terrain_m + 10.0)


def _mosaic(grid):
    """Four mosaic cells per model cell, three levels; echo-free, half covered and uncovered blocks."""
    f = np.arange(0.25, 1.0, 0.5) - 0.5
    y = (np.arange(grid.ny)[:, None] + f).ravel()
    x = (np.arange(grid.nx)[:, None] + f).ravel()
    lat, lon = grid.projection.ij_to_latlon(*np.meshgrid(x + 1.0, y + 1.0))
    dbz = np.full((3,) + lat.shape, 30.0)
    dbz[:, ::2] = 40.0
    seen = np.ones(dbz.shape, dtype=bool)
    dbz[:, 2:8, 2:8] = -35.0       # the first block: no echo
    seen[:, 2:8, 8:12] = False     # the second: a third of it is seen
    dbz[1, 2:8, 14:20] = -20.0     # the third, level 2: weaker than min_dbz
    return dbz, seen, lat, lon


def test_mosaic_blocks():
    import test_obs_radar_grid_v2 as v2

    grid = v2._grid()
    dbz, seen, lat, lon = _mosaic(grid)
    ground = float(grid.terrain_m.max())
    km = [ground / 1000.0 - 1.0, ground / 1000.0 + 1.0, ground / 1000.0 + 5.0]
    (site,) = rf.mosaic_sites(dbz, seen, lat, lon, grid, DATE, heights_km=km, cells=3, edge=1)
    blocks = list(_by_block(grid, 3, 1))
    assert site.name == "MRMS" and len(site.reports) == len(blocks) - 1   # the unseen block
    at = {(r.lat, r.lon): r for r in site.reports}
    first, third, rest = (at[grid.lat[c], grid.lon[c]] for c in (blocks[0][1], blocks[2][1], blocks[3][1]))
    for r in site.reports:
        np.testing.assert_allclose(r.height, [1000.0 * k for k in km[1:]])   # not the level under the ground
        assert (r.rv == rf.MISSING).all() and (r.rf_error == 5.0).all()
    np.testing.assert_array_equal(first.rf, rf.NULL_ECHO)
    mean = 10.0 * np.log10(0.5 * (1e3 + 1e4))   # a mean of Z, not of dBZ
    np.testing.assert_allclose(third.rf, [rf.NULL_ECHO, mean], rtol=1e-12)
    np.testing.assert_allclose(rest.rf, mean, rtol=1e-12)
    with pytest.raises(ValueError, match="block fits"):
        rf.mosaic_sites(dbz, seen, lat, lon, grid, DATE, heights_km=km, cells=grid.ny)
    with pytest.raises(ValueError, match="min_fraction"):
        rf.mosaic_sites(dbz, seen, lat, lon, grid, DATE, heights_km=km, min_fraction=2.0)


def test_mosaic_levels():
    km = rf.MRMS_LEVELS_KM
    assert len(km) == 33 and km[0] == 0.5 and km[10:12] == (3.0, 3.5) and km[22:24] == (9.0, 10.0) and km[-1] == 19.0


def test_the_file_is_read_as_written(tmp_path):
    """Written, read back and placed by the assimilation's reader: every report is kept, at its block's centre."""
    grid, path = _file(tmp_path)
    sites = rf.grid_sites(path, grid, DATE)
    out = rw.write_ob_radar(tmp_path / "ob.radar", sites)

    class Proj:
        ide, jde = grid.nx + 1, grid.ny + 1

        def llxy(self, lat, lon):
            i, j = grid.mass_index(lat, lon)
            return float(i) + 1.0, float(j) + 1.0

    t = rw.radar_obs(out, Proj(), time_window_min="2026-08-01_11:00:00",
                     time_window_max="2026-08-01_12:00:00").types["radar"]
    assert t.nlocal == sum(len(s.reports) for s in sites)
    assert np.abs(t.info["x"] - np.round(t.info["x"])).max() < 0.11   # the file's 0.001 degree
    rv = np.concatenate([r.rv for s in sites for r in s.reports])
    np.testing.assert_allclose(t.fields["rv"].inv, rv, atol=5.1e-4)


def test_cli(tmp_path, monkeypatch, capsys):
    from woof.obs.target_grid import TargetGrid
    from woof.var_cli import radar_obs_main

    grid, path = _file(tmp_path)
    monkeypatch.setattr(TargetGrid, "from_wrfout", classmethod(lambda cls, p: grid))

    def run(**kw):
        base = dict(first_guess=path, time="2026-08-01T11:30Z", out=tmp_path / "o" / "ob.radar", radar_grid=[path],
                    mrms=None, mrms_offline=False, cells=3, edge=1, min_fraction=0.5, min_dbz=0.0)
        code = radar_obs_main(SimpleNamespace(**dict(base, **kw)))
        got = capsys.readouterr()
        return code, got.out, got.err

    code, out, _ = run()
    assert code == 0 and json.loads(out)["radars"][-1]["name"] == "MERGED"
    assert len(rw.read_ob_radar(tmp_path / "o" / "ob.radar")) == len(json.loads(out)["radars"])
    dbz, seen, lat, lon = _mosaic(grid)
    monkeypatch.setattr(rf, "read_mosaic", lambda *a, **k: dict(
        dbz=np.repeat(dbz[:1], 33, axis=0), observed=np.repeat(seen[:1], 33, axis=0), lat=lat, lon=lon, frames=[]))
    code, out, _ = run(mrms=tmp_path)
    names = [s["name"] for s in json.loads(out)["radars"]]
    assert code == 0 and names[-1] == "MRMS" and "MERGED" not in names
    for kw, why in ((dict(radar_grid=[]), "--radar-grid, --mrms"), (dict(mrms_offline=True), "needs --mrms"),
                    (dict(radar_grid=[path, path]), "merged reflectivity"),
                    (dict(first_guess=tmp_path / "no"), "not a file")):
        code, _, err = run(**kw)
        assert code == 2 and why in err
