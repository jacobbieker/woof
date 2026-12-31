"""A configured tslist must reach disk, for the root and for a nest.

A station file whose coordinate sits one column left of WRF's fixed field
(a three-letter prefix followed by two spaces and a southern latitude)
loses its sign in WRF's own F7.3 read.  The station then lies in the wrong
hemisphere, outside every domain, and nothing is ever written: no .TS, no
profile files, no message.  The reader now refuses the row, and a station a
domain does not contain is named instead of skipped silently.

Everything here is synthetic: a made-up Lambert grid pair and made-up
stations.  The nest is a 3:1 child, so its own grid places the stations.
"""
from __future__ import annotations

import dataclasses
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]

LEVELS = 2
ENDINGS = ("TS", "UU", "VV", "WW", "PH", "TH", "QV", "PR")
#: (name, prefix, lat, lon): AAA is in the root only, BBB in both grids, CCC nowhere.
STATIONS = (("root only", "AAA", 35.150, -96.900),
            ("both", "BBB", 34.950, -97.100),
            ("nowhere", "CCC", 10.000, -97.000))


def _station_file(path, rows=STATIONS):
    text = ("#-----------------------------------------------#\n"
            "# 24 characters for name | pfx |  LAT  |   LON  |\n"
            "#-----------------------------------------------#\n")
    for name, prefix, lat, lon in rows:
        text += f"{name:25} {prefix:5} {lat:7.3f} {lon:8.3f}\n"
    path.write_text(text)
    return str(path)


def _grids():
    from woof.static.lambert import grids_from_projection_config
    from woof.verify.cases.nest_ideal_r1_moist import load_scaffold
    exp = load_scaffold()
    root, child = exp.domains
    nest_run = dataclasses.replace(child.run, nx=34, ny=34, dx=root.run.dx / 3,
                                   dy=root.run.dx / 3)
    child = dataclasses.replace(child, parent_grid_ratio=3, parent_time_step_ratio=3,
                                i_parent_start=10, j_parent_start=14, run=nest_run)
    exp = dataclasses.replace(exp, domains=(root, child))
    return exp, grids_from_projection_config(exp)


def _node(cp, exp, grid, domain, station_file):
    from woof.core.state import DomainState
    cfg = dataclasses.replace(
        domain.run, map_proj=1, tslist=station_file, max_ts_locs=5,
        max_ts_level=LEVELS, ts_buf_size=2, nz=4)
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    rng = np.random.default_rng(3)
    field = lambda *shape: cp.asarray(rng.standard_normal(shape).astype(np.float32))
    plane = lambda: cp.asarray(rng.standard_normal((ny, nx)).astype(np.float32))
    fields = {name: plane() for name in
              ("t2", "q2", "u10", "v10", "psfc", "glw", "gsw", "hfx", "lh", "tsk")}
    fields["tslb"] = field(2, ny, nx)
    physics = SimpleNamespace(
        fields=fields, rainc=None, microphysics=SimpleNamespace(rainnc=plane()))
    state = SimpleNamespace(
        physics=physics, _tslist_resume=None, _tslist_output=None,
        u=field(nz, ny, nx + 1), v=field(nz, ny + 1, nx), w=field(nz + 1, ny, nx),
        phb=cp.asarray(np.arange(nz + 1, dtype=np.float32) * 9810.0),
        php=field(nz + 1, ny, nx), thp=field(nz, ny, nx),
        thb=cp.full((nz,), 300.0, cp.float32), p=cp.full((nz, ny, nx), 9e4, cp.float32),
        cosa=cp.ones((ny, nx), cp.float32), sina=cp.zeros((ny, nx), cp.float32),
        fnm=cp.full((nz,), 0.5, cp.float32), fnp=cp.full((nz,), 0.5, cp.float32),
        ht=cp.zeros((ny, nx), cp.float32),
        qv=cp.abs(field(nz, ny, nx)) * 1e-3)
    # XLAT/XLONG the way physics stores them for the station header.
    from woof.core.tslist import _transform
    i, j = np.meshgrid(np.arange(nx) + 1.0, np.arange(ny) + 1.0)
    lat, lon = i.copy().ravel(), j.copy().ravel()
    _transform(grid, lat, lon, 0)
    fields["tslist_lat"] = cp.asarray(lat.reshape(ny, nx).astype(np.float32))
    fields["tslist_lon"] = cp.asarray(lon.reshape(ny, nx).astype(np.float32))
    return SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=cfg.grid_id),
                           state=state, grid=grid)


def _clock(step):
    return SimpleNamespace(ticks=step * 6, step_ticks=6, tick_den=1)


def _run(cp, exp, grids, index, station_file, directory, steps=3):
    from woof.core.tslist import StationOutput
    node = _node(cp, exp, grids[index], exp.domains[index], station_file)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = StationOutput(node, directory, "2000-01-24_12:00:00")
    for step in range(steps):
        output.prepare(_clock(step))
        output.sample(_clock(step))
    output.close()
    return sorted(p.name for p in directory.iterdir()), [str(w.message) for w in caught]


@pytest.mark.parametrize("index,written,missing", [
    (0, {"AAA", "BBB"}, "CCC (nowhere)"),     # root: both inside, CCC named
    (1, {"BBB"}, "AAA (root only), CCC (nowhere)"),       # 3:1 nest: only the station it contains
])
def test_configured_tslist_writes_every_file_for_each_domain(tmp_path, capsys, index, written, missing):
    cp = pytest.importorskip("cupy")
    exp, grids = _grids()
    names, messages = _run(cp, exp, grids, index, _station_file(tmp_path / "tslist"),
                           tmp_path / "out")
    domain = index + 1
    assert names == sorted(f"{p}.d{domain:02d}.{e}" for p in written for e in ENDINGS)
    # The rows are there: a header and the three sampled steps.
    ts = (tmp_path / "out" / f"BBB.d{domain:02d}.TS").read_text().splitlines()
    assert len(ts) >= 3
    assert not messages, messages              # a note on stderr, not a warning
    assert f"{len(written)} of 3 listed station(s) get files. off this domain: {missing}" in capsys.readouterr().err


def test_stations_outside_the_domain_say_so_and_write_nothing(tmp_path, capsys):
    cp = pytest.importorskip("cupy")
    exp, grids = _grids()
    only_far = (STATIONS[2],)
    names, messages = _run(cp, exp, grids, 0, _station_file(tmp_path / "tslist", only_far),
                           tmp_path / "out")
    assert names == []
    assert not messages, messages
    assert "0 of 1 listed station(s) get files. off this domain: CCC (nowhere)" in capsys.readouterr().err


def test_a_misaligned_southern_latitude_is_refused(tmp_path):
    from woof.tslist_bridge import read_stations
    path = tmp_path / "tslist"
    _station_file(path, (("somewhere", "ABC", -12.5, 45.25),))
    assert read_stations(path, 5)[0] is True       # aligned: read as written
    # One column left, as a three-letter prefix typed with two spaces gives.
    text = path.read_text().replace("ABC   -12.500", "ABC  -12.500")
    path.write_text(text)
    with pytest.raises(RuntimeError, match="column 32 must be blank"):
        read_stations(path, 5)


def test_a_station_in_no_domain_of_the_tree_is_warned_once(tmp_path):
    from woof.core.tslist import station_names, warn_absent_from_every_domain
    from woof.tslist_bridge import read_stations
    station_file = _station_file(tmp_path / "tslist")
    rows = read_stations(station_file, 5)[1].splitlines()
    wanted = station_names(SimpleNamespace(tslist=station_file, max_ts_locs=5, map_proj=1))
    (tmp_path / "tslist").unlink()  # the warning reads nothing back
    names = {row.split("\t")[9]: row for row in rows}
    assert len(names) == 3
    aaa, bbb, ccc = rows

    def output(domain, *placed):
        return SimpleNamespace(domain=domain, wanted=wanted,
                               metadata={"plan": "".join(row + "\n" for row in placed)})

    with pytest.warns(RuntimeWarning, match="no domain of the nest tree") as caught:
        warn_absent_from_every_domain([output(1, aaa, bbb), output(2, bbb)])
    assert len(caught) == 1
    message = str(caught[0].message)
    assert ccc.split("\t")[9] in message
    assert aaa.split("\t")[9] not in message and bbb.split("\t")[9] not in message
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_absent_from_every_domain([output(1, aaa, bbb), output(2, ccc)])  # all placed somewhere
        warn_absent_from_every_domain([output(1, aaa)])  # one domain: its own warning covers it
