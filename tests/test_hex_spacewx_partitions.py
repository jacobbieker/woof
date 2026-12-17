"""spacewx_ionosphere_opt / spacewx_aurora_opt on hex's partitioned writers: same-host ranks (``--samehost-devices``)
and the full-step LTS class executor (woof.hex.spacewx_history.owned_fields / gathered_fields).

Each partition's seam evaluates its owned cells (which lead its local ordering); the coordinator places them in the
global cell order.  Every row is a function of its own cell's latitude, longitude and the frame's valid time, so the
gathered rows, and the history file written from them, are the one-card rows and file word for word.

CPU tier: stand-in holders, the real gather, the real history writer, the storm factor's basis sums and the rank op.
Card tier (CUDA or Metal): the real IonosphereHistory (storm-time option 2) and AuroraHistory (option 3: energy and
Joule) on each partition's own columns, and the generic seam itself built on each partition's local cells of a
variable-resolution cap.  Every input is synthetic, so nothing is fetched.
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu  # noqa: E402
from woof.hex import spacewx_history as sh  # noqa: E402
from woof.hex.partition_assets_v841 import PartitionLayout  # noqa: E402

N = 61
START = datetime(2024, 5, 10, 18, 0)
VALID = "2024-05-10_21:00:00"


def _globe(n=N):
    """``n`` cells spread over the sphere (degrees): both auroral zones, the tropics and every local time."""
    k = np.arange(n) + 0.5
    lat = np.degrees(np.arcsin(1.0 - 2.0 * k / n))
    lon = np.degrees(np.mod(k * np.pi * (3.0 - np.sqrt(5.0)), 2.0 * np.pi)) - 180.0
    return lat, lon


def _partitions(n, parts, seed=3):
    """Owned sets in no particular order, each partition's local cells its owned cells then a halo of others'."""
    rng = np.random.default_rng(seed)
    owners = np.array_split(rng.permutation(n), parts)
    layouts = []
    for rank, owned in enumerate(owners):
        others = np.setdiff1d(np.arange(n), owned)
        halo = rng.permutation(others)[: min(5, others.size)]
        local = np.concatenate([owned, halo]).astype(np.int32)
        layouts.append(PartitionLayout(
            partition=rank, n_owned_cells=owned.size, n_owned_edges=owned.size, n_owned_vertices=owned.size,
            cell_l2g=local, edge_l2g=local.copy(), vertex_l2g=local.copy(),
            cell_ring=np.zeros(local.size, np.int16), cell_row_complete=np.ones(local.size, bool),
            edge_row_complete=np.ones(local.size, bool), vertex_row_complete=np.ones(local.size, bool),
            _global_cells=n, _global_edges=n, _global_vertices=n))
    return layouts


def _backend(*holders):
    iono = next((h for h in holders if getattr(h, "kind", "iono") == "iono"), None)
    aurora = next((h for h in holders if getattr(h, "kind", "iono") == "aurora"), None)
    return SimpleNamespace(_seam=SimpleNamespace(_driver=SimpleNamespace(spacewx_ionosphere=iono,
                                                                         spacewx_aurora=aurora)))


class _Holder:
    """A stand-in with the history objects' face: float32 rows of the columns' own lat/lon and the valid time."""

    def __init__(self, lat, lon, kind):
        self.lat, self.lon, self.kind, self.start_time = np.asarray(lat), np.asarray(lon), kind, START

    def history_fields(self, elapsed):
        hours = np.float32(elapsed / 3600.0)
        lat, lon = self.lat.astype(np.float32), self.lon.astype(np.float32)
        if self.kind == "iono":
            return {"IONO_TEC": np.float32(20.0) + np.cos(np.radians(lat)) * hours,
                    "IONO_FOF2": np.sin(np.radians(lon + hours * np.float32(15.0)))}
        return {"AURORA_ZONE": (np.abs(lat) > 60).astype(np.float32), "MAG_LT": np.mod(lon / 15 + hours, 24),
                "JOULE_POWER": np.full(lat.size, 84.25, np.float32)}


@pytest.fixture
def host_cupy(monkeypatch):
    """cell_fields' download, on the host."""
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asnumpy=np.asarray))


def _per_partition(layouts, lat, lon, make, valid=VALID):
    out = []
    for layout in layouts:
        local = np.asarray(layout.cell_l2g, np.int64)
        out.append(sh.owned_fields(_backend(*make(lat[local], lon[local])), valid, layout.n_owned_cells))
    return out


def _assert_same_rows(got, want):
    assert list(got) == list(want)
    for name, (values, dims, units) in want.items():
        g_values, g_dims, g_units = got[name]
        assert (g_dims, g_units, g_values.dtype, g_values.shape) == (dims, units, values.dtype, values.shape), name
        assert g_values.tobytes() == values.tobytes(), name


@pytest.mark.parametrize("parts", [1, 2, 3])
def test_the_gathered_partition_rows_are_the_one_card_rows_word_for_word(host_cupy, parts):
    lat, lon = _globe()

    def make(la, lo):
        return _Holder(la, lo, "iono"), _Holder(la, lo, "aurora")
    want = sh.cell_fields(make(lat, lon), VALID, N)
    layouts = _partitions(N, parts)
    got = sh.gathered_fields(layouts, _per_partition(layouts, lat, lon, make))
    _assert_same_rows(got, want)
    assert set(want) == {"IONO_TEC", "IONO_FOF2", "AURORA_ZONE", "MAG_LT", "JOULE_POWER"}


def test_rows_off_everywhere_gather_nothing_and_rows_on_some_partitions_only_are_refused(host_cupy):
    lat, lon = _globe()
    layouts = _partitions(N, 2)
    assert sh.owned_fields(_backend(), VALID, 5) is None
    assert sh.gathered_fields(layouts, [None, None]) == {}
    rows = _per_partition(layouts, lat, lon, lambda la, lo: (_Holder(la, lo, "iono"),))
    with pytest.raises(RuntimeError, match=r"armed on partitions \[1\] only"):
        sh.gathered_fields(layouts, [None, rows[1]])
    renamed = {("X" + k if k == "IONO_TEC" else k): v for k, v in rows[1].items()}
    with pytest.raises(RuntimeError, match="partition 1 differ"):
        sh.gathered_fields(layouts, [rows[0], renamed])


def _mesh(monkeypatch, x4, n):
    for name, value in (("N_CELLS", n), ("N_LEVELS", 2), ("N_EDGES", 3), ("N_INTERFACES", 3),
                        ("N_SOIL_LEVELS", 0)):
        monkeypatch.setattr(x4, name, value)
    return {"indexToCellID": np.arange(1, n + 1, dtype=np.int32), "latCell": np.linspace(0.1, 0.5, n),
            "lonCell": np.linspace(-0.2, 0.2, n), "ter": np.zeros(n),
            "indexToEdgeID": np.arange(1, 4, dtype=np.int32), "latEdge": np.zeros(3), "lonEdge": np.zeros(3)}


def _written_rows(path, names):
    import netCDF4
    with netCDF4.Dataset(path) as data:
        assert list(data.variables)[-len(names):] == list(names)      # the one-card variable order
        return {name: (np.asarray(data.variables[name][:]).tobytes(), data.variables[name].dimensions,
                       data.variables[name].units, data.variables[name].long_name) for name in names}


def _assert_same_files(tmp_path, monkeypatch, one_card, gathered, n=N, valid=VALID):
    pytest.importorskip("netCDF4")
    from woof.hex.drivers import run_cuda_v841_full_physics_x4 as x4
    static = _mesh(monkeypatch, x4, n)
    paths = []
    for tag, rows in (("one-card", one_card), ("partitions", gathered)):
        path = tmp_path / f"{tag}.nc"
        x4.write_snapshot_netcdf(path, {"arrays": {}, "valid_time": valid, "spacewx_fields": rows}, static)
        paths.append(path)
    assert _written_rows(paths[0], list(one_card)) == _written_rows(paths[1], list(one_card))
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_the_partitioned_history_file_is_the_one_card_file(host_cupy, tmp_path, monkeypatch):
    lat, lon = _globe()

    def make(la, lo):
        return _Holder(la, lo, "iono"), _Holder(la, lo, "aurora")
    layouts = _partitions(N, 3)
    _assert_same_files(tmp_path, monkeypatch, sh.cell_fields(make(lat, lon), VALID, N),
                       sh.gathered_fields(layouts, _per_partition(layouts, lat, lon, make)))


def _storm_fit(tmp_path):
    import json
    from woof.spacewx import storm
    from test_spacewx_storm import _fit_doc
    path = tmp_path / "fit.json"
    path.write_text(json.dumps(_fit_doc()))
    return storm.load_fit(path)


def test_the_storm_factor_of_a_point_does_not_depend_on_the_points_beside_it(tmp_path, monkeypatch):
    """A BLAS matrix-vector product reorders a row's sum by the matrix's size, so a partition's storm factors were
    not the whole domain's words; each point's basis sum is now its own."""
    from woof.spacewx import storm
    fit = _storm_fit(tmp_path)
    rng = np.random.default_rng(11)
    n = 4099
    mlat, lt, season = rng.uniform(-89, 89, n), rng.uniform(0, 24, n), rng.uniform(-1, 1, n)
    whole = storm.log_ratio(fit, mlat, lt, season, 150.0)
    for _ in range(12):
        pick = rng.permutation(n)[: rng.integers(1, n)]
        assert storm.log_ratio(fit, mlat[pick], lt[pick], season[pick], 150.0).tobytes() == whole[pick].tobytes()
    monkeypatch.setattr(storm, "BASIS_BLOCK", 97)
    assert storm.log_ratio(fit, mlat, lt, season, 150.0).tobytes() == whole.tobytes()


def test_the_rank_ops_hand_over_the_owned_rows_at_the_valid_time(host_cupy):
    from woof.hex.drivers import samehost_rank_group_v841 as rank_group
    lat, lon = _globe()
    layouts = _partitions(N, 2)
    contexts = []
    for layout in layouts:
        local = np.asarray(layout.cell_l2g, np.int64)
        backend = _backend(_Holder(lat[local], lon[local], "iono"))
        contexts.append(SimpleNamespace(stack={"backend": backend}, layout=layout, device=0, stream=None,
                                        cp=SimpleNamespace(cuda=SimpleNamespace(Device=lambda _d: nullcontext()))))
    assert rank_group.OPS["spacewx_armed"](contexts[0]) is True
    per_rank = [rank_group.OPS["spacewx_take"](ctx, valid_time=VALID) for ctx in contexts]
    want = sh.cell_fields((_Holder(lat, lon, "iono"),), VALID, N)
    _assert_same_rows(sh.gathered_fields(layouts, per_rank), want)
    off = SimpleNamespace(stack={"backend": _backend()}, layout=layouts[0], device=0, stream=None, cp=None)
    assert rank_group.OPS["spacewx_armed"](off) is False and rank_group.OPS["spacewx_take"](off, valid_time=VALID) is None


def test_the_lts_process_writer_carries_the_rows():
    from woof.hex.history_frames import ProcessHistoryFrames
    seen = []

    class _Writer:
        def submit(self, path, payload, static):
            seen.append(payload)
            return None
    frames = ProcessHistoryFrames.__new__(ProcessHistoryFrames)
    frames.writer, frames.pending = _Writer(), {}
    rows = {"IONO_TEC": (np.ones(3, np.float32), ("nCells",), "TECU")}
    frames.submit(4, "a.nc", {"arrays": {}, "valid_time": VALID, "spacewx_fields": rows}, None)
    frames.submit(5, "b.nc", {"arrays": {}, "valid_time": VALID}, None)
    assert seen[0]["spacewx_fields"] is rows and "spacewx_fields" not in seen[1]


def test_no_launch_mode_refuses_the_rows_any_longer():
    from pathlib import Path
    import woof.hex.drivers as drivers
    root = Path(drivers.__file__).parent
    for name in ("samehost_rank_group_v841.py", "fullstep_lts_forecast_v841.py", "samehost_forecast_v841.py"):
        source = (root / name).read_text()
        assert "refuse_spacewx" not in source and "spacewx_history import refuse_unwired" not in source, name
    lts = (root / "fullstep_lts_forecast_v841.py").read_text()
    assert lts.count("spacewx_history.owned_fields(") == 2 and lts.count("spacewx_history.gathered_fields(") == 2
    assert 'group.call("spacewx_take"' in (root / "samehost_forecast_v841.py").read_text()
    assert not hasattr(sh, "refuse_unwired")


# --- the card tier --------------------------------------------------------------------------------------------

@pytest.fixture
def synthetic(monkeypatch):
    from test_spacewx_ionosphere import _dipole, _loader
    from woof.spacewx import igrf
    from woof.spacewx import ionosphere as ion
    read_maps = ion.read_maps
    monkeypatch.setattr(ion, "read_maps", lambda month, family="ccir", **kw: read_maps(month, family,
                                                                                       loader=_loader()))
    monkeypatch.setattr(igrf, "load", lambda path=None: _dipole())


def _geometry(lat, lon):
    return SimpleNamespace(start_time=START, latitude_deg=np.asarray(lat, np.float32).reshape(1, -1),
                           longitude_deg=np.asarray(lon, np.float32).reshape(1, -1))


@pytest.mark.gpu
@requires_gpu
def test_the_storm_ionosphere_and_the_joule_aurora_on_partitions_are_the_one_card_rows(tmp_path, monkeypatch,
                                                                                    synthetic):
    from woof.spacewx import aurora_history as ah
    from woof.spacewx import history as hist
    from woof.spacewx import indices, ovation
    from test_spacewx_aurora_history import _omni_wind
    from test_spacewx_ionosphere import _dipole
    from test_spacewx_ionosphere_history import _cfg, _storm_gfz
    from test_spacewx_ovation import _premodel
    gfz = _storm_gfz(tmp_path)
    fit = _storm_fit(tmp_path)
    coef = ovation.read_coefficients(_premodel(tmp_path))
    wind = _omni_wind(20, START - timedelta(hours=19), pcn=3.0, dst=-120.0)
    iono_cfg = _cfg(spacewx_ionosphere_opt=2, spacewx_f107_source=str(gfz))
    aurora_cfg = _cfg(spacewx_aurora_opt=3, spacewx_kp_source="omni")

    def make(la, lo):
        geometry = _geometry(la, lo)
        iono = hist.IonosphereHistory.for_run(iono_cfg, geometry, storm_fit=fit,
                                              indices_loader=lambda s, n, kp=False: indices.read(gfz))
        aurora = ah.AuroraHistory.for_run(aurora_cfg, geometry, solarwind_loader=lambda *a: wind,
                                          igrf_model=_dipole(), ovation_coefficients=coef)
        iono.kind, aurora.kind = "iono", "aurora"
        return iono, aurora
    lat, lon = _globe()
    whole = make(lat, lon)
    layouts = _partitions(N, 3)
    for valid in (START, START + timedelta(hours=7, minutes=30)):
        label = valid.strftime("%Y-%m-%d_%H:%M:%S")
        want = sh.cell_fields(whole, label, N)
        assert {"IONO_STORM", "AURORA_EFLUX", "JOULE_POWER"} <= set(want)
        got = sh.gathered_fields(layouts, _per_partition(layouts, lat, lon, make, valid=label))
        _assert_same_rows(got, want)
    assert np.ptp(want["IONO_STORM"][0]) > 0.05 and want["AURORA_EFLUX"][0].max() > 0.0
    _assert_same_files(tmp_path, monkeypatch, want, got, valid=label)


@pytest.mark.gpu
@requires_gpu
def test_the_generic_seam_built_on_each_partitions_cells_writes_the_one_card_rows(tmp_path, monkeypatch,
                                                                                synthetic):
    """The seam each rank or LTS class builds, on its own local cells of a variable-resolution cap (3 km to 20 km),
    against the one-card seam on every cell."""
    pytest.importorskip("cupy")
    import mpas_column_physics_cases as cases
    from test_hex_rrtmgk_gpu import DT, NCOL, NZ, _cap, _physics
    from test_hex_rrtmgk_gpu import START as SEAM_START
    from woof.core import mpas_column_suite as suite
    physics = dict(_physics(), spacewx_ionosphere_opt=1, spacewx_f107_source="150",
                   spacewx_aurora_opt=1, spacewx_kp_source="5")
    plan = suite.column_physics_plan(physics, n_levels=NZ, dt=DT, radiation_seconds=120.0,
                                     surface_pbl_seconds=DT)
    lat, lon = _cap(NCOL)
    terrain = np.random.default_rng(2).uniform(0.0, 50.0, NCOL)
    area = np.linspace(9.0e6, 4.0e8, NCOL)
    surface, statics = cases.surface(plan, NCOL), cases.statics(plan, NCOL)

    def build(cells):
        cells = np.asarray(cells, np.int64)
        return suite.run_mpas_column_physics(
            physics=physics, n_levels=NZ, n_columns=cells.size, dt=DT, radiation_seconds=120.0,
            surface_pbl_seconds=DT, start_time=SEAM_START, latitude_deg=lat[cells], longitude_deg=lon[cells],
            terrain_height_m=terrain[cells].astype(np.float32),
            z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, NZ + 1), p_top_pa=cases.P_TOP, dx_m=3000.0,
            cell_area_m2=area[cells],
            surface={k: (v[..., cells] if isinstance(v, np.ndarray) else v) for k, v in surface.items()},
            statics={k: v[cells] for k, v in statics.items()})
    one = sh.seam_holders(build(np.arange(NCOL)))
    assert len(one) == 2
    layouts = _partitions(NCOL, 2, seed=5)
    backends = [build(layout.cell_l2g)._driver for layout in layouts]
    label = (SEAM_START + timedelta(hours=2)).strftime("%Y-%m-%d_%H:%M:%S")
    want = sh.cell_fields(one, label, NCOL)
    per_rank = [sh.owned_fields(SimpleNamespace(_seam=SimpleNamespace(_driver=driver)), label,
                                layout.n_owned_cells) for driver, layout in zip(backends, layouts)]
    got = sh.gathered_fields(layouts, per_rank)
    _assert_same_rows(got, want)
    _assert_same_files(tmp_path, monkeypatch, want, got, n=NCOL, valid=label)
