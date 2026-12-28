"""GFAS, the opt-in (recommended) fire source with its own plume heights.

Synthetic only, no network: made-up grids, fluxes and heights, a fake data
store client, and a temporary home with no key.  GFAS is served by the ADS
(a data store, not a file index): a day is posted ``latency_s`` after it
starts, fetched once as the member NetCDFs the store returns, and its
smoke is injected between its plume bottom and top altitudes.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import zipfile

import numpy as np
import pytest

from woof import chem_table, chem_source_netcdf as source
from woof.chem_table import default_sources
from woof.core import chem_plumerise as plume

UTC = timezone.utc


def _row():
    return chem_table.catalog().sources["gfas"]


def test_gfas_is_opt_in_and_keeps_the_gbbepx_default_out():
    assert default_sources(("smoke",), ()) == ("gbbepx",)
    assert default_sources(("smoke",), ("gfas",)) == ("gfas",)
    table = chem_table.load_sets(("smoke",), ("gfas",))
    assert "gfas" in table.enabled_sources and "gbbepx" not in table.enabled_sources
    row = _row()
    assert row.role == "fire_emission" and row.credential == "copernicus-ads"
    assert row.variables["PM25"]["fire"]["injection"] == {"top": "APT", "bottom": "APB"}


def test_a_data_store_day_is_posted_latency_after_it_starts():
    row = _row()
    now = datetime(2030, 3, 5, 6, tzinfo=UTC)
    _url, entries = source.data_store_listing(row, datetime(2030, 3, 1, tzinfo=UTC), now=now)
    days = sorted({hour.date() for hour in entries})
    # latency 48 h: 3 March 06Z is the newest day start at least 48 h old
    assert days[0].isoformat() == "2030-03-01" and days[-1].isoformat() == "2030-03-03"
    assert len(entries) == 3 * 24
    assert entries[datetime(2030, 3, 2, 17, tzinfo=UTC)] == "gfas_20300302"
    _url, before = source.data_store_listing(row, datetime(2002, 12, 1, tzinfo=UTC), now=now)
    assert before == {}


def test_a_missing_key_is_refused_with_the_remedy(monkeypatch, tmp_path):
    monkeypatch.delenv("ADS_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    with pytest.raises(source.EmissionSourceError) as refused:
        source.data_store_key(_row())
    text = str(refused.value)
    assert "ADS_API_KEY" in text and "~/.adsapirc" in text and "gbbepx" in text
    monkeypatch.setenv("ADS_API_KEY", "made-up-token")
    assert source.data_store_key(_row()) == ("made-up-token", "$ADS_API_KEY")


def _require_rust():
    from woof import netcdf_bridge, obs_regrid_bridge as bridge
    from woof.io import nc_writer_bridge as writer
    try:
        bridge._sum_library()
        writer.load()
        netcdf_bridge.resolve_netcdf_bin()
    except (RuntimeError, OSError) as error:
        pytest.skip(f"Rust NetCDF writer/decoder and cell-sum library required: {error}")
    return writer


def _write_member(path, day, lat, lon, fields):
    writer = _require_rust()
    schema = writer.ClassicSchema()
    t = schema.def_dim("valid_time", 1)
    y = schema.def_dim("latitude", lat.size)
    x = schema.def_dim("longitude", lon.size)
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    arrays = {}
    for name, dims, values, units in [
            ("valid_time", [t], np.array([(day - epoch).total_seconds()]),
             "seconds since 1970-01-01"),
            ("latitude", [y], lat, "degrees_north"),
            ("longitude", [x], lon, "degrees_east"),
            *((name, [t, y, x], values[None], units) for name, (values, units) in fields.items())]:
        var = schema.def_var(name, "f8", dims)
        schema.put_var_attr(var, "units", units)
        arrays[var] = values
    with schema.create(path) as tape:
        for var, values in arrays.items():
            tape.write_var(var, values)


def _synthetic_day(tmp_path, day):
    """A made-up north-to-south, 0..360 east grid split over two members,
    as a data store's zip of NetCDFs."""
    lat = 10.75 - 0.1 * np.arange(8)          # north to south
    lon = 20.05 + 0.1 * np.arange(9)
    flux = np.zeros((8, 9))
    frp = np.zeros((8, 9))
    top = np.zeros((8, 9))
    bottom = np.zeros((8, 9))
    for (i, j, f, t, b) in ((3, 4, 2.0e-9, 4000.0, 1000.0), (5, 2, 1.0e-9, 2500.0, 500.0)):
        flux[i, j], frp[i, j], top[i, j], bottom[i, j] = f, 50.0, t, b
    one, two = tmp_path / "member_a.nc", tmp_path / "member_b.nc"
    _write_member(one, day, lat, lon, {"pm2p5fire": (flux, "kg m**-2 s**-1"),
                                       "frpfire": (frp, "W m**-2")})
    _write_member(two, day, lat, lon, {"apt": (top, "m"), "apb": (bottom, "m")})
    archive = tmp_path / "store.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.write(one, one.name)
        out.write(two, two.name)
    return archive, lat, lon, flux


class _FakeClient:
    """Stands in for cdsapi.Client: records the request, returns the zip."""
    requests = []

    def __init__(self, archive):
        self.archive = archive

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self

    def retrieve(self, dataset, request):
        type(self).requests.append((dataset, request))
        return self

    def download(self, target):
        Path(target).write_bytes(self.archive.read_bytes())


def test_a_data_store_day_is_fetched_once_and_ingested_from_its_members(tmp_path, monkeypatch):
    day = datetime(2030, 3, 2, tzinfo=UTC)
    archive, lat, lon, flux = _synthetic_day(tmp_path, day)
    monkeypatch.setenv("ADS_API_KEY", "made-up-token")
    monkeypatch.setattr(source, "data_store_listing", lambda row, hour, now=None: (
        "store", {day + timedelta(hours=h): "gfas_20300302" for h in range(24)}))
    client = _FakeClient(archive)
    cache = tmp_path / "cache"
    path, receipt = source.data_store_fetch(_row(), day + timedelta(hours=7), cache,
                                            client_factory=client)
    assert path.is_dir() and sorted(p.name for p in path.iterdir()) == ["member_a.nc", "member_b.nc"]
    dataset, request = _FakeClient.requests[-1]
    assert dataset == "cams-global-fire-emissions-gfas"
    assert request["date"] == ["2030-03-02/2030-03-02"]
    assert "altitude_of_plume_top" in request["variable"]
    assert client.kwargs["key"] == "made-up-token"
    count = len(_FakeClient.requests)
    again, _ = source.data_store_fetch(_row(), day + timedelta(hours=20), cache,
                                       client_factory=client)
    assert again == path and len(_FakeClient.requests) == count

    mlat, mlon = np.meshgrid(10.12 + 0.027 * np.arange(18), 20.12 + 0.027 * np.arange(22),
                             indexing="ij")
    fields, receipts = source.ingest(
        _row(), path, ["PM25", "FRP", "APT", "APB"], latitude=mlat, longitude=mlon,
        map_factors=np.ones(mlat.shape), dx_m=3000.0, max_distance_m=3000.0,
        valid_hour=day + timedelta(hours=7))
    south = lat[::-1]
    glat, glon = np.meshgrid(south, lon, indexing="ij")
    area = source.cell_area_m2(glat, glon)
    flux_south = flux[::-1]
    want = 3600.0 * float((flux_south * area).sum())
    assert receipts["PM25"]["total_source_mass"] == pytest.approx(want, rel=1e-12)
    assert float(fields["PM25"].sum()) == pytest.approx(want, rel=1e-9)
    # heights: each fire's own where only its mass lands, zero elsewhere
    burning = fields["PM25"] > 0
    assert set(np.round(np.unique(fields["APT"][burning]), 6)) <= {2500.0, 4000.0}
    assert np.all(fields["APT"][~burning] == 0)
    assert np.all(fields["APB"][burning] < fields["APT"][burning])
    # FRP: W m-2 x cell area, in MW
    assert float(fields["FRP"].max()) == pytest.approx(50.0 * area.max() * 1e-6, rel=1e-3)


def test_heights_shared_by_two_fires_are_their_mass_weighted_mean(tmp_path):
    day = datetime(2030, 3, 2, tzinfo=UTC)
    lat = 10.05 + 0.1 * np.arange(4)
    lon = 20.05 + 0.1 * np.arange(4)
    flux = np.zeros((4, 4)); top = np.zeros((4, 4)); bottom = np.zeros((4, 4))
    flux[1, 1], top[1, 1] = 3.0e-9, 1000.0
    flux[1, 2], top[1, 2] = 1.0e-9, 3000.0
    folder = tmp_path / "gfas_20300302"
    folder.mkdir()
    _write_member(folder / "data.nc", day, lat, lon, {
        "pm2p5fire": (flux, "kg m**-2 s**-1"), "frpfire": (flux * 0, "W m**-2"),
        "apt": (top, "m"), "apb": (bottom, "m")})
    # one coarse model cell (0.5 deg) receives both fires
    mlat, mlon = np.array([[10.2]]), np.array([[20.2]])
    fields, _ = source.ingest(_row(), folder, ["PM25", "APT"], latitude=mlat, longitude=mlon,
                              map_factors=np.ones((1, 1)), dx_m=55000.0, max_distance_m=55000.0)
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    area = source.cell_area_m2(glat, glon)
    m1, m2 = 3.0e-9 * area[1, 1], 1.0e-9 * area[1, 2]
    assert float(fields["APT"][0, 0]) == pytest.approx((m1 * 1000.0 + m2 * 3000.0) / (m1 + m2),
                                                     rel=1e-9)


def _numpy_device(monkeypatch):
    monkeypatch.setattr(plume, "_device", lambda: np)


def test_height_bounds_loft_the_plume_part_above_the_lowest_layer(monkeypatch):
    _numpy_device(monkeypatch)
    nz = 6
    # w-level altitudes above sea level of three columns on 200 m terrain
    z = (200.0 + np.array([0, 100, 300, 700, 1500, 3000, 6000], np.float32))[:, None, None]
    z = np.broadcast_to(z, (nz + 1, 1, 3)).astype(np.float32).copy()
    top = np.array([[1800.0, 250.0, 2000.0]], np.float32)       # 2nd: inside layer 0
    bottom = np.array([[600.0, 0.0, 0.0]], np.float32)
    k_min, k_max, frac, plume_top = plume.height_bounds(z, top, bottom)
    # column 0: bottom 600 m is in layer 2 (500..900), top 1800 m in layer 4 (1700..3200)
    assert (k_min[0, 0], k_max[0, 0], frac[0, 0]) == (3, 6, pytest.approx(1.0))
    assert plume_top[0, 0] == 1600.0          # above the 200 m ground
    # column 1: the top lies below the first interface (300 m): surface
    assert (k_min[0, 1], k_max[0, 1], frac[0, 1], plume_top[0, 1]) == (1, 2, 0.0, 0.0)
    # column 2: from the ground; the part below 300 m stays at the surface
    assert k_min[0, 2] == 2 and k_max[0, 2] == 6
    # the plume below the 200 m ground does not count: depth 1800 m
    assert frac[0, 2] == pytest.approx((2000.0 - 300.0) / 1800.0)


def test_injection_heights_keep_the_column_mass_on_the_device():
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1).sum()
    except Exception as error:  # no device on this host
        pytest.skip(f"device arrays unavailable: {error}")
    from woof.core.chem_plumerise_cache import distribute_cached

    nz, ny, nx = 6, 2, 2
    z = (200.0 + np.array([0, 100, 300, 700, 1500, 3000, 6000], np.float32))
    z = cp.asarray(np.broadcast_to(z[:, None, None], (nz + 1, ny, nx)).copy())
    top = cp.asarray([[1800.0, 250.0], [2000.0, 0.0]], dtype=cp.float32)
    bottom = cp.asarray([[600.0, 0.0], [0.0, 0.0]], dtype=cp.float32)
    k_min, k_max, frac, _top = plume.height_bounds(z, top, bottom)
    ebu_in = cp.asarray([[[2.0, 3.0], [5.0, 7.0]]], dtype=cp.float32)
    ebu = cp.zeros((1, nz, ny, nx), dtype=cp.float32)
    columns = cp.arange(ny * nx, dtype=cp.int32)
    distribute_cached(columns, k_min, k_max, frac, ebu_in, z, ebu)
    out = cp.asnumpy(ebu)
    np.testing.assert_allclose(out.sum(axis=1), cp.asnumpy(ebu_in), rtol=1e-6)
    assert out[0, 0, 0, 0] == 0.0 and out[0, 2:5, 0, 0].sum() == pytest.approx(2.0, rel=1e-6)
    assert out[0, 0, 0, 1] == pytest.approx(3.0)                 # surface plume


def test_the_plume_step_takes_the_source_heights_instead_of_freitas(monkeypatch):
    from types import SimpleNamespace

    from woof.core import chem_fire

    _numpy_device(monkeypatch)
    nz, ny, nx = 6, 1, 3
    z = (200.0 + np.array([0, 100, 300, 700, 1500, 3000, 6000], np.float32))
    z = np.broadcast_to(z[:, None, None], (nz + 1, ny, nx)).astype(np.float32).copy()
    met = {name: np.ones((nz, ny, nx), np.float32) for name in plume.REQUIRES}
    met["z_at_w"] = z
    emitted = np.array([[[4.0, 0.0, 1.0]]], np.float32)
    top = np.array([[1800.0, 3000.0, 250.0]], np.float32)
    bottom = np.array([[600.0, 900.0, 0.0]], np.float32)
    monkeypatch.setattr(chem_fire, "plume_inputs", lambda ctx, ktau, dt=0.0: {
        "frp_inst": np.zeros((ny, nx), np.float32), "ebu_in": emitted,
        "plume_top_asl": top, "plume_bottom_asl": bottom})
    monkeypatch.setattr(plume, "launch", lambda *a, **k: pytest.fail("Freitas ran"))
    diag = {"plume_k_min": np.full((ny, nx), 5, np.int32),
            "plume_k_max": np.full((ny, nx), 6, np.int32),
            "plume_flam_frac": np.full((ny, nx), 0.5, np.float32),
            "plume_top": np.full((ny, nx), 9.0, np.float32)}
    row = SimpleNamespace(emissions=({"source": "gfas", "vertical": "plumerise"},))
    ctx = SimpleNamespace(
        table=SimpleNamespace(rows_for=lambda key: (row,)), cfg=SimpleNamespace(),
        diag=diag, frames=None, met=lambda name: met[name],
        clock=SimpleNamespace(curr_secs=3564.0), state=SimpleNamespace(chem=SimpleNamespace()))
    plume.step(ctx, 36.0, 100)
    assert diag["plume_k_min"].tolist() == [[3, 1, 1]]
    assert diag["plume_k_max"].tolist() == [[6, 2, 2]]
    assert diag["plume_flam_frac"][0, 0] == pytest.approx(1.0)
    # column 1 emits nothing: its old plume is retired to the surface
    assert diag["plume_flam_frac"][0, 1] == 0.0 and diag["plume_top"][0, 1] == 0.0
    # column 2's plume top lies inside the lowest layer: surface emission
    assert diag["plume_flam_frac"][0, 2] == 0.0
    assert ctx.state.chem.plume_ran_ktau == 100


def test_an_interrupted_day_is_replaced_and_a_non_netcdf_payload_refused(tmp_path, monkeypatch):
    day = datetime(2030, 3, 2, tzinfo=UTC)
    archive, *_ = _synthetic_day(tmp_path, day)
    monkeypatch.setenv("ADS_API_KEY", "made-up-token")
    monkeypatch.setattr(source, "data_store_listing", lambda row, hour, now=None: (
        "store", {day + timedelta(hours=h): "gfas_20300302" for h in range(24)}))
    cache = tmp_path / "cache"
    stale = cache / "gfas_20300302"
    stale.mkdir(parents=True)
    (stale / "partial.nc").write_bytes(b"CDF\x01 truncated")       # no receipt
    path, _ = source.data_store_fetch(_row(), day, cache, client_factory=_FakeClient(archive))
    assert sorted(p.name for p in path.iterdir()) == ["member_a.nc", "member_b.nc"]
    grib = tmp_path / "grib.bin"
    grib.write_bytes(b"GRIB" + b"\0" * 64)
    with pytest.raises(source.EmissionSourceError, match="not NetCDF"):
        source.data_store_fetch(_row(), day, tmp_path / "other", client_factory=_FakeClient(grib))


def test_a_fire_without_a_height_does_not_pull_the_mean_down(tmp_path):
    day = datetime(2030, 3, 2, tzinfo=UTC)
    lat = 10.05 + 0.1 * np.arange(4)
    lon = 20.05 + 0.1 * np.arange(4)
    flux = np.zeros((4, 4)); top = np.zeros((4, 4))
    flux[1, 1], top[1, 1] = 3.0e-9, 1000.0
    flux[1, 2], top[1, 2] = 1.0e-9, np.nan
    folder = tmp_path / "gfas_20300302"
    folder.mkdir()
    _write_member(folder / "data.nc", day, lat, lon, {
        "pm2p5fire": (flux, "kg m**-2 s**-1"), "frpfire": (flux * 0, "W m**-2"),
        "apt": (top, "m"), "apb": (np.zeros((4, 4)), "m")})
    fields, _ = source.ingest(_row(), folder, ["APT"], latitude=np.array([[10.2]]),
                              longitude=np.array([[20.2]]), map_factors=np.ones((1, 1)),
                              dx_m=55000.0, max_distance_m=55000.0)
    assert float(fields["APT"][0, 0]) == pytest.approx(1000.0, rel=1e-12)
