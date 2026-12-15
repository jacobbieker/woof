"""The GK-2A AMI reader of woof/obs/geo_icechunk.py against a local mirror.

The mirror is built with icechunk's local storage in the layout of
``bkr/geo/virtualized/gk2a_ami_fd_<channel>`` (KMA's level-1B arrays:
12-bit counts under two quality bits, per-scan CGMS navigation, the
calibration constants as group attributes), on a coarse grid.  No network,
no data in the repository.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

icechunk = pytest.importorskip("icechunk")
zarr = pytest.importorskip("zarr")

from woof.obs import geo_icechunk as geo  # noqa: E402
from woof.obs.imager_scene import geostationary_view  # noqa: E402

N = 400                                   # columns per side in the mirror (5500 on the real 2 km grid)
CFAC = 20425338.0 * N / 5500.0            # the 2 km grid's column factor, scaled to the mirror
SUB_LON = 128.2
H, C, K = 6.62607015e-34, 299792458.0, 1.380649e-23
WAVELENGTH_UM = 6.2445
GAIN, OFFSET = 0.0122, -1.6


def _write_store(path, times, *, count=1000, wavelength=WAVELENGTH_UM, bad=((50, 60),)):
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    root = zarr.group(store=session.store)
    root.attrs.update({"DN_to_Radiance_Gain": GAIN, "DN_to_Radiance_Offset": OFFSET, "light_speed": C,
                       "Plank_constant_h": H, "Boltzmann_constant_k": K, "Teff_to_Tbb_c0": 0.0,
                       "Teff_to_Tbb_c1": 1.0, "Teff_to_Tbb_c2": 0.0, "channel_center_wavelength": wavelength})
    raw = np.full((len(times), N, N), count, dtype=np.uint16)
    for r, c in bad:                      # a quality flag on top of a valid count
        raw[:, r, c] = (1 << 12) | count
    raw[:, 0, :] = 0                      # zero radiance after the offset: no temperature
    px = root.create_array("image_pixel_values", shape=raw.shape, dtype=raw.dtype, chunks=(1, 100, N),
                           attributes={"number_of_valid_bits_per_pixel": 12})
    px[...] = raw
    j2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    secs = np.array([(w - j2000).total_seconds() for w in times], dtype="f8")
    for name, values in (("t", secs), ("t_end", secs + 590.0)):
        a = root.create_array(name, shape=values.shape, dtype=values.dtype, chunks=values.shape,
                              attributes={"units": "seconds since 2000-01-01 12:00:00.0"})
        a[...] = values
    nav = {"cfac": CFAC, "lfac": -CFAC, "coff": (N + 1) / 2.0, "loff": (N + 1) / 2.0,
           "sub_longitude": np.radians(SUB_LON), "satellite_height": 42164000.0,
           "earth_equatorial_radius": 6378137.0, "earth_polar_radius": 6356752.3}
    for k, v in nav.items():
        values = np.full(len(times), v, dtype="f8")
        a = root.create_array(f"nav_{k}", shape=values.shape, dtype=values.dtype, chunks=values.shape)
        a[...] = values
    session.commit("test store")


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(geo, "_AHI_COLUMNS", N)


@pytest.fixture()
def mirror(tmp_path):
    root = tmp_path / "geo"
    base = root / "virtualized"
    base.mkdir(parents=True)
    t0 = datetime(2026, 3, 1, 0, 0, 30, tzinfo=timezone.utc)
    scans = [t0, t0 + timedelta(minutes=10), t0 + timedelta(minutes=20)]
    _write_store(base / "gk2a_ami_fd_wv063.icechunk", scans)
    _write_store(base / "gk2a_ami_fd_ir105.icechunk", scans, count=3000, wavelength=10.3775)
    _write_store(base / "gk2a_ami_fd_wv063_2025-12-31.icechunk",
                 [datetime(2025, 6, 1, tzinfo=timezone.utc)], count=900)
    return root


def _radiance(t_k, wavelength_um):
    """Planck radiance in mW m-2 sr-1 (cm-1)-1 at the channel's centre wavenumber."""
    wn = 1.0 / (wavelength_um * 1.0e-6)
    return 2.0 * H * C * C * wn ** 3 / np.expm1(H * C * wn / (K * t_k)) * 1.0e5


def test_segments_are_listed_dated_first(mirror):
    names = geo.list_stores("virtualized", str(mirror))
    assert [s.name for s in geo.gk2a_segments(8, names=names)] == [
        "gk2a_ami_fd_wv063_2025-12-31", "gk2a_ami_fd_wv063"]
    assert [s.name for s in geo.gk2a_segments(13, names=names)] == ["gk2a_ami_fd_ir105"]
    assert geo.gk2a_segments(8, names=["himawari9_isatss_C08"]) == []


def test_a_scene_is_calibrated_quality_screened_and_navigated(mirror, tmp_path):
    scene = geo.read_gk2a_scene("2026-03-01T00:11Z", channels=("C08", "10400"), bbox=(120, 25, 140, 45),
                                root=str(mirror), cache=tmp_path / "cache")
    assert set(scene.values) == {6200, 10400}
    for nm, count, wl in ((6200, 1000, WAVELENGTH_UM), (10400, 3000, 10.3775)):
        v = scene.values[nm]
        ok = np.isfinite(v)
        assert ok.any()
        # the brightness temperature is the one whose Planck radiance is the count's radiance
        assert np.allclose(_radiance(v[ok].astype("f8"), wl), GAIN * count + OFFSET, rtol=1e-4)
    prov = scene.provenance["channels"]["C08"]
    assert prov["time_index"] == 1 and prov["store"] == "gk2a_ami_fd_wv063"
    p = scene.platforms[0]
    assert (p.name, p.family, p.crtm_sensor) == ("GK-2A", "ami", "ami_gk2a") and abs(p.sub_longitude_deg - SUB_LON) < 1e-9
    inside = (scene.lat >= 25) & (scene.lat <= 45) & (scene.lon >= 120) & (scene.lon <= 140)
    assert inside.sum() > 50
    # rows run north first, and the view angles are the sub-longitude's
    col = np.nanmean(scene.lat, axis=1)
    assert col[0] > col[-1]
    zen, _, _ = geostationary_view(scene.lat, scene.lon, SUB_LON)
    ok = np.isfinite(scene.lat)
    assert np.allclose(scene.view_zenith[ok], zen[ok])


def test_the_whole_disc_has_its_sub_point_and_screened_pixels(mirror):
    scene = geo.read_gk2a_scene("2026-03-01T00:00Z", channels=(8,), root=str(mirror), use_cache=False)
    v = scene.values[6200]
    assert np.isnan(v[0]).all()                 # zero radiance
    assert np.isnan(v[50, 60])                  # quality bits set
    near = np.nanargmin(np.abs(scene.lat) + np.abs(scene.lon - SUB_LON))
    assert abs(scene.lon.ravel()[near] - SUB_LON) < 0.5 and abs(scene.lat.ravel()[near]) < 0.5


def test_the_dated_segment_serves_an_older_case_and_reflective_channels_are_refused(mirror):
    scene = geo.read_gk2a_scene("2025-06-01T00:02Z", channels=(8,), bbox=(120, 25, 140, 45), root=str(mirror),
                                use_cache=False)
    assert scene.provenance["channels"]["C08"]["store"] == "gk2a_ami_fd_wv063_2025-12-31"
    with pytest.raises(geo.GeoIcechunkError):
        geo.read_gk2a_scene("2026-03-01T00:10Z", channels=(3,), bbox=(120, 25, 140, 45), root=str(mirror),
                            use_cache=False)
    with pytest.raises(geo.GeoIcechunkError):
        geo.read_gk2a_scene("2026-05-01T00:00Z", channels=(8,), bbox=(120, 25, 140, 45), root=str(mirror),
                            use_cache=False)
