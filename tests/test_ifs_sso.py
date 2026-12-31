"""IFS subgrid-orography fields (woof.static.ifs_sso) from terrain: the Baines-Palmer definitions.

A ridge field h = A sin(k x') along a direction phi has every gradient along phi: anisotropy 0,
orientation phi, slope the rms gradient, standard deviation A / sqrt(2).  An isotropic field gives
anisotropy near 1.  Water and flat boxes get no drag (hstd = sig = 0).  The 30-arc-second reader
runs where WPS_GEOG's terrain is staged.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from woof.static import ifs_sso


def _ridge(phi, n=400, amp=300.0, wavelength=5000.0, spacing=50.0):
    y, x = np.mgrid[0:n, 0:n] * spacing
    s = x * np.cos(phi) + y * np.sin(phi)
    k = 2 * np.pi / wavelength
    h = amp * np.sin(k * s)
    g = amp * k * np.cos(k * s)
    return h, g * np.cos(phi), g * np.sin(phi)


@pytest.mark.parametrize("phi", [0.0, 0.4, -1.1, np.pi / 2])
def test_a_ridge_is_anisotropic_along_its_axis(phi):
    h, hx, hy = _ridge(phi)
    f = ifs_sso.sso_from_samples(h, hx, hy, np.zeros(h.size, int), 1)
    assert f["gamma"][0] < 1e-6
    # orientation is defined modulo pi
    d = (f["theta"][0] - phi + np.pi / 2) % np.pi - np.pi / 2
    assert abs(d) < 1e-9
    assert np.isclose(f["sig"][0], np.sqrt(np.mean(hx ** 2 + hy ** 2)), rtol=1e-12)
    assert np.isclose(f["hstd"][0], 300.0 / np.sqrt(2), rtol=0.02)


def test_isotropic_terrain_and_empty_boxes():
    rng = np.random.default_rng(3)
    hx, hy = rng.normal(size=(2, 200000)) * 0.1
    h = rng.normal(size=200000) * 100
    cell = np.r_[np.zeros(200000, int)]
    f = ifs_sso.sso_from_samples(h, hx, hy, cell, 3)
    assert f["gamma"][0] > 0.98
    for k, v in (("hstd", 0.0), ("sig", 0.0), ("gamma", 1.0), ("theta", 0.0)):
        assert f[k][1] == v and f[k][2] == v
    # NaN (water / missing) samples are left out
    g = ifs_sso.sso_from_samples([np.nan, 5.0], [0.1, 0.1], [0.0, 0.0], [0, 0], 1)
    assert g["hstd"][0] == 0.0 and np.isclose(g["sig"][0], 0.1)


def test_latlon_gradients_in_metres():
    lat = np.linspace(40, 41, 121)
    lon = np.linspace(10, 11, 121)
    d = 1.0 / 120
    h = 1000.0 * (lat[:, None] - 40.0) + 0.0 * lon[None, :]
    hx, hy = ifs_sso.latlon_gradients(h, lat, d, d)
    assert np.allclose(hx, 0.0)
    assert np.allclose(hy, 1000.0 / (ifs_sso.RA * np.deg2rad(1.0)), rtol=1e-12)


GEOG = Path(os.environ.get("WOOF_GEOG", Path.home() / ".local/share/woof/WPS_GEOG"))


@pytest.mark.skipif(not (GEOG / ifs_sso.TOPO_DATASET / "index").is_file(), reason="WPS_GEOG 30\" terrain not staged")
def test_alps_against_the_open_ocean():
    # Alps near Zermatt (46.0 N, 7.75 E) and the mid-Atlantic (30 N, 40 W), 25 km boxes
    f = ifs_sso.sso_for_boxes(GEOG, [46.0, 30.0], [7.75, -40.0], 25e3)
    assert f["hstd"][0] > 300.0 and f["sig"][0] > 0.2 and 0.0 <= f["gamma"][0] <= 1.0
    assert -np.pi / 2 <= f["theta"][0] <= np.pi / 2
    assert f["hstd"][1] < 50.0
