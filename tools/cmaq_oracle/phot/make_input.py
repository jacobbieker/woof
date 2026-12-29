"""Columns for run_phot: python make_input.py OUT COLUMNS LEVELS SEED.  Every zenith angle, clear to overcast, all
hydrometeors, convective cloud, aerosol, snow, sea ice, poles and tropics, MODIS land use."""
import sys

import numpy as np


def columns(n, nz, seed):
    rng = np.random.default_rng(seed)
    f = np.float32
    lat = np.linspace(-88.0, 88.0, n)
    lon = rng.uniform(-179.0, 179.0, n)
    height = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(5.0, 2500.0, n))
    use = np.zeros((20, n))
    for c in range(n):  # one to three categories; every third column has sea
        kinds = rng.choice(20, 1 + c % 3, replace=False)
        if c % 3 == 0:
            kinds[0] = 16
        use[kinds, c] = rng.dirichlet(np.ones(len(kinds)))
    seaice = np.where(np.abs(lat) > 55.0, rng.uniform(0.0, 1.0, n), 0.0)
    snow = np.where(np.abs(lat) > 40.0, rng.uniform(0.0, 1.0, n), 0.0)
    part = np.where(np.arange(n) % 4 == 1, rng.uniform(0.05, 0.6, n), 0.0)
    face = 30000.0 * (np.linspace(0.0, 1.0, nz + 1)[:, None] ** 1.8) * rng.uniform(0.7, 1.1, n)
    zf, zh = face[1:], 0.5 * (face[1:] + face[:-1])
    ta = np.maximum(303.0 - 0.45 * np.abs(lat) - 6.5e-3 * zh, 205.0) + rng.uniform(-4.0, 4.0, zh.shape)
    pres = 101325.0 * np.exp(-(zh + height) / 7600.0)
    dens = pres / (287.0 * ta)
    qv = 0.015 * np.exp(-zh / 2200.0) * rng.uniform(0.2, 1.0, zh.shape)
    wet = np.arange(n) % 3 != 0
    cover = np.where((rng.random(zh.shape) < 0.45) & (zh < 14000.0) & wet, rng.choice([0.02, 0.3, 0.8, 1.0], zh.shape), 0.0)
    water = lambda top, cold: np.where(((ta < 268.0) if cold else (ta > 245.0)) & (rng.random(zh.shape) < 0.7),
                                       top * 10.0 ** rng.uniform(-3.0, 0.0, zh.shape), 0.0)
    qc, qr, qg, qi, qs = water(1e-3, 0), water(2e-3, 0), water(1e-3, 1), water(2e-4, 1), water(1e-3, 1)
    o3 = 0.03 + 8.0 / (1.0 + np.exp((22000.0 - zh) / 2500.0)) * rng.uniform(0.7, 1.2, n)
    no2 = 1e-4 + 0.03 * np.exp(-zh / 800.0) * rng.random(n)
    aero = np.zeros((3, 7, nz, n))
    wave = np.array([294.59, 303.151, 310.007, 316.434, 333.076, 381.997, 607.723])[:, None, None]
    aero[0] = 2e-4 * np.exp(-zh / 1500.0) * rng.random(n) * (300.0 / wave) ** 1.3
    aero[1] = aero[0] * rng.uniform(0.75, 0.99, zh.shape)
    aero[2] = rng.uniform(0.5, 0.75, zh.shape)
    aero[:, :, :, ::5] = 0.0
    deep = (part > 0.0) & (zh > 600.0) & (zh < 9000.0)
    sub = np.stack([np.where(zh < 9000.0, part, 0.0) * (rng.random(zh.shape) < 0.85),
                    deep * 6e-4 * (ta > 253.0), deep * 2e-4 * (ta < 268.0), ~deep * 5e-4 * (ta > 273.0) * (part > 0.0),
                    ~deep * 2e-4 * (ta < 273.0) * (part > 0.0)])
    parts = (lat, lon, height, seaice, snow, part, use, zh, zf, dens, ta, pres, qv, qc, qr, qg, qi, qs, cover, o3, no2, aero, sub)
    return np.concatenate([np.asarray(a, f).ravel() for a in parts])


if __name__ == "__main__":
    columns(*(int(a) for a in sys.argv[2:5])).tofile(sys.argv[1])
