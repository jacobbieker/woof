# SPDX-License-Identifier: Apache-2.0
"""Capture the tripolar exchange's words: ``python capture.py OUT.npz`` (host numpy, float64, no flight or site data).

Scenario: idealized Murray tripolar ocean, a Fibonacci-sphere atmosphere (generators as hex cells), fixed fields.
Words: weights, to_ocean (plain, spread), to_atmosphere, vector remap both ways (grid frame and geographic),
route_runoff, integrals and the coupling_books scalars. Returns the dict of arrays.
"""
from __future__ import annotations

import sys

import numpy as np


def scenario(n_atm: int = 700):
    from woof.globe.ocean_dyn.exchange import Exchange, build_weights, coupling_books
    from woof.globe.ocean_dyn.tripolar import idealized_tripolar

    grid = idealized_tripolar(nx=24, ny_south=4, ny_merc=8, ny_bipolar=6, nz=4, pole_island_deg=6.0)
    k = np.arange(n_atm, dtype=np.float64) + 0.5
    lat = np.degrees(np.arcsin(1.0 - 2.0 * k / n_atm))
    lon = np.degrees((np.pi * (1.0 + 5.0 ** 0.5) * k) % (2.0 * np.pi)) - 180.0
    xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                    np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], axis=-1)
    area = np.full(n_atm, 4.0 * np.pi * 6371220.0 ** 2 / n_atm)
    sea = (np.sin(np.radians(3.0 * lon) + 0.7) + np.cos(np.radians(2.0 * lat)) > -0.4) & (lat > -78.0)
    w = build_weights(grid, xyz, sea, ns=3, atm_area_m2=area)
    ex = Exchange(w, atm_area_m2=area, grid=grid, atm_lat_deg=lat, atm_lon_deg=lon)
    r = np.radians
    heat = 120.0 * np.cos(r(lat)) - 40.0 * np.sin(r(2.0 * lon))
    water = 3.0e-5 * np.sin(r(lat) * 3.0) + 1.0e-5
    ue, vn = 8.0 * np.cos(r(lat)) + 2.0 * np.sin(r(lon)), -5.0 * np.sin(r(lat) * 2.0) + np.cos(r(lon))
    runoff = np.where(sea, 0.0, 1.0e-5 * (1.0 + np.cos(r(lon))))
    out = {"lat": lat, "lon": lon, "atm_sea": sea.astype(np.int8), "atm_area": area}
    for name in ("wet_index", "area_o", "a2o_indptr", "a2o_cols", "a2o_w", "o2a_indptr", "o2a_cols", "o2a_w", "s_area",
                 "overlap_area", "owned"):
        out["w_" + name] = np.asarray(getattr(w, name))
    out["heat_ocean_plain"] = ex.to_ocean(heat)
    out["heat_ocean_spread"] = ex.to_ocean(heat, spread=True)
    out["spread_residual"] = np.asarray(ex.last_residual, dtype=np.float64)
    out["water_ocean_spread"] = ex.to_ocean(water, spread=True)
    out["heat_back"] = ex.to_atmosphere(out["heat_ocean_spread"])
    uo, vo = ex.to_ocean_vector(ue, vn)
    ug, vg = ex.to_ocean_vector(ue, vn, to_grid=False)
    out.update(vec_grid_u=uo, vec_grid_v=vo, vec_geo_u=ug, vec_geo_v=vg)
    ua, va = ex.to_atmosphere_vector(uo, vo)
    out.update(vec_back_u=ua, vec_back_v=va)
    routed = ex.route_runoff(runoff)
    out["runoff_routed"] = np.asarray(routed)
    out["integral_atm"] = np.asarray(ex.integral_atm(heat))
    out["integral_atm_own"] = np.asarray(ex.integral_atm(heat, own_area=True))
    out["integral_ocean"] = np.asarray(ex.integral_ocean(out["heat_ocean_spread"]))
    window = 900.0
    fc = {"q_ns": 0.7 * out["heat_ocean_spread"], "q_sw": 0.3 * out["heat_ocean_spread"], "fw": out["water_ocean_spread"]}
    books = coupling_books(ex, heat_atm_j_m2=heat * window, water_atm_kg_m2=water * window, fc=fc, window_s=window,
                           own_area=True)
    for key in sorted(books):
        if isinstance(books[key], float):
            out["books_" + key] = np.asarray(books[key], dtype=np.float64)
    return out


if __name__ == "__main__":
    np.savez_compressed(sys.argv[1], **scenario())
