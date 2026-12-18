"""The two-resolution transition-noise gate of MPAS-Ocean's scale-aware settings (plan S2b).

A steady zonal flow (Williamson's test 2 in an unstratified ocean of one depth: ``u = U0 cos(lat)``,
the SSH in gradient balance) crosses a fine cap on a two-resolution sphere, the cap's edge a
transition band in which the cell width grows from the fine to the background spacing.  The run takes
``woof hex ocean preset --fit``'s settings for its mesh (mesh scaling on: del4 at the finest cells,
grown with ``meshDensity`` elsewhere).  The analyser measures the 2-dx noise of the change in
top-layer kinetic energy (each cell's change minus its neighbours' mean, rms over the cells whose
distance from the cap's centre is in the band): grid-scale structure the transition makes rather
than passing the flow through.  The same flow on the uniform background mesh, which a run without
the cap would use, is the reference.

THE GATE (``tests/test_mpas_ocean_transition.py``, slow): after two days (a) the transition band's
noise is at most :data:`IMPRINT_FACTOR` times the larger of the cap's and the far field's (the
``tools/hex_varres.py`` screen's factor), and (b) at most the same run's without mesh scaling.  The
uniform background mesh's noise in the same band is measured and reported, not gated: on the 240-60 km
mesh the band is about 7 times noisier than the uniform mesh after two days (8.6e-6 against 1.3e-6
m^2 s^-2, the flow's KE 4.7e-3), and the cap and the far field (5.3e-6 and 4.4e-6, so the band
sits at 1.6 times the larger) are about 3 times noisier than the uniform mesh's (1.8e-6, 1.3e-6).
Without mesh scaling the band is 9.4e-6.  The noise grows linearly in time and does not answer to the viscosity (del2 50 m^2/s
on top of the fit's del4 leaves it within 0.2 %; del4 ten times the fit's is unstable), so it is
TRiSK's truncation on the graded cells, not something the scale-aware settings can damp.  Meshes come
from ``rw_mpas_mesh`` (never committed).

This is woof-original verification; nothing here changes a default numeric result.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: the flow (m/s), depth (m), gravity, rotation and radius of the case (MPAS's constants)
U0, DEPTH, GRAVITY, OMEGA, RADIUS = 0.1, 4000.0, 9.80616, 7.29212e-5, 6371229.0
#: the gate's run length (hours), radii (km from the cap's centre: the cap, the band, the far
#: field) and the screen's factor (``tools/hex_varres.py``'s IMPRINT_FACTOR)
GATE_HOURS = 48.0
CAP_KM, BAND_KM, FAR_KM = (0.0, 1400.0), (1500.0, 2700.0), (3000.0, 6000.0)
IMPRINT_FACTOR = 2.0
#: the case's start
START = "2022-01-01_00:00:00"
#: the records the namelist adds to the fit's options
EXTRA_NAMELIST = f"""&time_management
    config_start_time = '{START}'
/
&eos
    config_eos_type = 'linear'
/
&pressure_gradient
    config_pressure_gradient_type = 'Jacobian_from_TS'
/
"""


def two_resolution_spec(*, background_km: float = 240.0, fine_km: float = 60.0, radius_km: float = 1500.0,
                        transition_km: float = 1200.0, centre=(0.0, 0.0)) -> dict:
    """An ``rw_mpas_mesh --spec`` for a fine cap on a uniform background."""
    return {"name": f"two-resolution {background_km:g}-{fine_km:g} km", "background_km": float(background_km),
            "regions": [{"shape": {"kind": "cap", "center_deg": [float(centre[0]), float(centre[1])],
                                   "radius_km": float(radius_km)},
                         "spacing_km": float(fine_km), "transition_km": float(transition_km)}]}


def zonal_flow_analysis(resolution_deg: float = 0.125):
    """The flow as a :class:`~woof.hex.mpas_ocean.global_init_v842.Analysis` (the init cell-means it)
    and a flat :class:`~woof.hex.mpas_ocean.global_init_v842.Bathymetry`.  A fine grid: each cell of
    the cap must hold many samples, or the cell means carry the sampling's noise into the start."""
    from woof.hex.mpas_ocean import global_init_v842 as gi

    lat = np.linspace(-90.0, 90.0, int(round(180.0 / resolution_deg)) + 1)
    lon = np.linspace(-180.0, 180.0, int(round(360.0 / resolution_deg)) + 1)
    phi = np.radians(lat)[:, None] * np.ones((1, lon.size))
    u = U0 * np.cos(phi)
    ssh = -(RADIUS * OMEGA * U0 + 0.5 * U0 * U0) * np.sin(phi) ** 2 / GRAVITY
    depth = np.array([0.0, 0.5 * DEPTH + 500.0, DEPTH + 1000.0])
    shape = (depth.size,) + u.shape
    analysis = gi.Analysis(lat=lat, lon=lon, depth=depth, temperature=np.full(shape, 10.0),
                           salinity=np.full(shape, 35.0), ssh=ssh, u=np.broadcast_to(u, shape).copy(),
                           v=np.zeros(shape), temperature_kind="potential", source="zonal flow (S2b gate)")
    bathymetry = gi.Bathymetry(lat=lat, lon=lon, elevation=np.full(u.shape, -DEPTH), source="flat")
    return analysis, bathymetry


def build_case(mesh_path, out_dir, *, n_levels: int = 4, scaling: bool = True, options: dict | None = None) -> Path:
    """The init file (kept when ``out_dir`` has one) and the namelist (the fit's options, then
    ``options``; ``scaling=False`` turns mesh scaling off) in ``out_dir``.  Returns the namelist's path."""
    from woof.hex.mpas_ocean import global_init_v842 as gi
    from woof.hex.mpas_ocean import presets

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init = out_dir / "init.nc"
    if not init.exists():
        analysis, bathymetry = zonal_flow_analysis()
        gi.build_init_file(mesh_path=mesh_path, bathymetry=bathymetry, analysis=analysis, out_path=init,
                           start_time=START,
                           options=gi.InitOptions(vertical_grid="uniform", n_levels=n_levels, max_depth=DEPTH,
                                                  ssh="analysis", velocity="analysis", smooth_topography=False))
    fit = presets.fit(init, "v842")
    chosen = {**fit["options"], **(options or {})}
    if not scaling:
        chosen["config_hmix_scaleWithMesh"] = False
    namelist = out_dir / "namelist.ocean"
    namelist.write_text(presets.namelist_text({**fit, "options": chosen}) + EXTRA_NAMELIST, encoding="utf-8")
    return namelist


def steps_for(namelist, hours: float) -> int:
    """The steps of ``config_dt`` that cover ``hours`` (rounded to the nearest)."""
    from woof.hex.mpas_ocean import forward_v842
    from woof.hex.mpas_ocean import stream_io_v842 as sio

    dt = forward_v842.interval_seconds(str(sio.read_namelist(namelist)["config_dt"]))
    return max(1, int(round(hours * 3600.0 / dt)))


def run_case(mesh_path, out_dir, *, hours: float, scaling: bool = True, options: dict | None = None) -> Path:
    """:func:`build_case` and ``hours`` of ``woof hex ocean run`` (:func:`steps_for`); returns ``out_dir``."""
    from woof.hex.mpas_ocean import run_v842

    out_dir = Path(out_dir)
    namelist = build_case(mesh_path, out_dir, scaling=scaling, options=options)
    run_v842.run(namelist=namelist, input=out_dir / "init.nc", out=out_dir / "run",
                 n_steps=steps_for(namelist, hours))
    return out_dir


# ---------------------------------------------------------------- the analyser (numpy only)


def kinetic_energy(u, *, cells_on_edge, dc_edge, dv_edge, area_cell) -> np.ndarray:
    """MPAS's cell kinetic energy of one layer's edge velocities: ``sum 0.25 dc dv u^2 / area``
    (``cells_on_edge`` 0-based, -1 for none)."""
    w = 0.25 * np.asarray(dc_edge) * np.asarray(dv_edge) * np.asarray(u, np.float64) ** 2
    ke = np.zeros(np.asarray(area_cell).shape[0])
    for side in (0, 1):
        cells = np.asarray(cells_on_edge)[:, side]
        ok = cells >= 0
        np.add.at(ke, cells[ok], w[ok])
    return ke / np.asarray(area_cell)


def two_dx_noise(field, *, cells_on_cell, n_edges_on_cell) -> np.ndarray:
    """Each cell's value minus its neighbours' mean (``cells_on_cell`` 0-based, -1 for none)."""
    f = np.asarray(field, np.float64)
    coc = np.asarray(cells_on_cell)
    have = (np.arange(coc.shape[1])[None, :] < np.asarray(n_edges_on_cell)[:, None]) & (coc >= 0)
    neighbours = np.where(have, f[np.where(have, coc, 0)], 0.0).sum(axis=1) / np.maximum(have.sum(axis=1), 1)
    return f - neighbours


def distance_km(lat, lon, centre) -> np.ndarray:
    """Great-circle distance (km) of cell centres (radians) from ``centre`` (degrees)."""
    lat0, lon0 = np.radians(centre)
    c = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0)
    return RADIUS * 1.0e-3 * np.arccos(np.clip(c, -1.0, 1.0))


def band_noise(case_dir, *, band_km, centre=(0.0, 0.0), record: int = -1) -> dict:
    """The rms 2-dx noise of the top layer's kinetic-energy change (``record`` against the start) over
    the cells ``band_km[0] <= distance <= band_km[1]``, with the cell count."""
    from woof.hex.mpas_ocean import stream_io_v842 as sio

    case_dir = Path(case_dir)
    init = sio.read_output(case_dir / "init.nc")
    out = sio.read_output(case_dir / "run" / "output.nc")
    mesh = {"cells_on_edge": np.asarray(init["cellsOnEdge"]).astype(np.int64) - 1,
            "dc_edge": init["dcEdge"], "dv_edge": init["dvEdge"], "area_cell": init["areaCell"]}
    u0 = np.asarray(out["normalVelocity"][0])[:, 0]
    u1 = np.asarray(out["normalVelocity"][record])[:, 0]
    change = kinetic_energy(u1, **mesh) - kinetic_energy(u0, **mesh)
    noise = two_dx_noise(change, cells_on_cell=np.asarray(init["cellsOnCell"]).astype(np.int64) - 1,
                         n_edges_on_cell=init["nEdgesOnCell"])
    r = distance_km(np.asarray(init["latCell"]), np.asarray(init["lonCell"]), centre)
    band = (r >= band_km[0]) & (r <= band_km[1])
    return {"rms": float(np.sqrt(np.mean(noise[band] ** 2))), "cells": int(band.sum()),
            "ke_rms": float(np.sqrt(np.mean(kinetic_energy(u0, **mesh)[band] ** 2)))}


__all__ = ["BAND_KM", "CAP_KM", "FAR_KM", "GATE_HOURS", "IMPRINT_FACTOR", "band_noise", "build_case", "distance_km", "kinetic_energy", "run_case", "steps_for", "two_dx_noise",
           "two_resolution_spec", "zonal_flow_analysis"]
