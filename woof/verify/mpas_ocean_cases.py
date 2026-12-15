"""Physical checks on MPAS-Ocean standard-case runs (plan item C6).

Diagnostics of an ocean run's output records (``woof hex ocean run`` or
v8.4.2's own ``ocean_model``), on the cells' columns:

- :func:`reference_potential_energy`: the reference (background) potential
  energy of Ilicak et al. (2012) and Petersen et al. (2015), RPE = g
  sum(rho* z* V): every cell layer's volume sorted by density, the densest
  at the bottom, stacked over the domain's area (a flat-bottomed domain:
  the baroclinic channel, the lock exchange);
- :func:`rpe_rate`: the mean rate of RPE change per unit area (W m^-2)
  between two records, the measure Ilicak et al. (2012, their eddying
  channel) and Petersen et al. (2015, fig. 12) report;
- :func:`lock_exchange_front`: the bottom front of the lock exchange's cold
  water (the farthest cell centre, along the lock direction, whose bottom
  layer is colder than the mean of the two temperatures), as a distance
  from the lock;
- :func:`front_speed` and :func:`benjamin_front_speed`: a least-squares
  front speed and the hydrostatic theory's 1/2 sqrt(g' H) (Benjamin 1968,
  the reference both papers grade against);
- :func:`max_speed`: the largest horizontal speed |u| over every active
  edge level (the sea_mount's spurious velocity, Beckmann and Haidvogel
  1993);
- :func:`case_metrics`: the C6 metrics of the lock exchange, the
  baroclinic channel and the sea mount from a run's records.

Plain numpy on host arrays (this module imports nothing else, so the
fixture generator loads it by path); nothing here runs on the device.
"""
from __future__ import annotations

import numpy as np

#: mpas_constants' gravity
GRAVITY = 9.80616


def _active(max_level: np.ndarray, n_levels: int) -> np.ndarray:
    """``[cell, level]`` True where the level is in the cell's column."""
    return np.arange(n_levels)[None, :] < np.asarray(max_level)[:, None]


def reference_potential_energy(density: np.ndarray, layer_thickness: np.ndarray, area_cell: np.ndarray,
                               max_level_cell: np.ndarray) -> float:
    """RPE (J) of one record: ``density``, ``layer_thickness`` ``[nCells, nVertLevels]``."""
    density = np.asarray(density, dtype=np.float64)
    active = _active(max_level_cell, density.shape[1])
    volume = (np.asarray(layer_thickness, dtype=np.float64) * np.asarray(area_cell, dtype=np.float64)[:, None])
    rho, vol = density[active], volume[active]
    order = np.argsort(-rho, kind="stable")
    rho, vol = rho[order], vol[order]
    area = float(np.sum(np.asarray(area_cell, dtype=np.float64)))
    below = np.concatenate(([0.0], np.cumsum(vol)[:-1]))
    height = (below + 0.5 * vol) / area
    return float(GRAVITY * np.sum(rho * vol * height))


def rpe_rate(rpe_a: float, rpe_b: float, seconds: float, area: float) -> float:
    """The mean rate of RPE change per unit area (W m^-2) over ``seconds``."""
    return (rpe_b - rpe_a) / (seconds * area)


def lock_exchange_front(temperature_bottom: np.ndarray, position: np.ndarray, lock: float, cold: float,
                        warm: float) -> float:
    """How far (m) past ``lock`` the cold water has reached along the bottom."""
    cold_cells = np.asarray(temperature_bottom) < 0.5 * (cold + warm)
    if not np.any(cold_cells):
        return 0.0
    return float(np.max(np.asarray(position)[cold_cells]) - lock)


def front_speed(times: np.ndarray, fronts: np.ndarray) -> float:
    """The least-squares slope (m s^-1) of the front positions against time."""
    slope, _ = np.polyfit(np.asarray(times, dtype=np.float64), np.asarray(fronts, dtype=np.float64), 1)
    return float(slope)


def benjamin_front_speed(delta_rho: float, rho0: float, depth: float) -> float:
    """The hydrostatic lock-exchange front speed 1/2 sqrt(g' H), g' = g delta_rho / rho0."""
    return 0.5 * float(np.sqrt(GRAVITY * delta_rho / rho0 * depth))


def max_speed(normal_velocity: np.ndarray, max_level_edge_top: np.ndarray) -> float:
    """The largest |normalVelocity| over the edges' active levels (m s^-1)."""
    u = np.asarray(normal_velocity, dtype=np.float64)
    return float(np.max(np.abs(u[_active(max_level_edge_top, u.shape[1])])))


def max_level_edge_top(cells_on_edge: np.ndarray, max_level_cell: np.ndarray) -> np.ndarray:
    """``maxLevelEdgeTop`` as the forward mode derives it: the shallower of an
    edge's two cells, 0 on an edge to a missing cell (``cellsOnEdge`` 1-based,
    0 for none)."""
    on = np.asarray(cells_on_edge)
    mlc = np.concatenate(([0], np.asarray(max_level_cell)))
    return np.minimum(mlc[on[:, 0]], mlc[on[:, 1]])


def lock_exchange_metrics(records: dict, times: np.ndarray, init: dict) -> dict:
    """The lock exchange's bottom-front speed (1-12 h fit), its ratio to the
    hydrostatic theory, and the normalized RPE change at 17 h."""
    y, mlc = init["yCell"], init["maxLevelCell"]
    lock = y.min() + 0.5 * (y.max() - y.min())
    cells = np.arange(len(mlc))
    fronts = np.array([lock_exchange_front(t[cells, mlc - 1], y, lock, 5.0, 30.0)
                       for t in records["temperature"]])
    fit = (times >= 3600.0) & (times <= 12 * 3600.0)
    speed = front_speed(times[fit], fronts[fit])
    # the linear EOS's alpha 0.2 over the 25 degree difference; config_density0; the 20 m depth
    theory = benjamin_front_speed(0.2 * 25.0, 1026.0, 20.0)
    rpe = [reference_potential_energy(r, h, init["areaCell"], mlc)
           for r, h in zip(records["density"], records["layerThickness"])]
    at17 = int(np.argmin(np.abs(times - 17 * 3600.0)))
    return {"front_speed": speed, "front_speed_over_theory": speed / theory,
            "rpe_normalized_17h": (rpe[at17] - rpe[0]) / rpe[0]}


def channel_metrics(records: dict, times: np.ndarray, init: dict) -> dict:
    """The baroclinic channel's mean rate of RPE change (W m^-2) over the run."""
    rpe = [reference_potential_energy(r, h, init["areaCell"], init["maxLevelCell"])
           for r, h in zip(records["density"], records["layerThickness"])]
    return {"rpe_rate": rpe_rate(rpe[0], rpe[-1], times[-1] - times[0], float(np.sum(init["areaCell"])))}


def sea_mount_metrics(records: dict, times: np.ndarray, init: dict) -> dict:
    """The sea mount's largest spurious speed, at the last record."""
    top = max_level_edge_top(init["cellsOnEdge"], init["maxLevelCell"])
    return {"max_speed": max_speed(records["normalVelocity"][-1], top)}


#: the standard cases' metrics (plan C6): case -> f(records, times, init)
METRICS = {"lock_exchange": lock_exchange_metrics, "baroclinic_channel": channel_metrics,
           "sea_mount": sea_mount_metrics}


def case_metrics(case: str, records: dict, times: np.ndarray, init: dict) -> dict:
    """``case``'s metrics from its output ``records`` (``density``,
    ``layerThickness``, ``temperature``, ``normalVelocity`` by record) at
    ``times`` (s from the start; the first record on startup) and its init
    file's ``areaCell``, ``maxLevelCell``, ``cellsOnEdge``, ``yCell``."""
    return {k: float(v) for k, v in METRICS[case](records, times, init).items()}
