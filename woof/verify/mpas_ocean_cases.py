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
- :func:`wind_work`: the rate the wind stress works on the surface layer's
  flow, sum over edges of tau.n u_1 dcEdge dvEdge / 2 (W; the wind stress
  of the edge's two cells projected on its normal): positive for a flow
  the wind drives (soma's double gyre, ziso's circumpolar jet);
- :func:`surface_kinetic_energy`: the area-weighted mean kinetic energy
  of the top layer (m^2 s^-2);
- :func:`case_metrics`: the C6 metrics of the lock exchange, the
  baroclinic channel, the sea mount, soma and ziso from a run's records;
- :func:`record_words` and :func:`word_digest_mismatches`: an output
  record's words as SHA-256 digests (each field whole and level by level),
  the word-for-word gate of soma and ziso, whose records (tens of MB each)
  the fixture does not keep.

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


def wind_work(normal_velocity: np.ndarray, init: dict) -> float:
    """The wind stress's work on the top layer (W): over the edges between
    two cells, tau.n u_1 dcEdge dvEdge / 2, tau.n the mean of the two
    cells' (windStressZonal, windStressMeridional) on the edge's normal
    (``angleEdge`` from east, or from x on a plane)."""
    on = np.asarray(init["cellsOnEdge"])
    inner = (on[:, 0] > 0) & (on[:, 1] > 0)
    a, b = on[inner, 0] - 1, on[inner, 1] - 1
    taux = 0.5 * (init["windStressZonal"][a] + init["windStressZonal"][b])
    tauy = 0.5 * (init["windStressMeridional"][a] + init["windStressMeridional"][b])
    angle = init["angleEdge"][inner]
    tau_n = taux * np.cos(angle) + tauy * np.sin(angle)
    u1 = np.asarray(normal_velocity, dtype=np.float64)[inner, 0]
    return float(np.sum(tau_n * u1 * init["dcEdge"][inner] * init["dvEdge"][inner] * 0.5))


def surface_kinetic_energy(kinetic_energy_cell: np.ndarray, area_cell: np.ndarray) -> float:
    """The area-weighted mean of the top layer's kineticEnergyCell (m^2 s^-2)."""
    ke = np.asarray(kinetic_energy_cell, dtype=np.float64)[:, 0]
    return float(np.sum(ke * area_cell) / np.sum(area_cell))


def wind_driven_metrics(records: dict, times: np.ndarray, init: dict) -> dict:
    """A wind-driven case started from rest (soma, ziso): the wind work
    averaged over the records after the first (an inertial oscillation
    averages out) and the top layer's kinetic energy at the first and last
    records."""
    work = [wind_work(u, init) for u in records["normalVelocity"][1:]]
    ke = [surface_kinetic_energy(k, init["areaCell"]) for k in records["kineticEnergyCell"]]
    return {"wind_work_mean": float(np.mean(work)), "surface_ke_first": ke[0], "surface_ke_last": ke[-1]}


#: the standard cases' metrics (plan C6): case -> f(records, times, init)
METRICS = {"lock_exchange": lock_exchange_metrics, "baroclinic_channel": channel_metrics,
           "sea_mount": sea_mount_metrics, "soma": wind_driven_metrics, "ziso": wind_driven_metrics}
#: the output records the metrics read, and the init (and forcing) file fields
RECORD_KEYS = ("density", "layerThickness", "temperature", "normalVelocity", "kineticEnergyCell")
INIT_KEYS = ("areaCell", "maxLevelCell", "cellsOnEdge", "yCell", "nEdgesOnCell", "angleEdge", "dcEdge", "dvEdge")
FORCING_KEYS = ("windStressZonal", "windStressMeridional")


def case_metrics(case: str, records: dict, times: np.ndarray, init: dict) -> dict:
    """``case``'s metrics from its output ``records`` (``density``,
    ``layerThickness``, ``temperature``, ``normalVelocity`` by record) at
    ``times`` (s from the start; the first record on startup) and its init
    file's :data:`INIT_KEYS` (with the forcing file's :data:`FORCING_KEYS`
    for soma and ziso)."""
    return {k: float(v) for k, v in METRICS[case](records, times, init).items()}


def _digest(a: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(f"<u{a.dtype.itemsize}").tobytes()).hexdigest()


def record_words(record: dict) -> dict:
    """One output record's words (``record``: field -> array of that record)
    as SHA-256 digests of their little-endian bit patterns: the field whole
    (with its dtype and shape) and, for a field with levels (the last
    dimension), each level."""
    out = {}
    for name, value in record.items():
        a = np.asarray(value)
        entry = {"dtype": a.dtype.str, "shape": list(a.shape), "sha256": _digest(a)}
        if a.ndim == 2:
            entry["levels"] = [_digest(a[:, k]) for k in range(a.shape[1])]
        out[name] = entry
    return out


def word_digest_mismatches(record: dict, words: dict) -> dict:
    """The fields of ``record`` whose words differ from :func:`record_words`'
    ``words``: field -> the levels (0-based) that differ, or ``"all"``."""
    got = record_words({name: record[name] for name in words})
    bad = {}
    for name, want in words.items():
        g = got[name]
        if (g["dtype"], g["shape"], g["sha256"]) == (want["dtype"], want["shape"], want["sha256"]):
            continue
        if "levels" in want and g["shape"] == want["shape"] and g["dtype"] == want["dtype"]:
            bad[name] = [k for k, (a, b) in enumerate(zip(g["levels"], want["levels"])) if a != b]
        else:
            bad[name] = "all"
    return bad
