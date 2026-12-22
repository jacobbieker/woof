"""E3SM v3.2.0 MPAS-Ocean's Redi isoneutral tracer mixing (plan E2b).

With ``config_use_Redi``:

* :func:`init` is ``ocn_tracer_hmix_Redi_init``: ``RediKappa``
  (``config_Redi_closure`` 'constant' and 'equalGM' start at
  ``config_Redi_constant_kappa``; 'data' keeps the field as given) and
  ``RediHorizontalTaper`` ('none', 'ramp', which also ramps ``RediKappa``
  with ``dcEdge``, and 'RossbyRadius', which GM's bolus velocity sets);
* :func:`slopes` is ``ocn_GM_compute_Bolus_velocity``'s Redi part, before
  each step: the surface taper ``RediKappaSfcTaper``
  (``config_Redi_use_surface_taper``), the slope triads ``slopeTriadUp`` /
  ``slopeTriadDown`` from the in-situ expansion coefficients, tapered by
  ``config_Redi_maximum_slope`` (``config_Redi_use_slope_taper``) and by the
  mixed layer, their ``limiterUp`` / ``limiterDown`` and ``k33``
  (``config_disable_redi_k33`` zeroes it);
* :func:`tracer_tend` is ``ocn_tracer_hmix_Redi_tend`` inside the tracer
  tendency: the three horizontal terms (term 1 limited by
  ``config_Redi_limit_term1``; terms 2 and 3 in columns of
  ``config_Redi_min_layers_diag_terms`` levels or more), the quasi-monotone
  limiter (``config_Redi_use_quasi_monotone_limiter``,
  ``config_Redi_quasi_monotone_safety_factor``) and ``rediLimiterCount``;
* :func:`vmix_coefs` is ``ocn_tracer_vmix_coefs_redi``: k33 into
  ``vertDiffTopOfCell`` before the implicit tracer solve.

The kernels are redi.cu, appended to split_step.cu's module. E3SM's loops
are by cell, each cell writing its own side of each edge's triads; on a
mesh whose ``edgesOnCell`` disagree with ``cellsOnEdge`` they overwrite one
another, and :func:`check_mesh` refuses the mesh. Across an edge whose cells
share one level (or none) they read outside the column: correction
``woof_e3sm_redi_short_edges`` ('column', correct mode) keeps only the triads
inside the two columns (on a one-level edge only when both columns have the
diagonal terms, so that what one cell gains the other loses), and exact mode
refuses the mesh when it has an edge without a level, or a one-level edge at
a column with diagonal terms. On a one-level edge the tendency's top-level
and bottom-level blocks work on the same level and both add term 1, twice
the flux any other level gets: correction ``woof_e3sm_redi_one_level_edges``
('once', correct mode) adds it once, as v8.4.2 does.
"""
from __future__ import annotations

import numpy as np

from woof import quirk_corrections
from woof.hex.errors import ConfigurationRefusal

REDI_CLOSURES = ("constant", "equalGM", "data")
REDI_TAPERS = ("none", "ramp", "RossbyRadius")
SHORT_EDGES_KEY = "woof_e3sm_redi_short_edges"
ONE_LEVEL_KEY = "woof_e3sm_redi_one_level_edges"


def _text(configs: dict, knob: str, default: str) -> str:
    return str(configs.get(knob, default)).strip()


def on(configs: dict) -> bool:
    return bool(configs.get("config_use_Redi", False))


def short_edges(configs: dict) -> bool:
    """Correction ``woof_e3sm_redi_short_edges``: whether an edge with one
    level or none has only the triads inside its cells' columns ('column',
    correct mode), or is refused where E3SM would read outside them
    ('refuse', exact mode)."""
    value = str(quirk_corrections.option(configs, SHORT_EDGES_KEY)).strip()
    if value not in ("refuse", "column"):
        raise ConfigurationRefusal(knob=SHORT_EDGES_KEY, value=value, reason="not an option",
                                   declaration=f"{SHORT_EDGES_KEY} = 'refuse' | 'column'")
    return value == "column"


def one_level_once(configs: dict) -> bool:
    """Correction ``woof_e3sm_redi_one_level_edges``: whether an edge with one
    level gets the along-layer flux (term 1) once ('once', correct mode) or
    twice, as E3SM adds it ('twice', exact mode)."""
    value = str(quirk_corrections.option(configs, ONE_LEVEL_KEY)).strip()
    if value not in ("twice", "once"):
        raise ConfigurationRefusal(knob=ONE_LEVEL_KEY, value=value, reason="not an option",
                                   declaration=f"{ONE_LEVEL_KEY} = 'twice' | 'once'")
    return value == "once"


def check_config(configs: dict) -> None:
    """Refuse, by name, a Redi option ``ocn_tracer_hmix_Redi_init`` stops on."""
    if not on(configs):
        return
    short_edges(configs)
    one_level_once(configs)
    closure = _text(configs, "config_Redi_closure", "constant")
    if closure not in REDI_CLOSURES:
        raise ConfigurationRefusal(knob="config_Redi_closure", value=closure, reason="not an E3SM v3.2.0 Redi closure",
                                   declaration="config_Redi_closure = 'constant' | 'equalGM' | 'data'")
    taper = _text(configs, "config_Redi_horizontal_taper", "ramp")
    if taper not in REDI_TAPERS:
        raise ConfigurationRefusal(knob="config_Redi_horizontal_taper", value=taper,
                                   reason="not an E3SM v3.2.0 Redi taper",
                                   declaration="config_Redi_horizontal_taper = 'none' | 'ramp' | 'RossbyRadius'")


def check_mesh(mesh: dict, configs: dict) -> None:
    """Refuse a mesh E3SM's Redi loops cannot run on word for word: a cell
    (1..nCellsArray(3)) listing an edge it is not on, or one edge twice (two
    cells would write one side of the edge's triads, and the slopes would read
    levels outside the cell's column); a cell (1..nCellsArray(2)) whose
    neighbour across an edge (``cellsOnCell`` not the missing cell) is
    reached through an edge without a level, or, in a column of
    ``config_Redi_min_layers_diag_terms`` levels or more, through a one-level
    edge (the routine reads level 0); fewer than two levels. The last three
    are only refused under ``woof_e3sm_redi_short_edges = 'refuse'``."""
    def host(name):
        value = mesh[name]
        return value.get() if hasattr(value, "get") else np.asarray(value)

    column = short_edges(configs)
    nl = int(mesh["nVertLevels"])
    if nl < 2 and not column:
        raise ConfigurationRefusal(knob="config_use_Redi", value=True, reason="E3SM's Redi reads level 2 of each "
                                   "column: one-level meshes are not run",
                                   declaration=f"config_use_Redi = .false., or {SHORT_EDGES_KEY} = 'column'")
    counts = [int(x) for x in host("nCellsArray")]
    nc = int(mesh["nCells"])
    n_edges_on_cell, edges_on_cell = host("nEdgesOnCell"), host("edgesOnCell")
    cells_on_edge, cells_on_cell = host("cellsOnEdge"), host("cellsOnCell")
    top, max_level = host("maxLevelEdgeTop"), host("maxLevelCell")
    me = edges_on_cell.shape[1]
    n = counts[min(2, len(counts) - 1)]
    listed = np.arange(me)[None, :] < n_edges_on_cell[:n, None]
    edge = np.where(listed, edges_on_cell[:n] - 1, 0)
    cell = np.arange(1, n + 1)[:, None]
    off = listed & (cells_on_edge[edge, 0] != cell) & (cells_on_edge[edge, 1] != cell)
    ordered = np.sort(np.where(listed, edge, -2 - np.arange(me)[None, :]), axis=1)
    twice = (ordered[:, 1:] == ordered[:, :-1]).any(axis=1)
    bad = np.flatnonzero(off.any(axis=1) | twice) + 1
    if len(bad):
        raise ConfigurationRefusal(knob="config_use_Redi", value=True,
                                   reason=f"cells {bad[:8].tolist()} list an edge they are not on (or one edge "
                                   "twice): E3SM's Redi slopes would overwrite another cell's triads",
                                   declaration="a mesh whose edgesOnCell agree with cellsOnEdge")
    if column:
        return
    n = counts[min(1, len(counts) - 1)]
    listed = np.arange(me)[None, :] < n_edges_on_cell[:n, None]
    across = listed & (cells_on_cell[:n] != nc + 1)
    levels = top[np.where(listed, edges_on_cell[:n] - 1, 0)]
    deep = (max_level[:n] >= int(configs["config_Redi_min_layers_diag_terms"]))[:, None]
    bad = np.flatnonzero((across & ((levels < 1) | (deep & (levels < 2)))).any(axis=1)) + 1
    if len(bad):
        raise ConfigurationRefusal(knob="config_use_Redi", value=True,
                                   reason=f"cells {bad[:8].tolist()} reach a neighbour across an edge with no level "
                                   "(or one level, in a column with Redi's diagonal terms): E3SM's Redi tendency "
                                   "would read level 0", declaration=f"cellsOnCell = nCells+1 across land edges, or "
                                   f"{SHORT_EDGES_KEY} = 'column' (correct mode)")


def init(*, mesh: dict, diagnostics: dict, configs: dict, launch) -> None:
    """``ocn_tracer_hmix_Redi_init`` on edges 1..nEdges."""
    if not on(configs):
        return
    check_config(configs)
    check_mesh(mesh, configs)
    ne = int(mesh["nEdges"])
    closure = _text(configs, "config_Redi_closure", "constant")
    ramp = _text(configs, "config_Redi_horizontal_taper", "ramp") == "ramp"
    real = np.float64
    launch("ocn_redi_init_e3sm", ne, (
        diagnostics["RediKappa"], diagnostics["RediHorizontalTaper"], mesh["dcEdge"], np.int32(ne),
        np.int32(closure != "data"), real(configs["config_Redi_constant_kappa"]), np.int32(ramp),
        real(configs["config_Redi_horizontal_ramp_min"]), real(configs["config_Redi_horizontal_ramp_max"])))


def slopes(*, mesh: dict, state: dict, tracers: dict, diagnostics: dict, configs: dict, launch) -> None:
    """``ocn_GM_compute_Bolus_velocity``'s Redi part (after its resets of
    ``k33`` and ``RediKappaSfcTaper``): ``state`` holds time level 1's
    ``layerThickness`` and ``ssh``, ``tracers`` its ``activeTracers`` and
    the temperature and salinity indices."""
    import cupy as cp
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nl = int(m["nVertLevels"])
    counts = [int(x) for x in m["nCellsArray"]]
    group = tracers["activeTracers"]
    nt = int(group.shape[2])
    if configs.get("config_Redi_use_surface_taper", True):
        launch("ocn_redi_sfc_taper_e3sm", counts[-1], (
            d["RediKappaSfcTaper"], state["ssh"], d["zMid"], d["indMLD"], m["minLevelCell"], i32(counts[-1]),
            i32(nl)))
    cells = counts[min(2, len(counts) - 1)]
    work = cp.zeros(max(cells, 1) * 4 * (nl + 1), dtype=real)
    launch("ocn_redi_slopes_e3sm", cells, (
        d["k33"], d["slopeTriadUp"], d["slopeTriadDown"], d["limiterUp"], d["limiterDown"], work,
        state["layerThickness"], group, d["inSituThermalExpansionCoeff"], d["inSituSalineContractionCoeff"],
        d["indMLD"], m["dcEdge"], m["dvEdge"], m["nEdgesOnCell"], m["edgesOnCell"], m["cellsOnEdge"],
        m["minLevelCell"], m["maxLevelCell"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"], i32(cells), i32(nl),
        i32(nt), i32(m["edgesOnCell"].shape[1]), i32(int(tracers["index_temperature"]) - 1),
        i32(int(tracers["index_salinity"]) - 1), real(configs["config_Redi_maximum_slope"]),
        real(1.0 if configs.get("config_Redi_use_slope_taper", True) else 0.0),
        real(1.0 if configs.get("config_Redi_use_surface_taper", True) else 0.0)))


def tracer_tend(*, dt: float, mesh: dict, layer_thickness, group, tend, diagnostics: dict, configs: dict,
                is_active: bool, launch) -> None:
    """``ocn_tracer_hmix_Redi_tend`` for one tracer group, in place on
    ``tend`` (and ``rediLimiterCount`` for the active tracers)."""
    import cupy as cp
    m, d = mesh, diagnostics
    i32, real = np.int32, np.float64
    nl, nt = int(m["nVertLevels"]), int(group.shape[2])
    nc = int(m["nCells"])
    counts = [int(x) for x in m["nCellsArray"]]
    cells, cells_all = counts[min(1, len(counts) - 1)], counts[-1]
    ne = int(m["nEdges"])
    me = int(m["edgesOnCell"].shape[1])
    per_cell = (max(cells, 1), nl, nt)
    term1, term2, term3 = (cp.zeros(per_cell, dtype=real) for _ in range(3))
    min_b, max_b = cp.zeros(per_cell, dtype=real), cp.zeros(per_cell, dtype=real)
    term3_top = cp.zeros((max(cells, 1), nl + 1, nt), dtype=real)
    flux_z_top = cp.zeros((max(cells, 1), nl + 1, nt), dtype=real)
    term2_edge = cp.zeros((ne + 1, nl, nt), dtype=real)
    flux_scale = cp.ones((cells_all + 1, nl, nt), dtype=real)
    kappa_cell = cp.zeros(max(cells, 1), dtype=real)
    count = d["rediLimiterCount"] if is_active else cp.zeros((1,), dtype=np.int32)
    geometry = (m["nEdgesOnCell"], m["edgesOnCell"], m["cellsOnCell"])
    levels = (m["minLevelCell"], m["maxLevelCell"], m["minLevelEdgeBot"], m["maxLevelEdgeTop"])
    min_layers = i32(configs["config_Redi_min_layers_diag_terms"])
    launch("ocn_redi_terms_e3sm", cells, (
        kappa_cell, term1, term2, term3, min_b, max_b, term3_top, flux_z_top, term2_edge, flux_scale, count, group,
        layer_thickness, d["layerThicknessEdgeMean"], d["zMid"], d["RediKappa"], d["slopeTriadUp"],
        d["slopeTriadDown"], d["limiterUp"], d["limiterDown"], m["areaCell"], m["dvEdge"], m["dcEdge"], *geometry,
        m["cellsOnEdge"], m["edgeSignOnCell"], *levels, i32(cells), i32(nc + 1), i32(nl), i32(nt), i32(me),
        min_layers, i32(bool(configs.get("config_Redi_use_quasi_monotone_limiter", True))),
        real(configs["config_Redi_quasi_monotone_safety_factor"]),
        real(1.0 if configs.get("config_Redi_limit_term1", True) else 0.0), i32(is_active), real(dt),
        i32(short_edges(configs)), i32(one_level_once(configs))))
    launch("ocn_redi_tend_e3sm", cells, (
        tend, kappa_cell, term1, term3_top, term2_edge, flux_scale, m["areaCell"], *geometry, m["edgeSignOnCell"],
        *levels, i32(cells), i32(nc + 1), i32(nl), i32(nt), i32(me), min_layers))


def vmix_coefs(*, mesh: dict, diagnostics: dict, launch) -> None:
    """``ocn_tracer_vmix_coefs_redi`` on cells 1..nCellsArray(1)."""
    m, d = mesh, diagnostics
    owned = int(m["nCellsArray"][0])
    launch("ocn_redi_vmix_coefs_e3sm", owned, (
        d["vertDiffTopOfCell"], d["k33"], d["RediKappa"], m["dvEdge"], m["dcEdge"], m["areaCell"],
        m["nEdgesOnCell"], m["edgesOnCell"], np.int32(owned), np.int32(int(m["nVertLevels"])),
        np.int32(m["edgesOnCell"].shape[1])))
