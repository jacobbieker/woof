"""SFIRE on the hex mesh: a regular fire grid under a region of cells (opt-in).

The fire itself is the WRF route's SFIRE, called unchanged: :class:`woof.core.sfire.FireState`
(level set, ignition, fuel, heat and water release, WRF v4.7.1 ``module_fr_fire_*``) and
:mod:`woof.core.sfire_atm` (WRF's fire-wind log law and the release of the fire's heat and water
into the air columns).  This module is only the exchange between that fire grid and the cells.

GRID.  ``ny_f x nx_f`` fire cells of ``dx_f x dy_f`` metres on the tangent plane at the patch
centre (gnomonic: great circles are straight lines on it), x east and y north at the centre.  The
fire coordinates are WRF's ideal ones: the fire cell ``(i, j)`` (zero-based) has its centre at
``((i + 0.5) dx_f, (j + 0.5) dy_f)`` from the patch's south-west corner, so ignition lines are
written in metres exactly as for a WRF ideal fire whose domain starts at the same corner.

WINDS DOWN (once per atmosphere step, from the step-start state).  Each cell's (x, y) wind on
every level is the least-squares fit to its edges' normal winds; WRF's log law
(``sfire_atm.log_wind_at_height``: zero at the roughness height, the lowest mass level's wind
above it) takes it to ``fire_wind_height``; each fire cell then takes the linear (barycentric)
interpolation in the Delaunay triangle of cell centres that holds it (WRF interpolates its
mass-point winds bilinearly onto the fire grid).

FLUXES UP.  Each fire cell belongs whole to the Voronoi cell holding its centre (the nearest
cell centre).  A cell's ground heat and water flux is the fire cells' sum times
``dx_f dy_f / areaCell`` (WRF's ``sum_2d_cells`` average over the ``sr_x sr_y`` fire cells of an
atmosphere cell is this sum for a rectangular cell), times ``fire_atm_feedback``.  The total power
is the fire grid's to rounding.  The sums run in a fixed order: deterministic.

TENDENCIES.  ``sfire_atm.fire_tendency`` on the patch cells as ``ny = 1`` columns, decoupled
(``mu = 1, c1h = 0, c2h = 1``; ``rho = rho_zz zz``) gives WRF's ``d theta/dt`` and ``d qv/dt``
(exponential release with ``fire_ext_grnd``, or the truncated Gaussian, ``fire_sfc_flx = 1``).  As
WRF holds RTHFRTEN/RQVFRTEN through the step, the patch holds coupled sources through every RK
stage of every dynamics subcycle: ``rho_zz ((1 + Rv/Rd qv) dtheta/dt + theta Rv/Rd dqv/dt)`` on the
``rho_zz theta_m`` tendency (after the stage's dynamics, mixing and physics, beside the obstacle
heat) and ``rho_zz dqv/dt`` on the transport's qv tendency.  A run with no qv row (``qv_index
= -1``) takes the heat only, and the receipt says the water was not applied.

WITH COLUMN PHYSICS (the MPAS suite route, ``woof hex forecast --fire-patch``).  WRF adds the fire's
RTHFRTEN to the physics forcing (``t_tendf``), never to the dynamics, so the convective schemes'
resolved forcing (rthdynten) stays the dynamics alone.  On a step that has a physics stage callback
the held heat joins the callback's coupled theta source (MPAS's tend_rtheta_physics, added after
rthdynten is formed) instead of the stage's dynamics tendency; the water goes into the transport's
scalar tendency as before (WRF's RQVFRTEN on moist_tend).

DOOR AND RESTART.  :func:`load_door_config` reads the ``--fire-patch`` TOML: ``[fire_patch]`` places
the fire grid and ``[fire]`` holds WRF's &fire keys (``ifire = 2`` and the ``fire_*`` namelist).  A
checkpoint carries :meth:`HexFirePatch.checkpoint_state` (the settings, ``FireState.arrays()`` and
``FireState.metadata()``); a resume restores the fire grid word for word, and a resume whose
``--fire-patch`` differs from the checkpoint's (or drops it, or adds one) is refused by name
(:func:`check_carried`).

CROWN FIRE (opt-in, non-WRF).  ``[fire] fire_crown = 1`` (Van Wagner 1977) or ``2`` (the ``hfgl``
heat-flux threshold), with ``fire_crown_cbh``, runs :mod:`woof.core.sfire_crown` on the fire grid as the
WRF route does: its canopy fluxes ``fcanhfx``/``fcanqfx`` are summed into the owner cells as the ground
fluxes are and handed to ``fire_tendency`` as CANHFX/CANQFX, which releases them above ``fire_crwn_hgt``
(WRF hard-zeroes them; ``fire_crown = 0``, the default, keeps that word for word).  The patch has no
CANOPY_BASE_HEIGHT plane, so ``fire_crown = 1`` takes ``fire_crown_cbh``.  The crown fields travel in
the checkpoint with the fire grid; the receipt and fire-patch.nc carry the non-WRF label; physics
mode exact refuses it (:func:`refuse_crown_in_exact_mode`).

SMOKE (opt-in, as WRF's ``tracer_opt = 3``).  ``[fire] fire_smoke = true`` emits WRF-SFIRE's bulk smoke into a
transported scalar row, the WRF route's own ``fire_smoke`` row (``chem_sets = "sfire_smoke"``, ug per kg of dry
air): on the MPAS suite route, ``--chemistry-config`` with a ``wrf_chem`` block whose set carries it.  Once per step,
after the fire has advanced and before the step's transport (WRF's ``add_fire_tracer_emissions`` in the fire
driver), each owner cell takes its fire cells' consumed fuel ``sum(burnt_area_dt fgip)`` times
``dx_f dy_f / areaCell`` (the ``avgw`` average, as for the heat) times ``fire_tracer_smoke``, released into its
first layer (``fire_smk_scheme = 0``) or by the WRF route's conserved truncated Gaussian (``fire_smk_scheme = 1``,
``fire_smk_peak``, ``fire_smk_ext``, ``fire_tg_ub``), divided by the layer's air mass ``rho dz8w`` (WRF's
g_smoke/kg_air, ``rho`` the hex chemistry's chem_prep density, dry as WRF 4.8.x) and converted once to ug/kg dry
air, as the WRF route's emission.sfire does (``woof.core.chem_sfire``).  ``fire_atm_feedback`` does not scale it
(WRF's smoke ignores it).  The chemistry's SFIRE_SMOKE_* source records and its mass ledger (``emitted``) take the
same mass.  ``fire_smoke = false``, the default, emits nothing and reads no row.

OFF.  No dycore code changes: :func:`attach` wraps three methods of the one driver instance it is
given (the step, the stage theta tendency, the transport's scalar source).  A driver without a
patch runs the class's own methods; nothing is imported, allocated or launched.  Flat ground, fuel
category constant, CUDA or Metal, one card, the shared v8.4.1+ RK stage loop, fixed step.  Everything else
is refused by name.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any

import numpy as np

#: The WRF &fire keys phase 1 does not carry, with the reason (refused when set away from WRF's default).
_PHASE1_REFUSALS = {
    "fmoist_run": "the fuel-moisture model needs the surface fields of a physics run (later phase)",
    "fmoist_interp": "the fuel-moisture model needs the surface fields of a physics run (later phase)",
    "fmoist_only": "the fuel-moisture model needs the surface fields of a physics run (later phase)",
    "fire_is_real_perim": "observed perimeters need the fire static builders on the patch (later phase)",
    "fire_lsm_zcoupling": "the z-coupled fire wind is a later phase",
    "fire_suppression": "suppression on a patch is a later phase",
    "fire_static": "fire static bundles on a patch are a later phase",
    "fire_test_steps": "the fire test-step mode belongs to the WRF route",
    "fire_print_msg": "the fire print belongs to the WRF route",
    "fire_print_file": "the fire print belongs to the WRF route",
    "fs_firebrand_gen_lim": "spotting on a patch is a later phase",
}


@dataclass(frozen=True)
class FirePatchSettings:
    """Where the fire grid lies and how fine it is; ``fire`` holds the WRF &fire keys
    (:class:`woof.sfire_config.FireRunFields` names) for the fire itself."""

    centre_lat_deg: float
    centre_lon_deg: float
    nx: int
    ny: int
    dx: float
    dy: float
    #: Roughness length (m) of the cells under the patch, for the fire-wind log law.
    z0: float = 0.1
    fire: dict = field(default_factory=dict)

    def validate(self) -> None:
        for name in ("centre_lat_deg", "centre_lon_deg", "dx", "dy", "z0"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"fire patch {name} must be finite")
        if not -90.0 < self.centre_lat_deg < 90.0:
            raise ValueError("fire patch centre latitude must lie strictly between the poles")
        for name in ("nx", "ny"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 4:
                raise ValueError(f"fire patch {name} must be an integer of at least 4 fire cells")
        if min(self.dx, self.dy, self.z0) <= 0:
            raise ValueError("fire patch dx, dy and z0 must be positive")

    def fire_fields(self):
        """The WRF &fire configuration (SFIRE on, ``ifire = 2``), checked for phase 1."""
        from woof.sfire_config import FIRE_CONFIG_FIELDS, FireRunFields
        unknown = sorted(set(self.fire) - set(FIRE_CONFIG_FIELDS))
        if unknown:
            raise ValueError(f"fire patch: unknown &fire keys {unknown}")
        for key in ("ifire", "sr_x", "sr_y"):
            if key in self.fire:
                raise ValueError(f"fire patch: {key} is set by the patch (SFIRE on, its own fire grid), "
                                 "not by the &fire keys")
        cfg = FireRunFields(**{**dict(self.fire), "ifire": 2, "sr_x": 1, "sr_y": 1})
        defaults = FireRunFields()
        for key, reason in _PHASE1_REFUSALS.items():
            if getattr(cfg, key) != getattr(defaults, key):
                raise ValueError(f"fire patch: {key}={getattr(cfg, key)!r} is refused: {reason}")
        if cfg.fire_fuel_left_method != 1:
            raise ValueError("fire patch: fire_fuel_left_method=2 is unimplemented in the published WRF build")
        if cfg.fire_fuel_read not in (-1, 0):
            raise ValueError("fire patch: only a constant fuel category (fire_fuel_read 0) is carried in phase 1")
        if cfg.fire_fmc_read != 1:
            raise ValueError("fire patch: phase 1 takes the fuel table's moisture (fire_fmc_read 1)")
        for i in range(1, 6):
            if getattr(cfg, f"fire_ignition_start_lon{i}") or getattr(cfg, f"fire_ignition_start_lat{i}"):
                raise ValueError("fire patch: ignitions are given in the patch's metres "
                                 "(fire_ignition_start_x/y), not in longitude/latitude, in phase 1")
        from woof.sfire_config import validate_fuel_subcell_geometry
        validate_fuel_subcell_geometry(cfg)
        for key in ("fire_wind_height", "fire_ext_grnd", "fire_ext_crwn", "fire_tg_ub"):
            value = getattr(cfg, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"fire patch: {key} must be finite and positive")
        if not math.isfinite(cfg.fire_atm_feedback) or cfg.fire_atm_feedback < 0:
            raise ValueError("fire patch: fire_atm_feedback must be finite and nonnegative")
        if cfg.fire_sfc_flx not in (0, 1):
            raise ValueError("fire patch: fire_sfc_flx must be 0 (exponential) or 1 (truncated Gaussian)")
        if not isinstance(cfg.fire_crown, int) or isinstance(cfg.fire_crown, bool) or cfg.fire_crown not in (0, 1, 2):
            raise ValueError("fire patch: fire_crown must be 0 (off, as WRF), 1 (Van Wagner 1977) or 2 (hfgl "
                             "heat-flux threshold)")
        if (isinstance(cfg.fire_crown_cbh, bool) or not isinstance(cfg.fire_crown_cbh, (int, float))
                or not math.isfinite(cfg.fire_crown_cbh) or cfg.fire_crown_cbh < 0):
            raise ValueError("fire patch: fire_crown_cbh must be a finite, nonnegative canopy base height in metres")
        if cfg.fire_crown == 1 and not cfg.fire_crown_cbh > 0:
            raise ValueError("fire patch: fire_crown = 1 (Van Wagner) needs fire_crown_cbh > 0 (m); the patch "
                             "has no CANOPY_BASE_HEIGHT plane")
        if not isinstance(cfg.fire_smoke, bool):
            raise ValueError("fire patch: fire_smoke must be true or false")
        if cfg.fire_smoke:
            if isinstance(cfg.fire_smk_scheme, bool) or cfg.fire_smk_scheme not in (0, 1):
                raise ValueError("fire patch: fire_smk_scheme must be 0 (first layer) or 1 (truncated Gaussian), as "
                                 "WRF's add_fire_tracer_emissions")
            for key in ("fire_tracer_smoke", "fire_smk_peak", "fire_smk_ext"):
                value = getattr(cfg, key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"fire patch: {key} must be a finite number")
            if cfg.fire_tracer_smoke < 0:
                raise ValueError("fire patch: fire_tracer_smoke (smoke per unit of burnt fuel) must be nonnegative")
            if cfg.fire_smk_ext <= 0:
                raise ValueError("fire patch: fire_smk_ext must be positive")
        return cfg

    def identity(self) -> dict:
        """What a checkpoint records and a resume must match: the patch's place and grid, and every
        resolved WRF &fire key (so two spellings of the same fire compare equal)."""
        from dataclasses import asdict
        return dict(schema=CHECKPOINT_SCHEMA, centre_lat_deg=float(self.centre_lat_deg),
                    centre_lon_deg=float(self.centre_lon_deg), nx=int(self.nx), ny=int(self.ny),
                    dx=float(self.dx), dy=float(self.dy), z0=float(self.z0), fire=asdict(self.fire_fields()))


#: The checkpoint record's schema (HexFirePatch.checkpoint_state).
CHECKPOINT_SCHEMA = "woof-hex-fire-patch-v1"


def refuse_crown_in_exact_mode(settings: FirePatchSettings | None, physics_mode: str | None) -> None:
    """Exact mode runs WRF-SFIRE word for word, and WRF has no crown fire: refuse ``fire_crown`` there."""
    if settings is None or not settings.fire_fields().fire_crown:
        return
    if (physics_mode or "exact") != "correct":
        raise ValueError("--fire-patch [fire] fire_crown is refused in physics mode exact: exact mode runs "
                         "WRF-SFIRE word for word, and WRF 4.8.1 has no crown fire (canhfx = canqfx = 0); run it "
                         "in the correct mode (--physics-mode correct)")

def smoke_rows(chemistry_config) -> tuple:
    """The emission.sfire rows (WRF-SFIRE's bulk ``fire_smoke``) a ``--chemistry-config`` carries: a ``wrf_chem``
    block whose set is ``sfire_smoke`` or ``sfire_smoke_mixed``; () for none (host only)."""
    if chemistry_config is None:
        return ()
    from .chem_transport import load_config
    _path, raw, _species = load_config(chemistry_config)
    if "wrf_chem" not in raw:
        return ()
    from . import chem_wrf
    _name, table, _values = chem_wrf.load_table(raw)
    return tuple(row.name for row in table.rows_for("emission.sfire"))


def smoke_pairing_refusal(settings: FirePatchSettings | None, rows) -> str | None:
    """Why a fire patch and a chemistry config cannot run together for the smoke, or None: ``[fire] fire_smoke``
    needs the one SFIRE smoke row to emit into, and that row has no other source than the patch."""
    smoke = settings is not None and settings.fire_fields().fire_smoke
    rows = tuple(rows)
    if smoke and len(rows) != 1:
        return ("--fire-patch [fire] fire_smoke = true emits WRF-SFIRE's bulk smoke into the fire_smoke row (WRF's "
                "tracer_opt = 3): give --chemistry-config a wrf_chem block with chem_sets = \"sfire_smoke\" (or "
                "\"sfire_smoke_mixed\")")
    if rows and not smoke:
        return (f"--chemistry-config carries the SFIRE smoke row {list(rows)}, whose only source is the fire patch: "
                "run --fire-patch with [fire] fire_smoke = true (WRF's tracer_opt = 3), or drop the sfire_smoke set")
    return None


#: The [fire_patch] table of the --fire-patch TOML: key -> (FirePatchSettings field, required).
_DOOR_PATCH_KEYS = {"centre_lat": ("centre_lat_deg", True), "centre_lon": ("centre_lon_deg", True),
                    "nx": ("nx", True), "ny": ("ny", True), "dx": ("dx", True), "dy": ("dy", False),
                    "z0": ("z0", False)}


def load_door_config(path) -> FirePatchSettings:
    """The ``woof hex forecast --fire-patch`` TOML as settings, checked; refuses what it cannot honour.

    ``[fire_patch]``: ``centre_lat``, ``centre_lon`` (degrees), ``nx``, ``ny`` (fire cells), ``dx`` and
    ``dy`` (m, ``dy`` defaults to ``dx``), ``z0`` (m, the roughness under the patch for WRF's fire-wind
    log law, default 0.1).  ``[fire]``: WRF's &fire namelist keys, with ``ifire = 2`` (SFIRE)."""
    import tomllib
    from pathlib import Path

    path = Path(path)
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"--fire-patch {str(path)!r}: {error}") from error
    extra = sorted(set(document) - {"fire_patch", "fire"})
    if extra:
        raise ValueError(f"--fire-patch {path.name}: unknown tables or keys {extra}; it holds [fire_patch] "
                         "and [fire]")
    patch, fire = document.get("fire_patch"), document.get("fire")
    if not isinstance(patch, dict) or not isinstance(fire, dict):
        raise ValueError(f"--fire-patch {path.name}: needs a [fire_patch] table (where the fire grid lies) and a "
                         "[fire] table (WRF's &fire keys, ifire = 2)")
    unknown = sorted(set(patch) - set(_DOOR_PATCH_KEYS))
    if unknown:
        raise ValueError(f"--fire-patch {path.name}: unknown [fire_patch] keys {unknown}; known: "
                         f"{sorted(_DOOR_PATCH_KEYS)}")
    missing = sorted(key for key, (_, required) in _DOOR_PATCH_KEYS.items() if required and key not in patch)
    if missing:
        raise ValueError(f"--fire-patch {path.name}: [fire_patch] needs {missing}")
    fire = dict(fire)
    ifire = fire.pop("ifire", None)
    if ifire != 2 or isinstance(ifire, bool):
        raise ValueError(f"--fire-patch {path.name}: [fire] ifire = {ifire!r}; the fire patch is WRF's SFIRE, "
                         "ifire = 2 (0 is no fire: drop --fire-patch)")
    values = {field_name: patch[key] for key, (field_name, _) in _DOOR_PATCH_KEYS.items() if key in patch}
    values.setdefault("dy", values["dx"])
    for name in ("nx", "ny"):
        if isinstance(values[name], bool) or not isinstance(values[name], int):
            raise ValueError(f"--fire-patch {path.name}: [fire_patch] {name} must be an integer")
    for name in ("centre_lat_deg", "centre_lon_deg", "dx", "dy", "z0"):
        if name in values and (isinstance(values[name], bool) or not isinstance(values[name], (int, float))):
            raise ValueError(f"--fire-patch {path.name}: [fire_patch] {name} must be a number")
    settings = FirePatchSettings(**{k: (v if k in ("nx", "ny") else float(v)) for k, v in values.items()},
                                 fire=fire)
    settings.validate()
    settings.fire_fields()
    return settings


def check_carried(requested: FirePatchSettings | None, carried: dict | None) -> None:
    """Refuse, by name, a resume whose fire patch is not the checkpoint's (host only, before any card work)."""
    if requested is None and carried is None:
        return
    if requested is None:
        identity = (carried or {}).get("identity") or {}
        raise ValueError("this checkpoint carries a fire patch (centre "
                         f"{identity.get('centre_lat_deg')}, {identity.get('centre_lon_deg')}; "
                         f"{identity.get('ny')} x {identity.get('nx')} fire cells); resume it with the same "
                         "--fire-patch")
    if carried is None:
        raise ValueError("--fire-patch on a resume from a checkpoint that carries no fire patch: the fire grid "
                         "starts with the run; resume without --fire-patch or start the run cold with it")
    identity = carried.get("identity")
    if not isinstance(identity, dict) or identity.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"this checkpoint's fire patch record is not {CHECKPOINT_SCHEMA}; it cannot be resumed")
    now = requested.identity()
    differ = []
    for key in sorted(set(now) | set(identity)):
        if key == "fire":
            from dataclasses import asdict
            from woof.sfire_config import FireRunFields
            # A key newer than the checkpoint (fire_crown before the crown fire) reads as its default.
            a = {**asdict(FireRunFields()), **(identity.get("fire") or {})}
            b = now.get("fire") or {}
            differ += [f"[fire] {k} (checkpoint {a.get(k)!r}, now {b.get(k)!r})"
                       for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        elif identity.get(key) != now.get(key):
            differ.append(f"[fire_patch] {key} (checkpoint {identity.get(key)!r}, now {now.get(key)!r})")
    if differ:
        raise ValueError("--fire-patch differs from the fire patch this checkpoint was written with: "
                         + "; ".join(differ) + ". Resume with the checkpoint's --fire-patch")


# ---------------------------------------------------------------------------------------------
# Geometry (host, float64, once)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _frame(lat_deg, lon_deg):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    centre = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    return centre, east, north


@dataclass(frozen=True)
class FirePatchGeometry:
    """The fixed exchange between the fire grid and the cells."""

    shape: tuple          # (ny_f, nx_f) physical fire cells
    dx: float
    dy: float
    radius: float
    #: Mesh indices of the cells the patch reads or writes (owners first, then wind-only cells).
    cells: np.ndarray
    #: How many of ``cells`` own fire cells (receive heat and water).
    n_owner: int
    #: (ny_f, nx_f) index into ``cells`` of the Voronoi cell holding each fire cell.
    owner: np.ndarray
    #: (ny_f, nx_f, 3) indices into ``cells`` and barycentric weights of each fire cell's triangle.
    triangle: np.ndarray
    weight: np.ndarray
    #: (n_owner, k) flat fire-cell indices owned by each owner cell, padded with ``ny_f * nx_f``.
    members: np.ndarray
    #: (n_owner,) dx_f dy_f / areaCell.
    area_ratio: np.ndarray
    #: (len(cells), maxEdges) edges and (len(cells), 2, maxEdges) least-squares (x, y) weights.
    edges: np.ndarray
    pinv: np.ndarray
    #: (ny_f, nx_f) latitude and longitude of the fire-cell centres, degrees (WRF's FXLAT, FXLONG).
    lat_deg: np.ndarray | None = None
    lon_deg: np.ndarray | None = None

    def receipt(self) -> dict:
        counts = (self.members < self.shape[0] * self.shape[1]).sum(axis=1)
        return dict(fire_shape=list(self.shape), fire_dx_m=self.dx, fire_dy_m=self.dy,
                    owner_cells=int(self.n_owner), wind_cells=int(self.cells.size),
                    fire_cells_per_owner=[int(counts.min()), int(counts.max())])


def build_geometry(mesh, settings: FirePatchSettings) -> FirePatchGeometry:
    """The patch geometry on ``mesh`` (a woof hex mesh with MPAS arrays and ``sphere_radius``)."""
    settings.validate()
    a = mesh.arrays
    radius = float(mesh.attrs["sphere_radius"])
    xyz = lambda p: np.stack([np.asarray(a["x" + p], np.float64), np.asarray(a["y" + p], np.float64),
                              np.asarray(a["z" + p], np.float64)], axis=1)
    cell_xyz = _unit(xyz("Cell"))
    centre, east, north = _frame(settings.centre_lat_deg, settings.centre_lon_deg)
    ny, nx, dx, dy = int(settings.ny), int(settings.nx), float(settings.dx), float(settings.dy)
    width, height = nx * dx, ny * dy
    if max(width, height) > 0.2 * radius:
        raise ValueError(f"fire patch {width:g} m x {height:g} m is too large for one tangent plane "
                         f"on a sphere of radius {radius:g} m (at most 0.2 R a side)")
    # Fire-cell centres: tangent-plane metres from the patch centre, then onto the sphere.
    fx = (np.arange(nx) + 0.5) * dx - 0.5 * width
    fy = (np.arange(ny) + 0.5) * dy - 0.5 * height
    X, Y = np.meshgrid(fx, fy)
    P = _unit(centre[None, None] + (X[..., None] * east + Y[..., None] * north) / radius)
    # Candidate cells: within the patch's half-diagonal plus a few cell spacings of the centre.
    dc = np.asarray(a["dcEdge"], np.float64)
    reach = (0.5 * math.hypot(width, height) + 4.0 * float(dc.max())) / radius
    near = np.flatnonzero(cell_xyz @ centre > math.cos(min(reach, 1.0)))
    flat = P.reshape(-1, 3)
    owner_mesh = near[np.argmax(flat @ cell_xyz[near].T, axis=1)]        # nearest generator = Voronoi cell
    # Gnomonic plane coordinates of the candidate cells.
    def plane(points):
        d = points @ centre
        if np.any(d <= 0.5):
            raise ValueError("fire patch reaches too far round the sphere for its tangent plane")
        return np.stack([radius * (points @ east) / d, radius * (points @ north) / d], axis=-1)
    voc = np.asarray(a["verticesOnCell"], np.int64)
    neoc = np.asarray(a["nEdgesOnCell"], np.int64)
    cov = np.asarray(a["cellsOnVertex"], np.int64)
    n_cells = cell_xyz.shape[0]
    point = np.stack([X.ravel(), Y.ravel()], axis=1)
    best_min = np.full(point.shape[0], -np.inf)
    best_tri = np.zeros((point.shape[0], 3), np.int64)
    best_w = np.zeros((point.shape[0], 3))
    for slot in range(voc.shape[1]):
        used = slot < neoc[owner_mesh]
        vert = voc[owner_mesh, slot]
        tri = cov[np.where(used, vert, 0)]
        ok = used & np.all((tri >= 0) & (tri < n_cells), axis=1)
        tri = np.where(ok[:, None], tri, owner_mesh[:, None])      # unused slot: a harmless near triple
        q = plane(cell_xyz[tri.reshape(-1)]).reshape(-1, 3, 2)
        a0, a1, a2 = q[:, 0], q[:, 1], q[:, 2]
        det = (a1[:, 0] - a0[:, 0]) * (a2[:, 1] - a0[:, 1]) - (a2[:, 0] - a0[:, 0]) * (a1[:, 1] - a0[:, 1])
        det = np.where(det == 0, np.nan, det)
        w1 = ((point[:, 0] - a0[:, 0]) * (a2[:, 1] - a0[:, 1]) - (a2[:, 0] - a0[:, 0]) * (point[:, 1] - a0[:, 1])) / det
        w2 = ((a1[:, 0] - a0[:, 0]) * (point[:, 1] - a0[:, 1]) - (point[:, 0] - a0[:, 0]) * (a1[:, 1] - a0[:, 1])) / det
        w = np.stack([1.0 - w1 - w2, w1, w2], axis=1)
        low = np.where(ok, np.nan_to_num(w.min(axis=1), nan=-np.inf), -np.inf)
        better = low > best_min
        best_min = np.where(better, low, best_min)
        best_tri[better], best_w[better] = tri[better], w[better]
    if np.any(best_min < -1e-9):
        raise ValueError("fire patch: a fire cell lies in no Delaunay triangle around its Voronoi cell; "
                         "the mesh is not well centred there")
    best_w = np.clip(best_w, 0.0, None)
    best_w /= best_w.sum(axis=1, keepdims=True)
    owners = np.unique(owner_mesh)
    extra = np.setdiff1d(np.unique(best_tri), owners)
    cells = np.concatenate([owners, extra])
    index = np.full(n_cells, -1, np.int64)
    index[cells] = np.arange(cells.size)
    owner = index[owner_mesh].reshape(ny, nx)
    triangle = index[best_tri].reshape(ny, nx, 3)
    order = np.argsort(owner.ravel(), kind="stable")
    counts = np.bincount(owner.ravel(), minlength=owners.size)
    members = np.full((owners.size, int(counts.max())), ny * nx, np.int64)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for c in range(owners.size):
        members[c, :counts[c]] = order[start[c]:start[c] + counts[c]]
    area = np.asarray(a["areaCell"], np.float64)[owners]
    # Least-squares (x, y) cell winds from the cells' edge normal winds (normal: cellsOnEdge[0] -> [1]).
    coe = np.asarray(a["cellsOnEdge"], np.int64)
    eoc = np.asarray(a["edgesOnCell"], np.int64)[cells]
    used = np.arange(eoc.shape[1])[None] < neoc[cells][:, None]
    slot = np.where(used, eoc, 0)
    mid = _unit(xyz("Edge")[slot.reshape(-1)])
    n = cell_xyz[coe[slot.reshape(-1), 1]] - cell_xyz[coe[slot.reshape(-1), 0]]
    n -= np.sum(n * mid, 1)[:, None] * mid
    n = _unit(n).reshape(*slot.shape, 3)
    A = np.stack([n @ east, n @ north], axis=-1) * used[..., None]
    pinv = np.linalg.pinv(A)                                            # (cells, 2, maxEdges)
    return FirePatchGeometry(
        shape=(ny, nx), dx=dx, dy=dy, radius=radius, cells=cells, n_owner=int(owners.size), owner=owner,
        triangle=triangle, weight=best_w.reshape(ny, nx, 3), members=members,
        area_ratio=(dx * dy) / area, edges=slot, pinv=pinv,
        lat_deg=np.degrees(np.arcsin(np.clip(P[..., 2], -1.0, 1.0))),
        lon_deg=np.degrees(np.arctan2(P[..., 1], P[..., 0])))


# ---------------------------------------------------------------------------------------------
# The coupled patch (CUDA)


def refuse_driver(driver) -> None:
    """Name a driver whose step does not carry the fire patch."""
    from .cuda_driver import CudaDryDycoreDriver

    if not isinstance(driver, CudaDryDycoreDriver):
        raise ValueError(f"fire patch: it acts in the resident hex dycore driver; {type(driver).__name__} is not one")
    if (type(driver)._advance_dynamics_subcycle_v841 is not CudaDryDycoreDriver._advance_dynamics_subcycle_v841
            and not getattr(type(driver), "obstacles_heat_subcycle", False)):
        # A subclass that hands each subcycle to the shared stage loop declares it (the suite route's IAU
        # stage-density wrapper, mpasphys.runtime_v842.with_stage_density), as for the obstacle heat.
        raise ValueError(f"fire patch: the {type(driver).__name__} dycore runs its own RK stage loop, which "
                         "does not carry the fire's heat; run the MPAS-A dycore")
    if type(driver)._step_device_v841 is not CudaDryDycoreDriver._step_device_v841:
        raise ValueError(f"fire patch: the {type(driver).__name__} dycore runs its own step, which does not "
                         "advance the fire")
    if driver.source_release == "v8.2.3":
        raise ValueError("fire patch: needs the v8.4.1+ dycore lane")
    own_step = vars(driver).get("_step_device_v841")
    # woof.hex.scalar_substep binds a copy of the class's own step (same code, sub-stepped transport) onto the
    # instance; the fire wraps it as it wraps the class's.
    substep = own_step is not None and getattr(getattr(own_step, "__func__", None), "__code__", None) is \
        CudaDryDycoreDriver._step_device_v841.__code__
    if getattr(driver, "_fast_driver_v841_attached", False) or any(
            name in vars(driver) for name in ("_advance_dynamics_subcycle_v841", "_theta_tendency",
                                              "_scalar_eddy_source")) or (own_step is not None and not substep):
        raise ValueError("fire patch: this driver's step or stage methods are already replaced (the fast "
                         "native dycore, or another hook); the fire's heat would not reach its stage loop")
    from woof.backend import active
    if active() not in ("cuda", "mlx"):
        # CUDA, and Metal through the hex lane's translation (woof.hex.metal_lane), as the dycore runs.
        raise ValueError(f"fire patch: runs on CUDA and on Metal (mlx); the {active()} backend does not run the "
                         "resident hex dycore")
    if getattr(driver, "subcycle_graphs", None) is not None:
        raise RuntimeError("fire patch: attach before the subcycle graphs; a captured graph would replay "
                           "without the fire's heat")
    from .config_v841 import V841MpasColumnPhysicsConfig
    if isinstance(driver.config, V841MpasColumnPhysicsConfig):
        # The WOOF-physics column lane hands the step its physics tendencies directly and reads the
        # stage-3 theta tendency as the dynamics heating (rthdynten); the fire's heat would land in it.
        raise ValueError("fire patch: the WOOF-physics column lane is not carried; the patch runs on the "
                         "dycore lane and on the MPAS suite route (woof hex forecast --fire-patch)")
    if getattr(driver, "regional_v841", None) is not None:
        raise ValueError("fire patch: limited-area meshes are a later phase")
    if getattr(driver, "obstacles", None) is not None:
        raise ValueError("fire patch: obstacles and a fire patch together are a later phase")


class HexFirePatch:
    """One fire grid coupled to the resident hex dycore (``driver.fire_patch``)."""

    def __init__(self, driver, mesh, settings: FirePatchSettings, *, qv_index: int | None = None,
                 smoke_index: int | None = None, time_start: float = 0.0):
        refuse_driver(driver)
        cp = driver.cp
        self.cp = cp
        self.cfg = settings.fire_fields()
        self.settings = settings
        self.geometry = g = build_geometry(mesh, settings)
        nlev = int(driver.nlev)
        zgrid = np.asarray(cp.asnumpy(driver.atmosphere.vertical.zgrid), np.float64)
        if zgrid.shape[0] != nlev + 1:
            raise ValueError(f"fire patch: zgrid {zgrid.shape} is not (nlev + 1, nCells)")
        ground = zgrid[0, g.cells]
        if np.ptp(ground) != 0.0:
            raise ValueError("fire patch: needs flat ground under the patch (every cell it reads at one height); "
                             "terrain under the patch is a later phase")
        from .obstacles import _qv_index
        self.qv_index = _qv_index(driver) if qv_index is None else int(qv_index)
        if self.qv_index >= int(driver.atmosphere.state.scalars.shape[0]):
            raise ValueError(f"fire patch: qv row {self.qv_index} is not in the scalar block")
        if self.qv_index >= 0 and not bool(getattr(driver.config, "config_scalar_advection", True)):
            raise ValueError("fire patch: the fire's water enters through the scalar transport, which this run "
                             "switches off (config_scalar_advection = false)")
        self.nlev = nlev
        self.dt = float(driver.config.config_dt)
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("fire patch: the dycore step must be finite and positive")
        f32 = lambda x: cp.asarray(np.ascontiguousarray(x, np.float32))
        i32 = lambda x: cp.asarray(np.ascontiguousarray(x, np.int32))
        self.cells = i32(g.cells)
        self.owners = i32(g.cells[:g.n_owner])
        self.edges = i32(g.edges)
        self.pinv_x = f32(g.pinv[:, 0, :])
        self.pinv_y = f32(g.pinv[:, 1, :])
        self.tri = [i32(g.triangle[..., k]) for k in range(3)]
        self.bary = [f32(g.weight[..., k]) for k in range(3)]
        self.members = i32(g.members)
        self.area_ratio = f32(g.area_ratio)
        z = zgrid[:, g.cells]
        mass = 0.5 * (z[1:] + z[:-1]) - z[0][None]
        # The log law reads up to the first mass level above fire_wind_height (and at least two).
        above = np.flatnonzero(np.all(mass > self.cfg.fire_wind_height, axis=1))
        self.wind_levels = int(max(2, min(nlev, (above[0] + 1) if above.size else nlev)))
        self.wind_heights = f32(mass[:self.wind_levels, None, :])
        self.z0 = f32(np.full((1, g.cells.size), settings.z0))
        zo = z[:, :g.n_owner]
        self.z_at_w = f32(zo[:, None, :])
        self.dz = f32(np.diff(zo, axis=0)[:, None, :])
        self.terrain = f32(zo[0][None, :])
        self.mu = cp.ones((1, g.n_owner), cp.float32)
        self.c1h = cp.zeros(nlev, cp.float32)
        self.c2h = cp.ones(nlev, cp.float32)
        self.zz = cp.ascontiguousarray(driver.atmosphere.vertical.zz[:, self.owners])
        self.smoke_index = None
        nrows = int(driver.atmosphere.state.scalars.shape[0])
        if self.cfg.fire_smoke:
            if smoke_index is None:
                raise ValueError("fire patch: [fire] fire_smoke = true needs a transported smoke row: on the MPAS "
                                 "suite route, --chemistry-config with a wrf_chem block whose chem_sets carries "
                                 "sfire_smoke (the WRF route's fire_smoke row)")
            smoke_index = int(smoke_index)
            if not 0 <= smoke_index < nrows or smoke_index == self.qv_index:
                raise ValueError(f"fire patch: smoke row {smoke_index} is not a scalar row of its own in the "
                                 f"{nrows}-row block")
            if not bool(getattr(driver.config, "config_scalar_advection", True)):
                raise ValueError("fire patch: the fire's smoke is a transported row, and this run switches the "
                                 "scalar transport off (config_scalar_advection = false)")
            self.smoke_index = smoke_index
            # Accumulated per owner cell (kg, float64): the fuel-derived source fire_tracer_smoke x consumed fuel
            # mass, and the mass the rows took (the chemistry's SFIRE_SMOKE_FUEL_SOURCE / SFIRE_SMOKE_INJECTED).
            self.smoke_expected_kg = cp.zeros(g.n_owner, cp.float64)
            self.smoke_injected_kg = cp.zeros(g.n_owner, cp.float64)
            self.owner_area = cp.asarray(np.ascontiguousarray(g.dx * g.dy / np.asarray(g.area_ratio, np.float64)))
        elif smoke_index is not None:
            raise ValueError("fire patch: a smoke row was given, but [fire] fire_smoke is false (WRF's tracer_opt "
                             "= 0): the row would never take the fire's smoke")
        #: Called once per step with the owner cells' (expected kg, injected kg, injected kg m-2) when the smoke
        #: row belongs to a chemistry runtime that books it (woof.hex.chem_wrf.HexWrfChemistry.fire_patch_smoke).
        self.smoke_sink = None
        self.state = self._fire_state(time_start)
        self.held_theta = None
        self.held_qv = None
        self.steps = 0
        self.launches = 0
        self.power_w = None
        self.canopy_power_w = None
        #: True while a step with a physics stage callback runs: the heat then joins the callback's
        #: theta source (stage_sources), not the stage's dynamics tendency.
        self.physics_step = False
        #: (path, seconds): append the fire grid (WRF SFIRE names) to a netCDF file every ``seconds`` of
        #: fire time (woof hex forecast's history cadence), or None.
        self.history = None
        self.history_frames = 0
        self._receipt = dict(geometry=g.receipt(), qv_index=self.qv_index, wind_levels=self.wind_levels,
                             water=("applied to scalar row %d" % self.qv_index if self.qv_index >= 0
                                    else "not applied: the run carries no qv row"),
                             fire_atm_feedback=float(self.cfg.fire_atm_feedback), z0_m=float(settings.z0),
                             centre_lat_deg=float(settings.centre_lat_deg),
                             centre_lon_deg=float(settings.centre_lon_deg))
        if self.state.crown is not None:
            self._receipt["non_wrf"] = {"fire_crown": self.state.crown.identity()}
        if self.smoke_index is not None:
            self._receipt["smoke"] = dict(row=self.smoke_index, fire_tracer_smoke=float(self.cfg.fire_tracer_smoke),
                                          fire_smk_scheme=int(self.cfg.fire_smk_scheme),
                                          units="ug kg-1 dry air (WRF's g_smoke/kg_air x 1e6)")

    def _fire_state(self, time_start):
        """``FireState`` as the WRF route's coupler builds it: halo 1, flat, constant fuel."""
        cp = self.cp
        from woof.core.sfire import FireState
        from woof.core.sfire_coupler import _launch as coupler_launch, _pad, fire_options, ignition_lines
        from woof.core.sfire_phys import FuelTable
        cfg = self.cfg
        shape = self.geometry.shape
        table = FuelTable.from_namelist(cfg.fire_fuel_namelist) if cfg.fire_fuel_namelist else FuelTable()
        zsf = _pad(cp.zeros(shape, cp.float32), shape)
        cat = _pad(cp.full(shape, np.float32(cfg.fire_fuel_cat), cp.float32), shape)
        coupler_launch("sfire_set_nfuel", cat.size, (cat, zsf, np.int32(cat.size), np.int32(0),
                                                     np.int32(cfg.fire_fuel_cat)))
        lines, geographic = ignition_lines(cfg)
        if geographic:
            raise ValueError("fire patch: geographic ignitions are a later phase")
        state = FireState.from_static(cat, zsf, cp.zeros_like(zsf), cp.zeros_like(zsf),
                                      np.float32(self.geometry.dx), np.float32(self.geometry.dy), halo=1,
                                      options=fire_options(cfg), table=table, ignitions=lines,
                                      time_start=time_start)
        if cfg.fire_crown:
            # Opt-in, non-WRF crown fire (woof.core.sfire_crown), as the WRF route's coupler binds it; the patch
            # has no CANOPY_BASE_HEIGHT plane, so the base height is fire_crown_cbh.
            from woof.core import sfire_crown
            state.attach_crown(sfire_crown.CrownModel.from_config(cfg, table, base_height_plane=False))
        return state

    # -- winds down ---------------------------------------------------------------------------

    def fire_winds(self, normal_velocity):
        """Fire-grid (vx, vy) at fire_wind_height from the edge normal winds, halo included."""
        cp = self.cp
        from woof.core import sfire_atm
        u = normal_velocity[:self.wind_levels][:, self.edges]          # (L, cells, maxEdges)
        wx = (u * self.pinv_x[None]).sum(axis=2)
        wy = (u * self.pinv_y[None]).sum(axis=2)
        out = []
        for w in (wx, wy):
            column = sfire_atm.log_wind_at_height(w[:, None, :], self.wind_heights, self.z0,
                                                  self.cfg.fire_wind_height)[0]
            f = (self.bary[0] * column[self.tri[0]] + self.bary[1] * column[self.tri[1]]
                 + self.bary[2] * column[self.tri[2]])
            out.append(cp.ascontiguousarray(cp.pad(f, 1, mode="edge")))
        return out

    # -- fluxes up ----------------------------------------------------------------------------

    def _owner_sum(self, fine_field):
        """Owner-cell flux W m-2 of a fire-grid flux: the owned fire cells' sum times dx_f dy_f / areaCell,
        times fire_atm_feedback (fixed order)."""
        cp = self.cp
        fine = cp.concatenate([fine_field[1:-1, 1:-1].ravel(), cp.zeros(1, cp.float32)])
        total = fine[self.members].sum(axis=1)
        return np.float32(self.cfg.fire_atm_feedback) * (total * self.area_ratio)

    def cell_fluxes(self, outputs):
        """Owner-cell (heat, water) fluxes W m-2, feedback applied, and the fire's power (W, device)."""
        cp = self.cp
        result = [self._owner_sum(outputs[name]) for name in ("fgrnhfx", "fgrnqfx")]
        power = outputs["fgrnhfx"][1:-1, 1:-1].sum(dtype=cp.float64) * (self.geometry.dx * self.geometry.dy)
        return result[0], result[1], power

    def canopy_fluxes(self, outputs):
        """Owner-cell (CANHFX, CANQFX) W m-2 of the opt-in crown fire, summed as :meth:`cell_fluxes` sums the
        ground fluxes (:func:`woof.core.sfire_crown.coarse_canopy_fluxes` on a regular grid), and the canopy's
        power (W, device); None when the crown fire is off (WRF's zero canopy fluxes)."""
        if self.state.crown is None:
            return None
        cp = self.cp
        power = outputs["fcanhfx"][1:-1, 1:-1].sum(dtype=cp.float64) * (self.geometry.dx * self.geometry.dy)
        return self._owner_sum(outputs["fcanhfx"]), self._owner_sum(outputs["fcanqfx"]), power

    def before_step(self, driver) -> None:
        """Advance the fire over the coming step and hold its coupled sources for it."""
        cp = self.cp
        from woof.core import sfire_atm
        atm = driver.atmosphere
        vx, vy = self.fire_winds(atm.saved.normal_velocity)
        outputs = self.state.advance(np.float32(self.dt), vx, vy)
        heat, water, self.power_w = self.cell_fluxes(outputs)
        canopy = self.canopy_fluxes(outputs)
        if canopy is not None:
            canopy_heat, canopy_water, self.canopy_power_w = canopy
        self.steps += 1
        self._history_due()
        if self.smoke_index is not None:
            # WRF emits the smoke in the fire driver, before the step's transport, whatever fire_atm_feedback.
            self.emit_smoke(atm)
        if self.cfg.fire_atm_feedback == 0:
            self.held_theta = self.held_qv = None
            return
        rho_zz = atm.state.rho[:, self.owners]
        rho = (rho_zz * self.zz)[:, None, :]
        self._last_rho = rho
        if canopy is None:
            canopy_heat = canopy_water = cp.zeros_like(heat)
        th, qv = sfire_atm.fire_tendency(
            heat[None], water[None], canopy_heat[None], canopy_water[None], terrain=self.terrain, z_at_w=self.z_at_w,
            dz8w=self.dz, mu=self.mu, c1h=self.c1h, c2h=self.c2h, rho=rho,
            fire_ext_grnd=self.cfg.fire_ext_grnd, fire_ext_crwn=self.cfg.fire_ext_crwn,
            crown_height=self.cfg.fire_crwn_hgt, fire_sfc_flx=self.cfg.fire_sfc_flx,
            fire_heat_peak=self.cfg.fire_heat_peak, fire_tg_ub=self.cfg.fire_tg_ub,
            domain=(0, int(heat.size) - 1, 0, 0))
        th, qv = th[:, 0, :], qv[:, 0, :]
        theta_m = atm.saved.theta_m[:, self.owners]
        if self.qv_index >= 0:
            from .cuda_physics_v841 import RV_OVER_RD_F32
            q = atm.state.scalars[self.qv_index][:, self.owners]
            moist = np.float32(1.0) + RV_OVER_RD_F32 * q
            theta = theta_m / moist
            self.held_theta = cp.ascontiguousarray(rho_zz * (moist * th + theta * RV_OVER_RD_F32 * qv))
            self.held_qv = cp.ascontiguousarray(rho_zz * qv)
        else:
            self.held_theta = cp.ascontiguousarray(rho_zz * th)
            self.held_qv = None
        self.last_tendencies = (th, qv)

    def emit_smoke(self, atm) -> None:
        """WRF-SFIRE's smoke of the step just burnt into the owner cells' smoke row (before the transport).

        WRF's ``add_fire_tracer_emissions`` (module_fr_fire_atm.F, the WRF route's sfire_smoke_emissions):
        ``avgw fire_tracer_smoke burnt_area_dt fgip 1000 / (rho dz8w)`` g_smoke/kg_air per fire cell into the
        first layer, or times the truncated Gaussian's layer fraction; ``avgw`` is the owner's
        ``dx_f dy_f / areaCell``.  The WRF route's emission.sfire then adds ``1e6 rho / rho_dry`` of it to the
        ug/kg-dry row (woof.core.kernels.chem_sfire.cu, chem_sfire_apply); ``rho`` is the hex chemistry's
        chem_prep density, which at WRF 4.8.x is the dry density, so the factor is 1."""
        cp = self.cp
        from woof.core import sfire_atm
        cfg = self.cfg
        interior = self.state.interior
        consumed_fine = self.state.data["burnt_area_dt"][interior] * self.state.data["fgip"][interior]
        fine = cp.concatenate([consumed_fine.ravel(), cp.zeros(1, cp.float32)])
        consumed = fine[self.members].sum(axis=1)                                   # kg m-2 per owner, f32
        dryrho = atm.state.rho[:, self.owners] * self.zz                            # the hex prep's rho_dry
        dz = self.dz[:, 0, :]
        weight = self.area_ratio * np.float32(cfg.fire_tracer_smoke)                # avgw * fire_tracer_smoke
        native = cp.zeros((self.nlev, consumed.size), cp.float32)
        if cfg.fire_smk_scheme == 0:
            native[0] = (weight * consumed * np.float32(1000.0)) / (dryrho[0] * dz[0])
        else:
            prop = sfire_atm.truncated_gaussian(self.dz, self.z_at_w, self.terrain, peak=cfg.fire_smk_peak,
                                                upper=cfg.fire_tg_ub, extinction=cfg.fire_smk_ext,
                                                domain=(0, int(consumed.size) - 1, 0, 0))[:, 0, :]
            native[...] = ((prop * self.area_ratio[None] * np.float32(cfg.fire_tracer_smoke)) * consumed[None]
                           * np.float32(1000.0)) / (dryrho * dz)
        increment = native * np.float32(1.0e6)
        row = atm.state.scalars[self.smoke_index]
        old = row[:, self.owners]
        # Only where smoke arrives: a zero increment leaves the word as it is (a subnormal stays subnormal).
        new = cp.where(increment != 0, old + increment, old)
        row[:, self.owners] = new
        added = ((new.astype(cp.float64) - old.astype(cp.float64)) * dryrho.astype(cp.float64)
                 * dz.astype(cp.float64)).sum(axis=0) * 1.0e-9                         # kg m-2
        injected = added * self.owner_area
        expected = consumed.astype(cp.float64) * float(cfg.fire_tracer_smoke) * (self.geometry.dx * self.geometry.dy)
        self.smoke_expected_kg += expected
        self.smoke_injected_kg += injected
        if self.smoke_sink is not None:
            self.smoke_sink(self.owners, expected, injected, added)

    # -- dycore hooks -------------------------------------------------------------------------

    def apply_theta(self, tend_rt) -> None:
        """Add the held fire heat to a stage's coupled ``rho_zz theta_m`` tendency (a step without column
        physics; with it the heat is in the physics theta source, :meth:`stage_sources`)."""
        if self.held_theta is None or self.physics_step:
            return
        tend_rt[:, self.owners] += self.held_theta
        self.launches += 1

    def scalar_source(self, source, scalars):
        """The transport's coupled scalar tendency with the held fire water on the qv row."""
        if self.held_qv is None:
            return source
        cp = self.cp
        source = cp.zeros_like(scalars) if source is None else cp.array(source, copy=True)
        source[self.qv_index][:, self.owners] += self.held_qv
        return source

    def with_heat(self, sources):
        """The physics stage sources with the held fire heat on their coupled theta source (a copy; the
        physics' own carrier is not written)."""
        import dataclasses
        cp = self.cp
        rho_theta = getattr(sources, "rho_theta", None)
        if rho_theta is None:
            raise RuntimeError("fire patch: the physics stage sources carry no theta source to add the fire's heat to")
        rho_theta = cp.array(rho_theta, copy=True)
        rho_theta[:, self.owners] += self.held_theta
        self.launches += 1
        return dataclasses.replace(sources, rho_theta=rho_theta)

    def stage_sources(self, callback):
        """``callback`` (the step's physics stage callback) with the fire's heat on the sources it returns."""
        return _FireStageSources(self, callback)

    # -- checkpoint and restart ------------------------------------------------------------------

    def checkpoint_state(self) -> dict:
        """The carrier record: the settings' identity and the fire grid, word for word (host arrays)."""
        cp = self.cp
        return dict(identity=self.settings.identity(),
                    arrays={name: cp.asnumpy(value) for name, value in self.state.arrays().items()},
                    metadata=self.state.metadata(), dt=float(self.dt), steps=int(self.steps),
                    launches=int(self.launches),
                    history_frames=int(self.history_frames),
                    **({} if self.smoke_index is None else dict(
                        smoke_expected_kg=cp.asnumpy(self.smoke_expected_kg),
                        smoke_injected_kg=cp.asnumpy(self.smoke_injected_kg))))

    def restore(self, carried: dict) -> dict:
        """Continue the fire grid a checkpoint carries; refuses one that is not this patch's."""
        from woof.core.sfire import FireState
        check_carried(self.settings, carried)
        if carried.get("dt") is not None and float(carried["dt"]) != self.dt:
            raise ValueError(f"this checkpoint's fire grid stepped by {carried['dt']} s; this run steps by {self.dt} s, "
                             "and the fire patch advances by the model step: resume with the checkpoint's --dt")
        arrays, metadata = carried.get("arrays"), carried.get("metadata")
        if not isinstance(arrays, dict) or not isinstance(metadata, dict):
            raise ValueError("this checkpoint's fire patch record holds no fire grid")
        fresh_arrays, fresh = self.state.arrays(), self.state.metadata()
        if metadata.get("crown") != fresh.get("crown"):
            raise ValueError("this checkpoint's fire grid crown fire ([fire] fire_crown) differs from this patch's: "
                             f"checkpoint {metadata.get('crown')!r}, now {fresh.get('crown')!r}")
        if set(arrays) != set(fresh_arrays):
            raise ValueError("this checkpoint's fire grid fields differ from this patch's: "
                             f"{sorted(set(arrays) ^ set(fresh_arrays))}")
        for name, expected in fresh_arrays.items():
            value = np.asarray(arrays[name])
            if value.shape != tuple(expected.shape) or value.dtype != expected.dtype:
                raise ValueError(f"this checkpoint's fire grid field {name} is {value.dtype}{value.shape}, "
                                 f"not {expected.dtype}{tuple(expected.shape)}")
        for name in ("version", "dx", "dy", "domain", "tiles", "options", "table", "ignitions", "unit_x", "unit_y"):
            if metadata.get(name) != fresh[name]:
                raise ValueError(f"this checkpoint's fire grid {name} differs from this patch's fire setup")
        self.state = FireState.from_restart(arrays, metadata)
        self.steps = int(carried.get("steps", 0))
        self.launches = int(carried.get("launches", 0))
        self.history_frames = int(carried.get("history_frames", 0))
        if self.smoke_index is not None:
            cp = self.cp
            for name in ("smoke_expected_kg", "smoke_injected_kg"):
                value = np.asarray(carried.get(name))
                if value.shape != (self.geometry.n_owner,) or value.dtype != np.float64:
                    raise ValueError(f"this checkpoint's fire patch carries no {name} for its smoke")
                setattr(self, name, cp.asarray(value))
        return dict(restored_fire_seconds=float(self.state.time_seconds), restored_steps=self.steps)

    # -- history ---------------------------------------------------------------------------------

    def _history_due(self) -> None:
        if self.history is None:
            return
        path, every = self.history
        ratio = float(self.state.time_seconds) / float(every)
        if abs(ratio - round(ratio)) <= 1e-9 * max(1.0, abs(ratio)):
            self.write_history(path)

    def write_history(self, path) -> None:
        """Append the fire grid as one record to ``path`` (netCDF): WRF's SFIRE history names on the fire
        cells (``south_north_subgrid x west_east_subgrid``), FXLAT/FXLONG, and XTIME (minutes of fire time)."""
        from pathlib import Path
        from netCDF4 import Dataset
        from woof.io.sfire_schema import SFIRE_CROWN_FIELD_MAP, SFIRE_GRID_FIELD_MAP
        cp = self.cp
        path = Path(path)
        data = self.state.data
        interior = self.state.interior
        names = dict(SFIRE_GRID_FIELD_MAP, **(SFIRE_CROWN_FIELD_MAP if self.state.crown is not None else {}))
        fields = {name: cp.asnumpy(data[key][interior]) for name, key in names.items() if key in data}
        ny, nx = self.geometry.shape
        fresh = not path.exists()
        with Dataset(path, "w" if fresh else "a") as out:
            if fresh:
                out.createDimension("Time", None)
                out.createDimension("south_north_subgrid", ny)
                out.createDimension("west_east_subgrid", nx)
                out.title = "woof hex fire patch (WRF SFIRE fire grid names)"
                out.FIRE_PATCH_JSON = json.dumps(self.settings.identity(), sort_keys=True, default=str)
                out.DX_FIRE = float(self.geometry.dx)
                out.DY_FIRE = float(self.geometry.dy)
                if self.state.crown is not None:
                    crown = self.state.crown.identity()
                    out.FIRE_CROWN_MODEL = crown["name"]
                    out.FIRE_CROWN_WRF = crown["wrf"]
                for name, value in (("FXLAT", self.geometry.lat_deg), ("FXLONG", self.geometry.lon_deg)):
                    var = out.createVariable(name, "f4", ("south_north_subgrid", "west_east_subgrid"))
                    var[:] = np.asarray(value, np.float32)
                    var.units = "degrees"
                out.createVariable("XTIME", "f8", ("Time",)).units = "minutes since the run's start"
                for name, value in fields.items():
                    out.createVariable(name, value.dtype.str.lstrip("<>="),
                                       ("Time", "south_north_subgrid", "west_east_subgrid"))
            record = len(out.dimensions["Time"])
            out["XTIME"][record] = float(self.state.time_seconds) / 60.0
            for name, value in fields.items():
                out[name][record] = value
        self.history_frames += 1

    def receipt(self) -> dict:
        cp = self.cp
        burnt = int(cp.asnumpy((self.state.data["fuel_frac"][self.state.interior] < 1.0).sum()))
        crown = {}
        if self.state.crown is not None:
            from woof.core.sfire_crown import UNIGNITED
            crown = dict(crowned_fire_cells=int(cp.asnumpy(
                             (self.state.data["crown_tign"][self.state.interior] < UNIGNITED).sum())),
                         canopy_power_w=None if self.canopy_power_w is None else float(self.canopy_power_w))
        smoke = {}
        if self.smoke_index is not None:
            smoke = dict(smoke=dict(self._receipt["smoke"],
                                    fuel_source_kg=float(cp.asnumpy(self.smoke_expected_kg.sum())),
                                    injected_kg=float(cp.asnumpy(self.smoke_injected_kg.sum()))))
        return dict(self._receipt, **crown, **smoke, steps=self.steps, fire_seconds=float(self.state.time_seconds),
                    burnt_fire_cells=burnt, history_frames=self.history_frames,
                    power_w=None if self.power_w is None else float(self.power_w),
                    heat_route=("physics theta source (tend_rtheta_physics)" if self.physics_step
                                else "stage theta tendency"))


class _FireStageSources:
    """A step's physics stage callback with the fire's heat on the sources it returns.  The callback holds
    its sources through the step, so the heat is added once per sources object; ``__self__`` is the
    callback's own, so the dycore still finds its owner (release_dynamics_sources)."""

    def __init__(self, patch, callback):
        self.patch, self.callback = patch, callback
        self.__self__ = getattr(callback, "__self__", None)
        self._seen = self._out = None

    def __call__(self, *args, **kwargs):
        sources = self.callback(*args, **kwargs)
        if sources is None or self.patch.held_theta is None:
            return sources
        if sources is not self._seen:
            self._seen, self._out = sources, self.patch.with_heat(sources)
        return self._out


def attach(driver, mesh, settings: FirePatchSettings, *, qv_index: int | None = None,
           smoke_index: int | None = None, time_start: float = 0.0) -> dict:
    """Build the patch, bind it to this one driver instance and return its receipt.

    The dycore's code is not changed: three of the instance's own methods are wrapped, so a
    driver without a patch runs exactly the class's methods.  ``_step_device_v841`` advances the
    fire first (WRF's fire_driver, once per step, from the step-start state); ``_theta_tendency``
    (called once per RK stage of every dynamics subcycle) returns the stage's theta tendency with
    the held fire heat added; ``_scalar_eddy_source`` (once per step, before transport) returns
    the transport's scalar tendency with the held fire water on the qv row.
    """
    if "fire_patch" in vars(driver):
        raise ValueError("fire patch: this driver already carries one; one patch per driver in phase 1")
    patch = HexFirePatch(driver, mesh, settings, qv_index=qv_index, smoke_index=smoke_index,
                         time_start=time_start)
    step, theta_tendency, scalar_source = (driver._step_device_v841, driver._theta_tendency,
                                           driver._scalar_eddy_source)

    def step_with_fire(*args, **kwargs):
        if getattr(driver, "subcycle_graphs", None) is not None:
            raise RuntimeError("fire patch: subcycle graphs were captured after the patch was attached; "
                               "a replayed graph would hold one step's fire heat")
        if (args and args[0] is not None) or kwargs.get("physics_tendencies") is not None:
            # Held physics tendencies handed to the step (the WOOF-physics lane) reach rthdynten's stage too.
            raise RuntimeError("fire patch: a step given held physics tendencies is not carried; the MPAS suite "
                               "route's physics stage callback is")
        patch.before_step(driver)
        callback = kwargs.get("physics_stage_callback")
        patch.physics_step = callback is not None
        if callback is not None and patch.held_theta is not None:
            # WRF adds RTHFRTEN to the physics forcing; rthdynten stays the dynamics alone.
            kwargs["physics_stage_callback"] = patch.stage_sources(callback)
        return step(*args, **kwargs)

    def theta_tendency_with_fire(*args, **kwargs):
        tend_rt = theta_tendency(*args, **kwargs)
        patch.apply_theta(tend_rt)
        return tend_rt

    def scalar_source_with_fire(scalar_old, source):
        return patch.scalar_source(scalar_source(scalar_old, source), scalar_old)

    driver._step_device_v841 = step_with_fire
    driver._theta_tendency = theta_tendency_with_fire
    driver._scalar_eddy_source = scalar_source_with_fire
    driver.fire_patch = patch
    return patch.receipt()


__all__ = ["CHECKPOINT_SCHEMA", "FirePatchGeometry", "FirePatchSettings", "HexFirePatch", "attach",
           "build_geometry", "check_carried", "load_door_config", "refuse_crown_in_exact_mode", "refuse_driver",
           "smoke_pairing_refusal", "smoke_rows"]
