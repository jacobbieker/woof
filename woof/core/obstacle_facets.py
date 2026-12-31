"""Facet energy balance on resolved obstacles (``obstacle_heat_opt = 2``).

woof's own option, beyond WRF parity (WRF has no resolved-building surface
energy balance), so exact mode refuses it and correct mode runs it.  With
``obstacle_heat_opt = 1`` the obstacles' surfaces are held at fixed
temperatures; here each surface is a *facet* with a live temperature:

* a skin node and a slab of :data:`LAYERS` equal layers behind it
  (:data:`NODES` nodes, the last the inside surface), from the facet's
  material (:data:`MATERIALS`): thickness, conductivity and volumetric heat
  capacity, albedo and emissivity;
* the air side is the Louis (1979) wall function: on roofs BEP+BEM's
  ``flux_flat`` with its stability functions (the law
  ``obstacle_heat_opt = 1`` uses there), on facades the same law neutral,
  from the wind along the wall, over half the wall-normal spacing;
* the inside surface exchanges heat with indoor air held at
  ``obstacle_indoor_temperature`` through the ISO 6946 interior surface
  coefficient (:data:`INDOOR_COEFFICIENT`);
* conduction is a backward-Euler step once per model step, after the last
  RK stage, with that stage's air-side fluxes: the ones the air took over
  the step, so the heat the air gains is the heat the facets give up.

The temperatures are float32 pairs (``t_hi + t_lo``): a step's increment is
usually far below one float32 word of 300 K.  The surface's shortwave and
longwave terms enter the same step (``q_sw``, ``lw_in``).

Checkpoints carry the facets as records keyed by face, ``(global mass-cell
index) * 5 + slot`` with the slots of :data:`woof.core.obstacles.HEAT_FACES`,
sorted by key.  The key names a face of the whole domain, not a rank's
window, so records written by any rank layout gather into the same arrays
(:func:`gather`) and a resume installs them by key.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from woof.core.device_cache import cuda_cache

#: Slab layers behind every facet, and its temperature nodes (skin first).
LAYERS = 4
NODES = LAYERS + 1
SLOTS = 5
_BLOCK = 128


@dataclass(frozen=True)
class Material:
    """One facet material: slab thickness (m), thermal conductivity
    (W m-1 K-1), volumetric heat capacity (J m-3 K-1), shortwave albedo and
    longwave emissivity."""

    thickness: float
    conductivity: float
    heat_capacity: float
    albedo: float
    emissivity: float


#: The materials table.  Conductivity and heat capacity are the dry values
#: of Oke (1987, Boundary Layer Climates, 2nd ed., table of the thermal
#: properties of natural and urban materials); albedo and emissivity are
#: mid-range values from the same book's table of urban radiative
#: properties.  Thicknesses are typical single-leaf walls and roof decks.
MATERIALS = {
    "concrete": Material(0.30, 1.51, 2.11e6, 0.25, 0.90),
    "brick": Material(0.25, 0.83, 1.37e6, 0.30, 0.90),
    "stone": Material(0.30, 2.19, 2.25e6, 0.35, 0.90),
    "asphalt": Material(0.10, 0.75, 1.94e6, 0.10, 0.95),
    "wood": Material(0.10, 0.19, 0.84e6, 0.30, 0.90),
}
#: What an unset ``obstacle_wall_material`` / ``obstacle_roof_material``
#: takes.
DEFAULT_MATERIAL = "concrete"

#: Inside-surface heat transfer coefficients (W m-2 K-1): the reciprocal of
#: ISO 6946's interior surface resistances, 0.13 m2 K W-1 for walls
#: (horizontal heat flow) and 0.10 for roofs (heat flow upward).
INDOOR_COEFFICIENT = {"wall": 1.0 / 0.13, "roof": 1.0 / 0.10}

#: The arrays a checkpoint carries per face, beside ``key``.
RECORDS = ("t_hi", "t_lo")
#: The checkpoint's member namespace and header key.
NAMESPACE = "facets/"
HEADER_KEY = "obstacle_facets"


def material(name: str) -> Material:
    return MATERIALS[name or DEFAULT_MATERIAL]


@dataclass
class Facets:
    """One domain's facets (host arrays are the truth until :meth:`upload`).

    ``key`` (int64, sorted) and ``slot`` per facet; ``slot_face`` the facet
    index of each heated cell's five slots (-1 where none), in the order of
    the heat-cell list it was built from.  ``t_hi``/``t_lo`` ``(n, NODES)``
    the temperature pair (K).  The rest are per-facet properties.
    """

    key: np.ndarray
    slot: np.ndarray
    slot_face: np.ndarray
    t_hi: np.ndarray
    t_lo: np.ndarray
    thickness: np.ndarray
    conductivity: np.ndarray
    heat_capacity: np.ndarray
    albedo: np.ndarray
    emissivity: np.ndarray
    h_in: np.ndarray
    indoor_temperature: float
    receipt: dict = field(default_factory=dict)
    device: dict | None = None

    @property
    def count(self) -> int:
        return int(self.key.size)

    def records(self) -> dict:
        """The checkpoint's per-face arrays, from the device when uploaded."""
        out = {"key": self.key}
        for name in RECORDS:
            value = getattr(self, name)
            if self.device is not None:
                import cupy as cp
                value = cp.asnumpy(self.device[name])
            out[name] = np.ascontiguousarray(value)
        return out

    def install(self, records: dict) -> None:
        """Take a checkpoint's records, matched face by face on ``key``."""
        key = np.asarray(records["key"], np.int64)
        if not np.array_equal(key, self.key):
            raise RuntimeError(
                "the checkpoint's obstacle facets are not this domain's "
                f"({key.size} records against {self.key.size} facets, or "
                "other faces): the buildings, the solid fraction or the "
                "grid differ from the run that wrote it")
        for name in RECORDS:
            value = np.asarray(records[name])
            if value.shape != getattr(self, name).shape or value.dtype != np.float32:
                raise RuntimeError(
                    f"the checkpoint's obstacle facet record {name!r} is "
                    f"{value.dtype}{value.shape}, expected "
                    f"float32{getattr(self, name).shape}")
            setattr(self, name, value.copy())
            if self.device is not None:
                import cupy as cp
                self.device[name] = cp.asarray(value)

    def upload(self) -> "Facets":
        import cupy as cp
        f32 = lambda a: cp.asarray(np.ascontiguousarray(a, np.float32))
        n = self.count
        self.device = dict(
            slot_face=cp.asarray(np.ascontiguousarray(self.slot_face, np.int32)),
            t_hi=f32(self.t_hi), t_lo=f32(self.t_lo),
            thickness=f32(self.thickness), conductivity=f32(self.conductivity),
            heat_capacity=f32(self.heat_capacity), emissivity=f32(self.emissivity),
            h_in=f32(self.h_in), q_sw=cp.zeros(n, cp.float32),
            lw_in=cp.zeros(n, cp.float32), hflux=cp.zeros(n, cp.float32),
            q_surf=cp.zeros(n, cp.float32), q_inside=cp.zeros(n, cp.float32),
            work_c=cp.zeros((n, NODES), cp.float32),
            work_d=cp.zeros((n, NODES), cp.float32))
        return self


def build(cells, cfg, shape) -> Facets:
    """The facets of a heat-cell list (:func:`woof.core.obstacles.build_heat_cells`).

    Every surface the list holds becomes a facet.  Its nodes start at the
    cell list's surface temperature (``obstacle_wall_temperature`` on
    facades, ``obstacle_roof_temperature`` on roofs).  ``shape`` is the
    domain's ``(nz, ny, nx)``: the keys are its global mass-cell indices.
    """
    del shape  # the cell indices are already the domain's
    present = cells.ts > 0
    n_cell, n_slot = np.nonzero(present)
    key = cells.cell.astype(np.int64)[n_cell] * SLOTS + n_slot
    order = np.argsort(key, kind="stable")
    key, n_cell, n_slot = key[order], n_cell[order], n_slot[order]
    slot_face = np.full((cells.count, SLOTS), -1, np.int32)
    slot_face[n_cell, n_slot] = np.arange(key.size, dtype=np.int32)
    roof = n_slot == SLOTS - 1
    wall_m = material(getattr(cfg, "obstacle_wall_material", ""))
    roof_m = material(getattr(cfg, "obstacle_roof_material", ""))
    prop = lambda name: np.where(roof, getattr(roof_m, name),
                                 getattr(wall_m, name)).astype(np.float32)
    start = cells.ts[n_cell, n_slot].astype(np.float32)
    t_hi = np.repeat(start[:, None], NODES, axis=1)
    h_in = np.where(roof, INDOOR_COEFFICIENT["roof"],
                    INDOOR_COEFFICIENT["wall"]).astype(np.float32)
    receipt = dict(
        facets=int(key.size), facade_facets=int((~roof).sum()),
        roof_facets=int(roof.sum()), layers=LAYERS,
        wall_material=getattr(cfg, "obstacle_wall_material", "") or DEFAULT_MATERIAL,
        roof_material=getattr(cfg, "obstacle_roof_material", "") or DEFAULT_MATERIAL,
        indoor_temperature_k=float(cfg.obstacle_indoor_temperature))
    return Facets(key=key, slot=n_slot.astype(np.int32), slot_face=slot_face,
                  t_hi=t_hi, t_lo=np.zeros_like(t_hi),
                  thickness=prop("thickness"), conductivity=prop("conductivity"),
                  heat_capacity=prop("heat_capacity"), albedo=prop("albedo"),
                  emissivity=prop("emissivity"), h_in=h_in,
                  indoor_temperature=float(cfg.obstacle_indoor_temperature),
                  receipt=receipt)


def attach(state, cfg, cells) -> Facets | None:
    """Build ``state._obstacle_facets`` from the heat cells; a resumed
    domain installs the records its checkpoint carried."""
    if cells is None or not cells.count:
        restored = getattr(state, "_obstacle_facets_restored", None)
        if restored is not None and np.asarray(restored["key"]).size:
            raise RuntimeError(
                "the checkpoint carries obstacle facets, but this domain has "
                "none: the buildings, the solid fraction or the grid differ "
                "from the run that wrote it")
        state._obstacle_facets = None
        return None
    facets = build(cells, cfg, state.p.shape)
    restored = getattr(state, "_obstacle_facets_restored", None)
    if restored is not None:
        facets.install(restored)
        state._obstacle_facets_restored = None
    state._obstacle_facets = facets.upload()
    return facets


@cuda_cache(maxsize=None)
def _module():
    from woof.core.kernels import load_module_no_ftz
    return load_module_no_ftz("obstacle_facets", no_fmad=True)


def apply(state, cfg, cells, *, final: bool) -> None:
    """The facets' sensible heat into this RK stage's ``rth_t``; after the
    last stage (``final``), one conduction step of every facet's slab."""
    facets = state._obstacle_facets
    if facets is None:
        return
    nz, ny, nx = state.p.shape
    cell, _, dzc = cells.device
    d = facets.device
    thb = state.thb
    theta_m = bool(getattr(state, "use_theta_m", 0)) and state.qv is not None
    qv = state.qv if theta_m else state.thp
    mod = _module()
    mod.get_function("obstacle_facet_heat")(
        ((cells.count + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(cells.count), np.int32(nx), np.int32(ny),
            np.int32(NODES), np.int32(thb.ndim == 3), np.int32(theta_m),
            np.float32(cfg.dx), np.float32(cfg.dy), np.float32(cfg.dt),
            np.float32(cfg.obstacle_wall_z0), cell, d["slot_face"], dzc,
            d["t_hi"], d["t_lo"], thb, state.thp, qv, state.p, state.alt,
            state.u, state.v, state.w, state.dnw, state.msft,
            np.int32(bool(state.has_msf)), state.rth_t, d["hflux"]))
    if final:
        step(facets, cfg.dt, lw_on=False)


def step(facets: Facets, dt: float, *, lw_on: bool) -> None:
    """One backward-Euler conduction step of every facet (device)."""
    d = facets.device
    n = facets.count
    _module().get_function("obstacle_facet_step")(
        ((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), np.int32(NODES), np.float32(dt),
            np.float32(facets.indoor_temperature), d["thickness"],
            d["conductivity"], d["heat_capacity"], d["emissivity"], d["h_in"],
            d["q_sw"], d["lw_in"], np.int32(bool(lw_on)), d["hflux"],
            d["t_hi"], d["t_lo"], d["work_c"], d["work_d"], d["q_surf"],
            d["q_inside"]))


def slab_probe(*, nodes: int, steps: int, dt: float, t_start, thickness,
               conductivity, heat_capacity, q_sw, h_in=0.0, t_in=0.0,
               hflux=0.0, emissivity=0.9, lw_in=0.0, lw_on=False):
    """The step kernel alone on standalone slabs (the conduction checks):
    ``steps`` steps of ``nodes`` nodes from ``t_start``; returns the
    temperatures (float64 of the pair), ``q_surf`` and ``q_inside`` of the
    last step and the storage change of that step (float64, J m-2)."""
    import cupy as cp
    q_sw = np.atleast_1d(np.asarray(q_sw, np.float32))
    n = q_sw.size
    full = lambda v: cp.asarray(np.broadcast_to(np.asarray(v, np.float32), (n,)).copy())
    t0 = np.broadcast_to(np.asarray(t_start, np.float32), (n, nodes)).copy()
    hi, lo = cp.asarray(t0), cp.zeros((n, nodes), cp.float32)
    work_c, work_d = cp.zeros_like(hi), cp.zeros_like(hi)
    q_surf, q_inside = cp.zeros(n, cp.float32), cp.zeros(n, cp.float32)
    args = [full(thickness), full(conductivity), full(heat_capacity),
            full(emissivity), full(h_in), cp.asarray(q_sw), full(lw_in),
            np.int32(bool(lw_on)), full(hflux)]
    fn = _module().get_function("obstacle_facet_step")
    before = None
    for i in range(int(steps)):
        if i == int(steps) - 1:
            before = cp.asnumpy(hi).astype(np.float64) + cp.asnumpy(lo)
        fn(((n + _BLOCK - 1) // _BLOCK,), (_BLOCK,), (
            np.int32(n), np.int32(nodes), np.float32(dt), np.float32(t_in),
            *args, hi, lo, work_c, work_d, q_surf, q_inside))
    after = cp.asnumpy(hi).astype(np.float64) + cp.asnumpy(lo)
    h = np.asarray(thickness, np.float64) / (nodes - 1)
    weight = np.ones(nodes)
    weight[0] = weight[-1] = 0.5
    storage = (np.asarray(heat_capacity, np.float64) * h)[..., None] \
        * weight * (after - before)
    return dict(temperature=after, q_surf=cp.asnumpy(q_surf).astype(np.float64),
                q_inside=cp.asnumpy(q_inside).astype(np.float64),
                storage=storage.sum(axis=-1))


# ---- checkpoint records ----------------------------------------------------

def manifest(state) -> dict:
    facets = getattr(state, "_obstacle_facets", None)
    if not facets:
        return {}
    return {NAMESPACE + name: value for name, value in facets.records().items()}


def header(state) -> dict | None:
    facets = getattr(state, "_obstacle_facets", None)
    if not facets:
        return None
    return {"schema": 1, "nodes": NODES, "slots": SLOTS,
            "records": list(RECORDS), "count": facets.count}


def validate(head, stored, cfg) -> None:
    """Refuse a checkpoint whose facet records this run cannot take (raises
    ValueError naming what is wrong)."""
    keys = {k for k in stored if k.startswith(NAMESPACE)}
    if head is None and not keys:
        return
    if int(getattr(cfg, "obstacle_heat_opt", 0) or 0) != 2:
        raise ValueError("the checkpoint carries obstacle facets, but this "
                         "run does not set obstacle_heat_opt = 2")
    if (not isinstance(head, dict) or head.get("schema") != 1
            or head.get("nodes") != NODES or head.get("slots") != SLOTS
            or head.get("records") != list(RECORDS)
            or keys != {NAMESPACE + n for n in ("key", *RECORDS)}):
        raise ValueError(f"malformed obstacle facet records ({head!r}, "
                         f"{sorted(keys)})")
    key = np.asarray(stored[NAMESPACE + "key"])
    count = head.get("count")
    if (key.dtype != np.int64 or key.shape != (count,)
            or (key.size > 1 and not np.all(np.diff(key) > 0))):
        raise ValueError("obstacle facet keys are not one sorted int64 "
                         f"record per face ({key.dtype}{key.shape})")
    for name in RECORDS:
        value = np.asarray(stored[NAMESPACE + name])
        if value.dtype != np.float32 or value.shape != (count, NODES):
            raise ValueError(f"obstacle facet record {name!r} is "
                             f"{value.dtype}{value.shape}")


def stash(stored, state) -> None:
    """Hold a checkpoint's facet records for the domain's attach (or
    install them now when the domain is already attached)."""
    keys = [k for k in stored if k.startswith(NAMESPACE)]
    if not keys:
        return
    records = {k[len(NAMESPACE):]: np.asarray(stored[k]) for k in keys}
    facets = getattr(state, "_obstacle_facets", None)
    if facets:
        facets.install(records)
    else:
        state._obstacle_facets_restored = records


def gather(parts) -> dict:
    """Records from several ranks' windows as one domain's: concatenated and
    sorted by key.  A face held twice (a halo) must carry equal words."""
    parts = [p for p in parts if p["key"].size]
    if not parts:
        return {"key": np.zeros(0, np.int64),
                **{n: np.zeros((0, NODES), np.float32) for n in RECORDS}}
    key = np.concatenate([p["key"] for p in parts])
    order = np.argsort(key, kind="stable")
    key = key[order]
    out = {"key": key}
    for name in RECORDS:
        out[name] = np.concatenate([p[name] for p in parts])[order]
    dup = np.flatnonzero(np.diff(key) == 0)
    for name in RECORDS:
        if not np.array_equal(out[name][dup].view(np.uint32),
                              out[name][dup + 1].view(np.uint32)):
            raise ValueError(f"a face held by two ranks differs in {name!r}")
    keep = np.ones(key.size, bool)
    keep[dup + 1] = False
    return {name: value[keep] for name, value in out.items()}


__all__ = ["DEFAULT_MATERIAL", "Facets", "HEADER_KEY", "INDOOR_COEFFICIENT",
           "LAYERS", "MATERIALS", "Material", "NAMESPACE", "NODES", "RECORDS",
           "apply", "attach", "build", "gather", "header", "manifest",
           "slab_probe", "stash", "step", "validate"]
