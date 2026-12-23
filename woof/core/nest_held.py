"""The parent's microphysics, held under a nest that cannot carry its ice.

A two-way Kessler nest under a Thompson parent feeds back vapour, liquid and
temperature and leaves the parent its ice, and a WSM5 nest leaves any parent
its graupel and hail
(:func:`woof.core.microphysics_transition.feedback_kept_species`).  With the
parent's scheme running there too, it froze the nest's supercooled water
every step and kept the ice, and the next feedback put the water back: water
without limit.  So the parent's scheme leaves those columns as they were:

* the window is exactly the parent cells the feedback writes
  (:func:`woof.core.nest_interp.feedback_parent_bounds`).  A cell written
  but not held makes water (measured: two cells less on each side, and the
  parent went non-finite); a cell held but not written has no microphysics;
* they are restored word for word after the call, as WRF's clipped ring is
  (:func:`woof.core.microphysics._capture_spec_zone_ring`), except the
  effective radii, which stay the scheme's diagnosis of the fed-back liquid
  and the kept ice;
* surface rain there is the nest's: RAINNC by WRF's own feedback, and the
  per-step RAINNCV from :func:`mark_rain` (at FORCE) and
  :func:`deliver_rain` (at feedback).  The parent's surface, ocean coupling
  and wet deposition read it in the parent's next step, one step late: the
  restore leaves it in place there.  :func:`settle_move` and
  :func:`start_rain` keep each delivery read exactly once when the window
  moves or first appears.

The kept ice is moved by the parent's winds and neither falls, melts nor
grows until it leaves the window.  Under a partial-depth band
(``PartialNestCoupler``) the window is the levels below its interface, so ice
falls and grows above it.  :func:`bind` publishes the windows on the
parent before each of its steps, from the live edges, so moves, spawns and
restarts need nothing stored.
"""
from __future__ import annotations

ATTR = "_mp_held_windows"
#: Diagnosed by the scheme from what the column holds, so not restored.
DIAGNOSED = frozenset({"effc", "effi", "effs"})
#: Settled cloud (woof.core.thompson_cloud_booking), whose writer skips the
#: ring itself: under a nest the total is kept and the call's amount is zero.
BOOKED, BOOKED_CALL = "mp_cloudnc", "mp_cloudncv"
_MARK = "nest_held_rain_mark"
_NCV = ("mp_snowncv", "mp_graupelncv", "mp_hailncv", "mp_sr")


def window(coupler):
    """``(label, slices, (rows, columns))`` of the parent columns ``coupler``
    holds, or None.  A tile's part keeps the whole window's extent, which
    sizes its save buffers."""
    if not getattr(coupler, "holds_parent_microphysics", False):
        return None
    from woof.core.nest_interp import feedback_parent_bounds
    node = coupler.child_node
    ilo, ihi, jlo, jhi = feedback_parent_bounds(
        coupler.registrations["m"], spec_zone=node.cfg.run.spec_zone)
    levels = getattr(coupler, "held_levels", Ellipsis)
    return (f"nest{int(node.cfg.grid_id)}",
            (levels, slice(jlo, jhi + 1), slice(ilo, ihi + 1)),
            (jhi + 1 - jlo, ihi + 1 - ilo))


def section(arr, slc):
    """``slc`` on ``arr``: a band's window names its levels, which a surface
    field does not have."""
    return slc if slc[0] is Ellipsis or arr.ndim > 2 else (Ellipsis,) + slc[1:]


def diagnosed(name, slc) -> bool:
    """Whether the call's ``name`` stays in ``slc``.  A full-depth nest feeds
    its reflectivity back over the parent's; a band's 3-D diagnostics have
    other levels and stay its own, so there the parent keeps its scheme's."""
    return name in DIAGNOSED or (name == "refl_10cm" and slc[0] is not Ellipsis)


def surface_window(coupler):
    """The columns of :func:`window` on a surface field."""
    return (Ellipsis,) + window(coupler)[1][1:]


def save_shapes(dc, parent, *, tile_columns=None) -> dict[str, tuple[int, ...]]:
    """The slots holding ``dc`` costs: the parent's saved columns and the
    child's rain mark (priced on the child, whose parent is known there).
    With ``tile_columns`` the most one tile buffer of a streamed ``parent``,
    that many columns large, holds of its own (:func:`save_buffer`)."""
    from woof.core.microphysics_transition import feedback_kept_species
    from woof.core.physics_inventory import ring_guard_row
    run, nz = dc.run, parent.run.nz
    band = getattr(dc, "partial_nest", None)
    if band is not None:
        from woof.core.partial_nest import band_holds_parent
        if not band_holds_parent(band, parent.run, run):
            return {}
        nz = int(band.k_top)
    elif not feedback_kept_species(parent.run, run):
        return {}
    ratio, zone = int(dc.parent_grid_ratio), int(run.spec_zone)
    ny, nx = run.ny // ratio - 2 * zone, run.nx // ratio - 2 * zone
    if ny <= 0 or nx <= 0:
        return {}
    columns = ny * nx if tile_columns is None else min(ny * nx, int(tile_columns))
    row, tag = ring_guard_row(int(parent.run.mp_physics)), f"_nest{int(dc.grid_id)}"
    volumes = [n for n in row["state_fields"] if n not in DIAGNOSED] + (
        ["refl_10cm"] if band is None else [])
    slots = {f"mp_ring_save_{n}{tag}": (nz * columns,) for n in volumes}
    slots.update({f"mp_ring_save_{n}{tag}": (columns,)
                  for n in tuple(row["surface_slots"]) + (BOOKED,)})
    if tile_columns is None:
        slots[_MARK] = (run.ny, run.nx)
        if int(run.mp_physics) != 1:        # Kessler has no snow
            slots["nest_held_snow_mark"] = (run.ny, run.nx)
    return slots


def save_buffer(state, key, part, held):
    """The save buffer for ``part``, this tile's piece of ``held``.  Tiles
    share buffers and cut the window differently, so the slot has the size
    of the largest piece: the window or the tile, whichever is smaller."""
    label, _, extent = held
    rows, columns = (min(size, limit) for size, limit in zip(extent, state.qv.shape[-2:]))
    levels = part.size // (part.shape[-2] * part.shape[-1])
    slot = state.scratch((levels * rows * columns,), f"mp_ring_save_{key}_{label}")
    return slot[:part.size].reshape(part.shape)


def _publish(state, held) -> None:
    if held:
        setattr(state, ATTR, held)
    elif getattr(state, ATTR, None) is not None:
        delattr(state, ATTR)


def bind(node, *, feedback: bool) -> None:
    """Publish the windows ``node``'s next step holds."""
    _publish(node.state, () if not feedback else tuple(
        w for w in (window(child.coupler) for child in node.children
                    if child._started and child.coupler is not None)
        if w is not None))


def bind_tile(tile, held, spec) -> None:
    """Publish one tile's or rank's part of ``held`` on its state."""
    _publish(tile, tile_windows(held, spec) if held else ())


def tile_windows(held, spec):
    """``held`` in the indices of one tile's compute window."""
    out = []
    for label, (_, js, is_), extent in held:
        j0, j1 = max(js.start - spec.cj0, 0), min(js.stop - spec.cj0, spec.cny)
        i0, i1 = max(is_.start - spec.ci0, 0), min(is_.stop - spec.ci0, spec.cnx)
        if j1 > j0 and i1 > i0:
            out.append((label, (Ellipsis, slice(j0, j1), slice(i0, i1)), extent))
    return tuple(out)


def _carrier(state, name):
    owner = getattr(state, "_streamed_domain", None)
    if owner is not None:
        return owner.store.get(f"scratch/{name}")
    return state.existing_scratch(name)


def _device(value):
    import cupy as cp
    return cp.asarray(value)


#: What a nest may accumulate: its slot, the parent's per-step one, the mark.
_FALL = (("mp_rainnc", "mp_rainncv", _MARK),
         ("mp_snownc", "mp_snowncv", "nest_held_snow_mark"))


def _marked(coupler):
    """The rows of :data:`_FALL` this nest's scheme writes."""
    state = coupler.child_node.state
    for slot, step, mark in _FALL:
        total = _carrier(state, slot)
        if total is not None:
            yield total, step, mark


def mark_rain(coupler) -> None:
    """The nest's rain and snow totals when its steps of this parent step begin."""
    for total, _, mark in _marked(coupler):
        coupler.child_node.state.scratch(total.shape, mark)[...] = _device(total)


def deliver_rain(coupler) -> None:
    """The parent's per-step amounts under the nest: what the nest made
    since :func:`mark_rain` (RAINNCV, with the snow in it in SNOWNCV)."""
    import cupy as cp
    from woof.core.nest_interp import copy_fcn
    node = coupler.child_node
    child, parent = node.state, node.parent.state
    slc = surface_window(coupler)
    bucket = float(node.cfg.run.bucket_mm)
    fell = {}
    for total, step, mark in _marked(coupler):
        target = _carrier(parent, step)
        if target is None:
            continue
        amount = _device(total) - child.scratch(total.shape, mark)
        if bucket > 0 and step == "mp_rainncv":     # RAINNC rolled over into I_RAINNC
            amount = cp.where(amount < -0.5 * bucket, amount + cp.float32(bucket), amount)
        amount = cp.maximum(amount, 0)              # this nest's own nest moved
        whole = cp.zeros(target.shape, cp.float32)
        copy_fcn(whole, amount, coupler.registrations["m"],
                 spec_zone=node.cfg.run.spec_zone)
        fell[step] = whole[slc]
    rain, snow = fell.get("mp_rainncv"), fell.get("mp_snowncv")
    if rain is None:
        return
    if snow is not None:
        fell["mp_sr"] = cp.where(rain > 0, cp.minimum(snow / cp.where(rain > 0, rain, 1), 1), 0)
    for name in ("mp_rainncv",) + _NCV:
        value = _carrier(parent, name)
        if value is not None:
            _put(value, slc, fell.get(name))


def start_rain(coupler) -> None:
    """The nest starts: the parent has read its own last RAINNCV here."""
    slc = surface_window(coupler)
    for name in ("mp_rainncv",) + _NCV:
        value = _carrier(coupler.child_node.parent.state, name)
        if value is not None:
            _put(value, slc, None)


def settle_move(coupler, old) -> None:
    """The nest moved from ``old`` (:func:`window`).  Columns it leaves hold
    a delivery the parent has not read, so it is read now; columns it newly
    covers hold the parent's own last rain, read already, so it is cleared."""
    import cupy as cp
    parent = coupler.child_node.parent.state
    rain = _carrier(parent, "mp_rainncv")
    if rain is None:
        return
    was, now = (cp.zeros(rain.shape, bool) for _ in range(2))
    was[old[1]] = True
    now[window(coupler)[1]] = True
    whole = (Ellipsis, slice(None), slice(None))
    for name, target in _surface_fall(parent):
        left = cp.where(was & ~now, _device(_carrier(parent, name)), cp.float32(0))
        _put(target, whole, _device(target) + left)
    for name in ("mp_rainncv",) + _NCV:
        value = _carrier(parent, name)
        if value is not None:
            _put(value, whole, cp.where(now & ~was, cp.float32(0), _device(value)))


def ride_along(coupler, delta_i: int, delta_j: int) -> None:
    """The nest's parent moved under it by this many parent cells, and the
    parent's fields with it: the relocation settles from the window's old
    ground, in the parent's new indices."""
    held = window(coupler)
    if held is None:
        return
    label, (_, rows, columns), extent = held
    old = tuple(slice(max(s.start - d, 0), max(s.stop - d, 0))
                for s, d in ((rows, delta_j), (columns, delta_i)))
    coupler._held_before_move = (label, (Ellipsis,) + old, extent)


def retire(coupler) -> None:
    """The nest ends: the parent reads its last delivery now."""
    if window(coupler) is None:
        return
    slc = surface_window(coupler)
    parent = coupler.child_node.parent.state
    rain = _carrier(parent, "mp_rainncv")
    if rain is None:
        return
    for name, target in _surface_fall(parent):
        fell = _carrier(parent, name)[slc]
        _put(target, slc, _device(target[slc]) + _device(fell))
    start_rain(coupler)


def read_skipped(state) -> None:
    """A step without the scheme (a multirate run): the surface still reads
    the nest's delivery, which the step then clears."""
    held = getattr(state, ATTR, ())
    for name, target in _surface_fall(state) if held else ():
        for _, slc, _ in held:
            slc = section(target, slc)
            target[slc] += state.existing_scratch(name)[slc]


def _surface_fall(state):
    """``(per-step slot, what accumulates it for the parent's surface)``
    (PhysicsDriver.accept_microphysics)."""
    owner = getattr(state, "_streamed_domain", None)
    if owner is not None:
        pending, fields = owner.store.get("driver/pending_rainbl"), {
            n: owner.store.get(f"fields/{n}") for n in ("surface_rainncv", "surface_snowncv")}
    elif getattr(state, "physics", None) is None:
        return []
    else:
        pending, fields = state.physics._pending_rainbl, getattr(state.physics, "fields", {})
    return [(slot, target) for slot, target in (
        ("mp_rainncv", pending), ("mp_rainncv", fields.get("surface_rainncv")),
        ("mp_snowncv", fields.get("surface_snowncv")))
        if target is not None and _carrier(state, slot) is not None]


def _put(target, slc, value) -> None:
    import numpy as np
    if value is None:
        target[slc] = 0
    elif isinstance(target, np.ndarray):
        import cupy as cp
        target[slc] = cp.asnumpy(value)
    else:
        target[slc] = value
