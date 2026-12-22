"""The parent's microphysics, held under a nest that cannot carry its ice.

A two-way Kessler nest under a Thompson parent feeds back vapour, liquid and
temperature and leaves the parent its ice
(:data:`woof.core.microphysics_transition.FEEDBACK_KEPT_SPECIES`).  With the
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
  per-step RAINNCV, which the parent's surface reads at its next step, from
  :func:`mark_rain` (at FORCE) and :func:`deliver_rain` (at feedback).

The kept ice is moved by the parent's winds and neither falls, melts nor
grows until it leaves the window.  :func:`bind` publishes the windows on the
parent before each of its steps, from the live edges, so moves, spawns and
restarts need nothing stored.
"""
from __future__ import annotations

ATTR = "_mp_held_windows"
#: Diagnosed by the scheme from what the column holds, so not restored.
DIAGNOSED = frozenset({"effc", "effi", "effs"})
#: Accumulators whose writer skips the ring itself, so only a held window
#: needs them kept (woof.core.thompson_cloud_booking).
BOOKED = ("mp_cloudnc", "mp_cloudncv")
_MARK = "nest_held_rain_mark"
_NCV = ("mp_snowncv", "mp_graupelncv", "mp_hailncv", "mp_sr")


def window(coupler):
    """``(label, slices)`` of the parent columns ``coupler`` holds, or None."""
    if not getattr(coupler, "holds_parent_microphysics", False):
        return None
    from woof.core.nest_interp import feedback_parent_bounds
    node = coupler.child_node
    ilo, ihi, jlo, jhi = feedback_parent_bounds(
        coupler.registrations["m"], spec_zone=node.cfg.run.spec_zone)
    return (f"nest{int(node.cfg.grid_id)}",
            (Ellipsis, slice(jlo, jhi + 1), slice(ilo, ihi + 1)))


def save_shapes(dc, parent) -> dict[str, tuple[int, ...]]:
    """The slots holding ``dc`` costs: the parent's saved columns and the
    child's rain mark (priced on the child, whose parent is known there)."""
    from woof.core.microphysics_transition import feedback_kept_species
    from woof.core.physics_inventory import ring_guard_row
    run = dc.run
    if (getattr(dc, "partial_nest", None) is not None
            or not feedback_kept_species(parent.run, run)):
        return {}
    ratio, zone = int(dc.parent_grid_ratio), int(run.spec_zone)
    ny, nx = run.ny // ratio - 2 * zone, run.nx // ratio - 2 * zone
    if ny <= 0 or nx <= 0:
        return {}
    row, tag = ring_guard_row(int(parent.run.mp_physics)), f"_nest{int(dc.grid_id)}"
    volumes = [n for n in row["state_fields"] if n not in DIAGNOSED] + ["refl_10cm"]
    slots = {f"mp_ring_save_{n}{tag}": (parent.run.nz, ny, nx) for n in volumes}
    slots.update({f"mp_ring_save_{n}{tag}": (ny, nx)
                  for n in tuple(row["surface_slots"]) + BOOKED})
    slots[_MARK] = (run.ny, run.nx)
    return slots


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
    for label, (_, js, is_) in held:
        j0, j1 = max(js.start - spec.cj0, 0), min(js.stop - spec.cj0, spec.cny)
        i0, i1 = max(is_.start - spec.ci0, 0), min(is_.stop - spec.ci0, spec.cnx)
        if j1 > j0 and i1 > i0:
            out.append((label, (Ellipsis, slice(j0, j1), slice(i0, i1))))
    return tuple(out)


def _carrier(state, name):
    owner = getattr(state, "_streamed_domain", None)
    if owner is not None:
        return owner.store.get(f"scratch/{name}")
    return state.existing_scratch(name)


def _device(value):
    import cupy as cp
    return cp.asarray(value)


def mark_rain(coupler) -> None:
    """The nest's rain total when its steps of this parent step begin."""
    state = coupler.child_node.state
    total = _carrier(state, "mp_rainnc")
    if total is not None:
        mark = state.scratch(total.shape, _MARK)
        mark[...] = _device(total)


def deliver_rain(coupler) -> None:
    """RAINNCV under the nest: the rain it made since :func:`mark_rain`."""
    import cupy as cp
    from woof.core.nest_interp import copy_fcn
    node = coupler.child_node
    child, parent = node.state, node.parent.state
    total, target = _carrier(child, "mp_rainnc"), _carrier(parent, "mp_rainncv")
    if total is None or target is None:
        return
    fell = _device(total) - child.scratch(total.shape, _MARK)
    bucket = float(node.cfg.run.bucket_mm)
    if bucket > 0:                      # RAINNC rolled over into I_RAINNC
        fell = cp.where(fell < 0, fell + cp.float32(bucket), fell)
    slc = window(coupler)[1]
    whole = cp.zeros(target.shape, cp.float32)
    copy_fcn(whole, fell, coupler.registrations["m"],
             spec_zone=node.cfg.run.spec_zone)
    _put(target, slc, whole[slc])
    for name in _NCV:                   # Kessler's precipitation is rain
        value = _carrier(parent, name)
        if value is not None:
            _put(value, slc, None)


def _put(target, slc, value) -> None:
    import numpy as np
    if value is None:
        target[slc] = 0
    elif isinstance(target, np.ndarray):
        import cupy as cp
        target[slc] = cp.asnumpy(value)
    else:
        target[slc] = value
