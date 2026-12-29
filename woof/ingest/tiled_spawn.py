"""Birth of a prepared nest that streams on one card ([tiles]).

The newborn is built one tile window at a time from the live parent and
scattered into pinned host stores, so the card holds one window beside what
is already resident.  :mod:`woof.ingest.ranked_spawn` does the same across
cards, one window per card.
"""
from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np

from woof.core import streaming
from woof.core.adaptive_clock import maximum_map_factor
from woof.core.streamed_state import CanonicalStoreState
from woof.ensemble.state_sha import live_state_sha256
from woof.ingest.nest_init import _child_grid, parent_only_init, seed_rk_time_t_copies
from woof.ingest.nest_spawn_init import (
    SPAWN_INIT_CONTRACT, SpawnInitRefusal, _adopt_own_terrain,
)
from woof.ingest.ranked_spawn import (
    _allocate_stores, _clamp_window, _join_extrema, _moment_extrema,
    _scatter_birth, _static_window,
)
from tilestream.driver import geography_inventory
from tilestream.harness import tile_config
from tilestream.physics_inventory import carrier_scalars


def materialize_tiled_spawn(child_dc, parent_node, *, static_fields, preparer,
                            blend_width, trigger_receipt, vertical, decision, follower_slots=()):
    """Build the newborn into a host store and publish it.

    ``decision`` is the tiling the cold plan chose for this grid; the
    newborn's stepper reads ``(bundle, decision)`` off
    ``prepared.tiled_birth``.  The receipt is
    :func:`woof.ingest.nest_spawn_init.spawn_child_from_parent`'s."""
    import cupy as cp

    cfg = child_dc.run
    gid = int(child_dc.grid_id)
    grid = _child_grid(child_dc, parent_node)
    # The tiling was planned at the dormant placement's map factors.
    if cfg.use_adaptive_time_step:
        factor = maximum_map_factor(geography={
            "msfu": grid.mapfac_u().astype(np.float32),
            "msfv": grid.mapfac_v().astype(np.float32)})
        need = streaming._halo_for(cfg, SimpleNamespace(acoustic_map_factor=factor))
        if need > decision.halo:
            raise SpawnInitRefusal(
                f"d{gid:02d} spawn needs tile halo {need}, above the planned halo "
                f"{decision.halo}; set [tiles] halo = {need} or run that nest resident")
    specs = streaming.tile_specs(cfg, decision)
    fields = static_fields["static_fields"]
    parent_sha = live_state_sha256(parent_node.state)
    started = time.perf_counter()

    def window_of(spec):
        return (slice(spec.cj0, spec.cj0 + spec.cny),
                slice(spec.ci0, spec.ci0 + spec.cnx))

    def interpolate(spec):
        slab = parent_only_init(child_dc, parent_node, grid=grid,
                                window=window_of(spec), clamp_undershoot=False)
        slab.state._tile_buffer = True
        return slab

    # The clamp's bound is the whole field's, and it is applied before the
    # terrain adoption, so every window is read once before any is kept.
    extrema = _join_extrema(_moment_extrema(interpolate(spec).state)
                            for spec in specs)

    take_inventory = streaming.streamed_store_inventory()
    clamped, terrain_rows, land_rows = {}, [], []
    mirror = first = reference = None
    for index, spec in enumerate(specs):
        window = window_of(spec)
        slab = interpolate(spec)
        _clamp_window(slab.state, spec, extrema, clamped)
        slab = replace(slab, static_fields=_static_window(fields, cfg, window))
        slab_dc = replace(child_dc, run=tile_config(cfg, spec.cnx, spec.cny))
        terrain_rows.append(_adopt_own_terrain(
            slab, child_dc, slab.static_fields, blend_width=blend_width,
            vertical=vertical, window=window))
        land_rows.append(preparer.prepare(
            slab, slab_dc, parent_node, full_domain=child_dc,
            full_statics=fields, window=window, center_lat=grid.cen_lat))
        seeded = seed_rk_time_t_copies(slab.state)
        streaming.prime_lazy_carriers(slab.state, slab_dc.run)
        if getattr(slab.state, "_wrf_mass_carriers_cold", False):
            slab.state._wrf_mass_carriers_ready = False
        scalars = carrier_scalars(slab.state)
        # The windows its followed children fold into, before the carrier set freezes.
        for slot in follower_slots:
            slab.state.scratch((spec.cny, spec.cnx), slot)
        inventories = (take_inventory(slab.state), geography_inventory(slab.state))
        if mirror is None:
            mirror = _allocate_stores(inventories, cfg, spec, None)
            first, reference = slab, (scalars, inventories)
        elif scalars != reference[0]:
            raise SpawnInitRefusal(
                f"d{gid:02d} spawn window {index} has different scalar carriers")
        for inventory, destination in zip(inventories, mirror):
            _scatter_birth(inventory, destination, cfg, spec, index)
        cp.cuda.runtime.deviceSynchronize()
        del slab, inventories

    scalars, (inventory, geography_names) = reference
    store, geography = mirror

    def scratch(shape, slot, dtype=None):
        return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)

    template = first.state
    state = CanonicalStoreState(
        template, cfg, store=store, geography=geography, scalars=scalars,
        inventory=inventory, geography_inventory=geography_names,
        scratch_allocator=scratch)
    state.lateral_boundaries = None
    child_sha = live_state_sha256(state)
    parent_after = live_state_sha256(parent_node.state)
    if parent_after != parent_sha:
        raise SpawnInitRefusal(f"d{gid:02d} spawn changed the live parent state")
    child = replace(first, state=state, grid=grid, domain=child_dc,
                    static_fields=fields, positive_definite_clamp=clamped)
    preparer.publish(child, child_dc, parent_node)
    preparer.prepared_by_grid_id[gid].tiled_birth = (
        SimpleNamespace(store=store, geography=geography, scalars=scalars,
                        template=template, boundaries=None),
        decision)
    return {
        "contract": SPAWN_INIT_CONTRACT,
        "grid_id": gid,
        "parent_grid_id": int(parent_node.cfg.grid_id),
        "placement": [int(child_dc.i_parent_start), int(child_dc.j_parent_start)],
        "trigger": trigger_receipt,
        "statics": static_fields.get("receipt"),
        "terrain_by_window": terrain_rows,
        "land_surface_by_window": land_rows,
        "atmosphere_source": {"kind": "parent-sint", "windowed": True,
                              "positive_definite_clamp": clamped},
        "rk_seeds_refreshed": list(seeded),
        "parent_state_sha256_before": parent_sha,
        "parent_state_sha256_after": parent_after,
        "parent_bitwise_unchanged": True,
        "child_state_sha256": child_sha,
        "tiles": dict(count=len(specs), initialization_seconds=time.perf_counter() - started),
        "child_result": child,
    }
