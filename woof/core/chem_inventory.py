"""Anthropogenic inventory emissions for the GOCART rows (process
``emission.inventory``, DESIGN 6.2).

WRF-Chem's only gridded-inventory path into the GOCART species is the
``emiss_opt == 6`` block of ``emissions_driver`` (chem/emissions_driver.F:
1597-1619): SO2 and sulfate from ``emis_ant`` in mol km-2 hr-1 through
``conv = 4.828e-4/rho_phy*dtstep/(dz8w*60.)``, and BC, OC, PM2.5 and PM10 in
ug m-2 s-1 through ``alt*dtstep/dz8w``, on levels ``kts .. kemit``.  The
kernel (``woof/core/kernels/chem_inventory.cu``) is that block with the
species taken from the table: every emission entry of a row that names this
process and whose ``vertical`` is ``surface`` or ``kemit`` is one term (the
``plumerise`` entries belong to the fire process).  WHICH arithmetic path a
term takes is decided by the row's units -- ``ppmv`` rows are WRF's gases and
sulfate and take ``conv``; ``ug kg-1`` rows take ``alt*dtstep/dz8w`` -- never
by its name.

WRF puts every anthropogenic BC and OC into the hydrophobic tracers (the
block adds ``e_bc`` to ``bc1`` and ``e_oc`` to ``oc1`` only); aging moves them
to the hydrophilic ones.  An entry's ``weight`` is therefore 1 in WRF's
split, and the rows say so.

Frames come from :class:`gpuwm.chem_sources.SourceFrames` already on the
model grid, or, for an annual inventory (``edgar-v81``, the download-free
``synthetic-anthro``), from :class:`woof.chem_inventory_frames.InventoryFrames`
on the domain's mass points, built once per domain: the source's own bc,
oc and so2 fields, or the GOCART split of its PM
(``speciation/gocart.v1.json``: ``pm25_unspeciated`` into p25,
``pm10_coarse`` into p10).  The entry's ``weight`` turns the source's units into WRF's
``emis_ant`` units before WRF's own expression runs (for a flux in
kg m-2 s-1: 1e9 to ug m-2 s-1, or ``1e6 * 3600 / (M/1000)`` to
mol km-2 hr-1 for a gas of molar mass ``M`` g mol-1).  That conversion is
WOOF-ArWen's and is written in the row, next to the source it converts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from datetime import timedelta

import numpy as np

from woof.chem_inventory_frames import frames_for_context, is_inventory

KEY = "emission.inventory"
LEDGER = "emitted"
#: The kernel translation units step() launches (priced by the preflight).
KERNEL_MODULES = ("chem_inventory",)
REQUIRES: tuple[str, ...] = ("rho", "alt", "dz8w")
ALLOCATES: tuple = ()

#: The WRF Registry default of ``kemit`` (registry.chem:3780).
WRF_KEMIT_DEFAULT = 9

#: Emission verticals this process owns; ``plumerise`` is the fire process's.
VERTICALS = ("surface", "kemit")
from woof.core.chem_radm2_emiss import EMISSIONS as RADM2_EMISSIONS  # noqa: E402


def rows(table):
    return table.rows_for(KEY)


@dataclass(frozen=True)
class InventoryTerm:
    row: str
    source: str
    field: str
    vertical: str
    weight: float     # float32 value, applied in float32 like the rest
    mode: int         # 0: ug m-2 s-1 path; 1: mol km-2 hr-1 path


def arithmetic_mode(units: str) -> int:
    """The WRF emiss_opt=6 path a row of these units takes."""
    if units == "ppmv":
        return 1
    if units == "ug kg-1":
        return 0
    raise ValueError(f"units {units!r} have no emiss_opt=6 arithmetic")


def pack_terms(row_objs) -> list[InventoryTerm]:
    terms = []
    for row in row_objs:
        get = (row.get if isinstance(row, dict)
               else lambda key, default=None, _r=row: getattr(_r, key, default))
        for entry in get("emissions") or ():
            if entry["vertical"] not in VERTICALS:
                continue
            if entry["field"] in RADM2_EMISSIONS:
                # A WRF emis_ant name (e_so2, ...): emission.radm2's entry
                # on a row the RADM2 sets share, never this process's.
                continue
            terms.append(InventoryTerm(
                row=get("name"), source=entry["source"], field=entry["field"],
                vertical=entry["vertical"],
                weight=float(np.float32(entry["weight"])),
                mode=arithmetic_mode(get("units"))))
    return terms


def launch_inventory_add(rho_phy, alt, dz8w, fields, emis, terms, *,
                         kemit: int, dtstep: float) -> None:
    """Add every term's emission into its row's field, in place.

    ``fields[i]`` is the float32 ``(nz, ny, nx)`` field term ``i`` adds to and
    ``emis[i]`` its float32 ``(nlev, ny, nx)`` or ``(ny, nx)`` frame (a 2-D
    frame is one level).  Terms add in list order, so two entries into one
    row add in the row's own emission order.
    """
    import cupy as cp

    from woof.core.kernels import get_kernel

    if not terms:
        return
    nz, ny, nx = rho_phy.shape
    for arr in (rho_phy, alt, dz8w, *fields):
        if arr.dtype != cp.float32 or arr.shape != (nz, ny, nx) \
                or not arr.flags.c_contiguous:
            raise ValueError("chem_inventory: fields must be C-contiguous "
                             f"float32 {(nz, ny, nx)}")
    frames = []
    nlev = []
    for e in emis:
        if e.ndim == 2:
            e = e.reshape(1, ny, nx)
        if e.dtype != cp.float32 or e.shape[1:] != (ny, nx) \
                or not e.flags.c_contiguous:
            raise ValueError("chem_inventory: emission frames must be "
                             f"C-contiguous float32 (nlev, {ny}, {nx})")
        frames.append(e)
        nlev.append(int(e.shape[0]))
    ncol = ny * nx
    kern = get_kernel("chem_inventory", "chem_inventory_add")
    threads = 128
    kern(((ncol + threads - 1) // threads,), (threads,),
         (rho_phy, alt, dz8w,
          cp.asarray(np.array([f.data.ptr for f in fields], np.uint64)),
          cp.asarray(np.array([f.data.ptr for f in frames], np.uint64)),
          cp.asarray(np.array(nlev, np.int32)),
          cp.asarray(np.array([t.mode for t in terms], np.int32)),
          cp.asarray(np.array([t.weight for t in terms], np.float32)),
          np.int32(len(terms)), np.int32(kemit), np.float32(dtstep),
          np.int32(nz), np.int64(ncol)))


def _valid_time(ctx):
    """The step's valid time, or ``None`` where the run names no start.

    A forecast's RunConfig carries no ``start_time`` (the chem state may);
    the annual inventory (:mod:`woof.chem_inventory_frames`) is the same at
    every time and reads none, so its run must not stop for want of one.
    """
    start = (getattr(ctx.cfg, "start_time", None)
             or getattr(getattr(ctx.state, "chem", None), "start_time", None))
    if start is None:
        return None
    return start + timedelta(seconds=float(ctx.clock.curr_secs))


def _terms(ctx):
    """The terms of the sources this run enables (``chem_sources``).  An
    inventory row whose source is not enabled emits nothing from it, as WRF
    with ``emiss_opt = 0``: enabling a source is the opt-in."""
    return _table_terms(ctx.table)


def _table_terms(table):
    enabled = set(getattr(table, "enabled_sources", ()))
    return [t for t in pack_terms(rows(table)) if t.source in enabled]


@lru_cache(maxsize=None)
def _annual_inventory(source: str) -> bool:
    """Is ``source`` an annual inventory woof.chem_inventory_frames serves?"""
    from woof.chem_inventory_frames import serves_source
    from woof.chem_table import catalog

    row = catalog().sources.get(source)
    return row is not None and serves_source(row)


def inventory_conflict(table) -> str | None:
    """Why ``table``'s annual-inventory emissions would be added twice, or
    None.  Two enabled inventories on one row add both; a row
    emission.radm2 also emits (``radm2``/``radm2sorg`` with a set that
    carries an emission.inventory row, such as ``cams_aq``'s so2 or
    ``anthro_pm``) takes the inventory through both processes, where WRF's
    single ``emiss_opt`` selects one block.  Shared by the configuration
    door (woof.config) and init."""
    inventories = {}
    for term in _table_terms(table):
        if _annual_inventory(term.source):
            inventories.setdefault(term.row, set()).add(term.source)
    doubled = {row: sorted(names) for row, names in inventories.items()
               if len(names) > 1}
    if doubled:
        return (f"chem_sources enables two anthropogenic inventories for the "
                f"rows {doubled}; their emissions would be added twice, so "
                "enable one")
    radm2 = {row.name for row in table.rows_for("emission.radm2")}
    if radm2 and inventories:
        # The radm2 speciation splits the same inventory into its own rows
        # (e_so2 into so2, e_pm25i/j into the SORGAM modes), so any annual
        # inventory on an emission.inventory row is a second copy of it.
        both = sorted(inventories)
        return (f"the rows {both} take an anthropogenic inventory through "
                "emission.inventory (the GOCART emiss_opt = 6 block) while "
                "emission.radm2 (emiss_opt = 3) emits the same inventory in "
                "this run; WRF selects one emiss_opt, so combine the RADM2 "
                "sets with neither cams_aq-style SO2 rows nor anthro_pm "
                "(which takes edgar-v81 by default when chem_sources names "
                "no inventory), or drop the RADM2 sets")
    return None


def check_user_inventories(table) -> None:
    """Refuse by name, before the first step, an enabled inventory read
    from user-downloaded files (cams-reg-ant) whose files are not in the
    emission cache (woof.chem_user_inventory).  Shared with emission.radm2."""
    from woof.chem_emission_frames import source_cache_dir
    from woof.chem_table import catalog
    from woof.chem_user_inventory import check_present, is_user_inventory

    sources = catalog().sources
    for name in sorted(set(getattr(table, "enabled_sources", ()))):
        row = sources.get(name)
        if row is not None and is_user_inventory(row):
            check_present(row, source_cache_dir(name))


def init(ctx):
    """Refuse what cannot emit, and read every annual inventory before the
    first step, so a missing file stops here."""
    check_user_inventories(ctx.table)
    for term in _terms(ctx):
        if (not _annual_inventory(term.source) and ctx.frames is None
                and not is_inventory(ctx.table.sources[term.source])):
            raise ValueError(
                f"row {term.row!r} takes inventory emissions from the "
                f"enabled source {term.source!r}, but this run has no source "
                "frames to read them from")
    conflict = inventory_conflict(ctx.table)
    if conflict:
        raise ValueError(conflict)
    for term in _terms(ctx):
        _term_frame(ctx, term, _valid_time(ctx))


def _term_frame(ctx, term, valid_time):
    """One term's device frame: the domain's own inventory provider for an
    annual inventory, else the driver's frames (or a table's own pinned
    archives, woof.chem_inventory_frames.frames_for_context)."""
    if _annual_inventory(term.source):
        return inventory_frame(ctx, term.source, term.field, valid_time)
    return frames_for_context(ctx).at(term.source, term.field, valid_time)


def temporal_profiles(cfg) -> str:
    """The run's ``inventory_temporal_profiles`` (RunConfig; default
    woof.chem_temporal_profiles.DEFAULT_PROFILES)."""
    from woof.chem_temporal_profiles import DEFAULT_PROFILES

    return getattr(cfg, "inventory_temporal_profiles", DEFAULT_PROFILES)


def build_provider(ctx):
    """An InventoryFrames on the domain's mass points, with each point's
    cell area when the run has map factors and dx/dy, and the run's
    temporal profiles.  Shared by emission.inventory and emission.radm2
    (woof.core.chem_radm2_emiss), which keep one each."""
    import cupy as cp
    from woof.chem_inventory_frames import InventoryFrames

    lat = cp.asnumpy(cp.asarray(ctx.met("xlat")))
    lon = cp.asnumpy(cp.asarray(ctx.met("xlong")))
    area = None
    msft = getattr(ctx.state, "msft", None)
    dx, dy = getattr(ctx.cfg, "dx", None), getattr(ctx.cfg, "dy", None)
    if msft is not None and dx and dy:
        area = float(dx) * float(dy) / np.asarray(cp.asnumpy(msft), np.float64) ** 2
    return InventoryFrames(lat, lon, cell_area_m2=area,
                           temporal_profiles=temporal_profiles(ctx.cfg))


def inventory_frame(ctx, source: str, field: str, valid_time=None):
    """The ``(ny, nx)`` float32 device frame of an annual inventory's
    ``field`` at ``valid_time`` (woof.chem_inventory_frames.inventory_field).
    The provider is built once per domain; the frame is rebuilt only when
    the source's temporal profiles move to a new evaluation instant (once
    per UTC hour with the default nominal-zone local time), and never for a
    source that is constant in time."""
    chem = ctx.state.chem
    cache = getattr(chem, "inventory_frames", None)
    if cache is None:
        cache = chem.inventory_frames = {}
    provider = getattr(chem, "inventory_provider", None)
    if provider is None:
        provider = chem.inventory_provider = build_provider(ctx)
        chem.inventory_host = {}
    key = provider.time_key(source, valid_time)
    cached = cache.get((source, field))
    if cached is not None and cached[0] == key:
        return cached[1]
    import cupy as cp
    from woof.chem_inventory_frames import inventory_field

    host = inventory_field(provider, source, field, valid_time)
    chem.inventory_host[(source, field)] = host
    chem.inventory_valid_time = valid_time
    chem.inventory_frames_receipt = None        # built on demand
    frame = cp.asarray(np.ascontiguousarray(host, np.float32))
    cache[(source, field)] = (key, frame)
    return frame


def source_receipt(state):
    """What the annual-inventory frames came from (chem_driver puts it in
    the receipt), built from the latest host frames when first asked for
    after they changed; None when no inventory source emitted."""
    chem = state.chem
    receipt = getattr(chem, "inventory_frames_receipt", None)
    host = getattr(chem, "inventory_host", None)
    if receipt is None and host:
        from woof.chem_inventory_frames import inventory_receipt

        provider = chem.inventory_provider
        when = getattr(chem, "inventory_valid_time", None)
        receipt = chem.inventory_frames_receipt = {
            name: inventory_receipt(provider, name, {
                f: a for (s, f), a in host.items() if s == name}, when)
            for name in sorted({s for s, _f in host})}
    return receipt


def step(ctx, dt, ktau):
    terms = _terms(ctx)
    if not terms:
        return
    when = _valid_time(ctx)
    fields = [ctx.field(ctx.table.row(t.row)) for t in terms]
    emis = [_term_frame(ctx, t, when) for t in terms]
    kemit = int(getattr(ctx.cfg, "kemit", WRF_KEMIT_DEFAULT))
    launch_inventory_add(ctx.met("rho"), ctx.met("alt"), ctx.met("dz8w"),
                         fields, emis, terms, kemit=kemit,
                         dtstep=float(dt))
