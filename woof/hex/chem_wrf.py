"""WRF-Chem column processes on the hex WOOF route: a chemistry config's ``wrf_chem`` block.

``--chemistry-config FILE`` whose ``gpuwm-hex.chemistry/v1`` document carries a ``wrf_chem`` block
(instead of ``species``) runs the WRF path's own chemistry on the hex mesh:

* the species set is WRF-Chem's, chosen as on the WRF namelist door: ``chem_opt`` through the set files'
  ``wrf_chem_opt`` (woof/data/chem/sets/*.json; 401 -> ``dust``), or ``chem_sets`` by name;
* the carried ``&chem`` knobs keep their WRF names and meanings (``dust_opt``, ``seas_opt``, ``chemdt``,
  ``wetscav_onoff``, ``vertmix_onoff``, ...) and pass through :func:`woof.config.validate_chem_config` on
  the column batch's own RunConfig, so the chem law the WRF path enforces is enforced here too;
* the rows are appended hex scalars, carried in their WRF units (``ug kg-1``, ``ppmv``) by the hex
  monotonic scalar FCT -- the mesh-native horizontal transport -- and handed to the processes as
  zero-copy ``(nz, 1, ncells)`` views;
* after each step's microphysics (WRF's ``solve_em`` then ``chem_driver`` order) the WRF process modules
  run in :data:`woof.core.chem_context.CHEM_STEP_ORDER` on a WRF-shaped column state.  The hex physics is
  the WRF PhysicsDriver on ``ny = 1`` columns (woof.core.mpas_column_batch), so every process reads the
  same met names (``ust``, ``rmol``, ``exch_h``, ...) and launches the same kernel on the same column bytes
  as on a WRF grid.  ``chem_prep`` (module_chem_utilities.F) is the WRF kernel itself; the one hex
  difference is the wind: MPAS winds are already A-grid, so ``u_phy``/``v_phy`` are the reconstructed
  cell winds rather than a destaggering of C-grid faces.

The mass ledger is the WRF driver's (every process's change filed under its declared bucket, the rest
under ``transport``), with hex layer mass ``dryrho * dz8w * areaCell`` in place of ARW's ``mu * dnw``.

Input chemistry follows the WRF namelist door (woof.namelist_chem): ``chem_in_opt`` and ``have_bcs_chem``
enable the rows' declared boundary sources (``chem_sources``), and a data-store source (CAMS) then fills the
rows through the WRF path's own remap, :func:`woof.chem_source_init.fill_boundary_sources`, on the cells as a
``(1, ncells)`` target grid: the initial state from the start's hydrostatic pressure (``chem_in_opt = 1``)
and, on a regional mesh (``have_bcs_chem = 1``), every lateral-boundary time from that boundary file's own
state.  Those boundary fields join the MPAS scalar driving pool beside the moisture species, so the rows take
the same specified- and relaxation-zone law every driven MPAS scalar takes (``atm_bdy_set_scalars``,
``atm_bdy_adjust_scalars``) -- the mesh-native boundary, as the transport is the mesh-native FCT -- rather than
WRF-Chem's flow-dependent inflow on a rectangular spec zone.

``aerosol_mp_coupling = "diagnose"`` runs the column physics as aerosol-aware Thompson (the
thompson_aero_column row, mp_physics = 28) and its ``nwfa``/``nifa`` rows are the state the WRF path's
coupling.thompson writes after every chem step (NOAA GSL's get_niwfa), diagnosed from the rows' source
composition at the start and, on a regional mesh, at every boundary time (driven with the rows).

Fire smoke (``biomass_burn_opt``, emission.fire with plumerise.freitas) reads the WRF path's hourly emission
frames (woof.chem_emission_frames.EmissionFrames) built on the cell centres: the cell-sum remap gives each
source point to its nearest model point, which on a Voronoi mesh is the cell that contains it, and the
per-cell mass becomes a flux through WRF's cell area ``dx dy / msft^2`` with an area-equivalent map factor
``msft = sqrt(dx dy / areaCell)``, so each cell's own area divides its own mass.

GOCART sulfur (chem.sulfur in gocart_simple and gocart_lite) reads three prescribed rows, WRF-Chem's
background oxidants backg_oh, backg_h2o2 and backg_no3.  They are not hex scalars: each is a ``(nz, 1, ncells)``
array beside the column state, filled once at the start from its data-store source (``cams-oxidants``, the
start day's daily mean) by the same remap on the cell centres, whether or not ``chem_in_opt`` asks for the
transported rows, and carried unchanged in the restart, as WRF-Chem reads ``wrfchemi_gocart_bg`` once into
wrfinput.  The set's oxidant source joins ``chem_sources`` as the WRF namelist door adds it.  The cell
centres feed the sulfur process's solar geometry (szangle), and the column's ``qi``, when the physics row
carries it, joins ``qc`` in WRF's cloud fraction.

``chem_conv_tr = 1`` under the column physics' cumulus scheme runs WRF-Chem's grelldrvct (convection.grell), which
is column-local: the hex chem step hands it the same met and the WRF PhysicsDriver's ``raincv_b`` (convtrans_prep's
average after Grell 3D or Grell-Devenyi, in the driver's fields), so it runs on the same terms as on a WRF grid.

SFIRE's bulk smoke (``emission.sfire``, the ``sfire_smoke`` and ``sfire_smoke_mixed`` sets' ``fire_smoke`` row) takes
its source from the fire patch (``woof.hex.fire_patch``, ``--fire-patch`` with ``[fire] fire_smoke = true`` on the
MPAS suite route): the patch emits into the row before the step's transport, as WRF's fire driver does, and books
the mass here (:meth:`HexWrfChemistry.fire_patch_smoke`: the SFIRE_SMOKE_* source records and the ``emitted``
ledger).  A run whose set carries it without a fire patch to feed it is refused by name.

Options whose coupling hex does not yet carry (aerosol-microphysics coupling) are refused by name rather than run
without their input.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

MODE = "wrf_chem"
#: The process keys hex runs (woof.chem_table.CHEM_PROCESS_MODULES).
PORTED_PROCESSES = frozenset((
    "emission.dust", "emission.seasalt", "emission.dms", "emission.inventory", "drydep.wesely", "drydep.gocart",
    "mixing.vertmx", "settling.gocart", "aging.gocart", "wetdep.ls", "optics.gocart",
    "coupling.thompson", "emission.fire", "plumerise.freitas",
    # RADM2 / RADM2SORG (chem_opt 1/2): WRF-Chem's gas phase, Fast-TUV photolysis, anthropogenic emissions
    # (emiss_opt 3) and the MADE/SORGAM aerosol with its deposition, the WRF path's own modules.
    "emission.radm2", "photolysis.ftuv", "chem.radm2", "drydep.sorgam", "aerosol.sorgam",
    # bio_emiss_opt = 1: WRF-Chem's simple Guenther biogenics on the RADM2 rows (the WRF path's module).
    "emission.biogenic",
    # bio_emiss_opt = 3 (MEGAN) rows: carried so the RADM2 sets load, inert at bio_emiss_opt != 3, and
    # bio_emiss_opt = 3 itself is refused (MEGAN_REFUSAL).
    "emission.megan", "emission.beis",
    # chem_conv_tr = 1: WRF-Chem's grelldrvct, column-local, closed on the column physics' RAINCV_B (the WRF
    # PhysicsDriver's raincv_b).
    "convection.grell",
    # GOCART sulfur (gocart_simple, gocart_lite) on its prescribed background oxidant rows.
    "chem.sulfur"))
#: Why the hex route refuses bio_emiss_opt = 3.
MEGAN_REFUSAL = ("MEGAN's input (bio_emiss.exe's wrfbiochemi file: isoprene emission factor, plant functional "
                 "types, monthly LAI, temperature and shortwave) exists only on a WRF grid, and no tool writes it on "
                 "an MPAS mesh; use bio_emiss_opt = 1 (Guenther, from the run's own land use) or the WRF route")
#: Process keys the hex mesh cannot run yet, and why.
UNPORTED_PROCESSES = {}
#: Process keys whose source is the fire patch (woof.hex.fire_patch, [fire] fire_smoke = true): it emits before
#: the transport and books the mass through HexWrfChemistry.fire_patch_smoke; the column step does not run them.
FIRE_PATCH_PROCESSES = frozenset(("emission.sfire",))
FIRE_PATCH_REFUSAL = ("emission.sfire (WRF-SFIRE's bulk fire smoke) takes its source from the fire patch: run the "
                      "MPAS suite route with --fire-patch whose [fire] sets fire_smoke = true")
#: ``&chem`` keys carried with their WRF meaning, and their Python types.
INT_KEYS = ("dust_opt", "dust_schme", "seas_opt", "dmsemis_opt", "wetscav_onoff", "vertmix_onoff", "aer_op_opt",
            "kemit", "chem_conv_tr", "aer_drydep_opt", "aer_ra_feedback", "biomass_burn_opt",
            "plumerisefire_frq", "spacewx_epp_opt", "bio_emiss_opt", "conv_tr_wetscav",
            "conv_tr_aqchem")
FLOAT_KEYS = ("chemdt", "dust_alpha", "dust_gamma", "dust_smtune", "dust_ustune", "bioemdt")
#: WOOF's fire keys (woof.config.RunConfig), strings.
STR_KEYS = ("fire_emission_mode", "plume_fire_properties", "spacewx_epp_source", "fire_diurnal_profile")
#: WOOF's solar-proton NOx/HOx source (woof.spacewx.epp_chem) in the RADM2 rows: set here, beside the rows it
#: feeds, since the column physics' config is judged before the chemistry joins it.  The polar caps come from
#: the cells' own latitude and longitude (set_geography), whatever the radiation.
#: (Typed with INT_KEYS/STR_KEYS; their cross-checks against the set's rows are load_table's.)
SPACEWX_KEYS = ("spacewx_epp_opt", "spacewx_epp_source")
#: Keys the hex route refuses at any value other than WRF's "off", with the reason.
OFF_ONLY_KEYS = {
    "mynn_chem_vertmx": "MYNN's chem mixing is not wired on the hex column route",
}
#: ``aerosol_mp_coupling`` values (woof.config.RunConfig) the hex route carries: ``diagnose`` selects the
#: aerosol-aware Thompson column row (thompson_aero_column, mp_physics = 28) and runs coupling.thompson.
MP_COUPLING = ("none", "diagnose")
#: Hex keys that are not WRF ``&chem`` keys.
HEX_KEYS = ("chem_opt", "chem_sets", "geog_root", "aerosol_mp_coupling")
#: WRF switches that ask for input chemistry from the rows' declared sources (woof.namelist_chem.SOURCE_KEYS).
SOURCE_SWITCHES = ("chem_in_opt", "have_bcs_chem")
#: WRF's anthropogenic-emission switch: emiss_opt = 3 (the eradmsorg package) enables each emission.radm2 row's
#: first inventory, and emiss_opt = 6 (gocart_ecptec) each emission.inventory (GOCART) row's, as the WRF namelist
#: door does (woof.namelist_chem EMISSION_SWITCHES, FIRST_SOURCE_ONLY).
EMISSION_SWITCHES = {"emiss_opt": {"emission.radm2": 3, "emission.inventory": 6}}
#: Every key a wrf_chem block may carry.  ``chem_sources`` is WOOF's RunConfig key: a comma list that names the
#: run's sources by hand (another inventory than a row's first, e.g. the offline ``synthetic-anthro``) and
#: replaces the switches' choice, under the same chem law (woof.config.validate_chem_config).
KNOWN_KEYS = (frozenset(INT_KEYS) | frozenset(FLOAT_KEYS) | frozenset(STR_KEYS) | frozenset(OFF_ONLY_KEYS)
              | frozenset(HEX_KEYS) | frozenset(SOURCE_SWITCHES) | frozenset(EMISSION_SWITCHES)
              | frozenset(("chem_sources",)))
#: Product suffixes of every transported row.
ROW_SUFFIXES = ("_column_mass", "_surface_concentration")
#: units of every product configure() declared, by name (history_units)
_UNITS = {}
G = 9.81


def _int(block, key, default):
    value = block.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"wrf_chem {key} must be an integer (WRF declares it an integer namelist key), got {value!r}")
    return value


def chem_set(block):
    """The one WOOF chem set the block selects."""
    from woof.chem_table import catalog
    if ("chem_opt" in block) == ("chem_sets" in block):
        raise ValueError("wrf_chem needs exactly one of chem_opt (WRF's package number) or chem_sets "
                         "(a woof/data/chem/sets name)")
    if "chem_opt" in block:
        from woof.namelist_chem import carried_menu, chem_set_for, package_status
        option = _int(block, "chem_opt", 0)
        name = chem_set_for(option, fork=False)
        if name is None:
            raise ValueError(f"wrf_chem chem_opt={option} has no WOOF species set; carried: {carried_menu()}."
                             + package_status(option))
        return name
    name = block["chem_sets"]
    if not isinstance(name, str) or "," in name or name not in catalog().sets:
        raise ValueError(f"wrf_chem chem_sets must name one set of {sorted(catalog().sets)}, got {name!r}")
    return name


def knobs(block):
    """The RunConfig fields the block sets, in WRF's names, type-checked."""
    unknown = sorted(set(block) - KNOWN_KEYS)
    if unknown:
        raise ValueError(f"wrf_chem keys {unknown} are not carried on the hex route; carried: "
                         f"{sorted(KNOWN_KEYS)}")
    out = {}
    for key in INT_KEYS:
        if key in block:
            out[key] = _int(block, key, 0)
    for key in FLOAT_KEYS:
        if key in block:
            value = block[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"wrf_chem {key} must be a finite number, got {value!r}")
            out[key] = float(value)
    for key in STR_KEYS:
        if key in block:
            if not isinstance(block[key], str):
                raise ValueError(f"wrf_chem {key} must be a string, got {block[key]!r}")
            out[key] = block[key]
    for key, reason in OFF_ONLY_KEYS.items():
        if key in block and block[key] not in (0, False):
            raise ValueError(f"wrf_chem {key}={block[key]!r}: {reason}; only WRF's off value is accepted")
    if out.get("bio_emiss_opt") == 3:
        raise ValueError(f"wrf_chem bio_emiss_opt=3: {MEGAN_REFUSAL}")
    if out.get("bio_emiss_opt") == 2:
        raise ValueError("wrf_chem bio_emiss_opt=2: BEIS's reference emissions (the wrfbiochemi file's SEBIO_*, "
                         "NOAG_* and SLAI) exist only on a WRF grid, and no tool writes them on an MPAS mesh; use "
                         "bio_emiss_opt = 1 (Guenther) or the WRF route")
    return out


def mp_coupling(block):
    """The block's ``aerosol_mp_coupling`` (default ``none``)."""
    value = block.get("aerosol_mp_coupling", "none")
    if value not in MP_COUPLING:
        raise ValueError(f"wrf_chem aerosol_mp_coupling must be one of {MP_COUPLING} on the hex route (the "
                         f"physics row is chosen by it, so WRF's 'auto' has no row to read), got {value!r}")
    return value


def physics_row(raw):
    """The column physics row a wrf_chem block runs beside: aerosol-aware Thompson when it couples."""
    return "thompson_aero_column" if mp_coupling(raw["wrf_chem"]) == "diagnose" else "wsm6_column"


#: The Thompson number fields coupling.thompson writes (woof.core.chem_mp_coupling.TARGETS order).
NUMBER_FIELDS = ("nwfa", "nifa")


def switches(block):
    """``{chem_in_opt, have_bcs_chem}`` as 0/1, WRF's integer and logical keys."""
    out = {}
    for key in SOURCE_SWITCHES:
        value = block.get(key, 0)
        if value not in (0, 1) or (key == "chem_in_opt" and isinstance(value, bool)):
            raise ValueError(f"wrf_chem {key} must be 0 or 1 (off, or from the rows' declared sources), "
                             f"got {value!r}")
        out[key] = int(value)
    return out


def chem_sources(name, block):
    """The run's ``chem_sources``: the rows' boundary sources when an input switch is on and their inventories
    when ``emiss_opt`` asks for them, as the WRF namelist door enables them (woof.namelist_chem); or the block's
    own ``chem_sources``.  A source a data store serves is the only kind a frame can be filled from
    (woof.config.validate_chem_config refuses the rest)."""
    from woof.namelist_chem import _sources_for
    if "chem_sources" in block:
        named = block["chem_sources"]
        if not isinstance(named, str):
            raise ValueError(f"wrf_chem chem_sources must be a comma list of source names, got {named!r}")
        return tuple(n.strip() for n in named.split(",") if n.strip())
    on = switches(block)
    burn = {"biomass_burn_opt": _int(block, "biomass_burn_opt", 0)}
    emiss = emission_switches(name, block)
    sources = _sources_for(name, {**on, **burn, **emiss})
    if not any(on.values()) and not burn["biomass_burn_opt"] and not any(emiss.values()):
        # Only a sulfur set's oxidant source (the prescribed rows' input) is enabled with every switch off.
        return sources
    if not any(on.values()):
        return sources
    if not sources:
        raise ValueError(f"wrf_chem {[k for k, v in on.items() if v]} asks for input chemistry, and set "
                         f"{name!r} declares no boundary source for its rows")
    return sources


def emission_switches(name, block):
    """``{emiss_opt}``: 0 (nothing emitted, WRF's default) or the value the set's emission process answers."""
    from woof.chem_table import load_sets
    out = {}
    for key, carriers in EMISSION_SWITCHES.items():
        value = _int(block, key, 0)
        if value:
            processes = set(load_sets([name], ()).processes)
            answered = {v for process, v in carriers.items() if process in processes}
            if value not in answered:
                raise ValueError(f"wrf_chem {key} = {value}: set {name!r} answers {sorted(answered) or 'none'}")
        out[key] = value
    return out


def load_table(raw):
    """(set name, ChemTable, knobs) for a wrf_chem config, refusing what hex cannot run."""
    from woof.chem_table import load_sets
    block = raw["wrf_chem"]
    if not isinstance(block, dict):
        raise ValueError("wrf_chem must be an object")
    if raw.get("inputs"):
        raise ValueError("wrf_chem takes its emissions from the WRF processes; an inputs block (initial "
                         "composition and emission frames) is not remapped onto WRF-Chem rows yet")
    from woof.config import apply_chem_set_defaults
    name = chem_set(block)
    # A set's reference-scheme defaults fill the keys the block leaves unset (the WRF loaders' rule).
    values = {key: value for key, value in apply_chem_set_defaults({"chem_sets": name, **knobs(block)}).items()
              if key != "chem_sets"}
    mp_coupling(block)
    table = load_sets([name], chem_sources(name, block))
    for key in table.processes:
        if key in UNPORTED_PROCESSES:
            raise ValueError(f"wrf_chem set {name!r} runs {key}: {UNPORTED_PROCESSES[key]}")
        if key not in PORTED_PROCESSES and key not in FIRE_PATCH_PROCESSES:
            raise ValueError(f"wrf_chem set {name!r} runs {key}, which the hex route does not carry")
    unserved = [row.name for row in table.prescribed if not _prescribed_source(table, row)]
    if unserved:
        raise ValueError(f"wrf_chem set {name!r} has prescribed rows {unserved} whose enabled sources include "
                         "no data-store source to fill them at the start on the hex mesh")
    if not table.transported:
        raise ValueError(f"wrf_chem set {name!r} transports no rows")
    if any(key in values for key in SPACEWX_KEYS):
        from woof.config import ConfigurationRefused, validate_spacewx_epp_keys
        try:
            validate_spacewx_epp_keys(values.get("spacewx_epp_opt", 0), values.get("spacewx_epp_source", ""),
                                      lambda: table)
        except ConfigurationRefused as exc:
            raise ValueError(f"wrf_chem {exc}") from None
    return name, table, values


def _require_prescribed(table, receipts, sources):
    """Refuse a start whose receipts leave a prescribed row unfilled (it would stay zero)."""
    filled = {name for receipt in receipts for name in receipt.get("rows", ())}
    missing = [row.name for row in table.prescribed if row.name not in filled]
    if missing:
        raise ValueError(f"wrf_chem prescribed rows {missing} were not filled from {list(sources)}")


def _prescribed_source(table, row):
    """The data-store source that fills a prescribed row at the start, or None."""
    for entry in row.boundary:
        source = table.sources.get(entry["source"])
        if entry["source"] in table.enabled_sources and source is not None and source.format == "wrf_gocart_bg":
            # Refused whether or not another enabled source comes first: on hex it could never be read.
            raise ValueError(
                f"wrf_chem prescribed row {row.name!r}: chem source {source.name!r} is WRF-Chem's own "
                "wrfchemi_gocart_bg / prep_chem_sources file, which lives on a WRF Arakawa-C mass grid and "
                "WRF eta levels; a hex mesh has neither, so use cams-oxidants on hex")
    for entry in row.boundary:
        if entry["source"] in table.enabled_sources and entry.get("frames", "all") in ("all", "initial"):
            source = table.sources.get(entry["source"])
            return source if source is not None and source.acquisition is not None else None
    return None


def product_names(table):
    from woof.core.chem_context import chem_processes
    names = [row.name + suffix for row in table.transported for suffix in ROW_SUFFIXES]
    units = {row.name + "_column_mass": "kg m-2" for row in table.transported}
    units.update({row.name + "_surface_concentration": "ug m-3" for row in table.transported})
    for _key, module in chem_processes(table):
        rows = module.rows(table)
        for alloc in getattr(module, "ALLOCATES", ()):
            for name in _output_names(alloc, len(rows)):
                names.append(name)
                units[name] = alloc.units
    for row in table.transported:
        units[row.name] = row.units
    return tuple(names), units


def _output_names(alloc, nrows):
    if alloc.output_name is None or alloc.shape not in ("2d", "rows_2d"):
        return ()
    if alloc.shape == "2d":
        return (alloc.output_name.lower(),)
    if "{n}" not in alloc.output_name:
        return ()
    return tuple(alloc.output_name.format(n=i + 1).lower() for i in range(nrows))


def declare(raw):
    """Register the product units; returns the transported rows."""
    _name, table, _values = load_table(raw)
    _UNITS.update(product_names(table)[1])
    return table.transported


def history_units(name):
    return _UNITS.get(name)


def history_metadata(raw, digest):
    name, table, values = load_table(raw)
    block = raw["wrf_chem"]
    return json.dumps({"schema": "gpuwm-hex.chemistry/v1", "mode": MODE, "config_sha256": digest,
                       "chem_set": name, "knobs": values, "input_chemistry": switches(block),
                       "chem_sources": list(chem_sources(name, block)),
                       "aerosol_mp_coupling": mp_coupling(block),
                       "rows": [{"name": r.name, "units": r.units} for r in table.transported],
                       "transport": "hex monotonic scalar FCT (mesh-native)",
                       "processes": list(table.processes)}, sort_keys=True)


def product_slugs(receipt):
    return tuple("var:wrf_" + name for name in receipt["products"])


class HexChemState:
    """``state.chem`` for the column state: the WRF ChemState's surface, no arena.

    The rows live in the hex scalar array, so there is no ``(2, n, nz, ny, nx)`` arena and no time copy
    (no hex process reads one: pre-transport sources are refused).
    """

    def __init__(self, table):
        self.table = table
        self.transported = table.transported
        self.prescribed = table.prescribed
        self.processes = None
        self.initialized = False
        self.ledger_started = True
        #: A mesh has no WRF domain edge: GOCART deposition runs in every column
        #: (woof.core.chem_drydep_aerosol).
        self.no_domain_edge = True

    def fields(self, state):
        return tuple(getattr(state, row.state_attr) for row in self.transported)


def _layer_mass(dryrho, dz8w, area):
    """kg of dry air per layer and cell, float64 (nz, 1, nc)."""
    import cupy as cp
    return dryrho.astype(cp.float64) * dz8w.astype(cp.float64) * area


def _masses(fields, rows, layer):
    """Each row's mass in kg (float64 vector on the device)."""
    import cupy as cp
    from woof.core.chem_driver import _kg_per_unit
    if not fields:
        return cp.zeros(0, cp.float64)
    return cp.stack([cp.sum(f.astype(cp.float64) * layer) * _kg_per_unit(row)
                     for f, row in zip(fields, rows)])


class _RadiationPrep:
    """The chem_prep fields the step's radiation reads: already refreshed from the phase-one columns."""

    def __init__(self, runtime):
        self.runtime = runtime

    def get(self, name):
        return self.runtime.prep.get(name)

    def refresh(self, state):
        if self.runtime.radiation_time != float(state.elapsed_seconds):
            raise RuntimeError("chemistry aerosol optics were not prepared from this step's phase-one columns")


class _RadiationChem:
    """``state.chem`` on the column seam's own state, for woof.core.chem_radiation.prepare."""

    def __init__(self, runtime):
        chem = runtime.state.chem
        self.table, self.transported, self.prescribed = chem.table, chem.transported, chem.prescribed
        self.processes = runtime.processes
        self.start_time = runtime.state.start_time
        self.prep = _RadiationPrep(runtime)

    def fields(self, state):
        return tuple(getattr(state, row.state_attr) for row in self.transported)


class HexWrfChemistry:
    """The WRF chem step on hex columns (see module docstring)."""

    def __init__(self, path, raw, digest, *, cfg, area, nlev, ncells, offset, start_time,
                 fnm, fnp, terrain=None):
        import cupy as cp
        from woof.config import validate_chem_config
        from woof.core.chem_context import (LEDGER_BUCKETS, allocation_shape, chem_processes)
        from woof.core.chem_state import LEDGER_TOTALS, ledger_attr, process_attr
        self.path, self.raw, self.digest = Path(path), raw, digest
        self.set_name, self.table, self.values = load_table(raw)
        self.switches = switches(raw["wrf_chem"])
        self.sources = chem_sources(self.set_name, raw["wrf_chem"])
        self.nlev, self.ncells, self.offset = int(nlev), int(ncells), int(offset)
        nx = self.ncells
        self.coupling = mp_coupling(raw["wrf_chem"])
        self.cfg = replace(cfg, chem_sets=self.set_name, chem_sources=",".join(self.sources),
                           aerosol_mp_coupling=self.coupling, **self.values)
        validate_chem_config(self.cfg)
        if self.cfg.nz != self.nlev or self.cfg.ny != 1 or self.cfg.nx != nx:
            raise ValueError("chemistry column config and hex column shape differ")
        self.area = cp.asarray(area, dtype=cp.float64).reshape(1, nx)
        self.rows = self.table.transported
        self.state = s = SimpleNamespace()
        s.chem = HexChemState(self.table)
        s.start_time = start_time
        s.chem.start_time = start_time
        s.elapsed_seconds = 0.0
        shape3 = (self.nlev, 1, nx)
        z = lambda *shape: cp.zeros(shape, dtype=cp.float32)
        s.p, s.thp, s.alt = z(*shape3), z(*shape3), z(*shape3)
        s.qv, s.qc, s.qr = z(*shape3), z(*shape3), z(*shape3)
        s.thb, s.phb = z(self.nlev), z(self.nlev + 1)
        s.php, s.w = z(self.nlev + 1, 1, nx), z(self.nlev + 1, 1, nx)
        # chem_prep destaggers C-grid faces; MPAS winds are cell winds, written over u_phy/v_phy.
        s.u, s.v = z(self.nlev, 1, nx + 1), z(self.nlev, 2, nx)
        s.fnm, s.fnp = cp.asarray(fnm, dtype=cp.float32), cp.asarray(fnp, dtype=cp.float32)
        s.use_theta_m = 0
        s.chem_prep_version = self.cfg.chem_prep_version
        # A per-cell quantity (the fire source's mass per cell and hour) becomes a flux through WRF's cell
        # area dx dy / msft^2; this area-equivalent map factor makes that the Voronoi cell's own area.
        s.msft = cp.asarray(np.sqrt(float(cfg.dx) * float(cfg.dy) / np.asarray(area, dtype=np.float64)),
                            dtype=cp.float32).reshape(1, nx)
        s.has_msf = False
        s.ht = z(1, nx) if terrain is None else cp.asarray(terrain, dtype=cp.float32).reshape(1, nx)
        s.nwfa = s.nifa = None
        s.physics = SimpleNamespace(fields={}, microphysics=None)
        self.winds = (z(*shape3), z(*shape3))
        #: the cell centres as the WRF physics driver's chem export names them (``xlat``, ``xlong``,
        #: degrees, ``(1, ncells)``), for the processes that read the geography (fire timing)
        self.geography = {}
        n = len(self.rows)
        for name in (*LEDGER_TOTALS, *LEDGER_BUCKETS):
            setattr(s, ledger_attr(name), cp.zeros(n, dtype=cp.float64))
        setattr(s, ledger_attr("started"), cp.ones(1, dtype=cp.int32))
        self.serialized = [ledger_attr(name) for name in (*LEDGER_TOTALS, *LEDGER_BUCKETS)]
        # Prescribed rows (GOCART's background oxidants) are column arrays, not hex scalars: filled once at
        # the start (fill_prescribed) and carried in the restart, as WRF keeps them in wrfinput and restarts.
        # No step writes them, so a step's rollback copy leaves them out.
        self.prescribed_attrs = [row.state_attr for row in self.table.prescribed]
        for attr in self.prescribed_attrs:
            setattr(s, attr, z(*shape3))
        #: the column's cloud ice, for chem.sulfur's cloud fraction (WRF reads moist(p_qi) when present)
        self.reads_qi = bool(self.table.rows_for("chem.sulfur"))
        s.qi = None
        seen = set()
        #: True once a fire patch feeds the FIRE_PATCH_PROCESSES rows (fire_patch_smoke); without one the first
        #: step refuses them by name.
        self.fire_patch_bound = False
        self.patch_sourced = frozenset(key for key, _ in chem_processes(self.table) if key in FIRE_PATCH_PROCESSES)
        if self.patch_sourced and any(row.units != "ug kg-1" for row in self.table.rows_for("emission.sfire")):
            # emission.sfire's own init check, which the skipped column init would have made.
            raise ValueError("emission.sfire rows must carry ug kg-1 of dry air")
        for key, module in chem_processes(self.table):
            if getattr(module, "TIMING", "post_step") != "post_step" and key not in FIRE_PATCH_PROCESSES:
                raise ValueError(f"wrf_chem process {key} runs before transport, which hex does not schedule")
            nrows = len(module.rows(self.table))
            for alloc in getattr(module, "ALLOCATES", ()):
                if alloc.name in seen:
                    raise ValueError(f"chem process {key}: array {alloc.name!r} is declared twice")
                seen.add(alloc.name)
                attr = process_attr(alloc)
                setattr(s, attr, cp.zeros(allocation_shape(alloc, nrows, self.nlev, 1, nx), dtype=alloc.dtype))
                if alloc.restart == "serialize":
                    self.serialized.append(attr)
        self.processes = chem_processes(self.table)
        s.chem.processes = self.processes
        self.ddvel = cp.zeros((len(self.table.rows), 1, nx), dtype=cp.float32)
        self.prep = None
        self.pending = None
        self.steps = 0
        self.driver = None
        self.provider_receipt = None
        self.restart_provider_receipt = None
        self.initial_mass_kg = [0.0] * n
        #: fill_boundary_sources receipts of the initial composition (chem_in_opt = 1)
        self.initial_receipts = None
        #: the regional boundary reader (have_bcs_chem = 1)
        self.boundary_reader = None
        self.radiation_time = None
        self.seam_state = None
        if self.feedback:
            from woof.physics_compat import RRTMG_VARIANT_LEGACY, rrtmg_variant
            if rrtmg_variant(self.cfg) != RRTMG_VARIANT_LEGACY:
                raise ValueError("wrf_chem aer_ra_feedback on the hex route feeds the legacy RRTMG the column "
                                 "physics runs; this configuration selects another radiation")

    @property
    def feedback(self):
        return bool(self.cfg.aer_ra_feedback)

    #: chem_backend hooks: the post-RK preparation reconstructs the cell winds (u_phy, v_phy); with
    #: feedback the phase-one radiation reads the chemistry.
    phase2_winds = True

    @property
    def needs_phase_one(self):
        return self.feedback

    def columns(self, prepared, phase):
        # Phase one hands the seam the hydrostatic pressure (the radiation reads it); after the RK step
        # the physics reads the EOS pressure.
        return columns_from_prep(prepared, pressure="pres_hyd_p" if phase == "phase_one" else "pres_p")

    def before_phase_one(self, scalars, columns, *, elapsed_seconds):
        self.prepare_radiation(scalars, columns, elapsed_seconds=elapsed_seconds)

    # -- aerosol-radiation feedback ---------------------------------------------------------------
    def bind_seam(self, seam):
        """Hand the column seam's radiation the chemistry (WRF aer_ra_feedback): its RunConfig gains the
        chem keys, its state the rows and optics arrays, exactly as a WRF domain's radiation sees them
        through woof.core.chem_radiation.prepare.

        Every run also takes from the seam what the WRF driver hands its chem processes beside the fields:
        the land-surface parameter tables (Wesely deposition reads the run's land-use dataset, WRF's MMINLU,
        from them) and, when a process reads it, the radiation-time GSW plane, which the WRF driver allocates
        only for a chem run (woof.core.physics: ``"gsw" in chem_physics_reads(cfg)``) and the column seam's
        own config names no chemistry."""
        driver = getattr(seam, "_driver", None)
        if driver is not None:
            self.state.physics.noah_params = getattr(driver, "noah_params", None)
            self.state.physics.noahmp_params = getattr(driver, "noahmp_params", None)
            self.state.physics.ruc_params = getattr(driver, "ruc_params", None)
            from woof.core.chem_context import chem_physics_reads
            if "gsw" in chem_physics_reads(self.cfg) and "gsw" not in driver.fields:
                import cupy as cp
                driver.fields["gsw"] = cp.zeros((1, self.ncells), dtype=cp.float32)
        if not self.feedback:
            return
        from woof.core.chem_state import process_attr
        seam._cfg = replace(seam._cfg, chem_sets=self.cfg.chem_sets, chem_sources="",
                            aerosol_mp_coupling="none", aer_ra_feedback=self.cfg.aer_ra_feedback,
                            aer_op_opt=self.cfg.aer_op_opt)
        state = seam._state
        state.chem = _RadiationChem(self)
        for _key, module in self.processes:
            for alloc in getattr(module, "ALLOCATES", ()):
                attr = process_attr(alloc)
                setattr(state, attr, getattr(self.state, attr))
        self.seam_state = state

    def prepare_radiation(self, scalars, columns, *, elapsed_seconds):
        """Before phase one: the rows at the start of the step and chem_prep from the phase-one columns
        (WRF's radiation reads chem at the start of its step)."""
        if not self.feedback:
            return
        if self.seam_state is None:
            raise RuntimeError("aer_ra_feedback needs the column seam bound (bind_seam)")
        self.bind_rows(scalars)
        for row in self.rows:
            setattr(self.seam_state, row.state_attr, getattr(self.state, row.state_attr))
        self.state.elapsed_seconds = float(elapsed_seconds)
        self.refresh(columns)
        self.radiation_time = float(elapsed_seconds)

    # -- column binding ---------------------------------------------------------------------------
    def bind_rows(self, scalars):
        """Point every row's ``chem_<name>`` at its hex scalar row (zero copy), and under coupling the
        state's ``nwfa``/``nifa`` at the Thompson number rows."""
        shape = (self.nlev, 1, self.ncells)
        planes = [(row.state_attr, self.offset + i) for i, row in enumerate(self.rows)]
        if self.coupling == "diagnose":
            planes += [(name, self.species_row.index_of(name)) for name in NUMBER_FIELDS]
        for attr, index in planes:
            view = scalars[index].reshape(shape)
            if view.data.ptr != scalars[index].data.ptr:
                raise ValueError("hex chemistry row is not a contiguous scalar plane")
            setattr(self.state, attr, view)

    def refresh(self, columns, *, physics_fields=None, microphysics=None):
        """WRF chem_prep on hex columns.

        ``columns`` holds ``[level, column]`` float32 arrays: ``pressure``, ``theta`` (dry), ``rho_dry``,
        ``z_interface``, ``qv``, ``qc``, ``qr``, ``u``, ``v`` (cell winds) and ``w`` (interfaces).
        Thermodynamics enter exactly as the column-batch physics seam hands them to the WRF driver:
        ``alt = 1/rho_dry`` and ``php = z_interface * g`` with zero base state.
        """
        import cupy as cp
        from woof.core.chem_prep import ChemPrep
        s, nz, nc = self.state, self.nlev, self.ncells
        mass, iface = (nz, nc), (nz + 1, nc)
        for name, shape in (("pressure", mass), ("theta", mass), ("rho_dry", mass), ("qv", mass),
                            ("qc", mass), ("qr", mass), ("u", mass), ("v", mass),
                            ("z_interface", iface), ("w", iface)):
            value = columns[name]
            if tuple(value.shape) != shape or value.dtype != np.float32:
                raise ValueError(f"chemistry column {name} must be float32 {shape}")
        s.p[...] = columns["pressure"].reshape(nz, 1, nc)
        s.thp[...] = columns["theta"].reshape(nz, 1, nc)
        cp.divide(np.float32(1.0), columns["rho_dry"].reshape(nz, 1, nc), out=s.alt)
        cp.multiply(columns["z_interface"].reshape(nz + 1, 1, nc), np.float32(G), out=s.php)
        s.w[...] = columns["w"].reshape(nz + 1, 1, nc)
        for name in ("qv", "qc", "qr"):
            getattr(s, name)[...] = columns[name].reshape(nz, 1, nc)
        if self.reads_qi and columns.get("qi") is not None:
            if tuple(columns["qi"].shape) != mass or columns["qi"].dtype != np.float32:
                raise ValueError(f"chemistry column qi must be float32 {mass}")
            if s.qi is None:
                s.qi = cp.empty((nz, 1, nc), dtype=cp.float32)
            s.qi[...] = columns["qi"].reshape(nz, 1, nc)
        self.winds[0][...] = columns["u"].reshape(nz, 1, nc)
        self.winds[1][...] = columns["v"].reshape(nz, 1, nc)
        s.physics.fields = {**({} if physics_fields is None else physics_fields), **self.geography}
        s.physics.microphysics = microphysics
        if self.prep is None:
            self.prep = ChemPrep(s)
        else:
            self.prep.refresh(s)
        self.prep._fields["u_phy"][...] = self.winds[0]
        self.prep._fields["v_phy"][...] = self.winds[1]
        return self.prep

    def context(self, ktau, dt):
        from woof.core.chem_context import ChemClock, ChemContext
        from woof.core.chem_state import process_attr
        s = self.state
        diag = {}
        for _key, module in self.processes:
            for alloc in getattr(module, "ALLOCATES", ()):
                diag[alloc.name] = getattr(s, process_attr(alloc))
        start = s.start_time
        gmt = start.hour + start.minute / 60.0 + start.second / 3600.0
        clock = ChemClock(gmt=gmt, julday=int(start.timetuple().tm_yday),
                          curr_secs=float(s.elapsed_seconds), ktau=int(ktau), dt=float(dt))
        return ChemContext(s, self.cfg, self.table, prep=self.prep, physics_fields=s.physics.fields,
                           diag=diag, ddvel=self.ddvel, clock=clock)

    # -- the step ---------------------------------------------------------------------------------
    def step(self, scalars, columns, *, dt, elapsed_seconds, physics_fields=None, microphysics=None,
             area_layer=None):
        """One chem step on the post-microphysics columns; ``commit``/``abort`` settle it."""
        import cupy as cp
        from woof.core.chem_state import ledger_attr
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("chemistry dt must be finite and positive")
        if float(dt) != float(self.cfg.dt):
            raise ValueError("chemistry dt differs from the column physics dt")
        s = self.state
        self.pending = {attr: getattr(s, attr).copy() for attr in self.serialized}
        self.bind_rows(scalars)
        # WRF curr_secs: the start of the step being closed.
        s.elapsed_seconds = float(elapsed_seconds) - float(dt)
        self.refresh(columns, physics_fields=physics_fields, microphysics=microphysics)
        ktau = self.steps + 1
        layer = _layer_mass(self.prep.get("dryrho"), self.prep.get("dz8w"), self.area)
        mass = _masses(s.chem.fields(s), self.rows, layer)
        current = getattr(s, ledger_attr("current"))
        getattr(s, ledger_attr("transport"))[...] += mass - current
        ctx = self.context(ktau, dt)
        self.ddvel[...] = 0
        if self.patch_sourced and not self.fire_patch_bound:
            raise ValueError(f"wrf_chem set {self.set_name!r}: {FIRE_PATCH_REFUSAL}")
        if not s.chem.initialized:
            for key, module in self.processes:
                if key in self.patch_sourced:
                    continue
                missing = [name for name in getattr(module, "REQUIRES", ()) if not ctx.has(name)]
                if missing:
                    raise RuntimeError(f"chem process {key} reads {missing}, which neither chem_prep nor "
                                       "the hex column physics publishes")
                module.init(ctx)
            s.chem.initialized = True
        index = {row.name: i for i, row in enumerate(self.rows)}
        for key, module in self.processes:
            if key in self.patch_sourced:
                continue
            acted = [row for row in module.rows(self.table) if row.name in index]
            module.step(ctx, dt, ktau)
            if acted:
                idx = cp.asarray([index[row.name] for row in acted])
                now = _masses(tuple(getattr(s, row.state_attr) for row in acted), acted, layer)
                getattr(s, ledger_attr(module.LEDGER))[idx] += now - mass[idx]
                mass[idx] = now
        current[...] = mass
        for _key, module in self.processes:
            refresh = getattr(module, "refresh_output", None)
            if refresh is not None:
                refresh(s)

    def commit(self):
        self.pending = None
        self.steps += 1

    def fire_patch_smoke(self, cells, expected_kg, injected_kg, injected_areal):
        """Book the fire patch's smoke of this step (woof.hex.fire_patch.HexFirePatch.emit_smoke), emitted into the
        emission.sfire row before the transport: per cell the fuel-derived source and the mass added (kg, float64)
        and the areal mass added (kg m-2) into the SFIRE_SMOKE_FUEL_SOURCE / _INJECTED / _EMITTED records, as the
        WRF route's chem_sfire_apply accumulates them, and the mass into the ``emitted`` ledger (and the ledger's
        current mass, so the step's transport bucket stays the transport)."""
        import cupy as cp
        from woof.core.chem_state import ledger_attr, process_attr
        from woof.core import chem_sfire
        s = self.state
        alloc = {item.name: item for item in chem_sfire.ALLOCATES}
        acted = chem_sfire.rows(self.table)
        if len(acted) != 1:
            raise ValueError("the fire patch's smoke feeds one emission.sfire row")
        index = [row.name for row in self.rows].index(acted[0].name)
        getattr(s, process_attr(alloc["sfire_source_expected"]))[0, 0, cells] += expected_kg
        getattr(s, process_attr(alloc["sfire_source_injected"]))[0, 0, cells] += injected_kg
        areal = getattr(s, process_attr(alloc["sfire_source_areal"]))
        areal[0, 0, cells] += (injected_areal * 1.0e9).astype(cp.float32)
        total = injected_kg.sum()
        getattr(s, ledger_attr("emitted"))[index] += total
        getattr(s, ledger_attr("current"))[index] += total

    def set_geography(self, latitude_deg, longitude_deg):
        import cupy as cp
        self.geography = {name: cp.asarray(np.asarray(value, dtype=np.float32).reshape(1, self.ncells))
                          for name, value in (("xlat", latitude_deg), ("xlong", longitude_deg))}

    # -- input chemistry ----------------------------------------------------------------------------
    def fill_initial(self, scalars, *, latitude, longitude, pressure, valid_time, cache_root=None,
                     backend=None):
        """``chem_in_opt = 1``: the rows' initial composition from their data-store sources, written into
        the hex scalar rows by the WRF path's own remap onto a ``(1, ncells)`` target grid.  ``pressure``
        is the start's total hydrostatic half-level pressure ``[level, cell]`` (WRF's ``p + pb``)."""
        import cupy as cp
        from woof.chem_source_init import fill_boundary_sources
        if not self.switches["chem_in_opt"]:
            raise RuntimeError("fill_initial runs only with chem_in_opt = 1")
        self.bind_rows(scalars)
        lat, lon = (np.asarray(a, dtype=np.float64).reshape(1, self.ncells) for a in (latitude, longitude))
        values = cp.asnumpy(pressure) if hasattr(pressure, "device") else np.asarray(pressure)
        receipts = fill_boundary_sources(
            self.state, self.cfg, valid_time=valid_time, latlon=(lat, lon),
            pressure=np.asarray(values, dtype=np.float32).reshape(self.nlev, 1, self.ncells),
            cache_root=cache_root, backend=backend, frame="initial")
        if not receipts:
            raise ValueError(f"wrf_chem chem_in_opt = 1: none of {list(self.sources)} fills a row of set "
                             f"{self.set_name!r}")
        _require_prescribed(self.table, receipts, self.sources)
        for row in (*self.rows, *self.table.prescribed):
            field = getattr(self.state, row.state_attr)
            if not bool(cp.all(cp.isfinite(field) & (field >= 0))):
                raise ValueError(f"initial {row.name} from {list(self.sources)} is not a finite non-negative "
                                 "mixing ratio")
        self.initial_receipts = receipts
        return receipts

    def fill_prescribed(self, *, latitude, longitude, pressure, valid_time, cache_root=None, backend=None):
        """The prescribed rows (GOCART's background oxidants) at the start, from their data-store sources
        only, when ``chem_in_opt = 0`` leaves the transported rows at zero.  The same remap as
        :meth:`fill_initial`, under a ``chem_sources`` that names just those sources, so no transported row
        is written."""
        from woof.chem_source_init import fill_boundary_sources
        names = tuple(dict.fromkeys(_prescribed_source(self.table, row).name for row in self.table.prescribed))
        if not names:
            return []
        lat, lon = (np.asarray(a, dtype=np.float64).reshape(1, self.ncells) for a in (latitude, longitude))
        values = pressure.get() if hasattr(pressure, "get") else np.asarray(pressure)
        receipts = fill_boundary_sources(
            self.state, replace(self.cfg, chem_sources=",".join(names)), valid_time=valid_time,
            latlon=(lat, lon), pressure=np.asarray(values, dtype=np.float32).reshape(self.nlev, 1, self.ncells),
            cache_root=cache_root, backend=backend, frame="initial")
        _require_prescribed(self.table, receipts, names)
        for row in self.table.prescribed:
            field = getattr(self.state, row.state_attr)
            xp = __import__("cupy") if type(field).__module__.split(".")[0] == "cupy" else np
            if not bool(xp.all(xp.isfinite(field) & (field >= 0))):
                raise ValueError(f"prescribed {row.name} from {list(names)} is not a finite non-negative "
                                 "mixing ratio")
        self.initial_receipts = receipts
        return receipts

    def cold_start(self, scalars, columns):
        """Each process's ``cold_start(ctx)`` once at a fresh run's start (woof.core.chem_driver._cold_start:
        real.exe's input_chem_profile and chemics_init's aerosol initialisation, e.g. the RADM2 background gas
        profile under chem_in_opt = 0 and the SORGAM initial aerosol), on the start's columns.  A row a
        data-store source filled keeps that fill (the hooks skip enabled sources' rows)."""
        hooks = [(key, module) for key, module in self.processes if getattr(module, "cold_start", None) is not None]
        if not hooks or self.steps:
            return
        self.bind_rows(scalars)
        self.state.elapsed_seconds = 0.0
        self.refresh(columns)
        ctx = self.context(1, float(self.cfg.dt))
        for _key, module in hooks:
            module.cold_start(ctx)

    def abort(self):
        if self.pending is not None:
            for attr, value in self.pending.items():
                getattr(self.state, attr)[...] = value
        self.pending = None

    # -- products, receipts, restart --------------------------------------------------------------
    def products(self, scalars, columns):
        """2-D product planes ``(ncells,)`` by name (row column mass and surface concentration, and every
        2-D process output WRF writes)."""
        import cupy as cp
        from woof.core.chem_driver import _kg_per_unit
        from woof.core.chem_state import process_attr
        self.bind_rows(scalars)
        prep = self.refresh(columns)
        dryrho, dz8w = prep.get("dryrho"), prep.get("dz8w")
        layer = dryrho.astype(cp.float64) * dz8w.astype(cp.float64)
        out = {}
        for row in self.rows:
            q = getattr(self.state, row.state_attr).astype(cp.float64) * _kg_per_unit(row)
            out[row.name + "_column_mass"] = cp.sum(q * layer, axis=0)[0].astype(cp.float32)
            out[row.name + "_surface_concentration"] = (q[0, 0] * dryrho[0, 0] * 1.0e9).astype(cp.float32)
        for _key, module in self.processes:
            nrows = len(module.rows(self.table))
            for alloc in getattr(module, "ALLOCATES", ()):
                names = _output_names(alloc, nrows)
                if not names:
                    continue
                array = getattr(self.state, process_attr(alloc))
                planes = (array,) if alloc.shape == "2d" else tuple(array[i] for i in range(nrows))
                for name, plane in zip(names, planes):
                    out[name] = cp.ascontiguousarray(plane.reshape(self.ncells), dtype=cp.float32)
        return out

    def ledger(self):
        import cupy as cp
        from woof.core.chem_context import LEDGER_BUCKETS
        from woof.core.chem_state import ledger_attr
        host = {name: cp.asnumpy(getattr(self.state, ledger_attr(name)))
                for name in ("initial", "current", *LEDGER_BUCKETS)}
        rows = {}
        worst = 0.0
        for i, row in enumerate(self.rows):
            entry = {f"{name}_kg": float(host[name][i]) for name in LEDGER_BUCKETS}
            entry["initial_kg"] = float(host["initial"][i])
            entry["current_kg"] = float(host["current"][i])
            entry["closure_kg"] = (entry["initial_kg"] + sum(float(host[n][i]) for n in LEDGER_BUCKETS)
                                   - entry["current_kg"])
            scale = max(abs(entry["initial_kg"]), abs(entry["current_kg"]))
            if scale > 0:
                worst = max(worst, abs(entry["closure_kg"]) / scale)
            rows[row.name] = entry
        return {"rows": rows, "max_relative_closure": worst}

    def receipt(self):
        return {"schema": "gpuwm-hex.chemistry/v1", "mode": MODE, "config": str(self.path),
                "config_sha256": self.digest, "chem_set": self.set_name, "knobs": self.values,
                "rows": [{"name": r.name, "units": r.units} for r in self.rows],
                "products": list(product_names(self.table)[0]),
                "processes": [key for key, _ in self.processes],
                "transport": "hex monotonic scalar FCT (mesh-native)",
                "column_processes": "WRF-Chem process modules on ny=1 columns (woof.core.chem_*)",
                "committed_steps": self.steps, "provider": self.provider_receipt,
                "input_chemistry": self.switches, "chem_sources": list(self.sources),
                "aerosol_mp_coupling": self.coupling,
                "initial_composition": self.initial_receipts,
                "lateral_boundaries": (None if self.boundary_reader is None
                                       else self.boundary_reader.receipt()),
                **self._epp_receipt()}

    def _epp_receipt(self):
        """spacewx_epp_opt: the held hour once the first chemistry step has read it (it is rebuilt then on a
        resume, woof.core.chem_radm2_emiss._solar_protons); before that, the keys it will be read from."""
        if not int(getattr(self.cfg, "spacewx_epp_opt", 0) or 0):
            return {}
        source = getattr(self.state.chem, "epp_source", None)
        if source is None:
            return {"spacewx_epp": {"spacewx_epp_source": self.cfg.spacewx_epp_source,
                                    "spacewx_epp_held": "at the first chemistry step"}}
        return {"spacewx_epp": source.receipt()}

    def restart_payload(self):
        import cupy as cp
        return {"mode": MODE, "config_sha256": self.digest, "steps": self.steps,
                "provider": self.provider_receipt,
                "arrays": {attr: cp.asnumpy(getattr(self.state, attr))
                           for attr in (*self.serialized, *self.prescribed_attrs)}}

    def restore_payload(self, payload):
        import cupy as cp
        if payload is None or payload.get("mode") != MODE or payload.get("config_sha256") != self.digest:
            raise ValueError("chemistry restart config identity differs")
        steps = payload["steps"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("invalid chemistry restart step count")
        arrays = payload["arrays"]
        restored = (*self.serialized, *self.prescribed_attrs)
        if set(arrays) != set(restored):
            raise ValueError("chemistry restart arrays differ from this configuration's")
        staged = {}
        for attr in restored:
            target = getattr(self.state, attr)
            value = cp.asarray(arrays[attr])
            if value.shape != target.shape or value.dtype != target.dtype:
                raise ValueError(f"invalid chemistry restart {attr}")
            staged[attr] = value
        for attr, value in staged.items():
            getattr(self.state, attr)[...] = value
        self.steps = steps
        self.restart_provider_receipt = payload.get("provider")
        # A restored run re-runs each process's init (statics, caches) before its first step.
        self.state.chem.initialized = False


def sample_dust_statics(geog_root, lat_deg, lon_deg, landmask):
    """EROD (3 classes), CLAYFRAC and SANDFRAC at the cell centres.

    Each variable takes its static source row's geogrid interpolation sequence (GEOGRID.TBL.ARW_CHEM, as
    the chem table records it), evaluated at the centre's fractional source index: ``four_pt`` (bilinear,
    all four points valid), ``average_4pt`` (mean of the valid points of those four), ``average_16pt``
    (mean of the valid points of the surrounding 4 x 4) and ``search`` (the nearest valid point), the first
    that finds data winning; a centre none of them reaches takes the row's ``fill_missing``.  Water cells
    take the fill, the mask being the run's own land mask (geogrid masks with the run's land use).  This
    is a point sampler written for the mesh, not a transcription of geogrid.
    """
    from woof.static.geog import GeogDataset
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    land = np.asarray(landmask) > 0.5
    out = {}
    for variable, (dataset, selector) in _static_rows().items():
        options = tuple(selector["interp_options"])
        unknown = sorted(set(options) - set(_INTERPOLATORS))
        if unknown:
            raise ValueError(f"{variable}: the hex point sampler has no {unknown} interpolation")
        out[variable] = _sample(GeogDataset(Path(geog_root) / dataset), lat, lon,
                                float(selector["fill_missing"]), land, options)
    out["EROD"] = out["EROD"].reshape(-1, lat.size)
    return out


def _static_rows():
    """variable -> (WPS GEOG dataset, selector) for the dust statics, from the chem table's static rows."""
    from woof.chem_table import catalog
    from woof.core.chem_statics import STATIC_VARIABLES
    rows = {}
    for source in catalog().sources.values():
        if source.kind != "static" or source.format != "wps_geog":
            continue
        for variable, spec in source.variables.items():
            if variable in STATIC_VARIABLES:
                rows[variable] = (source.grid["dataset"], spec["selector"])
    missing = [v for v in STATIC_VARIABLES if v not in rows]
    if missing:
        raise ValueError(f"no static chem source provides {missing}")
    return rows


def statics_receipt(geog_root):
    """What the dust statics were sampled from: each variable's dataset, interpolation sequence and the
    SHA-256 of the dataset's index and every file beside it, so a restart detects changed sources."""
    import hashlib
    from .file_digest import sha256_file
    out = {}
    for variable, (dataset, selector) in sorted(_static_rows().items()):
        directory = Path(geog_root) / dataset
        digest = hashlib.sha256()
        for path in sorted(p for p in directory.iterdir() if p.is_file()):
            digest.update(f"{path.name}\0{sha256_file(path)}\n".encode())
        out[variable] = {"dataset": dataset, "interp_options": list(selector["interp_options"]),
                         "files_sha256": digest.hexdigest()}
    return out


def _four_pt(values, fx, fy, i, j):
    p = [values[j + b, i + a] for b in (0, 1) for a in (0, 1)]
    ok = np.isfinite(p[0]) & np.isfinite(p[1]) & np.isfinite(p[2]) & np.isfinite(p[3])
    lower = p[0] * (1 - fx) + p[1] * fx
    upper = p[2] * (1 - fx) + p[3] * fx
    return np.where(ok, lower * (1 - fy) + upper * fy, np.nan)


def _mean(values, i, j, offsets):
    total = np.zeros(i.shape)
    count = np.zeros(i.shape)
    for a in offsets:
        for b in offsets:
            v = values[j + b, i + a]
            ok = np.isfinite(v)
            total += np.where(ok, v, 0.0)
            count += ok
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _search(values, fx, fy, i, j):
    good = np.argwhere(np.isfinite(values))
    if not good.size:
        return np.full(i.shape, np.nan)
    out = np.empty(i.shape)
    for n in range(i.size):
        d = (good[:, 1] - (i[n] + fx[n])) ** 2 + (good[:, 0] - (j[n] + fy[n])) ** 2
        jj, ii = good[int(np.argmin(d))]
        out[n] = values[jj, ii]
    return out


_INTERPOLATORS = {
    "four_pt": _four_pt,
    "average_4pt": lambda values, fx, fy, i, j: _mean(values, i, j, (0, 1)),
    "average_16pt": lambda values, fx, fy, i, j: _mean(values, i, j, (-1, 0, 1, 2)),
    "search": _search,
}
#: source points around the window kept for the 16-point average and the nearest-point search
_MARGIN = 8


def _sample(data, lat, lon, fill, land, options):
    x, y = data.latlon_to_xy(lat, lon)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    wx0, wx1 = int(x0.min()) - _MARGIN, int(x0.max()) + 1 + _MARGIN
    wy0, wy1 = int(y0.min()) - _MARGIN, int(y0.max()) + 1 + _MARGIN
    # A dataset that does not wrap is read inside its extent; the margin beyond it is missing.
    rx0, rx1 = (wx0, wx1) if data.wraps_x else (max(wx0, 1), min(wx1, data.nx_global))
    window = data.read_window(rx0, rx1, wy0, wy1)
    i, j = x0 - wx0, y0 - wy0
    fx, fy = x - x0, y - y0
    planes = []
    for k in range(data.index.nz):
        values = np.full((wy1 - wy0 + 1, wx1 - wx0 + 1), np.nan)
        # float64, the missing value masked as NaN
        covered = window.values(k)
        if window.coverage is not None:
            # Rows beyond the dataset and absent tiles are padding, not data (with no declared
            # missing value read_window pads them with zeros).
            covered = np.where(window.coverage, covered, np.nan)
        values[:, rx0 - wx0:rx1 - wx0 + 1] = covered
        result = np.full(lat.size, np.nan)
        for option in options:
            todo = land & ~np.isfinite(result)  # water takes the fill whatever the source says
            if not todo.any():
                break
            result[todo] = _INTERPOLATORS[option](values, fx[todo], fy[todo], i[todo], j[todo])
        planes.append(np.where(land & np.isfinite(result), result, fill))
    return planes[0] if data.index.nz == 1 else np.stack(planes)


def attach_statics(runtime, *, lat_deg, lon_deg, landmask=None, fields=None, geog_root=None, isltyp=None):
    """Write the dust statics the dust process reads at init; returns the source receipt.

    Under dust_opt = 4 (University of Cologne) the scheme also reads top-soil texture fractions.  An MPAS
    mesh carries only each cell's dominant soil category (isltyp), so the cell's fractions are all of it in
    that category: SOILCTOP is the one-hot of ``isltyp``."""
    from woof.core.chem_statics import DUST_KEY, attach_dust_static_fields
    s = runtime.state
    if not runtime.table.rows_for(DUST_KEY):
        return None
    receipt = {"dust_statics": "supplied fields"}
    uoc = int(getattr(runtime.cfg, "dust_opt", 0)) == 4
    if fields is None:
        if geog_root is None:
            from woof.geog_assets import default_geog_root
            geog_root = default_geog_root()
        if landmask is None:
            raise ValueError("dust statics sampling needs the run's land mask")
        fields = sample_dust_statics(geog_root, lat_deg, lon_deg, landmask)
        receipt = {"dust_statics": "sampled at the cell centres", "geog_root": str(geog_root),
                   "sources": statics_receipt(geog_root)}
    if uoc and "SOILCTOP" not in fields:
        if isltyp is None:
            raise ValueError("dust_opt = 4 needs the mesh's soil categories (isltyp) for its soil texture")
        soil = np.asarray(isltyp).reshape(-1).astype(np.int64)
        if soil.size != runtime.ncells:
            raise ValueError(f"isltyp carries {soil.size} cells for {runtime.ncells} chemistry columns")
        top = np.zeros((16, soil.size), dtype=np.float32)
        inside = (soil >= 1) & (soil <= 16)
        top[soil[inside] - 1, np.flatnonzero(inside)] = 1.0
        fields = dict(fields, SOILCTOP=top)
        receipt["soil_top_cat"] = "one-hot of the mesh's dominant soil category (isltyp)"
    shaped = {name: np.asarray(value).reshape(*np.shape(value)[:-1], 1, runtime.ncells)
              for name, value in fields.items()}
    attach_dust_static_fields(s, shaped)
    return receipt


def attach_solar_geometry(runtime, *, lat_deg, lon_deg):
    """The cell centres into chem.sulfur's szangle latitude and longitude (WRF hands gocart_chem_driver
    XLAT/XLONG); nothing without a sulfur row."""
    from woof.core.chem_statics import attach_solar_geometry as attach
    shape = (1, runtime.ncells)
    grid = SimpleNamespace(latlon_mass=lambda: (np.asarray(lat_deg, np.float64).reshape(shape),
                                                np.asarray(lon_deg, np.float64).reshape(shape)))
    attach(runtime.state, grid)


def profile_hooks(table):
    """The processes of ``table`` that define WRF's own ``have_bcs_chem = .false.`` inflow profile
    (``boundary_inflow(table, z, alt, convfac)``: chem.radm2's bdy_chem_value, aerosol.sorgam's
    bdy_chem_value_sorgam), in step order."""
    from woof.core.chem_context import chem_processes
    return [module for _key, module in chem_processes(table)
            if getattr(module, "boundary_inflow", None) is not None]


def profile_boundary(raw):
    """True when a regional run drives the rows at the rings with WRF's default boundary profile:
    ``have_bcs_chem = 0`` and a set whose processes define that profile (RADM2, RADM2SORG).

    DIFFERENCE FROM WRF.  WRF's flow_dep_bdy_chem (chem/module_input_chem_data.F) puts the profile only in
    INFLOW cells of the specified zone and copies the inner neighbour into OUTFLOW cells, with no relaxation
    zone.  Hex drives chemistry rows with MPAS's scalar driving pool (atm_bdy_set_scalars on the specified
    zone, atm_bdy_adjust_scalars on the relaxation zone) whatever the flow's sign, so here the profile is
    imposed on outflow cells too, and the relaxation zone is nudged toward it (user decision, 2026-11-12)."""
    block = raw["wrf_chem"]
    if switches(block)["have_bcs_chem"]:
        return False
    return bool(profile_hooks(load_table(raw)[1]))


def lbc_scalar_names(raw):
    """The boundary-pool names the rows add (``lbc_<row>``), in row order; empty unless ``have_bcs_chem`` or
    :func:`profile_boundary`."""
    if not switches(raw["wrf_chem"])["have_bcs_chem"] and not profile_boundary(raw):
        return ()
    numbers = NUMBER_FIELDS if mp_coupling(raw["wrf_chem"]) == "diagnose" else ()
    return tuple("lbc_" + name for name in (*numbers, *(row.name for row in load_table(raw)[1].transported)))


#: MPAS-A v8.4.2 mpas_constants.F: rgas, rv, cp = 7 rgas / 2, cv = cp - rgas, p0
_RGAS, _RV, _P0 = 287.0, 461.6, 1.0e5
_CP = 7.0 * _RGAS / 2.0
_CV = _CP - _RGAS


def lbc_pressure(fields):
    """``[level, cell]`` float64 pressure of one boundary time from its own state, MPAS's equation of state
    (``p = p0 (rgas rho_d theta (1 + rv/rgas qv) / p0)^(cp/cv)``, mpas_atm_core diagnostics) on the file's
    dry density, potential temperature and vapour.  It places the source columns in the vertical only."""
    rho = np.asarray(fields["lbc_rho"], dtype=np.float64).T
    theta = np.asarray(fields["lbc_theta"], dtype=np.float64).T
    qv = np.asarray(fields["lbc_qv"], dtype=np.float64).T
    return _P0 * (_RGAS * rho * theta * (1.0 + _RV / _RGAS * qv) / _P0) ** (_CP / _CV)


#: start_em's and flow_dep_bdy_chem's gas constant for convfac (module_data_sorgam rgasuniv, J mol-1 K-1),
#: as woof.core.chem_transport uses it.
_RGASUNIV = 8.314510


def profile_rows(table, rows, *, z, rho, pressure, theta):
    """``{row name: [level, cell] float32}``: WRF's ``have_bcs_chem = .false.`` boundary value for every row,
    from each process's ``boundary_inflow`` hook (bdy_chem_value, bdy_chem_value_sorgam) at the mass-level
    heights ``z`` (m), with ``alt = 1/rho`` (dry density) and ``convfac = p / (rgasuniv T)`` (mol m-3, with
    ``T = theta (p/p0)^(rgas/cp)``) from the boundary state, as flow_dep_bdy_chem forms them.  A row no hook
    names takes its ``default_inflow`` (WRF's i_bdy_method 0 value).  Arrays are ``[level, cell]``."""
    z = np.asarray(z, np.float32)
    rho = np.asarray(rho, np.float64)
    p = np.asarray(pressure, np.float64)
    t = np.asarray(theta, np.float64) * (p / _P0) ** (_RGAS / _CP)
    alt = (1.0 / rho).astype(np.float32)
    convfac = (p / _RGASUNIV / t).astype(np.float32)
    values = {}
    for module in profile_hooks(table):
        for name, value in module.boundary_inflow(table, z, alt, convfac).items():
            values.setdefault(name, np.asarray(value, np.float32))
    return {row.name: values[row.name] if row.name in values
            else np.full(z.shape, row.default_inflow, np.float32) for row in rows}


class BoundaryReader:
    """A regional mesh's boundary-pool reader that adds each row's ``lbc_<row>``.

    It wraps the pool's own reader (woof.hex.lbc.LbcPool.reader), so the met fields are the file's words.
    With ``have_bcs_chem = 1`` each row's field is the WRF path's remap
    (:func:`woof.chem_source_init.fill_boundary_sources`, the ``boundary`` frame role) at the file's valid
    time onto the mesh cells, its vertical target the file's own pressure (:func:`lbc_pressure`).  Under
    :func:`profile_boundary` (``have_bcs_chem = 0``, RADM2/RADM2SORG) it is WRF's default boundary profile
    (:func:`profile_rows`) on the mesh's mass-level heights ``heights`` (``zgrid``, [level + 1, cell]) and the
    file's own state.  The pool then drives the rows with every other driven scalar.
    """

    def __init__(self, runtime, *, latitude, longitude, base=None, cache_root=None, backend=None,
                 heights=None):
        self.runtime = runtime
        self.latitude = np.asarray(latitude, dtype=np.float64)
        self.longitude = np.asarray(longitude, dtype=np.float64)
        self.base = base
        self.cache_root = cache_root
        self.backend = backend
        self.names = lbc_scalar_names(runtime.raw)
        self.profile = profile_boundary(runtime.raw)
        self.heights = None
        if self.profile:
            if heights is None:
                raise ValueError("wrf_chem's default boundary profile (have_bcs_chem = 0) needs the mesh's "
                                 "zgrid heights")
            zgrid = np.asarray(heights, np.float32)
            # Mass levels halfway between w levels, in float32 (WRF's grid%z is likewise a level midpoint).
            self.heights = np.float32(0.5) * (zgrid[:-1] + zgrid[1:])
        self.frames = {}

    def _base(self, path, extra_scalars):
        from .lbc import read_lbc_file_shared
        extra = tuple(name for name in extra_scalars if name not in self.names)
        if self.base is None:
            return read_lbc_file_shared(path, extra_scalars=extra)
        return self.base(path, extra_scalars=extra)

    def __call__(self, path, *, extra_scalars=()):
        from types import SimpleNamespace as NS
        from woof.chem_source_init import fill_boundary_sources
        from .lbc import LbcFile
        admitted = self._base(path, extra_scalars)
        ncells = admitted.n_cells
        if self.latitude.size < ncells:
            raise ValueError(f"boundary file {path} carries {ncells} cells and the mesh {self.latitude.size}")
        rt = self.runtime
        pressure = lbc_pressure(admitted.fields)
        nz = pressure.shape[0]
        if self.profile:
            return self._profile(admitted, pressure, nz, ncells)
        state = NS(chem=NS(table=rt.table))
        for row in rt.rows:
            setattr(state, row.state_attr, np.zeros((nz, 1, ncells), np.float32))
        # Under coupling the boundary numbers are diagnosed from the boundary composition
        # (woof.core.chem_mp_coupling.initialize_from_sources), as every chem step overwrites them inside.
        numbers = rt.coupling == "diagnose"
        state.nwfa = state.nifa = None
        if numbers:
            # A number no row feeds is left to the scheme by the operator (launch_niwfa), so the stream's
            # own field drives it; with none in the stream the ring would be driven to zero.
            from woof.core.chem_mp_coupling import TARGETS, pack_terms, rows as coupled_rows
            fed = {TARGETS[term.target] for term in pack_terms(coupled_rows(rt.table))}
            for name in NUMBER_FIELDS:
                stream = admitted.fields.get("lbc_" + name)
                if stream is None and name not in fed:
                    raise ValueError(f"no chemistry row feeds {name} and boundary file {path} carries no "
                                     f"lbc_{name}, so the rings would drive it to zero")
                setattr(state, name, np.zeros((nz, 1, ncells), np.float32) if stream is None else
                        np.ascontiguousarray(np.asarray(stream, np.float32).T).reshape(nz, 1, ncells))
        receipts = fill_boundary_sources(
            state, rt.cfg, valid_time=admitted.valid_time,
            latlon=(self.latitude[:ncells].reshape(1, ncells), self.longitude[:ncells].reshape(1, ncells)),
            pressure=pressure.astype(np.float32).reshape(nz, 1, ncells), cache_root=self.cache_root,
            backend=self.backend, frame="boundary")
        filled = {name for receipt in receipts for name in receipt.get("rows", ())}
        fields = dict(admitted.fields)
        planes = [(row.state_attr, row.name) for row in rt.rows]
        if numbers:
            planes = [(name, name) for name in NUMBER_FIELDS] + planes
        for name, (attr, label) in zip(self.names, planes):
            field = getattr(state, attr).reshape(nz, ncells)
            if not np.all(np.isfinite(field) & (field >= 0)):
                raise ValueError(f"boundary {label} at {admitted.valid_time} is not a finite non-negative "
                                 "mixing ratio")
            fields[name] = np.ascontiguousarray(field.T, dtype=np.float32)
        self.frames[str(admitted.valid_time)] = {
            "file": str(path), "sources": [r.get("source") for r in receipts],
            "files": [r.get("files") for r in receipts], "rows_filled": sorted(filled)}
        return LbcFile(admitted.path, admitted.valid_time, fields)

    def _profile(self, admitted, pressure, nz, ncells):
        from .lbc import LbcFile
        if self.heights.shape[0] != nz or self.heights.shape[1] < ncells:
            raise ValueError(f"the mesh's heights are {self.heights.shape} and boundary file {admitted.path} "
                             f"carries {nz} levels on {ncells} cells")
        rt = self.runtime
        values = profile_rows(rt.table, rt.rows, z=self.heights[:, :ncells],
                              rho=np.asarray(admitted.fields["lbc_rho"], np.float64).T, pressure=pressure,
                              theta=np.asarray(admitted.fields["lbc_theta"], np.float64).T)
        fields = dict(admitted.fields)
        for name, row in zip(self.names, rt.rows):
            field = values[row.name]
            if not np.all(np.isfinite(field) & (field >= 0)):
                raise ValueError(f"boundary profile {row.name} at {admitted.valid_time} is not a finite "
                                 "non-negative mixing ratio")
            fields[name] = np.ascontiguousarray(field.T, dtype=np.float32)
        self.frames[str(admitted.valid_time)] = {"file": str(admitted.path), "sources": ["wrf-default-profile"]}
        return LbcFile(admitted.path, admitted.valid_time, fields)

    def receipt(self):
        out = {"law": "MPAS scalar driving pool (atm_bdy_set_scalars, atm_bdy_adjust_scalars)",
               "vertical_target": "each boundary file's equation-of-state pressure",
               "rows": list(self.names), "frames": dict(self.frames)}
        if self.profile:
            out["vertical_target"] = "the mesh's mass-level heights (zgrid midpoints)"
            out["values"] = ("WRF's have_bcs_chem = .false. profile (bdy_chem_value, bdy_chem_value_sorgam), "
                             "imposed on the whole specified zone and nudged over the relaxation zone, "
                             "outflow cells included; WRF copies the inner neighbour at outflow cells")
        return out


def install_boundary_reader(runtime, driver, *, latitude, longitude, cache_root=None, backend=None,
                            heights=None):
    """Hand the regional driving pool the rows' boundary fields (``have_bcs_chem = 1``, or WRF's default
    profile under :func:`profile_boundary`)."""
    from .lbc import LbcPool
    from .partition_regional_v841 import PartitionLbcPoolV841
    regional = getattr(driver, "regional_v841", None)
    pool = None if regional is None else getattr(regional.driving, "_pool", None)
    if isinstance(pool, PartitionLbcPoolV841) and isinstance(pool.pool, LbcPool):
        # A partitioned rank: its pool reads the rank's own rows (cell_l2g order) through the shared reader,
        # and the rank's local mesh holds its cell centres in that same order (partition_local_mesh_v841),
        # so the rows remap onto the rank's cells exactly as the single-card pool's do onto the mesh's.
        cells = int(np.asarray(pool.layout.cell_l2g).size)
        if np.asarray(latitude).size < cells:
            raise ValueError(f"the partition rank reads {cells} boundary cells and its mesh carries "
                             f"{np.asarray(latitude).size} cell centres")
        pool = pool.pool
    if not isinstance(pool, LbcPool):
        raise ValueError("wrf_chem have_bcs_chem needs the regional driving pool's reader (a single-card pool, or "
                         "a partitioned pool over one); this pool cuts its rows after another reader")
    missing = [name for name in lbc_scalar_names(runtime.raw) if name not in pool.scalar_names]
    if missing:
        raise ValueError(f"the regional driving pool does not carry {missing}: the run's boundary scalars were "
                         "selected without the chemistry rows (woof.hex.chem_transport.lbc_scalar_names)")
    reader = BoundaryReader(runtime, latitude=latitude, longitude=longitude, base=pool.reader,
                            cache_root=cache_root, backend=backend, heights=heights)
    pool.reader = reader
    runtime.boundary_reader = reader
    return reader


def columns_from_prep(prepared, *, pressure="pres_p"):
    """The ``refresh`` column dict from a hex MPAS-to-physics preparation.  ``pressure`` names the carrier
    the physics phase reads: the EOS pressure after the RK step (phase two), the hydrostatic pressure at
    its start (phase one)."""
    return {"pressure": getattr(prepared, pressure), "theta": prepared.th_p, "rho_dry": prepared.rho_dry,
            "z_interface": prepared.z_p, "qv": prepared.qv_p, "qc": prepared.qc_p, "qr": prepared.qr_p,
            "u": prepared.u_p, "v": prepared.v_p, "w": prepared.w_p, "qi": getattr(prepared, "qi_p", None)}


def build_column_backend(row, config, *, constructor, prep_geometry, kernel_cache, gwdo_static=None,
                         gwdo_kernel_cache=None, checkout=None, cell_area_m2=None, rollback_snapshot=True):
    from . import chem_backend
    path, raw, digest, species_row = config

    def runtime(seam):
        made = HexWrfChemistry(
            path, raw, digest, cfg=seam._cfg, area=cell_area_m2, nlev=constructor.n_levels,
            ncells=constructor.n_columns, offset=len(species_row.species) - len(declare(raw)),
            start_time=seam._start_time, fnm=seam._state.fnm, fnp=seam._state.fnp, terrain=seam._state.ht)
        made.species_row = species_row
        return made

    return chem_backend.build(runtime, constructor=constructor, prep_geometry=prep_geometry,
                              kernel_cache=kernel_cache, gwdo_static=gwdo_static,
                              gwdo_kernel_cache=gwdo_kernel_cache, checkout=checkout,
                              rollback_snapshot=rollback_snapshot, species_row=species_row)


def attach(backend, host, driver):
    """Bind the committed atmosphere, the dust statics and the zero initial rows."""
    import cupy as cp
    runtime = backend.chemistry
    runtime.driver = driver
    regional = host.get("regional") is not None
    profile = regional and profile_boundary(runtime.raw)
    if profile and runtime.coupling == "diagnose":
        raise ValueError("wrf_chem's default boundary profile (have_bcs_chem = 0) defines no aerosol-aware "
                         "Thompson numbers for the rings; set have_bcs_chem = 1 or aerosol_mp_coupling = none")
    if regional and not runtime.switches["have_bcs_chem"] and not profile:
        raise ValueError("wrf_chem on a regional mesh needs chemistry lateral boundaries over the specified "
                         "and relaxation zones: set have_bcs_chem = 1 with a set whose rows declare a "
                         "data-store boundary source, or select a set with WRF's default boundary profile "
                         "(radm2, radm2sorg)")
    if not regional and runtime.switches["have_bcs_chem"]:
        raise ValueError("wrf_chem have_bcs_chem = 1 on a global mesh: a global mesh has no lateral boundary")
    arrays = host["prepared"].mesh.arrays
    lat = np.degrees(np.asarray(arrays["latCell"], dtype=np.float64))[:runtime.ncells]
    lon = np.degrees(np.asarray(arrays["lonCell"], dtype=np.float64))[:runtime.ncells]
    if regional and lat.size == runtime.ncells - 1:
        # The regional physics runs one garbage column past the mesh cells, a copy of the donor column.
        from .cuda_regional_forecast_v841 import pad_regional_physics_column
        donor = getattr(host["prepared"].mesh, "attrs", {}).get("regional_garbage_donor_cell")
        lat, lon = (pad_regional_physics_column(a, donor_cell=donor) for a in (lat, lon))
    if lat.size != runtime.ncells:
        raise ValueError(f"the mesh carries {lat.size} cell centres for {runtime.ncells} chemistry columns")
    landmask = cp.asnumpy(backend._seam._driver.fields["xland"]).reshape(-1) < 1.5
    soil = backend._seam._driver.fields.get("isltyp")
    soil = None if soil is None else cp.asnumpy(soil).reshape(-1)
    runtime.set_geography(lat, lon)
    block = runtime.raw["wrf_chem"]
    runtime.provider_receipt = attach_statics(runtime, lat_deg=lat, lon_deg=lon, landmask=landmask,
                                              geog_root=block.get("geog_root"), isltyp=soil)
    attach_solar_geometry(runtime, lat_deg=lat, lon_deg=lon)
    if (runtime.restart_provider_receipt is not None
            and runtime.restart_provider_receipt != runtime.provider_receipt):
        raise ValueError("chemistry restart source-file identity differs")
    if regional:
        # The boundary files carry every cell of the regional mesh.
        extra = {}
        if profile:
            extra["heights"] = np.asarray(host["prepared"].vertical.zgrid, np.float32)
        install_boundary_reader(runtime, driver, latitude=np.degrees(np.asarray(arrays["latCell"], np.float64)),
                                longitude=np.degrees(np.asarray(arrays["lonCell"], np.float64)), **extra)
    if runtime.steps == 0:
        rows = driver.atmosphere.state.scalars[runtime.offset:runtime.offset + len(runtime.rows)]
        if bool(cp.any(rows != 0)):
            raise ValueError("wrf_chem starts from zero composition or from its sources; the rows carry "
                             "mass before the first step")
        prepared = None
        if runtime.switches["chem_in_opt"] or runtime.table.prescribed:
            from datetime import datetime, timezone
            prepared = backend._prepare(driver.atmosphere, runtime.species_row.names(), post_rk=False)
            start = datetime.strptime(host["start_time_text"], "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc)
            if runtime.switches["chem_in_opt"]:
                runtime.fill_initial(driver.atmosphere.state.scalars, latitude=lat, longitude=lon,
                                     pressure=prepared.pres_hyd_p, valid_time=start)
            else:
                runtime.fill_prescribed(latitude=lat, longitude=lon, pressure=prepared.pres_hyd_p,
                                        valid_time=start)
        hooks = getattr(runtime, "processes", ())
        if any(getattr(module, "cold_start", None) is not None for _key, module in hooks):
            if prepared is None:
                prepared = backend._prepare(driver.atmosphere, runtime.species_row.names(), post_rk=False)
            runtime.cold_start(driver.atmosphere.state.scalars, columns_from_prep(prepared))
