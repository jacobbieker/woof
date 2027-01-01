"""WRF-Chem ``&chem`` at the namelist door: what WOOF's chemistry carries.

Owner ruling (2026-10-12): a WRF-Chem
namelist maps onto what WOOF has -- fire smoke, GOCART dust, sea salt and
simple sulfur, deposition -- and is refused by name for the rest.  It never
imports and runs with no chemistry.  Until then every ``chem_opt != 0``
imported as a declared divergence ("WOOF runs no WRF-Chem") and the forecast
ran with none.

How a namelist maps, all of it table data:

* ``chem_opt`` selects a WOOF species set through the set files' own
  ``wrf_chem_opt`` (woof/data/chem/sets/*.json): 300 -> ``gocart_simple``,
  401 -> ``dust``.  The operational WRF 3.9 fork's smoke package
  (``chem_opt = 18`` beside the fork's own keys, NOAA-EMC/HRRR v4.1.21
  ``parm/conus/hrrr_wrf.nl``) maps onto ``smoke``, WOOF's HRRR-Smoke
  descendant, by :data:`FORK_CHEM_OPT_SETS`.  Every other package is refused
  with the menu of what is carried.
* every ``&chem`` key WOOF's RunConfig carries (:data:`CARRIED_KEYS`) is
  translated into ``[shared]`` as written, and
  :func:`woof.config.validate_chem_config` -- the chem law every config
  door loads through -- refuses a value it cannot honour, naming the
  breakage (aerosol-radiation feedback is not wired, aqueous scavenging
  needs a mechanism, ...);
* a key WOOF does not carry is consumed when it provably changes nothing:
  at its WRF Registry default (the same run as omitting it), a process
  switch that is off, a control read only by a process the namelist turned
  off, or an output/file-naming control; otherwise it is refused by name;
* a key WRF v4.7.1's Registry does not declare is the fork's
  (:data:`FORK_KEYS`) or unknown, and is refused unless classified.

The Registry vocabulary is ``woof/data/wrf_namelist/registry_chem_v4.7.1
.json`` (tools/wrf_namelist_registry.py --chem, WRF v4.7.1 Registry.EM_CHEM).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from woof.namelist_contract import _registry_value

REGISTRY_TABLE = (Path(__file__).resolve().parent / "data" / "wrf_namelist"
                  / "registry_chem_v4.7.1.json")

#: The operational WRF 3.9 fork's chem_opt values with a WOOF set, accepted
#: only when the namelist carries the fork's own keys
#: (woof.namelist_import.operational_fork_signature).  Stock WRF v4.7.1
#: declares no chem_opt = 18 package.
FORK_CHEM_OPT_SETS = {18: "smoke"}

#: Packages on the coupled gas-aerosol roadmap
#: (docs/chem-coupled-aerosol-roadmap.md): ported in pieces, refused until
#: the whole package runs.
PLANNED_CHEM_OPT = {
    41: ("RADM2SORG_AQCHEM", "the RADM2 gas phase with the MADE/SORGAM "
                             "aerosol (RPMARES equilibrium) and CMAQ aqueous "
                             "chemistry")}
#: Packages built on CBM-Z (chem/module_cbmz*.F; CBMZ_BB_KPP shares its
#: emissions and initial-condition modules) or MOSAIC (chem/module_mosaic*.F),
#: whose Battelle/PNNL "Terms of Use" headers are not a licence grant; they
#: are planned only as an opt-in package.
PNNL_TERMS_CHEM_OPT = {
    5: "CBMZ", 6: "CBMZ_BB", 7: "CBMZ_MOSAIC_4BIN", 8: "CBMZ_MOSAIC_8BIN",
    9: "CBMZ_MOSAIC_4BIN_AQ", 10: "CBMZ_MOSAIC_8BIN_AQ", 30: "CBMZSORG",
    31: "CBMZ_MOSAIC_DMS_4BIN", 32: "CBMZ_MOSAIC_DMS_4BIN_AQ",
    33: "CBMZ_MOSAIC_DMS_8BIN", 34: "CBMZ_MOSAIC_DMS_8BIN_AQ",
    35: "CBMZSORG_AQ", 120: "CBMZ_BB_KPP", 170: "CBMZ_MOSAIC_KPP",
    198: "SAPRC99_MOSAIC_4BIN_VBS2_KPP", 201: "MOZART_MOSAIC_4BIN_KPP",
    202: "MOZART_MOSAIC_4BIN_AQ_KPP", 203: "SAPRC99_MOSAIC_8BIN_VBS2_AQ_KPP",
    204: "SAPRC99_MOSAIC_8BIN_VBS2_KPP", 501: "CBMZ_CAM_MAM3_NOAQ",
    502: "CBMZ_CAM_MAM7_NOAQ", 503: "CBMZ_CAM_MAM3_AQ",
    504: "CBMZ_CAM_MAM7_AQ", 601: "CRI_MOSAIC_8BIN_AQ_KPP",
    611: "CRI_MOSAIC_4BIN_AQ_KPP"}


def package_status(chem_opt: int) -> str:
    """Why an uncarried chem_opt is uncarried, when WOOF knows more."""
    if chem_opt in PLANNED_CHEM_OPT:
        name, content = PLANNED_CHEM_OPT[chem_opt]
        return (f"  {name} ({content}) is being ported "
                "(docs/chem-coupled-aerosol-roadmap.md) and is refused until "
                "the whole package runs.")
    if chem_opt in PNNL_TERMS_CHEM_OPT:
        return (f"  {PNNL_TERMS_CHEM_OPT[chem_opt]} is built on CBM-Z/MOSAIC, "
                "whose source carries Battelle/PNNL terms of use rather than "
                "a licence grant, so the default build carries none of it; it "
                "is planned as an opt-in package "
                "(docs/chem-coupled-aerosol-roadmap.md).")
    return ""

#: ``&chem`` keys translated 1:1 onto RunConfig fields of the same name
#: (woof/config.py, the chem block), with the Python type the field holds.
CARRIED_KEYS: dict[str, type] = {
    "chemdt": float, "kemit": int, "biomass_burn_opt": int,
    "plumerisefire_frq": int, "dust_opt": int, "seas_opt": int,
    "dmsemis_opt": int, "dust_schme": int, "wetscav_onoff": int,
    "chem_conv_tr": int,
    "vertmix_onoff": int, "aer_ra_feedback": int, "aer_op_opt": int,
    "dust_alpha": float, "dust_gamma": float, "dust_smtune": float,
    "dust_ustune": float, "mynn_chem_vertmx": bool, "photdt": float,
    "bio_emiss_opt": int, "bioemdt": float, "conv_tr_wetscav": int,
    "conv_tr_aqchem": int,
}

#: ``&dynamics`` switches of the chem array, carried under the same names.
CARRIED_DYNAMICS_KEYS = ("chem_adv_opt", "chem_mix2_off", "chem_mix6_off")

#: Every RunConfig field a WRF namelist can now spell through this door.
CHEM_DOOR_RUN_FIELDS = frozenset(CARRIED_KEYS) | frozenset(CARRIED_DYNAMICS_KEYS) | {"n2o5_hetchem"}

#: Output and file-naming controls: they decide what WRF-Chem writes or what
#: its input files are called, never what the chemistry computes.  WOOF reads
#: its own sources and writes its own chem history.
OUTPUT_KEYS = frozenset({
    "chemdiag", "diagnostic_chem", "diagnostic_dep", "opt_pars_out",
    "aero_diag_opt", "aero_cw_diag_opt", "aero_srf_area_diag", "kfcup_diag",
    "mozart_ph_diag", "io_style_emissions", "emi_inname", "emi_outname",
    "fireemi_inname", "fireemi_outname", "input_chem_inname",
    "input_chem_outname", "exo_coldens_inname", "wes_seasonal_inname",
    "trop_lev_inname", "fixed_ubc_inname", "track_chem_num",
    "track_chem_name", "track_rad_num", "track_tuv_num", "track_tuv_lev",
})

#: Process switches WOOF's chemistry has no counterpart for.  0 is "off",
#: which is exact; any other value asks for a process WOOF does not run.
#: Each value is what the switch turns on.
UNCARRIED_PROCESS_SWITCHES = {
    "emiss_opt": "anthropogenic emission inventory input",
    "emiss_opt_vol": "volcanic emissions",
    "aircraft_emiss_opt": "aircraft emissions",
    "phot_opt": "photolysis",
    "gas_bc_opt": "gas-phase lateral boundary profiles",
    "gas_ic_opt": "gas-phase initial profiles",
    "aer_bc_opt": "aerosol lateral boundary profiles",
    "aer_ic_opt": "aerosol initial profiles",
    "gas_drydep_opt": "gas dry deposition",
    "aer_drydep_opt": "aerosol dry deposition",
    "cldchem_onoff": "cloud chemistry",
    "dustwd_onoff": "dust wet deposition",
    "lnox_opt": "lightning NOx",
    "irr_opt": "integrated reaction rates",
    "n2o5_hetchem": "N2O5 heterogeneous chemistry",
    "nh3emis_opt": "NH3 emissions",
    "biomass_emiss_opt": "biomass-burning emission input",
}

#: Controls read only by one process; when that process is off in the
#: namelist the control is inert whatever its value.  key -> (switch, off).
READ_ONLY_UNDER = {
    "ne_area": ("bio_emiss_opt", 0),
    "nmegan": ("bio_emiss_opt", 0), "photdt": ("phot_opt", 0),
    "kemit_aircraft": ("aircraft_emiss_opt", 0),
    "emiss_inpt_opt": ("emiss_opt", 0), "emiss_ash_hgt": ("emiss_opt_vol", 0),
}

#: Keys of the operational WRF 3.9 fork's &chem that v4.7.1 does not
#: declare.  value -> what the key does; the decision is in
#: :func:`_fork_key`.
FORK_KEYS = {
    "simple_dir_fdb": "direct radiative feedback of the smoke",
    "simple_ind_fdb": "indirect (cloud) feedback of the smoke",
    "plumerise_flag": "plume-rise fire properties (2: fire radiative power)",
    "bb_dcycle": "diurnal cycle of the fire emissions",
    "flam_part": "flaming fraction of the fire emissions",
    "enh_vermix": "enhanced vertical mixing of the smoke",
    "debug_chem": "chemistry debug printing",
}


#: The operational fork's keys carried 1:1 onto RunConfig fields of the same
#: name (woof/config.py), with the Python type the field holds:
#: simple_dir_fdb (smoke AOD in the aer_opt = 3 shortwave), enh_vermix
#: (mixing over burning columns, woof/core/chem_vertmx.py) and flam_part
#: (the plume's flaming fraction, woof/core/chem_plumerise.py).  The
#: fork's aer_drydep_opt = 111 (smoke deposition velocity) is carried the
#: same way; every other aer_drydep_opt keeps the stock switch handling.
FORK_CARRIED_KEYS = {"simple_dir_fdb": int, "enh_vermix": bool,
                     "flam_part": float}


#: WRF-Chem packages whose emissions add the biomass-burning plume
#: (add_emis_burn's CASE lists, chem/module_add_emiss_burn.F:165, 219 and
#: 297, WRF 4.8.1; for RADM2SORG sorgam_addemiss adds the fire aerosol too),
#: keyed by chem_opt.
FIRE_EMITTING_CHEM_OPT = {1: "RADM2", 2: "RADM2SORG", 300: "GOCART_SIMPLE"}
#: biomass_burn_opt values with a WRF fire package (Registry/registry.chem
#: :4129-4135, WRF 4.8.1).
BIOMASS_BURN_PACKAGES = {1: "biomassb", 2: "biomassb_mozc", 3: "biomassb_moz",
                         4: "biomassb_t1_mozcart", 5: "biomassb_ghg"}


def unported_switch_refusal(key: str, value, chem_sets) -> str | None:
    """Why a carried &chem value would be accepted and not acted on.

    Some values import as carried keys, and WRF acts on them where WOOF's
    set does nothing: biomass_burn_opt on a set with no emission.fire row,
    and seas_opt = 2 on a SORGAM set.  The refusal names what WRF would
    emit; None when the value is honoured (or WRF does nothing either)."""
    from woof.chem_table import catalog

    sets = catalog().sets
    if key == "biomass_burn_opt" and value != 0:
        for name in chem_sets:
            package = FIRE_EMITTING_CHEM_OPT.get(
                getattr(sets.get(name), "wrf_chem_opt", None))
            if package is None or _runs(name, "emission.fire"):
                continue
            fire = BIOMASS_BURN_PACKAGES.get(value)
            what = (f"WRF's {fire} package reads the fire input "
                    "(wrffirechemi ebu_in), lifts it with plumerise_driver "
                    f"and add_emis_burn adds it to the {package} species "
                    "that package's ebu fields carry"
                    + (", and sorgam_addemiss adds the fire aerosol"
                       if package == "RADM2SORG" and value == 1 else "")
                    if fire else
                    f"{value} is not a WRF biomass_burn_opt package (1-5; "
                    "WRF's emissions driver would take no fire branch)")
            return (f"biomass_burn_opt={value} on '{name}' (WRF-Chem "
                    f"{package}): {what}.  WOOF does not port fire emission "
                    f"into '{name}' (the set has no emission.fire row), so "
                    "the forecast would emit no fire at all.  Next: set "
                    "biomass_burn_opt = 0, or run fire smoke on the 'smoke' "
                    "set.")
    if key == "seas_opt" and value == 2:
        for name in chem_sets:
            if not _runs(name, "aerosol.sorgam"):
                continue
            return (f"seas_opt=2 on '{name}': WRF's sorgam_addemiss emits "
                    "sea salt into the SORGAM modes (sodium and chloride in "
                    "the Aitken and accumulation modes, coarse sea salt; "
                    "sorgam_seasalt_emiss, module_aerosols_sorgam.F:8030, "
                    "WRF 4.8.1).  WOOF does not port it (it reads MOSAIC's "
                    "seasalt_emitfactors_1bin, whose source carries "
                    "Battelle/PNNL terms of use rather than a licence "
                    "grant), so the forecast would emit no sea salt.  Next: "
                    "set seas_opt = 0.")
    return None


#: The other way through every refusal of a chemistry companion key.
CHEM_OFF_WAY_OUT = ("  (Or set chem_opt = 0 to import the meteorology "
                    "without chemistry.)")


class ChemImport:
    """What the door translated: ``shared`` lines and the set chosen."""

    def __init__(self, chem_set: str, shared: dict[str, object],
                 sources: tuple[str, ...] = ()):
        self.chem_set = chem_set
        self.shared = shared
        self.sources = sources

    def toml_lines(self) -> list[str]:
        from woof.namelist_import import _fmt

        lines = ["# WRF-Chem &chem, mapped onto WOOF's chemistry "
                 "(woof/namelist_chem.py).",
                 f'chem_sets = "{self.chem_set}"']
        if self.sources:
            lines.append(f'chem_sources = "{",".join(self.sources)}"')
        for key, value in self.shared.items():
            lines.append(f"{key} = {_fmt(value)}")
        return lines


@lru_cache(maxsize=1)
def registry_keys() -> dict[str, dict]:
    table = json.loads(REGISTRY_TABLE.read_text(encoding="utf-8"))
    return {row["key"]: row for row in table["keys"]}


def _equal(value, default) -> bool:
    if isinstance(default, bool) or isinstance(value, bool):
        return value is default if isinstance(value, bool) else False
    if isinstance(default, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(default)
    return str(value).strip() == str(default).strip()


def carried_menu() -> str:
    from woof.chem_table import catalog

    rows = [f"chem_opt = {row.wrf_chem_opt} ({row.name}"
            + (", the Battelle/PNNL opt-in" if row.wrf_chem_opt in PNNL_TERMS_CHEM_OPT else "") + ")"
            for row in catalog().sets.values()
            if row.wrf_chem_opt is not None and not row.test_only
            and row.wrf_chem_opt not in PLANNED_CHEM_OPT]
    rows += [f"the operational fork's chem_opt = {value} ({name})"
             for value, name in FORK_CHEM_OPT_SETS.items()]
    return ", ".join(sorted(rows))


def chem_set_for(chem_opt: int, *, fork: bool) -> str | None:
    from woof.chem_table import catalog

    if chem_opt in PLANNED_CHEM_OPT:
        # The set exists (chem_sets can name it) while the package's namelist
        # mapping is still refused as a whole (package_status).
        return None
    for row in catalog().sets.values():
        if row.wrf_chem_opt == chem_opt and not row.test_only:
            return row.name
    if fork:
        return FORK_CHEM_OPT_SETS.get(chem_opt)
    return None


def import_chem_section(entries: dict, *, max_dom: int, fork: bool,
                        drop, fix, error) -> ChemImport:
    """Map an active ``&chem`` group (``chem_opt != 0`` on some domain).

    ``error(section, key, value, why)`` builds the keyed refusal; every
    refusal is raised, the importer's all-refusals loop lists them all.
    """
    def column(key):
        values = entries[key]
        values = values if isinstance(values, list) else [values]
        return values, values[:max_dom]

    values, active = column("chem_opt")
    if len(set(active)) != 1:
        raise error("chem", "chem_opt", values,
                    "WOOF's chemistry is one species set for the whole "
                    "domain tree, and this namelist asks for "
                    f"{sorted(set(active))} on its {max_dom} domains: a "
                    "nest would carry chemistry its namelist turned off, or "
                    "the reverse.  Use one chem_opt on every domain.")
    chem_opt = active[0]
    if isinstance(chem_opt, bool) or not isinstance(chem_opt, int):
        raise error("chem", "chem_opt", values, "must be an integer")
    chem_set = chem_set_for(chem_opt, fork=fork)
    if chem_set is None:
        raise error(
            "chem", "chem_opt", values,
            f"WRF-Chem package chem_opt = {chem_opt} is not carried: WOOF's "
            "chemistry maps " + carried_menu() + ".  Imported anyway, the "
            "forecast would run with none of the requested species "
            "(emission, transport, deposition and any feedback all absent). "
            "Next: pick one of those packages, or set chem_opt = 0 to run "
            "the meteorology without chemistry." + package_status(chem_opt))
    if chem_opt in PNNL_TERMS_CHEM_OPT:
        from woof import optin
        reason = optin.unavailable_reason("wrfchem_pnnl")
        if reason is not None:
            raise error(
                "chem", "chem_opt", values,
                f"WRF-Chem package chem_opt = {chem_opt} ({PNNL_TERMS_CHEM_OPT[chem_opt]}) runs only in the "
                "Battelle/PNNL opt-in: its CBM-Z/MOSAIC source carries Battelle/PNNL terms of use (research "
                "and educational use; commercial use by request to the authors), not a licence grant, so it "
                f"is in no wheel and no default build.  Here: {reason}.")
    from woof.chem_table import catalog

    fix("chem", "chem_opt", values, chem_set,
        f"WRF-Chem package chem_opt = {chem_opt} runs as WOOF's "
        f"'{chem_set}' species set (woof/data/chem/sets/{chem_set}.json: "
        f"{catalog().sets[chem_set].description}).  Its emissions, start "
        "and boundary chemistry come from that set's own source rows "
        "(chem_sources), not from WRF-Chem input files")

    registry = registry_keys()
    shared: dict[str, object] = {}
    switches = {key: column(key)[0][0] for key in entries}
    for key in sorted(entries):
        if key == "chem_opt":
            continue
        values, active = column(key)
        if key in CARRIED_KEYS:
            if len(set(map(repr, active))) != 1:
                raise error("chem", key, values,
                            "WOOF carries one value for the whole tree; "
                            f"this namelist gives {active} on its domains")
            value = active[0]
            kind = CARRIED_KEYS[key]
            if kind is bool:
                if not isinstance(value, bool):
                    raise error("chem", key, values,
                                "must be a Fortran logical")
            elif kind is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise error("chem", key, values, "must be an integer")
            else:
                if isinstance(value, bool) or not isinstance(
                        value, (int, float)):
                    raise error("chem", key, values, "must be a number")
                value = float(value)
            shared[key] = value
            continue
        if key in SOURCE_KEYS and any(value not in (0, False)
                                      for value in active):
            sourced = _set_rows_with_sources(chem_set)
            if sourced:
                fix("chem", key, values, "source rows",
                    f"{SOURCE_KEYS[key]} from the set's own source rows ("
                    + ", ".join(sourced) + "), which WOOF reads at the "
                    "start and at every boundary update")
                continue
            raise error("chem", key, values,
                        f"{SOURCE_KEYS[key]} requested, and no row of "
                        f"'{chem_set}' carries a source to take it from: the "
                        "chemistry would start from zero and flow in at its "
                        "default inflow.  Next: set it to 0/.false.")
        if key in OUTPUT_KEYS:
            drop("chem", key, values,
                 "WRF-Chem output or file-naming control; WOOF reads its own "
                 "chem sources and writes its own chem history, so the "
                 "chemistry computed is the same")
            continue
        if key == "emiss_inpt_opt" and switches.get("bio_emiss_opt", 0) != 0:
            # emiss_inpt_opt = 3 also skips add_biogenics
            # (emissions_driver.F:1116): with biogenics on it is read, so it
            # takes the Registry-default rule below, not the inert drop.
            pass
        elif key in READ_ONLY_UNDER:
            switch, off = READ_ONLY_UNDER[key]
            if switches.get(switch, _registry_default(switch)) == off:
                drop("chem", key, values,
                     f"read only when {switch} != {off}, and {switch} is "
                     f"{off} here: inert")
                continue
        if (key == "aer_drydep_opt" and fork
                and all(v == 111 for v in active)):
            # The fork's smoke deposition velocity (smoke/dry_dep_driver.F
            # :244-256): RunConfig.aer_drydep_opt = 111, woof/core/
            # chem_vertmx.py.
            shared[key] = 111
            continue
        if key == "n2o5_hetchem" and _runs(chem_set, "aerosol.mosaic"):
            # MOSAIC's N2O5 uptake (module_mosaic_therm.F aerosolmtc, n2o5_flag): 0, 1 or 2, carried
            if len(set(map(repr, active))) != 1 or active[0] not in (0, 1, 2):
                raise error("chem", key, values, "takes one of 0, 1, 2 for the whole tree")
            shared[key] = active[0]
            continue
        if key in UNCARRIED_PROCESS_SWITCHES:
            # Decided on the switch, never on the Registry default: several
            # defaults are 1 (process ON), so "at the default" is a request.
            what = UNCARRIED_PROCESS_SWITCHES[key]
            carriers = {process: value for process, value
                        in PROCESS_SWITCH_CARRIERS.get(key, {}).items()
                        if _runs(chem_set, process)}
            process, carried = next(iter(carriers.items()), (None, None))
            runs = process is not None
            off = all(value == 0 for value in active)
            if off and not runs:
                drop("chem", key, values,
                     f"{what} is off (0): exact, '{chem_set}' runs no such "
                     "process")
                continue
            if off and process in SOURCE_GATED_PROCESSES:
                drop("chem", key, values,
                     f"{what} is off (0): exact, '{chem_set}' enables no "
                     f"inventory source for {process}, which then emits "
                     "nothing")
                continue
            if runs and all(value == carried for value in active):
                fix("chem", key, values, carried,
                    f"{what}: '{chem_set}' runs it ({process}, "
                    f"woof/{CHEM_PROCESS_PATH.get(process, 'core')})")
                continue
            raise error(
                "chem", key, values,
                (f"{what} is always on in '{chem_set}' ({process}); WOOF "
                 "cannot turn it off, so the chemistry would deposit what "
                 f"the request keeps.  Next: set it to {carried}."
                 if off else
                 f"asks for {what}, which '{chem_set}' does not run"
                 + (f" in this variant (only {carried}, {process}, is "
                    "carried)" if runs else "")
                 + ": the value would not be honoured.  Next: set it to "
                 + (f"{carried}." if runs else "0 to run without it.")
                 + CHEM_OFF_WAY_OUT))
        carried_fork = FORK_CARRIED_KEYS.get(key)
        # At the off value (0 / .false.) the fork key keeps its exact drop
        # below, so an import that turns it off writes nothing new.
        if fork and (carried_fork is not None
                     and not all(v is False or (v == 0 and key != "flam_part")
                                 for v in active)):
            if len(set(map(repr, active))) != 1:
                raise error("chem", key, values,
                            "WOOF carries one value for the whole tree; "
                            f"this namelist gives {active} on its domains")
            value = active[0]
            kind = carried_fork
            if kind is bool:
                if not isinstance(value, bool):
                    raise error("chem", key, values, "must be a Fortran logical")
            elif kind is int:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise error("chem", key, values, "must be an integer")
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise error("chem", key, values, "must be a number")
                value = float(value)
            # Carried as RunConfig fields of the same name, each read by the
            # forecast and checked by validate_chem_config.
            shared[key] = value
            continue
        if key in FORK_KEYS and key not in registry:
            if not fork:
                raise error("chem", key, values,
                            "not a WRF v4.7.1 &chem key (it is the "
                            "operational WRF 3.9 fork's, read only beside "
                            "that fork's own keys)")
            _fork_key(key, values, active, drop=drop, fix=fix, error=error)
            continue
        row = registry.get(key)
        if row is None:
            raise error("chem", key, values,
                        "not a WRF v4.7.1 &chem key (Registry.EM_CHEM), and "
                        "WOOF's chemistry has no counterpart for it")
        default = _registry_value(row)
        if all(_equal(value, default) for value in active):
            drop("chem", key, values,
                 f"at its WRF Registry default ({row['default']}), the same "
                 "run as omitting it")
            continue
        raise error("chem", key, values,
                    "WOOF's chemistry does not carry this control (WRF "
                    f"Registry default {row['default']}): the value would "
                    "not be honoured.  Next: set it to the default or "
                    "remove it.")
    for key in ("biomass_burn_opt", "seas_opt"):
        if key in shared:
            why = unported_switch_refusal(key, shared[key], (chem_set,))
            if why:
                raise error("chem", key, entries[key], why + CHEM_OFF_WAY_OUT)
    _refuse_defaulted_switch(chem_set, switches, entries, error)
    return ChemImport(chem_set, shared, _sources_for(chem_set, switches))


def _refuse_defaulted_switch(chem_set, switches, entries, error) -> None:
    """Refuse an emission switch turned off on a set whose rows take a
    role default (smoke: gbbepx fire; anthro_pm: EDGAR): WRF would emit
    nothing, while RunConfig would add the default source and emit it."""
    from woof.chem_table import catalog

    table = catalog()
    for row in _set_rows(chem_set):
        for process, switch in EMISSION_SWITCHES.items():
            if (not row.acts_in(process, (chem_set,))
                    or switches.get(switch) not in (None, 0)):
                continue
            defaults = sorted({e["source"] for e in row.emissions
                               if e["source"] in table.sources and chem_set
                               in table.sources[e["source"]].default_for_sets})
            if defaults:
                raise error(
                    "chem", switch, entries.get(switch, 0),
                    f"{switch} = 0 turns this emission off in WRF, but the "
                    f"'{chem_set}' set's row {row.name} takes the default "
                    f"source {', '.join(defaults)} when chem_sources names "
                    "none, so WOOF would emit what WRF does not.  Next: set "
                    f"{switch} to its emitting value, or run a set without "
                    "this emission.")


#: Process switches WOOF does carry for some sets: switch -> {the WOOF
#: process that answers it: the switch value it answers}, when the mapped
#: set's rows run that process.  gas_drydep_opt = 1 is WESELY;
#: aer_drydep_opt = 1 is GOCART's driver for gocart sets and sorgam_depdriver
#: (VDVG_2) for RADM2SORG (dry_dep_driver.F:494-534); phot_opt = 3 is
#: Fast-TUV (PHOTOLYSIS_FTUV); emiss_opt = 3 is the eradmsorg package
#: (registry.chem:4055); emiss_opt = 6 is gocart_ecptec (registry.chem:4073),
#: whose GOCART_SIMPLE block (emissions_driver.F:1631-1652, WRF 4.8.1) is
#: emission.inventory.
PROCESS_SWITCH_CARRIERS = {"gas_drydep_opt": {"drydep.wesely": 1},
                           "aer_drydep_opt": {"drydep.gocart": 1,
                                              "drydep.sorgam": 1,
                                              "drydep.mosaic": 1},
                           "phot_opt": {"photolysis.ftuv": 3},
                           "emiss_opt": {"emission.radm2": 3,
                                         "emission.inventory": 6,
                                         "emission.cbmz": 4},
                           "gas_ic_opt": {"chem.radm2": 1, "chem.cbmz": 1},
                           "cldchem_onoff": {"cloudchem.mosaic": 1},
                           "aer_ic_opt": {"aerosol.sorgam": 1, "aerosol.mosaic": 1}}
CHEM_PROCESS_PATH = {"drydep.wesely": "core/chem_drydep_gas.py",
                     "drydep.gocart": "core/chem_drydep_aerosol.py",
                     "drydep.sorgam": "core/chem_sorgam_drydep.py",
                     "photolysis.ftuv": "core/chem_ftuv.py",
                     "emission.radm2": "core/chem_radm2_emiss.py",
                     "emission.inventory": "core/chem_inventory.py",
                     "chem.radm2": "core/chem_radm2.py (cold_start: "
                                   "make_chem_profile)",
                     "aerosol.sorgam": "core/chem_sorgam.py (cold_start: "
                                       "aerosols_sorgam_init)",
                     "chem.cbmz": "core/chem_cbmz.py (cold_start: make_chem_profile)",
                     "drydep.mosaic": "core/chem_mosaic_drydep.py",
                     "cloudchem.mosaic": "core/chem_mosaic_cloudchem.py",
                     "emission.cbmz": "core/chem_cbmz_emiss.py",
                     "aerosol.mosaic": "core/chem_mosaic.py (mosaic_init_wrf_mixrats is compiled out "
                                       "in WRF)"}
#: Carried emission processes that emit only from the inventory sources the
#: switch enables (_sources_for): with the switch at 0 nothing is enabled and
#: nothing is emitted, WRF's own emiss_opt = 0.
SOURCE_GATED_PROCESSES = frozenset({"emission.radm2", "emission.inventory", "emission.cbmz"})


def _runs(chem_set: str, process: str) -> bool:
    """True when ``process`` acts on some row of ``chem_set`` (its
    ``process_sets`` gate applied: a shared row runs a package's process
    only in that package's sets)."""
    return any(row.acts_in(process, (chem_set,)) for row in _set_rows(chem_set))


def _set_rows(chem_set: str):
    from woof.chem_table import catalog

    table = catalog()
    return [table.species[name] for name in table.set_members(chem_set)]


#: Controls that take chemistry from input files; WOOF takes it from the
#: species rows' declared sources (woof/data/chem/sources).
SOURCE_KEYS = {
    "chem_in_opt": "initial chemistry from the input",
    "have_bcs_chem": "lateral boundary chemistry from the input",
}


def _set_rows_with_sources(chem_set: str) -> list[str]:
    """Source names the set's rows take start and boundary values from,
    or [] when any row has none (then the request cannot be met)."""
    rows = _set_rows(chem_set)
    if not rows or any(not row.boundary for row in rows):
        return []
    return sorted({entry["source"] for row in rows for entry in row.boundary})


#: WOOF chem processes fed by an emission source row, and the WRF switch
#: that asks for that emission (biomass burning; the anthropogenic
#: inventory).  A row's emission sources are enabled when the namelist's
#: switch is on; with it off WRF emits nothing, and the chem law refuses a
#: row that would then have no source.
EMISSION_SWITCHES = {"emission.fire": "biomass_burn_opt",
                     "emission.inventory": "emiss_opt",
                     "emission.radm2": "emiss_opt",
                     "emission.cbmz": "emiss_opt"}
#: Emission processes whose rows list alternative inventories (the first
#: entry is the namelist's choice; the others are named in chem_sources by
#: hand): the door enables only each row's first source, so two inventories
#: of one species are never both on.
#: The smoke row's fire sources likewise (rave-3km first, the operational
#: HRRR/RRFS namelists' fire product; gbbepx is the smoke set's default when
#: a hand-written config names none): one fire source per row.  The GOCART
#: inventory rows (emission.inventory: so2, bc1, oc1, p25, p10) likewise:
#: edgar-v81 first, the others named in chem_sources by hand.
FIRST_SOURCE_ONLY = frozenset({"emission.radm2", "emission.fire",
                               "emission.inventory", "emission.cbmz"})


def _process_entries(process, row):
    """The row's emission entries ``process`` reads: emission.radm2 reads
    the entries whose field is a WRF emis_ant name (e_co, ...; the
    eradmsorg package, woof.core.chem_radm2_emiss.EMISSIONS), every other
    emission process the rest; FIRST_SOURCE_ONLY keeps the first."""
    from woof.core.chem_radm2_emiss import EMISSIONS

    from woof.core.chem_cbmz_emiss import EMISSIONS as CBMZ_EMISSIONS

    if process == "emission.cbmz":
        entries = [entry for entry in row.emissions if entry["field"] in CBMZ_EMISSIONS]
        return entries[:1]
    radm2 = process == "emission.radm2"
    entries = [entry for entry in row.emissions
               if (entry["field"] in EMISSIONS) == radm2]
    return entries[:1] if process in FIRST_SOURCE_ONLY else entries


def _sources_for(chem_set: str, switches: dict) -> tuple[str, ...]:
    """``chem_sources`` for the mapped set, from the rows' own declarations:
    the emission sources of every process the namelist switched on, the
    start and boundary sources when it asked for input chemistry, and the
    oxidant sources the sulfur mechanism reads (WRF-Chem's GOCART reads its
    background oxidants from its own input; WOOF from these rows)."""
    from woof.chem_table import catalog

    table = catalog()
    rows = _set_rows(chem_set)
    chosen: list[str] = []

    def add(name):
        if name not in chosen:
            chosen.append(name)

    for row in rows:
        for process, switch in EMISSION_SWITCHES.items():
            if row.acts_in(process, (chem_set,)) and switches.get(switch) not in (
                    None, 0):
                for entry in _process_entries(process, row):
                    add(entry["source"])
    if any(switches.get(key) not in (None, 0, False) for key in SOURCE_KEYS):
        for row in rows:
            for entry in row.boundary:
                add(entry["source"])
    if any(row.acts_in("chem.sulfur", (chem_set,)) for row in rows):
        # The data-store oxidant source (cams-oxidants).  WRF-Chem's own
        # wrf-gocart-bg file is an opt-in a run names in chem_sources.
        for name, source in sorted(table.sources.items()):
            if source.kind == "oxidant" and source.acquisition is not None:
                add(name)
    return tuple(chosen)


def _registry_default(key: str):
    row = registry_keys().get(key)
    return None if row is None else _registry_value(row)


def _fork_key(key, values, active, *, drop, fix, error) -> None:
    if key == "debug_chem":
        drop("chem", key, values, "chemistry debug printing; WOOF writes its "
                                  "own run log")
        return
    if key in ("simple_dir_fdb", "simple_ind_fdb"):
        if all(v == 0 for v in active):
            drop("chem", key, values, f"{FORK_KEYS[key]} is off: exact")
            return
        raise error("chem", key, values,
                    f"{FORK_KEYS[key]} requested; the fork's empirical "
                    "simple feedback is not the prognostic chemistry optics "
                    "route. Radiation feedback is aer_ra_feedback=1 with "
                    "optics.gocart rows; indirect cloud feedback uses its "
                    "separate aerosol_mp_coupling route. Next: set "
                    f"{key} = 0." + CHEM_OFF_WAY_OUT)
    if key == "plumerise_flag":
        if all(v == 2 for v in active):
            fix("chem", key, values, "frp",
                "fire-radiative-power plume rise: WOOF's "
                "plume_fire_properties = 'frp', HRRR-Smoke's method")
            return
        raise error("chem", key, values,
                    "only 2 (fire radiative power) is carried; other fire "
                    "properties would need per-column flaming fractions and "
                    "fire sizes no source supplies")
    if key == "bb_dcycle":
        if all(v is True for v in active):
            fix("chem", key, values, "trailing_24h_dcycle",
                "fire emissions with a diurnal cycle: WOOF's default "
                "fire_emission_mode = 'trailing_24h_dcycle', HRRR-Smoke's "
                "method")
            return
        raise error("chem", key, values,
                    "fire emissions without a diurnal cycle are not carried; "
                    "WOOF's fire emission modes all apply one")
    if key == "enh_vermix":
        if all(v is False for v in active):
            drop("chem", key, values, f"{FORK_KEYS[key]} is off: exact")
            return
        raise error("chem", key, values,
                    f"{FORK_KEYS[key]} requested; WOOF's smoke mixes with "
                    "WRF-Chem's vertmx (mixing.vertmx) and carries no such "
                    "enhancement, so the requested mixing would not be "
                    "honoured.  Next: set enh_vermix = .false."
                    + CHEM_OFF_WAY_OUT)
    if key == "flam_part":
        raise error("chem", key, values,
                    "a flaming fraction for the fire emissions; WOOF's FRP "
                    "plume rise has no such control, so the value would not "
                    "be honoured.  Next: remove flam_part."
                    + CHEM_OFF_WAY_OUT)
