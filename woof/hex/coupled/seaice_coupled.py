"""The coupled sea ice under the hex atmosphere and MPAS-Ocean (X3-a step 2, stepping stone A), opt-in.

``--ocean-mode mpas-ocean --mpas-ocean-sea-ice mpas-seaice``: v8.4.2's sea ice
(:class:`.hybrid_seaice.HybridSeaIce`, started by :mod:`.seaice_start` on the coupled ocean's mesh) runs in
the coupler's sea-ice phase each window, as E3SM's RASM_OPTION1 runs it. The coupler's switches are E3SM's
with a prognostic sea ice (``ice_c2_ocn``, ``ocn_c2_ice``, ``atm_c2_ice``), so:

- the sea ice imports x2i (``prep_ice_merge``): the atmosphere's lowest-level state and its downward
  radiation, rain and snow, the ocean's surface; it melts, freezes and grows on the ocean, and its export
  ``i2x`` (``Fioi_melth``, ``Fioi_meltw``, ``Fioi_salt``, ``Fioi_swpen``, the ice-ocean stress) reaches the
  ocean through ``prep_ocn_merge``, weighted by the ice fraction; the atmosphere's open-water fluxes are
  weighted by the open-water fraction (``seq_frac_set`` from ``Si_ifrac``);
- the atmosphere imports the sea ice's fraction (``Si_ifrac`` -> ``xice``), thickness (``Si_ithick`` ->
  ``icedepth``), snow depth (``Si_snowh`` -> ``snowsi``) and albedo (``Si_avsdr`` ... -> ``albsi``), user decision
  D3(a). The sea-ice slot (:func:`launch_seaice_slot`) runs MPAS's Noah sea ice on the coupled cells with
  ``seaice_thickness_opt = 1``, ``seaice_snowdepth_opt = 1`` and ``seaice_albedo_opt = 2`` (MPAS's own "read it
  from the input" choices) and the ice's values in place of MPAS's defaults; every other cell runs as before. The
  albedo is the four bands weighted by :data:`SW_SPLIT`; where the ice's albedos are zero (no sun at its last
  window) MPAS's default (0.65) stands;
- the atmosphere takes the sea ice's own surface over the ice (step B, E3SM's ``prep_atm_merge`` of ``Faii_*`` and
  ``Si_t``): on the coupled cells MPAS counts as iced (``xice >= 0.02``) where the ice's last export holds ice
  (``Si_ifrac > 0``), the ice part's sensible and latent heat and its evaporation are the ice's (``hfx = -Faii_sen``,
  ``lh = -Faii_lat``, ``qfx = -Faii_evap``; E3SM's fluxes are positive down), its skin temperature the ice's
  ``Si_t`` and its emissivity the ice's (:data:`ICE_EMISSIVITY`, Icepack's), so the atmosphere's radiation emits
  over the ice what the ice's ``Faii_lwup`` does at ``Si_t``. MPAS blends them with the open water's ``*_sea``
  fluxes by ``xice`` (``seaice_to_MPAS``), as the merge blends ``Faii_*`` and ``Faox_*`` by ``ifrac`` and
  ``ofrac``. The ice's export is the one it sent at the last window's end, as E3SM's atmosphere takes the ice's
  last ``i2x`` (the start: ``ice_init_mct``'s export, no fluxes yet). Elsewhere MPAS's Noah sea ice runs as above.

What the atmosphere's export carries in this mode only (the no-ice mode's words are untouched):

- the lowest model level's height above the surface (``Sa_z = dz/2``), potential temperature
  (``Sa_ptem``), specific humidity (``Sa_shum = qv / (1 + qv)``) and temperature (``Sa_tbot``) from the MPAS
  driver's prepared columns (``t_p``, ``th_p``, ``qv_p``, ``dz_p``);
- the downward shortwave in E3SM's four bands, a fixed split of ``swdown`` (CORE/datm's fractions, user
  decision D4(a), :data:`SW_SPLIT`), and the open water's albedo in xao's four albedos (the same in each
  band: ``1 - absorbed / swdown`` of the window's means; 0.06 where no sun), so the merge's ``Foxx_swnet``
  over open water is the atmosphere's own absorbed shortwave within rounding;
- over iced cells (``xice >= 0.02``, MPAS's fractional sea-ice threshold) the open water's fluxes: the
  surface layer's ``hfx_sea``, ``lh_sea``, ``qfx_sea`` (MPAS keeps them under ``config_frac_seaice``) and the
  longwave the open water emits and reflects at the ocean's SST with the water's emissivity.

The radiative fractions ``ifrad``/``ofrad`` (E3SM's ``seq_flux_ocnalb`` sets them at the atmosphere's
radiation time; flux path B runs no ``seq_flux_ocnalb``) are the fractions the atmosphere last imported,
which its radiation then saw: ``ifrad = ifrac``, ``ofrad = ofrac`` after each window's ``update_fractions``.
That is WOOF's (:data:`DIVERGENCES`).

The books (:func:`expected_exchange`): with an ice fraction the merge is not a copy, so the exchange check
recomputes E3SM's merge (its order, word for word: one IEEE operation per array operation) from what the
atmosphere exported, the sea ice's export and the fractions, and holds x2o to it word for word; the ocean's
salt changes by the sea ice's salt flux. The ice's fluxes into the atmosphere
(:func:`.x1_budgets.ice_to_atmosphere_books`):
the heat and water the atmosphere's slot applied over the ice (its ``xice`` times the ice part's flux, each step,
read back from the slot's own arrays) against what the ice sent (``ifrac`` times ``Faii_*``) over the same
steps, within the two float32 roundings MPAS's words carry; the ice's own budget counts the same fluxes (its
conservation-check member), and E3SM's atmosphere table takes the merged ``Faxx_*``.
"""
from __future__ import annotations

import sys

import numpy as np

#: CORE/datm's split of the downward shortwave into E3SM's four bands (user decision D4(a), 2026-12-15)
SW_SPLIT = (("Faxa_swvdr", 0.28), ("Faxa_swndr", 0.31), ("Faxa_swvdf", 0.24), ("Faxa_swndf", 0.17))
#: xao's open-water albedos (all four set to the one open-water albedo)
XAO_ALBEDOS = ("So_avsdr", "So_anidr", "So_avsdf", "So_anidf")
#: MPAS's fractional sea-ice threshold (config_frac_seaice: xice below it is open water); the coupled sea ice
#: requires config_frac_seaice, so this is ``seaice_v842.options_from_MPAS(dt, config_frac_seaice=True).xice_threshold``
#: (the slot reads the options' own; a test holds the two equal)
XICE_THRESHOLD = 0.02
#: the extra step sums this mode accumulates, in this order, after :data:`.hex_atmosphere.EXPORT_ORDER`
ICE_EXPORT_ORDER = ("Sa_z", "Sa_ptem", "Sa_shum", "Sa_tbot_level", "Faxa_swdn")
#: the MPAS driver's prepared arrays the export reads (profiles k, i; surface i)
PREPARED_PROFILES = ("t_p", "th_p", "qv_p", "dz_p")
PREPARED_SURFACE = ("hfx_sea", "lh_sea", "qfx_sea")
#: the door's value
SEA_ICE = "mpas-seaice"
#: WOOF's choices where E3SM's coupler has none or flux path B leaves one out
DIVERGENCES = (
    "the downward shortwave's four bands are a fixed split of swdown (CORE/datm's 0.28/0.31/0.24/0.17; "
    "RRTMG gives no visible/near-infrared split); xao's albedos are the open water's own",
    "ifrad/ofrad are the fractions the atmosphere last imported (flux path B runs no seq_flux_ocnalb)",
    "the atmosphere takes the ice's sensible and latent heat and evaporation (Faii_sen/lat/evap) over the ice "
    "where MPAS counts the cell as iced (xice >= 0.02) and the ice holds ice; below that threshold the atmosphere "
    "sees open water and the ice's fluxes there reach it as the open water's (booked as unseen)",
    "the atmosphere's radiation computes its own surface longwave and shortwave over the ice from the ice's Si_t, "
    "its emissivity and its broadband albedo (MPAS's RRTMG takes no Faii_lwup or Faii_swnet); the ice's wind "
    "stress (Faii_taux/tauy), 2 m temperature and humidity (Si_tref/Si_qref) are not imported (MPAS's surface "
    "layer and PBL keep their own)",
    "the atmosphere's Noah sea ice takes the ice's thickness, snow depth and one broadband albedo (the four bands "
    "weighted by the shortwave split; MPAS's default 0.65 where the ice's albedos are zero, at night)",
    "the sea ice runs BL99 thermodynamics without melt ponds (v8.4.2's mushy layer and ponds are not ported)",
)


def _flat(xp, x):
    return xp.asarray(x, dtype=xp.float64).reshape(-1)


def step_fields(pools, n: int, sfc: dict, dp: dict, xp) -> dict:
    """One step's ice-mode inputs on the atmosphere's cells (float64): the lowest level's state and the
    open-water surface fluxes (``pools['prepared']``: the MPAS driver's prepared arrays, ``[k, i]``/``[i]``)."""
    prepared = pools["prepared"]
    lev = {k: _flat(xp, prepared[k][0, :n]) for k in PREPARED_PROFILES}
    out = {"Sa_z": 0.5 * lev["dz_p"], "Sa_ptem": lev["th_p"], "Sa_shum": lev["qv_p"] / (1.0 + lev["qv_p"]),
           "Sa_tbot_level": lev["t_p"]}
    for k in PREPARED_SURFACE:
        out[k] = _flat(xp, prepared[k][:n])
    return out


def override_increments(inc: dict, ice: dict, sfc: dict, dp: dict, dt: float, xp) -> None:
    """Replace the step's xao increments over iced cells by the open water's (``inc`` the extract's
    ``e3sm`` dict, each field times ``dt``) and add this mode's own sums."""
    from woof.hex.mpasphys.ocean_coupled_v842 import SIGMA, WATER_ALBEDO, WATER_EMISSIVITY
    del WATER_ALBEDO
    dt = float(dt)
    iced = xp.clip(_flat(xp, sfc["xice"]), 0.0, 1.0) >= XICE_THRESHOLD
    sst = xp.maximum(_flat(xp, sfc["sst"]), 268.0)
    glw = _flat(xp, dp["glw"])
    sst2 = sst * sst
    lwup_open = -(WATER_EMISSIVITY * SIGMA * (sst2 * sst2) + (1.0 - WATER_EMISSIVITY) * glw) * dt
    inc["Faox_lwup"] = xp.where(iced, lwup_open, inc["Faox_lwup"])
    inc["Faox_sen"] = xp.where(iced, -ice["hfx_sea"] * dt, inc["Faox_sen"])
    inc["Faox_lat"] = xp.where(iced, -ice["lh_sea"] * dt, inc["Faox_lat"])
    inc["Faox_evap"] = xp.where(iced, -ice["qfx_sea"] * dt, inc["Faox_evap"])
    for k in ("Sa_z", "Sa_ptem", "Sa_shum", "Sa_tbot_level"):
        inc[k] = ice[k] * dt
    swdown = dp.get("swdown")
    if swdown is None:
        raise ValueError("the coupled sea ice needs the radiation's swdown (the incoming shortwave it splits "
                         "into E3SM's four bands); this step's diagnostics carry none")
    inc["Faxa_swdn"] = xp.maximum(_flat(xp, swdown), 0.0) * dt


def export(out: dict, lists: dict, means: dict) -> None:
    """This mode's a2x and xao on the ocean's cells from the window's means (ocean cells): the bands, the
    lowest level, the open-water albedos."""
    import cupy as cp
    from woof.hex.mpasphys.ocean_coupled_v842 import WATER_ALBEDO
    a2x, xao = out["a2x"], out["xao"]
    a = lists["a2x"].index
    swdn = means["Faxa_swdn"]
    for name, frac in SW_SPLIT:
        a2x[:, a(name)] = swdn * frac
    for name, src in (("Sa_z", "Sa_z"), ("Sa_ptem", "Sa_ptem"), ("Sa_shum", "Sa_shum"), ("Sa_tbot", "Sa_tbot_level")):
        a2x[:, a(name)] = means[src]
    sun = swdn > 0.0
    albedo = cp.where(sun, 1.0 - means["Faxa_swnet"] / cp.where(sun, swdn, 1.0), WATER_ALBEDO)
    for name in XAO_ALBEDOS:
        xao[:, lists["xao"].index(name)] = albedo


def build_inputs(atm_pools, mapper, n: int, thickness=None):
    """The sea ice's start (:class:`.seaice_start.SeaIceStartInputs`) from the atmosphere's pools on the
    ocean's cells: ``xice``, ``t2m``, the snow over the ice (``snowh``), the init's ``icedepth`` where the
    atmosphere's pools carry one (else :data:`.seaice_start.DEFAULT_THICKNESS`), or ``thickness`` (a
    :class:`.seaice_start.ThicknessSource`, e.g. an observed product's)."""
    import cupy as cp
    from woof.hex.mpasphys.ocean_coupled_v842 import _vector

    from . import seaice_start
    host = lambda x: cp.asnumpy(mapper.to_ocean(cp.asarray(x, dtype=np.float64)))  # noqa: E731
    frac = host(_vector(atm_pools, "sfc_input", "xice", n))
    t2m = host(_vector(atm_pools, "diag_physics", "t2m", n))
    snowh = _vector(atm_pools, "sfc_input", "snowh", n, required=False)
    if thickness is None:
        depth = _vector(atm_pools, "sfc_input", "icedepth", n, required=False)
        if depth is None:
            depth = _vector(atm_pools, "diag_physics", "icedepth", n, required=False)
        thickness = seaice_start.ThicknessSource(given=None if depth is None else host(depth))
    return seaice_start.SeaIceStartInputs(fraction=frac, air_temperature=t2m,
                                          snow_depth=None if snowh is None else host(snowh), thickness=thickness)


#: ``--mpas-ocean-sea-ice-obs`` values (:func:`observed_inputs`, :func:`observed_choice`): ``default`` (user
#: decision 2026-12-17) the shared chain :data:`woof.ingest.sea_ice_obs.DEFAULT_CHAIN` (OSI SAF, then NSIDC),
#: falling back with a logged note to the prior start where no analysis covers the start; ``prior`` (``off`` is
#: its old name) no analysis: the atmosphere's ``xice``, the thickness its ``icedepth`` where positive, else the
#: hemisphere prior; ``osisaf`` / ``nsidc`` that analysis only
OBSERVED_CHOICES = ("default", "prior", "off", "osisaf", "nsidc")
#: the choices that read no analysis
NO_ANALYSIS = ("prior", "off")


def observed_choice(value, physics_mode=None) -> str:
    """``--mpas-ocean-sea-ice-obs`` resolved: unset is ``default`` in the corrected mode and ``prior`` in the exact
    mode (``physics_mode == 'exact'`` or a strict WRF process), as the WRF route's observed start."""
    if value is not None:
        return str(value)
    from woof import correct_mode
    exact = str(physics_mode or "").strip().lower() == "exact" or correct_mode.STRICT
    return "prior" if exact else "default"


def observed_inputs(inputs, mesh: dict, start_time: str, source: str, *, observe=None):
    """The sea ice's start with an observed analysis (``--mpas-ocean-sea-ice-obs default|osisaf|nsidc``):
    ``(inputs, covered, receipt)``. ``default`` tries :data:`woof.ingest.sea_ice_obs.DEFAULT_CHAIN` in order and
    takes the first analysis that covers a cell; none (or no ocean cell poleward of
    :data:`woof.ingest.sea_ice_obs.ICE_POSSIBLE_LATITUDE`) leaves ``inputs`` as they are, the prior start, with a
    logged note and the receipt saying why.

    :func:`woof.ingest.sea_ice_obs.observed_sea_ice` on the ocean's cells (``latCell``/``lonCell``; each cell's
    width the regular hexagon's centre spacing of its ``areaCell``, ``sqrt(2 A / sqrt(3))``) at the ocean's
    ``config_start_time``: its fraction replaces ``inputs.fraction`` where it covers the cell (NaN: not covered,
    the atmosphere's ``xice`` stays), and its thickness ladder (:func:`woof.ingest.sea_ice_obs.thickness_ladder`:
    ``inputs``' own given thickness, the atmosphere's ``icedepth``, where finite and positive, else the
    hemisphere prior) is the start's thickness. ``covered`` (bool per ocean cell) says where the fraction is
    the analysis's. ``observe`` stands in for ``observed_sea_ice`` (tests)."""
    import dataclasses
    from datetime import datetime

    import cupy as cp

    from woof.ingest import sea_ice_obs as sio

    from . import seaice_start
    analyses = [c for c in OBSERVED_CHOICES if c not in NO_ANALYSIS]
    if source not in analyses:
        raise ValueError(f"the observed sea-ice start is one of {', '.join(analyses)}, not {source!r}")
    if observe is None:
        observe = sio.observed_sea_ice
    n = int(np.asarray(inputs.fraction).size)
    lat = np.degrees(cp.asnumpy(mesh["latCell"][:n]).astype(np.float64))
    lon = np.degrees(cp.asnumpy(mesh["lonCell"][:n]).astype(np.float64))
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    width = np.sqrt(2.0 * cp.asnumpy(mesh["areaCell"][:n]).astype(np.float64) / np.sqrt(3.0))
    when = datetime.strptime(str(start_time).strip()[:19].replace("T", "_"), "%Y-%m-%d_%H:%M:%S")
    before = np.asarray(inputs.fraction, dtype=np.float64).reshape(-1)
    defaulted = source == "default"
    iced_before = int((before >= inputs.min_area).sum())
    prior = {"cells": n, "cells_covered": 0, "iced_cells_before": iced_before, "iced_cells_after": iced_before,
             "by_default": True}
    if defaulted and not (np.abs(lat) >= sio.ICE_POSSIBLE_LATITUDE).any():
        return inputs, np.zeros(n, bool), {
            "analysis": f"none (default): no ocean cell poleward of {sio.ICE_POSSIBLE_LATITUDE:g} degrees", **prior}
    tried = []
    for choice in (sio.DEFAULT_CHAIN if defaulted else (source,)):
        obs = observe(when, lat, lon, cell_width_m=width, source=choice, source_thickness_m=inputs.thickness.given)
        fraction = np.asarray(obs.fraction, dtype=np.float64).reshape(-1)
        covered = np.isfinite(fraction)
        if covered.any() or not defaulted:
            break
        tried.append({"analysis": choice, "observed": dict(obs.receipt)})
    else:
        print(f"note: sea ice: no {' or '.join(sio.DEFAULT_CHAIN)} analysis covers the coupled sea ice's start "
              f"({when.isoformat()}); it starts from the atmosphere's xice, its thickness the atmosphere's icedepth "
              f"where positive, else the hemisphere prior ({sio.NORTH_PRIOR_M:g} m north, {sio.SOUTH_PRIOR_M:g} m "
              "south) (--mpas-ocean-sea-ice-obs prior silences this)", file=sys.stderr, flush=True)
        return inputs, covered, {"analysis": "none (default): no analysis covers the start", "tried": tried,
                                 "valid_time": when.isoformat(), **prior}
    source = choice
    frac = np.where(covered, np.clip(np.nan_to_num(fraction, nan=0.0), 0.0, 1.0), before)
    thickness = seaice_start.ThicknessSource(
        given=np.asarray(obs.thickness_m, dtype=np.float64).reshape(-1),
        name=f"{source} start: thickness_ladder ({inputs.thickness.name} where > 0, else the hemisphere prior)",
        default_north=inputs.thickness.default_north, default_south=inputs.thickness.default_south)
    receipt = {"analysis": source, "valid_time": when.isoformat(), "cells": n,
               "cells_covered": int(covered.sum()),
               "iced_cells_before": iced_before,
               "iced_cells_after": int((frac >= inputs.min_area).sum()),
               "observed": dict(obs.receipt)}
    if defaulted:
        receipt["by_default"] = True
        if tried:
            receipt["fell_back_from"] = tried
    return dataclasses.replace(inputs, fraction=frac, thickness=thickness), covered, receipt


def build_seaice(ocean, ocean_init, inputs, *, window_s: float, physics_mode: str | None, start_time: str,
                 lists: dict, dt: float | None = None, overrides: dict | None = None):
    """The coupled sea ice: pools on the ocean init's mesh, the named start at the ocean's surface, then
    ``ice_init_mct`` (:class:`.hybrid_seaice.HybridSeaIce`). Returns ``(ice, receipt)``."""
    import cupy as cp

    from woof import quirk_corrections as qc

    from . import seaice_start
    from .hybrid_seaice import HybridSeaIce
    step = float(dt) if dt else float(window_s)
    configs = seaice_start.seaice_configs(start_time=start_time, dt=step, overrides=overrides)
    if physics_mode is not None:
        configs[qc.MODE_KEY] = str(physics_mode)
    pools = seaice_start.build_pools(ocean_init, configs)
    o2x = cp.asnumpy(ocean.initial_o2x())
    sst_c = o2x[:, lists["o2x"].index("So_t")] - 273.15
    sss = o2x[:, lists["o2x"].index("So_s")]
    receipt = seaice_start.initialize(pools, configs, inputs, sst=sst_c, sss=sss)
    libm = "correctly-rounded" if qc.all_on(configs) else "host"
    ice = HybridSeaIce(pools=pools, configs=configs, x2i_fields=lists["x2i"], i2x_fields=lists["i2x"],
                       ice_cpl_dt=int(round(window_s)), sphere_radius=float(configs["mesh:sphere_radius"]),
                       metric_libm=libm)
    receipt.update({"dt": step, "metric_libm": libm, "thermodynamics": configs["config_thermodynamics_type"]})
    return ice, receipt


#: the ice's albedos in :data:`SW_SPLIT`'s band order
ICE_ALBEDOS = ("Si_avsdr", "Si_anidr", "Si_avsdf", "Si_anidf")
#: the atmosphere's Noah sea-ice inputs the coupled sea ice sets (MPAS's driver array -> the ice's export)
ICE_SURFACE = (("icedepth", "Si_ithick"), ("snowsi", "Si_snowh"), ("albsi", None))
#: the driver arrays the Noah sea ice only reads (bound to MPAS's own storage; never written back)
_READ_ONLY = ("t3d", "qv3d", "p8w3d", "dz8w", "sr_input", "rainncv", "raincv")
#: step B: the ice part's MPAS driver array, the ice's export it takes (E3SM's fluxes are positive down, MPAS's
#: up: the array is minus the field), and the books' name
ICE_FLUXES = (("hfx", "Faii_sen", "sen"), ("lh", "Faii_lat", "lat"), ("qfx", "Faii_evap", "evap"))
#: the ice surface's longwave emissivity (Icepack's ``emissivity``, column_therm_v842.cu: the ice's Faii_lwup is
#: ``-(emissivity sigma Si_t^4 + (1 - emissivity) lwdn)``), the ice part's ``emiss`` in the atmosphere
ICE_EMISSIVITY = 0.95
#: the books' bound on the ice-to-atmosphere exchange, relative to the absolute sum of what the ice sent: the
#: atmosphere's float32 words round the flux and the fraction once each (2 * 2**-24), with margin
ICE_TO_ATM_TOLERANCE = 2.0 ** -22


def ice_surface(i2x, lists: dict, mapper, n_atmosphere: int, ifrac=None) -> dict:
    """The atmosphere's Noah sea-ice inputs from the ice's export (user decision D3(a)): float32 arrays on the
    atmosphere's cells, MPAS's defaults (``options_from_MPAS``: albsi 0.65, snowsi 0.001 m, icedepth 3 m) off the
    coupled ocean; ``cells`` the coupled atmosphere cells and ``rest`` the others (both None: every cell coupled).

    Step B: ``has_ice`` (bool) the coupled cells where the export holds ice (``Si_ifrac > 0``), and there the ice
    part's ``hfx``, ``lh``, ``qfx`` (float32, minus :data:`ICE_FLUXES`' fields) and ``tsk`` (``Si_t``); with
    ``ifrac`` (the ocean cells' ``fractions_a`` ifrac, what the atmosphere's ``xice`` holds) ``sent_<q>`` (float64):
    what the ice sends the atmosphere per second, ``ifrac * Faii_*`` (E3SM's merge term), for the books."""
    import cupy as cp
    from woof.hex.mpasphys.seaice_v842 import options_from_MPAS
    d = options_from_MPAS(1.0, config_frac_seaice=True)
    defaults = {"albsi": d.seaice_albedo_default, "snowsi": d.seaice_snowdepth_min,
                "icedepth": d.seaice_thickness_default}
    col = lambda name: i2x[:, lists["i2x"].index(name)]  # noqa: E731
    albedo = col(ICE_ALBEDOS[0]) * SW_SPLIT[0][1]
    for name, (_, frac) in zip(ICE_ALBEDOS[1:], SW_SPLIT[1:]):
        albedo = albedo + col(name) * frac
    out = {}
    for key, name in ICE_SURFACE:
        value = albedo if name is None else col(name)
        if name is None:
            value = cp.where(value > 0.0, value, np.float64(defaults[key]))
        full = cp.full(int(n_atmosphere), np.float32(defaults[key]), dtype=cp.float32)
        mapper.to_atmosphere(value, full)
        out[key] = full
    has = cp.zeros(int(n_atmosphere), dtype=bool)
    mapper.to_atmosphere(col("Si_ifrac") > 0.0, has)
    out["has_ice"] = has
    for key, name, _ in ICE_FLUXES:
        full = cp.zeros(int(n_atmosphere), dtype=cp.float32)
        mapper.to_atmosphere(-col(name), full)
        out[key] = full
    full = cp.zeros(int(n_atmosphere), dtype=cp.float32)
    mapper.to_atmosphere(col("Si_t"), full)
    out["tsk"] = full
    if ifrac is not None:
        for _, name, q in ICE_FLUXES:
            full = cp.zeros(int(n_atmosphere), dtype=np.float64)
            mapper.to_atmosphere(col(name) * ifrac, full)
            out[f"sent_{q}"] = full
    out["cells"] = out["rest"] = None
    if not mapper.identity and int(np.asarray(mapper.ocean_cells).size) != int(n_atmosphere):
        # the coupled cells and the others, fixed by the mapper (no device read on the step path)
        cells = np.asarray(mapper.ocean_cells, dtype=np.int64)
        rest = np.ones(int(n_atmosphere), dtype=bool)
        rest[cells] = False
        out["cells"], out["rest"] = cp.asarray(cells), cp.asarray(np.nonzero(rest)[0])
    return out


def _launch_on(work: dict, cells, options, launch) -> None:
    """The Noah sea ice on ``cells`` alone: their columns gathered, run, scattered back (each column is its own)."""
    import cupy as cp
    sub = {k: cp.ascontiguousarray(v[cells] if v.ndim == 1 else v[:, cells]) for k, v in work.items()}
    launch(sub, options, module_state=None)
    for k, v in sub.items():
        if k in _READ_ONLY:
            continue
        if v.ndim == 1:
            work[k][cells] = v
        else:
            work[k][:, cells] = v


def new_ice_to_atmosphere(n_atmosphere: int) -> dict:
    """The slot's accumulators for :func:`.x1_budgets.ice_to_atmosphere_books` (float64 on the atmosphere's
    cells; zero)."""
    import cupy as cp
    acc = {f"{q}_{k}": cp.zeros(int(n_atmosphere), dtype=np.float64)
           for _, _, q in ICE_FLUXES for k in ("applied", "sent", "sent_abs", "unseen")}
    acc["seconds"] = 0.0
    return acc


def _ice_fluxes(work: dict, surface: dict, dt: float, books: dict | None,
                threshold: float = XICE_THRESHOLD) -> None:
    """Step B in the slot, after the Noah sea ice and before ``seaice_to_MPAS``: the ice's fluxes, skin temperature
    and emissivity as the ice part's where MPAS blends the cell as iced (``seaice_to_MPAS``'s test) and the ice
    holds ice; with ``books``, what the ice part now carries (read back from the arrays the blend reads, times
    the cell's ``xice`` and ``dt``), what the ice sent over the same cells and what it sent where MPAS sees open
    water."""
    import cupy as cp
    if "has_ice" not in surface:
        raise ValueError("the coupled sea ice's surface carries no fluxes for the atmosphere (ice_surface)")
    x = work["xice"]
    iced = (x >= np.float32(threshold)) & (x <= np.float32(1.0))
    on = iced & surface["has_ice"]
    for key, _, _ in ICE_FLUXES:
        work[key][...] = cp.where(on, surface[key], work[key])
    work["tsk"][...] = cp.where(on, surface["tsk"], work["tsk"])
    work["emiss"][...] = cp.where(on, np.float32(ICE_EMISSIVITY), work["emiss"])
    if books is None:
        return
    dt = float(dt)
    xf = x.astype(np.float64)
    for key, _, q in ICE_FLUXES:
        sent = surface[f"sent_{q}"]
        books[f"{q}_applied"] += cp.where(on, (xf * -work[key].astype(np.float64)) * dt, 0.0)
        books[f"{q}_sent"] += cp.where(on, sent * dt, 0.0)
        books[f"{q}_sent_abs"] += cp.where(on, cp.abs(sent) * dt, 0.0)
        books[f"{q}_unseen"] += cp.where(on, 0.0, sent * dt)
    books["seconds"] += dt


def launch_seaice_slot(call, surface: dict, books: dict | None = None):
    """``seaice_v842.launch_slot`` (MPAS ``driver_seaice``) with the coupled sea ice's thickness, snow and albedo
    on the coupled cells (:func:`ice_surface`): MPAS's ``seaice_from_MPAS``, then the Noah sea ice on the coupled
    cells with MPAS's read-the-input options (thickness 1, snow depth 1, albedo 2) and the ice's values, on the
    other cells with the run's own options, then the ice's own fluxes, skin temperature and emissivity over the
    ice (step B, :func:`_ice_fluxes`; ``books`` its accumulators, :func:`new_ice_to_atmosphere`), then
    ``seaice_to_MPAS``."""
    import cupy as cp
    from dataclasses import replace

    from woof.hex.mpasphys import seaice_v842 as s
    if not call.options["config_frac_seaice"]:
        raise ValueError("the coupled sea ice needs config_frac_seaice = .true. (its open-water fluxes are "
                         "MPAS's *_sea fields)")
    options = s.options_from_MPAS(call.dt, config_frac_seaice=True)
    p = call.pools
    diag, sfc, shared = p["diag_physics"], p["sfc_input"], p["seaice_shared"]
    work = s.seaice_from_MPAS(diag, sfc, shared, options, lsm_scheme=call.scheme,
                              microp_scheme=call.options["config_microp_scheme"],
                              convection_scheme=call.options["config_convection_scheme"])
    n = int(work["xice"].size)
    for key, _ in ICE_SURFACE:
        work[key][...] = surface[key]
    coupled = replace(options, seaice_albedo_opt=2, seaice_thickness_opt=1, seaice_snowdepth_opt=1)
    cells, rest = surface["cells"], surface.get("rest")
    if cells is None:
        s.launch_seaice_noah(work, coupled, module_state=None)
    else:
        if int(cells.size):
            _launch_on(work, cells, coupled, s.launch_seaice_noah)
        if int(rest.size):
            _launch_on(work, rest, options, s.launch_seaice_noah)
    _ice_fluxes(work, surface, call.dt, books, threshold=options.xice_threshold)
    state = p.get("seaice_module_state")
    if state is not None:
        # MPAS module_sf_noah_seaice.F:208-209: the last column the Noah sea ice ran, in the run's cell order
        iced = work["xice"] >= np.float32(options.xice_threshold)
        last = cp.max(cp.where(iced, cp.arange(n, dtype=cp.int32), cp.int32(-1)))
        state[0] = cp.where(last >= 0, last + 1, state[0]).astype(cp.int32)
        state[1] = cp.where(last >= 0, cp.int32(1), state[1]).astype(cp.int32)
    s.seaice_to_MPAS(work, diag, sfc, options, lsm_scheme=call.scheme, shared=shared)
    return work


def set_radiative_fractions(interval) -> None:
    """``ifrad = ifrac``, ``ofrad = ofrac`` in ``fractions_o`` (module docstring)."""
    fo = interval.vector("fractions_o")
    names = interval.lists["fractions_o"]
    fo[:, names.index("ifrad")] = fo[:, names.index("ifrac")]
    fo[:, names.index("ofrad")] = fo[:, names.index("ofrac")]


def ice_snapshot(ice) -> dict:
    """The coupled sea ice's whole state on the host, word for word (a restart's sea ice;
    :func:`.hex_atmosphere.ocean_snapshot`'s pattern)."""
    import cupy as cp
    pools = {}
    for pool, fields in ice.pools.items():
        if not isinstance(fields, dict):
            continue
        out = {}
        for name, value in fields.items():
            if value is None or isinstance(value, (str, int, float, np.integer, np.floating, bool)):
                out[name] = value
            elif isinstance(value, np.ndarray):
                out[name] = value.copy()
            elif isinstance(value, cp.ndarray):
                out[name] = cp.asnumpy(value)
        pools[pool] = out
    c = ice.clock
    return {"pools": pools, "clock": (int(c.start), int(c.now), int(c.step), str(c.calendar)),
            "first": bool(ice.first), "windows": int(ice.windows), "i2x": cp.asnumpy(ice._i2x),
            "conservation": None if ice.conservation is None else ice.conservation.state()}


def ice_restore_check(ice, saved: dict) -> None:
    """Refuse an :func:`ice_snapshot` that does not fit this run's sea ice, writing nothing (so a caller can
    check it before restoring anything else)."""
    import cupy as cp
    start, _now, step, calendar = saved["clock"]
    kept = saved.get("conservation")
    if (kept is None) != (ice.conservation is None):
        raise ValueError("sea-ice restart: the conservation check is on in one of the checkpoint and the run and "
                         "not in the other")
    if kept is not None and kept.get("summation") != ice.conservation.summation:
        raise ValueError(f"sea-ice restart: the conservation check sums {kept.get('summation')!r}, this run's "
                         f"{ice.conservation.summation!r}")
    if kept is not None and set(kept.get("values", ())) != set(ice.conservation.values):
        raise ValueError("sea-ice restart: the conservation check's words differ from this run's")
    if (int(ice.clock.start), int(ice.clock.step), str(ice.clock.calendar)) != (start, step, calendar):
        raise ValueError("sea-ice restart: the clock's start, step or calendar differs from this run's")
    for pool, fields in saved["pools"].items():
        if pool not in ice.pools:
            raise ValueError(f"sea-ice restart: the checkpoint has pool {pool!r}, this run's sea ice has none")
        live = ice.pools[pool]
        for name, value in fields.items():
            cur = live.get(name)
            if isinstance(value, np.ndarray) != isinstance(cur, (np.ndarray, cp.ndarray)):
                raise ValueError(f"sea-ice restart: {pool}/{name} is an array in one of the checkpoint and the "
                                 "run and not in the other")
            if isinstance(value, np.ndarray) and (cur.shape != value.shape or cur.dtype != value.dtype):
                raise ValueError(f"sea-ice restart: {pool}/{name} is {value.shape} {value.dtype}, the run's "
                                 f"{cur.shape} {cur.dtype}")


def ice_restore(ice, saved: dict) -> None:
    """Put an :func:`ice_snapshot` back, in place. Everything is checked (:func:`ice_restore_check`) before
    anything is written, so a refused restore leaves the run as it was."""
    import cupy as cp
    ice_restore_check(ice, saved)
    now = saved["clock"][1]
    kept = saved.get("conservation")
    for pool, fields in saved["pools"].items():
        live = ice.pools[pool]
        for name, value in fields.items():
            cur = live.get(name)
            if isinstance(cur, cp.ndarray) and isinstance(value, np.ndarray):
                cur[...] = cp.asarray(value)
            elif isinstance(cur, np.ndarray) and isinstance(value, np.ndarray):
                cur[...] = value
            else:
                live[name] = value
    ice.clock.now = int(now)
    ice.first = bool(saved["first"])
    ice.windows = int(saved["windows"])
    ice._i2x_vector[...] = cp.asarray(saved["i2x"])
    ice._i2x = cp.array(ice._i2x_vector, copy=True)
    if kept is not None:
        ice.conservation.restore(kept)


# ---------------------------------------------------------------------------------------------- the books


def _fractions(fr, names, ki: str, ko: str):
    """``pom_fractions``: the pair normalised by its sum where the sum is nonzero."""
    import cupy as cp
    i = fr[:, names.index(ki)].copy()
    a = fr[:, names.index(ko)].copy()
    s = i + a
    nz = s != 0.0
    safe = cp.where(nz, s, 1.0)
    return cp.where(nz, i / safe, i), cp.where(nz, a / safe, a)


def expected_exchange(plan, *, a2x, i2x, xao, r2x, fractions, lists: dict, flux_epbalfact: float,
                      fields) -> dict:
    """``prep_ocn_merge``'s x2o for ``fields`` (each one of E3SM's merge's explicit fields or its generic
    merge), in the kernel's order (``prep_ocn_merge_e3sm.cu``), one IEEE operation per array operation (no
    contraction), from the vectors the merge read. Returns field -> (n,) float64."""
    import cupy as cp
    fo = lists["fractions_o"]
    ifrac, afrac = _fractions(fractions, fo, "ifrac", "ofrac")
    ifracr, afracr = _fractions(fractions, fo, "ifrad", "ofrad")
    del ifracr
    A, I, X = (lambda name, v=v, names=lists[k]: v[:, names.index(name)]
               for k, v in (("a2x", a2x), ("i2x", i2x), ("xao", xao)))
    x2o = tuple(lists["x2o"])
    sources = {0: a2x, 1: i2x, 2: r2x, 4: xao}
    out = {}
    eb = np.float64(flux_epbalfact)
    for field in fields:
        if field == "Foxx_swnet":
            v1 = A("Faxa_swvdr") * (1.0 - X("So_avsdr"))
            v2 = A("Faxa_swvdf") * (1.0 - X("So_avsdf"))
            fswabsv = v1 + v2
            i1 = A("Faxa_swndr") * (1.0 - X("So_anidr"))
            i2 = A("Faxa_swndf") * (1.0 - X("So_anidf"))
            fswabsi = i1 + i2
            t = (fswabsv + fswabsi) * afracr
            out[field] = t + I("Fioi_swpen") * ifrac
            continue
        if field in ("Faxa_snow", "Faxa_rain"):
            stem = field[len("Faxa_"):]
            c = A(f"Faxa_{stem}c") * afrac
            l = A(f"Faxa_{stem}l") * afrac  # noqa: E741
            out[field] = (c + l) * eb
            continue
        ko = x2o.index(field)
        o = cp.zeros(a2x.shape[0], dtype=np.float64)
        for code, k, to in plan.copies:
            if to == ko:
                if code not in sources:
                    raise ValueError(f"expected_exchange: {field} is copied from source {code}, which the books "
                                     "do not carry (a2x, i2x, r2x, xao)")
                o = sources[code][:, k].copy()
        for indx, merge, src in ((plan.iindx, plan.imerge, i2x), (plan.aindx, plan.amerge, a2x),
                                 (plan.xindx, plan.xmerge, xao)):
            if indx[ko] >= 0:
                w = ifrac if src is i2x else afrac
                term = src[:, indx[ko]] * w
                o = o + term if merge[ko] else term
        out[field] = o
    return out


__all__ = ["DIVERGENCES", "ICE_ALBEDOS", "ICE_EMISSIVITY", "ICE_EXPORT_ORDER", "ICE_FLUXES", "ICE_SURFACE",
           "ICE_TO_ATM_TOLERANCE", "OBSERVED_CHOICES", "SEA_ICE", "SW_SPLIT", "XICE_THRESHOLD", "build_inputs",
           "build_seaice", "expected_exchange", "export", "ice_restore", "ice_snapshot", "ice_surface",
           "launch_seaice_slot", "new_ice_to_atmosphere", "observed_inputs",
           "override_increments", "set_radiative_fractions", "step_fields"]
