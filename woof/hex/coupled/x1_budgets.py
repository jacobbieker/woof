"""Per-window books for ``--ocean-mode mpas-ocean`` (X1), opt-in: the X1 checks and E3SM's budget tables.

A thin layer over :mod:`woof.hex.coupled.seq_diag_e3sm` (every sum there is
fixed-order double-double on the device, the same words on CUDA, Metal and
the host). Each coupling window is held to:

- the exchange is word for word (:func:`.seq_diag_e3sm.check_exchange`): the
  atmosphere's window-mean export on its own cells, gathered through the copy
  mapper, is x2o's column cell for cell, and their area integrals are equal;
  and the ocean's forcing pool holds that column after its import
  (:func:`forcing_mismatches`);
- heat (:func:`.seq_diag_e3sm.check_ocean_window`): the change of
  ``rho_sw cp_sw sum(A T h)`` equals the imported heat
  (:func:`.seq_diag_e3sm.x2o_window_imports`) plus the heat MPAS-Ocean
  attaches to the water it takes in (``water_heat``) plus the absorbed
  shortwave that leaves below the bottom (``other_heat``, minus), both from
  :meth:`.hybrid_ocean.HybridOcean.track_heat_terms`;
- volume: the change of ``sum(A h)`` equals the imported water over
  ``rho_sw``; salt: ``sum(A S h)`` does not change (relative to the content);
- with the ocean's frazil on (X3, ``config_use_frazil_ice_formation``, the coupled sea ice only): its heat,
  water and salt (:attr:`.hybrid_ocean.HybridOcean.frazil_heat` and the like, each step's applied frazil
  tendencies) are in the heat, volume and salt books (``ocean_frazil_j``, ``ocean_frazil_m3``,
  ``ocean_frazil_salt``);
- the routed land runoff (X3-b, :mod:`.runoff_map`): what the land sent equals
  what x2o's ``Foxx_rofl`` gave the ocean, within :data:`TOLERANCE`.
- with the coupled sea ice (X3), the ice's own books (:func:`ice_books`): MPAS-Seaice v8.4.2's
  conservation-check member (:mod:`woof.hex.mpas_seaice.conservation_check_v842`, its output each
  window): the ice's energy, mass and salt change against what came in; mass and salt as the ocean's.
  Energy: in the corrected mode (the member's double-double sums) with the energy the vertical
  thermodynamics leaves unclosed counted (WOOF's read-only row ``woofUnclosedEnergy``), as the ocean's heat:
  within :data:`TOLERANCE` of the change or :data:`CONTENT_TOLERANCE` of the content; in the exact mode
  (v8.4.2's words alone) within :data:`ICE_ENERGY_CONTENT_TOLERANCE` of its content, or, with the ocean's
  frazil, reported and not gated;
- with the coupled sea ice's fluxes into the atmosphere (step B, the sea-ice slot hooked): the heat and water
  the atmosphere took over the ice since the last window equal what the ice sent (``ifrac * Faii_*``) over the
  same cells and steps, within MPAS's float32 rounding (:func:`ice_to_atmosphere_books`); what the
  ice sent where MPAS's threshold leaves open water is in the book (``ice_unseen_*``), not gated.

The gate (:func:`check`): heat and volume within :data:`TOLERANCE` (1e-12)
relative to the window's change, salt within 1e-12 relative to the content.
Where the change-relative bound is out of reach of the ocean's own r8 rounding
(a window whose change is tiny next to the content it is the difference of),
a window passes only if its error relative to the content is within
:data:`CONTENT_TOLERANCE`, and the book says so (``gate: content``); both
numbers are always in the book.

:class:`BudgetTables` runs E3SM v3.2.0's ``seq_diag_mct`` (ocean, atmosphere,
sea ice) once per window in ``cime_comp_mod``'s order and returns the coupler
log's tables (written into the books).
"""
from __future__ import annotations

import numpy as np

from . import seq_diag_e3sm as sd

#: the books' tolerance relative to a window's change (heat, volume) or to the content (salt)
TOLERANCE = sd.CONSERVATION_RTOL
#: relative to the content, for a window whose change-relative error is past :data:`TOLERANCE`: a few
#: units of r8 rounding of the content (the ocean model rounds each ``T h`` word at 1.1e-16 of itself)
CONTENT_TOLERANCE = 1.0e-15
#: the atmosphere's received fluxes seq_diag_atm_mct reads (E3SM's x2a names)
X2A_FIELDS = ("Faxx_lwup", "Faxx_lat", "Faxx_sen", "Faxx_evap", "Faoo_h2otemp")
#: the ocean's forcing arrays and the x2o column each holds after the import
IMPORTED = (("shortWaveHeatFlux", "Foxx_swnet"), ("latentHeatFlux", "Foxx_lat"), ("sensibleHeatFlux", "Foxx_sen"),
            ("longWaveHeatFluxUp", "Foxx_lwup"), ("longWaveHeatFluxDown", "Faxa_lwdn"),
            ("evaporationFlux", "Foxx_evap"), ("rainFlux", "Faxa_rain"), ("windStressZonal", "Foxx_taux"),
            ("windStressMeridional", "Foxx_tauy"), ("atmosphericPressure", "Sa_pslv"), ("snowFlux", "Faxa_snow"),
            ("riverRunoffFlux", "Foxx_rofl"))
#: with the coupled sea ice (X3-a): its heat, fresh water and salt into the ocean
IMPORTED_ICE = (("seaIceHeatFlux", "Fioi_melth"), ("seaIceFreshWaterFlux", "Fioi_meltw"),
                ("seaIceSalinityFlux", "Fioi_salt"))


def _geometry(ocean):
    m = ocean.pools["mesh"]
    n = int(m["nCellsSolve"])
    return n, m["areaCell"][:n], m["maxLevelCell"][:n]


def window_state(ocean) -> dict:
    """The ocean's thickness, temperature and salinity on its solve cells, copied (a window's start or end)."""
    n, _, _ = _geometry(ocean)
    t = ocean.pools["tracers"]
    it, isal = int(t["index_temperature"]) - 1, int(t["index_salinity"]) - 1
    tr = t["activeTracers"]
    return {"h": ocean.pools["state"]["layerThickness"][:n].copy(), "t": tr[:n, :, it].copy(),
            "s": tr[:n, :, isal].copy()}


def forcing_mismatches(x2o, lists: dict, ocean, imported=IMPORTED) -> dict:
    """The ocean's forcing arrays that do not hold x2o's column after the import (field -> cells). An array
    the ocean does not hold (None) is a mismatch of every cell: nothing may go unchecked."""
    import cupy as cp
    names = list(lists["x2o"])
    f = ocean.pools["forcing"]
    n = int(ocean.n_cells_solve)
    bad = {}
    for array, xname in imported:
        if f.get(array) is None:
            bad[f"forcing:{array}"] = n
            continue
        want = x2o[:, names.index(xname)]
        if xname == "Foxx_swnet":
            want = cp.maximum(want, 0.0)
        differ = int(cp.sum(f[array][:n] != want))
        if differ:
            bad[f"forcing:{array}"] = differ
    return bad


#: with the coupled sea ice, the ice's merged terms the exchange also holds word for word (the expected side
#: is E3SM's merge recomputed, :func:`.seaice_coupled.expected_exchange`)
ICE_EXCHANGE_FIELDS = ("Fioi_melth", "Fioi_meltw", "Fioi_salt")
#: every field an ice run's exchange holds
ICE_BOOK_FIELDS = sd.EXCHANGE_FIELDS + ICE_EXCHANGE_FIELDS


#: the exact mode's sea-ice energy bound (v8.4.2's words alone; the corrected mode counts the unclosed energy
#: and gates as the ocean's heat), relative to its content: v8.4.2's conservation-check member does not close the
#: energy to rounding because BL99's temperature solve stops at |dTsf| < 5e-4 K and holds the column's energy
#: only to 0.9 * ferrmax (9e-4 W/m2); measured 2e-14 .. 5e-12 of the content over the X3 test's windows (BL99, 1 h). Mass and salt
#: are held to :data:`TOLERANCE` of the change or :data:`CONTENT_TOLERANCE` of the content, as the ocean.
ICE_ENERGY_CONTENT_TOLERANCE = 1.0e-10
#: the sea ice's own books (:mod:`woof.hex.mpas_seaice.conservation_check_v842`): quantity -> its Registry
#: (final content, change, net flux, absolute error) words
ICE_BOOK_WORDS = {"energy": ("finalEnergy", "energyChange", "netEnergyFlux", "absoluteEnergyError"),
                  "mass": ("finalMass", "massChange", "netMassFlux", "absoluteMassError"),
                  "salt": ("finalSalt", "saltChange", "netSaltFlux", "absoluteSaltError")}


def ice_books(report: dict) -> dict:
    """The sea ice's window from its conservation-check member (the member's output each window): per
    quantity the content, change, what came in (``netFlux * config_dt``) and the member's absolute error,
    that error relative to the change (``ice_<q>_rel``) and to the content (``ice_<q>_rel_content``), and
    the member's own words (``ice_conservation``). With the member's WOOF energy words (the corrected mode):
    the energy the vertical thermodynamics left unclosed (``ice_energy_unclosed``) and the error once it is
    counted, relative to the change and the content (``ice_energy_closed_rel``,
    ``ice_energy_closed_rel_content``). Where the member leaves its frazil rows out but WOOF keeps
    them (``woof_frazil``, :attr:`~woof.hex.mpas_seaice.conservation_check_v842.ConservationCheck.woof_frazil`)
    the frazil's mass and salt are added to what came in (``ice_frazil_mass``, ``ice_frazil_salt``)."""
    out = {"ice_conservation": report}
    frazil = report.get("woofFrazil") or {}
    for q, (final, change, _net, error) in ICE_BOOK_WORDS.items():
        r = report[q]
        came_in, missing = r[change] + r[error], r[error]
        if q in frazil:
            # the ocean's frazil the ice grew where the member books none (BL99): WOOF's frazil rows
            out[f"ice_frazil_{q}"] = frazil[q]
            came_in, missing = came_in + frazil[q], missing + frazil[q]
        out[f"ice_{q}"] = r[final]
        out[f"ice_d{q}"] = r[change]
        out[f"ice_{q}_in"] = came_in
        out[f"ice_{q}_rel"] = sd.relative_error(came_in, r[change])
        out[f"ice_{q}_rel_content"] = abs(missing) / abs(r[final]) if r[final] else abs(missing)
    e = report["energy"]
    if "woofAbsoluteEnergyError" in e:
        closed = e["woofAbsoluteEnergyError"]
        out["ice_energy_unclosed"] = e["woofUnclosedEnergy"]
        out["ice_energy_closed_rel"] = sd.relative_error(e["energyChange"] + closed, e["energyChange"])
        out["ice_energy_closed_rel_content"] = abs(closed) / abs(e["finalEnergy"]) if e["finalEnergy"] else abs(closed)
    return out


def window_books(*, atm_export: dict, atm_cells, x2o, lists: dict, ocean, start: dict, window_s: float,
                 runoff=None, sea_ice: bool = False, ice_conservation: dict | None = None) -> dict:
    """One window's books (plain numbers, JSON-ready). ``atm_export``: x2o field name -> the atmosphere's
    window mean on its own cells; ``atm_cells``: the copy mapper's ocean -> atmosphere cells; ``start``:
    :func:`window_state` at the window's start (the ocean must track its heat terms); ``runoff``: the routed
    land runoff, ``(kg/m2 per source over the window, the sources' areas)`` (:mod:`.runoff_map`), or None:
    what left the land against what x2o's ``Foxx_rofl`` gave the ocean (``runoff_rel``). ``sea_ice``: the
    coupled sea ice's run (X3-a): its forcing arrays are checked too and the salt it gives the ocean
    (``Fioi_salt``, which MPAS-Ocean takes as its salinity flux with ``sflux_factor`` 1) is the salt's import."""
    import cupy as cp
    from woof.hex.mpas_ocean.tend_tracer_v842 import CP_SW
    n, area, mlc = _geometry(ocean)
    n_atm = int(next(iter(atm_export.values())).shape[0])
    # the coupler's domain area on both sides (a copy mapper maps one domain's cells)
    atm_area = cp.zeros(n_atm, dtype=np.float64)
    atm_area[cp.asarray(atm_cells)] = area
    fields = sd.EXCHANGE_FIELDS + (ICE_EXCHANGE_FIELDS if sea_ice else ())
    exchange = sd.check_exchange(atm_export, x2o, lists["x2o"], atm_area=atm_area, ocn_area=area,
                                 atm_cells=atm_cells, fields=fields)
    imported = IMPORTED + (IMPORTED_ICE if sea_ice else ())
    forcing = forcing_mismatches(x2o, lists, ocean, imported)
    salt_in = (x2o[:, list(lists["x2o"]).index("Fioi_salt")] * float(window_s)) if sea_ice else None
    heat, water = sd.x2o_window_imports(x2o, lists["x2o"], float(window_s))
    end = window_state(ocean)
    rho = float(ocean.configs.get("config_density0", 1026.0))
    frazil_heat = getattr(ocean, "frazil_heat", None)
    if frazil_heat is not None and not sea_ice:
        raise AssertionError("mpas-ocean books: the ocean made frazil, but no sea ice takes it")
    report = sd.check_ocean_window(sd.OceanWindow(
        seconds=float(window_s), area=area, max_level_cell=mlc, thickness_start=start["h"], thickness_end=end["h"],
        temperature_start=start["t"], temperature_end=end["t"], salinity_start=start["s"], salinity_end=end["s"],
        imported_heat=heat, imported_water=water, water_heat=ocean.water_heat, other_heat=ocean.bottom_heat,
        rho_sw=rho, cp_sw=float(CP_SW), imported_salt=salt_in, frazil_heat=frazil_heat,
        frazil_volume=getattr(ocean, "frazil_thickness", None), frazil_salt=getattr(ocean, "frazil_salt", None)))
    water_heat = sd.area_integral(ocean.water_heat, area)
    bottom_heat = sd.area_integral(ocean.bottom_heat, area)
    frazil = {}
    if frazil_heat is not None:
        # the ocean's frazil (X3): the latent heat it left in the water, the water and salt it took (what the
        # ocean's export hands the sea ice as Fioo_frazil / Fioo_q at the window's end)
        frazil = {"ocean_frazil_j": sd.area_integral(frazil_heat, area),
                  "ocean_frazil_m3": sd.area_integral(ocean.frazil_thickness, area),
                  "ocean_frazil_salt": sd.area_integral(ocean.frazil_salt, area)}
    routed = {}
    if runoff is not None:
        land_runoff, source_area = runoff
        land = sd.area_integral(land_runoff, source_area)
        rofl = x2o[:, list(lists["x2o"]).index("Foxx_rofl")] * float(window_s)
        sea = sd.area_integral(rofl, area)
        routed = {"runoff_land_kg": land, "runoff_ocean_kg": sea, "runoff_rel": sd.relative_error(land, sea)}
    return {**routed, **frazil,
        "exchange_exact": bool(exchange.exact and not forcing and not exchange.missing(fields)),
        "exchange_words_differ": {k: v for k, v in exchange.words_differ.items() if v},
        "exchange_rel": max(exchange.rel.values(), default=0.0), "forcing_mismatches": forcing,
        "exchange_fields": sorted(exchange.atm), "forcing_fields": [array for array, _ in imported],
        "heat_content_j": report.heat_content, "dheat_j": report.heat_change,
        "heat_in_j": report.heat_imported, "heat_imported_j": sd.area_integral(heat, area),
        "heat_water_j": water_heat, "heat_below_bottom_j": bottom_heat,
        "heat_rel": report.heat_rel_error, "heat_rel_content": report.heat_rel_to_content,
        "volume_m3": report.volume, "dvolume_m3": report.volume_change, "volume_in_m3": report.volume_imported,
        "volume_rel": report.volume_rel_error, "volume_rel_content": report.volume_rel_to_content,
        "salt": report.salt_content, "dsalt": report.salt_change, "salt_rel_content": report.salt_rel_error,
        "salt_in": report.salt_imported, **({"sea_ice": True} if sea_ice else {}),
        **({} if ice_conservation is None else ice_books(ice_conservation)),
    }


def gate(book: dict, *, tolerance: float = TOLERANCE, content_tolerance: float = CONTENT_TOLERANCE) -> str:
    """Which bound the window passes: ``change`` (heat and volume within ``tolerance`` of the change) or
    ``content`` (past it, but within ``content_tolerance`` of the content); raises when neither holds, when
    the exchange is not word for word or did not compare every field of
    :data:`.seq_diag_e3sm.EXCHANGE_FIELDS` (and :data:`ICE_EXCHANGE_FIELDS` with the sea ice), or when salt moved past ``tolerance`` of its content."""
    if not book["exchange_exact"]:
        raise AssertionError(f"mpas-ocean books: the exchange is not word for word: "
                             f"{book['exchange_words_differ']} {book['forcing_mismatches']}")
    compared = sorted(book.get("exchange_fields", ()))
    expected = sorted(sd.EXCHANGE_FIELDS + (ICE_EXCHANGE_FIELDS if book.get("sea_ice") else ()))
    if compared != expected:
        raise AssertionError(f"mpas-ocean books: the exchange compared {compared}, not the expected {expected}")
    if "runoff_rel" in book and not abs(book["runoff_rel"]) <= tolerance:
        raise AssertionError(f"mpas-ocean books: the routed runoff the ocean received is off by "
                             f"{book['runoff_rel']:.3e} of what the land sent (bound {tolerance:g})")
    if not abs(book["salt_rel_content"]) <= tolerance:
        raise AssertionError(f"mpas-ocean books: salt moved {book['salt_rel_content']:.3e} of its content "
                             f"(bound {tolerance:g})")
    if "ice_conservation" in book:
        _ice_gate(book, tolerance, content_tolerance)
    if "ice_to_atm_seconds" in book:
        _ice_to_atm_gate(book)
    if all(abs(book[k]) <= tolerance for k in ("heat_rel", "volume_rel")):
        return "change"
    for key in ("heat", "volume"):
        if not (abs(book[f"{key}_rel"]) <= tolerance or abs(book[f"{key}_rel_content"]) <= content_tolerance):
            raise AssertionError(f"mpas-ocean books: {key} is off by {book[f'{key}_rel']:.3e} of the change and "
                                 f"{book[f'{key}_rel_content']:.3e} of the content (bounds {tolerance:g}, "
                                 f"{content_tolerance:g})")
    return "content"


def _ice_gate(book: dict, tolerance: float, content_tolerance: float) -> None:
    """The sea ice's own books (:func:`ice_books`): mass and salt within ``tolerance`` of the change or
    ``content_tolerance`` of the content. Energy, with the unclosed energy counted (the corrected mode's
    books), the same; else (the exact mode's) within :data:`ICE_ENERGY_CONTENT_TOLERANCE` of the content, or,
    with the ocean's frazil (``ocean_frazil_j`` in the book), reported and not gated: v8.4.2's words count no
    energy BL99 and its profile resets leave unclosed, and a supercooled start's deposition onto thin snow leaves
    3e-8 of the content. The energy's bound goes into the book (``ice_energy_gate``: ``change``, ``content``,
    ``member`` or ``reported``)."""
    for q in ("mass", "salt"):
        if not (abs(book[f"ice_{q}_rel"]) <= tolerance or abs(book[f"ice_{q}_rel_content"]) <= content_tolerance):
            raise AssertionError(f"mpas-ocean books: the sea ice's {q} is off by {book[f'ice_{q}_rel']:.3e} of the "
                                 f"change and {book[f'ice_{q}_rel_content']:.3e} of the content (bounds "
                                 f"{tolerance:g}, {content_tolerance:g})")
    if "ice_energy_closed_rel" in book:
        rel, rel_content = book["ice_energy_closed_rel"], book["ice_energy_closed_rel_content"]
        if abs(rel) <= tolerance:
            book["ice_energy_gate"] = "change"
        elif abs(rel_content) <= content_tolerance:
            book["ice_energy_gate"] = "content"
        else:
            raise AssertionError(f"mpas-ocean books: the sea ice's energy, its unclosed energy counted, is off by "
                                 f"{rel:.3e} of the change and {rel_content:.3e} of the content (bounds "
                                 f"{tolerance:g}, {content_tolerance:g})")
        return
    if "ocean_frazil_j" in book:
        book["ice_energy_gate"] = "reported"
        return
    if not abs(book["ice_energy_rel_content"]) <= ICE_ENERGY_CONTENT_TOLERANCE:
        raise AssertionError(f"mpas-ocean books: the sea ice's energy is off by {book['ice_energy_rel_content']:.3e} "
                             f"of its content (bound {ICE_ENERGY_CONTENT_TOLERANCE:g})")
    book["ice_energy_gate"] = "member"


def ice_to_atmosphere_books(books: dict, mapper, area) -> dict:
    """The ice's fluxes into the atmosphere since the books' last window (plain numbers): per quantity (``sen``,
    ``lat`` in J, ``evap`` in kg; E3SM's sign, positive into the surface) the area integral of what the
    atmosphere's slot applied over the ice (``ice_to_atm_<q>``), of what the ice sent over the same cells and
    steps (``ice_sent_<q>``), their difference relative to the absolute sum of what was sent
    (``ice_to_atm_<q>_rel``), and what the ice sent where MPAS sees open water (``ice_unseen_<q>``: below MPAS's
    sea-ice threshold); ``ice_to_atm_seconds`` the slot's seconds summed. ``area`` the ocean cells' areas."""
    from .seaice_coupled import ICE_FLUXES
    integral = lambda v: sd.area_integral(mapper.to_ocean(v), area)  # noqa: E731
    out = {"ice_to_atm_seconds": float(books["seconds"])}
    for _, _, q in ICE_FLUXES:
        applied, sent = integral(books[f"{q}_applied"]), integral(books[f"{q}_sent"])
        scale = integral(books[f"{q}_sent_abs"])
        out[f"ice_to_atm_{q}"] = applied
        out[f"ice_sent_{q}"] = sent
        out[f"ice_to_atm_{q}_rel"] = abs(applied - sent) / scale if scale else abs(applied - sent)
        out[f"ice_unseen_{q}"] = integral(books[f"{q}_unseen"])
    return out


def _ice_to_atm_gate(book: dict) -> None:
    """Step B's books (:func:`ice_to_atmosphere_books`): the heat and water the atmosphere took
    from the ice over the ice equal what the ice sent over the same cells and steps, within
    :data:`.seaice_coupled.ICE_TO_ATM_TOLERANCE` of the absolute sum sent (MPAS's float32 words)."""
    from .seaice_coupled import ICE_FLUXES, ICE_TO_ATM_TOLERANCE
    for _, _, q in ICE_FLUXES:
        rel = book[f"ice_to_atm_{q}_rel"]
        if not abs(rel) <= ICE_TO_ATM_TOLERANCE:
            raise AssertionError(f"mpas-ocean books: the atmosphere took {book[f'ice_to_atm_{q}']:.17g} of the sea "
                                 f"ice's {q}, the ice sent {book[f'ice_sent_{q}']:.17g} ({rel:.3e} of what it sent; "
                                 f"bound {ICE_TO_ATM_TOLERANCE:g})")


def check(book: dict, **bounds) -> None:
    """Refuse a window whose books do not close (:func:`gate`); the bound it passed goes into the book."""
    book["gate"] = gate(book, **bounds)


class BudgetTables:
    """E3SM v3.2.0's coupler budgets (``seq_diag_mct``) over the coupled run, one coupler step per window.

    ``levels``: the print levels (``budget_inst``, ``budget_daily``, ... as :meth:`.SeqDiag.print`'s
    keywords; default the window's net table and the daily per-component one)."""

    def __init__(self, lists: dict, *, levels: dict | None = None):
        self.lists = lists
        self.levels = dict(inst=1, daily=2) if levels is None else dict(levels)
        self.diag = sd.SeqDiag(samegrid_al=True)

    def _x2a(self, xao, o2x, ice=None):
        """The atmosphere's x2a for the budget: under flux path B the atmosphere's own surface fluxes (xao's
        words, its ocean fraction 1) and the ocean's ``Faoo_h2otemp``. With the coupled sea ice (step B, ``ice``
        the ``(i2x, fractions_a)`` the atmosphere took over the window) ``prep_atm_merge``'s fluxes, in its order:
        ``0 + Faii * ifrac`` where ``ifrac > 0``, then ``+ Faox * ofrac`` where ``ofrac > 0``."""
        import cupy as cp
        xf, of = list(self.lists["xao"]), list(self.lists["o2x"])
        names = ("Faox_lwup", "Faox_lat", "Faox_sen", "Faox_evap")
        cols = [xao[:, xf.index(name)] for name in names]
        if ice is not None:
            i2x, frac = ice
            fi, fa = list(self.lists["i2x"]), list(self.lists["fractions_a"])
            fraci, fraco = frac[:, fa.index("ifrac")], frac[:, fa.index("ofrac")]
            merged = []
            for name, x in zip(names, cols):
                m = cp.zeros_like(x)
                m = cp.where(fraci > 0.0, m + i2x[:, fi.index("Faii_" + name[len("Faox_"):])] * fraci, m)
                merged.append(cp.where(fraco > 0.0, m + x * fraco, m))
            cols = merged
        return cp.ascontiguousarray(cp.stack(cols + [o2x[:, of.index("Faoo_h2otemp")]], axis=1))

    def window(self, clock, interval, *, a2x, x2o, i2x, atm_ice=None) -> str:
        """The window's budgets in ``cime_comp_mod``'s order at ``clock`` ((yr, mon, day, tod), the window's
        end), from the interval's vectors after the window; returns the print's text. ``atm_ice``: with the
        coupled sea ice, the ``(i2x, fractions_a)`` the atmosphere took over the window (its start's): the
        atmosphere's table weighs by those fractions and its x2a is ``prep_atm_merge``'s (:meth:`_x2a`)."""
        L, v = self.lists, interval.vector
        dom = v("dom")
        frac_a = v("fractions_a") if atm_ice is None else atm_ice[1]
        common_o = dict(dom=dom, dom_fields=L["dom"], frac=v("fractions_o"), frac_fields=L["fractions_o"])
        common_i = dict(dom=dom, dom_fields=L["dom"], frac=v("fractions_i"), frac_fields=L["fractions_i"])
        return self.diag.coupler_step(
            clock,
            ocn=dict(**common_o, o2x=v("o2x"), o2x_fields=L["o2x"], x2o=x2o, x2o_fields=L["x2o"],
                     xao=v("xao"), xao_fields=L["xao"]),
            ice_x2i=dict(**common_i, x2i=v("x2i"), x2i_fields=L["x2i"]),
            atm=dict(dom=dom, dom_fields=L["dom"], frac=frac_a, frac_fields=L["fractions_a"],
                     a2x=a2x, a2x_fields=L["a2x"], x2a=self._x2a(v("xao"), v("o2x"), atm_ice), x2a_fields=X2A_FIELDS),
            ice_i2x=dict(**common_i, i2x=i2x, i2x_fields=L["i2x"]),
            levels=self.levels)


def clock_of(time_stamp: str) -> tuple[int, int, int, int]:
    """'YYYY-MM-DD_hh:mm:ss' -> (yr, mon, day, tod seconds)."""
    date, time = str(time_stamp).strip().split("_")
    yr, mon, day = (int(x) for x in date.split("-"))
    hh, mm, ss = (int(x) for x in time.split(":"))
    return yr, mon, day, hh * 3600 + mm * 60 + ss


__all__ = ["BudgetTables", "CONTENT_TOLERANCE", "IMPORTED", "TOLERANCE", "check", "clock_of", "forcing_mismatches",
           "gate", "ice_to_atmosphere_books", "window_books", "window_state", "X2A_FIELDS"]
