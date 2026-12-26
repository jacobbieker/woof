"""Opt-in crown fire for the coupled SFIRE fire model (a woof extension; non-WRF).

WRF has no canopy fire. WRF 4.8.1 ``phys/module_fr_fire_driver.F`` sets ``canhfx = canqfx = 0``
unconditionally ("we do not have canopy fluxes yet"), and the canopy rows of the fuel table
(``fci_d``, ``fct`` and so ``fcbr = fci_d / fct``, ``hfgl``, ``fuelmc_c``) are read but never used.
``fire_crown = 0`` (the default) keeps exactly that: nothing here is imported or launched.

``fire_crown = 1`` or ``2`` fills the fire-grid canopy fluxes ``fcanhfx`` and ``fcanqfx``. The
coupler sums them to the atmosphere's ``CANHFX``/``CANQFX`` as it sums the surface fluxes, and
WRF's own crown release in ``fire_tendency`` puts them above ``fire_crwn_hgt`` with extinction
depth ``fire_ext_crwn``. Per fire-grid node:

Canopy presence
    The node's fuel category carries canopy fuel (``fci_d > 0`` and ``fct > 0`` in the fuel
    table) and, when the run admits the canopy planes, a positive ``CANOPY_BASE_HEIGHT``.

Initiation (once per node)
    ``fire_crown = 1``, Van Wagner (1977): the canopy ignites when the surface fire-line
    intensity exceeds the critical intensity

        I_0 = (C z (460 + 25.9 m)) ** 1.5      [kW m-1],   C = 0.010,

    with ``z`` the canopy base height (m; the ``CANOPY_BASE_HEIGHT`` plane, else the scalar
    ``fire_crown_cbh``) and ``m`` the foliar moisture content in percent, ``100 * fuelmc_c``.
    The surface intensity is Byram's, as WRF's ``calc_flame_length`` diagnoses it on the
    front (``flineint``, kW m-1).

    ``fire_crown = 2``, heat-flux threshold: the canopy ignites when the surface fire's heat
    flux ``fgrnhfx`` exceeds ``hfgl`` (W m-2), the rule of the Clark-Coen coupled
    atmosphere-fire model that the WRF fuel table's ``hfgl`` comes from (Clark et al. 2004;
    Coen 2005).

Consumption and release
    From the start of the fire step in which it ignites, the node's dry canopy fuel ``fci_d``
    (kg m-2) burns at the constant rate ``fcbr = fci_d / fct`` (kg m-2 s-1) until it is
    consumed. Over a step of length ``dt`` the dry mass burnt is
    ``dm = min(remaining, fcbr dt)``, and

        fcanhfx = dm / dt * cmbcnst                          [W m-2]
        fcanqfx = dm / dt * (fuelmc_c + 0.56) * xlv          [W m-2]

    so the heat released is the canopy fuel consumed times its heat content, and the water is
    the canopy fuel's own moisture (``fuelmc_c``, dry basis) plus the water of combustion
    (0.56 kg per kg of dry fuel), the same accounting as WRF's surface ``heat_fluxes``.

References
    Van Wagner, C. E. (1977). Conditions for the start and spread of crown fire. Canadian
    Journal of Forest Research 7(1), 23-34. doi:10.1139/x77-004.
    Clark, T. L., Coen, J. and Latham, D. (2004). Description of a coupled atmosphere-fire
    model. International Journal of Wildland Fire 13(1), 49-63. doi:10.1071/WF03043.
    Coen, J. L. (2005). Simulation of the Big Elk Fire using coupled atmosphere-fire modeling.
    International Journal of Wildland Fire 14(1), 49-59. doi:10.1071/WF04047.
    Mandel, J., Beezley, J. D. and Kochanski, A. K. (2011). Coupled atmosphere-wildland fire
    modeling with WRF 3.3 and SFIRE 2011. Geoscientific Model Development 4, 591-610.
    doi:10.5194/gmd-4-591-2011 (the SFIRE fuel table, canopy rows included).

Exact mode runs WRF-SFIRE word for word and refuses ``fire_crown``. Canopy burning adds no
smoke tracer; the surface fire's smoke is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

#: ``fire_crown`` values.
CROWN_MODELS = {0: "off", 1: "van_wagner_1977", 2: "heat_flux_threshold_hfgl"}
#: What a receipt or history attribute says the option is.
NON_WRF_LABEL = ("non-WRF: woof crown-fire extension; WRF 4.8.1 SFIRE has no canopy fire "
                 "(canhfx = canqfx = 0)")
#: Van Wagner's (1977) empirical constant C in I_0 = (C z h) ** 1.5.
VAN_WAGNER_C = 0.010
#: Water of combustion per kg of dry fuel, as WRF's surface ``heat_fluxes`` takes it.
COMBUSTION_WATER = 0.56
#: ``crown_tign`` of a node whose canopy has not ignited.
UNIGNITED = np.float32(1.0e30)
#: Fire-grid fields the crown model keeps (all persisted with the fire state).
STATE_FIELDS = ("crown_tign", "crown_fuel", "crown_fcbr", "crown_i0")


def van_wagner_critical_intensity(base_height_m, foliar_moisture_percent):
    """Van Wagner's (1977) critical surface fire-line intensity, kW m-1.

    ``I_0 = (0.010 * z * (460 + 25.9 * m)) ** 1.5`` with ``z`` the canopy base height (m) and
    ``m`` the foliar moisture content (percent of dry weight); ``460 + 25.9 m`` is the heat of
    ignition, kJ kg-1. Works on Python floats, NumPy arrays and device arrays alike.
    """
    return (VAN_WAGNER_C * base_height_m * (460.0 + 25.9 * foliar_moisture_percent)) ** 1.5


def category_row(code: int, fallback: int) -> int:
    """1-based fuel-table row of an external fuel code (the device ``sfire_category``)."""
    code = int(code)
    if code == 0:
        code = int(fallback)
    for lo, hi, shift in ((1, 13, 0), (101, 109, 86), (121, 124, 97), (141, 149, 113),
                          (161, 165, 124), (181, 189, 139), (201, 204, 150)):
        if lo <= code <= hi:
            return code - shift
    return 14


def canopy_rows(table, fallback: int):
    """Per external code 0..255: (dry canopy load fci_d kg m-2, burn rate fcbr kg m-2 s-1).

    Rows without canopy fuel (``fci_d <= 0`` or ``fct <= 0``), the no-fuel row and rows beyond
    ``nfuelcats`` carry none.
    """
    fci = np.zeros(256, np.float32)
    rate = np.zeros(256, np.float32)
    no_fuel, nf = int(table.scalars["no_fuel_cat"]), int(table.scalars["nfuelcats"])
    for code in range(256):
        row = category_row(code, fallback)
        if row == no_fuel or row > nf:
            continue
        load = np.float32(table.categories["fci_d"][row - 1])
        duration = np.float32(table.categories["fct"][row - 1])
        if load > 0 and duration > 0:
            fci[code] = load
            rate[code] = load / duration
    return fci, rate


def refuse_exact_mode(cfg) -> None:
    from woof import correct_mode
    if correct_mode.resolution_of(cfg).mode == correct_mode.PHYSICS_MODE_EXACT:
        raise ValueError(
            "fire_crown is refused in physics.mode = 'exact': exact mode runs WRF-SFIRE word for word, "
            "and WRF 4.8.1 has no crown fire (canhfx = canqfx = 0); run it in the default correct mode")


@dataclass(frozen=True)
class CrownModel:
    """The crown-fire settings one fire grid runs with; JSON-safe through :meth:`metadata`."""

    model: int
    base_height_m: float = 0.0
    base_height_source: str = "fire_crown_cbh"
    foliar_moisture: float = 1.0
    hfgl: float = 17.0e4
    cmbcnst: float = 17.433e6
    xlv: float = 2.5e6

    def __post_init__(self):
        if self.model not in (1, 2):
            raise ValueError("fire_crown must be 0 (off), 1 (Van Wagner 1977) or 2 (hfgl heat-flux threshold)")
        for name in ("base_height_m", "foliar_moisture", "hfgl", "cmbcnst", "xlv"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"crown fire {name} must be finite and nonnegative")
        if self.model == 1 and self.base_height_source == "fire_crown_cbh" and not self.base_height_m > 0:
            raise ValueError("fire_crown = 1 (Van Wagner) needs a canopy base height: admit the canopy planes "
                             "(CANOPY_BASE_HEIGHT) or set fire_crown_cbh > 0 (m)")

    @classmethod
    def from_config(cls, cfg, table, *, base_height_plane: bool):
        return cls(model=int(cfg.fire_crown), base_height_m=float(cfg.fire_crown_cbh),
                   base_height_source="CANOPY_BASE_HEIGHT" if base_height_plane else "fire_crown_cbh",
                   foliar_moisture=float(table.scalars["fuelmc_c"]), hfgl=float(table.scalars["hfgl"]),
                   cmbcnst=float(table.scalars["cmbcnst"]))

    def metadata(self) -> dict:
        return dict(model=self.model, base_height_m=self.base_height_m,
                    base_height_source=self.base_height_source, foliar_moisture=self.foliar_moisture,
                    hfgl=self.hfgl, cmbcnst=self.cmbcnst, xlv=self.xlv)

    def identity(self) -> dict:
        """The receipt row: settings, the model's name and its non-WRF label."""
        return dict(self.metadata(), name=CROWN_MODELS[self.model], wrf=NON_WRF_LABEL)

    # ------------------------------------------------------------------------------------- device

    def initial_fields(self, data, table, fallback: int, *, xp=None) -> dict:
        """The crown fields of a fresh fire grid: nothing ignited, the full canopy load left.

        ``xp`` is the array module (CuPy, or its Metal/host facade, by default; NumPy for host checks).
        """
        cp = _cupy() if xp is None else xp
        cat = data["nfuel_cat"]
        fci, rate = canopy_rows(table, fallback)
        code = cp.clip(cat, 0, 255).astype(cp.int32)
        code = cp.where((cat >= 0) & (cat <= 255), code, 14)
        load = cp.asarray(fci)[code]
        fcbr = cp.asarray(rate)[code]
        if self.base_height_source == "CANOPY_BASE_HEIGHT":
            base = data["canopy_base_height"]
            present = base > 0
        else:
            base = cp.full(cat.shape, np.float32(self.base_height_m), cp.float32)
            present = cp.ones(cat.shape, bool)
        present = present & (fcbr > 0)
        i0 = cp.asarray(van_wagner_critical_intensity(base, np.float32(100.0 * self.foliar_moisture)),
                        dtype=cp.float32)
        zero = cp.float32(0)
        return dict(crown_tign=cp.full(cat.shape, UNIGNITED, cp.float32),
                    crown_fuel=cp.ascontiguousarray(cp.where(present, load, zero).astype(cp.float32)),
                    crown_fcbr=cp.ascontiguousarray(cp.where(present, fcbr, zero).astype(cp.float32)),
                    crown_i0=cp.ascontiguousarray(i0))

    def burn(self, data, time_start, dt, *, xp=None) -> None:
        """Ignite canopies over this fire step and fill ``fcanhfx``/``fcanqfx`` (W m-2)."""
        cp = _cupy() if xp is None else xp
        f32 = np.float32
        d = data
        if self.model == 1:
            trigger = d["flineint"] > d["crown_i0"]
        else:
            trigger = d["fgrnhfx"] > f32(self.hfgl)
        newly = (d["crown_fcbr"] > 0) & (d["crown_tign"] >= UNIGNITED) & trigger
        d["crown_tign"] = cp.where(newly, f32(time_start), d["crown_tign"]).astype(cp.float32)
        burning = (d["crown_tign"] < UNIGNITED) & (d["crown_fuel"] > 0)
        dm = cp.where(burning, cp.minimum(d["crown_fuel"], d["crown_fcbr"] * f32(dt)), f32(0)).astype(cp.float32)
        d["crown_fuel"] = d["crown_fuel"] - dm
        rate = dm / f32(dt)
        d["fcanhfx"] = cp.ascontiguousarray(rate * f32(self.cmbcnst))
        water = f32(f32(self.foliar_moisture) + f32(COMBUSTION_WATER))
        d["fcanqfx"] = cp.ascontiguousarray((rate * water) * f32(self.xlv))


def coarse_canopy_fluxes(fcanhfx, fcanqfx, sr_x: int, sr_y: int, feedback: float):
    """Atmosphere-cell CANHFX/CANQFX: the fire cells' sum over the refinement, times feedback.

    The same arithmetic as the surface exchange (``sfire_feedback``):
    ``(feedback * sum) * (1 / (sr_x * sr_y))`` in single precision.
    """
    from woof.core.sfire_atm import sum_fire_cells
    scale = np.float32(1.0) / np.float32(int(sr_x) * int(sr_y))
    out = []
    for fine in (fcanhfx, fcanqfx):
        total = sum_fire_cells(fine, sr_x, sr_y)
        out.append((np.float32(feedback) * total) * scale)
    return tuple(out)


def _cupy():
    import cupy as cp
    return cp


__all__ = ["CROWN_MODELS", "NON_WRF_LABEL", "VAN_WAGNER_C", "COMBUSTION_WATER", "UNIGNITED",
           "STATE_FIELDS", "CrownModel", "van_wagner_critical_intensity", "category_row",
           "canopy_rows", "coarse_canopy_fluxes", "refuse_exact_mode"]
