"""MPAS-Seaice v8.4.2's conservation-check analysis member on the GPU: the sea ice's energy, mass and salt books.

``src/core_seaice/analysis_members/mpas_seaice_conservation_check.F``:

- :meth:`ConservationCheck.precompute` is ``seaice_precompute_conservation_check``:
  when ``performConservationPrecompute`` is 1 it zeroes the accumulated fluxes
  (``reset_accumulated_variables``), takes the initial totals
  (``compute_total_energy``, ``compute_total_mass``, ``compute_total_salt``)
  and sets it to 0;
- :meth:`ConservationCheck.compute` is ``seaice_compute_conservation_check``:
  ``energy_conservation``, ``mass_conservation`` and ``salt_conservation``
  add the step's net fluxes into the ice (surface heat, ocean heat, the
  freezing potential, snowfall heat, latent heat; rain, snow, evaporation,
  fresh water to the ocean, frazil water; the ocean's salt flux, frazil salt)
  into their accumulators, and when the output alarm rings take the final
  totals, the changes, the net fluxes and the absolute and relative errors
  (``netFlux * config_dt - change``), and with
  ``config_AM_conservationCheck_write_to_logfile`` (the Registry's default,
  true) set the precompute to run again on the next step.

The driver's order is v8.4.2's (``seaice_core_run``, and E3SM's
``ice_run_mct``): after the clock's advance, the precompute; the step; then
the compute, before ``seaice_timestep_finalize``.
:class:`woof.hex.coupled.hybrid_seaice.HybridSeaIce` runs it so when given a
:class:`ConservationCheck`, with the alarm ringing on a coupling window's
last step (WOOF's choice: the member's output interval is the coupling
interval, so each window's books start from that window's totals).

Every term is the Fortran's word (``conservation_check_v842.cu``). The sums
are either v8.4.2's own (``summation="serial"``: one thread, the Fortran's
loop order, plain real(8) adds; the exact mode's, held word for word to the
member compiled verbatim, ``tools/mpas_seaice_oracle/run_conservation_check.F90``)
or a fixed-order double-double (``summation="dd"``: each cell's terms, then
the cells in order; the corrected mode's default). Neither feeds back into
the model: the member only reads the pools.

One rank: ``MPAS_dmpar_sum_real`` and ``MPAS_dmpar_sum_real_array`` are the
rank's own words. ``real(8)`` only (production MPAS-Seaice is built double;
the coupled sea ice is real(8)). The member's log lines are
:meth:`ConservationCheck.log_lines` (the values, not mpas_log_write's
formatting).
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from woof.hex.errors import ConfigurationRefusal

from .velocity_v842 import COMPILE_OPTIONS, launch_options

SOURCE_FILES = ("src/core_seaice/analysis_members/mpas_seaice_conservation_check.F",)
MODULE_OPTIONS = COMPILE_OPTIONS
_BLOCK = 128
#: the per-cell flux fields, in the kernels' row order (pool, name)
FLUX_FIELDS = (
    ("mesh", "areaCell"), ("tracers_aggregate", "iceAreaCell"), ("icestate", "iceAreaCellInitial"),
    ("shortwave", "absorbedShortwaveFlux"), ("ocean_fluxes", "oceanShortwaveFlux"),
    ("atmos_fluxes", "sensibleHeatFlux"), ("atmos_fluxes", "longwaveUp"), ("atmos_coupling", "longwaveDown"),
    ("atmos_fluxes", "surfaceHeatFlux"), ("atmos_fluxes", "latentHeatFlux"),
    ("atmos_fluxes", "evaporativeWaterFlux"), ("ocean_fluxes", "oceanHeatFluxArea"),
    ("diagnostics", "freezingMeltingPotentialInitial"), ("atmos_coupling", "snowfallRate"),
    ("atmos_coupling", "rainfallRate"), ("ocean_fluxes", "oceanFreshWaterFluxArea"),
    ("melt_growth_rates", "frazilFormation"), ("ocean_fluxes", "oceanSaltFluxArea"),
)
#: the accumulators, by struct, in the Registry's order (and the flux kernels' row order)
ACCUMULATED = {
    "energy": ("accumulatedSurfaceHeatFlux", "accumulatedOceanHeatFlux", "accumulatedFreezingPotential",
               "accumulatedSnowfallHeat", "accumulatedLatentHeat"),
    "mass": ("accumulatedRainfallRate", "accumulatedSnowfallRate", "accumulatedEvaporation",
             "accumulatedFreshWater", "accumulatedFrazilWater"),
    "salt": ("accumulatedOceanSaltFlux", "accumulatedFrazilSaltFlux"),
}
#: the result words each conservation routine sets when the alarm rings
RESULTS = {
    "energy": ("initialEnergy", "finalEnergy", "energyChange", "netEnergyFlux", "absoluteEnergyError",
               "relativeEnergyError"),
    "mass": ("initialMass", "finalMass", "massChange", "netMassFlux", "absoluteMassError", "relativeMassError"),
    "salt": ("initialSalt", "finalSalt", "saltChange", "netSaltFlux", "absoluteSaltError", "relativeSaltError"),
}
SUMMATIONS = ("serial", "dd")
#: WOOF's energy words beside the member's (``summation="dd"``, the corrected mode's books only): the
#: accumulated energy the vertical thermodynamics leaves unclosed (J, read from
#: :data:`.column_therm_v842.UNCLOSED_ENERGY`), and the error once it is counted
#: (``netEnergyFlux * config_dt + woofUnclosedEnergy - energyChange``); the energy content's double-double low
#: word at the precompute (``initialEnergy`` + it is the double-double sum), so the change is formed from the
#: double-double totals, not from two rounded contents
WOOF_ENERGY = ("woofUnclosedEnergy", "woofInitialEnergyLow", "woofAbsoluteEnergyError")
#: WOOF's frazil rows' accumulators (:attr:`ConservationCheck.woof_frazil`): the member's mass row 9 and
#: salt row 11 (kg/s each step, summed)
WOOF_FRAZIL = ("woofFrazilWater", "woofFrazilSaltFlux")
#: ice_constants_colpkg (the column package's cice constants, dbl_kind)
RHOI, RHOS = 917.0, 330.0
LVAP = 2.501e6
LFRESH = 2.835e6 - LVAP  # Lsub - Lvap, as the Fortran folds it
ICE_REF_SALINITY = 4.0


def _refuse(knob: str, value, reason: str, declaration: str):
    raise ConfigurationRefusal(knob=knob, value=value, reason=reason, declaration=declaration)


def module_source() -> str:
    return files("woof.hex.mpas_seaice").joinpath("conservation_check_v842.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def _module_on(device: int, options: tuple[str, ...]):
    import cupy as cp
    from woof.nvrtc_ptx_cache import compile_using_nvrtc

    image, _ = compile_using_nvrtc(module_source(), options, None, "seaice_conservation_check_v842.cu")
    with cp.cuda.Device(device):
        module = cp.cuda.function.Module()
        module.load(image.encode() if isinstance(image, str) else image)
    return module


def _function(name: str):
    import cupy as cp
    return _module_on(cp.cuda.Device().id, launch_options(COMPILE_OPTIONS)).get_function(name)


def _grid(n: int):
    return (max(1, (n + _BLOCK - 1) // _BLOCK),), (_BLOCK,)


def default_summation(configs: dict) -> str:
    """``"serial"`` (v8.4.2's words) in the exact mode, else ``"dd"``."""
    from woof import quirk_corrections as qc
    return "dd" if qc.all_on(configs) else "serial"


def _array(pools: dict, pool: str, name: str, n: int, ndim: int = 1):
    import cupy as cp
    a = pools.get(pool, {}).get(name)
    if a is None:
        _refuse(f"{pool}/{name}", None, "the conservation check reads it", f"{pool}/{name} in the pools")
    if not isinstance(a, cp.ndarray) or a.dtype != np.float64:
        raise TypeError(f"{pool}/{name} must be a float64 cupy array (real(8) only)")
    if a.ndim != ndim or int(a.shape[0]) < n:
        raise ValueError(f"{pool}/{name} must be {ndim}-D with at least {n} cells; it is {a.shape}")
    return cp.ascontiguousarray(a)


def _dims(pools: dict) -> tuple[int, int]:
    """``nCellsSolve`` (the block's dimension, as the routines read it) and ``nCategories``."""
    m = pools["mesh"]
    n = int(m["nCellsSolve"])
    ncat = int(pools["tracers"]["iceAreaCategory"].shape[1])
    return n, ncat


def _dd_pairs(hi, lo, nrows: int, n: int) -> np.ndarray:
    """Each row's fixed-order double-double sum over the cells, ``(nrows, 2)``: (high, low) words."""
    import cupy as cp
    out = cp.zeros(2 * nrows, dtype=np.float64)
    _function("seaice_cc_dd_rows_v842")(*_grid(nrows), (hi, lo, np.int32(nrows), np.int32(n), out))
    return cp.asnumpy(out).astype(np.float64).reshape(nrows, 2)


def _dd_rows(hi, lo, nrows: int, n: int) -> np.ndarray:
    o = _dd_pairs(hi, lo, nrows, n)
    return o[:, 0] + o[:, 1]


def _low(pair) -> float:
    """The double-double ``(s, e)``'s remainder past its rounded value ``s + e``: (s - (s + e)) + e."""
    s, e = np.float64(pair[0]), np.float64(pair[1])
    return float((s - (s + e)) + e)


def member_frazil_rows(configs: dict) -> bool:
    """Whether the member adds its frazil rows: ``config_update_ocean_fluxes`` with mushy thermodynamics."""
    return bool(configs["config_update_ocean_fluxes"]) and str(configs["config_thermodynamics_type"]).strip() \
        == "mushy"


def flux_sums(pools: dict, configs: dict, summation: str, *, frazil: bool | None = None) -> np.ndarray:
    """The step's 12 ``sumArrayOut`` words: energy's 5, mass's 5, salt's 2. ``frazil``: whether the frazil
    rows are added (default the member's own choice, :func:`member_frazil_rows`)."""
    import cupy as cp
    n, _ = _dims(pools)
    calc = bool(configs.get("config_calc_surface_temperature", True))
    frazil = member_frazil_rows(configs) if frazil is None else bool(frazil)
    f = cp.empty((len(FLUX_FIELDS), max(n, 1)), dtype=np.float64)
    for k, (pool, name) in enumerate(FLUX_FIELDS):
        if (pool, name) == ("melt_growth_rates", "frazilFormation") and not frazil:
            f[k, :n] = 0.0  # not read: the frazil rows are added only under mushy with the ocean fluxes
            continue
        if not calc and name in ("absorbedShortwaveFlux", "oceanShortwaveFlux", "sensibleHeatFlux",
                                 "longwaveUp", "longwaveDown"):
            f[k, :n] = 0.0
            continue
        if calc and name == "surfaceHeatFlux":
            f[k, :n] = 0.0
            continue
        f[k, :n] = _array(pools, pool, name, n)[:n]
    args = (f, np.int32(n), np.int32(calc), np.int32(frazil), np.float64(LFRESH), np.float64(LVAP),
            np.float64(RHOI), np.float64(ICE_REF_SALINITY), np.float64(float(configs["config_dt"])))
    if summation == "serial":
        out = cp.zeros(12, dtype=np.float64)
        _function("seaice_cc_flux_serial_v842")((1,), (1,), (*args, out))
        return cp.asnumpy(out).astype(np.float64)
    hi, lo = cp.zeros(12 * max(n, 1), dtype=np.float64), cp.zeros(12 * max(n, 1), dtype=np.float64)
    if n:
        _function("seaice_cc_flux_cells_v842")(*_grid(n), (*args, hi, lo))
    return _dd_rows(hi, lo, 12, n)


def totals(pools: dict, configs: dict, summation: str, *, energy_low: list | None = None) -> tuple[float, float, float]:
    """``compute_total_energy``, ``compute_total_mass`` and ``compute_total_salt``: (J, kg, kg). ``energy_low``
    (``summation="dd"`` only): a list the energy's double-double remainder past the returned word is appended
    to (:func:`_low`)."""
    import cupy as cp
    n, ncat = _dims(pools)
    topo = bool(configs.get("config_use_topo_meltponds", False))
    area = _array(pools, "mesh", "areaCell", n)
    ivc = _array(pools, "tracers_aggregate", "iceVolumeCell", n)
    svc = _array(pools, "tracers_aggregate", "snowVolumeCell", n)
    qi = _array(pools, "tracers", "iceEnthalpy", n, 3)
    qs = _array(pools, "tracers", "snowEnthalpy", n, 3)
    vic = _array(pools, "tracers", "iceVolumeCategory", n, 3)
    vsc = _array(pools, "tracers", "snowVolumeCategory", n, 3)
    nil, nsl = int(qi.shape[2]), int(qs.shape[2])
    for name, a in (("iceVolumeCategory", vic), ("snowVolumeCategory", vsc)):
        if a.shape[1:] != (ncat, 1):
            raise ValueError(f"tracers/{name} is {a.shape}; (nCells+1, {ncat}, 1) expected")
    if qi.shape[1] != ncat or qs.shape[1] != ncat:
        raise ValueError("tracers/iceEnthalpy and snowEnthalpy must carry nCategories")
    if topo:
        aic = _array(pools, "tracers", "iceAreaCategory", n, 3)
        lia = _array(pools, "tracers", "levelIceArea", n, 3)
        liv = _array(pools, "tracers", "levelIceVolume", n, 3)
    else:
        aic = lia = liv = area  # not read
    args = (area, ivc, svc, qi, qs, vic, vsc, aic, lia, liv, np.int32(n), np.int32(ncat), np.int32(nil),
            np.int32(nsl), np.int32(topo), np.float64(RHOI), np.float64(RHOS))
    scale = lambda s: float(np.float64(np.float64(np.float64(s) * RHOI) * ICE_REF_SALINITY) * 0.001)  # noqa: E731
    if summation == "serial":
        out = cp.zeros(3, dtype=np.float64)
        _function("seaice_cc_totals_v842")((1,), (1,), (*args, np.int32(1), out, out))
        e, m, s = (float(x) for x in cp.asnumpy(out))
        return e, m, scale(s)
    hi, lo = cp.zeros(3 * max(n, 1), dtype=np.float64), cp.zeros(3 * max(n, 1), dtype=np.float64)
    if n:
        _function("seaice_cc_totals_v842")(*_grid(n), (*args, np.int32(0), hi, lo))
    pairs = _dd_pairs(hi, lo, 3, n)
    if energy_low is not None:
        energy_low.append(_low(pairs[0]))
    e, m, s = (float(x) for x in pairs[:, 0] + pairs[:, 1])
    return e, m, scale(s)


def unclosed_energy(pools: dict) -> float:
    """The step's energy the vertical thermodynamics left unclosed (J): the double-double sum over the owned
    cells of ``areaCell`` times :data:`.column_therm_v842.UNCLOSED_ENERGY` (0 before it has run). The array is
    zeroed once read, so a step without the vertical thermodynamics adds nothing."""
    import cupy as cp
    from .column_therm_v842 import UNCLOSED_ENERGY, WOOF_POOL
    n, _ = _dims(pools)
    a = (pools.get(WOOF_POOL) or {}).get(UNCLOSED_ENERGY)
    if a is None or not n:
        return 0.0
    hi = cp.ascontiguousarray(_array(pools, "mesh", "areaCell", n)[:n] * cp.asarray(a)[:n])
    out = float(_dd_rows(hi, cp.zeros_like(hi), 1, n)[0])
    a[...] = 0.0
    return out


class ConservationCheck:
    """The member's state (its four structs' words, by Registry name) and its routines. ``summation``:
    :data:`SUMMATIONS` (default :func:`default_summation`). ``values`` holds ``performConservationPrecompute``
    (the Registry's default, 1), the accumulators and the results; :attr:`report` the last ringing step's
    results by quantity (energy, mass, salt)."""

    def __init__(self, configs: dict, *, summation: str | None = None, woof_frazil: bool = False) -> None:
        summation = default_summation(configs) if summation is None else summation
        if summation not in SUMMATIONS:
            _refuse("summation", summation, "the member's sums are v8.4.2's own or a fixed-order double-double",
                    " or ".join(SUMMATIONS))
        self.summation = summation
        self.write_to_logfile = bool(configs.get("config_AM_conservationCheck_write_to_logfile", True))
        #: WOOF's energy words (:data:`WOOF_ENERGY`): with the double-double sums only (the exact mode's books
        #: are v8.4.2's words alone)
        self.woof_energy = summation == "dd"
        #: WOOF-only (False: the member as v8.4.2 has it): where the member leaves its frazil rows out (BL99, or
        #: no config_update_ocean_fluxes) but the ice grows the ocean's frazil (the coupled ocean's
        #: Fioo_q), the same two rows (the frazil's water and salt) kept beside the member's words, in
        #: :data:`WOOF_FRAZIL`, and reported as ``woofFrazil``; the member's own words are untouched
        self.woof_frazil = bool(woof_frazil) and not member_frazil_rows(configs)
        self.values: dict = {"performConservationPrecompute": 1}
        for names in (*ACCUMULATED.values(), *RESULTS.values(), *((WOOF_ENERGY,) if self.woof_energy else ()),
                      *((WOOF_FRAZIL,) if self.woof_frazil else ())):
            for name in names:
                self.values[name] = 0.0
        self.report: dict | None = None
        self.steps = 0

    # ------------------------------------------------------------ the routines

    def reset_accumulated_variables(self) -> None:
        for names in (*ACCUMULATED.values(), *((WOOF_FRAZIL,) if self.woof_frazil else ())):
            for name in names:
                self.values[name] = 0.0
        if self.woof_energy:
            self.values["woofUnclosedEnergy"] = 0.0

    def precompute(self, pools: dict, configs: dict) -> None:
        """``seaice_precompute_conservation_check``."""
        v = self.values
        if int(v["performConservationPrecompute"]) != 1:
            return
        self.reset_accumulated_variables()
        low = [] if self.woof_energy else None
        v["initialEnergy"], v["initialMass"], v["initialSalt"] = totals(pools, configs, self.summation,
                                                                         energy_low=low)
        if self.woof_energy:
            v["woofInitialEnergyLow"] = low[0]
        v["performConservationPrecompute"] = 0

    def compute(self, pools: dict, configs: dict, *, ringing: bool) -> dict | None:
        """``seaice_compute_conservation_check``; ``ringing``: the output alarm. Returns the results by
        quantity when it rings (also :attr:`report`), else None."""
        v = self.values
        if self.woof_frazil:
            # one pass with the frazil rows: rows 9 and 11 hold only the frazil terms (every other row is the
            # same either way), and the member adds none (woof_frazil is set only then), so its own rows are
            # these with 9 and 11 at zero, as a pass without them gives
            sums = flux_sums(pools, configs, self.summation, frazil=True)
            frazil_rows = sums[[9, 11]].copy()
            sums[[9, 11]] = 0.0
        else:
            sums = flux_sums(pools, configs, self.summation)
        rows = (*ACCUMULATED["energy"], *ACCUMULATED["mass"], *ACCUMULATED["salt"])
        for name, word in zip(rows, sums):
            v[name] = float(np.float64(v[name]) + np.float64(word))
        if self.woof_energy:
            v["woofUnclosedEnergy"] = float(np.float64(v["woofUnclosedEnergy"]) + np.float64(unclosed_energy(pools)))
        if self.woof_frazil:
            for name, word in zip(WOOF_FRAZIL, frazil_rows):
                v[name] = float(np.float64(v[name]) + np.float64(word))
        self.steps += 1
        if not ringing:
            return None
        dt = np.float64(float(configs["config_dt"]))
        low = [] if self.woof_energy else None
        final = totals(pools, configs, self.summation, energy_low=low)
        f64 = lambda name: np.float64(v[name])  # noqa: E731
        # energy_conservation
        v["finalEnergy"] = final[0]
        v["energyChange"] = float(np.float64(final[0]) - f64("initialEnergy"))
        if self.woof_energy:
            # WOOF: the change of the double-double contents, not of the two rounded words (the two words'
            # difference is exact while they are within a factor 2 of each other, Sterbenz; past that, as when
            # the ice starts from almost none, it is rounded once)
            v["energyChange"] = float(np.float64(v["energyChange"]) + (np.float64(low[0])
                                                                        - f64("woofInitialEnergyLow")))
        v["netEnergyFlux"] = float(f64("accumulatedSurfaceHeatFlux") + f64("accumulatedSnowfallHeat")
                                   + f64("accumulatedLatentHeat") - f64("accumulatedOceanHeatFlux")
                                   - f64("accumulatedFreezingPotential"))
        v["absoluteEnergyError"] = float(f64("netEnergyFlux") * dt - f64("energyChange"))
        v["relativeEnergyError"] = _divide(f64("absoluteEnergyError"), f64("finalEnergy") - np.float64(1.0))
        if self.woof_energy:
            v["woofAbsoluteEnergyError"] = float(f64("netEnergyFlux") * dt + f64("woofUnclosedEnergy")
                                                 - f64("energyChange"))
        # mass_conservation
        v["finalMass"] = final[1]
        v["massChange"] = float(np.float64(final[1]) - f64("initialMass"))
        v["netMassFlux"] = float(f64("accumulatedRainfallRate") + f64("accumulatedSnowfallRate")
                                 + f64("accumulatedEvaporation") - f64("accumulatedFreshWater")
                                 + f64("accumulatedFrazilWater"))
        v["absoluteMassError"] = float(f64("netMassFlux") * dt - f64("massChange"))
        v["relativeMassError"] = _divide(f64("absoluteMassError"), f64("finalMass") + np.float64(1.0))
        # salt_conservation
        v["finalSalt"] = final[2]
        v["saltChange"] = float(np.float64(final[2]) - f64("initialSalt"))
        v["netSaltFlux"] = float(-f64("accumulatedOceanSaltFlux") + f64("accumulatedFrazilSaltFlux"))
        v["absoluteSaltError"] = float(f64("netSaltFlux") * dt - f64("saltChange"))
        v["relativeSaltError"] = _divide(f64("absoluteSaltError"), f64("finalSalt") - np.float64(1.0))
        if self.write_to_logfile:
            v["performConservationPrecompute"] = 1
        self.report = {q: {name: v[name] for name in (*RESULTS[q], *ACCUMULATED[q])} for q in RESULTS}
        if self.woof_energy:
            self.report["energy"].update({name: v[name] for name in WOOF_ENERGY})
        if self.woof_frazil:
            # the frazil's water (kg) and salt (kg) over the period, as the member's frazil rows would add them
            self.report["woofFrazil"] = {q: float(f64(name) * dt) for q, name in zip(("mass", "salt"), WOOF_FRAZIL)}
        return self.report

    # ------------------------------------------------------------ restart

    def state(self) -> dict:
        """The member's words (its restart stream's and the rest), JSON-ready."""
        return {"summation": self.summation, "values": dict(self.values), "steps": int(self.steps)}

    def restore(self, saved: dict) -> None:
        if saved.get("summation") != self.summation:
            raise ValueError(f"conservation check restart: summation {saved.get('summation')!r}, this run's "
                             f"{self.summation!r}")
        if set(saved["values"]) != set(self.values):
            raise ValueError("conservation check restart: the checkpoint's words differ from this run's")
        self.values = dict(saved["values"])
        self.steps = int(saved["steps"])

    def log_lines(self) -> list[str]:
        """The member's log values, quantity by quantity (energy_conservation's order)."""
        out = []
        for q in RESULTS:
            out.append(f"{q} conservation check")
            out += [f"  {name} = {self.values[name]!r}" for name in (*RESULTS[q][:3], *ACCUMULATED[q],
                                                                      *RESULTS[q][3:])]
        return out


def _divide(a: np.float64, b: np.float64) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(a) / np.float64(b))
