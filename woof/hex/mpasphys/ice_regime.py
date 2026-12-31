"""Correction FQ36: the surface-layer regime nudging reads over thick sea ice (correct mode).

THE DEFECT.  With fractional sea ice the surface layer runs twice, over the ice and over open water.  Where ice
covers at least half the cell, MPAS-A v8.4.2 (mpas_atmphys_driver_sfclayer.F:506,731) and WRF 4.8.1's old and revised
MM5 layers (phys/module_surface_driver.F:6197,6365 and 6632,6796) then put back the regime saved BEFORE the ice call.
A cold start begins it at 0 and nothing sets it there; a cell that freezes during the run keeps its last open-water
regime.  WRF's nudging reads that value: surface analysis nudging leaves out the free-convection wind correction
(module_fdda_psufddagd.F:969), and observation nudging stops the model
(module_fddaobs_driver.F:542, "compute_VIH STOP").  WRF's Pleim-Xiu layer keeps the ice
call's value ("Just take the land values", module_surface_driver.F:7097).

THE CORRECTION.  Nudging reads the regime the surface layer computed in its ice call.  This goes beyond WRF and MPAS,
so it acts in correct mode only.  The ``regime`` output field, every other reader of it, and exact mode are unchanged.
"""
from __future__ import annotations

from typing import Any

FINDING = "FQ36"
#: The surface layers that compute a regime.  The GSL MYNN layer (sf_mynnsfclay) and MYJ set none in any cell.
LAYERS = ("sf_mynn", "sf_monin_obukhov", "sf_monin_obukhov_rev")


def wanted(config: Any, *, surface_analyses: bool, observations: bool) -> bool:
    """True when this run's nudging reads a regime that the correction changes.  A native-cpu surface layer runs MPAS's
    own driver, which has nowhere to leave its ice call's regime."""
    return ((surface_analyses or observations) and getattr(config, "mode", "exact") == "correct"
            and FINDING not in config.correct_skip and bool(config.options.get("config_frac_seaice", False))
            and config.active("surface_layer") and str(config.backends["surface_layer"]) == "hex-cuda"
            and config.selectors["surface_layer"] in LAYERS)


def holder(pools: Any) -> "IceRegime | None":
    """The run's :class:`IceRegime`, on the physics session; None in every run that does not want one."""
    return getattr(getattr(pools, "session", None), "ice_regime", None)


class IceRegime:
    """The ice call's regime in the cells where the native restore overwrites it, 0 elsewhere."""

    def __init__(self, xp: Any, value: Any = None):
        self.xp = xp
        self.value = None if value is None else xp.asarray(value, dtype=xp.float32)

    def keep(self, regime: Any, xice: Any, xice_threshold: Any) -> None:
        """Called by the surface layer after its ice call and before the restore; ``regime`` is that call's."""
        xp = self.xp
        ice = xice.reshape(-1)
        restored = (ice >= xp.float32(xice_threshold)) & (ice >= xp.float32(0.5)) & (ice <= xp.float32(1.0))
        self.value = xp.where(restored, regime.reshape(-1), xp.float32(0.0)).astype(xp.float32)

    def merge(self, regime: Any) -> Any:
        """``regime`` (the output field) with the ice call's value in those cells; a new array."""
        # The session's field may be a host array.  astype copies: the output field is not written.
        out = self.xp.asarray(regime).reshape(-1).astype(self.xp.float32)
        if self.value is not None:
            kept = self.value[:out.size]
            out[:kept.size] = self.xp.where(kept > 0, kept, out[:kept.size])
        return out

    def snapshot(self) -> Any:
        """Host copy for a checkpoint: config_pbl_interval may resume between two surface-layer calls."""
        if self.value is None or self.xp.__name__ == "numpy":
            return self.value
        return self.xp.asnumpy(self.value)


def nudging_regime(session: Any) -> Any:
    """The regime nudging reads: the output field, corrected when the run carries an :class:`IceRegime`."""
    regime = session.field("diag_physics", "regime")
    kept = getattr(session, "ice_regime", None)
    return regime if kept is None else kept.merge(regime)
