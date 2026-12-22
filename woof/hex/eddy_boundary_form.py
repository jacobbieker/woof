"""``config_rayleigh_damp_eddy_reference = 'boundary'``: the limited-area eddy sponge toward the driving boundary wind,
kept out of the regional kernel set.

THE BREAKAGE ITS PLACE PREVENTS: cuda_driver.py and cuda_upper_damping_v841.py are sources of the regional
kernel-set digest (cuda_backend/regional_admission.py REGIONAL_KERNEL_SOURCES). The option first lived there, which
moved the digest off MINTED_KERNEL_SET_SHA256, so every admitted limited-area class lapsed. Here the digested bytes
stay as minted: :func:`install` puts the option over the driver only when a configuration asks for it
(config_v841, as pair_add_form.py does for its knob).

The driver asks ``_eddy_sponge_bands_v841()`` for the zonal-mean tables and hands them to
``apply_rayleigh_eddy_cuda``. For a limited-area run that chose ``boundary`` the first answers with the driver
itself, marked, and the second relaxes toward the driving wind at the RK stage of the calling frame.
"""

from __future__ import annotations

import sys

import numpy as np

from .errors import ConfigurationRefusal


class BoundaryEddyReference:
    """The driving wind of the top levels, for the eddy sponge of a limited-area mesh.

    A limited-area mesh holds no zonal mean, so (opt-in, ``config_rayleigh_damp_eddy_reference = 'boundary'``)
    the sponge relaxes toward the lateral-boundary files' own edge wind ``lbc_u``, which carries every edge of the
    mesh.  Time interpolation is the boundary state's (``mpas_atm_get_bdy_state``): ``end - (end - t) * tendency``
    in float32, between the two files of the interval the run is in, at the time the RK stage's relaxation zone
    uses.  Nothing is carried: the reference is a function of the files and the clock, so a restart rebuilds it.

    Files whose interior holds no wind (all zero, non-finite or a fill value) are refused by name; no reference is
    made up.
    """

    def __init__(self, regional, *, cells_on_edge, bdy_mask_cell, levels, cp):
        self.cp, self.regional, self.levels = cp, regional, int(levels)
        coe = np.asarray(cells_on_edge).reshape(-1, 2)
        mask = np.asarray(bdy_mask_cell).ravel()
        inside = (coe >= 0) & (coe < mask.size)
        interior = inside.all(axis=1) & (mask[np.where(inside[:, 0], coe[:, 0], 0)] == 0) \
            & (mask[np.where(inside[:, 1], coe[:, 1], 0)] == 0)
        self.interior = np.flatnonzero(interior)
        self._key = self._end = self._tendency = None

    def _top(self, admitted):
        u = np.ascontiguousarray(np.asarray(admitted.fields["lbc_u"], dtype=np.float32)[:, -self.levels:].T)
        inner = u[:, self.interior[self.interior < u.shape[1]]]
        if inner.size == 0 or not np.all(np.isfinite(inner)) or np.any(np.abs(inner) >= 1.0e20) or not inner.any():
            raise ConfigurationRefusal(
                "config_rayleigh_damp_eddy_reference", "boundary",
                f"{admitted.path} holds no wind inside the boundary zone at the damped levels, and the eddy sponge "
                "has nothing to relax the interior toward",
                "boundary files that carry lbc_u on every edge, or config_rayleigh_damp_eddy_levels=0")
        return u

    def _interval(self):
        from .lbc import read_lbc_file_shared, rkind_interval_seconds

        pool = self.regional.driving._pool
        key = (pool.interval_start, pool.interval_end)
        if key != self._key:
            start = self._top(read_lbc_file_shared(pool.inventory.latest_before(key[0]),
                                                   extra_scalars=pool.scalar_names))
            end = self._top(read_lbc_file_shared(pool.inventory.latest_before(key[1]),
                                                 extra_scalars=pool.scalar_names))
            inverse = np.float32(np.float32(1.0) / rkind_interval_seconds(key[1] - key[0]))
            self._end = self.cp.asarray(end)
            self._tendency = self.cp.asarray((end - start) * inverse)
            self._key = key

    def at(self, offset):
        """``[levels, edge]`` driving wind ``offset`` seconds after the step's start."""
        self._interval()
        remaining = self.regional.driving.remaining_seconds(self.regional.clock, offset)
        return self._end - self.cp.float32(remaining) * self._tendency


def apply_rayleigh_boundary_cuda(tendency, rho, normal, reference, *, levels, days, solved):
    """tend_ru -= rho_edge * (u - u_driving) * c(k), the zonal-mean sponge's ramp, on the solved edges."""
    import cupy as cp

    if not np.isfinite(days) or days <= 0:
        raise ValueError("the eddy sponge requires a finite positive timescale")
    nl = tendency.shape[0]
    if type(levels) is not int or not 1 <= levels <= nl:
        raise ValueError("eddy sponge level count must lie in 1..nVertLevels")
    k0, count = nl - levels, int(solved)
    coefficient = ((cp.arange(levels, dtype=cp.float64) + 1.0) / (levels * float(days) * 86400.0)).astype(cp.float32)
    tendency[k0:, :count] -= rho[k0:, :count] * (normal[k0:, :count] - reference[:, :count]) * coefficient[:, None]
    return tendency


class _BoundaryBands:
    """What ``_eddy_sponge_bands_v841`` answers for a limited-area ``boundary`` run."""

    def __init__(self, driver):
        self.driver = driver


def _apply(driver, tendency, rho, normal, *, levels, days, rk_step):
    regional = driver.regional_v841
    reference = getattr(driver, "_eddy_reference_v841", None)
    if reference is None:
        if driver.halo_exchanger_v841 is not None:
            raise ConfigurationRefusal("config_rayleigh_damp_eddy_reference", "boundary",
                "the boundary reference of the eddy sponge is read on one card", "one card")
        mesh = driver.atmosphere.mesh
        reference = driver._eddy_reference_v841 = BoundaryEddyReference(
            regional, cells_on_edge=driver.cp.asnumpy(driver.cp.asarray(mesh.cells_on_edge)),
            bdy_mask_cell=regional.masks_host.bdy_mask_cell, levels=levels, cp=driver.cp)
    apply_rayleigh_boundary_cuda(tendency, rho, normal, reference.at(regional._stage_offset(rk_step)),
                                 levels=levels, days=days, solved=regional.n_edges_solve)
    return tendency


def install() -> bool:
    """Put the option over the driver and the sponge (once). Returns True when it was installed now."""
    from . import cuda_driver, cuda_upper_damping_v841 as damping

    cls = cuda_driver.CudaDryDycoreDriver
    if getattr(cls._eddy_sponge_bands_v841, "_hex_eddy_boundary_form", False):
        return False
    zonal_bands, zonal_apply = cls._eddy_sponge_bands_v841, damping.apply_rayleigh_eddy_cuda

    def _eddy_sponge_bands_v841(self):
        if getattr(self.config, "config_rayleigh_damp_eddy_reference", "zonal_mean") != "boundary":
            return zonal_bands(self)
        if self.regional_v841 is None:
            raise ConfigurationRefusal("config_rayleigh_damp_eddy_reference", "boundary",
                "a global mesh has no driving boundary wind", "config_rayleigh_damp_eddy_reference='zonal_mean'")
        return _BoundaryBands(self)

    def apply_rayleigh_eddy_cuda(tendency, rho, normal, tangential, *, bands, levels, days, solved=None):
        if not isinstance(bands, _BoundaryBands):
            return zonal_apply(tendency, rho, normal, tangential, bands=bands, levels=levels, days=days,
                               solved=solved)
        # Both step paths call from their RK stage loop, whose ``stage`` names the time of the driving wind.
        stage = sys._getframe(1).f_locals["stage"]
        return _apply(bands.driver, tendency, rho, normal, levels=levels, days=days, rk_step=stage.stage)

    _eddy_sponge_bands_v841._hex_eddy_boundary_form = True
    cls._eddy_sponge_bands_v841 = _eddy_sponge_bands_v841
    damping.apply_rayleigh_eddy_cuda = apply_rayleigh_eddy_cuda
    return True
