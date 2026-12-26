# SPDX-License-Identifier: Apache-2.0
# Adjoint and tangent-linear handlers written by hand from woof's acoustic, advection and positive-definite advection kernels (acoustic.cu, advection.cu, pd_advection.cu, acoustic_fusion.py).
# Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
"""Adjoint registry for Family 2 (`acoustic_adv`, 15 woof kernels).

Exports:
  HANDLERS: dict[str, Callable] mapping func_name -> bwd_handler(meta_launch, pre_args, cotangents_out, grads_in)
  JVP_HANDLERS: dict[str, Callable] mapping func_name -> jvp_handler(pre_args, tangents_in)
"""
from __future__ import annotations

from .acoustic_simple_ad import (
    bwd_accumulate_sumflux,
    bwd_calc_coefs,
    bwd_calc_cq,
    bwd_finish_sumflux,
    bwd_zero_sumflux,
    jvp_accumulate_sumflux,
    jvp_calc_coefs,
    jvp_calc_cq,
    jvp_finish_sumflux,
    jvp_zero_sumflux,
)
from .acoustic_col_ad import (
    bwd_advance_frame_phi_w_ring,
    bwd_advance_mu_th,
    bwd_advance_w_phi,
    bwd_advance_mu_th_msf,
    bwd_advance_w_phi_msf,
    jvp_advance_frame_phi_w_ring,
    jvp_advance_mu_th,
    jvp_advance_w_phi,
    jvp_advance_mu_th_msf,
    jvp_advance_w_phi_msf,
)
from .acoustic_uv_ad import (
    bwd_acoustic_uv_substep,
    jvp_acoustic_uv_substep,
)
from .advection_ad import (
    bwd_flux_div_scalar,
    bwd_flux_div_u,
    bwd_flux_div_v,
    bwd_flux_div_w,
    jvp_flux_div_scalar,
    jvp_flux_div_u,
    jvp_flux_div_v,
    jvp_flux_div_w,
)
from .pd_advection_ad import (
    bwd_pd_fluxes,
    bwd_pd_renorm_apply,
    jvp_pd_fluxes,
    jvp_pd_renorm_apply,
)


# -- the held mass relaxation (WRF 4.8.1 MU_RELAX_TEND) -----------------------------------------------
# advance_mu_th and advance_mu_th_msf take (rmu_relax, mu_relax) after rmu_t (arguments 8 and 9).  The
# hand-written handlers below were derived from the kernels without them, so each is called on that
# older argument list: the two arguments are dropped and every later index shifts down by two.  That is
# exact for mu_relax 0 (no third term) and 2 (an added +0.0: no derivative).  mu_relax 1 adds the held
# lateral relaxation tendency rmu_relax to the mass update of every non-specified column only
# (mass_tendency, hence mu_pp and, when written, mudf; the omega and theta updates keep rmu_t alone),
# so that term is added here: its tangent into mu_pp and mudf, and its adjoint
# dtau*cot(mu_pp) + cot(mudf) into rmu_relax, masked to the same columns.
_RELAX_AT = 8
#: per kernel: offsets of dtau, ny, nx, spec_zone in the older argument list (the msf kernels carry three
#: map-factor arguments before rdx)
_LEGACY_LAYOUT = {"advance_mu_th": (27, 30, 31, 34), "advance_mu_th_msf": (30, 33, 34, 37)}


def _legacy_args(pre_args):
    return tuple(pre_args[:_RELAX_AT]) + tuple(pre_args[_RELAX_AT + 2:])


def _to_legacy(idx):
    return idx if idx < _RELAX_AT else idx - 2


def _to_fork(idx):
    return idx if idx < _RELAX_AT else idx + 2


def _relax_columns(kernel, legacy):
    """(dtau, interior mask (ny, nx)) of a launch's relaxed columns."""
    import cupy as cp
    i_dtau, i_ny, i_nx, i_sz = _LEGACY_LAYOUT[kernel]
    dtau, ny, nx, sz = float(legacy[i_dtau]), int(legacy[i_ny]), int(legacy[i_nx]), int(legacy[i_sz])
    jj, ii = cp.meshgrid(cp.arange(ny), cp.arange(nx), indexing="ij")
    ring = (ii < sz) | (ii >= nx - sz) | (jj < sz) | (jj >= ny - sz)
    return dtau, (~ring).astype(cp.float64)


class _LegacyGrads:
    """A gradient map seen with the pre-relaxation argument numbering."""

    def __init__(self, grads):
        self._g = grads

    def __contains__(self, idx):
        return _to_fork(idx) in self._g

    def get(self, idx, default=None):
        return self._g.get(_to_fork(idx), default)

    def __getitem__(self, idx):
        return self._g[_to_fork(idx)]

    def __setitem__(self, idx, val):
        self._g[_to_fork(idx)] = val


def _legacy_bwd(kernel, handler):
    def bwd(meta_launch, pre_args, cotangents_out, grads_in):
        legacy = _legacy_args(pre_args)
        cots = {_to_legacy(i): v for i, v in cotangents_out.items() if i not in (_RELAX_AT, _RELAX_AT + 1)}
        handler(meta_launch, legacy, cots, _LegacyGrads(grads_in))
        if int(pre_args[_RELAX_AT + 1]) == 1 and _RELAX_AT in grads_in:
            import cupy as cp
            dtau, interior = _relax_columns(kernel, legacy)
            g = cp.zeros(interior.shape, dtype=cp.float64)
            if cotangents_out.get(5) is not None:
                g += dtau * cp.asarray(cotangents_out[5], dtype=cp.float64).reshape(g.shape)
            if int(legacy[9]) and cotangents_out.get(10) is not None:
                g += cp.asarray(cotangents_out[10], dtype=cp.float64).reshape(g.shape)
            grads_in[_RELAX_AT] += (g * interior).reshape(grads_in[_RELAX_AT].shape)
    bwd.__name__ = handler.__name__
    return bwd


def _legacy_jvp(kernel, handler):
    def jvp(pre_args, tangents_in):
        legacy = _legacy_args(pre_args)
        tans = {_to_legacy(i): v for i, v in tangents_in.items() if i not in (_RELAX_AT, _RELAX_AT + 1)}
        out = {_to_fork(i): v for i, v in handler(legacy, tans).items()}
        if int(pre_args[_RELAX_AT + 1]) == 1 and tangents_in.get(_RELAX_AT) is not None:
            import cupy as cp
            dtau, interior = _relax_columns(kernel, legacy)
            t = cp.asarray(tangents_in[_RELAX_AT], dtype=cp.float64).reshape(interior.shape) * interior
            out[5] = out[5] + dtau * t.reshape(out[5].shape)
            if int(legacy[9]):
                out[10] = out[10] + t.reshape(out[10].shape)
        return out
    jvp.__name__ = handler.__name__
    return jvp


HANDLERS = {
    # acoustic.cu (8 kernels)
    "calc_cq": bwd_calc_cq,
    "calc_coefs": bwd_calc_coefs,
    "zero_sumflux": bwd_zero_sumflux,
    "advance_mu_th": _legacy_bwd("advance_mu_th", bwd_advance_mu_th),
    "advance_w_phi": bwd_advance_w_phi,
    "advance_mu_th_msf": _legacy_bwd("advance_mu_th_msf", bwd_advance_mu_th_msf),
    "advance_w_phi_msf": bwd_advance_w_phi_msf,
    "advance_frame_phi_w_ring": bwd_advance_frame_phi_w_ring,
    "accumulate_sumflux": bwd_accumulate_sumflux,
    "finish_sumflux": bwd_finish_sumflux,
    # core/acoustic_fusion.py (1 kernel)
    "acoustic_uv_substep": bwd_acoustic_uv_substep,
    # advection.cu (4 kernels)
    "flux_div_scalar": bwd_flux_div_scalar,
    "flux_div_u": bwd_flux_div_u,
    "flux_div_v": bwd_flux_div_v,
    "flux_div_w": bwd_flux_div_w,
    # pd_advection.cu (2 kernels)
    "pd_fluxes": bwd_pd_fluxes,
    "pd_renorm_apply": bwd_pd_renorm_apply,
}

#: Grid constants the map-factor kernels read and never carry a tangent for (the vertical coordinate and
#: the map factors): their handlers hold them at zero tangent, so the per-kernel dot test (G2) leaves them
#: unperturbed on both sides.  Indices are the kernels' argument positions in acoustic.cu (not WRF-exact).
CONSTANT_ARGUMENTS = {
    # dnw rdnw fnm fnp c1h c2h, msft msfu msfv (after rmu_relax, mu_relax)
    "advance_mu_th_msf": {20, 21, 22, 23, 24, 25, 27, 28, 29},
    # rdn rdnw fnm fnp c1h c2h c1f c2f, msft
    "advance_w_phi_msf": {23, 24, 25, 26, 27, 28, 29, 30, 34},
}

JVP_HANDLERS = {
    "calc_cq": jvp_calc_cq,
    "calc_coefs": jvp_calc_coefs,
    "zero_sumflux": jvp_zero_sumflux,
    "advance_mu_th": _legacy_jvp("advance_mu_th", jvp_advance_mu_th),
    "advance_w_phi": jvp_advance_w_phi,
    "advance_mu_th_msf": _legacy_jvp("advance_mu_th_msf", jvp_advance_mu_th_msf),
    "advance_w_phi_msf": jvp_advance_w_phi_msf,
    "advance_frame_phi_w_ring": jvp_advance_frame_phi_w_ring,
    "accumulate_sumflux": jvp_accumulate_sumflux,
    "finish_sumflux": jvp_finish_sumflux,
    "acoustic_uv_substep": jvp_acoustic_uv_substep,
    "flux_div_scalar": jvp_flux_div_scalar,
    "flux_div_u": jvp_flux_div_u,
    "flux_div_v": jvp_flux_div_v,
    "flux_div_w": jvp_flux_div_w,
    "pd_fluxes": jvp_pd_fluxes,
    "pd_renorm_apply": jvp_pd_renorm_apply,
}
