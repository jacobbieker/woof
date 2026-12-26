"""Correction FQ30: under config_horiz_mixing = '2d_fixed' momentum is mixed at config_h_mom_eddy_visc2.

MPAS v8.4.2 mpas_atm_time_integration.F:6354-6366 (and the RRFS fork at 1d6e370e) fill eddy_visc_horz with
config_h_theta_eddy_visc2 and mix u and w with it, so config_h_mom_eddy_visc2 is never used.  Correct mode gives
momentum its own field; exact mode, every 2d_smagorinsky run and every run with equal values are unchanged.
"""
from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from woof.hex.config_rrfs import (FIXED_MOMENTUM_VISCOSITY_FINDING, NoaaV841DycoreConfig,
                                  RRFSDryDycoreConfig, RRFSFixedMomentumDycoreConfig,
                                  with_fixed_momentum_viscosity)
from woof.hex.mixing_rrfs import RRFSMixingConfig

FIXED = dict(config_horiz_mixing="2d_fixed", config_h_theta_eddy_visc2=130.0, config_h_mom_eddy_visc2=170.0)


def test_registry_row_and_skip_id():
    from woof.hex import correct_mode
    from woof.hex.mpasphys.driver_v842 import CORRECTIONS_V842

    assert FIXED_MOMENTUM_VISCOSITY_FINDING == "FQ30"
    row = CORRECTIONS_V842["FQ30"]
    assert row["slots"] == {} and row["breakage"]
    assert row["hex_route"]["route"] == "dycore" and row["hex_route"]["slot"] == "horizontal_mixing"
    assert "FQ30" in correct_mode.known_findings() and "FQ30" in correct_mode.FINDINGS


def test_correct_mode_selects_the_corrected_type_only_when_words_change():
    plain = RRFSDryDycoreConfig(**FIXED)
    corrected = with_fixed_momentum_viscosity(plain, True)
    assert type(corrected) is RRFSFixedMomentumDycoreConfig and corrected.fixed_momentum_viscosity
    assert isinstance(corrected, RRFSDryDycoreConfig)
    assert all(getattr(corrected, f.name) == getattr(plain, f.name) for f in fields(RRFSDryDycoreConfig))
    assert with_fixed_momentum_viscosity(corrected, True) is corrected
    # Exact mode (or FQ30 skipped), Smagorinsky, off, equal values and the other dycores: the input itself.
    for config, correct in ((plain, False),
                            (replace(plain, config_horiz_mixing="2d_smagorinsky"), True),
                            (replace(plain, config_horiz_mixing="off"), True),
                            (replace(plain, config_h_mom_eddy_visc2=130.0), True),
                            (NoaaV841DycoreConfig(), True)):
        assert with_fixed_momentum_viscosity(config, correct) is config
    # Only the momentum value set: native mixes nothing, correct mode mixes momentum.
    only_momentum = replace(plain, config_h_theta_eddy_visc2=0.0)
    assert type(with_fixed_momentum_viscosity(only_momentum, True)) is RRFSFixedMomentumDycoreConfig


def test_mixing_config_carries_the_switch_as_the_driver_builds_it():
    def built(config):
        return RRFSMixingConfig(**{f.name: getattr(config, f.name, f.default) for f in fields(RRFSMixingConfig)})

    plain = RRFSDryDycoreConfig(**FIXED)
    assert built(plain).fixed_momentum_viscosity is False
    assert built(with_fixed_momentum_viscosity(plain, True)).fixed_momentum_viscosity is True
    with_fixed_momentum_viscosity(plain, True).validate()


def _random_horizontal(cp, nl):
    """A small closed index graph: the mixing kernels need valid indices, not geometry."""
    from woof.hex.cuda_backend.containers import DeviceMesh, TransferStats
    from woof.hex.cuda_compile_rrfs import RRFSKernelCache
    from woof.hex.cuda_horizontal_rrfs import CudaHorizontalRRFS
    from woof.hex.cuda_v841 import CudaV841Context

    rng = np.random.default_rng(30)
    nc, ne, nv, me, vd = 12, 30, 20, 5, 3

    def g(x):
        return cp.asarray(np.ascontiguousarray(x))

    def ints(high, shape):
        return rng.integers(0, high, shape).astype(np.int32)

    def pos(*shape):
        return rng.uniform(0.5, 1.5, shape).astype(np.float32)

    index = dict(cells_on_edge=ints(nc, (ne, 2)), edges_on_cell=ints(ne, (nc, me)),
                 n_edges_on_cell=np.full(nc, me, np.int32), cells_on_cell=ints(nc, (nc, me)),
                 vertices_on_edge=ints(nv, (ne, 2)), edges_on_edge=ints(ne, (ne, 2 * me)),
                 n_edges_on_edge=np.full(ne, 2 * me, np.int32), vertices_on_cell=ints(nv, (nc, me)),
                 edges_on_vertex=ints(ne, (nv, vd)), cells_on_vertex=ints(nc, (nv, vd)))
    floats = dict(edge_sign_on_cell=np.where(rng.random((nc, me)) < 0.5, -1, 1).astype(np.float32),
                  weights_on_edge=np.zeros((ne, 2 * me), np.float32),
                  dc_edge=pos(ne) * 12000, dv_edge=pos(ne) * 7000, area_cell=pos(nc) * 1.2e8,
                  area_triangle=pos(nv) * 4e7, kite_areas_on_vertex=pos(nv, vd) * 1e7,
                  lat_cell=np.zeros(nc, np.float32), lon_cell=np.zeros(nc, np.float32),
                  lat_edge=np.zeros(ne, np.float32), lon_edge=np.zeros(ne, np.float32),
                  angle_edge=rng.uniform(-3, 3, ne).astype(np.float32), mesh_density=pos(nc),
                  defc_a=np.zeros((nc, me), np.float32), defc_b=np.zeros((nc, me), np.float32),
                  f_vertex=np.zeros(nv, np.float32), f_edge=np.zeros(ne, np.float32),
                  spec_zone_mask_edge=np.zeros(ne, np.float32))
    mesh = DeviceMesh(**{k: g(v) for k, v in {**index, **floats}.items()}, n_cells=nc, n_edges=ne,
                      n_vertices=nv, max_edges=me, max_edges2=2 * me, vertex_degree=vd, nominal_min_dc=12000.0,
                      dtype=np.dtype(np.float32), index_dtype=np.dtype(np.int32), h2d=TransferStats(0, 0))
    context = CudaV841Context(
        inv_area_cell=g(np.float32(1) / floats["area_cell"]),
        inv_area_triangle=g(np.float32(1) / floats["area_triangle"]),
        inv_dc_edge=g(np.float32(1) / floats["dc_edge"]), inv_dv_edge=g(np.float32(1) / floats["dv_edge"]),
        etp=cp.ones(nl, cp.float32), etm=cp.ones(nl, cp.float32), ewp=cp.ones(nl + 1, cp.float32),
        ewm=cp.ones(nl + 1, cp.float32), u_init=cp.zeros(nl, cp.float32), v_init=cp.zeros(nl, cp.float32),
        h2d=TransferStats(0, 0))
    horizontal = CudaHorizontalRRFS(mesh, nl, context, kernel_cache=RRFSKernelCache())
    fields_ = dict(normal=rng.normal(0, 8, (nl, ne)), tangential=rng.normal(0, 8, (nl, ne)),
                   vertical=rng.normal(0, 0.5, (nl + 1, nc)), theta=rng.normal(300, 5, (nl, nc)),
                   rho_edge=rng.uniform(0.3, 1.2, (nl, ne)), divergence=rng.normal(0, 1e-4, (nl, nc)),
                   vorticity=rng.normal(0, 1e-4, (nl, nv)))
    return horizontal, {k: g(v.astype(np.float32)) for k, v in fields_.items()}


@pytest.mark.parametrize("cam", (0.0, 1.0))
def test_corrected_momentum_takes_the_momentum_value_word_for_word(cam):
    cp = pytest.importorskip("cupy")
    from woof import backend
    if backend.active() not in ("cuda", "mlx"):
        pytest.skip("the fork dycore's mixing kernels run on a GPU device (CUDA or Metal)")
    nl = 8
    horizontal, f = _random_horizontal(cp, nl)

    def run(theta, momentum, fixed):
        config = RRFSMixingConfig(config_horiz_mixing="2d_fixed", config_len_disp=12000.0,
                                  config_mpas_cam_coef=cam, config_h_theta_eddy_visc2=theta,
                                  config_h_mom_eddy_visc2=momentum, config_h_mom_eddy_visc4=1.1e9,
                                  config_h_theta_eddy_visc4=1.3e9, fixed_momentum_viscosity=fixed)
        out = horizontal.compute_dry_mixing_tendencies_v841(
            f["normal"], f["tangential"], f["vertical"], f["theta"], f["rho_edge"], f["divergence"],
            f["vorticity"], dt=60.0, config=config, cam_damping_levels=3)
        return {k: cp.asnumpy(getattr(out, k)).view(np.uint32)
                for k in ("kdiff", "tend_u_euler", "tend_w_euler", "tend_theta_euler")}

    native = run(130.0, 170.0, False)          # exact mode: momentum mixed at the theta value
    corrected = run(130.0, 170.0, True)        # correct mode (FQ30)
    reference = run(170.0, 170.0, False)       # native with the theta value set to the momentum value
    for name in ("tend_u_euler", "tend_w_euler"):
        assert np.array_equal(corrected[name], reference[name]), name
        assert not np.array_equal(corrected[name], native[name]), name
    for name in ("kdiff", "tend_theta_euler"):  # theta and the scalars' viscosity keep the theta value
        assert np.array_equal(corrected[name], native[name]), name
    # The switch is inert when the two values agree.
    assert all(np.array_equal(run(130.0, 130.0, True)[k], run(130.0, 130.0, False)[k]) for k in native)
