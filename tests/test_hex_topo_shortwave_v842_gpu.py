"""WRF's slope_rad / topo_shading glue on the hex MPAS v8.4.2 suite route's device pool views
(woof.hex.mpasphys.topo_shortwave_v842): it reads MPAS's own words and hands them to the column route's kernels
(woof.core.topo_radiation) on the owned cells; a sun-facing slope receives more, a shadowed cell only its diffuse
part, and the flat words come back after the surface schemes.
"""
from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from test_hex_slope_statics import RADIUS, _hex_patch

DEGRAD = np.float32(0.017453292)
DPD = np.float32(360.0 / 365.0)
JULIAN, GMT = 171.5, 0.0


def _declin(julian):
    d = np.float64
    sx = d(DPD) * ((julian - 80.0) if julian >= 80.0 else (julian + 285.0)) * d(DEGRAD)
    return np.arcsin(np.sin(23.5 * d(DEGRAD)) * np.sin(sx))


class _Engine:
    """The RRTMG shortwave engine's radconst (MPAS's declination and solar constant)."""

    def __init__(self, cp):
        self.cp = cp

    def radconst(self, julian, degrad, dpd):
        return self.cp.asarray(np.array([_declin(julian), 1361.0], dtype=np.float32))


class _Provider:
    def __init__(self, cp, mesh, height, *, halo, time_seconds, radt_seconds, albedo=0.2, julian=JULIAN):
        self.cp = cp
        nc = mesh.latCell.size

        def pad(a, fill):
            return np.concatenate([np.asarray(a, np.float32), np.full(halo, fill, np.float32)])
        lat = pad(mesh.latCell, 0.4)
        lon = pad(mesh.lonCell, 0.1)
        # MPAS's coszr: its statements at the radiation interval's midpoint (mpas_sw_prep), in binary64
        xt24 = np.fmod(time_seconds / 60.0 + 0.5 * radt_seconds / 60.0, 1440.0)
        angle = 15.0 * (GMT + xt24 / 60.0 + np.degrees(lon.astype(np.float64)) / 15.0 - 12.0) * np.float64(DEGRAD)
        declin = _declin(julian)
        coszr = (np.sin(lat) * np.sin(declin) + np.cos(lat) * np.cos(declin) * np.cos(angle)).astype(np.float32)
        swdnb = np.maximum(np.float32(900.0) * coszr, 0).astype(np.float32)
        self.flat = {"swdnb": swdnb, "gsw": (swdnb * np.float32(1 - albedo)).astype(np.float32)}
        self.diag = {"coszr": cp.asarray(coszr), "swdnb": cp.asarray(swdnb),
                     "swddif": cp.asarray((np.float32(0.25) * swdnb).astype(np.float32)),
                     "gsw": cp.asarray(self.flat["gsw"])}
        zgrid = np.stack([pad(height, -9.0), pad(height, -9.0) + 100.0])
        self.mesh = {"latCell": cp.asarray(lat), "lonCell": cp.asarray(lon), "zgrid": cp.asarray(zgrid)}
        self.session = SimpleNamespace(layout=SimpleNamespace(dimensions={"nCellsSolve": nc}))
        tables = {"mpas_atmphys_manager.curr_julday": julian, "mpas_atmphys_manager.gmt": GMT}
        self.native = SimpleNamespace(get_table=lambda name: (np.array(np.float32(tables[name])), ()))
        self.values = {"constants": {"degrad": DEGRAD, "dpd": DPD},
                       "scalar_state": {"dt_radtsw": np.float32(radt_seconds)}}
        self.rrtmg_sw_v842_resources = _Engine(cp)
        self.calls = 0

    def begin(self, call, values):
        self.calls += 1

    def commit(self):
        pass

    def __getitem__(self, key):
        return {"diag_physics": self.diag, "mesh": self.mesh, **self.values}[key]


def _service(provider, mesh, **settings):
    from woof.hex.mpasphys.topo_shortwave_v842 import TopoShortwaveService
    config = SimpleNamespace(topo_shortwave=MappingProxyType(
        {"slope_rad": 1, "topo_shading": 0, "shadlen": 25000.0, **settings}))
    session = SimpleNamespace(device_pools=provider, config=config)
    service = TopoShortwaveService(session)
    service.bind_mesh(mesh)
    return service


def _mesh(lat0, lon0, rows=11, cols=11, spacing=3000.0):
    lat, lon, cells, counts, x, y = _hex_patch(rows=rows, cols=cols, spacing=spacing, lat0=lat0, lon0=lon0)
    return SimpleNamespace(latCell=lat, lonCell=lon, cellsOnCell=cells.T.copy(), nEdgesOnCell=counts,
                           sphere_radius=RADIUS, on_a_sphere="YES"), x, y


@requires_gpu
def test_the_glue_scales_owned_cells_by_wrfs_adjustment_and_restores_the_flat_words():
    import cupy as cp
    from woof.core.topo_radiation import adjust_surface_shortwave, diffuse_fraction
    from woof.hex.slope_statics import mesh_slope_aspect

    mesh, x, y = _mesh(0.7, 0.3)
    nc, halo = mesh.latCell.size, 5
    # rises to the north: a south-facing slope at 40N, near local noon
    height = 600.0 + 0.25 * y
    time_seconds, radt = 39600.0, 1800.0
    provider = _Provider(cp, mesh, height, halo=halo, time_seconds=time_seconds, radt_seconds=radt)
    service = _service(provider, mesh)
    call = SimpleNamespace(time_seconds=time_seconds)
    halo_before = {k: cp.asnumpy(v[nc:]) for k, v in provider.diag.items()}
    held = service.radiation(call)
    # the hour angle is MPAS's coszr statement (and WRF's calc_coszen) at the interval's midpoint
    xt24 = np.fmod(time_seconds / 60.0 + 0.5 * radt / 60.0, 1440.0)
    lon_deg = cp.asnumpy(provider.mesh["lonCell"][:nc]).astype(np.float64) / np.float64(DEGRAD)
    want_hrang = 15.0 * (GMT + xt24 / 60.0 + lon_deg / 15.0 - 12.0) * np.float64(DEGRAD)
    np.testing.assert_allclose(cp.asnumpy(held["hrang"]), want_hrang, atol=1e-5)
    assert abs(held["declin"] - _declin(JULIAN)) < 1e-6
    service.adjust(call)
    gsw = cp.asnumpy(provider.diag["gsw"][:nc])
    swdnb = cp.asnumpy(provider.diag["swdnb"][:nc])
    # the column route's own adjustment on the same words, statics from the same mesh fit
    slope, azimuth = mesh_slope_aspect(mesh, cp.asnumpy(provider.mesh["zgrid"][0][:nc]).astype(np.float64))
    want_sw = cp.asarray(provider.flat["swdnb"][:nc].copy())
    want_gsw = cp.asarray(provider.flat["gsw"][:nc].copy())
    frac = diffuse_fraction(cp.asarray(cp.asnumpy(provider.diag["coszr"][:nc])), want_sw,
                            cp.zeros(nc, cp.float32), cp.asarray(provider.diag["swddif"][:nc].copy()),
                            solcon=1361.0, scheme_splits_direct_beam=True)
    np.testing.assert_array_equal(cp.asnumpy(frac), np.float32(0.25))
    adjust_surface_shortwave(want_sw, want_gsw, xlat=service.statics["xlat"],
                             coszen=provider.diag["coszr"][:nc].copy(), shadowmask=cp.zeros(nc, cp.int32),
                             diffuse_frac=frac, hrang=held["hrang"], slope=cp.asarray(slope),
                             slp_azi=cp.asarray(azimuth), declin=held["declin"])
    assert (gsw.view(np.uint32) == cp.asnumpy(want_gsw).view(np.uint32)).all()
    assert (swdnb.view(np.uint32) == cp.asnumpy(want_sw).view(np.uint32)).all()
    # a south-facing slope near noon receives more than the flat cell
    sunlit = provider.flat["swdnb"][:nc] > 1.0
    assert sunlit.all() and (gsw > provider.flat["gsw"][:nc]).all()
    service.restore(call)
    for name in ("swdnb", "gsw"):
        assert (cp.asnumpy(provider.diag[name][:nc]).view(np.uint32)
                == provider.flat[name][:nc].view(np.uint32)).all(), name
    assert (cp.asnumpy(service.swnorm).view(np.uint32) == swdnb.view(np.uint32)).all()
    for name, before in halo_before.items():
        np.testing.assert_array_equal(cp.asnumpy(provider.diag[name][nc:]), before)
    with pytest.raises(RuntimeError, match="nothing to restore"):
        service.restore(call)


@requires_gpu
def test_a_shadowed_cell_receives_only_its_diffuse_part():
    import cupy as cp
    from woof.core.topo_radiation import mesh_terrain_shadow

    mesh, x, y = _mesh(0.9, 0.3, rows=15, cols=15)
    nc = mesh.latCell.size
    # flat ground with a 2 km wall along the southern rows; the December noon sun stands 15 degrees up, south
    height = np.where(y < y.min() + 4000.0, 2600.0, 600.0)
    time_seconds, radt = 39600.0, 1800.0
    provider = _Provider(cp, mesh, height, halo=3, time_seconds=time_seconds, radt_seconds=radt, julian=355.5)
    service = _service(provider, mesh, topo_shading=1, shadlen=40000.0)
    call = SimpleNamespace(time_seconds=time_seconds)
    held = service.radiation(call)
    mask = cp.asnumpy(held["shadowmask"])
    want, _ = mesh_terrain_shadow(service.statics["ht"], service.statics["xlat"], service.statics["xlong"],
                                  *service.statics["shadow"], xtime_minutes=float(np.float32(time_seconds) / 60),
                                  gmt=GMT, radt_minutes=float(np.float32(radt) / 60), declin=held["declin"],
                                  shadlen=40000.0)
    np.testing.assert_array_equal(mask, cp.asnumpy(want))
    shadowed = (mask == 1) & (height < 1000.0)
    assert shadowed.any() and (mask[height > 1000.0] == 0).all()
    service.adjust(call)
    gsw = cp.asnumpy(provider.diag["gsw"][:nc])
    flat = provider.flat["gsw"][:nc]
    # corr = diffuse_frac on a shadowed flat cell (TOPO_RAD_ADJ), the diffuse fraction being 0.25 here
    np.testing.assert_allclose(gsw[shadowed], flat[shadowed] * np.float32(0.25), rtol=2e-7)
    lit_flat = (mask == 0) & (height < 1000.0) & (y > y.min() + 12000.0)
    assert lit_flat.any()
    np.testing.assert_allclose(gsw[lit_flat], flat[lit_flat], rtol=2.5e-7)
    service.restore(call)
    np.testing.assert_array_equal(cp.asnumpy(provider.diag["gsw"][:nc]), flat)


@requires_gpu
def test_a_checkpoint_carries_the_held_call_and_a_resume_adjusts_bit_for_bit():
    import pickle

    import cupy as cp

    mesh, x, y = _mesh(0.9, 0.3, rows=15, cols=15)
    nc = mesh.latCell.size
    height = np.where(y < y.min() + 4000.0, 2600.0, 600.0 + 0.1 * x)
    time_seconds, radt = 39600.0, 1800.0
    settings = dict(topo_shading=1, shadlen=40000.0)
    straight = _Provider(cp, mesh, height, halo=3, time_seconds=time_seconds, radt_seconds=radt, julian=355.5)
    service = _service(straight, mesh, **settings)
    call = SimpleNamespace(time_seconds=time_seconds)
    service.radiation(call)
    # sealed between steps, through the carrier's pickle
    state = pickle.loads(pickle.dumps(service.restart_state()))
    assert state["settings"] == {"slope_rad": 1, **settings}
    assert sorted(state["held"]) == ["coszen", "declin", "diffuse_frac", "hrang", "shadowmask"]
    assert all(isinstance(state["held"][k], np.ndarray) for k in service.HELD_ARRAYS)
    assert (state["held"]["shadowmask"] == 1).any()
    # the resumed run: a new session on the same cells, its next surface step before any shortwave call
    resumed = _Provider(cp, mesh, height, halo=3, time_seconds=time_seconds, radt_seconds=radt, julian=355.5)
    after = _service(resumed, mesh, **settings)
    with pytest.raises(RuntimeError, match="before any shortwave call"):
        after.adjust(call)
    assert after.restore_state(state) == {"restored": True, "cells": nc}
    later = SimpleNamespace(time_seconds=time_seconds + 300.0)
    service.adjust(later)
    after.adjust(later)
    for name in ("swdnb", "gsw"):
        a, b = cp.asnumpy(straight.diag[name]), cp.asnumpy(resumed.diag[name])
        assert (a.view(np.uint32) == b.view(np.uint32)).all(), name
        assert not np.array_equal(a[:nc], straight.flat[name][:nc]), name
    service.restore(later)
    after.restore(later)
    with pytest.raises(RuntimeError, match="still adjusted"):
        after.save = object()
        after.restart_state()
    after.save = None
    # a carrier sized for other cells is refused by name
    state["held"]["hrang"] = state["held"]["hrang"][:-1]
    with pytest.raises(ValueError, match="held hrang"):
        after.restore_state(state)
