"""Anthropogenic inventory emissions into the GOCART rows (emission.inventory
served by woof.chem_inventory_frames; docs/dev/URBAN-AEROSOL-PLAN.md P1a).

The emiss_opt = 6 arithmetic itself is held bit for bit to WRF v4.7.1 by
tests/test_chem_inventory_wrf471_parity.py.  These tests hold what is new:
the GOCART PM split (speciation/gocart.v1.json), the door, the routing of
annual-inventory frames into the process, emission-rate units, column mass
conservation and positivity, on whatever GPU backend is active (CUDA or
Metal).
"""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from woof.chem_inventory_frames import (InventoryFrames, inventory_field,
                                        load_speciation, serves_emission)
from woof.chem_table import catalog, load_sets

NY, NX, NZ = 6, 7, 5


def _points():
    lat = np.linspace(40.0, 41.0, NY)[:, None] * np.ones((1, NX))
    lon = np.linspace(-3.0, -1.5, NX)[None, :] * np.ones((NY, 1))
    return lat, lon


def test_the_split_closes_pm25_and_pm10_on_the_inventory():
    """p25 + BC + oc_mfac OC is the inventory's PM2.5 and p25 + p10 + BC +
    oc_mfac OC its PM10 wherever PM2.5 >= BC + 1.8 OC (the PM sums of
    chem/module_gocart_aerosols.F add OC times oc_mfac = 1.8); both split
    outputs are never negative."""
    lat, lon = _points()
    provider = InventoryFrames(lat, lon)
    src = "synthetic-anthro"
    bc, oc, pm25, pm10 = (provider.field(src, f) for f in ("bc", "oc", "pm25", "pm10"))
    p25 = inventory_field(provider, src, "pm25_unspeciated")
    p10 = inventory_field(provider, src, "pm10_coarse")
    assert p25.shape == p10.shape == (NY, NX)
    assert np.all(p25 >= 0.0) and np.all(p10 >= 0.0)
    assert np.all(pm25 >= bc + 1.8 * oc)          # the synthetic pattern
    np.testing.assert_allclose(p25 + 1e9 * bc + 1.8e9 * oc, 1e9 * pm25, rtol=1e-12)
    np.testing.assert_allclose(p25 + p10 + 1e9 * bc + 1.8e9 * oc, 1e9 * pm10,
                               rtol=1e-12)
    # A source field passes through untouched (kg m-2 s-1).
    np.testing.assert_array_equal(inventory_field(provider, src, "bc"), bc)


def test_the_split_clamps_where_carbon_exceeds_pm25(monkeypatch):
    document, _ = load_speciation("gocart")
    spec = document["outputs"]["pm25_unspeciated"]
    assert spec["clamp_at_zero"] is True
    weights = {t["field"]: t["weight"] for t in spec["terms"]}
    assert weights == {"pm25": 1e9, "bc": -1e9, "oc": -1.8e9}
    assert document["constants"]["oc_mfac"] == 1.8
    # Carbon above PM2.5 (and PM2.5 above PM10) in some cells: both split
    # outputs are zero there and exact elsewhere.
    lat, lon = _points()
    provider = InventoryFrames(lat, lon)
    base = {"bc": 1e-11, "oc": 1e-11, "pm25": 5e-11, "pm10": 8e-11}
    over = np.zeros((NY, NX), bool)
    over[::2, ::3] = True
    def field(source, name, *_):
        value = np.full((NY, NX), base[name])
        if name == "pm25":
            value[over] = 2e-11            # < bc + 1.8 oc = 2.8e-11
        if name == "pm10":
            value[over] = 1e-11            # < pm25
        return value
    monkeypatch.setattr(provider, "field", field)
    p25 = inventory_field(provider, "synthetic-anthro", "pm25_unspeciated")
    p10 = inventory_field(provider, "synthetic-anthro", "pm10_coarse")
    assert np.all(p25[over] == 0.0) and np.all(p10[over] == 0.0)
    np.testing.assert_allclose(p25[~over], 1e9 * (5e-11 - 1e-11 - 1.8e-11), rtol=1e-12)
    np.testing.assert_allclose(p10[~over], 1e9 * 3e-11, rtol=1e-12)


def test_unknown_field_is_refused_by_name():
    lat, lon = _points()
    with pytest.raises(ValueError, match="neither a field"):
        inventory_field(InventoryFrames(lat, lon), "synthetic-anthro", "nope")


@pytest.mark.parametrize("row,field", [("bc1", "bc"), ("oc1", "oc"),
                                       ("p25", "pm25_unspeciated"),
                                       ("p10", "pm10_coarse")])
def test_the_gocart_rows_are_served_by_both_inventories(row, field):
    cat = catalog()
    species = cat.species[row]
    refs = [e for e in species.emissions if e["field"] == field]
    # CAMS-REG-ANT (opt-in) has no gridded BC or OC, so it serves only p25/p10.
    expected = ["edgar-v81", "synthetic-anthro"]
    if field not in ("bc", "oc"):
        expected = ["cams-reg-ant"] + expected
    assert sorted(e["source"] for e in refs) == expected
    for ref in refs:
        assert serves_emission(species, ref, cat.sources[ref["source"]])
    assert not serves_emission(species, refs[0], cat.sources["rave-3km"])


def test_anthro_pm_is_p25_and_p10_with_the_pm_outputs():
    table = load_sets(["anthro_pm"], ["synthetic-anthro"])
    assert sorted(r.name for r in table.rows) == ["p10", "p25"]
    assert sorted(r.name for r in table.rows_for("emission.inventory")) == ["p10", "p25"]
    cat = catalog()
    for name in ("PM2_5_DRY", "PM10"):
        assert "anthro_pm" in cat.diagnostics[name].sets


def _context(sets, sources, *, dx=3000.0):
    import cupy as cp

    table = load_sets(sets, sources)
    rng = np.random.default_rng(7)
    rho = (1.0 + 0.2 * rng.random((NZ, NY, NX))).astype(np.float32)
    dz = (40.0 + 20.0 * rng.random((NZ, NY, NX))).astype(np.float32)
    alt = (np.float32(1.0) / rho).astype(np.float32)
    lat, lon = _points()
    met = {"rho": cp.asarray(rho), "alt": cp.asarray(alt), "dz8w": cp.asarray(dz),
           "xlat": cp.asarray(lat.astype(np.float32)),
           "xlong": cp.asarray(lon.astype(np.float32))}
    fields = {row.name: cp.full((NZ, NY, NX), 1e-3, dtype=cp.float32)
              for row in table.rows}
    state = SimpleNamespace(chem=SimpleNamespace(),
                            msft=cp.ones((NY, NX), dtype=cp.float32))
    cfg = SimpleNamespace(start_time=datetime(2026, 1, 15, 0), kemit=9,
                          dx=dx, dy=dx)
    ctx = SimpleNamespace(table=table, state=state, cfg=cfg, frames=None,
                          clock=SimpleNamespace(curr_secs=0.0),
                          met=lambda name: met[name],
                          field=lambda row: fields[row.name])
    return ctx, fields, rho, dz


@requires_gpu
def test_a_step_adds_the_inventory_flux_with_wrf_units_and_closes_mass():
    """One 60 s step of emission.inventory with synthetic-anthro into
    gocart_primary + anthro_pm: each emitted row's lowest level gains
    weight x frame x alt x dt / dz8w (WRF's ug m-2 s-1 path), nothing above
    the surface level moves, every column's mass gain is the flux times dt
    (and the receipt's domain total times dt), nothing goes negative, and
    the gain in BC + 1.8 OC + p25 is the inventory's PM2.5."""
    import cupy as cp

    from woof.core import chem_inventory as inv

    ctx, fields, rho, dz = _context(["gocart_primary", "anthro_pm"],
                                    ["synthetic-anthro"])
    inv.init(ctx)
    before = {k: cp.asnumpy(v).copy() for k, v in fields.items()}
    dt = 60.0
    inv.step(ctx, dt, 1)
    lat, lon = _points()
    provider = InventoryFrames(lat.astype(np.float32), lon.astype(np.float32))
    area = 3000.0 * 3000.0
    gains = {}
    for row, field in (("bc1", "bc"), ("oc1", "oc"), ("p25", "pm25_unspeciated"),
                       ("p10", "pm10_coarse")):
        weight = 1.0 if field.startswith("pm") else 1e9
        flux = (weight * inventory_field(provider, "synthetic-anthro", field)
                ).astype(np.float32)                       # ug m-2 s-1
        after = cp.asnumpy(fields[row])
        delta = after.astype(np.float64) - before[row]
        assert np.all(after >= before[row]), row
        np.testing.assert_array_equal(after[1:], before[row][1:], err_msg=row)
        want = flux.astype(np.float64) / rho[0] * dt / dz[0]
        np.testing.assert_allclose(delta[0], want, rtol=2e-3, atol=1e-9, err_msg=row)
        column_ug = delta[0] * rho[0] * dz[0] * area
        np.testing.assert_allclose(column_ug.sum(), flux.sum() * dt * area,
                                   rtol=2e-3, err_msg=row)
        receipt = inv.source_receipt(ctx.state)["synthetic-anthro"]
        total = receipt["totals_per_second"][field] * weight
        np.testing.assert_allclose(total * dt, flux.sum() * dt * area, rtol=1e-6)
        gains[row] = delta[0]
    pm25 = 1e9 * provider.field("synthetic-anthro", "pm25")
    rho0, dz0 = rho[0].astype(np.float64), dz[0].astype(np.float64)
    np.testing.assert_allclose(gains["bc1"] + 1.8 * gains["oc1"] + gains["p25"],
                               pm25 / rho0 * dt / dz0, rtol=5e-3, atol=1e-9)
    # Rows without an inventory entry are untouched; the frames are cached.
    for row in fields:
        if row not in gains:
            np.testing.assert_array_equal(cp.asnumpy(fields[row]), before[row])
    cached = dict(ctx.state.chem.inventory_frames)
    inv.step(ctx, dt, 2)
    assert all(ctx.state.chem.inventory_frames[k] is v for k, v in cached.items())


def test_two_inventories_for_one_row_are_refused():
    from woof.core import chem_inventory as inv

    table = load_sets(["anthro_pm"], ["edgar-v81", "synthetic-anthro"])
    ctx = SimpleNamespace(table=table, frames=None)
    with pytest.raises(ValueError, match="two anthropogenic inventories"):
        inv.init(ctx)


@pytest.mark.parametrize("sets,sources", [
    (["anthro_pm"], ["edgar-v81", "synthetic-anthro"]),
    (["radm2", "cams_aq"], ["synthetic-anthro"]),
    (["radm2sorg", "anthro_pm"], ["synthetic-anthro"]),
])
def test_an_inventory_added_twice_is_found(sets, sources):
    """Two inventories on one row, or one inventory through both
    emission.radm2 and emission.inventory, would emit it twice."""
    from woof.core.chem_inventory import inventory_conflict

    assert inventory_conflict(load_sets(sets, sources))


@pytest.mark.parametrize("sets", [["gocart_primary", "anthro_pm", "smoke"],
                                  ["radm2sorg"], ["radm2"]])
def test_single_inventory_routes_are_not_conflicts(sets):
    from woof.core.chem_inventory import inventory_conflict

    assert inventory_conflict(load_sets(sets, ["synthetic-anthro"])) is None
