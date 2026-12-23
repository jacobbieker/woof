"""WRF's wind-farm scheme on hex's unstructured columns (woof.hex.wind_farm,
``wind_farm_scheme = "fitch_wrf"``).

* Placement: the nearest cell centre (MPAS's rule for a point), ties to the
  lowest column, refused outside the mesh and in boundary columns; a cell's
  turbines grouped in table order exactly as on a WRF grid.
* The seam: ``wind_farm_scheme = "fitch_wrf"`` on the engine's generic column seam adds
  ``fitch_column_cells`` into the PBL slot's A-grid rates and MYNN's QKE, word
  for word what the launcher adds to the same rates, and writes POWER.
* Momentum: the cell-centre drag hex projects to edges (MPAS's
  ``tend_u_physics`` form, ``project_edges_v841_f32``) carries the cells'
  total momentum, exactly on a regular hexagonal mesh.
* Off: no key, no placement, no observer, no export -- the seam is built
  with exactly the keywords it was built with before.
* Refused by name: the wind-farm keys on the MPAS suite route (whose
  switch is --wind-farms), a non-MYNN PBL, a windturbines-ij.txt list.
"""
from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from tests.conftest import requires_gpu

F = np.float32
CURVE = "V126/3450"


def _lattice(n=9, dx=3000.0, lat0=54.0, lon0=3.0):
    """An n x n patch of cell centres ``dx`` apart (a hex-like row offset)."""
    lats, lons = [], []
    for j in range(n):
        for i in range(n):
            y = j * dx * math.sqrt(3) / 2
            x = (i + 0.5 * (j % 2)) * dx
            lats.append(lat0 + y / 111195.0)
            lons.append(lon0 + x / (111195.0 * math.cos(math.radians(lat0))))
    return np.array(lats), np.array(lons)


def _placement(n=9, dx=3000.0, interior=None, **kw):
    from woof.windfarm.cells import CellPlacement

    lat, lon = _lattice(n, dx, **kw)
    area = np.full(lat.size, dx * dx * math.sqrt(3) / 2)
    if interior is None:
        interior = np.ones(lat.size, bool)
    return CellPlacement(latitude_deg=lat, longitude_deg=lon, area_m2=area,
                         interior=interior, nominal_dx_m=dx)


def _farm_rows(placement, cells, per_cell=1, curve=CURVE):
    rows = []
    for n, c in enumerate(cells):
        for m in range(per_cell):
            rows.append({"turbine_id": f"t{n}_{m}",
                         "lat": float(placement.latitude_deg[c]) + 1e-4 * m,
                         "lon": float(placement.longitude_deg[c]),
                         "hub_height_m": 117.0, "curve": curve})
    return rows


def _write(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# placement


def test_the_tree_agrees_with_brute_force_on_random_points():
    from woof.windfarm.cells import _unit_vectors, nearest_cells

    p = _placement(15, 2000.0)
    rng = np.random.default_rng(9)
    lat = rng.uniform(p.latitude_deg.min(), p.latitude_deg.max(), 400)
    lon = rng.uniform(p.longitude_deg.min(), p.longitude_deg.max(), 400)
    cols, _ = nearest_cells(p, lat, lon)
    brute = np.argmax(_unit_vectors(lat, lon) @ p._xyz.T, axis=1)
    assert np.array_equal(cols, brute)


def test_a_point_goes_to_the_nearest_cell_centre_and_ties_to_the_lowest():
    from woof.windfarm.cells import nearest_cells

    p = _placement()
    cols, dist = nearest_cells(p, p.latitude_deg[[5, 40]] + 1e-5,
                               p.longitude_deg[[5, 40]])
    assert list(cols) == [5, 40] and (dist < 5.0).all()
    # A placement with a duplicated centre: the tie goes to the lower column.
    from woof.windfarm.cells import CellPlacement
    lat = np.append(p.latitude_deg, p.latitude_deg[7])
    lon = np.append(p.longitude_deg, p.longitude_deg[7])
    twin = CellPlacement(latitude_deg=lat, longitude_deg=lon,
                         area_m2=np.append(p.area_m2, p.area_m2[7]),
                         interior=np.ones(lat.size, bool))
    assert nearest_cells(twin, [lat[7]], [lon[7]])[0][0] == 7


def test_outside_and_boundary_turbines_are_refused_by_name():
    from woof.windfarm.cells import CellPlacementRefused, place_on_cells

    p = _placement(interior=np.arange(81) != 3)
    with pytest.raises(CellPlacementRefused, match="outside this mesh: far"):
        place_on_cells(p, [10.0], [10.0], ["far"])
    with pytest.raises(CellPlacementRefused, match="boundary columns: edge"):
        place_on_cells(p, [p.latitude_deg[3]], [p.longitude_deg[3]], ["edge"])


def test_cell_layout_groups_a_cell_in_table_order(tmp_path):
    from woof.windfarm.layout import build_cell_layout, read_turbines

    p = _placement()
    rows = _farm_rows(p, [10, 10, 20], per_cell=1)
    rows[1]["curve"] = "V117/3450"          # A, B in one cell
    rows.insert(2, dict(rows[0], turbine_id="t0_again"))  # then A again
    layout = build_cell_layout(read_turbines(_write(tmp_path / "f.csv", rows)),
                               p)
    assert (layout.ny, layout.nx) == (1, 81) and layout.projection is None
    assert list(layout.turbine_i) == [10, 10, 10, 20]
    assert list(layout.group_cell) == [10, 10, 10, 20]   # A, B, A, A
    assert list(layout.group_turbines) == [1, 1, 1, 1]
    kernel = layout.kernel_groups()
    assert list(kernel["cell"]) == [10, 10, 10, 20]


def test_the_coupling_places_tables_and_wrf_lists_and_refuses_ij(tmp_path):
    from woof.core.windfarm_coupling import (WindFarmRefused,
                                             fitch_layout_for_file)

    p = _placement()
    table = _write(tmp_path / "farm.csv", _farm_rows(p, [12, 30], per_cell=2))
    layout = fitch_layout_for_file(table, shape=p.shape, grid=p)
    assert layout.shape == (1, 81)
    assert list(layout.cell) == [12, 30] and list(layout.count) == [2, 2]
    with pytest.raises(WindFarmRefused, match="no i/j"):
        fitch_layout_for_file(table, ij=1, shape=p.shape, grid=p)
    # WRF's own list: lat lon type, with wind-turbine-1.tbl beside it.
    (tmp_path / "wind-turbine-1.tbl").write_text(
        "3\n100. 90. 0.1 2.0\n4. 0.8 100.\n12. 0.7 2000.\n25. 0.1 2000.\n")
    wrf = tmp_path / "windturbines.txt"
    wrf.write_text(f"{p.latitude_deg[40]:.6f} {p.longitude_deg[40]:.6f} 1\n"
                   f"{p.latitude_deg[40]:.6f} {p.longitude_deg[40]:.6f} 1\n")
    layout = fitch_layout_for_file(wrf, shape=p.shape, grid=p)
    assert list(layout.cell) == [40] and list(layout.count) == [2]
    with pytest.raises(WindFarmRefused, match="no i/j"):
        fitch_layout_for_file(wrf, ij=1, shape=p.shape, grid=p)


def test_interior_columns_masks_the_boundary_and_the_garbage_column():
    from types import SimpleNamespace
    from woof.hex.wind_farm import interior_columns

    mesh = SimpleNamespace(latCell=np.zeros(5),
                           bdyMaskCell=np.array([0, 0, 1, 7, 0]))
    assert list(interior_columns(mesh, is_regional=True)) == [
        True, True, False, False, True, False]
    assert interior_columns(mesh, is_regional=False).all()


# ---------------------------------------------------------------------------
# configuration


def test_the_keys_reach_the_generic_seam_and_ysu_is_refused_by_name():
    from woof.hex.physics_suites import (PhysicsSelectionRefusal,
                                         parse_override, resolve_physics)

    keys = dict(parse_override(t) for t in (
        "wind_farm_scheme=fitch_wrf", "wind_farms=/x/farm.csv",
        "windfarm_tke_factor=0.25"))
    resolved = resolve_physics("rrfs_v2_dev", keys)
    assert resolved.seam == "engine"
    engine = dict(resolved.engine_physics)
    assert engine["wind_farm_scheme"] == "fitch_wrf"
    assert engine["bl_pbl_physics"] == 5
    assert engine["wind_farms"] == "/x/farm.csv"
    with pytest.raises(PhysicsSelectionRefusal, match="needs MYNN"):
        resolve_physics(None, keys)          # the default suite runs YSU


def test_the_mpas_route_refuses_the_keys_by_name():
    from woof.hex.wind_farm import mpas_route_refusal

    assert mpas_route_refusal(["config_pbl_scheme"]) is None
    text = mpas_route_refusal(["WINDFARM_OPT", "config_dt"])
    assert "windfarm_opt" in text and "no wind-farm key" in text
    assert "--wind-farms" in text
    text = mpas_route_refusal(["wind_farm_scheme"])
    assert "wind_farm_scheme" in text and "fitch_wrf" in text


def test_the_constructor_carries_the_interior_mask_only_with_the_farm_on():
    from woof.hex import cuda_suite_physics_v841 as adapter

    rows = [r for r in adapter.load_physics_suites()]
    assert rows      # the table loads; the mapping rule is below
    values = {"n_columns": 4, "xice_threshold": 0.5}
    suite = {"selection": {"land_surface_scheme": "ruc"},
             "physics": {"bl_pbl_physics": 5}, "fractional_seaice": 1}
    original = adapter._suite_for_row
    try:
        adapter._suite_for_row = lambda name: suite
        off = adapter.constructor_values_for(
            values, row_name="x", orographic_statistics=None,
            cell_area_m2=np.ones(4), interior_column=np.zeros(4, bool))
        assert "interior_column" not in off
        suite["physics"] = {"bl_pbl_physics": 5,
                            "wind_farm_scheme": "fitch_wrf"}
        with pytest.raises(ValueError, match="needs interior_column"):
            adapter.constructor_values_for(
                values, row_name="x", orographic_statistics=None,
                cell_area_m2=np.ones(4))
        on = adapter.constructor_values_for(
            values, row_name="x", orographic_statistics=None,
            cell_area_m2=np.ones(4),
            interior_column=np.array([1, 1, 0, 0], bool))
        assert on["interior_column"].dtype == np.bool_
        assert list(on["interior_column"]) == [True, True, False, False]
    finally:
        adapter._suite_for_row = original


# ---------------------------------------------------------------------------
# momentum through the edge projection


def _regular_hex_mesh(n=12, d=1.0):
    """A doubly periodic regular hexagonal Voronoi mesh: centres on a
    triangular lattice, each edge between neighbours, its normal from the
    first cell to the second, length d/sqrt(3), centre spacing d."""
    centres = {}
    for j in range(n):
        for i in range(n):
            centres[(i, j)] = len(centres)
    edges = []
    for (i, j), c in centres.items():
        for di, dj in ((1, 0), (0, 1), (-1, 1)):
            other = centres[((i + di) % n, (j + dj) % n)]
            # lattice vectors a1 = (1, 0), a2 = (1/2, sqrt(3)/2)
            vec = np.array([di + 0.5 * dj, dj * math.sqrt(3) / 2])
            edges.append((c, other, vec / np.linalg.norm(vec)))
    return len(centres), edges, d / math.sqrt(3), d


def _project(du, dv, edges):
    """hex's project_edges_v841_f32 (rho_edge = 1) in binary64: the normal
    component of the mean of the two cells' vectors (east = x, north = y)."""
    out = np.empty((du.shape[0], len(edges)))
    for e, (c1, c2, normal) in enumerate(edges):
        out[:, e] = (0.5 * du[:, c1] * normal[0] + 0.5 * dv[:, c1] * normal[1]
                     + 0.5 * du[:, c2] * normal[0] + 0.5 * dv[:, c2] * normal[1])
    return out


def test_the_edge_projection_conserves_the_farm_momentum_on_a_regular_mesh():
    """sum_e (l_e d_e) F_e n_e == sum_c A_c F_c for any cell field F on a
    regular hexagonal mesh (Perot's identity: sum over a cell's edges of
    (l_e d_e / 2) n_e n_e^T = A_c I), so the momentum the turbines remove at
    cell centres is the momentum the edge tendencies remove."""
    ncell, edges, length, d = _regular_hex_mesh()
    area = math.sqrt(3) / 2 * d * d
    rng = np.random.default_rng(5)
    du = np.zeros((3, ncell))
    dv = np.zeros((3, ncell))
    farm = rng.choice(ncell, 25, replace=False)
    du[:, farm] = -rng.uniform(1e-3, 5e-3, (3, farm.size))
    dv[:, farm] = rng.uniform(-1e-3, 1e-3, (3, farm.size))
    edge = _project(du, dv, edges)
    weight = length * d
    normals = np.array([n for _, _, n in edges])
    via_edges = np.stack([(edge * weight * normals[:, 0]).sum(axis=1),
                          (edge * weight * normals[:, 1]).sum(axis=1)])
    via_cells = np.stack([du.sum(axis=1) * area, dv.sum(axis=1) * area])
    assert np.allclose(via_edges, via_cells, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------------------
# the seam (GPU)


def _seam(tmp_path, *, farm: bool, ncol=8, induction=None):
    from tests import mpas_column_physics_cases as cases
    from woof.core import mpas_column_suite as suite

    physics = dict(cases.selections()["pbl.mynn"])
    lat, lon = _lattice(3, 3000.0)
    lat, lon = lat[:ncol], lon[:ncol]
    if farm:
        p = _placement(3)
        rows = _farm_rows(p, [2, 4, 4], per_cell=1)
        path = _write(tmp_path / "farm.csv", rows)
        physics.update(wind_farm_scheme="fitch_wrf", wind_farms=str(path),
                       windfarm_tke_factor=0.25)
        if induction is not None:
            physics.update(windfarm_induction=induction)
    plan = suite.column_physics_plan(
        physics, n_levels=cases.NZ, dt=cases.DT, radiation_seconds=120.0,
        surface_pbl_seconds=cases.DT)
    rng = np.random.default_rng(2)
    area = np.linspace(7.0e6, 8.5e6, ncol)
    seam = suite.run_mpas_column_physics(
        physics=physics, n_levels=cases.NZ, n_columns=ncol, dt=cases.DT,
        radiation_seconds=120.0, surface_pbl_seconds=cases.DT,
        start_time=cases.START, latitude_deg=lat, longitude_deg=lon,
        terrain_height_m=rng.uniform(0.0, 50.0, ncol).astype(F),
        z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, cases.NZ + 1),
        p_top_pa=cases.P_TOP, dx_m=3000.0, cell_area_m2=area,
        surface=cases.surface(plan, ncol), statics=cases.statics(plan, ncol))
    return seam, area


def _phase1(seam):
    import cupy as cp
    from tests import mpas_column_physics_cases as cases

    fields, species = cases.profile(cp, seam.plan, seam._ncol)
    # The case's 30 levels are 667 m deep, so the hub sits below the first
    # mass level and its wind is scaled down by hub/z1 (WRF's arm): a wind
    # strong enough to turn the rotors there.
    fields["u"] = fields["u"] * cp.float32(4.0)
    fields["v"] = fields["v"] * cp.float32(4.0)
    out = seam.run_phase1(
        dt=cases.DT, u=fields["u"], v=fields["v"], theta=fields["theta"],
        pressure=fields["pressure"],
        pressure_interface=fields["pressure_interface"],
        z_interface=fields["z_interface"], w=fields["w"],
        rho_dry=fields["rho_dry"], species=species)
    return out, fields


@requires_gpu
@pytest.mark.gpu
def test_the_seam_adds_exactly_the_cells_kernel_into_mynn_rates(tmp_path):
    import cupy as cp
    from woof.core.windfarm_fitch import cell_wfdensity, launch_fitch

    off, _ = _seam(tmp_path, farm=False)
    on, area = _seam(tmp_path, farm=True)
    assert getattr(off._driver, "windfarm", None) is None
    assert "power" not in off._driver.fields
    assert off.windfarm_placement is None and off.phase2_observers == ()
    qke_before = on._driver.fields["qke"].copy()
    r_off, fields = _phase1(off)
    r_on, _ = _phase1(on)
    nz, ncol = r_off.du.shape
    # The drag the launcher adds to the MYNN-only rates, on the same columns.
    du = r_off.du.reshape(nz, 1, ncol).copy()
    dv = r_off.dv.reshape(nz, 1, ncol).copy()
    qke = off._driver.fields["qke"].copy()
    power = launch_fitch(
        fields["u"].reshape(nz, 1, ncol), fields["v"].reshape(nz, 1, ncol),
        fields["z_interface"].reshape(nz + 1, 1, ncol),
        on._driver.wind_farm.farm.layout, du, dv,
        wfdensity=cp.asarray(cell_wfdensity(area)), qke=qke, dt=60.0,
        tke_factor=0.25)
    for got, want in ((r_on.du, du), (r_on.dv, dv),
                      (on._driver.fields["qke"], qke),
                      (on._driver.fields["power"], power)):
        assert np.array_equal(cp.asnumpy(got).reshape(-1).view(np.uint32),
                              cp.asnumpy(want).reshape(-1).view(np.uint32))
    p = cp.asnumpy(on._driver.fields["power"]).reshape(-1)
    assert p[2] > 0 and p[4] > p[2] * 1.5 and p[[0, 1, 3]].sum() == 0
    assert bool(cp.any(on._driver.fields["qke"] != qke_before))


@requires_gpu
@pytest.mark.gpu
def test_the_seam_runs_wrf_48x_induction_when_asked(tmp_path):
    """windfarm_induction = 1: the seam adds exactly the induction kernel's
    drag and keeps WRF 4.8.x's THRUST beside POWER; 0 is the v4.7.1 run."""
    import cupy as cp
    from woof.core.windfarm_fitch import launch_fitch

    off, _ = _seam(tmp_path, farm=False)
    zero, _ = _seam(tmp_path, farm=True, induction=0)
    on, area = _seam(tmp_path, farm=True, induction=1)
    assert "thrust" not in zero._driver.fields
    r_off, fields = _phase1(off)
    r_zero, _ = _phase1(zero)
    r_on, _ = _phase1(on)
    nz, ncol = r_off.du.shape
    du = r_off.du.reshape(nz, 1, ncol).copy()
    dv = r_off.dv.reshape(nz, 1, ncol).copy()
    qke = off._driver.fields["qke"].copy()
    diagnostics = {}
    power = launch_fitch(
        fields["u"].reshape(nz, 1, ncol), fields["v"].reshape(nz, 1, ncol),
        fields["z_interface"].reshape(nz + 1, 1, ncol),
        on._driver.wind_farm.farm.layout, du, dv,
        cell_area=cp.asarray(area), induction=1, qke=qke, dt=60.0,
        tke_factor=0.25, diagnostics=diagnostics)
    for got, want in ((r_on.du, du), (r_on.dv, dv),
                      (on._driver.fields["qke"], qke),
                      (on._driver.fields["power"], power),
                      (on._driver.fields["thrust"], diagnostics["thrust"])):
        assert np.array_equal(cp.asnumpy(got).reshape(-1).view(np.uint32),
                              cp.asnumpy(want).reshape(-1).view(np.uint32))
    p_on = cp.asnumpy(on._driver.fields["power"]).reshape(-1)
    p_zero = cp.asnumpy(zero._driver.fields["power"]).reshape(-1)
    assert (p_on >= p_zero).all() and (p_on > p_zero).any()
    assert on._driver.wind_farm.receipt()["windfarm_induction"] == 1
    assert "THRUST" in on._driver.wind_farm.history_fields()


@requires_gpu
@pytest.mark.gpu
def test_the_seam_refuses_a_farm_without_cell_areas(tmp_path):
    from tests import mpas_column_physics_cases as cases
    from woof.core import mpas_column_suite as suite

    p = _placement(3)
    physics = dict(cases.selections()["pbl.mynn"],
                   wind_farm_scheme="fitch_wrf",
                   wind_farms=str(_write(tmp_path / "f.csv",
                                         _farm_rows(p, [2]))))
    plan = suite.column_physics_plan(
        physics, n_levels=cases.NZ, dt=cases.DT, radiation_seconds=120.0,
        surface_pbl_seconds=cases.DT)
    lat, lon = _lattice(3, 3000.0)
    with pytest.raises(ValueError, match="needs cell_area_m2"):
        suite.run_mpas_column_physics(
            physics=physics, n_levels=cases.NZ, n_columns=9, dt=cases.DT,
            radiation_seconds=120.0, surface_pbl_seconds=cases.DT,
            start_time=cases.START, latitude_deg=lat, longitude_deg=lon,
            terrain_height_m=np.zeros(9, F),
            z_interface_nominal_m=np.linspace(0.0, cases.ZTOP, cases.NZ + 1),
            p_top_pa=cases.P_TOP, dx_m=3000.0,
            surface=cases.surface(plan, 9), statics=cases.statics(plan, 9))


# ---------------------------------------------------------------------------
# the per-turbine power window (GPU)


def _fake_seam(p, nz=20, seed=4):
    import cupy as cp
    from types import SimpleNamespace

    rng = np.random.default_rng(seed)
    n = p.n_columns
    dz = rng.uniform(30.0, 80.0, (nz, n))
    zw = np.concatenate([np.zeros((1, n)), np.cumsum(dz, axis=0)]) + \
        rng.uniform(0.0, 20.0, n)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=F))  # noqa: E731
    state = SimpleNamespace(
        php=f((zw * 9.81).reshape(nz + 1, 1, n)),
        thp=f(rng.uniform(285, 300, (nz, 1, n))),
        p=f(rng.uniform(8.5e4, 1.01e5, (nz, 1, n))),
        qv=f(rng.uniform(1e-3, 9e-3, (nz, 1, n))),
        ht=f(zw[0].reshape(1, n)))
    seam = SimpleNamespace(
        _nz=nz, _ncol=n, _dt=20.0, _state=state,
        _in={"u": f(rng.normal(9, 3, (nz, 1, n))),
             "v": f(rng.normal(-1, 3, (nz, 1, n)))})
    return seam


@requires_gpu
@pytest.mark.gpu
def test_the_power_window_reads_each_turbine_column_word_for_word(tmp_path):
    """The pseudo-grid gather hands the WRF-like core's kernel exactly the
    turbine's own column: its evaluation equals the host road's on the
    seam's columns, every word, and the window folds and restarts."""
    import cupy as cp
    from woof.core.windfarm_power_diag import G, evaluate_turbines
    from woof.windfarm.layout import build_cell_layout, read_turbines
    from woof.hex.wind_farm import HexWindfarmPower

    p = _placement()
    rows = _farm_rows(p, [10, 10, 40, 77], per_cell=2)
    layout = build_cell_layout(read_turbines(_write(tmp_path / "f.csv", rows)),
                               p)
    power = HexWindfarmPower(layout, n_columns=p.n_columns)
    power.bind_cells(p)
    seam = _fake_seam(p)
    pseudo = power._gather(seam)
    got = power.diagnostic.evaluate(pseudo)
    nz, cols = seam._nz, power.columns
    host = {k: cp.asnumpy(v) for k, v in vars(seam._state).items()}
    zw = (host["php"].reshape(nz + 1, -1)[:, cols] + F(0.0)) / F(G)
    z = F(0.5) * (zw[:-1] + zw[1:]) - host["ht"].reshape(-1)[cols]
    columns = {"z": z,
               "u": cp.asnumpy(seam._in["u"]).reshape(nz, -1)[:, cols],
               "v": cp.asnumpy(seam._in["v"]).reshape(nz, -1)[:, cols],
               "theta": host["thp"].reshape(nz, -1)[:, cols],
               "p": host["p"].reshape(nz, -1)[:, cols],
               "qv": host["qv"].reshape(nz, -1)[:, cols]}
    d = power.diagnostic
    want = evaluate_turbines(
        columns, d.targets_m, d.weights, curves=d.distinct_curves,
        curve_index=d.curve_index, rated_w=d.rated_w,
        half_rho_area=d.half_rho_area, cut_out_ms=d.cut_out_ms)
    for key in ("rews", "rho", "v_eq", "power", "ct"):
        assert np.array_equal(np.asarray(got[key]).view(np.uint64),
                              np.asarray(want[key]).view(np.uint64)), key
    assert (want["power"] > 0).all()
    # The window: two folds, then a take restarts it.
    power.observe(seam)
    power.commit()
    power.observe(seam)
    power.discard()                  # an aborted step never enters
    power.observe(seam)
    power.commit()
    window = power.take_window()
    assert window["steps"] == 2 and window["seconds"] == 40.0
    assert np.allclose(window["sums"]["power"], 40.0 * want["power"])
    assert power.take_window() == {"steps": 0, "seconds": 0.0}
    # The sidecar names each turbine's own column.
    path = power.write_frame(want, window, valid_time="2020-07-10_01:00:00",
                             output_dir=tmp_path)
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        assert list(ds["grid_i"][:]) == [10] * 4 + [40] * 2 + [77] * 2
        assert ds["POWER_FARM"][...] > 0


# ---------------------------------------------------------------------------
# --wind-farms on a limited-area MPAS suite run


def _regional_mesh(n=9, dx=3000.0):
    """A limited-area patch: the outer ring of the n x n lattice is the
    boundary zone (bdyMaskCell 1, then 2 one row in), the rest interior."""
    from types import SimpleNamespace

    lat, lon = _lattice(n, dx)
    j, i = np.divmod(np.arange(n * n), n)
    ring = np.minimum.reduce([i, j, n - 1 - i, n - 1 - j])
    mask = np.where(ring == 0, 1, np.where(ring == 1, 2, 0)).astype(np.int32)
    area = np.full(lat.size, dx * dx * math.sqrt(3) / 2)
    return SimpleNamespace(arrays={"latCell": np.radians(lat), "lonCell": np.radians(lon),
                                   "areaCell": area, "bdyMaskCell": mask})


def test_the_regional_placement_is_the_woof_routes_on_the_same_cells():
    """The MPAS suite route's regional placement and the WOOF route's
    (interior_columns on the padded physics columns, as fitch_wrf and the
    solar sites build it) put every interior point in the same cell and
    refuse the same boundary and outside points."""
    from woof.hex.solar_sites import placement_of
    from woof.hex.wind_farm import regional_placement
    from woof.windfarm.cells import CellPlacementRefused, place_on_cells

    mesh = _regional_mesh()
    n = mesh.arrays["latCell"].size
    r2 = regional_placement(mesh, n)
    r1 = placement_of(mesh, is_regional=True)
    assert r1.interior.size == n + 1 and not r1.interior[-1]
    assert np.array_equal(r2.interior, r1.interior[:n])
    assert np.array_equal(r2.interior, mesh.arrays["bdyMaskCell"] == 0)
    rng = np.random.default_rng(7)
    inner = np.flatnonzero(r2.interior)
    picks = rng.choice(inner, 20)
    lat = np.degrees(mesh.arrays["latCell"][picks]) + rng.uniform(-3e-3, 3e-3, picks.size)
    lon = np.degrees(mesh.arrays["lonCell"][picks]) + rng.uniform(-3e-3, 3e-3, picks.size)
    names = [f"t{k}" for k in range(picks.size)]
    want = place_on_cells(r1, lat, lon, names)     # 300 m of jitter on 3 km cells stays inside
    assert np.array_equal(place_on_cells(r2, lat, lon, names), want)
    edge = int(np.flatnonzero(mesh.arrays["bdyMaskCell"] == 2)[0])
    point = ([np.degrees(mesh.arrays["latCell"][edge])], [np.degrees(mesh.arrays["lonCell"][edge])], ["edge"])
    for placement in (r1, r2):
        with pytest.raises(CellPlacementRefused, match="boundary columns: edge"):
            place_on_cells(placement, *point)
        with pytest.raises(CellPlacementRefused, match="outside this mesh: far"):
            place_on_cells(placement, [10.0], [10.0], ["far"])


def test_the_regional_placement_refuses_a_short_mesh():
    from woof.hex.wind_farm import regional_placement

    mesh = _regional_mesh()
    with pytest.raises(ValueError, match="against nCellsSolve"):
        regional_placement(mesh, mesh.arrays["latCell"].size + 1)
    assert regional_placement(mesh, 10).interior.size == 10


def test_the_region_door_refuses_what_the_forecast_would_before_anything_runs(tmp_path):
    from woof.hex.wind_farm import regional_door_refusal

    table = tmp_path / "farm.json"
    table.write_text("{}")
    mynn = ["--physics-suite=convection_permitting"]
    assert regional_door_refusal(mynn) is None
    assert regional_door_refusal([*mynn, "--wind-farms=off"]) is None
    assert regional_door_refusal([*mynn, f"--wind-farms={table}"]) is None
    assert "multi-card" in regional_door_refusal([*mynn, f"--wind-farms={table}"], ranks=True)
    assert "multi-card" in regional_door_refusal([*mynn, f"--wind-farms={table}", "--samehost-devices=0,1"])
    assert "no such turbine table" in regional_door_refusal([*mynn, f"--wind-farms={tmp_path / 'none.json'}"])
    assert "require MYNN" in regional_door_refusal(
        ["--physics-suite=mesoscale_reference", f"--wind-farms={table}"])
    assert "WOOF-ArWen" in regional_door_refusal([f"--wind-farms={table}"])


def _cell_table(path, mesh, cells):
    import json

    path.write_text(json.dumps(dict(
        schema="gpuwm-wind-farm.v1", types={"example": dict(curve=[[0, .8, .4], [30, .8, .4]])},
        turbines=[dict(id=f"t{k}", type="example", hub_height_m=100., rotor_diameter_m=120.,
                       latitude=float(np.degrees(mesh.arrays["latCell"][c])),
                       longitude=float(np.degrees(mesh.arrays["lonCell"][c])))
                  for k, c in enumerate(cells)])))
    return path


@requires_gpu
@pytest.mark.gpu
def test_the_voronoi_farm_takes_the_regional_placement(tmp_path):
    """With a placement the turbines stand where the host rule puts them, a
    boundary turbine is refused by name, and the drag lands only there; the
    GPU placement (no placement) agrees on interior points."""
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.wind_farm import attach_voronoi_wind_farm
    from woof.hex.wind_farm import regional_placement
    from woof.windfarm.cells import CellPlacementRefused

    mesh = _regional_mesh()
    a = mesh.arrays
    n = a["latCell"].size
    placement = regional_placement(mesh, n)
    zi = cp.broadcast_to(cp.arange(41, dtype=cp.float32)[:, None] * 10, (41, n)).copy()
    kw = dict(latitude=cp.asarray(a["latCell"], cp.float32), longitude=cp.asarray(a["lonCell"], cp.float32),
              area=cp.asarray(a["areaCell"], cp.float32), z_interface=zi)
    cells = [40, 30, 50]
    cfg = SimpleNamespace(wind_farm_table=str(_cell_table(tmp_path / "in.json", mesh, cells)), dt=1.)
    host = attach_voronoi_wind_farm(cfg, placement=placement, **kw)
    gpu = attach_voronoi_wind_farm(cfg, **kw)
    assert cp.asnumpy(host.col).tolist() == cells == cp.asnumpy(gpu.col).tolist()
    atmosphere = dict(z_interface=zi, u=cp.full((40, n), 8, cp.float32), v=cp.zeros((40, n), cp.float32),
                      rho=cp.full((40, n), 1.2, cp.float32))
    fields = dict(qke=cp.ones((40, n), cp.float32), qke_adv=cp.ones((40, n), cp.float32))
    rates = dict(du=cp.zeros((40, n), cp.float32), dv=cp.zeros((40, n), cp.float32))
    host.apply_mynn(atmosphere, fields, rates)
    touched = np.flatnonzero(cp.asnumpy(cp.any(rates["du"] != 0, axis=0)))
    assert touched.tolist() == sorted(cells)
    assert placement.interior[touched].all()
    edge = int(np.flatnonzero(a["bdyMaskCell"] == 1)[0])
    cfg = SimpleNamespace(wind_farm_table=str(_cell_table(tmp_path / "edge.json", mesh, [40, edge])), dt=1.)
    with pytest.raises(CellPlacementRefused, match=r"boundary columns: t1 \(column"):
        attach_voronoi_wind_farm(cfg, placement=placement, **kw)


# ---------------------------------------------------------------------------
# --wind-farms uswtdb cropped to a limited-area mesh


def test_the_inventory_crop_keeps_exactly_what_placement_accepts():
    """crop_to_cells keeps a point exactly when place_on_cells accepts it
    alone: interior points kept, boundary-zone and beyond-the-cut points
    dropped, a point near the edge between an interior and a boundary
    centre judged as placement judges it."""
    from woof.hex.wind_farm import regional_placement
    from woof.windfarm.cells import CellPlacementRefused, crop_to_cells, place_on_cells

    mesh = _regional_mesh()
    a = mesh.arrays
    placement = regional_placement(mesh, a["latCell"].size)
    rng = np.random.default_rng(11)
    lat0, lon0 = np.degrees(a["latCell"]), np.degrees(a["lonCell"])
    span = lambda v: (v.min() - 0.05, v.max() + 0.05)                    # noqa: E731
    lat = np.concatenate([rng.uniform(*span(lat0), 400), [10.0]])
    lon = np.concatenate([rng.uniform(*span(lon0), 400), [10.0]])
    # the midpoint of an interior centre and its nearest boundary centre: a point near the interior's edge
    inner = int(np.flatnonzero(placement.interior)[0])
    edge = int(np.argmin(np.where(placement.interior, np.inf, (lat0 - lat0[inner]) ** 2 + (lon0 - lon0[inner]) ** 2)))
    lat = np.append(lat, (lat0[inner] + lat0[edge]) / 2)
    lon = np.append(lon, (lon0[inner] + lon0[edge]) / 2)
    keep, counts = crop_to_cells(placement, lat, lon)
    accepted = []
    for k in range(lat.size):
        try:
            place_on_cells(placement, [lat[k]], [lon[k]], [f"t{k}"])
            accepted.append(True)
        except CellPlacementRefused:
            accepted.append(False)
    assert keep.tolist() == accepted
    assert 0 < counts["turbine_count"] < lat.size
    assert counts == {"input_turbine_count": lat.size, "turbine_count": int(keep.sum()),
                      "outside_domain_count": int((~keep).sum()),
                      "beyond_mesh_count": counts["beyond_mesh_count"],
                      "boundary_zone_count": counts["boundary_zone_count"]}
    assert counts["beyond_mesh_count"] >= 1 and counts["boundary_zone_count"] >= 1
    assert counts["beyond_mesh_count"] + counts["boundary_zone_count"] == counts["outside_domain_count"]
    columns = place_on_cells(placement, lat[keep], lon[keep], [f"t{k}" for k in np.flatnonzero(keep)])
    assert placement.interior[columns].all()


def test_only_the_inventory_is_cropped():
    from woof.hex.wind_farm import INVENTORY_CHOICES

    assert INVENTORY_CHOICES == ("uswtdb",)


@requires_gpu
@pytest.mark.gpu
def test_the_voronoi_farm_crops_an_inventory_and_refuses_a_table(tmp_path):
    """With crop the boundary and outside turbines are dropped and counted,
    the kept ones placed as a trimmed table would be; without it the same
    table is refused by name; a crop that keeps none gives no farm."""
    import json
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.wind_farm import attach_voronoi_wind_farm
    from woof.hex.wind_farm import WindFarm, regional_placement
    from woof.windfarm.cells import CellPlacementRefused

    mesh = _regional_mesh()
    a = mesh.arrays
    n = a["latCell"].size
    placement = regional_placement(mesh, n)
    zi = cp.broadcast_to(cp.arange(41, dtype=cp.float32)[:, None] * 10, (41, n)).copy()
    kw = dict(latitude=cp.asarray(a["latCell"], cp.float32), longitude=cp.asarray(a["lonCell"], cp.float32),
              area=cp.asarray(a["areaCell"], cp.float32), z_interface=zi)
    edge = int(np.flatnonzero(a["bdyMaskCell"] == 1)[0])
    table = _cell_table(tmp_path / "inv.json", mesh, [40, edge, 30])
    rows = json.loads(table.read_text())
    rows["turbines"].append(dict(rows["turbines"][0], id="far", latitude=10.0, longitude=10.0))
    table.write_text(json.dumps(rows))
    cfg = SimpleNamespace(wind_farm_table=str(table), dt=1.)
    crop = {}
    farm = attach_voronoi_wind_farm(cfg, placement=placement, crop=crop, **kw)
    assert farm.ids == ["t0", "t2"] and cp.asnumpy(farm.col).tolist() == [40, 30]
    assert crop == {"input_turbine_count": 4, "turbine_count": 2, "outside_domain_count": 2,
                    "beyond_mesh_count": 1, "boundary_zone_count": 1}
    trimmed = attach_voronoi_wind_farm(SimpleNamespace(
        wind_farm_table=str(_cell_table(tmp_path / "trim.json", mesh, [40, 30])), dt=1.), placement=placement, **kw)
    assert cp.asnumpy(trimmed.col).tolist() == cp.asnumpy(farm.col).tolist()
    with pytest.raises(CellPlacementRefused, match="outside this mesh: far"):
        attach_voronoi_wind_farm(cfg, placement=placement, **kw)
    with pytest.raises(ValueError, match="needs the cells' placement"):
        attach_voronoi_wind_farm(cfg, crop={}, **kw)
    wind = WindFarm(str(table), dt=1., latitude=kw["latitude"], longitude=kw["longitude"], area=kw["area"],
                    interfaces=zi, placement=placement, crop=True)
    meta = json.loads(wind.metadata())
    assert meta["turbine_count"] == 2 and meta["inventory_crop"]["outside_domain_count"] == 2
    wind.write_metadata(tmp_path / "out")
    assert json.loads((tmp_path / "out" / "wind-farms.json").read_text())["inventory_crop"] == crop
    plain = WindFarm(str(_cell_table(tmp_path / "trim2.json", mesh, [40])), dt=1., latitude=kw["latitude"],
                     longitude=kw["longitude"], area=kw["area"], interfaces=zi, placement=placement)
    assert "inventory_crop" not in json.loads(plain.metadata())
    none = WindFarm(str(_cell_table(tmp_path / "none.json", mesh, [edge])), dt=1., latitude=kw["latitude"],
                    longitude=kw["longitude"], area=kw["area"], interfaces=zi, placement=placement, crop=True)
    assert none.farm is None
    meta = json.loads(none.metadata())
    assert meta["enabled"] is False and meta["inventory_crop"]["turbine_count"] == 0


def _native_session(mesh, tmp_path):
    from types import SimpleNamespace

    a = mesh.arrays
    n = a["latCell"].size
    zgrid = np.broadcast_to(np.arange(41, dtype=np.float32)[:, None] * 10, (41, n)).copy()
    import cupy as cp   # the pools hold device arrays

    fields = {name: cp.asarray(value) for name, value in
              (("latCell", a["latCell"]), ("lonCell", a["lonCell"]), ("areaCell", a["areaCell"]), ("zgrid", zgrid))}
    session = SimpleNamespace(
        config=SimpleNamespace(selectors={"pbl": "bl_mynn"}, options={}),
        device_pools=SimpleNamespace(field=lambda group, name: fields[name]),
        layout=SimpleNamespace(dimensions={"nCellsSolve": n},
                               configs={"config_apply_lbcs": True, "config_start_time": "2026-07-15_18:00:00"}))
    output = SimpleNamespace(output=tmp_path / "out")
    return session, output


@requires_gpu
@pytest.mark.gpu
def test_the_regional_door_crops_uswtdb_and_refuses_the_same_rows_as_a_table(tmp_path, monkeypatch):
    """attach_native on a limited-area run: --wind-farms uswtdb is cropped
    (here to nothing: its turbines stand in the boundary zone and beyond the
    cut) and the WIND_FARMS receipt carries the counts; the same rows given
    as a TABLE are refused by name."""
    import json
    from types import SimpleNamespace
    import woof.hex.wind_farm as wf
    from woof.windfarm.cells import CellPlacementRefused

    mesh = _regional_mesh()
    edge = int(np.flatnonzero(mesh.arrays["bdyMaskCell"] == 2)[0])
    table = _cell_table(tmp_path / "inv.json", mesh, [edge])
    rows = json.loads(table.read_text())
    rows["turbines"].append(dict(rows["turbines"][0], id="far", latitude=10.0, longitude=10.0))
    table.write_text(json.dumps(rows))
    years = []
    real = wf.source_table
    monkeypatch.setattr(wf, "source_table", lambda choice, *, year=0: (
        years.append(year) or str(table)) if choice == "uswtdb" else real(choice, year=year))
    session, output = _native_session(mesh, tmp_path)
    farm = wf.attach_native(SimpleNamespace(wind_farms="uswtdb"), session, mesh, output,
                            dt=10., resident=True, coupling=None)
    assert years == [2026] and farm.farm is None and session.device_pools.wind_farm is None
    receipt = json.loads(output.extra_history_attrs["WIND_FARMS"])
    assert receipt["enabled"] is False
    assert receipt["inventory_crop"] == {"input_turbine_count": 2, "turbine_count": 0, "outside_domain_count": 2,
                                         "beyond_mesh_count": 1, "boundary_zone_count": 1}
    assert output.extra_history() == {}
    session, output = _native_session(mesh, tmp_path)
    with pytest.raises(CellPlacementRefused, match="outside this mesh: far"):
        wf.attach_native(SimpleNamespace(wind_farms=str(table)), session, mesh, output,
                         dt=10., resident=True, coupling=None)
