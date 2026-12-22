"""The moving ocean member's remap (woof.hex.mpas_ocean.moving, plan M1): woof-original, no oracle.

THE BREAKAGES THESE PREVENT
---------------------------
1. A move that loses or makes water, heat, salt or a passive tracer (G-M1: each global integral
   to 1e-14 relative in binary64, correctly rounded sums).
2. A move that makes a new extreme (G-M1: remapped tracers stay within the donors' range).
3. A move that sets a lake at rest moving (G-M2, static part: zero velocity stays zero exactly,
   the ssh stays flat, a stratified state stays level-uniform), over 20 random moves.
4. A geometry that is not a function of the master (moving A -> B -> A must give A's columns
   bit for bit), and far-field cells that are not copied bit for bit.
5. New wet levels (a deeper target) left empty, or a move whose bathymetry change is beyond the
   threshold taken silently.
6. A barotropic correction that does not reach its target divergence.
7. Reference depths (M1c) that are not additive: any tiling's area x depth must sum to the reference's
   volume, so two members rest at the same volume (without partial-bottom-cell clamping).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from conftest import requires_gpu
from woof.hex.mpas_ocean import moving as mv

REF_THICKNESS = np.array([10.0, 10.0, 20.0, 20.0, 40.0, 40.0, 80.0, 80.0])
NL = REF_THICKNESS.size
NAMES = ("temperature", "salinity", "passive")


def _columns(rng, area, *, mlc=None, frac=None):
    n = area.size
    mlc = rng.integers(3, NL + 1, n) if mlc is None else np.asarray(mlc)
    frac = rng.uniform(0.3, 1.0, n) if frac is None else np.asarray(frac)
    rest = np.where(np.arange(NL)[None, :] < mlc[:, None], REF_THICKNESS[None, :], 0.0)
    rest[np.arange(n), mlc - 1] *= frac
    return mv.Columns(area=np.asarray(area, np.float64), bottom_depth=rest.sum(1),
                      max_level=mlc.astype(np.int32), resting=rest)


def _overlap(rng, ns, nt, per_row=3):
    rows, cols = [], []
    for t in range(nt):
        for j in rng.choice(ns, per_row, replace=False):
            rows.append(t)
            cols.append(int(j))
    for j in sorted(set(range(ns)) - set(cols)):
        rows.append(int(rng.integers(nt)))
        cols.append(j)
    vals = rng.uniform(1e8, 1e10, len(rows))
    m = csr_matrix((vals, (rows, cols)), shape=(nt, ns))
    m.sum_duplicates()
    return m


def _state(rng, cols, *, ssh=None, rest=False, profile=None):
    n = cols.n
    wet = np.arange(NL)[None, :] < cols.max_level[:, None]
    ssh = (np.zeros(n) if rest else rng.uniform(-0.5, 0.5, n)) if ssh is None else ssh
    big_h = cols.resting.sum(1)
    h = cols.resting * (1.0 + ssh / big_h)[:, None]
    if rest:
        t = np.broadcast_to(profile if profile is not None else np.full(NL, 12.0), (n, NL)).copy()
        tr = np.stack([t, np.full((n, NL), 35.0), np.full((n, NL), 1.0)], axis=2)
        vel = np.zeros((n, NL, 3))
    else:
        tr = np.stack([rng.uniform(-1.8, 28.0, (n, NL)), rng.uniform(33.0, 37.0, (n, NL)),
                       rng.uniform(0.0, 1.0, (n, NL))], axis=2)
        vel = rng.normal(scale=0.2, size=(n, NL, 3))
    tr = np.where(wet[..., None], tr, 0.0)
    vel = np.where(wet[..., None], vel, 0.0)
    return mv.OceanState(layer_thickness=np.where(wet, h, 0.0), tracers=tr, velocity=vel, ssh=ssh,
                         tracer_names=NAMES)


def _random_move(seed, ns=40, nt=31):
    rng = np.random.default_rng(seed)
    m = _overlap(rng, ns, nt)
    src_area = np.asarray(m.sum(axis=0)).ravel()
    tgt_area = np.asarray(m.sum(axis=1)).ravel()
    source = _columns(rng, src_area)
    target = _columns(rng, tgt_area)
    return rng, m, source, target


def _within(out, before, columns, names=NAMES):
    wet = np.arange(columns.levels)[None, :] < columns.max_level[:, None]
    for q, name in enumerate(names):
        lo, hi = before[f"{name}_range"]
        v = out[:, :, q][wet]
        assert v.min() >= lo and v.max() <= hi, name


# ---------------------------------------------------------------- the map


def test_ocean_map_closes_every_donor_and_reassigns_coastline_area():
    rng = np.random.default_rng(3)
    m = _overlap(rng, 12, 9)
    area = np.asarray(m.sum(axis=0)).ravel()
    # target 0 becomes land: its overlaps go to the donors' other targets
    keep_t = np.arange(1, 9)
    lost = float(np.asarray(m[0].sum()))
    centres = rng.normal(size=(12, 3))
    centres /= np.linalg.norm(centres, axis=1)[:, None]
    tc = rng.normal(size=(9, 3))
    tc /= np.linalg.norm(tc, axis=1)[:, None]
    om = mv.ocean_map(m, area, target_cells=keep_t, target_centres=tc, source_centres=centres)
    w = csr_matrix((om.weights, om.indices, om.indptr), shape=(om.n_target, om.n_source))
    np.testing.assert_allclose(np.asarray(w.sum(axis=0)).ravel(), area, rtol=1e-15)
    assert om.receipt["donor_closure_relative_max"] <= 4e-16
    moved = om.receipt["coastline_area_reassigned_m2"] + om.receipt["orphan_area_m2"]
    assert moved == pytest.approx(lost, rel=1e-12)
    assert np.all(np.diff(om.indices[om.indptr[0]:om.indptr[1]]) > 0)   # sorted rows


def test_ocean_map_refuses_an_orphan_without_centres():
    m = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(mv.MoveRefusal, match="wholly under"):
        mv.ocean_map(m, np.array([1.0, 1.0]), target_cells=[0])


# ---------------------------------------------------------------- the remap (device)


@requires_gpu
def test_identity_move_copies_every_cell_bit_for_bit():
    rng = np.random.default_rng(11)
    area = rng.uniform(1e8, 1e10, 25)
    cols = _columns(rng, area)
    state = _state(rng, cols)
    om = mv.ocean_map(csr_matrix(np.diag(area)), area)
    out, rec = mv.remap_state(cols, state, cols, om)
    assert rec["copied_cells"] == 25 and rec["band_cells"] == 0
    for a, b in ((out.layer_thickness, state.layer_thickness), (out.tracers, state.tracers),
                 (out.velocity, state.velocity), (out.ssh, state.ssh)):
        np.testing.assert_array_equal(a, b)


@requires_gpu
@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_g_m1_conservation_and_monotone(seed):
    rng, m, source, target = _random_move(seed)
    state = _state(rng, source)
    om = mv.ocean_map(m, source.area)
    out, rec = mv.remap_state(source, state, target, om, ssh_band_threshold_m=None)
    for key in ("volume_m3", "temperature_content", "salinity_content", "passive_content", "heat_J"):
        assert abs(rec["relative_change"][key]) <= 1e-14, (key, rec["relative_change"][key])
    _within(out.tracers, rec["before"], target)
    lam = rec["content_fixer_lambda"]
    assert all(0.0 <= v <= 1.0 for v in lam.values())
    wet = np.arange(NL)[None, :] < target.max_level[:, None]
    assert np.all(out.layer_thickness[wet] > 0) and np.all(out.layer_thickness[~wet] == 0)
    # the thicknesses are the target's geometry stretched by one ssh per column
    big_h = target.resting.sum(1)
    np.testing.assert_allclose(out.layer_thickness, target.resting * (1 + out.ssh / big_h)[:, None], rtol=1e-15)
    # every band cell carries the same offset from its donors' ssh
    w = csr_matrix((om.weights, om.indices, om.indptr), shape=(om.n_target, om.n_source))
    s_ref = (w @ state.ssh) / np.asarray(w.sum(axis=1)).ravel()
    np.testing.assert_allclose(out.ssh - s_ref, rec["ssh_band_offset_m"], atol=1e-12)


@requires_gpu
def test_the_same_words_twice():
    rng, m, source, target = _random_move(9)
    state = _state(rng, source)
    om = mv.ocean_map(m, source.area)
    a, ra = mv.remap_state(source, state, target, om, ssh_band_threshold_m=None)
    b, rb = mv.remap_state(source, state, target, om, ssh_band_threshold_m=None)
    for x, y in ((a.layer_thickness, b.layer_thickness), (a.tracers, b.tracers), (a.velocity, b.velocity),
                 (a.ssh, b.ssh)):
        np.testing.assert_array_equal(x, y)
    assert ra == rb


@requires_gpu
def test_new_wet_levels_are_counted_and_filled_from_above():
    rng = np.random.default_rng(5)
    area = np.full(6, 1e9)
    m = csr_matrix(np.diag(area))
    source = _columns(rng, area, mlc=np.full(6, 4), frac=np.ones(6))
    target = _columns(rng, area, mlc=np.array([4, 4, 4, 4, 6, 4]), frac=np.ones(6))
    state = _state(rng, source, rest=True, profile=np.linspace(20.0, 2.0, NL))
    out, rec = mv.remap_state(source, state, target, mv.ocean_map(m, area), ssh_band_threshold_m=None)
    assert rec["new_wet_levels"] == 2
    assert out.layer_thickness[4, 4] > 0 and out.layer_thickness[4, 5] > 0
    # salinity is uniform: the new levels and the fixer leave it so
    np.testing.assert_allclose(out.tracers[:, :, 1][out.layer_thickness > 0], 35.0, rtol=1e-14)
    assert abs(rec["relative_change"]["temperature_content"]) <= 1e-14


@requires_gpu
def test_refusals():
    rng, m, source, target = _random_move(2)
    state = _state(rng, source)
    om = mv.ocean_map(m, source.area)
    with pytest.raises(mv.MoveRefusal, match="ssh offset"):
        mv.remap_state(source, state, target, om, ssh_band_threshold_m=1e-9)
    with pytest.raises(mv.MoveRefusal, match="does not join"):
        mv.remap_state(target, state, target, om)
    # a non-finite tracer: its content miss (and the fixer's lambda) is NaN (torch-hex H15)
    bad = _state(rng, source)
    bad.tracers[0, 0, 0] = np.nan
    with pytest.raises(mv.MoveRefusal, match="not finite"):
        mv.remap_state(source, bad, target, om, ssh_band_threshold_m=None)
    # a target column reached by no wet donor at its top level
    dry = mv.Columns(area=source.area, bottom_depth=source.bottom_depth, max_level=np.zeros(source.n, np.int32),
                     resting=source.resting)
    with pytest.raises(mv.MoveRefusal, match="without donors"):
        mv.remap_state(dry, state, target, om, ssh_band_threshold_m=None)
    # a target cell that became ocean over the donors' land: an empty row
    rng = np.random.default_rng(6)
    area = np.full(4, 1e9)
    m = csr_matrix(np.array([[1e9, 0, 0], [0, 1e9, 0], [0, 0, 1e9], [0, 0, 0]]))
    src = _columns(rng, area[:3])
    with pytest.raises(mv.MoveRefusal, match="without donors"):
        mv.remap_state(src, _state(rng, src), _columns(rng, area), mv.ocean_map(m, src.area),
                       ssh_band_threshold_m=None)


# ---------------------------------------------------------------- moving meshes (rotations of a graded sphere)

RADIUS = 6371229.0


def _graded(level=3, zoom=3.0):
    from woof.hex.graded_mesh import graded_sphere_mesh
    return graded_sphere_mesh(level=level, zoom=zoom, radius=1.0, dtype=np.float64).arrays


def _rotation(rng, max_deg):
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.radians(rng.uniform(-max_deg, max_deg))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def _rotated(arrays, rot):
    a = dict(arrays)
    for loc in ("Cell", "Vertex", "Edge"):
        xyz = np.stack([np.asarray(arrays[c + loc], np.float64) for c in "xyz"], axis=-1) @ rot.T
        xyz /= np.linalg.norm(xyz, axis=1)[:, None]
        for i, c in enumerate("xyz"):
            a[c + loc] = xyz[:, i]
        a["lat" + loc] = np.arcsin(np.clip(xyz[:, 2], -1, 1))
        a["lon" + loc] = np.arctan2(xyz[:, 1], xyz[:, 0])
    return a


def _member(arrays, master):
    from woof.hex.mpas_ocean import global_init_v842 as gi
    geom = gi.CellGeometry.from_arrays({**arrays, "areaCell": np.asarray(arrays["areaCell"]) * RADIUS ** 2},
                                       one_based=False)
    return mv.member_columns(master, geom)


def _cells(arrays):
    from woof.hex.hydro_remap import mesh_cells
    return mesh_cells(SimpleNamespace(arrays=arrays, n_cells=len(arrays["latCell"]), attrs={}), radius_m=RADIUS)


def _master(depth_fn):
    from woof.hex.mpas_ocean import global_init_v842 as gi
    lat = np.arange(-89.75, 90.0, 0.5)
    lon = np.arange(-179.75, 180.0, 0.5)
    la, lo = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    bathy = gi.Bathymetry(lat=lat, lon=lon, elevation=-depth_fn(la, lo), source="idealised")
    opts = gi.InitOptions(vertical_grid="uniform", n_levels=10, max_depth=5000.0)
    return mv.GeometryMaster(bathymetry=bathy, options=opts)


@requires_gpu
def test_geometry_is_a_function_of_the_master():
    base = _graded()
    master = _master(lambda la, lo: 2500.0 + 1500.0 * np.sin(2 * la) * np.cos(lo))
    rot = _rotation(np.random.default_rng(1), 10.0)
    a1 = _member(base, master).fingerprint()
    _member(_rotated(base, rot), master)
    a2 = _member(base, master).fingerprint()
    assert a1 == a2


def _move(src_arrays, dst_arrays, src_cols, dst_cols, state, **kw):
    from woof.hex.moving_remap import ConservativeMap
    cm = ConservativeMap.build(_cells(src_arrays), _cells(dst_arrays))
    om = mv.ocean_map(cm.overlap, src_cols.area)
    return mv.remap_state(src_cols, state, dst_cols, om, **kw)


@requires_gpu
@pytest.mark.slow
def test_g_m2_twenty_random_moves_keep_a_lake_and_a_stratified_ocean_at_rest():
    """Flat bottom (mid-level, so cell-mean rounding cannot cross a level interface): every member's
    columns are the same, so a lake at rest must stay exactly at rest
    (zero velocity, a flat ssh within rounding, each level uniform) and conserve to 1e-14 per move."""
    base = _graded()
    master = _master(lambda la, lo: np.full_like(la, 3750.0))
    rng = np.random.default_rng(2026)
    arrays = base
    cols = _member(arrays, master)
    nl = cols.levels
    profile = np.linspace(25.0, 1.0, nl)
    wet = np.arange(nl)[None, :] < cols.max_level[:, None]
    tr = np.stack([np.broadcast_to(profile, (cols.n, nl)), np.full((cols.n, nl), 35.0)], axis=2)
    state = mv.OceanState(layer_thickness=cols.resting.copy(), tracers=np.where(wet[..., None], tr, 0.0),
                          velocity=np.zeros((cols.n, nl, 3)), ssh=np.zeros(cols.n),
                          tracer_names=("temperature", "salinity"))
    for _ in range(20):
        nxt = _rotated(arrays, _rotation(rng, 8.0))
        ncols = _member(nxt, master)
        state, rec = _move(arrays, nxt, cols, ncols, state)
        for key in ("volume_m3", "temperature_content", "salinity_content"):
            assert abs(rec["relative_change"][key]) <= 1e-14, (key, rec["relative_change"][key])
        arrays, cols = nxt, ncols
        assert np.all(state.velocity == 0.0)
        assert np.ptp(state.ssh) < 1e-9 and rec["ssh_rms_change_m"] < 1e-6
        w = np.arange(nl)[None, :] < cols.max_level[:, None]
        for k in range(nl):
            col = state.tracers[w[:, k], k, 0]
            if col.size == 0:
                continue
            assert np.ptp(col) <= 1e-12 * abs(profile[k]) + 1e-13, k
        np.testing.assert_allclose(state.tracers[:, :, 1][w], 35.0, rtol=1e-14)


# ---------------------------------------------------------------- velocity (host)


def _solid_body(arrays, axis=(0.0, 0.0, 1.0), speed=1.0):
    from woof.hex.mpas_ocean.moving import edge_normals
    xe = np.stack([np.asarray(arrays[c + "Edge"], np.float64) for c in "xyz"], axis=-1)
    u = speed * np.cross(np.asarray(axis), xe)
    return np.einsum("ek,ek->e", u, edge_normals(arrays, one_based=False))


def test_cell_vectors_recover_a_solid_body_rotation():
    a = _graded(level=4, zoom=1.0)
    n = len(a["latCell"])
    un = _solid_body(a)[:, None] * np.ones((1, 2))
    vec = mv.cell_vectors(a, un, np.full(n, 2), one_based=False)
    xc = np.stack([np.asarray(a[c + "Cell"], np.float64) for c in "xyz"], axis=-1)
    exact = np.cross(np.array([0.0, 0.0, 1.0]), xc)
    err = np.linalg.norm(vec[:, 0] - exact, axis=1)
    assert err.max() < 0.05 and np.allclose(vec[:, 0], vec[:, 1])
    back = mv.edge_velocity(a, vec, np.full(n, 2), one_based=False)
    assert np.max(np.abs(back[:, 0] - un[:, 0])) < 0.05


def test_divergence_correction_reaches_its_target():
    a = _graded(level=3, zoom=2.0)
    n = len(a["latCell"])
    rng = np.random.default_rng(4)
    mlc = np.full(n, 3)
    h = np.full((n, 3), 100.0)
    un = rng.normal(scale=0.1, size=(len(a["dvEdge"]), 3))
    area = np.asarray(a["areaCell"], np.float64)
    before = mv.transport_divergence(a, un, h, mlc, area, one_based=False)
    assert np.max(np.abs(before)) > 1e-2
    fixed, rep = mv.divergence_correction(a, un, h, mlc, area, np.zeros(n), one_based=False)
    after = mv.transport_divergence(a, fixed, h, mlc, area, one_based=False)
    assert np.max(np.abs(after)) < 1e-10 * np.max(np.abs(before))
    assert rep["components"] == 1 and rep["residual_divergence_max"] < 1e-10
    # a field already at its target is left alone
    again, rep2 = mv.divergence_correction(a, fixed, h, mlc, area, np.zeros(n), one_based=False)
    assert rep2["max_correction_m_s"] < 1e-12


def test_divergence_correction_reaches_a_nonzero_target():
    a = _graded(level=3, zoom=2.0)
    n = len(a["latCell"])
    rng = np.random.default_rng(8)
    mlc = np.full(n, 2)
    h = np.full((n, 2), 50.0)
    area = np.asarray(a["areaCell"], np.float64)
    target = rng.normal(size=n)
    target -= np.sum(target * area) / np.sum(area)        # a closed ocean's divergence integrates to zero
    fixed, rep = mv.divergence_correction(a, np.zeros((len(a["dvEdge"]), 2)), h, mlc, area, target,
                                          one_based=False)
    after = mv.transport_divergence(a, fixed, h, mlc, area, one_based=False)
    np.testing.assert_allclose(after, target, atol=1e-9 * np.max(np.abs(target)))
    assert rep["components"] == 1


# ---------------------------------------------------------------- M1b: per-cell fixer, active-region correction


@requires_gpu
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_the_fixer_keeps_each_cell_within_its_own_donors(seed):
    """THE BREAKAGE: the M1a fixer pulled a cell toward the band's donor extreme, so a cell could leave the
    range of the water it was made of (a cold cell next to a warm one warmed past every donor it has)."""
    rng, m, source, target = _random_move(seed)
    state = _state(rng, source)
    om = mv.ocean_map(m, source.area)
    out, rec = mv.remap_state(source, state, target, om, ssh_band_threshold_m=None)
    for key in ("volume_m3", "temperature_content", "salinity_content", "passive_content"):
        assert abs(rec["relative_change"][key]) <= 1e-14, (key, rec["relative_change"][key])
    kinds = rec["content_fixer_bound"]
    assert set(kinds.values()) <= {"cell", "band", "none"}
    for q, name in enumerate(NAMES):
        if kinds[name] != "cell":
            continue
        for t in range(target.n):
            donors = om.indices[om.indptr[t]:om.indptr[t + 1]]
            for k in range(int(target.max_level[t])):
                wet = donors[source.max_level[donors] > k]
                if wet.size == 0:
                    continue
                v = state.tracers[wet, k, q]
                got = out.tracers[t, k, q]
                assert v.min() - 1e-12 * abs(v.min()) <= got <= v.max() + 1e-12 * abs(v.max()), (name, t, k)
    assert any(v == "cell" for v in kinds.values())


def test_divergence_correction_leaves_inactive_edges_alone():
    a = _graded(level=3, zoom=2.0)
    n = len(a["latCell"])
    rng = np.random.default_rng(12)
    mlc = np.full(n, 2)
    h = np.full((n, 2), 80.0)
    area = np.asarray(a["areaCell"], np.float64)
    un = rng.normal(scale=0.1, size=(len(a["dvEdge"]), 2))
    lat = np.asarray(a["latCell"])
    active = lat > np.radians(30.0)
    target = mv.transport_divergence(a, un, h, mlc, area, one_based=False)
    target[active] = 0.0
    fixed, rep = mv.divergence_correction(a, un, h, mlc, area, target, one_based=False, active=active)
    coe = np.asarray(a["cellsOnEdge"])
    inactive_edges = ~active[coe[:, 0]] & ~active[coe[:, 1]]
    np.testing.assert_array_equal(fixed[inactive_edges], un[inactive_edges])
    after = mv.transport_divergence(a, fixed, h, mlc, area, one_based=False)
    assert np.max(np.abs(after[active])) < 1e-10 * np.max(np.abs(target))
    assert rep["grounded_components"] == rep["components"] >= 1


def test_divergence_correction_holds_fixed_edges_between_active_cells():
    """Copied edges at the band's edge join two active cells; held ``fixed`` they keep their velocity bit
    for bit and the other edges still reach the target divergence."""
    a = _graded(level=3, zoom=2.0)
    n = len(a["latCell"])
    rng = np.random.default_rng(13)
    mlc = np.full(n, 2)
    h = np.full((n, 2), 80.0)
    area = np.asarray(a["areaCell"], np.float64)
    un = rng.normal(scale=0.1, size=(len(a["dvEdge"]), 2))
    active = np.asarray(a["latCell"]) > np.radians(30.0)
    coe = np.asarray(a["cellsOnEdge"])
    both = active[coe[:, 0]] & active[coe[:, 1]]
    held = both & (rng.uniform(size=both.size) < 0.2)
    assert held.any()
    target = mv.transport_divergence(a, un, h, mlc, area, one_based=False)
    target[active] = 0.0
    out, _ = mv.divergence_correction(a, un, h, mlc, area, target, one_based=False, active=active, fixed=held)
    np.testing.assert_array_equal(out[held], un[held])
    after = mv.transport_divergence(a, out, h, mlc, area, one_based=False)
    assert np.max(np.abs(after[active])) < 1e-10 * np.max(np.abs(target))


# ---------------------------------------------------------------- ssh reconciliation over the ocean (M1b)


def _partial_copy_move(seed, n_copy=15, ns_band=10, nt_band=8):
    """Cells 0..n_copy-1 copied one to one (the same columns); the rest a band of random overlaps."""
    from scipy.sparse import block_diag
    rng = np.random.default_rng(seed)
    copy_area = rng.uniform(1e8, 1e10, n_copy)
    band = _overlap(rng, ns_band, nt_band)
    m = block_diag([csr_matrix(np.diag(copy_area)), band]).tocsr()
    src_area = np.asarray(m.sum(axis=0)).ravel()
    tgt_area = np.asarray(m.sum(axis=1)).ravel()
    source = _columns(rng, src_area)
    t_band = _columns(rng, tgt_area[n_copy:])
    target = mv.Columns(area=tgt_area, bottom_depth=np.concatenate([source.bottom_depth[:n_copy], t_band.bottom_depth]),
                        max_level=np.concatenate([source.max_level[:n_copy], t_band.max_level]).astype(np.int32),
                        resting=np.concatenate([source.resting[:n_copy], t_band.resting]))
    return rng, m, source, target


@requires_gpu
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ocean_reconciliation_spreads_the_band_surplus_over_the_whole_ocean(seed):
    rng, m, source, target = _partial_copy_move(seed)
    state = _state(rng, source)
    om = mv.ocean_map(m, source.area)
    out, rec = mv.remap_state(source, state, target, om, ssh_band_threshold_m=None, reconcile="ocean")
    for key in ("volume_m3", "temperature_content", "salinity_content", "passive_content", "heat_J"):
        assert abs(rec["relative_change"][key]) <= 1e-14, (key, rec["relative_change"][key])
    assert rec["copied_cells"] == 15
    shift = rec["ssh_global_shift_m"]
    assert rec["ssh_applied_offset_m"] == shift and shift != 0.0
    a_band = math.fsum(target.area[15:])
    np.testing.assert_allclose(shift * math.fsum(target.area), rec["ssh_band_offset_m"] * a_band, rtol=1e-12)
    # the copies: ssh up by the one shift, layers stretched by it, tracers and velocity word for word
    np.testing.assert_allclose(out.ssh[:15], state.ssh[:15] + shift, rtol=0, atol=1e-14)
    big_h = target.resting[:15].sum(1)
    np.testing.assert_allclose(out.layer_thickness[:15],
                               state.layer_thickness[:15] + target.resting[:15] * (shift / big_h)[:, None],
                               rtol=1e-15)
    np.testing.assert_array_equal(out.tracers[:15], state.tracers[:15])
    np.testing.assert_array_equal(out.velocity[:15], state.velocity[:15])
    # the band: its donors' ssh plus the same shift, so no step at its edge
    w = csr_matrix((om.weights, om.indices, om.indptr), shape=(om.n_target, om.n_source))
    s_ref = (w @ state.ssh) / np.asarray(w.sum(axis=1)).ravel()
    np.testing.assert_allclose(out.ssh[15:] - s_ref[15:], shift, atol=1e-12)


def test_ssh_drift_check_totals_the_shifts_and_warns_beyond_its_bound():
    receipts = [{"ssh_global_shift_m": v} for v in (0.004, -0.001, 0.003)]
    assert mv.ssh_drift_check(receipts) == pytest.approx(0.006, abs=1e-15)
    receipts.append({"ssh_global_shift_m": 0.02})
    with pytest.warns(RuntimeWarning, match="global mean ssh"):
        total = mv.ssh_drift_check(receipts)
    assert total == pytest.approx(0.026, abs=1e-15)
    assert mv.ssh_drift_check(receipts, warn_m=None) == pytest.approx(0.026, abs=1e-15)


# ---------------------------------------------------------------- reference depths (M1c)


def _reference(level=4, seed=3):
    arrays = _graded(level=level, zoom=1.0)
    cells = _cells(arrays)
    rng = np.random.default_rng(seed)
    return mv.ReferenceDepths(cells=cells, depth=rng.uniform(1000.0, 4500.0, cells.area.size))


def test_overlap_depths_hold_the_references_volume_on_any_tiling():
    """Every member cell's area x depth adds up to the reference's volume, whatever the tiling: two
    rotations of a graded mesh hold the same volume to rounding (the M1c additivity)."""
    ref = _reference()
    total = math.fsum(ref.cells.area * ref.depth)
    rng = np.random.default_rng(5)
    for rot in (np.eye(3), _rotation(rng, 20.0), _rotation(rng, 40.0)):
        cells = _cells(_rotated(_graded(), rot))
        d = mv.overlap_depths(ref, cells)
        assert np.all(np.isfinite(d))
        assert d.min() >= ref.depth.min() and d.max() <= ref.depth.max()
        assert abs(math.fsum(cells.area * d) / total - 1.0) < 1e-12


def test_overlap_depths_skip_land_tiles():
    ref = _reference()
    depth = ref.depth.copy()
    depth[::3] = np.nan
    land = mv.ReferenceDepths(cells=ref.cells, depth=depth)
    d = mv.overlap_depths(land, _cells(_graded()))
    # a cell inside one land tile has no wet depth (NaN); the rest are wet means within the tiles' range
    wet = np.isfinite(d)
    assert 0.5 < wet.mean() < 1.0
    assert d[wet].min() >= np.nanmin(depth) and d[wet].max() <= np.nanmax(depth)
    dry = mv.overlap_depths(mv.ReferenceDepths(cells=ref.cells, depth=np.full(depth.shape, np.nan)),
                            _cells(_graded()))
    assert np.all(np.isnan(dry))
    with pytest.raises(mv.MoveRefusal, match="cell polygons"):
        mv.member_columns(mv.GeometryMaster(bathymetry=None, reference=land), None)


@requires_gpu
def test_reference_depths_make_two_members_rest_at_the_same_volume():
    """Without partial-bottom-cell clamping (``min_pbc_fraction`` 0) and within the vertical grid, the
    members' resting volume is the reference's, so a move has no band offset to reconcile."""
    from woof.hex.mpas_ocean import global_init_v842 as gi
    ref = _reference()
    opts = gi.InitOptions(vertical_grid="uniform", n_levels=10, max_depth=5000.0, smooth_topography=False,
                          min_pbc_fraction=0.0)
    master = mv.GeometryMaster(bathymetry=None, options=opts, reference=ref)
    vols = []
    for rot in (np.eye(3), _rotation(np.random.default_rng(8), 25.0)):
        arrays = _rotated(_graded(), rot)
        geom = gi.CellGeometry.from_arrays({**arrays, "areaCell": np.asarray(arrays["areaCell"]) * RADIUS ** 2},
                                           one_based=False)
        cols = mv.member_columns(master, geom, cells=_cells(arrays))
        vols.append(math.fsum(cols.area * cols.resting.sum(axis=1)))
    assert abs(vols[1] / vols[0] - 1.0) < 1e-12, vols


# ---------------------------------------------------------------- the psi/chi velocity remap (M2)


def _eddy_edges(arrays, centre=(1.0, 0.3, 0.2), radius=0.3, nl=2):
    """A Gaussian streamfunction's velocity ``r x grad psi`` along the edge normals (unit sphere)."""
    xe = np.stack([np.asarray(arrays[c + "Edge"], np.float64) for c in "xyz"], axis=-1)
    c = np.asarray(centre, np.float64) / np.linalg.norm(centre)
    g = -2.0 * (xe - c) / radius ** 2 * np.exp(-np.sum((xe - c) ** 2, 1) / radius ** 2)[:, None]
    g -= np.sum(g * xe, 1)[:, None] * xe
    un = np.einsum("ek,ek->e", np.cross(xe, g), mv.edge_normals(arrays, one_based=False))
    return un[:, None] * np.ones((1, nl))


def _cell_remap(src, dst, un, nl=2):
    """The M1a velocity on ``dst``: the cells' vectors, overlap-weighted, and the edges their mean."""
    from scipy.sparse import csr_matrix as _csr
    from woof.hex.moving_remap import ConservativeMap
    w = _csr(ConservativeMap.build(_cells(src), _cells(dst)).overlap)
    ns, nt = len(src["latCell"]), len(dst["latCell"])
    vec = mv.cell_vectors(src, un, np.full(ns, nl), one_based=False)
    tot = np.asarray(w.sum(axis=1)).ravel()
    vt = (w @ vec.reshape(ns, -1)).reshape(nt, nl, 3) / tot[:, None, None]
    return w, mv.edge_velocity(dst, vt, np.full(nt, nl), one_based=False)


def _ke(arrays, u):
    return float(np.sum(0.5 * np.asarray(arrays["dvEdge"]) * np.asarray(arrays["dcEdge"]) * u[:, 0] ** 2))


def test_psichi_carries_the_grid_scale_mode_the_cells_cannot():
    """THE BREAKAGE: edges -> cell vectors -> edges loses the hexagonal C-grid's extra mode (a third of the
    edges' freedom) at every move; on the same mesh the psi/chi remap gives the edges back."""
    a = _graded(level=3, zoom=2.0)
    n = len(a["latCell"])
    un = np.random.default_rng(21).normal(scale=0.1, size=(len(a["dvEdge"]), 2))
    w, first = _cell_remap(a, a, un)
    assert np.max(np.abs(first - un)) > 1e-2
    out, rep = mv.psichi_velocity(a, un, np.full(n, 2), a, first, np.full(n, 2), w, one_based=False)
    np.testing.assert_allclose(out, un, atol=1e-6 * np.max(np.abs(un)))
    assert rep["divergence_residual_rel"] < 1e-6 and rep["circulation_residual_rel"] < 1e-6


def test_psichi_keeps_an_eddys_energy_across_a_move():
    """On a moved (rotated) graded mesh the psi/chi remap keeps far more of an eddy's kinetic energy, and is
    nearer the eddy sampled on the new mesh, than the cells' vectors (KE 0.89-0.91 against 0.67-0.69 at
    level 4; level 3 here)."""
    src = _graded(level=3, zoom=3.0)
    rng = np.random.default_rng(5)
    for _ in range(2):
        dst = _rotated(src, _rotation(rng, 3.0))
        un, exact = _eddy_edges(src, radius=0.5), _eddy_edges(dst, radius=0.5)
        w, first = _cell_remap(src, dst, un)
        ns, nt = len(src["latCell"]), len(dst["latCell"])
        out, _ = mv.psichi_velocity(src, un, np.full(ns, 2), dst, first, np.full(nt, 2), w, one_based=False)
        wt = 0.5 * np.asarray(dst["dvEdge"]) * np.asarray(dst["dcEdge"])
        err = lambda u: math.sqrt(np.sum(wt * (u[:, 0] - exact[:, 0]) ** 2) / np.sum(wt * exact[:, 0] ** 2))  # noqa: E731
        kept_pc, kept_cell = _ke(dst, out) / _ke(src, un), _ke(dst, first) / _ke(src, un)
        assert kept_pc > kept_cell + 0.05, (kept_pc, kept_cell)
        assert err(out) < 0.6 * err(first), (err(out), err(first))
        # grid-scale noise (an ocean at rest's round-off) must not grow from move to move
        noise = rng.normal(scale=1e-12, size=un.shape)
        _, nfirst = _cell_remap(src, dst, noise)
        nout, _ = mv.psichi_velocity(src, noise, np.full(ns, 2), dst, nfirst, np.full(nt, 2), w, one_based=False)
        assert _ke(dst, nout) < _ke(src, noise), (_ke(dst, nout), _ke(src, noise))


def test_psichi_keeps_rest_at_rest_and_fixed_edges_bit_for_bit():
    a = _graded(level=3, zoom=2.0)
    n, ne = len(a["latCell"]), len(a["dvEdge"])
    rng = np.random.default_rng(22)
    w, _ = _cell_remap(a, a, np.zeros((ne, 2)))
    zero, rep = mv.psichi_velocity(a, np.zeros((ne, 2)), np.full(n, 2), a, np.zeros((ne, 2)), np.full(n, 2), w,
                                   one_based=False)
    assert np.all(zero == 0.0)
    # a zero target is still reported: the regularised solve leaves a (tiny) absolute residual against it
    _, rep = mv.psichi_velocity(a, np.zeros((ne, 2)), np.full(n, 2), a, rng.normal(scale=0.1, size=(ne, 2)),
                                np.full(n, 2), w, one_based=False)
    assert rep["divergence_residual_rel"] == 0.0 and 0.0 < rep["divergence_residual_abs"] < 1e-6
    assert 0.0 < rep["circulation_residual_abs"] < 1e-6
    un = rng.normal(scale=0.1, size=(ne, 2))
    guess = un + rng.normal(scale=0.01, size=(ne, 2))
    held = np.asarray(a["latEdge"]) < np.radians(-20.0)
    out, _ = mv.psichi_velocity(a, un, np.full(n, 2), a, guess, np.full(n, 2), w, fixed=held, one_based=False)
    np.testing.assert_array_equal(out[held], guess[held])
    # a dry level stays dry: no velocity on edges below either cell's bottom
    mlc = np.where(np.asarray(a["latCell"]) > 0, 1, 2)
    out, _ = mv.psichi_velocity(a, un, mlc, a, guess, mlc, w, one_based=False)
    coe = np.asarray(a["cellsOnEdge"])
    dry = np.minimum(mlc[coe[:, 0]], mlc[coe[:, 1]]) < 2
    assert np.all(out[dry, 1] == 0.0)
    # THE BREAKAGE (pb G-M2, 2026-12-18): MPAS keeps a fill value on dry edge levels; read as velocity it
    # made 1e-2 m/s from an ocean at rest. Below the bottom the source's words must not matter.
    rest = np.zeros((ne, 2))
    rest[dry, 1] = -1.0e34
    still, _ = mv.psichi_velocity(a, rest, mlc, a, np.zeros((ne, 2)), mlc, w, one_based=False)
    assert np.all(still == 0.0)
    # ... nor the first guess's: copied edges bring the source's fill value with them
    still, _ = mv.psichi_velocity(a, rest, mlc, a, rest.copy(), mlc, w, fixed=dry, one_based=False)
    assert np.all(still == 0.0)


def test_move_pools_refuses_an_unknown_velocity_remap():
    with pytest.raises(mv.MoveRefusal, match="velocity_remap"):
        mv.move_pools({}, {}, None, velocity_remap="nearest")


@pytest.mark.parametrize("zoom", [1.0, 6.0])
def test_dual_mesh_signs_make_the_curl_divergence_free(zoom):
    """THE BREAKAGE (pb G-M2, 2026-12-18): vertex signs taken from the cells' midpoint flip where a
    stitched or strongly graded mesh's cell-to-cell line misses the Voronoi edge; the rotational part then
    carried divergence and the solve made 1e-2 m/s from an ocean at rest. ``D W^-1 C^T`` must vanish."""
    from scipy.sparse import diags
    a = _graded(level=3, zoom=zoom)
    t = mv.DualMesh.of(a, one_based=False)
    div, circ = t.operators()
    assert abs(div @ diags(1.0 / (t.dv * t.dc)) @ circ.T).max() < 1e-12
    np.testing.assert_allclose(t.triangle_area.sum(), 4 * math.pi, rtol=1e-12)
