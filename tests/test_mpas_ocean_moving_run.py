"""The moving ocean region run end to end (woof.verify.mpas_ocean_moving, plan M1b, gates G-M2 and G-M3):
MPAS-Ocean v8.4.2 on a family of stitched members (480 km background, a 120 km cap of 800 km), the fine
region moved by up to 1.5 degrees every 3 h.  Woof-original, no oracle; the meshes come from ``rw_mpas_mesh``.

THE BREAKAGES THESE PREVENT
---------------------------
1. A move that sets a lake at rest over real relief moving (G-M2: after 20 moves max |u| < 1e-8 m/s and
   the ssh's rms about its mean < 1e-6 m).  The members' bathymetry rests at different volumes; the
   difference is spread over the whole ocean (``reconcile='ocean'``), so the global mean shifts (reported,
   bounded) and no ssh step forms at the band's edge.
2. The same for a stratified ocean at rest over a flat bottom (the absolute G-M2).
3. A move that adds to the spurious flow of a stratified ocean over relief: v8.4.2's own pressure-gradient
   error makes that ocean flow without any move (0.04 m/s in 63 h here), so G-M2 there is relative to a
   no-move control: max |u| and kinetic energy no more than 10% above the control's at every move, and
   no faster growth (deviation from plan 2.4 agreed with the coordinator 2026-12-18).
4. A move that makes spurious waves or removes the feature (G-M3, a warm-core eddy): the fast ssh
   variance and barotropic kinetic energy in the 6 h after a move (less a quadratic in time over the
   window, on the moved state's own samples) each < 1% of the feature's and < 2x the no-move control's;
   a move removes no more than 5% of the eddy's resolved kinetic energy, and with the psi/chi velocity remap
   (the default) no more than 15% of its whole kinetic energy, grid-scale mode included; the eddy runs with
   a Laplacian momentum viscosity (``EDDY_GATE_HMIX``), as the hexagonal C-grid's spurious mode cannot be
   carried by any remap.
5. Volume, heat or salt lost at a move (G-M1 inside the model, 1e-14 relative).
6. A moving region whose members rest at different volumes (M1c): with exact-overlap depths and
   ``min_pbc_fraction`` 0 a lake over relief has no band offset (< 1 micrometre) and no global shift.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.slow]

START = "2022-01-01_00:00:00"
MESH = {"background_km": 480.0, "fine_km": 120.0, "radius_km": 800.0, "transition_km": 1500.0}
#: G-M3's family: an eddy of 300 km radius needs some 5 cells across it (at 120 km a move smooths
#: away 13% of its resolved kinetic energy, at 60 km under 4%)
MESH_G_M3 = {"background_km": 240.0, "fine_km": 60.0, "radius_km": 800.0, "transition_km": 1200.0}
STEPS_PER_MOVE = 6  # 3 h at dt 30 min
N_MOVES = 20


def _mesh_tool_or_skip():
    from woof.hex import engines
    try:
        engines.resolve(engines.MESH)
    except Exception as exc:  # noqa: BLE001 -- any refusal means no tool here
        pytest.skip(f"rw_mpas_mesh is not available: {exc}")


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    _mesh_tool_or_skip()
    return tmp_path_factory.mktemp("moving-ocean-meshes")


def _family(meshes, *, bathymetry, stratified, centres, eddy=None, mesh=None, master=None):
    from woof.verify import mpas_ocean_moving as om
    tag = f"{bathymetry}.{'s' if stratified else 'h'}{'.e' if eddy else ''}{'.ref' if master is not None else ''}"
    mesh = MESH if mesh is None else mesh
    out = meshes / "_".join(f"{mesh[k]:g}" for k in sorted(mesh))
    return om.family(out, centres, master=master or om.idealised_master(bathymetry),
                     analysis=om.idealised_analysis(stratified=stratified, eddy_centre_deg=eddy), start=START,
                     tag=tag, **mesh)


def _check_g_m1(receipt):
    for key in ("volume_m3", "heat_J", "salinity_content"):
        assert abs(receipt["relative_change"][key]) <= 1e-14, (key, receipt["relative_change"][key])


@pytest.mark.parametrize("bathymetry, stratified", [("relief", False), ("flat", True)],
                         ids=["lake-over-relief", "stratified-flat"])
def test_g_m2_twenty_moves_keep_an_ocean_at_rest(meshes, bathymetry, stratified, record_property):
    from woof.verify import mpas_ocean_moving as om
    centres = om.random_walk((20.0, -40.0), N_MOVES)
    inits = _family(meshes, bathymetry=bathymetry, stratified=stratified, centres=centres)
    run = om.MovingOcean(om.namelist_config(start=START), inits, member=0)
    worst = {"umax": 0.0, "ssh_rms": 0.0}
    for k in range(1, N_MOVES + 1):
        run.advance(STEPS_PER_MOVE)
        rec = run.move_to(k)
        _check_g_m1(rec)
        assert rec["ssh_rms_change_about_mean_m"] < 1e-6, (k, rec["ssh_rms_change_about_mean_m"])
        snap = om.snapshot(run)
        worst["umax"] = max(worst["umax"], om.max_speed(snap))
        worst["ssh_rms"] = max(worst["ssh_rms"], om.ssh_stats(snap)["rms"])
    run.advance(STEPS_PER_MOVE)
    snap = om.snapshot(run)
    worst["umax"] = max(worst["umax"], om.max_speed(snap))
    worst["ssh_rms"] = max(worst["ssh_rms"], om.ssh_stats(snap)["rms"])
    record_property("worst", worst)
    record_property("cumulative_global_ssh_shift_m", run.receipts[-1]["ssh_cumulative_shift_m"])
    record_property("band_offsets_m", [r["ssh_band_offset_m"] for r in run.receipts])
    assert worst["umax"] < 1e-8, worst
    assert worst["ssh_rms"] < 1e-6, worst
    # the global mean's shift is the volume the current member rests at: bounded, not a walk
    shift = run.receipts[-1]["ssh_cumulative_shift_m"]
    assert shift == pytest.approx(om.ssh_stats(snap)["mean"], abs=1e-9)


def test_g_m2_stratified_over_relief_adds_nothing_to_the_models_own_spurious_flow(meshes, record_property):
    from woof.verify import mpas_ocean_moving as om
    centres = om.random_walk((20.0, -40.0), N_MOVES)
    inits = _family(meshes, bathymetry="relief", stratified=True, centres=centres)
    cfg = om.namelist_config(start=START)
    control = om.MovingOcean(cfg, inits, member=0)
    run = om.MovingOcean(cfg, inits, member=0)
    rows = []
    for k in range(1, N_MOVES + 2):
        control.advance(STEPS_PER_MOVE)
        run.advance(STEPS_PER_MOVE)
        if k <= N_MOVES:
            _check_g_m1(run.move_to(k))
        c, m = om.snapshot(control), om.snapshot(run)
        rows.append((om.max_speed(c), om.max_speed(m), om.kinetic_energy(c), om.kinetic_energy(m)))
    rows = np.asarray(rows)
    record_property("umax_control_moving_ke_control_moving", rows.tolist())
    assert rows[-1, 0] > 1e-3, "the control no longer shows v8.4.2's pressure-gradient error: tighten this gate"
    assert np.all(rows[:, 1] <= 1.1 * rows[:, 0]), rows[:, :2]
    assert np.all(rows[:, 3] <= 1.1 * rows[:, 2]), rows[:, 2:]
    # no faster growth: the moving run's max |u| over the second half grows no more than the control's
    half = rows.shape[0] // 2
    grow_c = rows[-1, 0] / rows[half, 0]
    grow_m = rows[-1, 1] / rows[half, 1]
    assert grow_m <= 1.1 * grow_c, (grow_m, grow_c)


@pytest.mark.parametrize("velocity_remap", ["psichi", "cell"])
def test_g_m3_moves_make_no_spurious_waves_and_keep_the_eddy(meshes, velocity_remap, record_property):
    """A 2 K warm anomaly (300 km, 600 m deep) adjusts into an eddy over a day; then three moves of up
    to 1 degree, 12 h apart, each judged over the 6 h after it against the same run without moves.  The
    eddy's kinetic energy is its resolved part (:func:`woof.verify.mpas_ocean_moving.resolved`): the
    hexagonal C-grid's extra grid-scale mode (17-35% of the energy in this spin-up) is not the feature
    and no move can carry it.  The ocean is damped (:data:`woof.verify.mpas_ocean_moving.EDDY_GATE_HMIX`,
    del2 5000 m^2/s, user decision 2026-12-20) so that mode does not hold the feature's energy."""
    from woof.verify import mpas_ocean_moving as om
    eddy = (20.0, -40.0)
    n_moves, spin, gap = 3, 48, 24  # steps of 30 min
    centres = om.random_walk(eddy, n_moves, step_deg=1.0, seed=7)
    inits = _family(meshes, bathymetry="flat", stratified=True, centres=centres, eddy=eddy, mesh=MESH_G_M3)
    cfg = om.namelist_config(om.EDDY_GATE_HMIX, start=START)
    points = om.disc_points(eddy, 600.0, 60.0)

    def observe(run, series):
        snap = om.snapshot(run)
        ke = om.kinetic_energy_parts(snap, om.region_edges(snap, eddy, 600.0))
        series.append((snap["seconds"], om.probe_ssh(snap, points), ke["total"], ke["barotropic"]))

    control = om.MovingOcean(cfg, inits, member=0)
    run = om.MovingOcean(cfg, inits, member=0, velocity_remap=velocity_remap)
    s_c, s_m, pre, post = [], [], [], []
    control.advance(spin, every=1, observe=lambda r: observe(r, s_c))
    run.advance(spin, every=1, observe=lambda r: observe(r, s_m))
    for k in range(1, n_moves + 1):
        snap = om.snapshot(run)
        region = om.region_edges(snap, eddy, 600.0)
        pre.append((snap["seconds"], om.kinetic_energy_parts(om.resolved(run, snap), region)["total"],
                    float(np.var(om.probe_ssh(snap, points))), om.kinetic_energy_parts(snap, region)["total"]))
        _check_g_m1(run.move_to(k))
        moved = om.snapshot(run)
        # the moved edges as the move made them (resolving them again would smooth twice)
        post.append(om.kinetic_energy_parts(moved, om.region_edges(moved, eddy, 600.0))["total"])
        s_m[-1] = None  # the sample at the move's time is the moved state's
        observe(run, s_m)
        s_m = [x for x in s_m if x is not None]
        control.advance(gap, every=1, observe=lambda r: observe(r, s_c))
        run.advance(gap, every=1, observe=lambda r: observe(r, s_m))

    def arrays(series):
        t = np.asarray([x[0] for x in series])
        return t, np.stack([x[1] for x in series]), np.asarray([x[2] for x in series]), \
            np.asarray([x[3] for x in series])

    t_c, ssh_c, _, bt_c = arrays(s_c)
    t_m, ssh_m, _, bt_m = arrays(s_m)
    np.testing.assert_array_equal(t_c, t_m)
    report = []
    for (t0, ke0, var0, ke0_full), ke1 in zip(pre, post):
        # the 6 h after the move on the moved state's own samples, less a quadratic in time: the
        # variability faster than about 3 h (a probe point that falls in another cell makes no step)
        w = (t_m >= t0) & (t_m <= t0 + 6 * 3600.0)
        r = {name: (om.window_residual(t_c[w], c[w]), om.window_residual(t_m[w], m[w])) for name, c, m in
             (("ssh", ssh_c, ssh_m), ("bt", bt_c, bt_m))}
        ssh_hp_c = float(np.mean(r["ssh"][0] ** 2))
        ssh_hp_m = float(np.mean(r["ssh"][1] ** 2))
        bt_hp_c = float(np.max(np.abs(r["bt"][0])))
        bt_hp_m = float(np.max(np.abs(r["bt"][1])))
        kept = float(ke1 / ke0)
        report.append({"t": t0, "feature_ssh_var": var0, "ssh_hp_var": [ssh_hp_c, ssh_hp_m], "feature_ke": ke0,
                       "bt_ke_hp": [bt_hp_c, bt_hp_m], "ke_kept": kept, "ke_kept_of_full": float(ke1 / ke0_full),
                       "velocity_remap": velocity_remap})
        assert ssh_hp_m < 0.01 * var0, report[-1]
        assert ssh_hp_m < 2.0 * ssh_hp_c + 1e-6 * var0, report[-1]
        assert bt_hp_m < 0.01 * ke0, report[-1]
        assert bt_hp_m < 2.0 * bt_hp_c + 1e-6 * ke0, report[-1]
        assert kept >= 0.95, report[-1]
        # no move makes kinetic energy: the whole KE after a move never exceeds the whole KE before it (a
        # resolved-KE ratio above 1 is the grid-scale mode the psi/chi remap carries, not new energy)
        assert report[-1]["ke_kept_of_full"] <= 1.0, report[-1]
        if velocity_remap == "psichi":
            # the psi/chi remap carries the grid-scale mode too: judged on the whole KE (0.870-0.969 on pb
            # CUDA, 2026-12-19; the cell remap keeps 0.798-0.941 of it)
            assert report[-1]["ke_kept_of_full"] >= 0.85, report[-1]
    record_property("g_m3", report)
    assert math.isfinite(sum(r["ke_kept"] for r in report))


def test_m1c_exact_overlap_members_rest_at_one_volume(meshes, record_property):
    """The moving region's master (exact-overlap depths of a reference tiling, ``min_pbc_fraction`` 0):
    a lake over relief moved 10 times has no band offset to reconcile (with v8.4.2's 0.1 and raster cell
    means the same walk's offsets are 2-66 cm), so the global mean stays put; the receipts name the master."""
    from woof.hex.mpas_ocean import moving as mv
    from woof.verify import mpas_ocean_moving as om
    n_moves = 10
    centres = om.random_walk((20.0, -40.0), n_moves)
    master = om.idealised_master("relief", reference_grid=om.uniform_mesh(meshes / "reference", 120.0))
    assert master.options.min_pbc_fraction == mv.MOVING_MIN_PBC_FRACTION == 0.0
    inits = _family(meshes, bathymetry="relief", stratified=False, centres=centres, master=master)
    run = om.MovingOcean(om.namelist_config(start=START), inits, member=0, master=master)
    umax = 0.0
    for k in range(1, n_moves + 1):
        run.advance(STEPS_PER_MOVE)
        rec = run.move_to(k)
        _check_g_m1(rec)
        assert rec["geometry_master"]["min_pbc_fraction"] == 0.0
        assert rec["geometry_master"]["cell_depths"].startswith("exact overlap")
        umax = max(umax, om.max_speed(om.snapshot(run)))
    offsets = [r["ssh_band_offset_m"] for r in run.receipts]
    record_property("band_offsets_m", offsets)
    record_property("cumulative_global_ssh_shift_m", run.receipts[-1]["ssh_cumulative_shift_m"])
    assert max(abs(v) for v in offsets) < 1e-6, offsets
    assert abs(run.receipts[-1]["ssh_cumulative_shift_m"]) < 1e-7
    assert umax < 1e-8, umax
