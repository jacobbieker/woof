"""The moving ocean region carried by the controller (plan M2): the coupled MPAS-Ocean across a move of
``woof hex moving run``, checkpoint/resume of the ocean pools, each member's own ocean init, and G-M4 (a
translating eddy followed by the moving fine region against a uniform-fine reference).  Woof-original, no
oracle; meshes come from ``rw_mpas_mesh`` (never committed).

THE BREAKAGES THESE PREVENT
---------------------------
1. A moving segment's coupled ocean that starts again from its member's init (the carried ocean dropped) or
   that is refused: the move's map must carry it (``restore_state(..., weights=)``), conserving volume, heat
   and salt (G-M1, 1e-14) with its clock and window count, and the atmosphere's window sums remapped so a
   move inside a window loses no flux.
2. A moving run resumed from a checkpoint (crash recovery, a stay) that is not the straight run: every pool
   word, the clock and the move receipts come back, before or after a move, bit for bit.
3. A family whose members share one ocean init (a move needs each member's own, culled from its mesh), or
   whose members' depths come from different tilings (each member's init names the case's reference grid).
4. A moving region that loses or misplaces the feature it follows (G-M4): a well-resolved warm-core eddy
   (600 km, ~20 fine cells across, momentum del2 5000 m^2/s) drifting west for 60 days (CUDA; 10 days
   elsewhere), the fine cap moved after it: centre within half a fine cell and
   surface potential energy within 10% of the same eddy on a uniform mesh at the cap's spacing; kinetic
   energy, averaged over an inertial period, no more than ``G_M4_KE_LIMIT`` below the same family's first
   member run without moves (one-sided, user decision 2026-12-18); G-M1 at every move.  The eddy first
   leaves its member's centre after about 16 days, so the 10-day run tests the no-move path only; the
   moves are gated on CUDA.
5. A family whose meshes leave v8.4.2's 60 km preset del4 (3.24e12 m^4/s, scaleWithMesh, 30 min) unstable:
   the version-1 template's near-cocircular quads (dvEdge/dcEdge 0.044) blew it up on day 2.  Every member's
   stiffest del4 mode stays under half the explicit limit (``del4_stiffness``), a stale version-1 template is
   refused, and the preset runs across a move (16 days on CUDA, 4 elsewhere).
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from conftest import requires_gpu

START = "2022-01-01_00:00:00"
MESH = {"background_km": 480.0, "fine_km": 120.0, "radius_km": 800.0, "transition_km": 1500.0}


def _mesh_tool_or_skip():
    from woof.hex import engines
    try:
        engines.resolve(engines.MESH)
    except Exception as exc:  # noqa: BLE001 -- any refusal means no tool here
        pytest.skip(f"rw_mpas_mesh is not available: {exc}")


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    _mesh_tool_or_skip()
    return tmp_path_factory.mktemp("moving-ocean-m2")


def _family(meshes, centres, *, eddy=None, mesh=None, tag="m2", master=None):
    from woof.verify import mpas_ocean_moving as om
    mesh = MESH if mesh is None else mesh
    out = meshes / "_".join(f"{mesh[k]:g}" for k in sorted(mesh))
    return om.family(out, centres, master=master or om.idealised_master("flat"),
                     analysis=om.idealised_analysis(stratified=True, eddy_centre_deg=eddy), start=START, tag=tag,
                     **mesh)


def _check_g_m1(receipt):
    for key in ("volume_m3", "heat_J", "salinity_content"):
        assert abs(receipt["relative_change"][key]) <= 1e-14, (key, receipt["relative_change"][key])


def _words(run) -> dict:
    from woof.hex.mpas_ocean import moving as mv
    out = {}
    for pool in ("state", "tracers"):
        for name, value in run.pools[pool].items():
            if value is not None and hasattr(value, "shape"):
                out[f"{pool}/{name}"] = np.asarray(mv._host_array(value)).copy()
    return out


# ---------------------------------------------------------------- the controller's pieces (host only)


def test_each_member_gets_its_own_ocean_init_and_the_mode():
    from woof.hex.moving_run import member_ocean_arguments
    case = {"mpas_ocean": {"reference_grid": "ref.grid.nc"}, "physics_args": [], "mesh": {"fine_km": 15}}
    member = {"name": "m1", "ocean_init": "/f/m1.ocean.init.nc"}
    assert member_ocean_arguments(case, member) == ["--ocean-mode", "mpas-ocean", "--mpas-ocean-init",
                                                    "/f/m1.ocean.init.nc"]
    assert member_ocean_arguments(case, member, ["--ocean-mode", "mpas-ocean"]) == [
        "--mpas-ocean-init", "/f/m1.ocean.init.nc"]
    with pytest.raises(SystemExit, match="its own --mpas-ocean-init"):
        member_ocean_arguments(case, member, ["--mpas-ocean-init", "/f/one.nc"])
    with pytest.raises(SystemExit, match="--ocean-mode"):
        member_ocean_arguments(case, member, ["--ocean-mode", "pwp"])
    with pytest.raises(SystemExit, match="sea ice"):
        member_ocean_arguments(case, member, ["--mpas-ocean-sea-ice", "mpas-seaice"])
    with pytest.raises(SystemExit, match="no ocean init"):
        member_ocean_arguments(case, {"name": "m2"})
    # no mpas_ocean block: nothing added (every other moving run unchanged)
    assert member_ocean_arguments({"physics_args": [], "mesh": {}}, {"name": "m3"}) == []


def test_member_ocean_init_names_the_case_reference(tmp_path):
    from woof.hex.moving_case import MovingCaseError
    from woof.hex.moving_members import member_ocean_argv
    case = {"_path": str(tmp_path / "case.json"),
            "mpas_ocean": {"reference_grid": "ref.grid.nc", "vertical_grid": "uniform", "analysis": "/a/h.npz"}}
    argv = member_ocean_argv(case, tmp_path, "m1")
    assert argv[1:3] == ["-m", "woof.hex.mpas_ocean.global_init_v842"]
    assert argv[argv.index("--moving-reference") + 1] == str(tmp_path / "ref.grid.nc")
    assert argv[argv.index("--atm-grid") + 1] == str(tmp_path / "m1.grid.nc")
    assert argv[argv.index("--vertical-grid") + 1] == "uniform"
    assert argv[argv.index("--analysis") + 1] == "/a/h.npz"
    with pytest.raises(MovingCaseError, match="reference_grid is required"):
        member_ocean_argv(dict(case, mpas_ocean={"vertical_grid": "uniform"}), tmp_path, "m1")
    with pytest.raises(MovingCaseError, match="unknown keys"):
        member_ocean_argv(dict(case, mpas_ocean={"reference_grid": "r", "min_pbc_fraction": 0.1}), tmp_path, "m1")


@pytest.mark.slow
def test_a_members_coupled_ocean_init_takes_the_reference_depths(meshes, tmp_path, monkeypatch):
    """``global_init_v842 --moving-reference``: a member's coupled ocean from the moving region's master
    (exact-overlap depths, ``min_pbc_fraction`` 0, named in the report); the reference's tile depths are
    kept beside the members and used again for the next member."""
    from netCDF4 import Dataset

    from woof.hex.mpas_ocean import global_init_v842 as gi
    from woof.verify import mpas_ocean_moving as om
    grid = om.uniform_mesh(meshes / "atm", 480.0)
    reference = om.uniform_mesh(meshes / "reference", 240.0)
    with Dataset(grid) as ds:
        lat = np.asarray(ds.variables["latCell"][:], np.float64)
    atm_init = tmp_path / "atm.init.nc"
    with Dataset(atm_init, "w") as ds:
        ds.createDimension("nCells", lat.size)
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        ds.createVariable("landmask", "i4", ("nCells",))[:] = (np.abs(lat) > np.radians(60.0)).astype(np.int32)
        ds.createVariable("xice", "f4", ("Time", "nCells"))[0, :] = 0.0
        x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        x[0, :] = np.array(list(START.ljust(64)), dtype="S1")
    master = om.idealised_master("relief")
    b = master.bathymetry
    np.savez(tmp_path / "bathy.npz", lat=b.lat, lon=b.lon, elevation=b.elevation, source="idealised relief")
    a = om.idealised_analysis(stratified=True)
    np.savez(tmp_path / "analysis.npz", lat=a.lat, lon=a.lon, depth=a.depth, temperature=a.temperature,
             salinity=a.salinity, temperature_kind="potential")
    argv = ["--atm-grid", str(grid), "--atm-init", str(atm_init), "--bathymetry", str(tmp_path / "bathy.npz"),
            "--analysis", str(tmp_path / "analysis.npz"), "--moving-reference", str(reference)]
    assert gi.main([*argv, "--out-dir", str(tmp_path / "m1"), "--name", "m1"]) == 0
    cache = tmp_path / "m1" / f"{reference.name}.reference-depths.npz"
    assert cache.is_file()
    report = gi.build_coupled_ocean(atm_grid=grid, atm_init=atm_init, out_dir=tmp_path / "m2", name="m2",
                                    bathymetry=b, analysis=a, moving_reference=gi._moving_reference(
                                        reference, tmp_path / "bathy.npz", b, tmp_path / "m1"))
    assert report["geometry_master"]["min_pbc_fraction"] == 0.0
    assert report["geometry_master"]["cell_depths"].startswith("exact overlap")
    # the cached depths are used again: no raster means are taken for the reference a second time
    monkeypatch.setattr(gi, "bathymetry_cell_means", lambda *a, **k: (_ for _ in ()).throw(AssertionError("again")))
    again = gi._moving_reference(reference, tmp_path / "bathy.npz", b, tmp_path / "m1")
    np.testing.assert_array_equal(again.depth, np.load(cache)["depth"])


def test_a_move_is_refused_where_it_cannot_carry_the_ocean():
    from woof.hex.coupled.hex_atmosphere import MODE, MpasOceanCoupled, MpasOceanRefusal
    saved = {"mode": MODE, "options": {"init": "a.nc", "coupling_seconds": 1800.0}, "ice": None}
    weights = object()
    run = MpasOceanCoupled({"init": "a.nc", "coupling_seconds": 1800.0})
    with pytest.raises(MpasOceanRefusal, match="own ocean init"):
        run.restore_state(saved, weights=weights)
    with pytest.raises(MpasOceanRefusal, match="overlap map, not donors"):
        MpasOceanCoupled({"init": "b.nc", "coupling_seconds": 1800.0}).restore_state(saved, donors=np.arange(3))
    with pytest.raises(MpasOceanRefusal, match="sea ice"):
        MpasOceanCoupled({"init": "b.nc", "coupling_seconds": 1800.0}).restore_state(
            dict(saved, ice={"x": 1}), weights=weights)
    with pytest.raises(MpasOceanRefusal, match="window, physics mode or namelist"):
        MpasOceanCoupled({"init": "b.nc", "coupling_seconds": 3600.0}).restore_state(saved, weights=weights)
    ok = MpasOceanCoupled({"init": "b.nc", "coupling_seconds": 1800.0})
    ok.restore_state(saved, weights=weights)
    assert ok._pending_move == (saved, weights)
    assert MpasOceanCoupled.moves_with_weights is True


# ---------------------------------------------------------------- the model (GPU)


@requires_gpu
@pytest.mark.slow
def test_a_resumed_moving_run_is_the_straight_run(meshes):
    """Checkpoint (pickled) before a move and between moves; each resumed run ends on the straight run's words."""
    from woof.verify import mpas_ocean_moving as om
    centres = [(20.0, -40.0), (21.0, -41.0), (20.5, -42.0)]
    inits = _family(meshes, centres, eddy=(20.0, -40.0))
    cfg = om.namelist_config(start=START)
    straight = om.MovingOcean(cfg, inits)
    straight.advance(4)
    straight.move_to(1)
    straight.advance(3)
    straight.move_to(2)
    straight.advance(2)

    run = om.MovingOcean(cfg, inits)
    run.advance(4)
    a = om.MovingOcean.resume(cfg, inits, pickle.loads(pickle.dumps(run.checkpoint())))
    a.move_to(1)
    a.advance(2)
    b = om.MovingOcean.resume(cfg, inits, pickle.loads(pickle.dumps(a.checkpoint())))
    assert b.member == 1 and len(b.receipts) == 1
    b.advance(1)
    b.move_to(2)
    b.advance(2)
    assert b.clock.now == straight.clock.now and b.clock.start == straight.clock.start
    want, got = _words(straight), _words(b)
    assert want.keys() == got.keys()
    for k in want:
        np.testing.assert_array_equal(got[k], want[k], err_msg=k)
    assert [r["ssh_cumulative_shift_m"] for r in b.receipts] == [r["ssh_cumulative_shift_m"]
                                                                 for r in straight.receipts]


@requires_gpu
@pytest.mark.slow
def test_a_move_between_identical_members_keeps_the_kinetic_energy(meshes):
    """Two members built for the same centre are the same mesh: a move between them must keep the kinetic
    energy (2026-12-20 root cause of G-M4's KE loss: the move's stages -- remap, psi/chi, the transport
    correction and the restart -- are lossless here, while the cell vectors alone drop the hexagonal
    C-grid's grid-scale mode, which no other mesh can hold)."""
    from woof.verify import mpas_ocean_moving as om
    centre = (20.0, -40.0)
    # its own directory: the module's family directory keeps member files other tests built for other centres
    inits = _family(meshes / "identical", [centre, centre], eddy=centre, tag="ident")
    cfg = om.namelist_config(start=START)
    kept = {}
    for remap in ("psichi", "cell"):
        run = om.MovingOcean(cfg, inits, velocity_remap=remap)
        run.advance(48)
        before = om.kinetic_energy(om.snapshot(run))
        receipt = run.move_to(1)
        _check_g_m1(receipt)
        kept[remap] = om.kinetic_energy(om.snapshot(run)) / before
    assert abs(kept["psichi"] - 1.0) <= 1e-8, kept
    assert kept["cell"] <= kept["psichi"], kept


@requires_gpu
@pytest.mark.slow
def test_the_coupled_ocean_is_carried_across_a_move(meshes):
    """MpasOceanCoupled's move: the previous member's coupled ocean (two windows run) into the next member's
    own init by the move's overlap map; G-M1, the clock and the windows carried; the atmosphere's window sums
    remapped conservatively; the receipt has the drift guard's cumulative shift."""
    import cupy as cp

    from woof.hex.coupled import hex_atmosphere as ha
    from woof.hex.moving_remap import ConservativeMap
    from woof.verify import mpas_ocean_moving as om
    centres = [(20.0, -40.0), (21.0, -41.5)]
    inits = _family(meshes, centres, eddy=(20.0, -40.0))
    window = 3600.0
    source = ha.build_ocean(inits[0], window_s=window, start_time=START)
    for _ in range(2):
        source.run_window(cp.zeros((source.n_cells_solve, source.idx.nx2o), dtype=np.float64))
    grids = [str(p).replace(".init.nc", ".grid.nc") for p in inits]
    weights = ConservativeMap.build(om.grid_cells(grids[0]), om.grid_cells(grids[1]))
    n_s, n_t = weights.overlap.shape[1], weights.overlap.shape[0]
    rng = np.random.default_rng(3)
    acc = {k: rng.uniform(0.5, 2.0, n_s) for k in ha.EXPORT_ORDER}
    saved = {"mode": ha.MODE, "options": {"init": str(inits[0]), "coupling_seconds": window}, "ice": None,
             "ocean": ha.ocean_snapshot(source), "acc": acc, "acc_s": 1800.0, "atm_steps": 7, "windows": 2,
             "books": [{"window": 1}, {"window": 2}], "runoff_prev": None, "seq_diag": None, "moves": []}
    saved = pickle.loads(pickle.dumps(saved))

    run = ha.MpasOceanCoupled({"init": str(inits[1]), "coupling_seconds": window})
    run.restore_state(saved, weights=weights)
    run.mapper = ha.CopyMapper(n_t)
    carried, move = run._move_carrier(n_t)
    run.ocean = ha.build_ocean(inits[1], window_s=window, start_time=run._carried_start(saved), carried=carried)
    run._move_clock(move)
    receipt = move["receipt"]
    _check_g_m1(receipt)
    assert receipt["ssh_band_offset_m"] == 0.0 or abs(receipt["ssh_band_offset_m"]) < 1e-12
    assert run.ocean.clock.now == source.clock.now and run.ocean.windows == 2
    # the carried ocean steps on
    run.ocean.run_window(cp.zeros((run.ocean.n_cells_solve, run.ocean.idx.nx2o), dtype=np.float64))
    assert run.ocean.windows == 3
    assert np.isfinite(cp.asnumpy(run.ocean.pools["state"]["ssh"])).all()

    run.atm = ha.HexAtmosphere(run.mapper)
    run._pending_move = None
    run._apply_move_coupler(saved, weights, n_t)
    for k, v in acc.items():
        got = cp.asnumpy(run.atm.acc[k])
        before = float(np.sum(v * weights.source_area))
        after = float(np.sum(got * weights.target_area))
        assert abs(after / before - 1.0) < 1e-12, k
    assert run.atm.acc_s == 1800.0 and run.atm.steps == 7 and run.windows == 2 and len(run.books) == 2
    assert len(run.moves) == 1 and "ssh_cumulative_shift_m" in run.moves[0]
    summary = ha._move_summary(run.moves)
    assert summary["moves"] == 1 and summary["relative_change_worst"]["volume_m3"] <= 1e-14


#: G-M4's one-sided kinetic-energy limit: the moving run's inertial-mean eddy KE may fall no more than this
#: fraction below the no-move control's (user decision 2026-12-18: the control isolates the moves)
G_M4_KE_LIMIT = 0.10


def _inertial_steps(lat_deg: float, dt_s: float = 1800.0) -> int:
    """Time steps in one inertial period ``2 pi / f`` at ``lat_deg`` (35.0 h at 20N)."""
    import math
    f = 2.0 * 7.292115e-5 * math.sin(math.radians(lat_deg))
    return int(round(2.0 * math.pi / f / dt_s))


@requires_gpu
@pytest.mark.slow
def test_g_m4_a_translating_eddy_followed_by_the_fine_region(meshes, record_property):
    """A 4 K warm anomaly (600 km e-folding, 600 m) at 20N adjusts into a warm-core eddy that drifts west.  The
    eddy spans some 20 fine cells across its e-folding diameter (user decision 2026-12-20: the gate tests the
    moves on a well-resolved eddy; a 300 km eddy lost 8-17% of its KE per fine-to-fine remap).  All three
    runs are damped (:data:`~woof.verify.mpas_ocean_moving.EDDY_GATE_HMIX`, del2 5000 m^2/s, user decision
    2026-12-20): undamped, the hexagonal C-grid's spurious vorticity mode, which no remap can carry, held 28%
    of the eddy's energy and each move lost it.  The moving
    run (a 60 km cap of 1600 km in a 240 km mesh, the moving region's master) checks the eddy's centre daily
    and moves the cap onto it once it has drifted 1 degree.  Two others run alongside: the same first member
    never moved (the control) and a uniform 60 km mesh (the reference).

    Gates (user decision 2026-12-18): daily, the eddy's centre within half a fine cell (30 km) of the
    reference's and its surface APE within 10% of the reference's; the eddy's kinetic energy, averaged over
    the trailing inertial period (35 h at 20N, so the inertial oscillation does not alias into daily
    samples), no more than :data:`G_M4_KE_LIMIT` below the control's (one-sided, as G-M2's: the gate judges
    the moves, not the variable-resolution mesh, whose own eddy is up to 19% above the uniform one's);
    G-M1 at every move.  The KE against the reference is reported."""
    from woof import backend
    from woof.verify import mpas_ocean_moving as om
    days = 60 if backend.active() == "cuda" else 10
    mesh = {"background_km": 240.0, "fine_km": 60.0, "radius_km": 1600.0, "transition_km": 1200.0}
    eddy, eddy_km, radius_km, steps_per_day = (20.0, -40.0), 600.0, 1200.0, 48
    window = _inertial_steps(eddy[0])
    out = meshes / "g_m4"
    reference_master = om.idealised_master("flat")
    master = om.idealised_master("flat", reference_grid=om.uniform_mesh(meshes / "reference", 120.0))
    analysis = om.idealised_analysis(stratified=True, eddy_centre_deg=eddy, eddy_radius_km=eddy_km)
    grid = om.uniform_mesh(out, mesh["fine_km"])
    ref_init = om.member_init(grid, out / "uniform.init.nc", master=reference_master, analysis=analysis, start=START)
    link = out / "uniform.grid.nc"
    if not link.exists():
        link.symlink_to(grid.resolve())
    cfg = om.namelist_config(om.EDDY_GATE_HMIX, start=START)
    ref = om.MovingOcean(cfg, [ref_init])
    centres = [eddy]
    inits = om.family(out, centres, master=master, analysis=analysis, start=START, tag="gm4", **mesh)
    run = om.MovingOcean(cfg, inits, master=master)
    control = om.MovingOcean(cfg, inits[:1], master=master)
    names = ("ref", "control", "run")
    runs = dict(zip(names, (ref, control, run)))
    track = dict.fromkeys(names, eddy)
    series = {n: {"total": [], "resolved": []} for n in names}

    def observe(name):
        def sample(r):
            snap = om.snapshot(r)
            region = om.region_edges(snap, track[name], radius_km)
            series[name]["total"].append(om.kinetic_energy_parts(snap, region)["total"])
            series[name]["resolved"].append(om.kinetic_energy_parts(om.resolved(r, snap), region)["total"])
        return sample

    report = []
    for day in range(1, days + 1):
        for name in names:
            runs[name].advance(steps_per_day, every=1, observe=observe(name))
        snaps = {n: om.snapshot(runs[n]) for n in names}
        for n in names:
            track[n] = om.eddy_centre(snaps[n], track[n], radius_km)
        ape = {n: om.surface_ape(snaps[n], track[n], radius_km) for n in names}
        row = {"day": day, "ref": track["ref"], "run": track["run"], "control": track["control"],
               "error_km": om.distance_km(track["ref"], track["run"]), "ape_ratio": ape["run"] / ape["ref"],
               "member": run.member}
        if len(series["run"]["total"]) >= window:
            for kind in ("total", "resolved"):
                mean = {n: float(np.mean(series[n][kind][-window:])) for n in names}
                row[f"ke_{kind}_vs_control"] = mean["run"] / mean["control"]
                row[f"ke_{kind}_vs_ref"] = mean["run"] / mean["ref"]
                row[f"ke_{kind}_control_vs_ref"] = mean["control"] / mean["ref"]
        if om.distance_km(track["run"], centres[run.member]) > 111.0:
            centres.append(tuple(round(x, 3) for x in track["run"]))
            inits = om.family(out, centres, master=master, analysis=analysis, start=START, tag="gm4", **mesh)
            run.inits = inits
            receipt = run.move_to(len(centres) - 1)
            _check_g_m1(receipt)
            row["moved_to"] = centres[-1]
        report.append(row)
    record_property("g_m4", report)
    gated = [r for r in report if "ke_total_vs_control" in r]
    worst = {"error_km": max(r["error_km"] for r in report),
             "ape_ratio": max(abs(r["ape_ratio"] - 1.0) for r in report),
             "ke_total_vs_control_min": min(r["ke_total_vs_control"] for r in gated),
             "ke_resolved_vs_control_min": min(r["ke_resolved_vs_control"] for r in gated),
             "ke_total_vs_ref_range": [min(r["ke_total_vs_ref"] for r in gated),
                                       max(r["ke_total_vs_ref"] for r in gated)],
             "inertial_window_steps": window, "drift_km": om.distance_km(eddy, track["ref"]),
             "moves": len(run.receipts), "velocity_remap": run.velocity_remap, "eddy_radius_km": eddy_km,
             "fine_cells_across": 2.0 * eddy_km / mesh["fine_km"]}
    record_property("g_m4_worst", worst)
    assert worst["error_km"] < 0.5 * mesh["fine_km"], (worst, report[-1])
    assert worst["ape_ratio"] <= 0.10, (worst, report[-1])
    assert worst["ke_total_vs_control_min"] >= 1.0 - G_M4_KE_LIMIT, (worst, report[-1])
    if days >= 60:
        assert len(run.receipts) >= 1, "the eddy never left the first member's centre: no move was tested"


# ---------------------------------------------------------------- the preset del4 on the family (item 5)

DEL4_MESH = {"background_km": 240.0, "fine_km": 60.0, "radius_km": 1600.0, "transition_km": 1200.0}
DEL4_CENTRES = [(20.0, -40.0), (20.046, -41.098), (25.0, -45.0), (15.0, -35.0)]
PRESET_DEL4 = ("&hmix\n    config_hmix_scaleWithMesh = .true.\n/\n&hmix_del4\n    config_use_mom_del4 = .true.\n"
               "    config_mom_del4 = 3.24e12\n/\n")


def test_the_family_meshes_keep_the_preset_del4_stiffness_low(meshes):
    """dt nu4 lambda_max of the preset del4 on every member, below 1 (an explicit step is unstable above 2;
    the version-1 template measured 5.3, the default 0.04 seam floor 1.0)."""
    from woof.verify import mpas_ocean_moving as om
    grids = om.member_meshes(meshes / "del4", DEL4_CENTRES, **DEL4_MESH)
    for grid in grids:
        stiff = om.del4_stiffness(grid)
        assert stiff["dt_nu4_lambda"] < 1.0, (grid.name, stiff)
        assert stiff["min_dv_over_dc"] >= 0.1, (grid.name, stiff)


def test_a_version_1_template_is_refused(meshes, tmp_path):
    import subprocess

    from woof.verify import mpas_ocean_moving as om
    out = tmp_path / "stale"
    out.mkdir()
    subprocess.run([om._tool(), "--background-km", str(MESH["background_km"]), "--out",
                    str(out / "template.grid.nc"), "--clobber"], check=True, capture_output=True)
    with pytest.raises(ValueError, match="--geometry 2 --field steps"):
        om.member_meshes(out, [(20.0, -40.0)], **MESH)


@requires_gpu
@pytest.mark.slow
def test_the_preset_del4_runs_on_the_family_across_a_move(meshes):
    """The G-M4 eddy under the 60 km preset del4 on the first member, then moved to the second: the speed
    stays bounded every day (the version-1 family reached 121 m/s on day 2, then NaN)."""
    from woof import backend
    from woof.verify import mpas_ocean_moving as om
    days = 16 if backend.active() == "cuda" else 4
    master = om.idealised_master("flat", reference_grid=om.uniform_mesh(meshes / "reference", 120.0))
    analysis = om.idealised_analysis(stratified=True, eddy_centre_deg=DEL4_CENTRES[0], eddy_radius_km=600.0)
    inits = om.family(meshes / "del4", DEL4_CENTRES[:2], master=master, analysis=analysis, start=START,
                      tag="del4", **DEL4_MESH)
    run = om.MovingOcean(om.namelist_config(PRESET_DEL4, start=START), inits, master=master)
    speeds = []
    for day in range(1, days + 1):
        if day == days // 2 + 1:
            _check_g_m1(run.move_to(1))
        run.advance(48)
        speeds.append(om.max_speed(om.snapshot(run)))
        assert np.isfinite(speeds[-1]) and speeds[-1] < 1.0, (day, speeds)
