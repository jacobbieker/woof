"""The corrected opt-ins for v8.4.2's ocean quirks, each tested on its own.

Exact mode keeps v8.4.2's words (or its refusal) and stays gated word for word
against the oracles (test_mpas_ocean_land_ice_parity.py,
test_mpas_ocean_tendency_parity.py, test_mpas_ocean_split_step_parity.py).
Correct mode (the default) takes every corrected path; the GPU tests here run
the configs in exact mode and name each corrected path, so each is seen on
its own.  These tests cover the corrected paths, each against a numpy reference written
from the physics, evaluated in float64 in the kernels' operation order (one
IEEE rounding per operation, as the kernels' explicit round-to-nearest
macros), so the comparison is word for word:

* ``woof_land_ice_isomip_freezing_salinity = 'boundary_layer_salinity'``: the
  ISOMIP interface temperature is the freezing point at the boundary layer's
  salinity (v8.4.2 passes its temperature);
* ``woof_bottom_drag_dry_edges = 'skip'``: the explicit bottom drag and the
  Rayleigh bottom friction leave a dry edge (maxLevelEdgeTop = 0) alone
  (v8.4.2 reads level 0, outside the array; exact mode refuses the mesh);
* ``woof_rayleigh_bottom_friction = 'corrected'``: the bottom friction takes
  ``config_Rayleigh_bottom_damping_coeff`` and runs whenever
  ``config_Rayleigh_bottom_friction`` is on (v8.4.2 takes the interior
  coefficient, and only with the interior friction on);
* ``woof_land_ice_hj_transfer_velocity = 'friction_velocity'``: the Holland
  and Jenkins transfer velocities are u*/(Gamma_turb + Gamma_mole) (v8.4.2
  drops u*, so a dimensionless coefficient stands for a velocity);
* ``woof_land_ice_hj99_advdiff = 'run'``: the Holland and Jenkins
  advection-diffusion fluxes run (v8.4.2 dereferences null scratch fields;
  exact mode refuses them). Their arithmetic is graded word for word against
  the verbatim routines in test_mpas_ocean_land_ice_parity.py; here they are
  checked against the physics they solve;
* ``woof_surface_velocity_edges = 'all'``: ``normalVelocitySurfaceLayer`` is
  the top level's ``normalVelocity`` on every edge (v8.4.2 copies the first
  nCells local edges, its nEdgesArray(2) after APVM, so the rest keep their
  earlier words). Exact mode keeps v8.4.2's extent, graded word for word in
  test_mpas_ocean_diagnostics_parity.py and test_mpas_ocean_stream_io.py.

THE BREAKAGES THESE PREVENT
---------------------------
1. A corrected path that is wrong, or that leaks into exact mode: each is
   checked against its reference, and exact mode against v8.4.2's words.
2. A corrected path that differs between numerics modes: the GPU tests also
   run in fast, strict and wrf_exact child processes.
3. An unknown opt-in value run silently: it is refused by name.
"""
from __future__ import annotations

import numpy as np
import pytest

from _numerics_child import MODES, run as run_child
from conftest import requires_gpu
from woof.hex.errors import ConfigurationRefusal

GPU_TESTS = ["test_isomip_freezing_point_at_the_boundary_layer_salinity", "test_dry_edges_skipped_on_request",
             "test_rayleigh_bottom_friction_corrected", "test_holland_jenkins_transfer_velocity_has_its_friction_velocity",
             "test_hj99_advection_diffusion_fluxes_solve_the_interface",
             "test_surface_velocity_copied_on_every_edge"]


# ------------------------------------------------------------ ISOMIP freezing point

def _isomip_run(salinity_opt_in):
    from woof.hex.mpas_ocean import eos_v842
    from woof.verify import mpas_ocean_land_ice_oracle as oo
    case = next(c for c in oo.cases("r8") if c["name"] == "standalone_isomip_halo_configured")
    case = dict(case, config=dict(case["config"], config_physics_mode="exact"))
    if salinity_opt_in is not None:
        case = dict(case, config=dict(case["config"], woof_land_ice_isomip_freezing_salinity=salinity_opt_in))
    return case, oo.run_gpu(case), eos_v842._configs(case["config"])


def _freezing(salinity, pressure, c):
    p = "config_land_ice_cavity_freezing_temperature_"
    off = np.maximum(pressure - c[p + "reference_pressure"], 0.0)
    return ((c[p + "coeff_0"] + c[p + "coeff_S"] * salinity) + c[p + "coeff_p"] * off) + (c[p + "coeff_pS"] * off) * salinity


@requires_gpu
def test_isomip_freezing_point_at_the_boundary_layer_salinity():
    from woof.hex.mpas_ocean import land_ice_v842 as li
    case, default, eos = _isomip_run(None)
    _, named, _ = _isomip_run("boundary_layer_temperature")
    _, fixed, _ = _isomip_run("boundary_layer_salinity")
    for key in default:  # naming the default changes nothing
        assert default[key].tobytes() == named[key].tobytes(), key
    v, c = case["pools"], case["config"]
    it, isl = v["diagnostics"]["index_landIceBoundaryLayerTemperature"], \
        v["diagnostics"]["index_landIceBoundaryLayerSalinity"]
    iit = v["forcing"]["index_landIceInterfaceTemperature"]
    bl = v["diagnostics"]["landIceBoundaryLayerTracers"]
    f = v["forcing"]
    n = next(int(p["nCellsSolve"]) for p in v.values() if "nCellsSolve" in p)
    on = np.zeros(bl.shape[0], bool)
    on[:n] = f["landIceMask"][:n] != 0
    blt, bls = bl[:, it - 1], bl[:, isl - 1]
    rho_gamma = np.float64(c["config_density0"]) * np.float64(c["config_land_ice_flux_ISOMIP_gammaT"])
    cp, latent = np.float64(li.CP_SW), np.float64(li.LATENT_HEAT_FUSION_MKS)
    for out, salinity in ((default, blt), (fixed, bls)):
        tf = _freezing(salinity, f["landIcePressure"], eos)
        fw = -((rho_gamma * (cp / latent)) * (tf - blt))
        heat = cp * (fw * tf + rho_gamma * (tf - blt))
        got_it = out["forcing/landIceInterfaceTracers"][:, iit - 1]
        assert (got_it[on] == tf[on]).all()
        assert (out["forcing/landIceFreshwaterFlux"][on] == (f["landIceFraction"] * fw)[on]).all()
        assert (out["forcing/landIceHeatFlux"][on] == (f["landIceFraction"] * heat)[on]).all()
        # cells off the mask or beyond nCellsSolve are left as they came
        assert (got_it[~on] == f["landIceInterfaceTracers"][:, iit - 1][~on]).all()
    # physical: at sea-water salinity (30-35 psu) the freezing point lies
    # between -1.6 C (the surface) and -4.5 C (8 MPa), below v8.4.2's reading
    sea = on & (bls > 30.0)
    tf_fixed = fixed["forcing/landIceInterfaceTracers"][sea, iit - 1]
    assert sea.any() and ((tf_fixed < -1.6) & (tf_fixed > -4.5)).all()
    assert (tf_fixed < default["forcing/landIceInterfaceTracers"][sea, iit - 1]).all()
    # only the interface temperature and the fluxes it drives change
    changed = {k for k in default if default[k].tobytes() != fixed[k].tobytes()}
    assert {"forcing/landIceInterfaceTracers", "forcing/landIceFreshwaterFlux", "forcing/landIceHeatFlux"} <= changed
    # (and what they feed: the accumulated mass and the surface fluxes); the
    # mesh and the boundary layer are inputs
    assert not {k for k in changed if k.split("/")[0] in ("mesh", "diagnostics")}


def test_isomip_opt_in_values_are_named():
    from woof.hex.mpas_ocean import land_ice_v842 as li
    # Corrected in correct mode (the default), MPAS's line in exact mode.
    assert li.isomip_salinity_corrected({})
    assert not li.isomip_salinity_corrected({"config_physics_mode": "exact"})
    assert li.isomip_salinity_corrected({"woof_land_ice_isomip_freezing_salinity": "boundary_layer_salinity"})
    with pytest.raises(ConfigurationRefusal):
        li.isomip_salinity_corrected({"woof_land_ice_isomip_freezing_salinity": "salinity"})
    # check_config refuses a typo outside the ISOMIP branch too (Jenkins, and no fluxes at all)
    jenkins = {"config_land_ice_flux_mode": "standalone", "config_land_ice_flux_formulation": "Jenkins",
               "config_land_ice_flux_useHollandJenkinsAdvDiff": False}
    for configs in (jenkins, {"config_land_ice_flux_mode": "off"}):
        li.check_config(configs)
        li.check_config(dict(configs, woof_land_ice_isomip_freezing_salinity="boundary_layer_salinity"))
        with pytest.raises(ConfigurationRefusal, match="woof_land_ice_isomip_freezing_salinity"):
            li.check_config(dict(configs, woof_land_ice_isomip_freezing_salinity="boundary_layer_salnity"))


# ------------------------------------------------------------ Holland and Jenkins (1999)

def _hj_transfer_run(value):
    from woof.verify import mpas_ocean_land_ice_diagnostics_oracle as do
    case = next(c for c in do.cases("r8") if c["name"] == "standalone_hollandjenkins_neighbours")
    config = dict(case["config"], config_physics_mode="exact")
    if value is not None:
        config["woof_land_ice_hj_transfer_velocity"] = value
    case = dict(case, config=config)
    return case, do.run_gpu(case)


@requires_gpu
def test_holland_jenkins_transfer_velocity_has_its_friction_velocity():
    case, v842 = _hj_transfer_run(None)
    _, named = _hj_transfer_run("v842")
    _, fixed = _hj_transfer_run("friction_velocity")
    for key in v842:  # naming the default changes nothing
        assert v842[key].tobytes() == named[key].tobytes(), key
    d = case["pools"]["diagnostics"]
    ih, isl = d["index_landIceHeatTransferVelocity"] - 1, d["index_landIceSaltTransferVelocity"] - 1
    n = case["dims"]["nCells"]
    u = fixed["diagnostics/landIceFrictionVelocity"][:n]
    f = np.abs(case["pools"]["mesh"]["fCell"][:n])
    # Holland and Jenkins (1999) (14)-(16), eta_* = 1, in float64 (numpy's log)
    h_nu = 5.0 * 1.95e-6 / u
    gamma = 1.0 / (2.0 * 0.052) - 1.0 / 0.4 + np.where(
        f > 0, np.log(u * 0.052 / np.where(f > 0, f, 1.0) / h_nu) / 0.4, 0.0)
    for i, number in ((ih, 13.8), (isl, 2432.0)):
        mole = 12.5 * number ** (2.0 / 3.0) - 6.0
        got = fixed["diagnostics/landIceTracerTransferVelocities"][:n, i]
        np.testing.assert_allclose(got, u / (gamma + mole), rtol=1e-13)
        # v8.4.2's is the same coefficient without the friction velocity
        np.testing.assert_allclose(got, u * v842["diagnostics/landIceTracerTransferVelocities"][:n, i], rtol=1e-13)
    heat = fixed["diagnostics/landIceTracerTransferVelocities"][:n, ih]
    salt = fixed["diagnostics/landIceTracerTransferVelocities"][:n, isl]
    # physical: a few 1e-5 to 1e-3 m/s for heat, salt some 30 times slower (Sc >> Pr)
    assert ((heat > 1e-6) & (heat < 2e-3)).all() and ((salt > 0) & (salt < heat / 10)).all()
    assert (f == 0).any() and (f > 0).any()
    # only the transfer velocities change
    changed = {k for k in v842 if v842[k].tobytes() != fixed[k].tobytes()}
    assert changed == {"diagnostics/landIceTracerTransferVelocities"}


def test_holland_jenkins_opt_in_values_are_named():
    from woof.hex.mpas_ocean import land_ice_v842 as li
    assert li.hj_transfer_velocity_corrected({}) and li.hj99_advdiff_runs({})
    exact = {"config_physics_mode": "exact"}
    assert not li.hj_transfer_velocity_corrected(exact) and not li.hj99_advdiff_runs(exact)
    assert li.hj99_advdiff_runs(dict(exact, woof_land_ice_hj99_advdiff="run"))
    advdiff = {"config_land_ice_flux_mode": "standalone", "config_land_ice_flux_formulation": "HollandJenkins",
               "config_land_ice_flux_useHollandJenkinsAdvDiff": True}
    li.check_config(advdiff)
    with pytest.raises(ConfigurationRefusal, match="useHollandJenkinsAdvDiff"):
        li.check_config(dict(advdiff, **exact))
    for key in ("woof_land_ice_hj_transfer_velocity", "woof_land_ice_hj99_advdiff"):
        for configs in (advdiff, {"config_land_ice_flux_mode": "off"}):
            with pytest.raises(ConfigurationRefusal, match=key):
                li.check_config(dict(configs, **{key: "corrected"}))


@requires_gpu
def test_hj99_advection_diffusion_fluxes_solve_the_interface():
    from woof.hex.mpas_ocean import eos_v842
    from woof.hex.mpas_ocean import land_ice_v842 as li
    from woof.verify import mpas_ocean_land_ice_oracle as oo
    case = next(c for c in oo.cases("r8") if c["name"] == "standalone_jenkins_advdiff")
    out = oo.run_gpu(case)  # run_gpu names woof_land_ice_hj99_advdiff = 'run'
    with pytest.raises(ConfigurationRefusal, match="useHollandJenkinsAdvDiff"):
        li.check_config(dict(case["config"], config_physics_mode="exact"))
    v, c = case["pools"], case["config"]
    d, f = v["diagnostics"], v["forcing"]
    n = int(v["mesh"]["nCellsSolve"])
    on = f["landIceMask"][:n] == 1
    frac = f["landIceFraction"][:n][on]
    bl, tv = d["landIceBoundaryLayerTracers"][:n][on], d["landIceTracerTransferVelocities"][:n][on]
    t, s = bl[:, d["index_landIceBoundaryLayerTemperature"] - 1], bl[:, d["index_landIceBoundaryLayerSalinity"] - 1]
    gt, gs = tv[:, d["index_landIceHeatTransferVelocity"] - 1], tv[:, d["index_landIceSaltTransferVelocity"] - 1]
    it = out["forcing/landIceInterfaceTracers"][:n][on]
    ti, si = it[:, f["index_landIceInterfaceTemperature"] - 1], it[:, f["index_landIceInterfaceSalinity"] - 1]
    fw = out["forcing/landIceFreshwaterFlux"][:n][on] / frac
    rho = c["config_density0"]
    # the interface sits at the freezing point of its salinity (the cavity's linear form)
    tf = _freezing(si, f["landIcePressure"][:n][on], eos_v842._configs(c))
    np.testing.assert_allclose(ti, tf, rtol=0, atol=1e-12)
    # salt balance at the interface: rho_sw gamma_S (S - S_i) = fw S_i
    np.testing.assert_allclose(rho * gs * (s - si), fw * si, rtol=1e-9, atol=1e-15)
    # warm water melts (the HJ99 solution, fw >= 0); supercooled water freezes (the insulating solution)
    melt = fw >= 0
    assert melt.any() and (~melt).any()
    assert (t[melt] >= ti[melt]).all() and (t[~melt] < ti[~melt]).all()
    # where it melts, the ice loses heat at its far-field (surface) temperature
    ice = out["forcing/heatFluxToLandIce"][:n][on] / frac
    t_surf = f["landIceSurfaceTemperature"][:n][on]
    np.testing.assert_allclose(ice[melt], -c["config_land_ice_flux_cp_ice"] * fw[melt] * t_surf[melt], rtol=1e-12)
    # a non-positive salinity under land ice stops, as v8.4.2 does
    bad = dict(case, pools={**v, "diagnostics": dict(d)})
    tracers = d["landIceBoundaryLayerTracers"].copy()
    first = int(np.flatnonzero(f["landIceMask"][:n] == 1)[0])
    tracers[first, d["index_landIceBoundaryLayerSalinity"] - 1] = -1.0
    bad["pools"]["diagnostics"]["landIceBoundaryLayerTracers"] = tracers
    from woof.hex.errors import MpasPortError
    with pytest.raises(MpasPortError, match="compute_HJ99_melt_fluxes"):
        oo.run_gpu(bad)
    assert li.advdiff_on(c)


# ------------------------------------------------------------ bottom drag and Rayleigh friction

N_EDGES, N_CELLS, N_LEVELS = 97, 41, 6


def _mesh_and_fields(dry: bool, seed: int = 20261120):
    rng = np.random.default_rng(seed)
    top = rng.integers(1, N_LEVELS + 1, N_EDGES).astype(np.int32)
    if dry:
        top[rng.random(N_EDGES) < 0.2] = 0
        top[0] = 0  # the first edge: v8.4.2 would read before the array
    cells = rng.integers(1, N_CELLS + 1, (N_EDGES, 2)).astype(np.int32)
    mask = (np.arange(N_LEVELS)[None, :] < top[:, None]).astype(np.int32)
    fields = {
        "normal_velocity": rng.random((N_EDGES, N_LEVELS)) * 2.0 - 1.0,
        "kinetic_energy_cell": rng.random((N_CELLS, N_LEVELS)) * 0.5,
        "layer_thickness_edge": rng.random((N_EDGES, N_LEVELS)) * 40.0 + 5.0,
        "tend": rng.random((N_EDGES, N_LEVELS)) * 2.0e-5 - 1.0e-5,
    }
    return {"maxLevelEdgeTop": top, "cellsOnEdge": cells, "edgeMask": mask}, fields


def _run(mesh, fields, configs):
    import cupy as cp
    from woof.hex.mpas_ocean import forcing_v842 as fo
    dev = {k: cp.asarray(v) for k, v in fields.items()}
    tend = dev.pop("tend")
    fo.vel_forcing_tend(mesh={k: cp.asarray(v) for k, v in mesh.items()},
                        surface_flux_attenuation_coefficient=cp.ones(N_CELLS, dtype=cp.float64),
                        surface_stress=cp.zeros(N_EDGES, dtype=cp.float64), tend=tend,
                        configs={"config_disable_vel_surface_stress": True, "config_physics_mode": "exact",
                                 **configs}, **dev)
    return cp.asnumpy(tend)


DRAG = {"config_use_explicit_bottom_drag": True, "config_explicit_bottom_drag_coeff": 2.5e-3}


@requires_gpu
def test_dry_edges_skipped_on_request():
    mesh, f = _mesh_and_fields(dry=True)
    for configs in (DRAG, {"config_Rayleigh_friction": True, "config_Rayleigh_bottom_friction": True}):
        with pytest.raises(ConfigurationRefusal):  # the default refuses the mesh
            _run(mesh, f, configs)
    got = _run(mesh, f, {**DRAG, "woof_bottom_drag_dry_edges": "skip"})
    want = f["tend"].copy()
    top = mesh["maxLevelEdgeTop"]
    for e in np.flatnonzero(top):
        k = top[e] - 1
        c1, c2 = mesh["cellsOnEdge"][e] - 1
        drag = np.sqrt(f["kinetic_energy_cell"][c1, k] + f["kinetic_energy_cell"][c2, k])
        want[e, k] = want[e, k] - ((DRAG["config_explicit_bottom_drag_coeff"] * drag) * f["normal_velocity"][e, k]) \
            / f["layer_thickness_edge"][e, k]
    assert got.tobytes() == want.tobytes()
    assert (got[top == 0] == f["tend"][top == 0]).all()
    # drag opposes the flow
    assert ((got - f["tend"]) * f["normal_velocity"] <= 0).all()
    # with no dry edge, 'skip' is the default word for word
    wet_mesh, wet = _mesh_and_fields(dry=False)
    assert _run(wet_mesh, wet, {**DRAG, "woof_bottom_drag_dry_edges": "skip"}).tobytes() == \
        _run(wet_mesh, wet, DRAG).tobytes()


def _rayleigh_reference(mesh, f, interior_coef, bottom_coef):
    want = f["tend"].copy()
    top = mesh["maxLevelEdgeTop"]
    u = f["normal_velocity"]
    for e in range(N_EDGES):
        if interior_coef is not None:
            for k in range(top[e]):
                want[e, k] = want[e, k] - interior_coef * u[e, k]
        if bottom_coef is not None and top[e] > 0:
            k = top[e] - 1
            want[e, k] = want[e, k] - bottom_coef * u[e, k]
    return want


@requires_gpu
def test_rayleigh_bottom_friction_corrected():
    mesh, f = _mesh_and_fields(dry=False)
    coefs = {"config_Rayleigh_damping_coeff": 3.0e-5, "config_Rayleigh_bottom_damping_coeff": 7.0e-4}
    both = {"config_Rayleigh_friction": True, "config_Rayleigh_bottom_friction": True, **coefs}
    only_bottom = {"config_Rayleigh_friction": False, "config_Rayleigh_bottom_friction": True, **coefs}
    fixed = {"woof_rayleigh_bottom_friction": "corrected"}
    # v8.4.2 (the default): the interior coefficient at the bottom, and nothing
    # without the interior friction
    assert _run(mesh, f, both).tobytes() == _rayleigh_reference(mesh, f, 3.0e-5, 3.0e-5).tobytes()
    assert _run(mesh, f, only_bottom).tobytes() == f["tend"].tobytes()
    assert _run(mesh, f, {**both, "woof_rayleigh_bottom_friction": "v842"}).tobytes() == \
        _run(mesh, f, both).tobytes()
    # corrected: the bottom coefficient, whenever the bottom friction is on
    got = _run(mesh, f, {**both, **fixed})
    assert got.tobytes() == _rayleigh_reference(mesh, f, 3.0e-5, 7.0e-4).tobytes()
    got_bottom = _run(mesh, f, {**only_bottom, **fixed})
    assert got_bottom.tobytes() == _rayleigh_reference(mesh, f, None, 7.0e-4).tobytes()
    assert ((got_bottom - f["tend"]) * f["normal_velocity"] <= 0).all()
    # the interior friction alone is not touched by the opt-in
    interior = {"config_Rayleigh_friction": True, **coefs}
    assert _run(mesh, f, {**interior, **fixed}).tobytes() == _run(mesh, f, interior).tobytes()
    # with dry edges skipped, the corrected bottom friction leaves them alone
    dmesh, df = _mesh_and_fields(dry=True)
    got = _run(dmesh, df, {**only_bottom, **fixed, "woof_bottom_drag_dry_edges": "skip"})
    assert got.tobytes() == _rayleigh_reference(dmesh, df, None, 7.0e-4).tobytes()


def test_forcing_opt_in_values_are_named():
    from woof.hex.mpas_ocean import forcing_v842 as fo
    # Corrected in correct mode (the default), v8.4.2's arithmetic in exact mode.
    assert fo._configs(None)["woof_bottom_drag_dry_edges"] == "skip"
    assert fo._configs(None)["woof_rayleigh_bottom_friction"] == "corrected"
    exact = fo._configs({"config_physics_mode": "exact"})
    assert exact["woof_bottom_drag_dry_edges"] == "refuse"
    assert exact["woof_rayleigh_bottom_friction"] == "v842"
    for knob in fo.WOOF_OPT_INS:
        assert knob not in fo.DEFAULT_CONFIGS  # the oracle streams carry MPAS's configs only
        with pytest.raises(ConfigurationRefusal):
            fo._configs({knob: "corrrected"})


# ------------------------------------------------------------ surface-layer velocity

@requires_gpu
def test_surface_velocity_copied_on_every_edge():
    """'all' (the default, here named in exact mode) copies
    normalVelocitySurfaceLayer on every edge; with KPP its loop then rewrites
    the owned edges (nEdgesArray(1)) as v8.4.2 does, and the edges past them
    hold the copy. Every other word is v8.4.2's."""
    from woof.verify import mpas_ocean_diagnostics_oracle as do
    field = "diagnostics/normalVelocitySurfaceLayer"
    moved = 0
    for precision in ("r4", "r8"):
        fixture = do.load_fixture(precision)
        for case in do.cases(precision):
            case = dict(case, config=dict(case["config"], config_physics_mode="exact",
                                          woof_surface_velocity_edges="all"))
            got, want = do.run_gpu(case), fixture[case["name"]]
            others = sorted(k for k in want if k != field and do.word_mismatches(got[k], want[k]))
            assert not others, (precision, case["name"], others)
            ne = case["dims"]["nEdges"]
            first = int(case["pools"]["mesh"]["nEdgesArray"][0]) if case["config"]["config_use_cvmix_kpp"] else 0
            assert do.word_mismatches(got[field][:first], want[field][:first]) == 0, (precision, case["name"])
            assert (got[field][first:ne] == got["state/normalVelocity"][first:ne, 0]).all(), (precision, case["name"])
            moved += do.word_mismatches(got[field], want[field]) > 0
    assert moved  # v8.4.2 leaves edges past its extent alone in the fixture's cases


def test_surface_velocity_opt_in_values_are_named():
    from woof.hex.mpas_ocean import diagnostics_v842 as dg
    # every edge in correct mode (the default), v8.4.2's extent in exact mode
    assert dg.surface_velocity_all_edges({})
    assert dg.surface_velocity_all_edges({"config_physics_mode": "correct"})
    assert not dg.surface_velocity_all_edges({"config_physics_mode": "exact"})
    assert dg.surface_velocity_all_edges({"config_physics_mode": "exact", "woof_surface_velocity_edges": "all"})
    assert not dg.surface_velocity_all_edges({"woof_surface_velocity_edges": "v842"})
    with pytest.raises(ConfigurationRefusal, match="woof_surface_velocity_edges"):
        dg.surface_velocity_all_edges({"woof_surface_velocity_edges": "every"})
    with pytest.raises(ConfigurationRefusal, match="woof_surface_velocity_edges"):
        dg.check_config({"woof_surface_velocity_edges": "every"})  # refused up front, before any kernel


@requires_gpu
@pytest.mark.parametrize(*MODES)
def test_corrected_paths_in_fast_and_strict_children(numerics, exact):
    run_child(__file__, GPU_TESTS, numerics, exact)
