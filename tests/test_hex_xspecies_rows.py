"""Extra-species microphysics rows on hex (part 3): the hour-0 reflectivity view
of a regional run's initial state, and CAM-MG's signed precipitation buckets.

NSSL's operator forms rho from WRF's ``alt`` (woof.core.state_reflectivity), so
the view carries ``alt = 1/rho_dry`` (main's fix); NTU's
field table names ``w``, so the view carries the mass-level w too.  A
two-moment init whose number moments are zero under analysis masses (Morrison's
ns/ng after --augment-init) gives a non-finite operator result; the hour-0
frame then takes the allocated default with a reason naming the moments.
WRF's CAM-MG adds its step precipitation unclipped, so its buckets are signed.
"""
from __future__ import annotations

import numpy as np

from woof.hex.cuda_arwen_physics_v841 import InitialReflectivityViewV841, nonfinite_initial_reflectivity
from generic_seam_marks import needs_generic_seam

NZ, NCOL = 3, 4


def _view(**kwargs):
    theta = np.full((NZ, NCOL), 300.0, np.float32)
    pressure = np.full((NZ, NCOL), 9.0e4, np.float32)
    return InitialReflectivityViewV841(theta=theta, pressure=pressure, species={"qr": np.zeros((NZ, NCOL))},
                                       melting=False, cp=np, **kwargs)


def test_the_view_carries_alt_from_the_density_and_w():
    rho = np.linspace(0.6, 1.2, NZ * NCOL, dtype=np.float32).reshape(NZ, NCOL)
    view = _view(rho_dry=rho)
    assert view.alt.shape == (NZ, 1, NCOL)
    assert np.array_equal(view.alt.reshape(NZ, NCOL), np.float32(1.0) / rho)
    assert not hasattr(_view(), "alt")
    w = np.arange((NZ + 1) * NCOL, dtype=np.float32).reshape(NZ + 1, NCOL)
    assert np.array_equal(_view(w=w[:-1]).w.reshape(NZ, NCOL), w[:-1])


def test_a_finite_reflectivity_is_written_and_a_nonfinite_one_names_the_moments():
    qs = np.zeros((NZ, NCOL), np.float32)
    qs[1, :3] = 1.0e-4
    species = {"qs": qs, "ns": np.zeros((NZ, NCOL), np.float32),
               "qr": np.zeros((NZ, NCOL), np.float32), "nr": np.ones((NZ, NCOL), np.float32)}
    finite = np.full((NZ, NCOL), -35.0, np.float32)
    assert nonfinite_initial_reflectivity(finite, species, np) is None
    bad = finite.copy()
    bad[1, :2] = np.nan
    reason = nonfinite_initial_reflectivity(bad, species, np)
    assert "non-finite at 2 points" in reason
    assert "ns=0 under qs>1e-9 at 3 points" in reason
    assert "nr=0" not in reason


def test_cam_mg_buckets_are_signed_as_wrf_adds_them():
    # WRF 4.7.1 module_mp_cammgmp_driver.F:1385-1390 adds RAINNCV/SNOWNCV unclipped.
    from woof.hex.species_row import engine_species_row

    def row(mp):
        return engine_species_row(scheme_name=f"t{mp}", mp_physics=mp, species=("qv", "qc", "qr", "qi", "qs"),
                                  mass_species=("qv", "qc", "qr", "qi", "qs"))
    assert {i.name for i in row(11).surface_accumulators if i.signed_fallout} == {"rainnc", "snownc"}
    assert not any(i.signed_fallout for i in row(6).surface_accumulators)


def _mad_and_eta_rows():
    from woof.hex.species_row import engine_species_row, register_engine_row

    mad = register_engine_row(engine_species_row(
        scheme_name="t_madwrf", mp_physics=96, species=("qv", "qc", "qi", "qs"),
        mass_species=("qv", "qc", "qi", "qs")))
    eta = register_engine_row(engine_species_row(
        scheme_name="t_eta", mp_physics=95, species=("qv", "qt"), mass_species=("qv",)))
    return mad.names(), eta.names()


def test_rows_without_the_leading_triple_read_their_own_species_from_the_init():
    import pytest
    from woof.hex.drivers import run_cuda_v841_forecast as forecast

    mad, eta = _mad_and_eta_rows()
    rich = {name: None for name in ("qv", "qc", "qr", "qi", "qs", "qg")}
    standard = {name: None for name in ("qv", "qc", "qr")}
    # MAD-WRF: no rain slot, so the init's qr is not read; an init carrying ice and snow is read in full ...
    assert forecast.select_initial_scalar_names(rich, mad) == ("qv", "qc", "qi", "qs")
    # ... and a qv/qc/qr init starts qi and qs at zero, as it starts WSM6's.
    assert forecast.select_initial_scalar_names(standard, mad) == ("qv", "qc")
    # Eta: only vapour from the analysis; the total condensate starts at WRF's zero.
    assert forecast.select_initial_scalar_names(rich, eta) == ("qv",)
    assert forecast.select_initial_scalar_names(standard, eta) == ("qv",)
    # Ice without snow is a partial row, not a silent cold start of carried condensate.
    with pytest.raises(ValueError, match="partial"):
        forecast.select_initial_scalar_names({"qv": None, "qc": None, "qi": None}, mad)
    with pytest.raises(ValueError, match="missing required source species"):
        forecast.select_initial_scalar_names({"qv": None, "qi": None, "qs": None}, mad)
    with pytest.raises(Exception, match="begin with qv"):
        forecast.select_initial_scalar_names({"qc": None}, ("qc", "qv"))
    # A trailing PBL-owned scalar the init lacks starts from its own value and does not make the row partial.
    owned = next(iter(forecast._pbl_owned_initial_values()))
    assert forecast.select_initial_scalar_names(rich, (*mad, owned)) == ("qv", "qc", "qi", "qs")


def test_rows_without_the_leading_triple_append_cold_planes_after_their_init_species():
    from types import SimpleNamespace

    from woof.hex.drivers import run_cuda_v841_forecast as forecast

    mad, eta = _mad_and_eta_rows()
    qv = np.full((1, NZ, NCOL), 0.01, np.float32)
    for row, source in ((eta, ("qv",)), (mad, ("qv", "qc"))):
        state = SimpleNamespace(scalars=np.concatenate([qv] * len(source)))
        receipt = forecast.prepare_initial_scalar_block(
            state, source_names=source, model_names=row, negative_qv={})
        assert state.scalars.shape == (len(row), NZ, NCOL) and state.scalars.dtype == np.float32
        assert np.array_equal(state.scalars[0], qv[0])
        assert not state.scalars[len(source):].any()
        assert receipt["source_present"] == list(source)
        assert receipt["source_absent"] == list(row[len(source):])


# ---------------------------------------------------------------------------
# MAD-WRF on the column route (woof.hex.madwrf_column)
# ---------------------------------------------------------------------------

def _resolve(overrides, **kwargs):
    from woof.hex.physics_suites import resolve_physics

    return resolve_physics("arwen_mpas_column", dict(overrides), **kwargs)


@needs_generic_seam
def test_madwrf_opt_2_resolves_with_its_tracers_and_its_refusals_name_themselves():
    import pytest
    from woof.hex.physics_suites import PhysicsSelectionRefusal

    for mp in (96, 6):
        resolved = _resolve({"mp_physics": mp, "madwrf_opt": 2}, nominal_dx_m=480000.0)
        assert resolved.engine_physics["madwrf_opt"] == 2
        assert resolved.column_profile["species"][-3:] == ["tr_qc", "tr_qi", "tr_qs"]
    with pytest.raises(PhysicsSelectionRefusal, match="madwrf_opt=2.*limited-area"):
        _resolve({"mp_physics": 96, "madwrf_opt": 2}, nominal_dx_m=480000.0, limited_area=True)
    with pytest.raises(PhysicsSelectionRefusal, match="madwrf_cldinit=1.*real.exe"):
        _resolve({"mp_physics": 6, "madwrf_cldinit": 1}, nominal_dx_m=480000.0)
    # madwrf_opt=1 is WRF's: mp_physics=96 with use_mp_re=0 (check_a_mundo), refused by WRF's own words without.
    with pytest.raises(PhysicsSelectionRefusal, match="use_mp_re=0"):
        _resolve({"mp_physics": 96, "madwrf_opt": 1}, nominal_dx_m=480000.0)
    resolved = _resolve({"mp_physics": 96, "madwrf_opt": 1, "use_mp_re": 0}, nominal_dx_m=480000.0)
    assert resolved.column_profile["species"] == ["qv", "qc", "qi", "qs"]
    # MAD-WRF on a limited-area mesh, where the resolution rule picks Grell-Freitas, is no longer refused.
    _resolve({"mp_physics": 96, "madwrf_opt": 1, "use_mp_re": 0}, nominal_dx_m=12000.0, limited_area=True)


def test_mad_wrf_tracers_start_at_the_starting_waters():
    from types import SimpleNamespace

    import pytest
    from woof.hex import madwrf_column

    names = ("qv", "qc", "qi", "qs", "tr_qc", "tr_qi", "tr_qs")
    block = np.arange(len(names) * NZ * NCOL, dtype=np.float32).reshape(len(names), NZ, NCOL)
    state = SimpleNamespace(scalars=block.copy())
    assert madwrf_column.initialize_tracers(state, names, {"madwrf_opt": 1}) == {}
    assert np.array_equal(state.scalars, block)
    receipt = madwrf_column.initialize_tracers(state, names, {"madwrf_opt": 2}, source_names=("qv", "qc", "tr_qs"))
    assert receipt["madwrf_tracers"]["set_from_waters"] == ["tr_qc", "tr_qi"]
    assert receipt["madwrf_tracers"]["kept_from_init"] == ["tr_qs"]
    assert np.array_equal(state.scalars[4], block[1]) and np.array_equal(state.scalars[5], block[2])
    assert np.array_equal(state.scalars[6], block[6])
    with pytest.raises(ValueError, match="tr_qc"):
        madwrf_column.initialize_tracers(state, names[:4], {"madwrf_opt": 2})
    # Every backend runs it (CUDA, and Metal through the translator): only the limited area refuses.
    assert madwrf_column.refusals({"madwrf_opt": 2}, limited_area=False) == []
