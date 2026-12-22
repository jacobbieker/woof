"""The mesh bind admits every microphysics the engine bounds, and only those.

THE BREAKAGE THIS PREVENTS (1.2.10 to 22 Dec 2026): the forecast door began to hand the bind the run's microphysics,
and the bind refused every scheme but WSM6, P3 and aerosol-aware Thompson ("has no vertical-bound row for the hex
column"), the shipped held_suarez, rrfs_v2_tempo_candidate and tempo_edmf suites included.  CPU tier.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.hex import forecast_door, physics_suites
from woof.hex.drivers import mpas_mesh_binding as binding
from woof.hex.vertical_spec import VerticalSpecError


def _row(levels: int):
    return binding.MeshBinding(
        name="row", n_cells=10, n_edges=30, n_levels=levels, n_interfaces=levels + 1, n_soil_levels=4,
        nominal_dx_m=100.0, dt_seconds=5.0, grid_bytes=1, grid_sha256="0" * 64, static_bytes=1,
        static_sha256="0" * 64)


def _resolve(suite: str, microphysics: str | None = None):
    return physics_suites.resolve_physics(
        suite, None if microphysics is None else {"config_microp_scheme": microphysics}, mesh=None)


def _door_options(resolution) -> dict:
    """What the forecast door hands bind_mesh for one resolved physics."""

    seen: dict = {}

    class Binding:
        class MeshBindingError(Exception):
            pass

        @staticmethod
        def bind_mesh(proof, mesh, **options):
            seen.update(options)
            return {}

    driver = SimpleNamespace(
        proof=SimpleNamespace(N_SOIL_LEVELS=4), _suite_adapter=lambda row: None, _rebind_soil_levels=lambda n: None)
    request = SimpleNamespace(
        physics_backend="wsm6_column", mesh="m", grid="g", static="s", convection="auto", pbl_cadence="auto",
        time_integration_order=2, acoustic_substeps=6, radiation_seconds=1800.0, dt_seconds=6.0, max_wind_m_s=None,
        dynamics_overrides=(), experimental_dt=False, init="no-such-init.nc", pbl="off", les_model=None,
        allow_pbl_off_gray_zone=False, physics_resolution=resolution)
    forecast_door._bind(Binding, driver, request)
    return seen


def _bind_column(resolution, levels: int):
    options = _door_options(resolution)
    return binding._inspect_init_column(
        None, _row(levels), microphysics=options["microphysics"], pbl="off",
        engine_validated=options.get("engine_validated", False))


@pytest.mark.parametrize("microphysics", [
    "mp_wsm6", "mp_p3", "mp_thompson_aerosols", "mp_tempo", "mp_thompson", "mp_kessler", "mp_nssl2m", "off",
    "thompson-graupel-hail-mp38", "morrison-mp10", "wdm6-mp16"])
def test_every_microphysics_the_door_resolves_binds(microphysics):
    physics = _resolve("arwen_mpas_column", microphysics)
    for resolution in (physics, physics.receipt()):
        assert _bind_column(resolution, 149)["nVertLevels"] == 149


@pytest.mark.parametrize("suite", ["held_suarez", "rrfs_v2_dev", "rrfs_v2_tempo_candidate", "tempo_edmf"])
def test_the_shipped_suites_bind(suite):
    assert _bind_column(_resolve(suite).receipt(), 55)["nVertLevels"] == 55


def test_only_the_generic_seam_is_left_to_the_engine():
    assert _door_options(_resolve("arwen_mpas_column", "mp_kessler").receipt())["engine_validated"] is True
    # The frozen and column-suite seams need not run the engine's vertical preflight.
    for resolution in (None, _resolve("arwen_mpas_column").receipt(), _resolve("rrfs_v2_tempo_candidate").receipt()):
        assert "engine_validated" not in _door_options(resolution)


def test_bind_mesh_carries_the_flag_to_the_column_check(monkeypatch):
    class Reached(Exception):
        pass

    def after_the_column(path):
        raise Reached

    monkeypatch.setattr(binding, "MESH_BINDINGS", {"row": _row(149)})
    monkeypatch.setattr(binding, "_require_file", lambda role, path, *pins: {"path": str(path)})
    monkeypatch.setattr(binding, "_inspect_grid", lambda path, row: {})
    monkeypatch.setattr(binding, "admit_regional_row", lambda row, observed: {})
    monkeypatch.setattr(binding, "_inspect_static", lambda path, row, observed: {})
    monkeypatch.setattr(binding, "_static_edge_authority", after_the_column)

    def bind(**options):
        binding.bind_mesh(SimpleNamespace(), "row", grid="g", static="s", verify_frozen_sources=False,
                          microphysics="mp_kessler", pbl="off", **options)

    with pytest.raises(Reached):
        bind(engine_validated=True)
    with pytest.raises(VerticalSpecError, match="no vertical-bound row"):
        bind()


def test_a_scheme_nobody_bounds_is_still_refused():
    with pytest.raises(VerticalSpecError, match="no vertical-bound row"):
        binding._inspect_init_column(None, _row(55), microphysics="mp_kessler", pbl="off")


def test_tempo_is_held_to_its_own_bound_on_the_column_suite_seam():
    from woof import physics_vertical_contract as contract
    from woof.hex.vertical_spec import hex_column_level_terms

    for name in ("mp_tempo", "tempo"):
        assert ("TEMPO", contract.TEMPO_VERTICAL_LEVEL_BOUNDS[1]) in hex_column_level_terms(microphysics=name)
    with pytest.raises(binding.MeshBindingMismatch, match="TEMPO runs at most 256"):
        _bind_column(_resolve("rrfs_v2_tempo_candidate").receipt(), 257)


def test_the_engine_refuses_a_column_past_its_scheme_when_the_seam_is_sealed():
    """What the bind relies on for a scheme without a hex row."""

    from woof.core.mpas_column_suite import column_physics_plan

    physics = dict(_resolve("arwen_mpas_column", "mp_kessler").engine_physics)
    cadences = dict(dt=60.0, radiation_seconds=1800.0, surface_pbl_seconds=60.0)
    column_physics_plan(physics, n_levels=149, **cadences)
    with pytest.raises(ValueError, match="Kessler microphysics requires nz <= 256"):
        column_physics_plan(physics, n_levels=257, **cadences)


def test_only_a_generic_seam_row_leaves_an_unlisted_scheme_to_the_engine():
    """The driver's own level check reads the same rule as the bind: a declared column-suite row carries no WOOF keys,
    so a scheme hex has no row for is refused for it instead of passed on to a preflight that need not run."""
    from woof.hex import cuda_suite_physics_v841 as seam

    generic = _resolve("arwen_mpas_column", "thompson-graupel-hail-mp38")
    assert seam.row_physics(generic.backend_row)["mp_physics"] == 38
    assert seam.row_physics("mynn_ruc_gsl_column") == {}
    assert seam.row_physics("no such row") == {}


def test_the_driver_hands_the_level_check_that_rule():
    """The expression prepare_forecast_host passes, evaluated for each kind of row."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    from woof.hex import cuda_suite_physics_v841 as seam

    tree = ast.parse((Path(seam.__file__).parent / "drivers" / "run_cuda_v841_forecast.py").read_text())
    prepare = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_forecast_host")
    passed, = (k.value for n in ast.walk(prepare) if isinstance(n, ast.Call)
               for k in n.keywords if k.arg == "engine_validated")
    code = compile(ast.Expression(passed), "driver", "eval")
    generic = _resolve("arwen_mpas_column", "thompson-graupel-hail-mp38").backend_row
    for adapter, row, expected in ((seam, generic, True), (seam, "mynn_ruc_gsl_column", False), (None, generic, False)):
        assert eval(code, {"suite_adapter": adapter, "backend_row": SimpleNamespace(name=row)}) is expected
