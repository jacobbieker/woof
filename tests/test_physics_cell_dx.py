"""``physics_cell_dx``: which configurations take it, and what is refused (host only)."""
from __future__ import annotations

import dataclasses
import re
import types

import numpy as np
import pytest

from woof import config
from woof.core import mpas_column_suite as suite
from woof.core import physics_cell_dx as cell

import mpas_column_physics_cases as cases


def _physics(**extra):
    return dict(cases.selections(("drag",))["drag.gwdo"], **{"physics_cell_dx": True, **extra})


def _cfg(**changes):
    return dataclasses.replace(suite.column_physics_plan(_physics()).config, **changes)


def test_the_key_is_unset_by_default_and_then_absent_from_the_identity():
    field = config.RunConfig.__dataclass_fields__["physics_cell_dx"]
    assert field.default is None and field.kw_only
    from woof.checkpoint_identity import CAMPAIGN_IMPLICIT_RUN_KEYS
    assert CAMPAIGN_IMPLICIT_RUN_KEYS["physics_cell_dx"] is None


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("gwd_opt", [1, 3])
def test_unset_the_drag_follows_the_per_cell_rule(gwd_opt, strict, monkeypatch):
    from woof import correct_mode
    unset, false, true = (_cfg(gwd_opt=gwd_opt, physics_cell_dx=value) for value in (None, False, True))
    no_drag = _cfg(gwd_opt=0, physics_cell_dx=None)
    monkeypatch.setattr(correct_mode, "STRICT", strict)
    assert cell.cell_dx_refusal(unset) is None
    assert [cell.drag_spacing(cfg) for cfg in (unset, false, true)] == ["per cell", "one", "per cell"]
    assert cell.drag_spacing(no_drag) is None


def test_gfs_v17_runs_its_own_drag_and_follows_no_rule():
    # Its group replaces the driver's physics, so an older checkpoint has nothing to refuse.
    cfg = _cfg(gwd_opt=3, physics_cell_dx=None, physics_order="gfs_v17_group")
    assert cell.drag_spacing(cfg) is None and cell.cell_dx_refusal(cfg) is None
    cell.resume_drag(types.SimpleNamespace(drag_spacing=cell.drag_spacing(cfg)), {})
    assert "its own physics" in cell.cell_dx_refusal(dataclasses.replace(cfg, physics_cell_dx=True))


def test_unset_the_engine_alone_moves_only_the_drag():
    # Any other scheme asks physics_dx: the one dx unless the key is true or the hex backend says otherwise.
    cfg = _cfg(physics_cell_dx=None)
    graded = types.SimpleNamespace(column_dx_differs=True, gf_dx_column=object())
    assert cell.physics_dx(cfg, graded, (1, 4)) is cfg.dx


def test_the_wrf_route_and_a_uniform_mesh_keep_the_one_dx():
    # The WRF route's driver has no column spacing; a uniform mesh's columns all equal dx.
    import numpy as np
    cfg = _cfg(physics_cell_dx=None)
    uniform = np.full(4, cfg.dx, np.float32)
    assert not cell.columns_differ(uniform, cfg.dx) and not cell.columns_differ(None, cfg.dx)
    assert cell.columns_differ(np.append(uniform, 2 * cfg.dx), cfg.dx)
    for driver in (None, types.SimpleNamespace(gf_dx_column=None, column_dx_differs=False),
                   types.SimpleNamespace(gf_dx_column=uniform, column_dx_differs=False)):
        assert cell.drag_dx(cfg, driver, (1, 4)) is cfg.dx


def _backend(now, differ=True):
    from woof.hex.cuda_suite_physics_v841 import PersistentSuiteCudaPhysicsBackendV841 as Backend
    backend = object.__new__(Backend)
    backend._seam = types.SimpleNamespace(
        drag_spacing=now, _driver=types.SimpleNamespace(column_dx_differs=differ))
    return backend


OLD, ONE, PER_CELL = {}, {"orographic_drag_spacing": "one"}, {"orographic_drag_spacing": "per cell"}


def _remap(backend, identity):
    from woof.hex.moving_physics import restore_remapped_backend
    payload = {"backends": [{"identity": identity}]}
    backend.restart_state = lambda: {"identity": {"orographic_drag_spacing": backend._seam.drag_spacing}}
    restore_remapped_backend(backend, payload, None, None, base_dt=1., rate=1,
                             mapped_cache={"ice_complete_payload": payload})


@pytest.mark.parametrize("identity,now,setting", [(OLD, "per cell", True), (ONE, "per cell", True),
                                                  (PER_CELL, "one", False)])
def test_a_set_value_that_contradicts_the_checkpoint_is_refused_by_name(identity, now, setting):
    from woof.hex.cuda_suite_physics_v841 import CUDA_SUITE_PHYSICS_V841_SCHEMA as schema
    match = f"orographic drag read .*physics_cell_dx = {str(setting).lower()} asks for .*Leave physics_cell_dx unset"
    backend = _backend(now)
    backend._seam.drag_setting = setting
    with pytest.raises(ValueError, match=match):
        backend.restore_restart_state({"schema": schema, "identity": identity})
    with pytest.raises(ValueError, match=match):
        _remap(backend, identity)


@pytest.mark.parametrize("identity", [OLD, ONE])
def test_unset_a_checkpoint_goes_on_with_the_drag_it_was_made_with_and_says_so(identity, capsys):
    from woof.core import physics_cell_dx as cell
    cell._say_kept.cache_clear()
    backend = _backend("per cell")
    backend._resume_drag_spacing(identity)
    backend._resume_drag_spacing(identity)
    assert backend._seam.drag_spacing == "one" and backend._seam._driver.drag_keeps_one_spacing is True
    assert capsys.readouterr().out.count("goes on with it") == 1
    cfg = _cfg(gwd_opt=1, physics_cell_dx=None)
    assert cell.drag_dx(cfg, backend._seam._driver, (1, 4)) is cfg.dx


@pytest.mark.parametrize("identity,now,differ", [
    (OLD, "one", True), (PER_CELL, "per cell", True), (OLD, None, True), (OLD, "per cell", False)])
def test_a_checkpoint_with_the_same_drag_or_the_same_words_is_not_refused(identity, now, differ, capsys):
    backend = _backend(now, differ)
    backend._seam.drag_setting = True
    backend._resume_drag_spacing(identity)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("now", ["per cell", "one", None])
def test_the_checkpoint_names_the_drags_rule(now, monkeypatch):
    backend = _backend(now)
    monkeypatch.setattr(type(backend).__mro__[1], "_restart_identity", lambda self: {})
    backend._profile = {"id": "p"}
    backend._constructor = types.SimpleNamespace(selection={}, identity_sha256="")
    backend._engine = types.SimpleNamespace(manifest={}, version="")
    assert backend._restart_identity().get("orographic_drag_spacing") == now


@pytest.mark.parametrize("line", ["physics_cell_dx = true", "physics_cell_dx = false"])
def test_the_one_domain_loader_refuses_the_key(line, tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(f"[run]\nnx = 24\nny = 24\nnz = 8\ndx = 1000.0\ndy = 1000.0\nztop = 10000.0\ndt = 6.0\nrun_seconds = 60.0\nnum_soil_layers = 5\ngwd_opt = 1\n"
                    f"bl_pbl_physics = 1\nsf_sfclay_physics = 1\nsf_surface_physics = 1\n{line}\n")
    with pytest.raises(ValueError, match=f"{line} is for hex meshes"):
        config.load_config(path)


@pytest.mark.parametrize("gwd_opt", [1, 3])
def test_both_drags_are_admitted(gwd_opt):
    assert suite.column_physics_plan(_physics(gwd_opt=gwd_opt)).config.physics_cell_dx is True


@pytest.mark.parametrize("option", ["revised-mm5", "classic-mm5", "mynn", "pleim-xiu"])
def test_the_surface_layers_with_a_gust_are_admitted(option):
    physics = dict(cases.selections(("surface_layer",))[f"surface_layer.{option}"], physics_cell_dx=True)
    assert suite.column_physics_plan(physics).config.physics_cell_dx is True


def test_a_run_where_nothing_reads_it_is_refused():
    physics = dict(cases.selections(("surface_layer",))["surface_layer.gfs"], physics_cell_dx=True)
    with pytest.raises(ValueError, match="no selected scheme reads it"):
        suite.column_physics_plan(physics)


def test_a_value_that_is_not_a_bool_is_refused():
    assert "true or false" in cell.cell_dx_refusal(_cfg(physics_cell_dx=1))


def test_exact_mode_takes_it(monkeypatch):
    # MPAS v8.4.2 hands both drags each cell's own spacing, so the switch is the reference's reading there.
    from woof import correct_mode
    cfg = _cfg()
    monkeypatch.setattr(correct_mode, "STRICT", True)
    assert cell.cell_dx_refusal(cfg) is None


def test_the_scalar_is_returned_untouched_when_off():
    cfg = _cfg(physics_cell_dx=False)
    assert cell.physics_dx(cfg, None, (1, 4)) is cfg.dx


def test_the_perturbed_mynn_surface_unit_takes_a_column_spacing():
    from woof.core.spp_kernel_sources import specialized_source
    source = specialized_source("mynn_surface", defines=(("MYNN_SFCLAY_DX2D", 1),))
    assert source.startswith("#define MYNN_SFCLAY_DX2D 1\n") and "dx = dx2d[idx];" in source
    assert "pattern_spp_pbl)" in source.split("real dx, int itimestep", 1)[1][:160]


def test_the_open_water_pass_on_sea_ice_reads_the_column_spacing():
    import inspect

    from woof.hex import arwen_seaice
    assert "cfg.dx" not in inspect.getsource(arwen_seaice)


def test_the_3d_tke_step_beside_mynn_is_refused():
    assert "pbl3d_opt" in cell.cell_dx_refusal(_cfg(pbl3d_opt=1))


def test_the_switch_without_a_column_spacing_is_refused():
    with pytest.raises(ValueError, match="physics_cell_dx = true needs one spacing per column"):
        cell.physics_dx(_cfg(), None, (1, 4))


@pytest.mark.parametrize("switch,scheme,value", [
    ("physics_cell_dx", {"gwd_opt": 1}, True), ("physics_cell_dx", {"gwd_opt": 1}, False),
    ("cumulus_cell_dx", {"cu_physics": 1}, True)])
def test_a_lat_lon_domain_refuses_both_switches(switch, scheme, value):
    from datetime import datetime

    from woof.experiment import build_experiment
    document = {
        "experiment": {"name": "lat-lon", "start_time": datetime(2020, 1, 1), "run_seconds": 60.,
                       "restart_interval_s": 0.},
        "shared": {"nz": 8, "ztop": 10000., "moist": True, "num_soil_layers": 5,
                   "bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 1, **scheme, switch: value},
        "domain": [{"grid_id": 1, "parent_id": 0, "nx": 24, "ny": 24, "i_parent_start": 1, "j_parent_start": 1,
                    "parent_grid_ratio": 1, "parent_time_step_ratio": 1, "dx": 1000., "time_step": 6,
                    "history_interval_s": 60.}],
    }
    with pytest.raises(ValueError, match=f"{switch} = {str(value).lower()} is for hex meshes"):
        build_experiment(document, source="cell dx test")


MYNN_CFG = {"gwd_opt": 0, "bl_pbl_physics": 5, "sf_sfclay_physics": 5}


@pytest.mark.parametrize("extra,correct,want", [
    ({}, True, "per cell"), ({}, False, "one"), ({"physics_cell_dx": False}, True, "one"),
    ({"physics_cell_dx": True}, False, "per cell"), ({"pbl3d_opt": 1}, True, "one"),
    ({"bl_pbl_physics": 1, "sf_sfclay_physics": 1}, True, "per cell"),
    ({"bl_pbl_physics": 1, "sf_sfclay_physics": 2}, True, None)])
def test_unset_the_gust_and_mynn_are_per_cell_in_correct_mode_only(extra, correct, want):
    cfg = _cfg(**{**MYNN_CFG, "physics_cell_dx": None, **extra})
    assert cell.scheme_spacing(cfg, correct) == want


def test_the_backends_rule_wins_over_the_key_and_leaves_the_drag_alone(monkeypatch):
    monkeypatch.setattr(cell, "_column_dx", lambda driver, shape: "columns")
    driver = types.SimpleNamespace(column_dx_differs=True, scheme_column_dx=True)
    unset, true = (_cfg(physics_cell_dx=value) for value in (None, True))
    assert cell.physics_dx(unset, driver, (2,)) == "columns"
    driver.scheme_column_dx = False
    assert cell.physics_dx(unset, driver, (2,)) is unset.dx and cell.drag_dx(unset, driver, (2,)) == "columns"
    driver.scheme_column_dx = None
    assert cell.physics_dx(true, driver, (2,)) == "columns"


def _scheme_backend(mode="correct", differ=True, **extra):
    from woof.hex.cuda_suite_physics_v841 import PersistentSuiteCudaPhysicsBackendV841 as Backend
    backend = object.__new__(Backend)
    backend._constructor = types.SimpleNamespace(physics_mode=mode)
    seam = types.SimpleNamespace(
        _cfg=_cfg(**{**MYNN_CFG, "physics_cell_dx": None, **extra}), drag_spacing=None,
        _driver=types.SimpleNamespace(column_dx_differs=differ, scheme_column_dx=None))
    backend._bind_scheme_spacing(seam)
    backend._seam = seam
    return backend


@pytest.mark.parametrize("columns, differ", [([3000.0, 9000.0], True), ([3000.0, 3000.0], False), (None, False)])
@pytest.mark.parametrize("mode", ["correct", "exact"])
def test_the_plain_column_seam_gets_the_rule_from_its_own_columns(mode, columns, differ):
    """The plain suite's seam has no drag_spacing and does not say whether its columns differ."""
    from woof.hex.cuda_arwen_physics_v841 import PersistentTwoPhaseCudaPhysicsBackendV841 as Backend
    backend = object.__new__(Backend)
    backend._constructor = types.SimpleNamespace(physics_mode=mode)
    column = None if columns is None else types.SimpleNamespace(get=lambda: np.asarray(columns, np.float32))
    cfg = _cfg(sf_sfclay_physics=1, physics_cell_dx=None, dx=3000.0)
    seam = types.SimpleNamespace(_cfg=cfg, _driver=types.SimpleNamespace(
        gf_dx_column=column, column_dx_differs=False, scheme_column_dx=None))
    backend._bind_scheme_spacing(seam)
    assert seam._driver.column_dx_differs is differ
    assert seam._driver.scheme_column_dx is (differ and mode == "correct")


def test_an_older_checkpoint_keeps_one_spacing_and_says_so_once(capsys):
    cell.say_schemes_kept.cache_clear()
    backend = _scheme_backend()
    assert backend._seam._driver.scheme_column_dx is True
    for identity in ({}, {"gust_and_mynn_spacing": "one"}):
        backend._follow_scheme_rule(backend._scheme_rule_of(identity))
        assert backend._scheme_spacing() == "one" and backend._seam._driver.scheme_column_dx is False
    assert capsys.readouterr().out.count("note:") == 1
    rebuilt = types.SimpleNamespace(_cfg=backend._seam._cfg, drag_spacing=None, _driver=types.SimpleNamespace(
        column_dx_differs=True, scheme_column_dx=None))
    backend._bind_scheme_spacing(rebuilt)       # a rollback's new seam
    assert rebuilt._driver.scheme_column_dx is False


def test_a_class_of_equal_cells_still_names_the_rule_of_the_run(capsys):
    # A move may put graded cells into it, or take the run's rule from it.
    backend = _scheme_backend(differ=False)
    backend._follow_scheme_rule(backend._scheme_rule_of({}))
    assert backend._scheme_spacing() == "one" and not capsys.readouterr().out


def test_a_new_checkpoint_goes_on_per_cell(capsys):
    backend = _scheme_backend()
    backend._follow_scheme_rule(backend._scheme_rule_of({"gust_and_mynn_spacing": "per cell"}))
    assert backend._seam._driver.scheme_column_dx is True and not capsys.readouterr().out


@pytest.mark.parametrize("extra,identity", [
    ({"physics_cell_dx": True}, {"gust_and_mynn_spacing": "one"}),
    ({"physics_cell_dx": False}, {"gust_and_mynn_spacing": "per cell"}),
    ({"mode": "exact"}, {"gust_and_mynn_spacing": "per cell"})])
def test_a_checkpoint_that_contradicts_the_run_is_refused_by_name(extra, identity):
    with pytest.raises(ValueError, match="gust and MYNN read .*physics_cell_dx"):
        _scheme_backend(**extra)._scheme_rule_of(identity)
    assert _scheme_backend(differ=False, **extra)._scheme_rule_of(identity) is not None


def test_an_older_opt_in_checkpoint_was_per_cell():
    assert _scheme_backend(physics_cell_dx=True)._scheme_rule_of({}) == "per cell"


@pytest.mark.parametrize("keeps_one", [False, True])
def test_the_drag_follows_its_own_rule_and_not_the_gusts(keeps_one):
    """THE BREAKAGE THIS PREVENTS: a resumed forecast whose gust keeps one spacing, and every exact-mode run, had its
    drag read the finest spacing in every cell, 0.2 m/s off the wind over mountains in an hour."""
    import cupy as cp

    from woof.core.physics import PhysicsDriver
    seen, plane = {}, np.zeros((1, 4), np.float32)
    column = cp.asarray([[60e3, 90e3, 120e3, 240e3]], cp.float32)
    driver = types.SimpleNamespace(
        fields=dict.fromkeys(("pblh", "kpbl", "xland", "br"), plane), sase_active=False, bldt_seconds=300.0,
        state=types.SimpleNamespace(sina=plane, cosa=plane), gf_dx_column=column, column_dx_differs=True,
        scheme_column_dx=False, drag_keeps_one_spacing=keeps_one)
    driver.cell_spacing = lambda cfg: PhysicsDriver.cell_spacing(driver, cfg)
    cfg = _cfg(physics_cell_dx=None)
    drag = types.SimpleNamespace(gwd_opt=1, apply_gwd=lambda *args, **words: seen.update(words))
    PhysicsDriver._apply_gwd(driver, drag, cfg, {"du": plane, "dv": plane}, {})
    assert driver.cell_spacing(cfg) == cfg.dx
    if keeps_one:
        assert seen["dx"] == cfg.dx
    else:
        np.testing.assert_array_equal(cp.asnumpy(seen["dx"]), cp.asnumpy(column))
