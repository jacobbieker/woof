"""A nest present from the start builds the orographic statistics it reads.

WRF's geogrid writes VAR_SSO, VAR, CON, OA1-4, OL1-4 and the GSL LS/SS
sets for every domain, so topo_wind, gwd_opt and WRF v4.8.0's kim_tofd run
on a nest exactly as on the root.  These tests use a synthetic two-domain
tree and a synthetic static build; no geography is read.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.config import RunConfig
from woof.static.orographic import (
    GSL_LS_FIELDS, GSL_SS_FIELDS, require_prepared_terrain_drag,
    required_static_fields_for, static_build_kwargs)


_TREE = """\
[experiment]
name = "nest-drag"
start_time = 2026-09-22T12:00:00
run_seconds = 600.0
restart_interval_s = 0.0

[projection]
map_proj = "lambert"
ref_lat = 40.0
ref_lon = -100.0
truelat1 = 30.0
truelat2 = 60.0
stand_lon = -100.0

[shared]
nz = 8
ztop = 20000.0
p_top = 50000.0
eta_levels = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]
ra_lw_physics = 0
ra_sw_physics = 0
bl_pbl_physics = 1
sf_sfclay_physics = 1
{shared}
[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 40
ny = 40
time_step = 15
dx = 3000.0
history_interval_s = 600.0

[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 12
j_parent_start = 12
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 30
ny = 30
history_interval_s = 600.0
{child}"""

_CHILD_DRAG = "kim_tofd = true\ntopo_wind = 1\ngwd_opt = 3"


def _tree(tmp_path, shared="", child="", tail=""):
    from woof.experiment import load_experiment

    path = tmp_path / "nest-drag.toml"
    path.write_text(_TREE.format(shared=shared + "\n" if shared else "",
                                 child=child + "\n" if child else "") + tail)
    return load_experiment(path)


def _run(**over):
    kwargs = dict(nx=4, ny=4, nz=8, dx=1000.0, dy=1000.0, ztop=15000.0,
                  dt=6.0, run_seconds=600.0, bl_pbl_physics=1,
                  sf_sfclay_physics=1)
    return RunConfig(**{**kwargs, **over})


def test_a_static_child_may_set_every_drag_option_the_root_does(tmp_path):
    exp = _tree(tmp_path, child=_CHILD_DRAG)
    root, child = (dc.run for dc in exp.domains)
    assert (root.kim_tofd, root.topo_wind, root.gwd_opt) == (False, 0, 0)
    assert (child.kim_tofd, child.topo_wind, child.gwd_opt) == (True, 1, 3)
    assert required_static_fields_for(root) == ()
    names = set(required_static_fields_for(child))
    assert {"VAR", "VAR_SSO"} | set(GSL_LS_FIELDS) | set(GSL_SS_FIELDS) <= names


def test_kim_tofd_is_per_domain_as_wrfs_registry_declares_it(tmp_path):
    exp = _tree(tmp_path, shared="kim_tofd = true", child="kim_tofd = false")
    assert [dc.run.kim_tofd for dc in exp.domains] == [True, False]


def test_gwd_opt_one_on_a_child_asks_for_elvmax_under_wrf_480(tmp_path):
    exp = _tree(tmp_path, child='gwd_opt = 1\ngwdo_version = "wrf_480"')
    names = required_static_fields_for(exp.domains[1].run)
    assert "ELVMAX" in names and "OA1" in names


def _relocation():
    from test_noah_mosaic_doors import _RELOCATION_TABLES

    return _RELOCATION_TABLES


@pytest.mark.parametrize("option,needle", [
    ("kim_tofd = true", "kim_tofd = true"),
    ("topo_wind = 1", "topo_wind = 1"),
    ("gwd_opt = 3", "gwd_opt = 3")])
def test_a_moving_child_is_still_refused_before_preparation(
        tmp_path, option, needle):
    with pytest.raises(ValueError, match=f"grid_id = 2 .* moves.*{needle}"):
        _tree(tmp_path, child=option, tail=_relocation())
    _tree(tmp_path, tail=_relocation())


@pytest.mark.parametrize("kind", ["relocation", "follow", "spawn"])
@pytest.mark.parametrize("over", [
    {"kim_tofd": True}, {"topo_wind": 1}, {"gwd_opt": 3}, {"gwd_opt": 1}])
def test_every_rebuilt_nest_route_refuses_each_option(kind, over):
    from woof.experiment import _refuse_child_terrain_drag

    child = SimpleNamespace(
        grid_id=2, parent_id=1, run=_run(**over),
        follow=object() if kind == "follow" else None,
        spawn=object() if kind == "spawn" else None)
    relocation = (SimpleNamespace(enabled=True, grid_id=2, moves=(object(),),
                                  follow=None)
                  if kind == "relocation" else None)
    with pytest.raises(ValueError, match="rebuilds the nest"):
        _refuse_child_terrain_drag([child], relocation, "drag.toml")
    child.follow = child.spawn = None
    _refuse_child_terrain_drag([child], None, "still.toml")
    child.run = _run()
    child.follow = object() if kind == "follow" else None
    child.spawn = object() if kind == "spawn" else None
    _refuse_child_terrain_drag([child], relocation, "off.toml")


def test_kim_tofd_outside_the_revised_mm5_layer_reads_nothing():
    run = _run(kim_tofd=True, sf_sfclay_physics=2, bl_pbl_physics=2)
    assert required_static_fields_for(run) == ()
    assert static_build_kwargs(run) == {}


def test_the_build_keyword_is_left_out_with_every_option_off():
    assert static_build_kwargs(None) == {}
    assert static_build_kwargs(_run()) == {}
    for over in ({"kim_tofd": True}, {"topo_wind": 1}, {"gwd_opt": 3},
                 {"sf_lake_physics": 1}):
        run = _run(**over)
        assert static_build_kwargs(run) == {"cfg": run}


def _catalog_build(monkeypatch):
    """build_static_for_domain over a synthetic catalog and synthetic build."""
    from woof.static import build
    from woof.static.build import GeogSelection

    seen = []

    def selection(catalog, domain_id):
        return GeogSelection.fallback(catalog.root)

    def build_static(grid, root, *, selection, timing_report=None):
        seen.append(selection)
        fields = {name: np.zeros((grid.e_sn - 1, grid.e_we - 1))
                  for name in ("HGT_M", "LU_INDEX", "LANDMASK")}
        fields.update({name: np.full((grid.e_sn - 1, grid.e_we - 1), 7.0)
                       for name in selection.orographic})
        if selection.gwdo_480:
            fields["ELVMAX"] = np.full((grid.e_sn - 1, grid.e_we - 1), 9.0)
        return fields

    monkeypatch.setattr(build, "geog_selection_from_catalog", selection)
    monkeypatch.setattr(build, "build_static", build_static)
    build._CATALOG_STATIC_CACHE.clear()
    return seen


def _grid(nx):
    from woof.static.lambert import LambertGrid

    return LambertGrid(
        ref_lat=40.0, ref_lon=-100.0, truelat1=30.0, truelat2=60.0,
        stand_lon=-100.0, dx=1000.0, dy=1000.0, e_we=nx + 1, e_sn=nx + 1)


@pytest.mark.parametrize("over", [
    {"kim_tofd": True}, {"topo_wind": 1}, {"topo_wind": 2}, {"gwd_opt": 3},
    {"gwd_opt": 1, "gwdo_version": "wrf_480"},
    {"kim_tofd": True, "topo_wind": 1, "gwd_opt": 3}])
def test_child_statics_carry_the_fields_its_own_options_read(
        tmp_path, monkeypatch, over):
    from woof.static.build import build_static_for_domain

    seen = _catalog_build(monkeypatch)
    catalog = SimpleNamespace(root=tmp_path)
    child = _run(**over)
    fields = build_static_for_domain(_grid(6), catalog, 2,
                                     **static_build_kwargs(child))
    require_prepared_terrain_drag(fields, child)
    for name in required_static_fields_for(child):
        assert name in fields
    # The same placement without the options is a different build, not a
    # cache hit on the drag-carrying one, and carries none of them.
    plain = build_static_for_domain(_grid(6), catalog, 2,
                                    **static_build_kwargs(_run()))
    assert not set(required_static_fields_for(child)) & set(plain)
    assert len(seen) == 2


def test_a_prepared_child_without_var_is_refused_by_name():
    child = _run(kim_tofd=True)
    with pytest.raises(ValueError, match="prepared_terrain_drag_missing.*VAR"):
        require_prepared_terrain_drag({"HGT_M": np.zeros((2, 2))}, child)
    require_prepared_terrain_drag({"HGT_M": np.zeros((2, 2))}, _run())


def test_the_nest_initializer_asks_for_the_childs_own_statistics(monkeypatch):
    """woof.ingest.nest_init passes the child's cfg to the static build."""
    from woof.ingest import nest_init, preprocess_backend

    monkeypatch.setattr(preprocess_backend, "resolve_preprocess_backend",
                        lambda *args, **kwargs: object())

    class Stop(Exception):
        pass

    calls = []

    def build_static_for_domain(grid, catalog, domain_id, **kwargs):
        calls.append(kwargs)
        raise Stop

    monkeypatch.setattr(nest_init, "build_static_for_domain",
                        build_static_for_domain)
    monkeypatch.setattr(nest_init, "_static_catalog", lambda catalog: catalog)
    for run, expected in ((_run(kim_tofd=True, terrain_opt=1, moist=True),
                           True),
                          (_run(terrain_opt=1, moist=True), False)):
        child = SimpleNamespace(grid_id=2, run=run)
        catalog = SimpleNamespace(preprocess_selection={})
        with pytest.raises(Stop):
            nest_init._prepare_child_input_on_grid_uncached(
                child, object(), catalog, preprocess_backend="cpu")
        assert ("cfg" in calls[-1]) is expected
        if expected:
            assert calls[-1]["cfg"] is run


def test_fetch_geog_plans_a_childs_drag_datasets(tmp_path):
    """Only the child sets the options; the plan still names their data."""
    from woof.geog_assets import geography_for_run

    path = tmp_path / "nest-drag.toml"
    path.write_text(_TREE.format(shared="", child=_CHILD_DRAG))
    datasets = set(geography_for_run(path)["datasets"])
    path.write_text(_TREE.format(shared="", child=""))
    plain = set(geography_for_run(path)["datasets"])
    # Exactly the child's datasets on top of the plain plan: topo_wind = 1
    # reads VAR_SSO (varsso_10m), kim_tofd VAR (orogwd_10m), gwd_opt = 3
    # the GSL LS/SS sets (orogwd3_10m).
    assert datasets - plain == {"varsso_10m", "orogwd_10m", "orogwd3_10m"}
    assert plain <= datasets
    for option, dataset in (("topo_wind = 1", "varsso_10m"),
                            ("kim_tofd = true", "orogwd_10m"),
                            ("gwd_opt = 3", "orogwd3_10m")):
        path.write_text(_TREE.format(shared="", child=option))
        assert set(geography_for_run(path)["datasets"]) - plain == {dataset}


def test_the_namelist_kim_tofd_column_reaches_each_domain(tmp_path):
    """kim_tofd and tofd_factor are max_domains: the nest's entry is its own."""
    import tomllib
    from test_namelist_gaps import _import, _with
    from woof.experiment import build_experiment

    text, _ = _import(tmp_path, _with(physics=(
        " kim_tofd = .false., .true.,\n tofd_factor = 0.003, 0.004,\n")))
    exp = build_experiment(tomllib.loads(text), source="test")
    assert [d.run.kim_tofd for d in exp.domains] == [False, True]
    assert [d.run.tofd_factor for d in exp.domains] == [0.003, 0.004]
    # One entry is d01's alone, as wrf.exe reads a max_domains column.
    text, _ = _import(tmp_path, _with(physics=" kim_tofd = .true.,\n"))
    exp = build_experiment(tomllib.loads(text), source="test")
    assert exp.domains[0].run.kim_tofd is True
    assert all(d.run.kim_tofd is False for d in exp.domains[1:])


def test_a_containment_slid_ancestor_is_refused_like_the_mover():
    from woof.experiment import _refuse_child_terrain_drag

    ancestor = SimpleNamespace(grid_id=2, parent_id=1, run=_run(kim_tofd=True),
                               follow=None, spawn=None)
    relocation = SimpleNamespace(enabled=True, grid_id=3, moves=(object(),),
                                 follow=None,
                                 containment=SimpleNamespace(grid_id=2))
    with pytest.raises(ValueError, match="grid_id = 2 .* moves.*kim_tofd"):
        _refuse_child_terrain_drag([ancestor], relocation, "slide.toml")
    relocation.containment = None
    _refuse_child_terrain_drag([ancestor], relocation, "still.toml")


def test_fetch_geog_plans_elvmax_terrain_for_a_wrf_480_child(tmp_path):
    from woof.geog_assets import geography_for_run

    path = tmp_path / "nest-drag.toml"
    path.write_text(_TREE.format(shared="",
                                 child='gwd_opt = 1\ngwdo_version = "wrf_480"'))
    datasets = set(geography_for_run(path)["datasets"])
    assert {"orogwd_10m", "topo_gmted2010_30s"} <= datasets
