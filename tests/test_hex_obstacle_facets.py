"""obstacle_heat_opt = 2 on the hex mesh: the facet energy balance
(woof.core.obstacle_facets on woof.hex.obstacles' heated cells).

Host: the settings and the door take option 2 and its keys, refuse them
without it, and exact mode refuses the option by name.  Device: every
surface of a solid column is a facet with a slab; the facets start 10 K
above the air, and over a few steps (each dynamics subcycle's last RK stage
steps the slabs with that stage's flux) the air gains, in theta units, what
the surfaces give up, and each slab stores what its two surfaces take.  The
facet records go out and come back by key, and records of other faces
refuse.  Under each numerics mode in child processes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _numerics_child  # noqa: E402
from test_hex_obstacle_heat import _args, _column  # noqa: E402

FACETS = dict(obstacle_heat_opt=2, obstacle_wall_temperature=310.0,
              obstacle_roof_temperature=310.0, obstacle_indoor_temperature=295.0)


def _settings(**kw):
    from woof.hex.obstacles import ObstacleSettings
    return ObstacleSettings(**{**FACETS, **kw})


def test_settings_take_option_two_and_refuse_its_keys_without_it():
    from woof.config import ConfigurationRefused
    from woof.hex.obstacles import ObstacleSettings
    s = _settings(obstacle_wall_material="brick")
    assert s.as_dict()["obstacle_wall_material"] == "brick"
    assert "obstacle_indoor_temperature" not in ObstacleSettings(
        obstacle_heat_opt=1, obstacle_wall_temperature=300.0,
        obstacle_roof_temperature=300.0).as_dict()
    with pytest.raises(ConfigurationRefused, match="silently ignored"):
        ObstacleSettings(obstacle_heat_opt=1, obstacle_wall_temperature=300.0,
                         obstacle_roof_temperature=300.0, obstacle_indoor_temperature=295.0)
    with pytest.raises(ConfigurationRefused, match="obstacle_indoor_temperature in"):
        _settings(obstacle_indoor_temperature=0.0)
    with pytest.raises(ConfigurationRefused, match="obstacle_roof_material must"):
        _settings(obstacle_roof_material="glass")


def test_exact_mode_refuses_option_two_by_name(monkeypatch):
    from woof import correct_mode
    from woof.config import ConfigurationRefused
    monkeypatch.setattr(correct_mode, "exact_run", lambda environ=None: True)
    with pytest.raises(ConfigurationRefused, match="obstacle_heat_opt = 2 .*exact mode"):
        _settings()


def test_the_door_carries_the_facet_flags(tmp_path):
    from woof.hex import forecast_door as door
    product = tmp_path / "buildings.nc"
    product.write_bytes(b"x")
    got = door._resolve_obstacles(_args(obstacle_opt=1, obstacle_file=product, **FACETS,
                                        obstacle_roof_material="asphalt"))
    assert got["obstacle_heat_opt"] == 2 and got["obstacle_roof_material"] == "asphalt"
    assert got["obstacle_indoor_temperature"] == 295.0
    with pytest.raises(Exception, match="--obstacle-indoor-temperature"):
        door._resolve_obstacles(_args(obstacle_indoor_temperature=295.0))
    parser = argparse.ArgumentParser()
    door.add_forecast_arguments(parser)
    parsed = parser.parse_args(["--obstacle-heat-opt", "2", "--obstacle-indoor-temperature", "296",
                                "--obstacle-wall-material", "stone"])
    assert (parsed.obstacle_heat_opt, parsed.obstacle_indoor_temperature,
            parsed.obstacle_wall_material) == (2, 296.0, "stone")


# --------------------------------------------------------------------------- device

def _cp():
    return pytest.importorskip("cupy")


def _driver():
    from woof.hex import obstacles
    from woof.verify.cases import hex_obstacles as case
    mesh, driver, frames = case.build(2, 1.0, nz=10, ztop=50.0, dt=0.2, sub_steps=4)
    receipt = obstacles.attach(driver, _settings(), _column(mesh, 7, 20.0))
    return mesh, driver, frames, receipt


def test_the_air_gains_what_the_facets_give_up():
    cp = _cp()
    from woof.core import obstacle_facets as of
    from woof.verify.cases import hex_obstacles as case

    mesh, driver, frames, receipt = _driver()
    heat = driver.obstacles.heat
    facets = heat.facets
    assert receipt["facets"]["facets"] == facets.count > 0
    nc = driver.obstacles.shape[2]
    flat = cp.asnumpy(heat.cell).astype(np.int64)
    volume = (np.asarray(mesh.arrays["areaCell"], np.float64)[flat % nc]
              * cp.asnumpy(heat.dz).astype(np.float64))
    aov = cp.asnumpy(heat.aov).astype(np.float64)
    n_cell, n_slot = np.nonzero(facets.slot_face >= 0)
    face = facets.slot_face[n_cell, n_slot]
    area = np.zeros(facets.count)
    area[face] = aov[n_cell, n_slot] * volume[n_cell]
    cell_of = np.zeros(facets.count, np.int64)
    cell_of[face] = flat[n_cell]

    def storage():
        d = facets.device
        t = cp.asnumpy(d["t_hi"]).astype(np.float64) + cp.asnumpy(d["t_lo"])
        w = np.ones(of.NODES)
        w[0] = w[-1] = 0.5
        h = facets.thickness.astype(np.float64) / (of.NODES - 1)
        return facets.heat_capacity * h * (t @ w)

    calls = []
    apply_heat = driver.obstacles.apply_heat

    def recorded(tend, state, diag, zz, *, dt):
        apply_heat(tend, state, diag, zz, dt=dt)
        exner = cp.asnumpy(diag.exner).astype(np.float64).ravel()[cell_of]
        d = facets.device
        hflux = cp.asnumpy(d["hflux"]).astype(np.float64)
        calls.append((float(dt), float((-hflux / exner * area).sum()),
                      float(((cp.asnumpy(d["q_surf"]).astype(np.float64)
                              + cp.asnumpy(d["q_inside"])) * area).sum())))
    driver.obstacles.apply_heat = recorded
    content0 = case._theta_content(driver, mesh, frames["z_w"])
    stored0 = float((storage() * area).sum())
    for _ in range(6):
        driver.atmosphere = driver.step_device().atmosphere
    per = heat.stages
    assert len(calls) % per == 0 and len(calls) >= per
    finals = calls[per - 1::per]
    surface = sum(dt * watts for dt, watts, _ in finals)
    taken = sum(dt * q for dt, _, q in finals)
    air = case.CP_DRY * (case._theta_content(driver, mesh, frames["z_w"]) - content0)
    stored = float((storage() * area).sum()) - stored0
    assert surface > 0 and stored < 0
    assert abs(air / surface - 1.0) < 1e-3, (air, surface)
    assert abs(stored / taken - 1.0) < 1e-4, (stored, taken)
    print("HEXFACETS", air / surface, stored / taken)


def test_facet_records_round_trip_by_key():
    _cp()
    from woof.hex import obstacles
    from woof.hex.errors import ConfigurationRefusal

    _, driver, _, _ = _driver()
    for _ in range(2):
        driver.atmosphere = driver.step_device().atmosphere
    records = obstacles.checkpoint_facets(driver)
    _, fresh, _, _ = _driver()
    obstacles.install_facets(fresh, records)
    for name, value in obstacles.checkpoint_facets(fresh).items():
        assert np.array_equal(np.asarray(value).view(np.uint8),
                              np.asarray(records[name]).view(np.uint8)), name
    moved = dict(records, key=records["key"] + 1)
    with pytest.raises(ConfigurationRefusal, match="facets"):
        obstacles.install_facets(fresh, moved)
    with pytest.raises(ConfigurationRefusal, match="without facet records"):
        obstacles.install_facets(fresh, None)


@pytest.mark.parametrize(*_numerics_child.MODES)
def test_facets_hold_under_each_numerics(numerics, exact):
    _cp()
    if exact == "1":
        pytest.skip("exact mode refuses obstacle_heat_opt = 2")
    _numerics_child.run(__file__, ["test_the_air_gains_what_the_facets_give_up",
                                   "test_facet_records_round_trip_by_key"], numerics, exact)
