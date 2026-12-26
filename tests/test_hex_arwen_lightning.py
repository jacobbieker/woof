"""WRF's lightning_option on the WOOF-ArWen route (woof.hex.arwen_lightning): host only, deterministic.

The refusals by name, the resolution (recorded, never an engine setting, the seam unchanged), the activation clock
and the column assembly.  The device fold is tests/test_hex_arwen_lightning_gpu.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import arwen_lightning as al
from woof.hex import physics_suites as ps
from woof.hex.errors import ConfigurationRefusal


def _refused(overrides, suite="arwen_mpas_column"):
    with pytest.raises(ps.PhysicsSelectionRefusal) as caught:
        ps.resolve_physics(suite, overrides)
    return {item.knob: item for item in caught.value.refusals}


def test_on_is_recorded_and_keeps_the_seam():
    off = ps.resolve_physics("arwen_mpas_column", {})
    on = ps.resolve_physics("arwen_mpas_column", {"lightning_option": "2", "lightning_dt": "60",
                                                  "lightning_start_seconds": 300, "flashrate_factor": 0.5,
                                                  "iccg_method": 1, "iccg_prescribed_num": 3,
                                                  "iccg_prescribed_den": 1, "cellcount_method": 2})
    assert (on.seam, on.backend_row) == (off.seam, off.backend_row) == ("frozen", "wsm6_column")
    assert dict(on.settings) == {}
    assert dict(on.overrides) == {"lightning_option": 2, "lightning_dt": 60.0, "lightning_start_seconds": 300.0,
                                  "flashrate_factor": 0.5, "iccg_method": 1, "iccg_prescribed_num": 3.0,
                                  "iccg_prescribed_den": 1.0, "cellcount_method": 2}
    config = al.request_from(on.overrides)
    assert (config.option, config.lightning_dt, config.start_seconds, config.iccg_method) == (2, 60.0, 300.0, 1)
    assert config.names == ("ic_flashrate", "cg_flashrate", "ic_flashcount", "cg_flashcount")
    assert al.request_from({"lightning_option": 3}).names[-1] == "lpi"


def test_off_is_not_this_module():
    assert not al.requested({}) and not al.requested({"lightning_option": 0})
    assert not al.requested({"lightning_option": "0"}) and al.requested({"lightning_option": "1"})
    assert al.request_from({"lightning_option": 0, "lightning_dt": 5}) is None
    assert al.host_request({}) is None
    assert al.host_request({"physics_resolution": {"overrides": {}}}) is None
    al.refuse_unwired(None, "a same-host rank run")
    al.refuse_unwired({"physics_resolution": None}, "a same-host rank run")
    al.refuse_for_run({}, adaptive=object(), cycling={"restart_from": "x"})


@pytest.mark.parametrize("overrides,knob,words", [
    ({"lightning_option": 11}, "lightning_option", "ktop_deep"),
    ({"lightning_option": 1, "iccg_method": 4}, "iccg_method", "held"),
    ({"lightning_option": 2, "cldtop_adjustment": 1.0}, "cldtop_adjustment", "read only by lightning_option=11"),
    ({"lightning_option": 5}, "lightning_option", "no flash or LPI producer"),
    ({"lightning_option": 1.5}, "lightning_option", "integer"),
    ({"lightning_option": 1, "lightning_dt": -1}, "lightning_dt", "negative"),
    ({"lightning_option": 1, "flashrate_factor": "nan"}, "flashrate_factor", "finite"),
    ({"lightning_option": 1, "cellcount_method": 3}, "lightning_option", "cellcount_method=3"),
    ({"lightning_option": 1, "iccg_method": 1, "iccg_prescribed_num": 0, "iccg_prescribed_den": 0},
     "lightning_option", "0/0"),
    ({"lightning_option": 1, "iccg_method": 1, "iccg_prescribed_num": -2, "iccg_prescribed_den": 2},
     "lightning_option", "-1"),
])
def test_refused_by_name(overrides, knob, words):
    refusals = _refused(overrides)
    assert knob in refusals, [item.line() for item in refusals.values()]
    assert words in refusals[knob].reason
    assert refusals[knob].follow_up


def test_option_11_follow_up_names_the_working_options():
    row = ps.load_table()["refused_settings"]["settings"]["lightning_option"]
    assert list(row["refused_values"]) == ["11"]
    assert "lightning_option=1, 2 or 3" in _refused({"lightning_option": 11})["lightning_option"].follow_up


def _host(option=1, **extra):
    return {"physics_resolution": {"overrides": {"lightning_option": option, **extra}}}


@pytest.mark.parametrize("kwargs,words", [
    ({"adaptive": object()}, "adaptive"),
    ({"cycling": {"restart_from": "checkpoint.pkl", "checkpoint_steps": ()}}, "checkpoint"),
    ({"cycling": {"restart_from": None, "checkpoint_steps": (60,)}}, "checkpoint"),
])
def test_driver_refusals(kwargs, words):
    with pytest.raises(ConfigurationRefusal, match=words):
        al.refuse_for_run(_host(), **kwargs)
    al.refuse_for_run(_host(), cycling={"restart_from": None, "checkpoint_steps": (), "jedi_background": True})


@pytest.mark.parametrize("mode", ["a same-host rank run", "local time stepping",
                                  "active full-step local time stepping (the class executor)"])
def test_partitioned_layouts_are_refused(mode):
    with pytest.raises(ConfigurationRefusal, match="whole patch"):
        al.refuse_unwired(_host(), mode)


def _module(option=1, dt=30.0, scalars=("qv", "qc", "qr", "qi", "qs", "qg"), **extra):
    config = al.request_from({"lightning_option": option, **extra})
    n = 4
    return al.ArwenLightning(np, config, n_cells=n, dt=dt, scalar_names=scalars, xland=np.ones(n + 1),
                             lat_cell=np.radians([30.0, 35.0, -10.0, 0.0]),
                             lon_cell=np.radians([270.0, 10.0, 181.0, 0.0]), area_cell=np.full(n, 9.0e6))


def test_option_3_needs_graupel():
    with pytest.raises(ConfigurationRefusal, match="graupel"):
        _module(option=3, scalars=("qv", "qc", "qr", "qi", "qs"))
    _module(option=1, scalars=("qv", "qc", "qr", "qi", "qs"))
    with pytest.raises(ConfigurationRefusal, match="water vapour"):
        _module(option=1, scalars=("qc",))


def test_geography():
    module = _module()
    np.testing.assert_allclose(module.lat, [30.0, 35.0, -10.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(module.lon, [-90.0, 10.0, -179.0, 0.0], atol=1e-4)
    assert module.spacing == 3000.0
    assert module.xland.shape == (4,)


def _clock(module, steps):
    due = []
    for step in steps:
        following = module.following(step)
        if following is not None:
            due.append(step)
            module.activation = following
    return due


def test_activation_clock_every_step():
    module = _module(dt=30.0)
    assert not module.due(0)
    assert _clock(module, range(1, 11)) == list(range(1, 11))


def test_activation_clock_interval_and_start():
    # WRF: due when ltngacttime lies in [(step-1)*dt, step*dt]; then advanced by lightning_dt past the step end
    module = _module(dt=30.0, lightning_dt=300, lightning_start_seconds=600)
    assert _clock(module, range(1, 61)) == [20, 30, 40, 50, 60]
    # the same as woof.core.lightning's clock, step by step
    from woof.core.lightning import next_activation
    activation, expected = np.float32(600.0), []
    for step in range(1, 61):
        value = next_activation(activation, (step - 1) * 30.0, 30.0, 300.0)
        if value is not None:
            expected.append(step)
            activation = value
    assert expected == [20, 30, 40, 50, 60]


def test_activation_interval_shorter_than_the_step_activates_once_per_step():
    module = _module(dt=60.0, lightning_dt=25)
    assert _clock(module, range(1, 6)) == [1, 2, 3, 4, 5]
    assert module.activation == pytest.approx(325.0)


def test_column_assembly():
    nl, n = 3, 2
    zgrid = np.array([[100.0, 0.0, 9.0], [1100.0, 1000.0, 9.0], [3100.0, 3000.0, 9.0],
                      [6100.0, 6000.0, 9.0]], dtype=np.float32)
    qv = np.full((nl, n + 1), 0.01, dtype=np.float32)
    theta = np.array([[300.0, 301.0, 0.0], [305.0, 306.0, 0.0], [315.0, 316.0, 0.0]], dtype=np.float32)
    theta_m = theta * (np.float32(1.0) + al.RVORD * qv)
    exner = np.full((nl, n + 1), 0.9, dtype=np.float32)
    w = np.arange(4 * (n + 1), dtype=np.float32).reshape(4, n + 1)
    qg = np.full((nl, n + 1), 1e-3, dtype=np.float32)
    refl = np.full((nl, n + 1), 40.0, dtype=np.float32)
    fields = al.assemble_columns(np, theta_m=theta_m, qv=qv, exner=exner, w=w, zgrid=zgrid,
                                 species={"qg": qg}, refl=refl, xland=[1.0, 2.0, 2.0], lat=[1.0, 2.0, 3.0],
                                 lon=[4.0, 5.0, 6.0], n=n)
    for name in ("t", "theta", "pi", "z", "dz", "qc", "qr", "qi", "qs", "qg", "refl"):
        assert fields[name].shape == (nl + 1, 1, n) and fields[name].dtype == np.float32, name
    assert fields["w"].shape == (nl + 1, 1, n)
    for name in ("ht", "land", "lat", "lon", "top"):
        assert fields[name].shape == (1, n), name
    assert fields["inputnum"].shape == (12, 1, n)
    np.testing.assert_allclose(fields["theta"][:nl, 0], theta[:, :n], rtol=2e-7)
    np.testing.assert_array_equal(fields["theta"][nl], fields["theta"][nl - 1])          # WRF's top memory level
    np.testing.assert_array_equal(fields["t"][:nl, 0], fields["theta"][:nl, 0] * np.float32(0.9))
    np.testing.assert_array_equal(fields["z"][:nl, 0], [[600.0, 500.0], [2100.0, 2000.0], [4600.0, 4500.0]])
    np.testing.assert_array_equal(fields["dz"][:, 0], [[1000.0, 1000.0], [2000.0, 2000.0], [3000.0, 3000.0],
                                                       [0.0, 0.0]])
    np.testing.assert_array_equal(fields["ht"], [[100.0, 0.0]])
    np.testing.assert_array_equal(fields["w"][:, 0], w[:, :n])
    np.testing.assert_array_equal(fields["refl"][:, 0], [[40.0, 40.0]] * nl + [[-35.0, -35.0]])
    np.testing.assert_array_equal(fields["qg"][:, 0], np.array([[1e-3, 1e-3]] * nl + [[0.0, 0.0]], dtype=np.float32))
    assert not fields["qc"].any()
    np.testing.assert_array_equal(fields["land"], [[1.0, 2.0]])
    assert (fields["top"] == 1).all() and fields["top"].dtype == np.int32
    no_refl = al.assemble_columns(np, theta_m=theta_m, qv=qv, exner=exner, w=w, zgrid=zgrid, species={},
                                  refl=None, xland=[1.0, 2.0], lat=[0.0, 0.0], lon=[0.0, 0.0], n=n)
    assert not no_refl["refl"].any()
