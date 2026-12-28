"""An imported WRF setup keeps WRF's fixed sea ice; the sea-ice model says when it switches on."""
from types import SimpleNamespace


def test_an_imported_wrf_namelist_leaves_the_ice_model_off(tmp_path):
    from test_namelist_import import WPS_TEXT, INPUT_TEXT
    from woof.experiment import load_experiment
    from woof.namelist_import import import_namelists
    wps, inp, out = (tmp_path / name for name in ("namelist.wps", "namelist.input", "experiment.toml"))
    wps.write_text(WPS_TEXT)
    inp.write_text(INPUT_TEXT)
    text, report = import_namelists(wps, inp)
    out.write_text(text)
    assert {domain.run.seaice_prognostic for domain in load_experiment(out).domains} == {False}
    assert "seaice_prognostic = false" in text


def test_a_written_setting_wins(tmp_path):
    from woof.physics_source_defaults import with_physics_defaults_text
    text = with_physics_defaults_text("[shared]\nseaice_prognostic = true\n", {"seaice_prognostic": False})
    assert "seaice_prognostic = true" in text and "false" not in text


def test_the_line_names_the_prior_and_the_switch():
    from woof.ocean.seaice import activation_line
    cfg = SimpleNamespace(seaice_initial_thickness=1.0)
    line = activation_line(12345, cfg, thickness_given=False)
    assert "12,345" in line and "1 m thick" in line and "seaice_prognostic = false" in line
    assert "0.5 m in the south" in line
    named = activation_line(5, SimpleNamespace(seaice_initial_thickness=0.3), thickness_given=False)
    assert "0.3 m thick everywhere" in named and "south" not in named
    assert "1 m" not in activation_line(5, cfg, thickness_given=True)
    line = activation_line(900, cfg, thickness_given=False, mean=0.234, without=12)
    assert "source's own thickness, 0.23 m on average (12 columns without one at the prior)" in line


def test_the_source_the_prior_and_the_named_start(monkeypatch):
    """1.2.13's join: the source's thickness hid WOOF_SEA_ICE_THICKNESS, left the south 1 m thick and acted in exact mode."""
    import numpy as np
    import pytest
    cp = pytest.importorskip("cupy")
    from woof import correct_mode
    from woof.ocean import seaice
    if correct_mode.STRICT:
        pytest.skip("an exact process keeps WRF's start")
    monkeypatch.setattr(seaice, "_launch", lambda *args, **kw: None)
    monkeypatch.setattr(seaice, "validate", lambda cfg: None)
    monkeypatch.setattr("woof.core.noah_fractional_seaice.prescribed", lambda cfg: False)
    monkeypatch.delenv(seaice.THICKNESS_ENV, raising=False)
    monkeypatch.delenv("WOOF_PHYSICS_EXACT", raising=False)
    cfg = SimpleNamespace(seaice_prognostic=True, sf_surface_physics=2, seaice_initial_thickness=1.0)
    latitude = np.array([[80.0, 80.0, -70.0]])

    def start(**env):
        with monkeypatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            fields = {name: cp.full((1, 3), value, cp.float32) for name, value in
                      (("xice", 1.0), ("lakemask", 0.0), ("tsk", 260.0), ("snow", 0.0), ("sst", 271.0), ("xland", 1.0))}
            seaice.initialize(fields, cfg, source_thickness=cp.asarray([[0.3, 0.0, 0.0]], cp.float32), latitude=latitude)
            return [round(float(v), 3) for v in fields["ice_thickness"].get()[0]]
    assert start() == [0.3, 1.0, 0.5]
    assert start(WOOF_SEA_ICE_THICKNESS="constant") == [1.0, 1.0, 1.0]
    assert start(WOOF_SEA_ICE_THICKNESS="hemisphere") == [1.0, 1.0, 0.5]
    assert start(WOOF_PHYSICS_EXACT="1") == [1.0, 1.0, 1.0]
