"""WOOF_HEX_LTS_INTERFACE_DAMPING (off by default): no divergence damping on the edges between two rate classes."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_fullstep_lts_active as active, cuda_fullstep_lts_multi as multi, fullstep_lts_admission as admission


class _Horizontal:
    cp = np

    def __init__(self):
        self.mesh = SimpleNamespace(spec_zone_mask_edge=np.zeros(6, np.float32))

    def divergence_damping_3d(self, ru, *, spec_zone_mask_edge=None, in_place=False):
        mask = self.mesh.spec_zone_mask_edge if spec_zone_mask_edge is None else spec_zone_mask_edge
        return ru + (1.0 - mask)


def test_every_local_copy_of_an_interface_edge_goes_undamped_and_no_other():
    driver = SimpleNamespace(horizontal=_Horizontal())
    layout = SimpleNamespace(edge_l2g=np.array([40, 7, 12, 99, 3]))       # one more slot follows: native's garbage edge
    assert active.undamp_interface(driver, layout, np.array([3, 7, 50])) == 2
    np.testing.assert_array_equal(driver.horizontal.divergence_damping_3d(np.zeros(6), in_place=True), [1, 0, 1, 1, 0, 1])
    assert not driver.horizontal.mesh.spec_zone_mask_edge.any()           # the mesh's own mask is not touched
    assert active.undamp_interface(driver, layout, np.array([40])) == 1   # a new plan replaces the last one's edges
    np.testing.assert_array_equal(driver.horizontal.divergence_damping_3d(np.zeros(6)), [0, 1, 1, 1, 1, 1])
    assert active.undamp_interface(driver, layout, np.array([50])) == 0   # none here now: the native call is back
    assert "divergence_damping_3d" not in vars(driver.horizontal)


def test_a_class_without_a_shared_edge_keeps_the_native_call():
    driver = SimpleNamespace(horizontal=_Horizontal())
    assert active.undamp_interface(driver, SimpleNamespace(edge_l2g=np.arange(5)), np.array([77])) == 0
    assert "divergence_damping_3d" not in vars(driver.horizontal)


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.delenv(admission.INTERFACE_DAMPING_ENV, raising=False)
    monkeypatch.delenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI", raising=False)
    return monkeypatch


def test_the_switch(clean):
    assert admission.interface_damping_mode(None) == "off"
    clean.setenv(admission.INTERFACE_DAMPING_ENV, "on")
    assert admission.interface_damping_mode(None) == "on" and admission.interface_damping_mode("off") == "off"
    clean.setenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI", "1")              # its kernel damps from the mesh's own mask
    assert admission.interface_damping_mode(None) == "on"
    clean.delenv(admission.INTERFACE_DAMPING_ENV)
    with pytest.raises(ValueError, match="GPUWM_HEX_FUSED_DAMP_RU_MULTI"):
        admission.interface_damping_mode(None)
    clean.delenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI")
    clean.setenv(admission.INTERFACE_DAMPING_ENV, "0")
    with pytest.raises(ValueError, match="WOOF_HEX_LTS_INTERFACE_DAMPING"):
        admission.interface_damping_mode(None)


def test_a_resume_continues_with_its_checkpoints_setting(clean):
    key, resumed = admission.INTERFACE_DAMPING_KEY, admission.resumed_interface_damping
    assert resumed(None) == ("off", "default", None)
    assert resumed({key: "off"}) == ("off", "checkpoint", None)
    mode, source, said = resumed({key: "on"})
    assert (mode, source) == ("on", "checkpoint") and "continues with its checkpoint's" in said
    clean.setenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI", "1")              # fits the setting the run continues with
    assert resumed({key: "on"})[0] == "on"
    clean.delenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI")
    for recorded, asked in (("on", "off"), ("off", "on")):
        clean.setenv(admission.INTERFACE_DAMPING_ENV, asked)
        assert resumed({key: asked}) == (asked, "checkpoint", None)
        with pytest.raises(ValueError, match=f"written with {admission.INTERFACE_DAMPING_ENV}={recorded} and this run asks for {asked}"):
            resumed({key: recorded})


def test_a_checkpoint_from_before_the_record(clean):
    resumed = admission.resumed_interface_damping
    mode, source, said = resumed({}, classes_sealed=True)           # it holds rate classes: damped, the default then
    assert (mode, source) == ("on", "checkpoint without a record") and "continues with 'on'" in said
    mode, source, said = resumed({})                                # it may be from a one-step run
    assert (mode, source) == ("off", "default") and "does not record" in said
    clean.setenv(admission.INTERFACE_DAMPING_ENV, "off")
    assert resumed({}, classes_sealed=True)[:2] == ("off", admission.INTERFACE_DAMPING_ENV)


def test_class_state_is_named_by_the_clock():
    from fractions import Fraction
    from woof.hex.mpasphys.lts_v842 import class_checkpoint_dir, sealed_class_dir
    for seconds, name in ((1800, "checkpoint.t00001800.pkl"), (Fraction(7200), "checkpoint.f002.pkl"), (10800.0, "checkpoint.f003.pkl")):
        assert sealed_class_dir("run", seconds) == class_checkpoint_dir(f"run/{name}")


def test_every_checkpoint_of_a_class_run_records_it():
    from woof.hex import moving_checkpoint
    from woof.hex.drivers import fullstep_lts_forecast_v841 as arwen, fullstep_lts_restart_v841 as restart
    from woof.hex.mpasphys import lts_v842, moving_v842
    key = admission.INTERFACE_DAMPING_KEY
    assert f'"{key}": active.interface_damping' in inspect.getsource(restart.download_checkpoint)
    for export in (moving_checkpoint.export_boundary, moving_checkpoint.export_boundary_blocks):
        assert f"{key}=active.interface_damping" in inspect.getsource(export)
    assert f"payload['{key}'] = self.{key}" in inspect.getsource(moving_v842.MovingRoute.carrier_payload)
    assert f"moving_state['route'].{key} = damping" in inspect.getsource(lts_v842)
    for module in (arwen, lts_v842):
        assert inspect.getsource(module).count("interface_damping=damping") == 2      # one card and several


def test_one_card_and_several_cards_take_it_alike():
    for cls in (active.FullStepLtsActive, multi.FullStepLtsMulti):
        assert inspect.signature(cls.__init__).parameters["interface_damping"].default is None
        source = inspect.getsource(cls)
        assert "undamp_interface(" in source and '"interface_damping": self.interface_damping' in source
