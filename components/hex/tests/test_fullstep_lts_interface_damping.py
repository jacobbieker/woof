"""WOOF_HEX_LTS_INTERFACE_DAMPING=off: no divergence damping on the edges between two rate classes."""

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


def test_the_switch(monkeypatch):
    monkeypatch.delenv(admission.INTERFACE_DAMPING_ENV, raising=False)
    assert admission.interface_damping_mode(None) == "on"
    monkeypatch.setenv(admission.INTERFACE_DAMPING_ENV, "off")
    assert admission.interface_damping_mode(None) == "off" and admission.interface_damping_mode("on") == "on"
    monkeypatch.setenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI", "1")              # its kernel damps from the mesh's own mask
    assert admission.interface_damping_mode("on") == "on"
    with pytest.raises(ValueError, match="GPUWM_HEX_FUSED_DAMP_RU_MULTI"):
        admission.interface_damping_mode(None)
    monkeypatch.delenv("GPUWM_HEX_FUSED_DAMP_RU_MULTI")
    monkeypatch.setenv(admission.INTERFACE_DAMPING_ENV, "0")
    with pytest.raises(ValueError, match="WOOF_HEX_LTS_INTERFACE_DAMPING"):
        admission.interface_damping_mode(None)


def test_one_card_and_several_cards_take_it_alike():
    for cls in (active.FullStepLtsActive, multi.FullStepLtsMulti):
        assert inspect.signature(cls.__init__).parameters["interface_damping"].default is None
        source = inspect.getsource(cls)
        assert "undamp_interface(" in source and '"interface_damping": self.interface_damping' in source
