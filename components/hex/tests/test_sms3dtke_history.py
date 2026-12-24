"""SMS-3DTKE's PBLH and KPBL in history (woof/hex/sms3dtke_frame.py, docs/hex-km5.md).

Host-side: the registry gates ``kpbl`` on a package only SMS-3DTKE turns on (a PBL-off run has none), so
every other run's pools and history field set are unchanged; the copy helper writes the frame's PBLH and
one-based KPBL into the fields that exist and nothing else.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from woof.hex.mpasphys import resolve_namelist
from woof.hex.sms3dtke_frame import history_boundary_layer, write_history_boundary_layer


def _layout(les_model):
    from woof.hex.mpasphys.framework_backend_v842 import registry_source
    from woof.hex.mpasphys.pool_v842 import RegistryLayout
    text = ("&physics\n config_physics_suite='convection_permitting'\n config_pbl_scheme='off'\n/\n"
            f"&nhyd_model\n config_les_model='{les_model}'\n/\n")
    config = resolve_namelist(text, default_backend="hex-cuda")
    dims = dict(nCells=10, nEdges=30, nVertices=20, nVertLevels=12, maxEdges=6, maxEdges2=12,
                vertexDegree=3, nSoilLevels=4, nOznLevels=59, nAerLevels=1, nMonths=12)
    return RegistryLayout(registry_source(), config, text, dims)


def _diag_physics(layout):
    return {row["name"] for row in layout.fields if row["pool"] == "diag_physics"}


def test_kpbl_is_allocated_only_for_sms_3dtke():
    other, sms = _layout("3d_smagorinsky"), _layout("sms_3dtke")
    assert "sms_3dtke_pbl" in sms.packages and "sms_3dtke_pbl" not in other.packages
    assert "hpbl" in _diag_physics(other)
    assert "kpbl" not in _diag_physics(other)
    assert _diag_physics(sms) - _diag_physics(other) == {"kpbl"}
    assert {(r["pool"], r["name"]) for r in sms.fields} - {(r["pool"], r["name"]) for r in other.fields} \
        == {("diag_physics", "kpbl")}


def _les():
    hpbl = np.array([0.0, 350.5, 1200.0], np.float32)
    kpbl = np.array([0, 3, 11], np.int32)
    return SimpleNamespace(cp=np, boundary_layer=lambda: (hpbl, kpbl)), hpbl, kpbl


def test_history_carries_pblh_and_one_based_kpbl():
    les, hpbl, kpbl = _les()
    out_h, out_k = history_boundary_layer(les)
    np.testing.assert_array_equal(out_h, hpbl)
    np.testing.assert_array_equal(out_k, kpbl + 1)
    assert out_k.dtype == np.int32 and out_h.dtype == np.float32


def test_copy_writes_the_fields_that_exist_and_only_those():
    les, hpbl, kpbl = _les()
    written = {}
    write_history_boundary_layer(les, written.__setitem__, lambda name: True)
    assert set(written) == {"hpbl", "kpbl"}
    np.testing.assert_array_equal(written["hpbl"], hpbl)
    np.testing.assert_array_equal(written["kpbl"], kpbl + 1)
    written.clear()
    write_history_boundary_layer(les, written.__setitem__, lambda name: name == "hpbl")
    assert set(written) == {"hpbl"}
    written.clear()
    write_history_boundary_layer(les, written.__setitem__, lambda name: False)
    assert not written


def test_history_streams_carry_kpbl_only_under_the_sms_package():
    from woof.hex.streams_v842 import field_definition
    from woof.hex.streams_v842 import package_active

    gates = field_definition("kpbl")["gates"]
    assert all(package_active(gate, {"sms_3dtke_pbl"}) for gate in gates)
    assert not all(package_active(gate, {"sfclayer", "les"}) for gate in gates)
    assert field_definition("hpbl")["gates"] == ["bl_mynn_in;bl_ysu_in;sfclayer"]
