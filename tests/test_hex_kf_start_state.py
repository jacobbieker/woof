"""Opt-in Kain-Fritsch memory at a hex cold start (WOOF_HEX_KF_STATE)."""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import resolve_namelist
from woof.hex.mpasphys import kf_start_state
from woof.hex.mpasphys.framework_backend_v842 import FrameworkPhysics, registry_source
from woof.hex.mpasphys.framework_init_v842 import FrameworkInitialization
from woof.hex.mpasphys.pool_v842 import RegistryLayout

nc4 = pytest.importorskip("netCDF4")
NC, NL = 3, 4
LAT = np.array([0.1, 0.2, 0.3])
LON = np.array([0.5, 1.5, 6.0])
TEND = ("rthcuten", "rqvcuten", "rqccuten", "rqrcuten", "rqicuten", "rqscuten")


def _initialization(framework, layout, config):
    f = np.float32
    framework.put_field("mesh", "indexToCellID", np.arange(1, NC + 1, dtype=np.int32))
    framework.put_field("mesh", "latCell", np.asfortranarray(LAT.astype(f)))
    framework.put_field("mesh", "lonCell", np.asfortranarray(LON.astype(f)))
    for name in ("nca", "cubot", "cutop", "raincv", "cuprec"):
        framework.put_zero_field("diag_physics", name, (NC,), f)
    framework.put_zero_field("diag_physics", "w0avg", (NL, NC), f)
    for name in TEND:
        framework.put_zero_field("tend_physics", name, (NL, NC), f)
    return FrameworkInitialization(SimpleNamespace(native=framework, layout=layout, config=config))


def _make(scheme="cu_kain_fritsch", restart=False):
    text = (f'&physics\nconfig_physics_suite="convection_permitting"\nconfig_convection_scheme="{scheme}"\n/\n'
            f'&restart\nconfig_do_restart={".true." if restart else ".false."}\n/')
    config = resolve_namelist(text)
    layout = RegistryLayout(registry_source(), config, text,
                            dict(nCells=NC, nEdges=3, nVertices=2, maxEdges=6, maxEdges2=12, vertexDegree=3,
                                 nVertLevels=NL))
    return config, layout


def _file(path, *, tendencies=True, ids=None, lon=LON, nca=(300.0, -100.0, 0.0)):
    with nc4.Dataset(path, "w") as d:
        d.createDimension("Time", 1)
        d.createDimension("nCells", NC)
        d.createDimension("nVertLevels", NL)
        for name, vals in (("latCell", LAT), ("lonCell", lon)):
            d.createVariable(name, "f8", ("nCells",))[:] = vals
        if ids is not None:
            d.createVariable("indexToCellID", "i4", ("nCells",))[:] = ids
        d.createVariable("nca", "f4", ("Time", "nCells"))[0] = nca
        d.createVariable("cubot", "f4", ("Time", "nCells"))[0] = [5, 0, 0]
        d.createVariable("raincv", "f4", ("Time", "nCells"))[0] = [0.25, 0, 0]
        d.createVariable("w0avg", "f4", ("Time", "nCells", "nVertLevels"))[0] = (
            np.arange(NC * NL, dtype=np.float32).reshape(NC, NL))
        if tendencies:
            for i, name in enumerate(TEND):
                d.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))[0] = (
                    np.full((NC, NL), i + 1, np.float32))


def test_unset_is_the_cold_start(monkeypatch):
    monkeypatch.delenv(kf_start_state.ENV, raising=False)
    config, layout = _make()
    with FrameworkPhysics(layout=layout) as fw:
        init = _initialization(fw, layout, config)
        init.write("diag_physics", "nca", np.float32(-100), count=NC)
        assert kf_start_state.apply(init) is None
        assert np.all(fw.get_field("diag_physics", "nca")[:NC] == -100)
        assert not np.any(fw.get_field("tend_physics", "rthcuten"))


def test_state_is_carried_in_pool_layout(monkeypatch, tmp_path):
    _file(tmp_path / "kf.nc", ids=[3, 1, 2], lon=LON[[2, 0, 1]])
    # the file lists cells 3,1,2: row r holds global cell ids[r]; the mesh comparison needs matching rows
    with nc4.Dataset(tmp_path / "kf.nc", "r+") as d:
        d["latCell"][:] = LAT[[2, 0, 1]]
    monkeypatch.setenv(kf_start_state.ENV, str(tmp_path / "kf.nc"))
    config, layout = _make()
    with FrameworkPhysics(layout=layout) as fw:
        init = _initialization(fw, layout, config)
        receipt = kf_start_state.apply(init)
        # file row 0 is cell 3 (nca 300), row 1 is cell 1 (-100), row 2 is cell 2 (0)
        assert list(fw.get_field("diag_physics", "nca")[:NC]) == [-100, 0, 300]
        assert fw.get_field("diag_physics", "raincv")[2] == 0.25
        assert np.all(fw.get_field("tend_physics", "rthcuten")[:NL, 2] == 1)
        assert fw.get_field("diag_physics", "w0avg")[:NL, 2].tolist() == [0, 1, 2, 3]
        assert receipt["nca_positive_applied"] == 1 and receipt["nca_positive_reset_to_cold"] == 0


def test_positive_counter_without_held_rates_goes_cold(monkeypatch, tmp_path):
    _file(tmp_path / "kf.nc", tendencies=False)
    monkeypatch.setenv(kf_start_state.ENV, str(tmp_path / "kf.nc"))
    config, layout = _make()
    with FrameworkPhysics(layout=layout) as fw:
        init = _initialization(fw, layout, config)
        receipt = kf_start_state.apply(init)
        assert list(fw.get_field("diag_physics", "nca")[:NC]) == [-100, -100, 0]
        assert fw.get_field("diag_physics", "raincv")[0] == 0
        assert receipt["nca_positive_reset_to_cold"] == 1 and "rthcuten" in receipt["reset_reason"]


def test_other_mesh_non_finite_and_wrong_mode_are_refused(monkeypatch, tmp_path):
    monkeypatch.setenv(kf_start_state.ENV, str(tmp_path / "kf.nc"))
    config, layout = _make()
    _file(tmp_path / "kf.nc", lon=LON + 0.01)
    with FrameworkPhysics(layout=layout) as fw:
        with pytest.raises(ValueError, match="different mesh"):
            kf_start_state.apply(_initialization(fw, layout, config))
    _file(tmp_path / "kf.nc", nca=(np.nan, 0, 0))
    with FrameworkPhysics(layout=layout) as fw:
        with pytest.raises(ValueError, match="non-finite"):
            kf_start_state.apply(_initialization(fw, layout, config))
    _file(tmp_path / "kf.nc")
    config2, layout2 = _make(scheme="cu_ntiedtke")
    with FrameworkPhysics(layout=layout2) as fw:
        with pytest.raises(ValueError, match="only cu_kain_fritsch"):
            kf_start_state.apply(_initialization(fw, layout2, config2))
    config3, layout3 = _make(restart=True)
    with FrameworkPhysics(layout=layout3) as fw:
        with pytest.raises(ValueError, match="restart"):
            kf_start_state.apply(_initialization(fw, layout3, config3))
