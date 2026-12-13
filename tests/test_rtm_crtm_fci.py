"""woof.rtm.crtm_coeffs: CRTM v3's netCDF coefficients in CRTM v2.4.1's binary layout (MTG FCI).

- **Layout:** small synthetic SpcCoeff and ODPS TauCoeff netCDF files convert
  to the Fortran sequential records CRTM v2.4.1's readers expect (record
  markers, the 20-character Sensor_Id, ``n_OPIndex`` one less than its
  netCDF dimension), and what cannot be converted faithfully is refused.
- **Against CRTM's own binaries:** with CRTM v3's package unpacked
  (``WOOF_CRTM_V3_FIX`` names its ``fix/`` directory) and the 2.4.1 install
  present, converting ``seviri_m11`` reproduces the 2.4.1 binaries byte for
  byte.
- **The install:** the pinned sha256 gates the conversion, the receipt
  vouches for the binaries, and a reinstall carries them over.
- **CRTM:** with ``crtm_build --add-fci`` done, CRTM v2.4.1 loads
  ``fci_mtg-i1`` and its water-vapour brightness temperatures and Jacobians
  sit within a few kelvin of SEVIRI's on the same columns.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from woof.rtm import crtm_coeffs as cc

netCDF4 = pytest.importorskip("netCDF4")


def _records(data: bytes) -> list[bytes]:
    out, at = [], 0
    while at < len(data):
        (n,) = struct.unpack("<i", data[at:at + 4])
        assert data[at + 4 + n:at + 8 + n] == data[at:at + 4], "record markers differ"
        out.append(data[at + 4:at + 4 + n])
        at += 8 + n
    return out


#: SpcCoeff's per-channel fields in v2.4.1's binary order (SpcCoeff_Binary_IO, Version 1-2).
SPC_FIELDS = (("Sensor_Channel", "i4"), ("Polarization", "i4"), ("Channel_Flag", "i4"),
              *((k, "f8") for k in ("Frequency", "Wavenumber", "Planck_C1", "Planck_C2", "Band_C1", "Band_C2",
                                    "Cosmic_Background_Radiance", "Solar_Irradiance")))


def _spc(path: Path, *, version=1, sensor="fci_mtg-i1", extra=()):
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.Release, ds.Version, ds.Sensor_Id = np.int32(8), np.int32(version), sensor
        ds.WMO_Satellite_Id, ds.WMO_Sensor_Id = np.int32(71), np.int32(210)
        ds.createDimension("n_Channels", 2)
        ds.createVariable("Sensor_Type", "i4")[...] = 2
        # every field distinct (field k holds 10k + 1, 10k + 2), so a swapped field shows
        for k, (name, kind) in enumerate((*SPC_FIELDS, *extra)):
            ds.createVariable(name, kind, ("n_Channels",))[:] = [10 * k + 1, 10 * k + 2]


def _tau(path: Path, *, algorithm=2):
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        ds.Release, ds.Version, ds.Algorithm = np.int32(2), np.int32(1), np.int32(algorithm)
        ds.Sensor_Id, ds.WMO_Satellite_Id, ds.WMO_Sensor_Id = "fci_mtg-i1", np.int32(71), np.int32(210)
        for name, size in (("n_Layers", 3), ("n_Components", 1), ("n_Absorbers", 1), ("n_Channels", 2),
                           ("n_Coeffs", 4), ("n_OPIndex", 2), ("n_Levels", 4)):
            ds.createDimension(name, size)
        ds.createVariable("Group_Index", "i4")[...] = 1
        ds.createVariable("Sensor_Type", "i4")[...] = 2
        ds.createVariable("Sensor_Channel", "i4", ("n_Channels",))[:] = [10, 11]
        ds.createVariable("Component_ID", "i4", ("n_Components",))[:] = [7]
        ds.createVariable("Absorber_ID", "i4", ("n_Absorbers",))[:] = [1]
        ds.createVariable("Ref_Level_Pressure", "f8", ("n_Levels",))[:] = [0.1, 1.0, 10.0, 100.0]
        for name in ("Ref_Pressure", "Ref_Temperature"):
            ds.createVariable(name, "f8", ("n_Layers",))[:] = [0.5, 5.0, 50.0]
        for name in ("Ref_Absorber", "Min_Absorber", "Max_Absorber"):
            ds.createVariable(name, "f8", ("n_Absorbers", "n_Layers"))[:] = [[1.0, 2.0, 3.0]]
        ds.createVariable("n_Predictors", "i4", ("n_Channels", "n_Components"))[:] = [[2], [2]]
        ds.createVariable("Pos_Index", "i4", ("n_Channels", "n_Components"))[:] = [[1], [3]]
        ds.createVariable("ODPS_Coefficients", "f4", ("n_Coeffs",))[:] = [0.25, -0.5, 1.0, 2.0]


@requires_netcdf_bridge
def test_spccoeff_records_are_the_v241_binary_layout(tmp_path):
    _spc(tmp_path / "x.SpcCoeff.nc")
    recs = _records(cc.convert(tmp_path / "x.SpcCoeff.nc"))
    assert len(recs) == 7
    assert struct.unpack("<i", recs[0]) == (cc.MAGIC,)
    assert struct.unpack("<2i", recs[1]) == (8, 1) and struct.unpack("<i", recs[2]) == (2,)
    assert recs[3][:20] == b"fci_mtg-i1          " and struct.unpack("<3i", recs[3][20:]) == (2, 71, 210)
    body, at = recs[4], 0
    assert len(body) == 3 * 2 * 4 + 8 * 2 * 8
    for k, (name, kind) in enumerate(SPC_FIELDS):
        size = 4 if kind == "i4" else 8
        assert np.frombuffer(body[at:at + 2 * size], f"<{kind}").tolist() == [10 * k + 1, 10 * k + 2], name
        at += 2 * size
    assert recs[5] == recs[6] == struct.pack("<i", 0)                  # no antenna or non-LTE correction


@requires_netcdf_bridge
def test_odps_taucoeff_records_and_the_op_index_count(tmp_path):
    _tau(tmp_path / "x.TauCoeff.nc")
    recs = _records(cc.convert(tmp_path / "x.TauCoeff.nc"))
    assert struct.unpack("<i", recs[2]) == (2,)
    # n_Layers, n_Components, n_Absorbers, n_Channels, n_Coeffs, n_OPIndex (dimension - 1), n_OCoeffs
    assert struct.unpack("<7i", recs[3]) == (3, 1, 1, 2, 4, 1, 0)
    assert recs[5][:20].rstrip() == b"fci_mtg-i1" and struct.unpack("<3i", recs[5][20:]) == (71, 210, 2)
    assert len(recs[9]) == 8 * (4 + 3 + 3 + 3 * 3)
    assert np.frombuffer(recs[11], "<f4").tolist() == [0.25, -0.5, 1.0, 2.0]
    assert len(recs) == 12, "no compact optical-path record when n_OCoeffs is 0"


@requires_netcdf_bridge
def test_what_the_v241_readers_cannot_take_is_refused(tmp_path):
    _spc(tmp_path / "v3.SpcCoeff.nc", version=3)
    with pytest.raises(cc.CoefficientError, match="Version 3"):
        cc.convert(tmp_path / "v3.SpcCoeff.nc")
    _spc(tmp_path / "long.SpcCoeff.nc", sensor="x" * 21)
    with pytest.raises(cc.CoefficientError, match="longer than 20"):
        cc.convert(tmp_path / "long.SpcCoeff.nc")
    _spc(tmp_path / "ac.SpcCoeff.nc", extra=(("AC_A_earth", "f8"),))
    with pytest.raises(cc.CoefficientError, match="antenna"):
        cc.convert(tmp_path / "ac.SpcCoeff.nc")
    _tau(tmp_path / "ods.TauCoeff.nc", algorithm=1)
    with pytest.raises(cc.CoefficientError, match="not ODPS"):
        cc.convert(tmp_path / "ods.TauCoeff.nc")
    with pytest.raises(cc.CoefficientError, match="expected"):
        cc.convert(tmp_path / "x.nc")


@requires_netcdf_bridge
def test_the_pinned_sha256_gates_the_install_and_a_reinstall_keeps_it(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    _spc(src / "fci_mtg-i1.SpcCoeff.nc")
    _tau(src / "fci_mtg-i1.TauCoeff.nc")
    sources = {m: src / Path(m).name for m in cc.FCI_MEMBERS}
    with pytest.raises(cc.CoefficientError, match="not the pinned"):
        cc.write_fci(sources, tmp_path / "coeffs")
    assert not cc.fci_installed(tmp_path / "coeffs")
    # the first member matching and the second not: nothing in coeffs/ changes, no temporary is left
    first, second = cc.FCI_MEMBERS
    half = {first: (cc.FCI_MEMBERS[first][0], hashlib.sha256(Path(sources[first]).read_bytes()).hexdigest()),
            second: cc.FCI_MEMBERS[second]}
    monkeypatch.setattr(cc, "FCI_MEMBERS", half)
    with pytest.raises(cc.CoefficientError, match="not the pinned"):
        cc.write_fci(sources, tmp_path / "coeffs")
    assert sorted(p.name for p in (tmp_path / "coeffs").iterdir()) == []
    pinned = {m: (name, hashlib.sha256(Path(sources[m]).read_bytes()).hexdigest())
              for m, (name, _) in cc.FCI_MEMBERS.items()}
    monkeypatch.setattr(cc, "FCI_MEMBERS", pinned)
    receipt = cc.write_fci(sources, tmp_path / "coeffs")
    assert cc.fci_installed(tmp_path / "coeffs")
    assert json.loads((tmp_path / "coeffs" / cc.FCI_RECEIPT).read_text()) == receipt
    assert cc.carry_fci(tmp_path / "coeffs", tmp_path / "new")
    assert cc.fci_installed(tmp_path / "new")
    (tmp_path / "new" / "fci_mtg-i1.TauCoeff.bin").write_bytes(b"changed")
    assert not cc.fci_installed(tmp_path / "new")
    assert not cc.carry_fci(tmp_path / "new", tmp_path / "newer")


def _installed_241() -> Path:
    from woof.rtm.crtm import default_root

    return Path(os.environ.get("WOOF_CRTM_COEFFS") or default_root() / "coeffs")


@requires_netcdf_bridge
@pytest.mark.skipif(not os.environ.get("WOOF_CRTM_V3_FIX"),
                    reason="set WOOF_CRTM_V3_FIX to the fix/ directory of CRTM v3's fix_REL-3.2.0.0 package")
def test_converting_v3_seviri_reproduces_the_v241_binaries_byte_for_byte():
    fix = Path(os.environ["WOOF_CRTM_V3_FIX"])
    installed = _installed_241()
    for kind, sub in (("SpcCoeff", "SpcCoeff/netCDF"), ("TauCoeff", "TauCoeff/ODPS/netCDF")):
        reference = installed / f"seviri_m11.{kind}.bin"
        if not reference.is_file():
            pytest.skip(f"no CRTM v2.4.1 install with {reference.name}")
        assert cc.convert(fix / sub / f"seviri_m11.{kind}.nc") == reference.read_bytes()
    for member, (_, pinned) in cc.FCI_MEMBERS.items():
        local = fix / member.split("/fix/", 1)[1]
        assert hashlib.sha256(local.read_bytes()).hexdigest() == pinned


def _fci_ready() -> bool:
    from woof.rtm.crtm import is_available

    return is_available(["fci_mtg-i1", "seviri_m11"])


@pytest.mark.skipif(not _fci_ready(), reason="no FCI coefficients: python -m woof.rtm.crtm_build --add-fci")
def test_crtm_runs_fci_water_vapour_beside_seviri():
    from test_rtm_crtm import _geometry, _wrf_state
    from woof.rtm.crtm import ClearSkyOperator
    from woof.rtm.profiles import profiles_from_wrf_state

    prof = profiles_from_wrf_state(_wrf_state()[0])
    when = datetime(2025, 3, 1, 12, tzinfo=timezone.utc)
    with ClearSkyOperator(["fci_mtg-i1", "seviri_m11"]) as crtm:
        assert crtm.channels("fci_mtg-i1").tolist() == list(range(9, 17))
        fci = crtm.simulate("fci_mtg-i1", prof, _geometry(3), when, channels=[10, 11, 14], jacobian=True)
        sev = crtm.simulate("seviri_m11", prof, _geometry(3), when, channels=[5, 6, 9])
    bt = fci.brightness_temperature
    assert np.all((bt > 200.0) & (bt < 310.0))
    assert np.all(bt[:, 0] < bt[:, 1]) and np.all(bt[:, 1] < bt[:, 2])   # 6.3 < 7.3 < 10.5 um
    # SRFs differ (6.3 vs 6.2 um, 10.5 vs 10.8 um), the physics does not
    assert np.abs(bt - sev.brightness_temperature).max() < 3.0
    assert np.all(fci.k_water_vapour[:, :2].sum(axis=2) < 0)


def test_add_fci_refuses_without_a_complete_install(tmp_path, monkeypatch, capsys):
    from woof.rtm import crtm_build

    monkeypatch.setenv("WOOF_CRTM_HOME", str(tmp_path))
    (tmp_path / "coeffs").mkdir()
    monkeypatch.setattr(cc, "fetch_fci", lambda *a, **k: pytest.fail("fetched without an install"))
    with pytest.raises(SystemExit):
        crtm_build.main(["--add-fci"])
    assert "has none" in capsys.readouterr().err
