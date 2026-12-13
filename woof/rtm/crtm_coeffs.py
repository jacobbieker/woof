"""CRTM coefficients that exist only as netCDF, converted to the binaries woof's CRTM loads.

woof builds CRTM v2.4.1 (CC0) and loads each sensor's ``SpcCoeff`` and ODPS
``TauCoeff`` as little-endian Fortran sequential binaries (``woof_crtm_shim``
calls ``CRTM_Init`` with the binary readers).  The 2.4.1 coefficient package
has no MTG-I1 FCI.  CRTM v3's coefficient package ``fix_REL-3.2.0.0`` carries
``fci_mtg-i1`` for the eight infrared channels (9-16: 3.8, 6.3, 7.3, 8.7, 9.7,
10.5, 12.3 and 13.3 um), but as netCDF only.  This module writes those netCDF
files in the binary layout of CRTM v2.4.1's ``SpcCoeff_Binary_IO`` and
``ODPS_Binary_IO`` (SpcCoeff Version 1-2 without polarisation angle or
antenna correction; ODPS with its compact optical-path component when
present).  Converting v2.4.1's own ``seviri_m11`` netCDF files from the same
v3 package reproduces the 2.4.1 binaries byte for byte; the tests check that
when both are on disk.

``--add-fci`` (``python -m woof.rtm.crtm_build --add-fci``) is the opt-in
install: one streaming read of the v3 package (about 3.4 GB), keeping only
the two FCI files, each checked against the sha256 pinned here, then
converted into the install's ``coeffs/`` with a receipt.  Like the 2.4.1
package, the v3 package carries no licence file of its own, so woof never
redistributes it or anything converted from it: the user's install
downloads it.

What is known about the coefficients themselves (docs/satellite-imagers.md
"FCI water vapour radiances"): the files record ``Sensor_Id`` renamed from
``fci_mtg1`` on 2026-02-19 and "Inherited from the REL-3.1.4 coefficient
tree; upstream provenance unrecorded"; JCSDA's open issue CRTMv3#398 (for
the visible channels) documents the recipe used for FCI (crtm-coeffgen with
LBLRTM 12.17 and the EUMETSAT FCI SRF v02 of 2021-09-13).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

MAGIC = 123456789
SENSOR_ID_LENGTH = 20

#: CRTM v3's coefficient package (same SSEC directory as the 2.4.1 package).
FCI_PACKAGE_URL = "https://bin.ssec.wisc.edu/pub/s4/CRTM/fix_REL-3.2.0.0.tgz"
FCI_SENSOR = "fci_mtg-i1"
#: Archive member -> (binary file name, sha256 of the netCDF member).
FCI_MEMBERS = {
    "fix_REL-3.2.0.0/fix/SpcCoeff/netCDF/fci_mtg-i1.SpcCoeff.nc":
        ("fci_mtg-i1.SpcCoeff.bin", "840af46513b338d9b1e6cf4c7104dc2036aaab1380288abbf4ffa86573150847"),
    "fix_REL-3.2.0.0/fix/TauCoeff/ODPS/netCDF/fci_mtg-i1.TauCoeff.nc":
        ("fci_mtg-i1.TauCoeff.bin", "96be9efa3ab9ec93455a03b76cfa5ac45c3ba5c14528f9dfb02faae19c58f53a"),
}
FCI_RECEIPT = "fci-coefficients.json"
FCI_RECEIPT_SCHEMA = "woof.rtm.crtm-fci-coefficients/v1"


class CoefficientError(RuntimeError):
    """A coefficient file this converter cannot write faithfully, or a package that does not match."""


def _record(*parts: bytes) -> bytes:
    payload = b"".join(parts)
    length = struct.pack("<i", len(payload))
    return length + payload + length


def _i4(*values) -> bytes:
    return np.asarray(values, dtype="<i4").tobytes()


def _sensor_id(text) -> bytes:
    text = str(text)
    if len(text) > SENSOR_ID_LENGTH:
        raise CoefficientError(f"Sensor_Id {text!r} is longer than {SENSOR_ID_LENGTH} characters")
    return text.ljust(SENSOR_ID_LENGTH).encode("ascii")


def _values(ds, name: str, dtype: str) -> bytes:
    return np.ascontiguousarray(ds.variables[name][...], dtype=dtype).tobytes()


def _scalar(ds, name: str) -> int:
    return int(np.asarray(ds.variables[name][...]).reshape(-1)[0])


def _open(path):
    from woof import netcdf_bridge  # noqa: PLC0415 - the Rust netCDF reader, needed only here

    ds = netcdf_bridge.open_dataset(path)
    ds.set_auto_maskandscale(False)
    return ds


def spccoeff_binary(path) -> bytes:
    """A CRTM ``SpcCoeff`` netCDF file in v2.4.1's little-endian binary layout."""

    ds = _open(path)
    release, version = int(ds.Release), int(ds.Version)
    if version > 2:
        raise CoefficientError(f"{path}: SpcCoeff Version {version} carries a polarisation angle that "
                               "CRTM v2.4.1's binary reader does not read; only Versions 1-2 convert")
    names = set(ds.variables)
    for absent in ("AC_", "NC_"):
        if any(n.startswith(absent) for n in names):
            raise CoefficientError(f"{path}: antenna or non-LTE corrections are not converted")
    n_channels = len(ds.dimensions["n_Channels"])
    out = _record(_i4(MAGIC)) + _record(_i4(release, version)) + _record(_i4(n_channels))
    out += _record(_sensor_id(ds.Sensor_Id),
                   _i4(_scalar(ds, "Sensor_Type"), int(ds.WMO_Satellite_Id), int(ds.WMO_Sensor_Id)))
    out += _record(_values(ds, "Sensor_Channel", "<i4"), _values(ds, "Polarization", "<i4"),
                   _values(ds, "Channel_Flag", "<i4"),
                   *(_values(ds, k, "<f8") for k in ("Frequency", "Wavenumber", "Planck_C1", "Planck_C2",
                                                     "Band_C1", "Band_C2", "Cosmic_Background_Radiance",
                                                     "Solar_Irradiance")))
    # antenna-correction and non-LTE presence flags: neither present
    return out + _record(_i4(0)) + _record(_i4(0))


def taucoeff_binary(path) -> bytes:
    """A CRTM ODPS ``TauCoeff`` netCDF file in v2.4.1's little-endian binary layout."""

    ds = _open(path)
    if int(ds.Algorithm) != 2:
        raise CoefficientError(f"{path}: TauCoeff Algorithm {int(ds.Algorithm)} is not ODPS (2)")
    dims = {k: len(v) for k, v in ds.dimensions.items()}
    dims.setdefault("n_OCoeffs", 0)   # a file without the compact optical-path component
    # netCDF holds OP_Index(0:n_OPIndex), so its dimension is one longer than the binary's count
    out = _record(_i4(MAGIC)) + _record(_i4(int(ds.Release), int(ds.Version))) + _record(_i4(2))
    out += _record(_i4(dims["n_Layers"], dims["n_Components"], dims["n_Absorbers"], dims["n_Channels"],
                       dims["n_Coeffs"], dims["n_OPIndex"] - 1, dims["n_OCoeffs"]))
    out += _record(_i4(_scalar(ds, "Group_Index")))
    out += _record(_sensor_id(ds.Sensor_Id),
                   _i4(int(ds.WMO_Satellite_Id), int(ds.WMO_Sensor_Id), _scalar(ds, "Sensor_Type")))
    for name in ("Sensor_Channel", "Component_ID", "Absorber_ID"):
        out += _record(_values(ds, name, "<i4"))
    out += _record(*(_values(ds, k, "<f8") for k in ("Ref_Level_Pressure", "Ref_Pressure", "Ref_Temperature",
                                                       "Ref_Absorber", "Min_Absorber", "Max_Absorber")))
    out += _record(_values(ds, "n_Predictors", "<i4"), _values(ds, "Pos_Index", "<i4"))
    if dims["n_Coeffs"] > 0:
        out += _record(_values(ds, "ODPS_Coefficients", "<f4"))
    if dims["n_OCoeffs"] > 0:
        out += _record(*(_values(ds, k, "<i4") for k in ("OSignificance", "Order", "OP_Index", "OPos_Index")),
                       *(_values(ds, k, "<f8") for k in ("OC", "Alpha", "Alpha_C1", "Alpha_C2")),
                       _values(ds, "OComponent_Index", "<i4"))
    return out


def convert(path) -> bytes:
    """Either kind, chosen by the file name (``*.SpcCoeff.nc`` or ``*.TauCoeff.nc``)."""

    name = Path(path).name
    if name.endswith(".SpcCoeff.nc"):
        return spccoeff_binary(path)
    if name.endswith(".TauCoeff.nc"):
        return taucoeff_binary(path)
    raise CoefficientError(f"{path}: expected a *.SpcCoeff.nc or *.TauCoeff.nc file")


def fci_installed(coeffs: Path) -> bool:
    """True when ``coeffs`` holds both FCI binaries and the receipt vouches for them."""

    return fci_receipt_matches(coeffs) is not None


def fci_receipt_matches(coeffs: Path) -> dict | None:
    """The FCI receipt when both binaries match its sha256; None otherwise."""

    coeffs = Path(coeffs)
    try:
        receipt = json.loads((coeffs / FCI_RECEIPT).read_text())
    except (OSError, ValueError):
        return None
    sums = receipt.get("binary_sha256") or {}
    wanted = {name for name, _ in FCI_MEMBERS.values()}
    if receipt.get("schema") != FCI_RECEIPT_SCHEMA or set(sums) != wanted:
        return None
    for name, digest in sums.items():
        path = coeffs / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return None
    return receipt


def write_fci(sources: dict[str, Path], coeffs: Path, *, url: str = FCI_PACKAGE_URL) -> dict:
    """Check each FCI netCDF against its pinned sha256, convert it into ``coeffs``, write the receipt.

    ``sources`` maps the archive member names of :data:`FCI_MEMBERS` to files on disk.
    """

    coeffs = Path(coeffs)
    coeffs.mkdir(parents=True, exist_ok=True)
    netcdf, binary, staged = {}, {}, {}
    try:
        # every member is checked and converted before anything in coeffs/ changes
        for member, (name, pinned) in FCI_MEMBERS.items():
            path = Path(sources[member])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != pinned:
                raise CoefficientError(f"{member}: sha256 {digest} is not the pinned {pinned}; "
                                       "the package changed, so the conversion is not trusted")
            data = convert(path)
            staged[name] = coeffs / f".{name}.tmp"
            staged[name].write_bytes(data)
            netcdf[member] = digest
            binary[name] = hashlib.sha256(data).hexdigest()
        receipt = {"schema": FCI_RECEIPT_SCHEMA, "sensor": FCI_SENSOR, "package_url": url,
                   "netcdf_sha256": netcdf, "binary_sha256": binary,
                   "converter": "woof.rtm.crtm_coeffs (CRTM v2.4.1 SpcCoeff/ODPS binary layout)"}
        staged[FCI_RECEIPT] = coeffs / f".{FCI_RECEIPT}.tmp"
        staged[FCI_RECEIPT].write_text(json.dumps(receipt, indent=2) + "\n")
        # the receipt goes first and returns last, so a pair it does not vouch for is never "installed"
        (coeffs / FCI_RECEIPT).unlink(missing_ok=True)
        for name, tmp in staged.items():
            if name != FCI_RECEIPT:
                tmp.replace(coeffs / name)
        staged.pop(FCI_RECEIPT).replace(coeffs / FCI_RECEIPT)
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)
    return receipt


def fetch_fci(coeffs: Path, *, url: str = FCI_PACKAGE_URL) -> dict:
    """Stream CRTM v3's package once, keep the two FCI netCDF files, convert them into ``coeffs``."""

    import tarfile  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    coeffs = Path(coeffs)
    coeffs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=coeffs) as scratch:
        found = {}
        request = urllib.request.Request(url, headers={"User-Agent": "woof-crtm-install"})
        with urllib.request.urlopen(request, timeout=120) as response, \
                tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if member.name not in FCI_MEMBERS or not member.isfile():
                    continue
                path = Path(scratch) / Path(member.name).name
                path.write_bytes(archive.extractfile(member).read())
                found[member.name] = path
                if len(found) == len(FCI_MEMBERS):
                    break
        missing = sorted(set(FCI_MEMBERS) - set(found))
        if missing:
            raise CoefficientError(f"{url} lacks {missing}")
        return write_fci(found, coeffs, url=url)


def carry_fci(old: Path, new: Path) -> bool:
    """Copy a vouched-for FCI install from ``old`` to ``new`` (a reinstall keeps it); True if copied."""

    import shutil  # noqa: PLC0415

    receipt = fci_receipt_matches(old)
    if receipt is None:
        return False
    Path(new).mkdir(parents=True, exist_ok=True)
    for name in (*receipt["binary_sha256"], FCI_RECEIPT):
        shutil.copy2(Path(old) / name, Path(new) / name)
    return True


__all__ = ["FCI_MEMBERS", "FCI_PACKAGE_URL", "FCI_RECEIPT", "FCI_SENSOR", "CoefficientError", "carry_fci",
           "convert", "fci_installed", "fci_receipt_matches", "fetch_fci", "spccoeff_binary",
           "taucoeff_binary", "write_fci"]
