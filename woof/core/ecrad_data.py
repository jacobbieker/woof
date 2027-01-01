"""ecRad's data files, fetched once on first use of the opt-in ecRad option and pinned by size and sha256.

The files are ecRad 1.8.0's own (github.com/ecmwf-ifs/ecrad at commit 16cdc967, ``data/``): Apache-2.0,
(C) ECMWF (licenses/LICENSE-ecRad-Apache-2.0.txt), and, for ``RADRRTM``/``RADSRTM``, AER's RRTMG tables
under 3-clause BSD (licenses/LICENSE-AER-RRTMG-BSD-3-Clause-ecRad.txt).  WOOF does not ship them: the
first ecRad run fetches the ones it needs into ``$WOOF_ECRAD_DATA`` (default ``~/.woof/ecrad/1.8.0``),
and a file already there is used only if it is the pinned one.  ``$WOOF_ECRAD_DATA`` may also name a
directory holding copies of ecRad's ``data/`` files, for machines without internet access.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

COMMIT = "16cdc96755b0c303b7fe8b76b647ee772314e4b6"
URL = f"https://raw.githubusercontent.com/ecmwf-ifs/ecrad/{COMMIT}/data/{{name}}"
ENV = "WOOF_ECRAD_DATA"
#: name -> (bytes, sha256)
FILES = {
    "mcica_gamma.nc": (333472, "73aa3d30b17b329d85a6a8585d23c1eef53a468b70f82e9714c8d0dfeaa8ffb4"),
    "RADRRTM": (1454208, "3db08be42d38461303ffb85df8d68fb1a1e37475bb25cbea3b87632faea50fc9"),
    "RADSRTM": (1332584, "068ab620ee7a42d0a4dc26240a595b96fe40e027b5c612983f58d01dbb8577e7"),
    "socrates_droplet_scattering_rrtm.nc": (3900, "c42557dd3188b25254fdbe2da5e05cacdb214bfd0338442a47b0ac5e8a0005df"),
    "fu_ice_scattering_rrtm.nc": (3304, "2bdcb1da96015f41c13d50c4fec0740a35eda2fae5b52520043302e4629eb850"),
}


def data_dir() -> Path:
    root = os.environ.get(ENV)
    return Path(root) if root else Path.home() / ".woof" / "ecrad" / "1.8.0"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(p: Path, name: str):
    size, sha = FILES[name]
    if p.stat().st_size != size or _sha256(p) != sha:
        raise ValueError(f"{p} is not ecRad 1.8.0's {name} (size {size}, sha256 {sha}); refusing a different "
                         "file under its name")


def is_cached(name: str) -> bool:
    return (data_dir() / name).is_file()


def path(name: str, *, download=None) -> Path:
    """The pinned file, fetched into :func:`data_dir` if it is not there yet."""
    if name not in FILES:
        raise KeyError(f"{name} is not one of the ecRad data files WOOF uses: {sorted(FILES)}")
    d = data_dir()
    p = d / name
    if not p.is_file():
        d.mkdir(parents=True, exist_ok=True)
        if download is None:
            from woof.fetch_routes import _download_object
            download = lambda url, dest, size: _download_object(url, dest, magic="")
        url = URL.format(name=name)
        with tempfile.TemporaryDirectory(dir=d) as scratch:
            staged = Path(scratch) / name
            try:
                download(url, staged, FILES[name][0])
            except Exception as error:
                raise ValueError(f"ecRad: cannot fetch {name} from {url} ({error}); place ecRad 1.8.0's "
                                 f"data/{name} at {p} (or point ${ENV} at a directory holding it)") from error
            _check(staged, name)
            staged.replace(p)
    _check(p, name)
    return p


@lru_cache(maxsize=None)
def pdf_sampler(name: str = "mcica_gamma.nc") -> dict:
    """``radiation_pdf_sampler``'s table: ``val`` (nfsd, ncdf) binary64, ``fsd1`` and ``inv_fsd_interval``."""
    import netCDF4
    with netCDF4.Dataset(path(name)) as f:
        fsd = np.asarray(f.variables["fsd"][:], dtype=np.float64)
        val = np.ascontiguousarray(np.asarray(f.variables["x"][:], dtype=np.float64))
    if val.shape != (fsd.size, val.shape[1]):
        raise ValueError(f"{name}: x is {val.shape}, expected (fsd, cdf)")
    return {"val": val, "ncdf": int(val.shape[1]), "nfsd": int(val.shape[0]), "fsd1": float(fsd[0]),
            "inv_fsd_interval": 1.0 / (fsd[1] - fsd[0])}
