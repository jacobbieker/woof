"""HRRR's own soil classes, fetched from NOAA on request.

A start over the United States takes RUC's soil water from HRRR's analysis (:mod:`woof.ingest.land_state`), and that
water belongs to HRRR's soil map.  The map in NOAA's file ``hrrr_geo_em.d01.nc`` is Beijing Normal University's, whose
source states no licence, so no version of this package carries it.  ``woof fetch-tables --hrrr-soil`` reads the one
field out of the 1.1 GB file: the field is a single uncompressed block of a classic netCDF file, so one byte range of
7.6 MB is enough.  The block is held to its SHA-256 whichever server sent it, and is kept outside the package.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import urllib.request

import numpy as np

COMMAND = "woof fetch-tables --hrrr-soil"
FILENAME = "ruc-soil-class-hrrr-conus-v4.bin"
SHAPE = (1059, 1799)
#: ``SCT_DOM`` in the file: where its big-endian float32 block begins, its size and its SHA-256.
OFFSET, BYTES = 518320428, 7620564
SHA256 = "91cfb59731a791bb921912a94f9c3fb1da6f78ffa22bd17f00d530568c464dd5"
#: The whole numbers of that block, one byte each: what is kept.
KEPT_SHA256 = "c3cb1fcd7ab468abbf7fb268afb5d37fb33dfb704f18e55025fc150d64b41415"
SOURCE_ID = "hrrr-conus-v4"
SOURCE_FILENAME = "hrrr_geo_em.d01.nc"


def path() -> Path:
    named = os.environ.get("WOOF_TABLE_ROOT", "").strip()
    return (Path(named) if named else Path.home() / ".woof" / "tables" / "packaged") / "soil" / FILENAME


def load() -> np.ndarray | None:
    """The classes at HRRR's cells, or None when they were not fetched.  Other bytes are refused."""
    file = path()
    if not file.is_file():
        return None
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != KEPT_SHA256:
        raise ValueError(f"{file} does not hold HRRR's soil classes (SHA-256 differs); delete it and run `{COMMAND}`")
    return np.frombuffer(raw, np.uint8).reshape(SHAPE)


def urls() -> tuple[str, ...]:
    """NOAA's address of the file and the release copy, from the static-source row."""
    import tomllib
    rows = tomllib.loads((Path(__file__).parents[1] / "data" / "static_sources" / "static-sources.v1.toml"
                          ).read_text(encoding="utf-8"))["source"]
    row, = [row for row in rows if row["id"] == SOURCE_ID]
    return (row["url"], *row.get("mirrors", ()))


def _block(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={OFFSET}-{OFFSET + BYTES - 1}"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        if reply.status != 206:  # a server that ignores the range would send the whole 1.1 GB
            raise OSError(f"{url} does not serve parts of a file (status {reply.status})")
        return reply.read(BYTES + 1)


def fetch(source_dir: str | Path | None = None) -> Path:
    """Read the field from NOAA, else from the release copy, or from ``hrrr_geo_em.d01.nc`` in ``source_dir``."""
    from woof.table_assets import TableAssetError, hold_tables, install_table
    try:
        if load() is not None:
            return path()
    except ValueError:
        pass  # damaged: fetched again
    if source_dir is not None:
        with (Path(source_dir) / SOURCE_FILENAME).open("rb") as stream:
            stream.seek(OFFSET)
            tries = [(str(Path(source_dir) / SOURCE_FILENAME), lambda raw=stream.read(BYTES): raw)]
    else:
        tries = [(url, lambda url=url: _block(url)) for url in urls()]
    errors = []
    for name, read in tries:
        try:
            raw = read()
        except OSError as error:
            errors.append(f"{name}: {error}")
            continue
        if hashlib.sha256(raw).hexdigest() != SHA256:
            errors.append(f"{name}: not the pinned field (SHA-256 differs)")
            continue
        kept = np.frombuffer(raw, ">f4").astype(np.uint8).tobytes()
        file = path()
        file.parent.mkdir(parents=True, exist_ok=True)
        with hold_tables(file.parent):
            temporary = file.with_name(f".{file.name}.{os.getpid()}")
            temporary.write_bytes(kept)
            install_table(temporary, file)
        load()
        return file
    raise TableAssetError("HRRR's soil classes were not fetched: " + "; ".join(errors))


def stage(source_dir: str | Path | None = None) -> int:
    """The ``--hrrr-soil`` leg: 0, or 2 on refusal."""
    from woof.table_assets import TableAssetError
    try:
        print(f"woof fetch-tables --hrrr-soil: HRRR's soil classes are in {fetch(source_dir)} (SHA-256 checked)")
        return 0
    except (OSError, TableAssetError) as error:
        print(f"woof fetch-tables --hrrr-soil: REFUSED: {error}. Offline: `{COMMAND} --from DIR` with NOAA's "
              f"{SOURCE_FILENAME} in DIR", file=sys.stderr)
        return 2
