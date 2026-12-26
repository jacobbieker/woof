"""rw-mpas CAM table decoder (rw_mpas_cam_tables_* ABI 1) for cam_rad_v842.

The decoder lives in tools/cam_tables (librw_cam_tables, the bundled WRF CAM
bridge). It returns the raw words MPAS-A v8.4.2 mpas_atmphys_camrad_init.F
reads, bit-identical to gfortran (cam_rad_oracle/capture.py). Opt-in: nothing
selects CAM radiation by default.

Tables: MPAS-Data c57dbc7 CAM_ABS_DATA.DBL, CAM_AEROPT_DATA.DBL, OZONE_*.TBL,
byte-identical to WRF v4.6.1 run/ tables (WRF public-domain notice,
woof/data/cam3/README.md); fetched by SHA-256, never redistributed.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path

ABI = 1
TABLES = ('CAM_ABS_DATA.DBL', 'CAM_AEROPT_DATA.DBL', 'OZONE_PLEV.TBL', 'OZONE_LAT.TBL', 'OZONE_DAT.TBL')
_SYMBOLS = ('rw_mpas_cam_tables_abi', 'rw_mpas_cam_tables_open', 'rw_mpas_cam_tables_count',
            'rw_mpas_cam_tables_view', 'rw_mpas_cam_tables_free')


def library() -> Path:
    """librw_cam_tables carrying the ABI; $WOOF_CAM_TABLES_LIB, else the build/bundle."""
    from woof.core.cam3_tables import resolve
    path = resolve()
    lib = ctypes.CDLL(str(path))
    missing = [s for s in _SYMBOLS if not hasattr(lib, s)]
    if missing:
        raise RuntimeError(f'{path} predates the rw-mpas CAM table ABI (no {missing[0]}); rebuild '
                           'tools/cam_tables with cargo build --release --locked')
    lib.rw_mpas_cam_tables_abi.restype = ctypes.c_uint32
    if lib.rw_mpas_cam_tables_abi() != ABI:
        raise RuntimeError(f'{path}: rw-mpas CAM table ABI differs from {ABI}')
    return path


def table_directory(*, mpas_source=None, offline=False) -> Path:
    """The five pinned tables in the hex physics-resources cache, fetched by SHA-256."""
    from .resources_build import MPAS_DATA_COMMIT, default_cache, fetch
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'data' / 'mpasphys-native' /
                           'mpas-source-v842.json').read_text())['tables']
    directory = default_cache() / 'mpas-data' / MPAS_DATA_COMMIT[:12]
    for name in TABLES:
        row = manifest[name]
        fetch(name, row['origin'], row['path'], row['sha256'], directory / name,
              mpas_source=mpas_source, offline=offline)
    return directory


def open_tables(directory=None, *, ozone_levels=59, months=12):
    """cam_rad_v842.RustTables over ``directory`` (default: table_directory()).

    returns: a context manager; .upload(device) gives initialize()'s tables.
    """
    from .cam_rad_v842 import RustTables
    return RustTables(library(), directory if directory is not None else table_directory(),
                      ozone_levels=ozone_levels, months=months)
