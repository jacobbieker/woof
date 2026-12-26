# SPDX-License-Identifier: Apache-2.0
"""Kain-Fritsch memory carried into a hex cold start from a file (opt-in; default off).

A cold hex start sets every column's Kain-Fritsch convective time-scale counter ``nca`` to -100 s
(``init_convection``), so every column is eligible on the first call and no held rate exists.  A restart
(``config_do_restart``) reads ``nca`` and its companions from the restart stream instead.  This module is the
third road: ``WOOF_HEX_KF_STATE=<file>`` names an MPAS-layout NetCDF file (a restart, a history or diagnostics
file of an earlier run on the SAME mesh) and a start that is not a restart takes the Kain-Fritsch state from it:

* ``nca``: the counter, in seconds, per column;
* the companions that make a positive counter meaningful, because a column with ``nca >= 0.5*dt`` skips the
  scheme and applies the rates it held: ``rthcuten``, ``rqvcuten``, ``rqccuten``, ``rqrcuten``, ``rqicuten``,
  ``rqscuten`` (the held tendencies, ``tend_physics``), ``raincv`` and ``cuprec`` (the held rain rates),
  ``cubot`` and ``cutop`` (cloud base and top) and ``w0avg`` (the vertical-velocity trigger memory), the
  ``diag_physics`` fields of the same names.

Rules, each with its reason:

* the file's cells are placed on this run's cells by ``indexToCellID`` (or by position when the file has no
  ids), and ``latCell``/``lonCell`` are compared when the file carries them: a different mesh is refused, not
  interpolated, because the counter is a per-column clock and the companions are per-level words;
* a column with ``nca > 0`` whose held tendencies the file does not carry is reset to the cold -100 and counted
  in the receipt: a positive counter with zero held rates would suppress convection for up to that many seconds
  without applying any of it;
* non-finite words are refused;
* it needs ``config_convection_scheme = cu_kain_fritsch`` and a non-restart start, and refuses otherwise rather
  than ignoring the file (a restart already carries the state; another scheme has no ``nca``).

Unset, nothing here reads anything and the initialisation is the shipped one word for word.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ENV = "WOOF_HEX_KF_STATE"
COLD_NCA = np.float32(-100)

#: ``tend_physics`` held tendencies, (nVertLevels, nCells) in the pool.
TENDENCIES = ("rthcuten", "rqvcuten", "rqccuten", "rqrcuten", "rqicuten", "rqscuten")
#: ``diag_physics`` per-column words.
SURFACE = ("cubot", "cutop", "raincv", "cuprec")
#: ``diag_physics`` per-level word.
LEVELS = ("w0avg",)

#: the pool carries the mesh centres as float32 words, which round a longitude near 2 pi by 4e-7 rad; the cells of two
#: different meshes are 1e-4 rad or more apart.
LAT_LON_TOLERANCE = 1e-5  # radians


def requested() -> str | None:
    """The file named by ``$WOOF_HEX_KF_STATE``, or None (the default)."""
    value = os.environ.get(ENV, "").strip()
    return value or None


def _rows(dataset, ids: np.ndarray, count: int, name: str) -> np.ndarray:
    """File row of each of this run's cells (``ids`` are zero-based global cell ids)."""
    if "indexToCellID" in dataset.variables:
        file_ids = np.asarray(dataset.variables["indexToCellID"][:], dtype=np.int64) - 1
        order = np.argsort(file_ids, kind="stable")
        pos = np.searchsorted(file_ids[order], ids)
        pos = np.minimum(pos, file_ids.size - 1)
        rows = order[pos]
        if not np.array_equal(file_ids[rows], ids):
            raise ValueError(f"{ENV}: {name} does not carry every cell of this run (indexToCellID differs)")
        return rows
    if ids.size and (ids.min() < 0 or ids.max() >= count):
        raise ValueError(f"{ENV}: {name} has {count} cells and no indexToCellID; this run reaches cell "
                         f"{int(ids.max()) + 1}")
    return ids


def _first_time(variable) -> np.ndarray:
    values = np.asarray(variable[:])
    if variable.dimensions and variable.dimensions[0] == "Time":
        values = values[0]
    return values


def load(path: str, *, ids: np.ndarray, lat: np.ndarray, lon: np.ndarray, levels: int,
         tendency_names: tuple[str, ...], level_names: tuple[str, ...] = LEVELS,
         surface_names: tuple[str, ...] = SURFACE) -> tuple[dict[str, np.ndarray], dict]:
    """``(words, receipt)``: this run's cells' state, per pool name, float32 in the pool's (level, cell) layout.

    ``ids`` are the run's zero-based global cell ids; ``lat``/``lon`` its cell centres (radians);
    ``tendency_names`` the held tendencies this run's layout declares (the ones a positive ``nca`` needs).
    """
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    f = np.float32
    ids = np.asarray(ids, dtype=np.int64)
    n = int(ids.size)
    words: dict[str, np.ndarray] = {}
    with NETCDF, Dataset(path) as d:
        d.set_auto_maskandscale(False)
        if "nca" not in d.variables:
            raise ValueError(f"{ENV}: {path} has no nca variable")
        count = int(d.dimensions["nCells"].size) if "nCells" in d.dimensions else None
        nca_file = _first_time(d.variables["nca"]).astype(np.float64)
        if nca_file.ndim != 1:
            raise ValueError(f"{ENV}: nca is {nca_file.shape}; it needs (nCells,)")
        count = int(nca_file.size) if count is None else count
        rows = _rows(d, ids, count, path)
        if "latCell" in d.variables and "lonCell" in d.variables and n:
            flat = np.asarray(d.variables["latCell"][:], np.float64)[rows]
            flon = np.asarray(d.variables["lonCell"][:], np.float64)[rows]
            dlon = np.abs((flon - np.asarray(lon, np.float64)[:n] + np.pi) % (2 * np.pi) - np.pi)
            if (np.max(np.abs(flat - np.asarray(lat, np.float64)[:n])) > LAT_LON_TOLERANCE
                    or np.max(dlon) > LAT_LON_TOLERANCE):
                raise ValueError(f"{ENV}: {path} is on a different mesh (latCell/lonCell differ from this run's "
                                 f"cells by more than {LAT_LON_TOLERANCE} rad); the state is not interpolated")
        nca = nca_file[rows]
        if not np.all(np.isfinite(nca)) or np.any(np.abs(nca) > 1e30):
            raise ValueError(f"{ENV}: nca has non-finite or fill-value words")

        def take(name, per_level):
            v = d.variables[name]
            a = _first_time(v).astype(np.float64)
            if per_level:
                if a.ndim != 2 or a.shape[1] != levels:
                    raise ValueError(f"{ENV}: {name} is {a.shape}; it needs (nCells, {levels}) on this mesh")
                a = a[rows].T
            else:
                if a.ndim != 1:
                    raise ValueError(f"{ENV}: {name} is {a.shape}; it needs (nCells,)")
                a = a[rows]
            if not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1e30):
                raise ValueError(f"{ENV}: {name} has non-finite or fill-value words")
            return a.astype(f)

        carried_tend = [t for t in tendency_names if t in d.variables]
        held_complete = len(carried_tend) == len(tendency_names) and bool(tendency_names)
        for name in carried_tend:
            words[name] = take(name, True)
        for name in level_names:
            if name in d.variables:
                words[name] = take(name, True)
        for name in surface_names:
            if name in d.variables:
                words[name] = take(name, False)
    positive = nca > 0
    reset = positive & (not held_complete)
    nca = np.where(reset, float(COLD_NCA), nca).astype(f)
    if reset.any():
        # The held rates are the only thing a positive counter protects; none were carried, so the column is cold.
        for name in ("raincv", "cuprec", "cubot", "cutop"):
            if name in words:
                words[name] = np.where(reset, f(0), words[name]).astype(f)
    words["nca"] = nca
    receipt = {
        "file": os.path.abspath(path), "cells": n,
        "nca_positive_applied": int(np.count_nonzero(positive & ~reset)),
        "nca_positive_reset_to_cold": int(np.count_nonzero(reset)),
        "reset_reason": (None if not reset.any() else
                         "held tendencies not carried: "
                         + ", ".join(t for t in tendency_names if t not in carried_tend)),
        "applied": sorted(words), "not_carried": sorted(
            (set(tendency_names) | set(level_names) | set(surface_names)) - set(words)),
    }
    return words, receipt


def apply(initialization) -> dict | None:
    """Write the file's state over the cold start (called after ``nca = -100``); None when not requested."""
    path = requested()
    if path is None:
        return None
    c, d = initialization.configs, initialization.dimensions
    if c["config_convection_scheme"].strip() != "cu_kain_fritsch":
        raise ValueError(f"{ENV} is set but config_convection_scheme is {c['config_convection_scheme']!r}: only "
                         "cu_kain_fritsch carries nca")
    if c["config_do_restart"]:
        raise ValueError(f"{ENV} is set on a restart: the restart stream already carries the Kain-Fritsch state; "
                         "unset it, or start from the init file")
    nc, nl = int(d["nCells"]), int(d["nVertLevels"])
    field = initialization.field
    ids = np.asarray(field("mesh", "indexToCellID")[:nc], dtype=np.int64) - 1
    lat = np.asarray(field("mesh", "latCell")[:nc], dtype=np.float64)
    lon = np.asarray(field("mesh", "lonCell")[:nc], dtype=np.float64)
    native = initialization.native
    fields = getattr(native, "_fields", {})
    tendencies = tuple(t for t in TENDENCIES if ("tend_physics", t) in fields)
    words, receipt = load(path, ids=ids, lat=lat, lon=lon, levels=nl, tendency_names=tendencies,
                          surface_names=tuple(s for s in SURFACE if ("diag_physics", s) in fields),
                          level_names=tuple(s for s in LEVELS if ("diag_physics", s) in fields))
    for name, values in words.items():
        pool = "tend_physics" if name in TENDENCIES else "diag_physics"
        initialization.write(pool, name, values, count=nc)
    print(json.dumps({"kf_start_state": receipt}), file=sys.stderr, flush=True)
    session = initialization.session
    try:
        session.kf_start_state_receipt = receipt
    except AttributeError:
        pass
    return receipt
