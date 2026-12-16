"""Observed sea ice on a hex start (opt-in): an OSI SAF or NSIDC analysis in the init's SEAICE.

``woof hex init --sea-ice-analysis osisaf|nsidc`` (or ``WOOF_HEX_SEA_ICE_ANALYSIS``, which every
road that runs the init door inherits) replaces the forcing's sea-ice fraction BEFORE the engine
reads it: the door writes a copy of the WPS intermediate beside the init with every lat-lon
``SEAICE`` record's values replaced, where the analysis covers the point, by the analysis's mean
fraction over that source point's footprint (:func:`woof.ingest.sea_ice_obs.observed_sea_ice`).
Points the analysis does not cover (coast with no valid ocean pixel, a hemisphere with no readable
file) and the forcing's own land (its LANDSEA/LANDMASK record on the same grid) keep the forcing's
value.  The engine then does everything it does with the
forcing's ice -- rounding to 0/1 unless ``--frac-seaice yes``, the sea-ice land conversion, the
snow clearing -- so the start is consistent the way the forcing's would be.

The copy, not the forcing's file, is the init's recorded ``met`` input (a soil replay re-reads it
by digest); the receipt names the original file and its digest, the analysis files, their
licences and the counts.  Default off: nothing is written and the init is what it was.

The thickness ladder of :mod:`woof.ingest.sea_ice_obs` is not written here: a hex init carries no
ice thickness (the sea-ice schemes take theirs from ``seaice_thickness_opt``/the MPAS-Seaice start).
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import os
from pathlib import Path
import shutil
import sys

import numpy as np

#: ``--sea-ice-analysis`` values; the first is the default.
CHOICES = ("off", "osisaf", "nsidc")
ENV = "WOOF_HEX_SEA_ICE_ANALYSIS"
METRES_PER_DEGREE = 111194.9


def resolve_choice(explicit: str | None) -> tuple[str, str]:
    if explicit is not None:
        value, by = str(explicit).strip().lower(), "--sea-ice-analysis"
    elif os.environ.get(ENV, "").strip():
        value, by = os.environ[ENV].strip().lower(), ENV
    else:
        return CHOICES[0], "default"
    if value not in CHOICES:
        raise ValueError(f"{by}={value!r} must be one of {', '.join(CHOICES)}")
    return value, by


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def patch_met(source: Path, destination: Path, *, valid_time: datetime, analysis: str,
              observe=None) -> dict:
    """Copy ``source`` to ``destination`` with its SEAICE records observed; the receipt.

    ``observe`` stands in for :func:`woof.ingest.sea_ice_obs.observed_sea_ice` (tests).  When the
    file holds no lat-lon SEAICE record nothing is written and the receipt says so.
    """

    from .gfs_v17_builder import met_grid, met_records, read_met_slab
    if observe is None:
        from woof.ingest.sea_ice_obs import observed_sea_ice as observe

    every = met_records(source)
    records = [rec for rec in every if rec.field == "SEAICE"]
    land_records = [rec for rec in every if rec.field in ("LANDSEA", "LANDMASK") and rec.iproj == 0]
    receipt: dict = {"analysis": analysis, "source_met": str(source), "source_met_sha256": _sha256(source),
                     "records": []}
    usable = [rec for rec in records if rec.iproj == 0]
    skipped = [rec for rec in records if rec.iproj != 0]
    if skipped:
        receipt["records_not_lat_lon"] = len(skipped)
    if not usable:
        receipt["applied"] = False
        receipt["reason"] = ("the file holds no SEAICE record" if not records
                             else "its SEAICE records are not on a lat-lon grid")
        return receipt
    part = destination.with_name(f".{destination.name}.{os.getpid()}.part")
    shutil.copyfile(source, part)
    try:
        with open(part, "r+b") as stream:
            for rec in usable:
                lat1, lon1 = met_grid(rec)
                lat, lon = np.meshgrid(lat1, lon1, indexing="ij")
                width = abs(float(rec.geo[2])) * METRES_PER_DEGREE
                observed = observe(valid_time, lat, lon, cell_width_m=width, source=analysis)
                values = read_met_slab(source, rec)
                covered = np.isfinite(observed.fraction)
                # The forcing's own land stays as it is: a coastal land point whose footprint
                # holds ocean pixels must not take their ice.
                mask = next((m for m in land_records
                             if (m.nx, m.ny) == (rec.nx, rec.ny) and np.allclose(m.geo, rec.geo)), None)
                if mask is not None:
                    covered &= read_met_slab(source, mask) < 0.5
                before = values[covered]
                values = np.where(covered, observed.fraction, values)
                stream.seek(rec.offset)
                stream.write(values.astype(rec.endian + "f4").tobytes())
                valid_before = before[(before >= 0.0) & (before <= 1.0)]
                receipt["records"].append({
                    "level": rec.level, "points": int(values.size), "points_covered": int(covered.sum()),
                    "land_mask": mask.field if mask is not None else None,
                    "ice_fraction_mean_before": (round(float(valid_before.mean()), 4) if valid_before.size else None),
                    "ice_fraction_mean_after": (round(float(values[covered].mean()), 4)
                                                if covered.any() else None),
                    "analysis": observed.receipt,
                })
        os.replace(part, destination)
    finally:
        Path(part).unlink(missing_ok=True)
    receipt.update(applied=True, met=str(destination), met_sha256=_sha256(destination))
    covered = sum(r["points_covered"] for r in receipt["records"])
    print(f"note: hex sea ice: {analysis} on {covered} source point(s) of the SEAICE record(s) in {source.name}; "
          f"the init reads {destination.name}", file=sys.stderr, flush=True)
    return receipt


__all__ = ["CHOICES", "ENV", "patch_met", "resolve_choice"]
