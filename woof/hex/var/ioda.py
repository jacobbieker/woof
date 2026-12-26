"""A reader for IODA observation files (the HDF5/netCDF-4 "ObsGroup" layout of IODA 2.x).

What ``ioda::ObsSpace`` does on read for one MPI task, ported from IODA 2.12.0 (Apache-2.0):
the locations whose ``MetaData/dateTime`` lies in the time window are kept, in file order, with
IODA's window convention ``begin < t <= end`` (``util::TimeWindow``, "inclusive upper bound");
a ``_FillValue`` (or IODA's own binary32 missing value) becomes the JEDI missing value of the
type read: :data:`~woof.hex.var.interp.MISSING_F32` for binary32 and
:data:`~woof.hex.var.interp.MISSING` once widened to binary64 (``ObsSpace::get_db`` into a
``std::vector<double>``).  Arrays are returned in the file's type (binary32 values stay binary32)
so an operator can widen them exactly where IODA does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .interp import MISSING, MISSING_F32

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class IodaRefusal(ValueError):
    """A file that is not an IODA ObsGroup file this reader understands."""


def _seconds(when: str | datetime) -> int:
    if isinstance(when, str):
        when = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int((when - EPOCH).total_seconds())


def _read(var) -> np.ndarray:
    var.set_auto_mask(False)
    data = np.asarray(var[:])
    fill = getattr(var, "_FillValue", None)
    if data.dtype == np.float32:
        bad = data == MISSING_F32
        if fill is not None:
            bad |= data == np.float32(fill)
        data = np.where(bad, MISSING_F32, data).astype(np.float32)
    elif data.dtype == np.float64:
        bad = data == MISSING
        if fill is not None:
            bad |= data == np.float64(fill)
        data = np.where(bad, MISSING, data)
    return data


@dataclass
class ObsSpace:
    """One IODA obs space in memory: ``groups[group][variable]`` arrays over the kept locations."""

    name: str
    groups: dict[str, dict[str, np.ndarray]]
    n_locs_file: int
    keep: np.ndarray = field(repr=False)
    #: each kept location's ``MetaData/dateTime`` in seconds since 1970-01-01T00:00:00Z (None when
    #: the space was not read from a file); FGAT assigns locations to time slots by it
    times: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_locs(self) -> int:
        return int(self.keep.sum())

    def has(self, group: str, variable: str) -> bool:
        return variable in self.groups.get(group, {})

    def get(self, group: str, variable: str) -> np.ndarray:
        """The variable as stored (binary32 stays binary32)."""

        try:
            return self.groups[group][variable]
        except KeyError:
            raise IodaRefusal(f"obs space {self.name!r} has no {group}/{variable}") from None

    def get_f64(self, group: str, variable: str) -> np.ndarray:
        """``ObsSpace::get_db`` into binary64: values widened, missing mapped to :data:`MISSING`."""

        a = self.get(group, variable)
        if a.dtype == np.float32:
            return np.where(a == MISSING_F32, MISSING, a.astype(np.float64))
        return a.astype(np.float64)


def read_obs_space(path: str | Path, window_begin: str | datetime, window_end: str | datetime, *,
                   name: str | None = None) -> ObsSpace:
    """Read an IODA file and keep the locations in ``(window_begin, window_end]``."""

    from netCDF4 import Dataset

    path = Path(path)
    with Dataset(path) as ds:
        if "MetaData" not in ds.groups:
            raise IodaRefusal(f"{path.name} has no MetaData group (not an IODA ObsGroup file)")
        loc_dim = "Location" if "Location" in ds.dimensions else "nlocs"
        if loc_dim not in ds.dimensions:
            raise IodaRefusal(f"{path.name} has no Location dimension")
        n = len(ds.dimensions[loc_dim])
        meta = ds.groups["MetaData"]
        if "dateTime" not in meta.variables:
            raise IodaRefusal(f"{path.name} has no MetaData/dateTime")
        units = str(getattr(meta["dateTime"], "units", ""))
        if not units.startswith("seconds since "):
            raise IodaRefusal(f"{path.name}: dateTime units {units!r} are not 'seconds since <time>'")
        t = _read(meta["dateTime"]).astype(np.int64) + _seconds(units[len("seconds since "):].strip())
        keep = (t > _seconds(window_begin)) & (t <= _seconds(window_end))
        groups: dict[str, dict[str, np.ndarray]] = {}
        for gname, grp in ds.groups.items():
            cols = {}
            for vname, var in grp.variables.items():
                if var.dimensions[:1] != (loc_dim,):
                    continue
                cols[vname] = _read(var)[keep]
            groups[gname] = cols
    return ObsSpace(name=name or path.stem, groups=groups, n_locs_file=n, keep=keep, times=t[keep])
