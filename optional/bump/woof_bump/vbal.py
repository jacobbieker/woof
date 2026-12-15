# WOOF-OPTIN: bump
# Copyright: a port of JCSDA SABER 1.13.0 src/saber/bump (CeCILL-C); see ../LICENSE and ../NOTICE.md.
"""BUMP vertical balance (SABER's ``BUMP_VerticalBalance`` outer block) read from its local files.

Ports, from SABER 1.13.0 (``src/saber/bump``, whose files are CeCILL-C):

* ``type_vbal`` ``vbal_apply`` / ``vbal_apply_inv`` / ``vbal_apply_ad`` / ``vbal_apply_inv_ad``
  and ``vbal_read_local`` (the regressions ``reg_c2a`` of each block, read for one task);
* ``type_vbal_blk`` ``vbal_blk_apply`` / ``vbal_blk_apply_ad``: the balanced part of a level is
  the horizontally interpolated regression of the unbalanced column;
* the horizontal interpolation BUMP builds when it reads a sampling (``samp_compute_mpi_c2b``)
  with its default ``interpolation type: si`` and no averaging length-scale
  (``linop_interp_nn`` with a zero radius): each grid point takes the nearest C2 point, weight
  one.  Other interpolation types are refused.

Fields are in BUMP layout, ``(nc0a, nl0)``, top level first (see :mod:`.nicas`).  Sampling files
with a source mask, latitude bands or more than one task are refused.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np


class VbalRefusal(ValueError):
    """A vertical balance this reader does not apply."""


def _xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], axis=-1)


def c2_to_c0_nearest(lon_c2: np.ndarray, lat_c2: np.ndarray, lon_c0: np.ndarray, lat_c0: np.ndarray) -> np.ndarray:
    """BUMP's ``si`` interpolation with a zero radius: the nearest C2 point of each grid point
    (the lowest index on a tie)."""
    src = _xyz(np.asarray(lon_c2, np.float64), np.asarray(lat_c2, np.float64))
    dst = _xyz(np.asarray(lon_c0, np.float64), np.asarray(lat_c0, np.float64))
    return np.argmax(dst @ src.T, axis=1)


class VerticalBalance:
    """K_vbal of BUMP: ``apply`` (K), ``apply_ad`` (K^T), ``apply_inv`` (K^-1), ``apply_inv_ad``."""

    def __init__(self, sampling: str | Path, vbal: str | Path, lon_c0: np.ndarray, lat_c0: np.ndarray,
                 blocks: list[tuple[str, str]], *, interpolation: str = "si", averaging_length_scale: float = 0.0
                 ) -> None:
        """``blocks`` holds (balanced, unbalanced) pairs as in the SABER YAML; ``interpolation``
        and ``averaging_length_scale`` are the BUMP sampling's (``interpolation type``,
        ``averaging length-scale``)."""
        if interpolation != "si" or averaging_length_scale != 0.0:
            raise VbalRefusal("only BUMP's default nearest-point interpolation (si, zero radius) is ported")
        from netCDF4 import Dataset

        with Dataset(sampling) as ds:
            if int(ds.getncattr("lat_bands")) != 0:
                raise VbalRefusal("latitude-band sampling")
            smask = np.asarray(ds.variables["smask_c2a"][:])
            if not np.all(smask != 0):
                raise VbalRefusal("masked C2 sampling points")
            lon_c2 = np.asarray(ds.variables["lon_c2a"][:], dtype=np.float64)
            lat_c2 = np.asarray(ds.variables["lat_c2a"][:], dtype=np.float64)
        self.col = c2_to_c0_nearest(lon_c2, lat_c2, lon_c0, lat_c0)
        with Dataset(vbal) as ds:
            nc2a = len(ds.dimensions["nc2a"])
            if nc2a != lon_c2.size:
                raise VbalRefusal("vbal nc2a is not the sampling's nc2a")
            groups = list(ds.groups)
            # variable order of the BUMP run: the groups are written iv outer, jv <= iv inner,
            # named <var jv>-<var iv>
            self.order: list[str] = []
            for g in groups:
                b = g.split("-", 1)[1]
                if b not in self.order:
                    self.order.append(b)
            self.reg: dict[tuple[str, str], np.ndarray] = {}
            for bal, unbal in blocks:
                name = f"{unbal}-{bal}"
                if name not in ds.groups or "reg_c2a" not in ds.groups[name].variables:
                    raise VbalRefusal(f"{Path(vbal).name} has no regression {name}")
                # file (nl0_2, nl0_1, nc2a) = Fortran reg_c2a(nc2a, il0, jl0); kept as [il0, jl0, c2]
                arr = np.asarray(ds.groups[name].variables["reg_c2a"][:], dtype=np.float64)
                self.reg[(bal, unbal)] = np.transpose(arr, (1, 0, 2)).copy()
        idx = {v: i for i, v in enumerate(self.order)}
        for bal, unbal in blocks:
            if idx[unbal] >= idx[bal]:
                raise VbalRefusal(f"{bal} balanced by {unbal}, which comes after it")
        self.blocks = sorted(blocks, key=lambda p: (idx[p[0]], idx[p[1]]))

    def _blk(self, key: tuple[str, str], fld: np.ndarray) -> np.ndarray:
        reg = self.reg[key][:, :, self.col]  # [il0, jl0, c0]
        nl0 = fld.shape[1]
        out = np.zeros_like(fld)
        for il0 in range(nl0):
            for jl0 in range(nl0):
                out[:, il0] = out[:, il0] + reg[il0, jl0] * fld[:, jl0]
        return out

    def _blk_ad(self, key: tuple[str, str], fld: np.ndarray) -> np.ndarray:
        reg = self.reg[key][:, :, self.col]
        nl0 = fld.shape[1]
        out = np.zeros_like(fld)
        for il0 in range(nl0):
            for jl0 in range(nl0):
                out[:, jl0] = out[:, jl0] + reg[il0, jl0] * fld[:, il0]
        return out

    def apply(self, fld: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {k: v.copy() for k, v in fld.items()}
        for bal, unbal in self.blocks:
            out[bal] = out[bal] + self._blk((bal, unbal), fld[unbal])
        return out

    def apply_inv(self, fld: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {k: v.copy() for k, v in fld.items()}
        for bal, unbal in self.blocks:
            out[bal] = out[bal] - self._blk((bal, unbal), out[unbal])
        return out

    def apply_ad(self, fld: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {k: v.copy() for k, v in fld.items()}
        for bal, unbal in self.blocks:
            out[unbal] = out[unbal] + self._blk_ad((bal, unbal), fld[bal])
        return out

    def apply_inv_ad(self, fld: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {k: v.copy() for k, v in fld.items()}
        idx = {v: i for i, v in enumerate(self.order)}
        # iv descending, jv (the balanced variable) ascending above it
        for bal, unbal in sorted(self.blocks, key=lambda p: (-idx[p[1]], idx[p[0]])):
            out[unbal] = out[unbal] - self._blk_ad((bal, unbal), out[bal])
        return out
