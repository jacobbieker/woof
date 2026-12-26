# WOOF-OPTIN: bump
# Copyright: a port of JCSDA SABER 1.13.0 src/saber/bump (CeCILL-C); see ../LICENSE and ../NOTICE.md.
"""BUMP NICAS correlation (C = U U^T) read from SABER's local NICAS files.

Ports, from SABER 1.13.0 (``src/saber/bump``, whose files are CeCILL-C):

* ``type_linop`` ``linop_apply`` / ``linop_apply_ad`` (sums taken in the operator's own order,
  so a dot product of row entries rounds as the Fortran loop does);
* ``type_com`` ``com_ext`` / ``com_red`` for one task (no halo, no exclusion);
* ``type_nicas_cmp`` ``apply_sqrt`` / ``apply_sqrt_ad`` (convolution, horizontal and vertical
  interpolation, normalisation) and ``nicas_cmp_read_local``;
* ``type_nicas`` ``nicas_apply`` for the ``univariate`` strategy: C = U U^T per variable, each
  variable with its own NICAS block (the group named after it), and for the ``duplicated``
  strategy (:class:`DuplicatedNicas`, the EnVar localisation): one block shared by every variable.

A :class:`NicasCorrelation` is read from ``<prefix>_nicas_local_000001-000001.nc``: one MPI task,
one component per group.  Files written for more tasks, several components or filter mode are
refused rather than read partly.

Fields come and go in MPAS layout, ``(nCells, nVertLevels)`` or ``(nCells,)``; BUMP's level 1 is
the MPAS top level, as MPAS-JEDI's ``Increment::toFieldSet`` flips the vertical before SABER sees
the field.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class NicasRefusal(ValueError):
    """A NICAS file this reader does not apply (more tasks, components, filter mode ...)."""


@dataclass(frozen=True)
class Linop:
    """A BUMP linear operator, 0-based ``row``/``col``; ``S`` or, for vector operators, ``Svec``
    shaped ``(nvec, n_s)`` (the file's layout of Fortran ``Svec(n_s, nvec)``)."""

    row: np.ndarray
    col: np.ndarray
    S: np.ndarray | None
    Svec: np.ndarray | None
    n_src: int
    n_dst: int

    @classmethod
    def read(cls, group) -> Linop:
        n_src, n_dst = int(group.getncattr("n_src")), int(group.getncattr("n_dst"))
        nvec = int(group.getncattr("nvec"))
        row = np.asarray(group.variables["row"][:], dtype=np.int64) - 1
        col = np.asarray(group.variables["col"][:], dtype=np.int64) - 1
        if row.size and (row.min() < 0 or row.max() >= n_dst or col.min() < 0 or col.max() >= n_src):
            raise NicasRefusal(f"{group.path}: row/col outside the operator")
        if nvec > 0:
            return cls(row, col, None, np.asarray(group.variables["Svec"][:], dtype=np.float64), n_src, n_dst)
        return cls(row, col, np.asarray(group.variables["S"][:], dtype=np.float64), None, n_src, n_dst)

    def covers_every_row(self) -> bool:
        return bool(np.all(np.bincount(self.row, minlength=self.n_dst) > 0))

    def apply(self, src: np.ndarray) -> np.ndarray:
        """``dst(row) += S * src(col)`` in operator order (``linop_apply``)."""
        return np.bincount(self.row, weights=self.S * src[self.col], minlength=self.n_dst)

    def apply_ad(self, dst: np.ndarray) -> np.ndarray:
        """``src(col) += S * dst(row)`` in operator order (``linop_apply_ad``)."""
        return np.bincount(self.col, weights=self.S * dst[self.row], minlength=self.n_src)

    def apply_vec(self, src: np.ndarray) -> np.ndarray:
        """``linop_apply`` with ``ivec`` for every vector at once: ``src`` is ``(nvec, n_src)``."""
        dst = np.zeros((src.shape[0], self.n_dst))
        for s in range(self.row.size):
            dst[:, self.row[s]] += self.Svec[:, s] * src[:, self.col[s]]
        return dst

    def apply_vec_ad(self, dst: np.ndarray) -> np.ndarray:
        src = np.zeros((dst.shape[0], self.n_src))
        for s in range(self.row.size):
            src[:, self.col[s]] += self.Svec[:, s] * dst[:, self.row[s]]
        return src


@dataclass(frozen=True)
class Com:
    """``com_type`` on one task: extension and reduction are the own_to_ext/own_to_red maps."""

    own_to_ext: np.ndarray
    own_to_red: np.ndarray
    nred: int
    next: int

    @classmethod
    def read(cls, group) -> Com:
        for name in ("jhalocounts", "jexclcounts"):
            if np.any(np.asarray(group.variables[name][:]) != 0):
                raise NicasRefusal(f"{group.path}: a halo exchange; only single-task NICAS files are read")
        if len(group.dimensions["nproc"]) != 1:
            raise NicasRefusal(f"{group.path}: written for {len(group.dimensions['nproc'])} tasks")
        return cls(np.asarray(group.variables["own_to_ext"][:], dtype=np.int64) - 1,
                   np.asarray(group.variables["own_to_red"][:], dtype=np.int64) - 1,
                   int(group.getncattr("nred")), int(group.getncattr("next")))

    def ext(self, red: np.ndarray) -> np.ndarray:
        out = np.zeros(self.next)
        out[self.own_to_ext] = red[self.own_to_red]
        return out

    def red(self, ext: np.ndarray) -> np.ndarray:
        out = np.zeros(self.nred)
        out[self.own_to_red] = ext[self.own_to_ext]
        return out


@dataclass(frozen=True)
class _Sublevel:
    il1s: int
    c1b_to_sb: np.ndarray


class NicasComponent:
    """One NICAS block (``nicas_cmp_type``, single component): U and U^T on ``(nc0a, nl0)``
    fields in BUMP layout."""

    def __init__(self, group) -> None:
        if int(group.getncattr("filter_mode")) != 0:
            raise NicasRefusal(f"{group.path}: filter mode")
        self.name = group.path
        self.nl0 = len(group.parent.dimensions["nl0"])
        self.nc0a = len(group.dimensions["nc0a"])
        self.nsa = len(group.dimensions["nsa"])
        self.nl1 = int(group.getncattr("nl1"))
        self.nsb = int(group.getncattr("nsb"))
        self.nsc = int(group.getncattr("nsc"))
        self.vlev = np.asarray(group.variables["vlev"][:]) != 0
        # norm(nc0a, nl0) and a(nc0a, nl0) in Fortran; transposed back here
        self.norm = np.asarray(group.variables["norm"][:], dtype=np.float64).T
        self.sqrt_a = np.sqrt(np.asarray(group.variables["a"][:], dtype=np.float64).T)
        self.inorm = np.asarray(group.variables["inorm"][:], dtype=np.float64)
        self.com_ab = Com.read(group.groups["com_s_AB"])
        self.com_ac = Com.read(group.groups["com_s_AC"])
        if (self.com_ab.nred, self.com_ab.next, self.com_ac.nred, self.com_ac.next) != (
                self.nsa, self.nsb, self.nsa, self.nsc):
            raise NicasRefusal(f"{group.path}: communication sizes disagree with nsa/nsb/nsc")
        self.c = Linop.read(group.groups["c"])
        # linop_apply's msdst default marks rows with no entry missing; a file with such rows
        # would carry BUMP's missing value into the field, so it is refused
        if not self.c.covers_every_row():
            raise NicasRefusal(f"{group.path}: convolution rows without entries")
        self.sub: list[_Sublevel] = []
        self.interp: dict[int, Linop] = {}
        for il1 in range(1, self.nl1 + 1):
            g = group.groups[f"sublevel_{il1:03d}"]
            il1s = int(g.getncattr("il1s"))
            self.sub.append(_Sublevel(il1s, np.asarray(g.variables["c1b_to_sb"][:], dtype=np.int64) - 1))
            if il1s == il1:
                self.interp[il1] = Linop.read(group.groups[f"interp_c1b_to_c0a_{il1:03d}"])
        self.v = Linop.read(group.groups["v"])
        if self.v.Svec is None or self.v.Svec.shape[0] != self.nc0a:
            raise NicasRefusal(f"{group.path}: vertical interpolation is not one operator per cell")

    def _interp(self, alpha_b: np.ndarray) -> np.ndarray:
        gamma = np.empty((self.nc0a, self.nl1))
        for il1, sub in enumerate(self.sub):
            gamma[:, il1] = self.interp[sub.il1s].apply(alpha_b[sub.c1b_to_sb])
        fld = self.v.apply_vec(gamma)
        fld[:, ~self.vlev] = 0.0
        return fld

    def _interp_ad(self, fld: np.ndarray) -> np.ndarray:
        gamma = self.v.apply_vec_ad(fld)
        alpha_b = np.zeros(self.nsb)
        for il1, sub in enumerate(self.sub):
            alpha_b[sub.c1b_to_sb] = self.interp[sub.il1s].apply_ad(gamma[:, il1])
        return alpha_b

    def sqrt(self, cv: np.ndarray) -> np.ndarray:
        """U: control vector (nsa,) -> field (nc0a, nl0)."""
        if not self.vlev.any():
            return np.zeros((self.nc0a, self.nl0))
        alpha_a = self.c.apply(self.com_ac.ext(cv)) * self.inorm
        fld = self._interp(self.com_ab.ext(alpha_a))
        valid = self.vlev[None, :]
        return np.where(valid, fld * self.norm * self.sqrt_a, fld)

    def sqrt_ad(self, fld: np.ndarray) -> np.ndarray:
        """U^T: field (nc0a, nl0) -> control vector (nsa,)."""
        if not self.vlev.any():
            return np.zeros(self.nsa)
        valid = self.vlev[None, :]
        tmp = np.where(valid, fld * self.sqrt_a * self.norm, fld)
        alpha = self.com_ab.red(self._interp_ad(tmp)) * self.inorm
        return self.com_ac.red(self.c.apply_ad(alpha))


class NicasCorrelation:
    """The univariate BUMP NICAS correlation for the variables of a local NICAS file."""

    def __init__(self, path: str | Path, variables: Iterable[str] | None = None) -> None:
        from netCDF4 import Dataset

        self.path = Path(path)
        self.blocks: dict[str, NicasComponent] = {}
        with Dataset(self.path) as ds:
            names = list(ds.groups) if variables is None else list(variables)
            for name in names:
                if name not in ds.groups:
                    raise NicasRefusal(f"{self.path.name} has no NICAS group {name}")
                g = ds.groups[name]
                if int(g.getncattr("ncmp")) != 1:
                    raise NicasRefusal(f"{self.path.name}: {name} has {int(g.getncattr('ncmp'))} components")
                self.blocks[name] = NicasComponent(g.groups["cmp_1"])
        self.variables = tuple(self.blocks)

    def cv_sizes(self) -> dict[str, int]:
        return {name: blk.nsa for name, blk in self.blocks.items()}

    @staticmethod
    def to_bump(field: np.ndarray) -> np.ndarray:
        """MPAS (nCells, nVertLevels) or (nCells,) -> BUMP (nc0a, nl0), top level first."""
        return field[:, None].copy() if field.ndim == 1 else field[:, ::-1].copy()

    @staticmethod
    def from_bump(fld: np.ndarray, like: np.ndarray) -> np.ndarray:
        return fld[:, 0].copy() if like.ndim == 1 else fld[:, ::-1].copy()

    def sqrt(self, cv: Mapping[str, np.ndarray], like: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """U: control vector -> fields shaped as ``like``."""
        return {n: self.from_bump(self.blocks[n].sqrt(cv[n]), like[n]) for n in self.variables}

    def sqrt_ad(self, fields: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """U^T: fields -> control vector."""
        return {n: self.blocks[n].sqrt_ad(self.to_bump(fields[n])) for n in self.variables}

    def multiply(self, fields: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """C = U U^T (``nicas_apply``: square-root adjoint, then square root)."""
        return self.sqrt(self.sqrt_ad(fields), fields)


class DuplicatedNicas:
    """``nicas_apply`` for the ``duplicated`` strategy (``type_nicas`` ``apply_sqrt``/``apply_sqrt_ad``
    with ``nam%strategy == 'duplicated'``): one NICAS block, read from ``group`` (``common`` in a
    BUMP localisation file), shared by every variable.  U^T sums the variables' fields
    (``fld_3d = fld_3d + fld(:,:,iv)`` in variable order) before one adjoint square root; U gives
    every variable the same field.  So C couples the variables: it is the localisation of the
    ensemble's cross-covariances, too.

    2D variables (``(nCells,)``) sit on BUMP's ``ilev2d`` level and are zero elsewhere
    (``atlas_field_to_array``); MPAS-JEDI tags them ``nearest 3d level: bottom`` and its levels
    run top-down, so ``ilev2d = nl0``, the MPAS bottom level."""

    def __init__(self, path: str | Path, variables: Iterable[str], group: str = "common") -> None:
        from netCDF4 import Dataset

        self.path = Path(path)
        self.variables = tuple(variables)
        if len(set(self.variables)) != len(self.variables):
            raise NicasRefusal(f"a variable is repeated in {self.variables}")
        with Dataset(self.path) as ds:
            if group not in ds.groups:
                raise NicasRefusal(f"{self.path.name} has no NICAS group {group}")
            g = ds.groups[group]
            if int(g.getncattr("ncmp")) != 1:
                raise NicasRefusal(f"{self.path.name}: {group} has {int(g.getncattr('ncmp'))} components")
            self.block = NicasComponent(g.groups["cmp_1"])

    def _to_bump(self, field: np.ndarray) -> np.ndarray:
        blk = self.block
        if field.ndim == 1:
            if field.shape != (blk.nc0a,):
                raise NicasRefusal(f"a surface field of shape {field.shape}; the NICAS block has {blk.nc0a} cells")
            out = np.zeros((blk.nc0a, blk.nl0))
            out[:, blk.nl0 - 1] = field
            return out
        if field.shape != (blk.nc0a, blk.nl0):
            raise NicasRefusal(f"a field of shape {field.shape}; the NICAS block is ({blk.nc0a}, {blk.nl0})")
        return field[:, ::-1].copy()

    def _from_bump(self, fld: np.ndarray, like: np.ndarray) -> np.ndarray:
        return fld[:, self.block.nl0 - 1].copy() if like.ndim == 1 else fld[:, ::-1].copy()

    def sqrt_ad(self, fields: Mapping[str, np.ndarray]) -> np.ndarray:
        """U^T: the variables' fields -> the shared control vector."""
        fld = np.zeros((self.block.nc0a, self.block.nl0))
        for n in self.variables:
            fld = fld + self._to_bump(np.asarray(fields[n], dtype=np.float64))
        return self.block.sqrt_ad(fld)

    def sqrt(self, cv: np.ndarray, like: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """U: the control vector -> every variable's field, shaped as ``like``."""
        fld = self.block.sqrt(cv)
        return {n: self._from_bump(fld, np.asarray(like[n])) for n in self.variables}

    def multiply(self, fields: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """C = U U^T."""
        return self.sqrt(self.sqrt_ad(fields), fields)
