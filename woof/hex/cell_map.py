"""One value per cell, taken from one hex mesh to another (parameters, masks, weights, increments: not the state).

The state crosses a mesh change through :mod:`woof.hex.moving_state`, which balances it.  Anything else that has one
value per cell crosses through a :class:`CellMap`: the overlap operator of the two meshes with each row scaled to sum
to 1.  So a cell both meshes share keeps its words, a constant stays that constant (to rounding, in float64), and every other cell gets the
area mean of what it covers.  The map is a sparse matrix: maps of successive changes multiply, and the transpose is
the adjoint, for gradients of anything on the later mesh back to values on the earlier one.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CellMap:
    """``matrix``: (new cells, old cells), float64 CSR, rows summing to 1."""

    matrix: Any

    @classmethod
    def load(cls, operator: str | Path) -> "CellMap":
        """From an operator file: an ``amr`` epoch's ``epoch-NNN.operator.npz`` or a moving member's."""

        from .moving_remap import ConservativeMap

        return cls.of(ConservativeMap.load(operator))

    @classmethod
    def of(cls, weights: Any) -> "CellMap":
        """From a :class:`woof.hex.moving_remap.ConservativeMap`."""

        from scipy.sparse import csr_matrix

        overlap = weights.overlap.tocsr()
        rows = np.asarray(overlap.sum(axis=1)).ravel()
        if not (rows > 0).all():
            raise ValueError(f"{int((~(rows > 0)).sum())} cells of the new mesh cover none of the old one")
        # a row with one donor divides to exactly 1, so a shared cell's value is copied
        data = overlap.data / np.repeat(rows, np.diff(overlap.indptr))
        return cls(csr_matrix((data, overlap.indices, overlap.indptr), shape=overlap.shape))

    @classmethod
    def between(cls, source_grid: str | Path, target_grid: str | Path) -> "CellMap":
        """From two grid files; cells with the same polygon in both are copied, the rest are overlapped."""

        from scipy.sparse import identity

        from .moving_members import build_carry_operator
        from .moving_remap import SphericalCells

        old = SphericalCells.read(source_grid)
        if old.fingerprint() == SphericalCells.read(target_grid).fingerprint():
            return cls(identity(len(old.area), format="csr"))
        with tempfile.TemporaryDirectory(prefix="woof-cell-map-") as folder:
            path = Path(folder) / "operator.npz"
            build_carry_operator(Path(source_grid), Path(target_grid), path)
            return cls.load(path)

    def _check(self, values: Any, cells: int) -> np.ndarray:
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[-1] != cells:
            raise ValueError(f"values have shape {values.shape}; the last axis is the mesh's {cells} cells")
        return values

    def __call__(self, values: Any) -> np.ndarray:
        """``values`` (..., old cells) on the new mesh, in their own type.  Floating types only: see :meth:`nearest`."""

        values = self._check(values, self.matrix.shape[1])
        if values.dtype.kind != "f":
            raise TypeError(f"an area mean of {values.dtype} values is none of them; use nearest() for categories")
        out = self._times(self.matrix, values).astype(values.dtype)
        single = np.flatnonzero(np.diff(self.matrix.indptr) == 1)
        # copied, not multiplied by 1: that would lose the sign of -0.0
        out[..., single] = values[..., self.matrix.indices[self.matrix.indptr[single]]]
        return out

    @staticmethod
    def _times(matrix: Any, values: np.ndarray) -> np.ndarray:
        flat = values.reshape(math.prod(values.shape[:-1]), values.shape[-1]).astype(np.float64)
        return (matrix @ flat.T).T.reshape(*values.shape[:-1], matrix.shape[0])

    def nearest(self, values: Any) -> np.ndarray:
        """``values`` (..., old cells) of the old cell each new cell covers most of (categories, flags, ids)."""

        return self._check(values, self.matrix.shape[1])[..., self.donors()]

    def donors(self) -> np.ndarray:
        """Each new cell's largest donor; the first on ties."""

        from types import SimpleNamespace

        from .moving_physics import largest_donors

        return largest_donors(SimpleNamespace(overlap=self.matrix))

    def adjoint(self, values: Any) -> np.ndarray:
        """The transpose: sensitivities (..., new cells) to those of the old cells, in float64."""

        return self._times(self.matrix.T, self._check(values, self.matrix.shape[0]))

    def then(self, later: "CellMap") -> "CellMap":
        """This map followed by ``later``."""

        if later.matrix.shape[1] != self.matrix.shape[0]:
            raise ValueError(f"the later map starts from {later.matrix.shape[1]} cells, not {self.matrix.shape[0]}")
        return CellMap((later.matrix @ self.matrix).tocsr())

    def triplets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(new cell, old cell, weight) of every entry, for an array library with its own sparse product."""

        entries = self.matrix.tocoo()
        return entries.row.astype(np.int64), entries.col.astype(np.int64), entries.data
