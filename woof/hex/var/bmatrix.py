"""Background-error covariance for hex 3D-Var: the :class:`HexB` interface and its two forms.

* :class:`NicasB` is SABER's parametric chain as MPAS-JEDI runs it (MPAS-JEDI parity): the
  ``BUMP_NICAS`` central block (univariate, read from BUMP's local NICAS file), wrapped in
  ``StdDev`` and, optionally, ``BUMP_VerticalBalance`` outer blocks.  Outer blocks are listed
  innermost first, as in a SABER YAML (``saber outer blocks``): with ``[StdDev,
  VerticalBalance]``, B = K Sigma C Sigma K^T.  The BUMP readers are a port of CeCILL-C files
  and live in the ``bump`` opt-in (``optional/bump``, ``WOOF_ENABLE_BUMP=1``, see
  :mod:`woof.optin`); without it :func:`bump` refuses and :class:`NicasB` cannot be built from
  files.
* :class:`RdaB` wraps WOOF-RDA's ``MultiScaleMpasB`` (the production covariance, decision D1 of
  the RDA reconciliation): per variable and level a self-adjoint square root S with B = S S,
  run on the GPU through CuPy.  WOOF-RDA and CuPy are imported when it is built; without them it
  refuses.

Both expose B (``multiply``) on increments keyed by JEDI variable name in MPAS layout
(``(nCells, nVertLevels)``, surface fields ``(nCells,)``), and B^-1 (``inverse_multiply``) as
SABER's ``ErrorCovariance::doInverseMultiply`` takes it: OOPS's GMRESR from zero, 10 iterations,
tolerance 1e-3 (:func:`woof.da.var.minimise.gmresr`) -- the nonlinear Jb MPAS-JEDI prints.

Ported from SABER 1.13.0 (``src/saber/bump/StdDev.cc``, ``src/saber/blocks/
SaberOuterBlockChain.h``, ``src/saber/oops/ErrorCovariance.h``), Apache-2.0; see
``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt``.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from woof.da.var.minimise import gmresr

from . import varchange as vc


class BRefusal(ValueError):
    """A covariance that cannot be built from what it was given."""


def bump():
    """The ``bump`` opt-in package (``woof_bump``: ``NicasCorrelation``, ``VerticalBalance``), or
    :class:`BRefusal` naming the switch."""

    from woof.optin import OptInUnavailable, load

    try:
        return load("bump")
    except OptInUnavailable as exc:
        raise BRefusal(f"the BUMP covariance (NICAS, vertical balance) needs the bump opt-in: {exc}") from exc


@runtime_checkable
class HexB(Protocol):
    """What hex 3D-Var needs of a background-error covariance."""

    variables: tuple[str, ...]

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """B dx."""

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """B^-1 dx (approximate, as the covariance defines it)."""


class Packer:
    """Increment dict <-> flat vector, in a fixed variable order (MPAS-JEDI's field order)."""

    def __init__(self, like: Mapping[str, np.ndarray], variables: Sequence[str]) -> None:
        self.variables = tuple(variables)
        self.shapes = {n: like[n].shape for n in self.variables}
        sizes = [int(np.prod(self.shapes[n])) for n in self.variables]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)

    @property
    def size(self) -> int:
        return int(self.offsets[-1])

    def pack(self, dx: Mapping[str, np.ndarray]) -> np.ndarray:
        for n in self.variables:
            if np.shape(dx[n]) != self.shapes[n]:
                raise BRefusal(f"{n} is {np.shape(dx[n])}, expected {self.shapes[n]}")
        return np.concatenate([np.asarray(dx[n], dtype=np.float64).ravel() for n in self.variables])

    def unpack(self, v: np.ndarray) -> dict[str, np.ndarray]:
        return {n: v[self.offsets[i]:self.offsets[i + 1]].reshape(self.shapes[n]).copy()
                for i, n in enumerate(self.variables)}

    def zeros(self) -> dict[str, np.ndarray]:
        return {n: np.zeros(self.shapes[n]) for n in self.variables}


def gmresr_inverse(B: HexB, dx: Mapping[str, np.ndarray], *, maxiter: int = 10, tolerance: float = 1.0e-3,
                   dot=np.dot) -> dict[str, np.ndarray]:
    """SABER's ``doInverseMultiply``: GMRESR on B from zero, identity preconditioner."""
    pk = Packer(dx, B.variables)
    x, _ = gmresr(lambda v: pk.pack(B.multiply(pk.unpack(v))), pk.pack(dx), maxiter=maxiter, tolerance=tolerance,
                  dot=dot)
    return pk.unpack(x)


class StdDevBlock:
    """SABER's ``StdDev`` outer block: a pointwise multiplication, self-adjoint."""

    def __init__(self, stddev: Mapping[str, np.ndarray]) -> None:
        self.stddev = {n: np.asarray(v, dtype=np.float64) for n, v in stddev.items()}

    @classmethod
    def read(cls, path: str | Path, variables: Sequence[str] = vc.ANALYSIS_VARIABLES) -> StdDevBlock:
        from .increment_io import read_analysis_increment

        stddev = read_analysis_increment(path, variables)
        missing = [n for n in variables if n not in stddev]
        if missing:  # SABER's StdDev reads every variable of the block
            raise BRefusal(f"{Path(path).name} has no standard deviation for {missing}")
        return cls(stddev)

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {n: (v * self.stddev[n] if n in self.stddev else v.copy()) for n, v in dx.items()}

    multiply_ad = multiply

    def inverse(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {n: (v / self.stddev[n] if n in self.stddev else v.copy()) for n, v in dx.items()}


class VbalBlock:
    """``BUMP_VerticalBalance`` as an outer block on MPAS-layout increments."""

    def __init__(self, vbal) -> None:
        self.vbal = vbal

    def _run(self, fn, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        names = [n for n in self.vbal.order if n in dx and dx[n].ndim == 2]
        # BUMP layout: level 1 is the MPAS top level
        out = fn({n: dx[n][:, ::-1].copy() for n in names})
        res = {n: v.copy() for n, v in dx.items()}
        for n in names:
            res[n] = out[n][:, ::-1].copy()
        return res

    def multiply(self, dx):
        return self._run(self.vbal.apply, dx)

    def multiply_ad(self, dx):
        return self._run(self.vbal.apply_ad, dx)

    def inverse(self, dx):
        return self._run(self.vbal.apply_inv, dx)


class NicasB:
    """B = U_n ... U_1 C U_1^T ... U_n^T: BUMP NICAS C inside the outer blocks ``outer``
    (innermost first, SABER YAML order)."""

    def __init__(self, nicas, outer: Sequence = ()) -> None:
        """``nicas`` is anything with ``variables`` and ``multiply`` (C); in practice
        ``woof_bump.NicasCorrelation``."""
        self.nicas = nicas
        self.outer = list(outer)
        self.variables = tuple(nicas.variables)

    @classmethod
    def from_files(cls, nicas_local: str | Path, stddev: str | Path, *, vbal=None,
                   variables: Sequence[str] = vc.ANALYSIS_VARIABLES, vbal_outside: bool = True) -> NicasB:
        """The usual chain: StdDev, then (``vbal_outside``) the vertical balance outside it."""
        bump_pkg = bump()  # refuse before reading anything
        outer: list = [StdDevBlock.read(stddev, variables)]
        if vbal is not None:
            outer = outer + [VbalBlock(vbal)] if vbal_outside else [VbalBlock(vbal)] + outer
        return cls(bump_pkg.NicasCorrelation(nicas_local, variables), outer)

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        x = {n: np.asarray(dx[n], dtype=np.float64) for n in self.variables}
        for blk in reversed(self.outer):  # adjoints, outermost first
            x = blk.multiply_ad(x)
        x = self.nicas.multiply(x)
        for blk in self.outer:
            x = blk.multiply(x)
        return x

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


class RdaB:
    """WOOF-RDA's ``MultiScaleMpasB`` as a :class:`HexB`: B = Sigma S S Sigma per variable, S
    applied on the GPU in float32 on each ``(nCells, nVertLevels)`` field (surface fields as one
    level).  ``stddev`` maps variable -> standard deviation (scalar or array); variables without
    one are taken as unit.  This is the production covariance, not an MPAS-JEDI parity path."""

    def __init__(self, init_nc: str | Path, variables: Sequence[str] = vc.ANALYSIS_VARIABLES, *,
                 stddev: Mapping[str, np.ndarray | float] | None = None, **b_kwargs) -> None:
        try:
            from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB
        except Exception as exc:  # ImportError, or CuPy/CUDA missing at import time
            raise BRefusal(f"RdaB needs WOOF-RDA's fast engine and CuPy ({exc})") from exc
        import cupy as cp

        self._cp = cp
        self.variables = tuple(variables)
        self.geom = MpasGpuGeometry.from_mpas_nc(str(init_nc))
        self.b = MultiScaleMpasB(self.geom, **b_kwargs)
        # surface fields: the same filter on a one-level column (the vertical sweep is then the
        # identity)
        self.b_sfc = MultiScaleMpasB(dataclasses.replace(self.geom, nVert=1), **b_kwargs)
        self.stddev = {n: np.asarray(v, dtype=np.float64) for n, v in (stddev or {}).items()}

    def _sqrt(self, field: np.ndarray) -> np.ndarray:
        cp = self._cp
        b = self.b_sfc if field.ndim == 1 else self.b
        x = field[:, None] if field.ndim == 1 else field
        y = cp.asnumpy(b.apply_sqrt(cp.asarray(x, dtype=cp.float32))).astype(np.float64)
        return y[:, 0] if field.ndim == 1 else y

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for n in self.variables:
            s = self.stddev.get(n, 1.0)
            x = np.asarray(dx[n], dtype=np.float64) * s
            out[n] = self._sqrt(self._sqrt(x)) * s
        return out

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)
