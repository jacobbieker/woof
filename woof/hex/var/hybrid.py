"""Hybrid covariances for hex EnVar: a weighted sum of a static and an ensemble B.

* :class:`HybridB` is OOPS 1.13.0's ``HybridCovariance`` (``covariance model: hybrid``) with
  ``weight: value`` components: ``B dx = sum_j w_j B_j dx``, each component's product scaled by
  its weight and summed in component order; B^-1 is OOPS's GMRESR (10 iterations, tolerance
  1e-3), the nonlinear Jb MPAS-JEDI prints.  Any :class:`~woof.hex.var.bmatrix.HexB` is a
  component; all components cover the same (3D or 4D) variables.
* :class:`TimeDuplicatedB` makes a 3D static B a 4D one, as SABER's parametric block chain does
  with ``time covariance: multivariate duplicated`` (its default): each slot's outer blocks'
  adjoints, the slots summed in slot order, the central block once, the result given to every
  slot, then each slot's outer blocks.  So B4D = O (1 1 ... 1)^T C (1 1 ... 1) O^T.
* :func:`rda_hybrid_b` is the production hybrid: WOOF-RDA's static B
  (:class:`~woof.hex.var.bmatrix.RdaB`) plus WOOF-RDA's ensemble B
  (:class:`~woof.hex.var.ensemble.RdaEnsembleB`) with weights ``1 - beta_ens`` and ``beta_ens``,
  the covariance WOOF-RDA's ``GlobalHybridControlTransform`` builds from the square roots
  ``sqrt(1 - beta) B_s^1/2 v_s + sqrt(beta) B_e^1/2 v_e``.

The MPAS-JEDI parity form is ``HybridB([(0.5, NicasB(...)), (0.5, EnsembleB(...))])``: SABER's
univariate BUMP NICAS inside the StdDev outer block (the ``bump`` opt-in) and the localised
ensemble B, as the ``3dhybrid_bumpcov_bumploc`` and ``4dhybrid_bumpcov_bumploc`` ctests run them.

Ported from OOPS 1.13.0 (``src/oops/base/HybridCovariance.h``) and SABER 1.13.0
(``src/saber/blocks/SaberParametricBlockChain.cc``), Apache-2.0; see
``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from . import varchange as vc
from .bmatrix import BRefusal, gmresr_inverse


class HybridRefusal(BRefusal):
    """A hybrid covariance that cannot be built from what it was given."""


class HybridB:
    """OOPS ``HybridCovariance`` with value weights: ``components`` are ``(weight, B)`` pairs."""

    def __init__(self, components: Sequence[tuple[float, object]]) -> None:
        comps = [(float(w), B) for w, B in components]
        if len(comps) < 1:
            raise HybridRefusal("a hybrid covariance needs at least one component")
        if any(not np.isfinite(w) or w < 0.0 for w, _ in comps):
            raise HybridRefusal(f"hybrid weights are finite and non-negative; got {[w for w, _ in comps]}")
        self.variables = tuple(comps[0][1].variables)
        for _w, B in comps[1:]:
            if tuple(B.variables) != self.variables:
                raise HybridRefusal(f"a component covers {tuple(B.variables)}, the first {self.variables}")
        self.components = comps

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(w for w, _ in self.components)

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {v: np.zeros_like(np.asarray(dx[v], dtype=np.float64)) for v in self.variables}
        for w, B in self.components:
            tmp = B.multiply(dx)
            for v in self.variables:   # tmp *= weight; dxo += tmp
                out[v] = out[v] + np.asarray(tmp[v], dtype=np.float64) * w
        return out

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


class TimeDuplicatedB:
    """A 3D B on 4D increments with ``time covariance: multivariate duplicated`` (see the module
    docstring).  ``B`` is a 3D :class:`~woof.hex.var.bmatrix.HexB`; one with ``outer`` blocks and
    a central ``nicas`` (:class:`~woof.hex.var.bmatrix.NicasB`) has its outer blocks applied per
    slot, as SABER does; any other B is the central block itself."""

    def __init__(self, B, n_slots: int) -> None:
        if int(n_slots) < 1:
            raise HybridRefusal(f"n_slots {n_slots}: at least 1")
        if any(vc.SLOT_SEP in v for v in B.variables):
            raise HybridRefusal("TimeDuplicatedB takes a 3D B")
        self.B = B
        self.n_slots = int(n_slots)
        self.base_variables = tuple(B.variables)
        self.variables = vc.slot_keys(self.base_variables, self.n_slots)
        self._outer = list(getattr(B, "outer", ())) if hasattr(B, "nicas") else []
        self._central = B.nicas if hasattr(B, "nicas") else B

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        parts = []
        for k in range(self.n_slots):
            x = {v: np.asarray(dx[vc.slot_key(v, k)], dtype=np.float64) for v in self.base_variables}
            for blk in reversed(self._outer):   # adjoints, outermost first
                x = blk.multiply_ad(x)
            parts.append(x)
        acc = parts[0]
        for x in parts[1:]:   # fset4d[0] += fset4d[jtime], in slot order
            acc = {v: acc[v] + x[v] for v in self.base_variables}
        c = self._central.multiply(acc)
        out = {}
        for k in range(self.n_slots):
            x = {v: np.array(c[v], dtype=np.float64) for v in self.base_variables}
            for blk in self._outer:
                x = blk.multiply(x)
            out.update({vc.slot_key(v, k): x[v] for v in self.base_variables})
        return out

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


def rda_hybrid_b(static, ensemble, *, beta_ens: float = 0.5) -> HybridB:
    """WOOF-RDA's hybrid: ``(1 - beta_ens) B_static + beta_ens B_ens`` (``beta_ens`` in [0, 1],
    RDA's default 0.5).  ``static`` is a 3D B (:class:`~woof.hex.var.bmatrix.RdaB` in
    production); with a 4D ``ensemble`` it is duplicated in time (:class:`TimeDuplicatedB`)."""

    beta = float(beta_ens)
    if not 0.0 <= beta <= 1.0:
        raise HybridRefusal(f"beta_ens must be in [0, 1], got {beta_ens}")
    n_slots = getattr(ensemble, "n_slots", None)
    if n_slots is not None and tuple(static.variables) != tuple(ensemble.variables):
        static = TimeDuplicatedB(static, n_slots)
    return HybridB([(1.0 - beta, static), (beta, ensemble)])


__all__ = ["HybridB", "HybridRefusal", "TimeDuplicatedB", "rda_hybrid_b"]
