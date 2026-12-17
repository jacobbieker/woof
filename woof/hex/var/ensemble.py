"""Ensemble covariances for hex EnVar: MPAS-JEDI's localised ensemble B and WOOF-RDA's ``HybridEnsembleB``.

Both are :class:`~woof.hex.var.bmatrix.HexB` on increments keyed by JEDI analysis variable
(``(nCells, nVertLevels)`` bottom-up, surface fields ``(nCells,)``), so
:class:`~woof.hex.var.threedvar.HexThreeDVar` runs 3DEnVar with either in place of a static B.

* :class:`EnsembleB` is OOPS 1.13.0's ``EnsembleCovariance`` (``covariance model: ensemble``):
  the members' perturbations from their mean (``IncrementSet::ens_mean``: the members summed in
  order, then times 1/N), and

      B dx = 1/(N-1) sum_m x'_m o L(x'_m o dx)

  with the Schur products and the sum in OOPS's order; without a localisation L is the identity
  and B is the raw ensemble covariance.  B^-1 is OOPS's GMRESR (10 iterations, tolerance 1e-3),
  the nonlinear Jb MPAS-JEDI prints.  This is the MPAS-JEDI parity form.
* :class:`NicasLocalization` is the localisation the EnVar ctests use: SABER's ``BUMP_NICAS``
  central block with ``multivariate strategy: duplicated``, read from BUMP's local NICAS file.
  The reader is the ``bump`` opt-in (CeCILL-C; ``WOOF_ENABLE_BUMP=1``), as for
  :class:`~woof.hex.var.bmatrix.NicasB`.
* :class:`RdaEnsembleB` is the production ensemble B (decision D4 of the RDA reconciliation):
  WOOF-RDA's ``HybridEnsembleB`` (``woof_rda.engines.global_4dvar.balanced_hybrid_b``), B = S S^T
  with S v = sum_m x'_m o (P C_h^1/2 C_v^1/2 v_m): fifth-order Gaspari-Cohn localisation in the
  horizontal (on Fibonacci nodes, interpolated to the cells) and in the vertical (in levels),
  every variable of a member sharing one localised weight field (the surface field takes its
  lowest level).  WOOF-RDA builds the operator; S and S^T run here through CuPy (CUDA, or Metal
  through woof's facade) in ``float32`` by default, or in NumPy binary64 with ``device=False``.

Ported from OOPS 1.13.0 (``src/oops/base/EnsembleCovariance.h``, ``IncrementSet.h``),
Apache-2.0; see ``licenses/LICENSE-JCSDA-OOPS-UFO-IODA-Apache-2.0.txt``.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from . import varchange as vc
from .bmatrix import BRefusal, bump, gmresr_inverse

#: the MPAS fields a member (MPAS-JEDI's ``ensemble`` stream) provides
MEMBER_FIELDS = ("theta", "qv", "pressure_p", "pressure_base", "surface_pressure", "uReconstructZonal",
                 "uReconstructMeridional")
#: JEDI analysis variable -> WOOF-RDA ``HybridEnsembleB`` key (the humidity is whatever the
#: analysis variable is; ``HybridEnsembleB`` only multiplies by its perturbations)
RDA_KEYS = {vc.UZ: "u", vc.UM: "v", vc.T: "T", vc.SH: "qv", vc.PS: "p_sfc"}


class EnsembleRefusal(BRefusal):
    """An ensemble covariance that cannot be built from what it was given."""


def read_member(path: str | Path, variables: Sequence[str] = vc.ANALYSIS_VARIABLES) -> dict[str, np.ndarray]:
    """One member's analysis variables from an MPAS file (``EnsForCov``/``mpasout``), as
    MPAS-JEDI's State reads them (:func:`.varchange.model_to_analysis`)."""

    from .increment_io import read_fields

    state = vc.model_to_analysis(read_fields(path, MEMBER_FIELDS))
    missing = [v for v in variables if v not in state]
    if missing:
        raise EnsembleRefusal(f"{Path(path).name}: no {missing} for the ensemble")
    return {v: state[v] for v in variables}


def perturbations(members: Sequence[Mapping[str, np.ndarray]],
                  variables: Sequence[str] = vc.ANALYSIS_VARIABLES) -> list[dict[str, np.ndarray]]:
    """``*ens_ -= ens_->ens_mean()``: each member minus the mean (summed in member order, times 1/N)."""

    if len(members) < 2:
        raise EnsembleRefusal("ensemble covariances need at least 2 members")
    fact = 1.0 / float(len(members))
    out = []
    mean = {}
    for v in variables:
        acc = np.zeros_like(np.asarray(members[0][v], dtype=np.float64))
        for m in members:
            acc = acc + np.asarray(m[v], dtype=np.float64)
        mean[v] = acc * fact
    for m in members:
        out.append({v: np.asarray(m[v], dtype=np.float64) - mean[v] for v in variables})
    return out


class NicasLocalization:
    """SABER ``BUMP_NICAS`` with ``multivariate strategy: duplicated`` (the ``bump`` opt-in)."""

    def __init__(self, nicas) -> None:
        """``nicas`` has ``variables`` and ``multiply``; in practice ``woof_bump.DuplicatedNicas``."""
        self.nicas = nicas
        self.variables = tuple(nicas.variables)

    @classmethod
    def from_file(cls, nicas_local: str | Path, variables: Sequence[str] = vc.ANALYSIS_VARIABLES,
                  group: str = "common") -> NicasLocalization:
        return cls(bump().DuplicatedNicas(nicas_local, variables, group))

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.nicas.multiply(dx)


def _slot_members(members) -> tuple[list[list[Mapping[str, np.ndarray]]], bool]:
    """Members as per-slot lists: a 3D member is a mapping, a 4D member a sequence of mappings
    (one per time slot, the same number for every member)."""

    if not members:
        raise EnsembleRefusal("ensemble covariances need at least 2 members")
    four_d = not isinstance(members[0], Mapping)
    out = [list(m) if four_d else [m] for m in members]
    if any(isinstance(m, Mapping) == four_d for m in members):
        raise EnsembleRefusal("members mix 3D states and 4D (per-slot) states")
    if four_d and (not out[0] or any(len(m) != len(out[0]) for m in out)):
        raise EnsembleRefusal(f"4D members need the same, non-zero number of slots; got {[len(m) for m in out]}")
    return out, four_d


class EnsembleB:
    """OOPS ``EnsembleCovariance`` (see the module docstring).  ``members`` are full states
    (analysis variables); ``localization`` has ``multiply`` on increments (None: none).

    For 4DEnVar each member is a sequence of states, one per time slot; B then works on 4D
    increments (:func:`~woof.hex.var.varchange.join_slots` keys, ``variables`` the slot keys):
    the perturbations are taken from each slot's mean (``IncrementSet::ens_mean`` per time), and
    OOPS's ``Localization`` without ``time decay`` sums ``x'_m o dx`` over the slots (in slot
    order), localises the sum once and gives the result to every slot, so

        (B dx)_t = 1/(N-1) sum_m x'_{m,t} o L(sum_s x'_{m,s} o dx_s)."""

    def __init__(self, members: Sequence, localization=None,
                 variables: Sequence[str] = vc.ANALYSIS_VARIABLES, *, inflation: float | None = None) -> None:
        slots, four_d = _slot_members(members)
        self.base_variables = tuple(variables)
        self.n_slots = len(slots[0]) if four_d else None
        ns = len(slots[0])
        self.variables = vc.slot_keys(self.base_variables, ns) if four_d else self.base_variables
        if localization is not None and \
                tuple(getattr(localization, "variables", self.base_variables)) != self.base_variables:
            raise EnsembleRefusal(f"the localisation covers {localization.variables}, the B {self.base_variables}")
        missing = sorted({v for m in slots for st in m for v in self.base_variables if v not in st})
        if missing:
            raise EnsembleRefusal(f"a member lacks {missing}")
        per_slot = [perturbations([m[k] for m in slots], self.base_variables) for k in range(ns)]
        key = (lambda v, k: vc.slot_key(v, k)) if four_d else (lambda v, k: v)
        self.perts = [{key(v, k): per_slot[k][j][v] for k in range(ns) for v in self.base_variables}
                      for j in range(len(slots))]
        if inflation is not None:   # ``inflation value``
            self.perts = [{v: p[v] * float(inflation) for v in self.variables} for p in self.perts]
        self.loc = localization

    @property
    def n_members(self) -> int:
        return len(self.perts)

    def _localize(self, d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.n_slots is None:
            return self.loc.multiply(d)
        acc = vc.slot_of(d, 0)
        for k in range(1, self.n_slots):   # dx[0].axpy(1.0, dx[jt]), in slot order
            part = vc.slot_of(d, k)
            acc = {v: acc[v] + part[v] for v in self.base_variables}
        loc = self.loc.multiply(acc)
        return {vc.slot_key(v, k): loc[v] for k in range(self.n_slots) for v in self.base_variables}

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        dxi = {v: np.asarray(dx[v], dtype=np.float64) for v in self.variables}
        out = {v: np.zeros_like(dxi[v]) for v in self.variables}
        if self.loc is not None:
            for p in self.perts:
                d = self._localize({v: dxi[v] * p[v] for v in self.variables})
                for v in self.variables:
                    out[v] = out[v] + d[v] * p[v]
        else:
            groups = [self.variables] if self.n_slots is None else \
                [self.variables[k * len(self.base_variables):(k + 1) * len(self.base_variables)]
                 for k in range(self.n_slots)]
            for p in self.perts:
                wgt = 0.0
                for g in groups:   # sum over the slots of Increment::dot_product_with, field by field
                    part = 0.0
                    for v in g:
                        part += float(np.dot(dxi[v].ravel(), p[v].ravel()))
                    wgt += part
                for v in self.variables:
                    out[v] = out[v] + wgt * p[v]
        fact = 1.0 / float(self.n_members - 1)
        return {v: out[v] * fact for v in self.variables}

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


class RdaEnsembleB:
    """WOOF-RDA's ``HybridEnsembleB`` as a :class:`~woof.hex.var.bmatrix.HexB` (see the module
    docstring): B = S S^T on the GPU.

    ``mesh_xyz`` is the cells' unit-sphere positions ``(nCells, 3)``
    (:meth:`~woof.hex.var.geometry.HexVarGeometry` ``xyz``); ``members`` full states.  The
    localisation is RDA's: ``n_loc_nodes`` Fibonacci nodes, half-width ``L_h_km`` and ``L_v_levels``
    (``HybridEnsembleB``'s own defaults 320, 1000 km, 6 levels).  The perturbations are RDA's
    (mean by ``np.mean``, scaled by 1/sqrt(N-1)).  ``device`` (default) applies S and S^T through
    CuPy in ``dtype`` (``float32``); ``device=False`` calls ``HybridEnsembleB.forward``/``adjoint``
    themselves (NumPy binary64).

    For 4DEnVar each member is a sequence of states, one per time slot, and B works on 4D
    increments (:func:`~woof.hex.var.varchange.join_slots` keys): one control vector (one set of
    localised weights per member) for the whole window, each slot's increment made with that
    slot's perturbations, S_t v = sum_m x'_{m,t} o (P C v_m), and S^T dx = sum_t S_t^T dx_t."""

    def __init__(self, mesh_xyz: np.ndarray, members: Sequence,
                 variables: Sequence[str] = vc.ANALYSIS_VARIABLES, *, n_loc_nodes: int = 320,
                 L_h_km: float = 1000.0, L_v_levels: float = 6.0, device: bool = True,
                 dtype=np.float32) -> None:
        self.base_variables = tuple(variables)
        unknown = [v for v in self.base_variables if v not in RDA_KEYS]
        if unknown or vc.PS not in self.base_variables or len(self.base_variables) != len(RDA_KEYS):
            raise EnsembleRefusal(f"RdaEnsembleB covers exactly {tuple(RDA_KEYS)}; asked for {self.base_variables}")
        if len(members) < 2:
            raise EnsembleRefusal("ensemble covariances need at least 2 members")
        slots, four_d = _slot_members(members)
        self.n_slots = len(slots[0]) if four_d else None
        ns = len(slots[0])
        self.variables = vc.slot_keys(self.base_variables, ns) if four_d else self.base_variables
        try:
            from woof_rda.engines.global_4dvar.balanced_hybrid_b import HybridEnsembleB
        except Exception as exc:
            raise EnsembleRefusal(f"RdaEnsembleB needs WOOF-RDA ({exc})") from exc
        rda = [[self._to_rda(st) for st in m] for m in slots]
        self.hb = HybridEnsembleB(np.asarray(mesh_xyz, dtype=np.float64), [m[0] for m in rda],
                                  n_loc_nodes=int(n_loc_nodes), L_h_km=float(L_h_km), L_v_levels=float(L_v_levels))
        # the later slots share the localisation; only their perturbations differ
        self.hbs = [self.hb]
        for k in range(1, ns):
            hk = copy.copy(self.hb)
            hk.perts = _rda_perts([m[k] for m in rda])
            self.hbs.append(hk)
        self.n_cells, self.n_levels = self.hb.n_cells, self.hb.n_levels
        self.device = bool(device)
        self.dtype = np.dtype(dtype)
        if self.device:
            self._to_device()

    @property
    def control_size(self) -> int:
        return int(self.hb.control_size)

    # -- the square root ----------------------------------------------------------------------
    def _to_device(self) -> None:
        import cupy as cp

        hb, dt = self.hb, self.dtype
        self._cp = cp
        P = hb.P_loc.tocsr()
        k = np.diff(P.indptr)
        if not (k == k[0]).all():
            raise EnsembleRefusal("RdaEnsembleB: the node-to-cell interpolation has rows of unequal length")
        k = int(k[0])
        self._k = k
        self._idx = cp.asarray(P.indices.reshape(self.n_cells, k).astype(np.int64))
        self._w = cp.asarray(P.data.reshape(self.n_cells, k).astype(dt))
        self._cv = cp.asarray(hb.C_v_sqrt.astype(dt))
        self._ch = cp.asarray(hb.C_h_sqrt.astype(dt))
        # per slot, (M, nz, nC) and (M, nC), in RDA's key order
        self._slot_perts = [{key: cp.asarray(h.perts[key].astype(dt)) for key in RDA_KEYS.values()}
                            for h in self.hbs]
        self._perts = self._slot_perts[0]

    def sqrt(self, v_e: np.ndarray) -> dict[str, np.ndarray]:
        """S: control vector ``(M * nz * n_loc,)`` -> increment (JEDI names, MPAS layout; 4D keys
        with slots)."""
        if not self.device:
            return self._join([self._from_rda(h.forward(v_e)) for h in self.hbs])
        cp, hb = self._cp, self.hb
        v = cp.asarray(np.asarray(v_e).reshape(hb.n_members, self.n_levels, hb.n_loc_nodes), dtype=self.dtype)
        nodes = cp.matmul(cp.matmul(self._cv, v), self._ch.T)                     # (M, nz, n_loc)
        cells = (cp.take(nodes, self._idx, axis=2) * self._w).sum(axis=3)        # (M, nz, nC)
        parts = []
        for perts in self._slot_perts:
            out = {}
            for key in ("u", "v", "T", "qv"):
                out[key] = (cells * perts[key]).sum(axis=0)
            out["p_sfc"] = (cells[:, 0, :] * perts["p_sfc"]).sum(axis=0)
            parts.append(self._from_rda({k: cp.asnumpy(a).astype(np.float64) for k, a in out.items()}))
        return self._join(parts)

    def sqrt_ad(self, dx: Mapping[str, np.ndarray]) -> np.ndarray:
        """S^T: increment -> control vector."""
        rda = [self._to_rda(part) for part in self._split(dx)]
        if not self.device:
            v = self.hbs[0].adjoint(rda[0])
            for h, d in zip(self.hbs[1:], rda[1:]):
                v = v + h.adjoint(d)
            return v
        import cupyx

        cp, hb = self._cp, self.hb
        cells = None
        for perts, part in zip(self._slot_perts, rda):
            d = {k: cp.asarray(a, dtype=self.dtype) for k, a in part.items()}
            c = d["u"][None] * perts["u"]
            for key in ("v", "T", "qv"):
                c = c + d[key][None] * perts[key]
            c[:, 0, :] = c[:, 0, :] + d["p_sfc"][None] * perts["p_sfc"]
            cells = c if cells is None else cells + c
        contrib = cells[:, :, :, None] * self._w                                  # (M, nz, nC, k)
        nodes = cp.zeros((hb.n_members, self.n_levels, hb.n_loc_nodes), dtype=self.dtype)
        for j in range(self._k):
            cupyx.scatter_add(nodes, (slice(None), slice(None), self._idx[:, j]), contrib[:, :, :, j])
        v = cp.matmul(cp.matmul(self._cv.T, nodes), self._ch)
        return cp.asnumpy(v).astype(np.float64).reshape(-1)

    def _split(self, dx: Mapping[str, np.ndarray]) -> list[Mapping[str, np.ndarray]]:
        return [dx] if self.n_slots is None else vc.split_slots(dx, self.n_slots)

    def _join(self, parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return parts[0] if self.n_slots is None else vc.join_slots(parts)

    def _to_rda(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {RDA_KEYS[v]: (np.asarray(dx[v], dtype=np.float64) if v in vc.SURFACE
                              else np.asarray(dx[v], dtype=np.float64).T) for v in self.base_variables}

    def _from_rda(self, out: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {v: (np.asarray(out[RDA_KEYS[v]]) if v in vc.SURFACE else np.asarray(out[RDA_KEYS[v]]).T.copy())
                for v in self.base_variables}

    # -- HexB --------------------------------------------------------------------------------
    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self.sqrt(self.sqrt_ad(dx))

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


def _rda_perts(members: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """``HybridEnsembleB``'s perturbations of RDA-keyed members: centred by ``np.mean``, times
    1/sqrt(N-1)."""

    scale = 1.0 / math.sqrt(float(len(members) - 1))
    out = {}
    for k in RDA_KEYS.values():
        stacked = np.stack([np.asarray(m[k], dtype=np.float64) for m in members], axis=0)
        out[k] = (stacked - np.mean(stacked, axis=0, keepdims=True)) * scale
    return out


def unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Unit-sphere positions ``(n, 3)`` of latitudes and longitudes in radians."""

    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    c = np.cos(lat)
    return np.stack([c * np.cos(lon), c * np.sin(lon), np.sin(lat)], axis=1)


__all__ = ["EnsembleB", "EnsembleRefusal", "MEMBER_FIELDS", "NicasLocalization", "RDA_KEYS", "RdaEnsembleB",
           "perturbations", "read_member", "unit_xyz"]
