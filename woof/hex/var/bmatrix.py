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
from types import SimpleNamespace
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


class MpasStaticB:
    """MPAS-JEDI's ``covariance model: MPASstatic`` (``mpas_covariance_interface.F90``
    ``c_mpas_b_mult``/``c_mpas_b_inv_mult``): B multiplies each variable named in
    ``var_scaling`` by its magnitude (a variance) and leaves the others as they are, so B is the
    identity without ``var_scaling`` (the ``3dfgat``/``4dfgat`` ctests).  MPAS-JEDI's B^-1 is a
    copy whatever the scaling (a quirk: then B^-1 B is not the identity); ``mode="exact"`` keeps
    that, ``correct`` (default) divides by the magnitudes."""

    def __init__(self, variables: Sequence[str] = vc.ANALYSIS_VARIABLES, var_scaling: Mapping[str, float] | None = None,
                 *, mode: str = "correct") -> None:
        vc._mode(mode)
        self.variables = tuple(variables)
        self.scaling = {str(k): float(v) for k, v in (var_scaling or {}).items()}
        bad = [k for k, v in self.scaling.items() if not np.isfinite(v) or v <= 0.0]
        if bad:
            raise BRefusal(f"MPASstatic var_scaling: {bad} need a positive magnitude")
        self.mode = mode

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {n: np.asarray(dx[n], dtype=np.float64) * self.scaling[n] if n in self.scaling
                else np.array(dx[n], dtype=np.float64) for n in self.variables}

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.mode == "exact":
            return {n: np.array(dx[n], dtype=np.float64) for n in self.variables}
        return {n: np.asarray(dx[n], dtype=np.float64) / self.scaling[n] if n in self.scaling
                else np.array(dx[n], dtype=np.float64) for n in self.variables}


class RdaB:
    """WOOF-RDA's ``MultiScaleMpasB`` as a :class:`HexB`: B = Sigma S S Sigma per variable, S
    applied on the GPU in float32 on each ``(nCells, nVertLevels)`` field (surface fields as one
    level).  ``stddev`` maps variable -> standard deviation (scalar or array); variables without
    one are taken as unit (``woof hex var`` refuses that: its configs must cover every variable).
    This is the production covariance, not an MPAS-JEDI parity path.

    As RDA builds it, S S is not a correlation: its diagonal is far below one (about 0.008 at
    the storm-scale ``scales`` RDA's 4dvar engine uses), so ``stddev`` is not the background
    error standard deviation it reads as.  Hence two options:

    * ``normalise`` (the default since 2026-12-17; ``{samples: 256, seed: 0}``, or ``False`` for
      the un-normalised Sigma S S Sigma of H3 and H4a): B = Sigma N S S N Sigma with
      N = diag(S S)^-1/2, the diagonal estimated from ``samples`` Rademacher probes z as
      mean((S z)^2) (relative error about sqrt(2 / samples) per point).  ``stddev`` is then the
      standard deviation.
    * ``synoptic`` (``{weight: 0.5, dx_km: 25.0, topology: auto}``, needs ``normalise``; ``weight``
      is a number or a mapping variable -> number, unnamed variables taking 0.5): adds
      RDA's 240 km synoptic block (``SynopticCoarseB`` on a regional mesh,
      ``SphericalSynopticCoarseB`` on a global or high-latitude one, chosen as RDA's
      ``SynopticPlusConvControlTransform`` does), each block normalised on its own:
      B = Sigma ((1 - w) N S S N + w M P P^T M) Sigma, w per variable.

    ``reference=True`` runs the same covariance on NumPy with
    ``woof_rda...rdab_reference`` (no CuPy, no card), for checking words; it has
    no synoptic block.  Nothing selects it by itself.
    """

    def __init__(self, init_nc: str | Path, variables: Sequence[str] = vc.ANALYSIS_VARIABLES, *,
                 stddev: Mapping[str, np.ndarray | float] | None = None,
                 normalise: bool | Mapping | None = True, synoptic: Mapping | None = None,
                 reference: bool = False, **b_kwargs) -> None:
        norm = _rda_normalise_options(normalise)
        syn = _rda_synoptic_options(synoptic)
        if syn is not None and norm is None:
            raise BRefusal("covariance: synoptic needs normalise (the block weights mix correlations)")
        if reference:
            if syn is not None:
                raise BRefusal("RdaB: reference=True has no synoptic block")
            cp, self.geom, filter_class = _rda_reference(init_nc)
        else:
            try:
                from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB
                import cupy as cp
            except Exception as exc:  # ImportError, or CuPy/CUDA missing at import time
                raise BRefusal(f"RdaB needs WOOF-RDA's fast engine and CuPy ({exc})") from exc
            self.geom = MpasGpuGeometry.from_mpas_nc(str(init_nc))
            filter_class = MultiScaleMpasB

        self._cp = cp
        self.variables = tuple(variables)
        self.b = filter_class(self.geom, **b_kwargs)
        # surface fields: the same filter on a one-level column (the vertical sweep is then the
        # identity)
        if reference:
            geom_sfc = SimpleNamespace(**{**vars(self.geom), "nVert": 1})
        else:
            geom_sfc = dataclasses.replace(self.geom, nVert=1)
        self.b_sfc = filter_class(geom_sfc, **b_kwargs)
        self.stddev = {n: np.asarray(v, dtype=np.float64) for n, v in (stddev or {}).items()}
        self.normalise = norm
        self.synoptic = syn
        self._blocks = None
        if norm is not None:
            self._blocks = {}
            for key, geom, b in (("3d", self.geom, self.b), ("sfc", geom_sfc, self.b_sfc)):
                shape = (geom.nCells, geom.nVert)
                blocks = [_RdaBlock(b.apply_sqrt, b.apply_sqrt, shape)]
                if syn is not None:
                    P = _rda_synoptic_block(geom, syn)
                    blocks.append(_RdaBlock(lambda v, P=P: P.fwd(v), P.adj, (P.coarse_size,)))
                for blk in blocks:
                    blk.normalise(cp, shape, norm["samples"], norm["seed"])
                self._blocks[key] = blocks

    def _sqrt(self, field: np.ndarray) -> np.ndarray:
        cp = self._cp
        b = self.b_sfc if field.ndim == 1 else self.b
        x = field[:, None] if field.ndim == 1 else field
        y = cp.asnumpy(b.apply_sqrt(cp.asarray(x, dtype=cp.float32))).astype(np.float64)
        return y[:, 0] if field.ndim == 1 else y

    def _correlation(self, name: str, field: np.ndarray) -> np.ndarray:
        """The normalised correlation sum_blocks w N h h^T N on one field."""
        cp = self._cp
        x = cp.asarray(field[:, None] if field.ndim == 1 else field, dtype=cp.float32)
        y = cp.zeros_like(x)
        blocks = self._blocks["sfc" if field.ndim == 1 else "3d"]
        if self.synoptic is None:
            weights = (1.0,)
        else:
            w = self.synoptic["weight"]
            w = w.get(name, 0.5) if isinstance(w, Mapping) else w
            weights = (1.0 - w, w)
        for blk, w in zip(blocks, weights, strict=True):
            y += np.float32(w) * blk.apply(x)
        y = cp.asnumpy(y).astype(np.float64)
        return y[:, 0] if field.ndim == 1 else y

    def variance(self, surface: bool = False) -> list[np.ndarray]:
        """The estimated diag(h h^T) of each block (normalised B only), ``(nCells, nVert)``."""
        if self._blocks is None:
            raise BRefusal("RdaB.variance: the covariance is not normalised")
        return [self._cp.asnumpy(b.diag) for b in self._blocks["sfc" if surface else "3d"]]

    def multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for n in self.variables:
            s = self.stddev.get(n, 1.0)
            x = np.asarray(dx[n], dtype=np.float64) * s
            out[n] = (self._sqrt(self._sqrt(x)) if self._blocks is None else self._correlation(n, x)) * s
        return out

    def inverse_multiply(self, dx: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return gmresr_inverse(self, dx)


def _rda_reference(init_nc):
    """The array functions, geometry and filter of ``RdaB(reference=True)``."""
    try:
        from woof_rda.engines.fast.rdab_reference import MultiScaleMpasBReference, mpas_reference_geometry
    except ImportError as exc:
        raise BRefusal(f"RdaB needs WOOF-RDA ({exc})") from exc
    host = SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray, zeros=np.zeros, zeros_like=np.zeros_like,
                           max=np.max, sqrt=np.sqrt, maximum=np.maximum, float32=np.float32, float64=np.float64)
    return host, mpas_reference_geometry(str(init_nc)), MultiScaleMpasBReference


class _RdaBlock:
    """One summand N h h^T N of a normalised :class:`RdaB` correlation."""

    def __init__(self, half, half_t, in_shape: tuple[int, ...]) -> None:
        self.half, self.half_t, self.in_shape = half, half_t, in_shape
        self.diag = self.inv_sqrt = None

    def normalise(self, cp, out_shape: tuple[int, ...], samples: int, seed: int) -> None:
        """diag(h h^T) = E[(h z)^2] for Rademacher z (host RNG, so CUDA and Metal draw the same z)."""
        rng = np.random.default_rng(seed)
        acc = cp.zeros(out_shape, dtype=cp.float64)
        for _ in range(samples):
            z = cp.asarray(rng.integers(0, 2, size=self.in_shape).astype(np.float32) * 2.0 - 1.0)
            acc += cp.asarray(self.half(z), dtype=cp.float64) ** 2
        self.diag = acc / samples
        floor = 1.0e-12 * float(cp.max(self.diag))
        self.inv_sqrt = (1.0 / cp.sqrt(cp.maximum(self.diag, floor))).astype(cp.float32)

    def apply(self, x):
        y = self.inv_sqrt * x
        return self.inv_sqrt * self.half(self.half_t(y))


def _rda_normalise_options(value) -> dict | None:
    """``None`` (not given) and ``True`` are the default, normalised with 256 probes; ``False`` is off."""
    if value is False:
        return None
    if value is None or value is True:
        value = {}
    if not isinstance(value, Mapping):
        raise BRefusal("covariance: normalise is true, false or {samples, seed}")
    unknown = sorted(set(value) - {"samples", "seed"})
    if unknown:
        raise BRefusal(f"covariance: normalise: unknown keys {unknown} (samples, seed)")
    samples, seed = value.get("samples", 256), value.get("seed", 0)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise BRefusal("covariance: normalise: samples is an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise BRefusal("covariance: normalise: seed is an integer")
    return {"samples": samples, "seed": seed}


def _rda_synoptic_options(value) -> dict | None:
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, Mapping):
        raise BRefusal("covariance: synoptic is a mapping {weight, dx_km, topology}")
    unknown = sorted(set(value) - {"weight", "dx_km", "topology"})
    if unknown:
        raise BRefusal(f"covariance: synoptic: unknown keys {unknown} (weight, dx_km, topology)")
    weight, dx_km = value.get("weight", 0.5), value.get("dx_km", 25.0)
    topology = value.get("topology", "auto")
    def _ok(w):
        return not isinstance(w, bool) and isinstance(w, (int, float)) and 0.0 <= w <= 1.0

    if isinstance(weight, Mapping):
        if not all(isinstance(k, str) and _ok(w) for k, w in weight.items()):
            raise BRefusal("covariance: synoptic: weight maps variable names to numbers in [0, 1]")
        weight = {k: float(w) for k, w in weight.items()}
    elif not _ok(weight):
        raise BRefusal("covariance: synoptic: weight is a number in [0, 1] or a mapping of them")
    else:
        weight = float(weight)
    if isinstance(dx_km, bool) or not isinstance(dx_km, (int, float)) or dx_km <= 0.0:
        raise BRefusal("covariance: synoptic: dx_km is a positive number")
    if topology not in ("auto", "regional", "spherical"):
        raise BRefusal("covariance: synoptic: topology is auto, regional or spherical")
    return {"weight": weight, "dx_km": float(dx_km), "topology": topology}


def _rda_synoptic_block(geom, opts: Mapping):
    """RDA's synoptic B^1/2 on ``geom``, chosen as ``SynopticPlusConvControlTransform`` chooses it."""
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import SynopticCoarseB
    from woof_rda.engines.fourdvar.global_vr_support import (
        SphericalSynopticCoarseB,
        detect_mesh_topology,
        spans_dateline_or_high_lat,
    )

    topology = opts["topology"]
    if topology == "auto":
        spherical = (detect_mesh_topology(geom).topology == "global_vr"
                     or spans_dateline_or_high_lat(geom.lat_deg, geom.lon_deg))
    else:
        spherical = topology == "spherical"
    if spherical:
        return SphericalSynopticCoarseB(geom, dx_km=opts["dx_km"], corr_km=240.0, use_cupy=True)
    return SynopticCoarseB(geom, dx_km=opts["dx_km"])
