"""WRF surface analysis nudging (grid_fdda = 1, grid_sfdda = 1) on hex cell columns.

The arithmetic is woof's WRF SFDDAGD code, compiled from its own files:

* ``woof/spectral_nudging/surface.cu`` ``sfc_density`` (the observation-distance
  weight) and ``sfc_tendencies`` (the 10 m wind roughness correction, the
  saturation cap on the humidity analysis and the four tendencies);
* ``woof/spectral_nudging/surface_forecast.cu`` ``sf_clock`` (time
  interpolation, the fgdt / fgdtzero cadence and the end ramp).

WRF's operator reads neighbouring points to average mass values onto the C
grid's u and v points.  Hex's winds are at the cell centres, so
:func:`cell_source` gives each of those reads its own cell (``0.5 (x + x)`` is
``x`` exactly) and drops the grid's edge exclusions; every other expression is
the WRF file's.  The mesh supplies what remains:

* the PBL weight of each level from the column's PBL height (``sf_pack``'s rule);
* one smoothing pass of the distance weight over each cell's neighbours
  (SMTHER's XNU = 0.5 on the mesh), leaving lateral-boundary cells alone.

The surface analyses are files on the run's mesh, one at the start and one
every ``sgfdda_interval_m``, carrying ``xtime``, ``u10``, ``v10``, ``th2m``
(or ``th2``), ``q2`` over ``nCells`` and optionally ``odis`` (km to the nearest
observation; absent means an observation is at every cell, weight 1).

Off (the default, grid_sfdda = 0) imports and allocates nothing.  FASDAS
(grid_sfdda = 2) needs Noah's evaporation coupling and is refused.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parents[1] / "spectral_nudging"
_START = 'extern "C" __global__ void sfc_tendencies('
_END = "// PXLSM:492-504."
#: (WRF text, cell text, occurrences) inside sfc_tendencies.
_CELL_EDITS = (("    if(i>=nx-1 || j>=ny-1) return;\n", "", 1), ("c-1", "c", 3), ("c-nx", "c", 3),
               ("if(i>0)", "if(1)", 2), ("if(j>0)", "if(1)", 2))
_MODULES: dict[Any, Any] = {}


def cell_source(source: str) -> str:
    """surface.cu with ``sfc_tendencies`` reading each cell where the C grid reads a neighbour."""
    head, mark, rest = source.partition(_START)
    body, end, tail = rest.partition(_END)
    if not mark or not end:
        raise RuntimeError("woof/spectral_nudging/surface.cu changed layout; update woof.hex.sfdda")
    for old, new, count in _CELL_EDITS:
        if body.count(old) != count:
            raise RuntimeError(f"woof/spectral_nudging/surface.cu changed: {old!r} occurs {body.count(old)} "
                               f"times in sfc_tendencies, not {count}; update woof.hex.sfdda")
        body = body.replace(old, new)
    return head + mark + body + end + tail


def surface_source(strict):
    """surface.cu and its NVRTC options, as woof.spectral_nudging.surface_gpu compiles them."""
    source = (_HERE / "surface.cu").read_text()
    if strict:
        header = _HERE.parent / "core" / "kernels" / "glibc_flt32.cuh"
        source = "#define SURFACE_FDDA_STRICT\n" + header.read_text() + source
        return source, ("--std=c++17", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true")
    return source, ("--std=c++17",)


def kernels():
    import cupy as cp
    from woof.certify.kernel_manifest import record_module
    from woof.spectral_nudging.surface_gpu import _strict

    strict = _strict(None)
    key = (cp.cuda.Device().id, strict)
    if key not in _MODULES:
        source, options = surface_source(strict)
        source = cell_source(source)
        module = cp.RawModule(code=source, options=options)
        record_module("woof.hex.sfdda:surface", source=source, options=options, module=module)
        clock = (_HERE / "surface_forecast.cu").read_text()
        options = ("--std=c++17", "--fmad=false") if strict else ("--std=c++17",)
        second = cp.RawModule(code=clock, options=options)
        record_module("woof.hex.sfdda:clock", source=clock, options=options, module=second)
        _MODULES[key] = {"density": module.get_function("sfc_density"),
                         "tendencies": module.get_function("sfc_tendencies"),
                         "clock": second.get_function("sf_clock")}
    return _MODULES[key]


def pbl_weights(height, pblh):
    """``wpbl`` [level, cell]: 0 in the PBL, 0.1 one level above it, 1 higher (``sf_pack``).

    ``height`` is the float32 interface height above ground [level + 1, cell]."""
    import cupy as cp

    nz = height.shape[0] - 1
    inside = (pblh[None] >= height[:-1]) & (pblh[None] < height[1:])
    kpbl = cp.where(inside.any(axis=0), inside.argmax(axis=0) + 1, 1)
    level = cp.arange(1, nz + 1, dtype=cp.int32)[:, None]
    return cp.where(level <= kpbl[None], cp.float32(0.),
                    cp.where(level == kpbl[None] + 1, cp.float32(.1), cp.float32(1.)))


@dataclass(frozen=True)
class SurfaceFrame:
    path: Path
    valid_time: str
    offset_seconds: float
    sha256: str


def surface_frames(paths: Sequence[str | Path], *, start_time: str) -> list[SurfaceFrame]:
    """Each surface analysis's valid time, as seconds after the run's initial time, in order."""
    from netCDF4 import Dataset

    from .fdda_nudging import HexNudgingRefusal, _xtime

    start = datetime.strptime(str(start_time).replace("T", "_"), "%Y-%m-%d_%H:%M:%S")
    frames = []
    for raw in paths:
        path = Path(raw).expanduser().resolve(strict=True)
        with Dataset(path) as d:
            missing = [name for name in ("xtime", "u10", "v10", "q2") if name not in d.variables]
            if "th2m" not in d.variables and "th2" not in d.variables:
                missing.append("th2m")
            if missing:
                raise HexNudgingRefusal("HEX_SFDDA_ANALYSIS_FIELDS", f"{path} lacks {missing}")
            valid = _xtime(d)
        offset = (datetime.strptime(valid, "%Y-%m-%d_%H:%M:%S") - start).total_seconds()
        frames.append(SurfaceFrame(path, valid, float(offset), hashlib.sha256(path.read_bytes()).hexdigest()))
    return sorted(frames, key=lambda frame: frame.offset_seconds)


def check_frames(config, frames: Sequence[SurfaceFrame], *, run_seconds: float, dt: float) -> None:
    """Frames at 0, interval, 2 interval, ... covering the surface window."""
    from .fdda_nudging import HexNudgingRefusal

    interval = float(config.sgfdda_interval_m) * 60.0
    if abs(interval / dt - round(interval / dt)) > 1e-9:
        raise HexNudgingRefusal("HEX_SFDDA_INTERVAL_DT",
                                f"sgfdda_interval_m = {config.sgfdda_interval_m} is not a whole number of "
                                f"{dt:g} s steps")
    if not config.sgfdda_end_h > 0:
        raise HexNudgingRefusal("HEX_SFDDA_WINDOW", "sgfdda_end_h must be positive")
    ramp = abs(float(config.dtramp_min)) * 60.0 if config.if_ramping else 0.0
    need = min(float(run_seconds), float(config.sgfdda_end_h) * 3600.0 + ramp)
    if len(frames) < 2 or frames[-1].offset_seconds < need or any(
            not math.isclose(f.offset_seconds, i * interval, abs_tol=1e-6) for i, f in enumerate(frames)):
        raise HexNudgingRefusal(
            "HEX_SFDDA_ANALYSIS_CLOCK",
            f"surface analyses are needed at the start and every sgfdda_interval_m = {config.sgfdda_interval_m} "
            f"min up to {need:g} s; got {[f.offset_seconds for f in frames]} s")


def smoothed(weight: np.ndarray, mesh) -> np.ndarray:
    """One SMTHER pass (XNU = 0.5) over the mesh neighbours, then WRF's clamp to [0, 1]."""
    a = mesh.arrays
    n = weight.size
    out = weight.copy()
    if "cellsOnCell" in a:
        neighbours = np.asarray(a["cellsOnCell"])[:n]
        count = np.asarray(a["nEdgesOnCell"])[:n]
        inner = np.ones(n, dtype=bool)
        if "bdyMaskCell" in a:
            inner = np.asarray(a["bdyMaskCell"])[:n] == 0
        for c in np.flatnonzero(inner):
            near = neighbours[c, :count[c]]
            near = near[(near >= 0) & (near < n)]
            if near.size == count[c]:
                average = np.float32(np.sum(weight[near], dtype=np.float32) / np.float32(near.size))
                out[c] = weight[c] + np.float32(.5) * (average - weight[c])
    return np.clip(out, np.float32(0.), np.float32(1.))


class HexSurfaceNudging:
    """SFDDAGD tendencies on the real cells; :class:`woof.hex.fdda_nudging.HexNudging` adds and couples them."""

    def __init__(self, config, *, frames: Sequence[SurfaceFrame], mesh, zgrid, dt: float, run_seconds: float,
                 mask):
        import cupy as cp

        check_frames(config, frames, run_seconds=run_seconds, dt=dt)
        self.config, self.frames, self.mesh, self.dt = config, list(frames), mesh, float(dt)
        z = np.asarray(zgrid, dtype=np.float32)
        self.nz = int(z.shape[0]) - 1
        self.n = int(mesh.n_cells)
        z = z[:, :self.n]
        self.kernels = kernels()
        self.height = cp.asarray(np.ascontiguousarray(z - z[:1]))
        self.ht = cp.asarray(np.ascontiguousarray(z[0]))
        self.middle = cp.asarray(np.ascontiguousarray(np.float32(.5) * (z[:-1] + z[1:])))
        self.mask = cp.ascontiguousarray(mask[..., :self.n].reshape(-1))
        wzfac = np.ones((4, self.nz), np.float32)
        for row, suffix in enumerate(("uv", "uv", "t", "q")):
            if getattr(config, "if_zfac_" + suffix):
                kz = getattr(config, "k_zfac_" + suffix)
                wzfac[row, :min(kz, self.nz)] = 0
                if kz < self.nz:
                    wzfac[row, kz] = .1
        self.wzfac = cp.asarray(wzfac)
        records = [self._read(frame) for frame in self.frames]
        self.analyses = [cp.asarray(row) for row, _ in records]
        self.densities = [self._density(odis) for _, odis in records]
        self.offsets = cp.asarray([f.offset_seconds for f in self.frames[:-1]], dtype=cp.float64)
        self.clock = cp.zeros(1, dtype=cp.float64)
        self.factors = cp.zeros(2, dtype=cp.float32)
        self.control = cp.zeros(3, dtype=cp.int32)
        self.output = cp.zeros((4, self.nz, self.n), dtype=cp.float32)
        self.held = cp.zeros_like(self.output)
        self._unused = cp.zeros(self.n, dtype=cp.float32)
        self.calls = 0

    def _read(self, frame):
        from netCDF4 import Dataset

        from .fdda_nudging import HexNudgingRefusal

        rows = []
        with Dataset(frame.path) as d:
            def cells(name):
                variable = d[name]
                index = tuple(0 if dim == "Time" else slice(None) for dim in variable.dimensions)
                value = np.ascontiguousarray(np.ma.filled(variable[index], np.nan), dtype=np.float32)
                if value.shape != (self.n,) or not np.all(np.isfinite(value)):
                    raise HexNudgingRefusal(
                        "HEX_SFDDA_ANALYSIS_MESH",
                        f"{frame.path.name}:{name} must be finite over this mesh's {self.n} cells")
                return value
            rows = [cells("u10"), cells("v10"), cells("th2m" if "th2m" in d.variables else "th2"), cells("q2")]
            odis = cells("odis") if "odis" in d.variables else np.zeros(self.n, dtype=np.float32)
        return np.stack(rows), odis

    def _density(self, odis):
        import cupy as cp

        raw = cp.zeros((2, self.n), dtype=cp.float32)
        words = cp.asarray(odis)
        # The weight depends on odis / rinblw; dx cancels and is nominal.
        self.kernels["density"](((self.n + 127) // 128,), (128,), (
            words, words, raw, np.int32(self.n), np.int32(1), np.float32(1000.), np.float32(self.config.rinblw)))
        return cp.asarray(smoothed(cp.asnumpy(raw[0]), self.mesh))

    def tendencies(self, *, time_seconds: float, theta, qv, u, v, pressure, pblh, znt, regime):
        """[4, level, real cell] tendencies of u, v, theta, qv for the step starting at ``time_seconds``.

        ``theta`` is dry potential temperature and ``pressure`` the full
        pressure; every argument is [level, cell] or [cell] float32 and may
        carry padding columns past the mesh."""
        import cupy as cp

        cfg = self.config
        n, nz = self.n, self.nz

        def real(value):
            return cp.ascontiguousarray(value[..., :n], dtype=cp.float32)

        self.clock[0] = float(time_seconds)
        self.kernels["clock"]((1,), (1,), (
            self.clock, self.factors, self.control, self.offsets, np.int32(len(self.frames) - 1),
            np.float64(self.dt), np.float32(cfg.sgfdda_interval_m), np.float32(cfg.sgfdda_end_h),
            np.float32(cfg.gfdda_end_h or 0), np.int32(cfg.if_ramping), np.float32(cfg.dtramp_min),
            np.int32(cfg.cadence_steps(self.dt)), np.int32(cfg.fgdtzero)))
        recalculate, clear, slot = (int(x) for x in cp.asnumpy(self.control))
        self.calls += 1
        if recalculate:
            theta, qv, u, v, pressure = (real(a) for a in (theta, qv, u, v, pressure))
            pblh, znt, regime = (real(a) for a in (pblh, znt, regime))
            temperature = cp.ascontiguousarray(
                theta * cp.power(pressure / cp.float32(100000.), cp.float32(287.) / cp.float32(1004.5)))
            wpbl = cp.ascontiguousarray(cp.broadcast_to(pbl_weights(self.height, pblh), (4, nz, n)))
            density = cp.ascontiguousarray(cp.stack([self.densities[slot], self.densities[slot + 1]]))
            self.kernels["tendencies"](((n + 127) // 128,), (128,), (
                u, v, theta, temperature, qv, pressure, self.middle, self.ht, regime, znt,
                self.analyses[slot], self.analyses[slot + 1], density, wpbl, self.wzfac, self.output,
                self._unused, self._unused, np.int32(n), np.int32(1), np.int32(nz), np.int32(0), self.factors,
                np.float32(cfg.guv_sfc), np.float32(cfg.gt_sfc), np.float32(cfg.gq_sfc)))
            self.held[...] = self.output * self.mask
        elif clear:
            self.held.fill(0)
        return self.held

    def receipt(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "controls": {key: getattr(cfg, key) for key in (
                "guv_sfc", "gt_sfc", "gq_sfc", "rinblw", "sgfdda_interval_m", "sgfdda_end_h")},
            "analyses": [{"path": str(f.path), "valid_time": f.valid_time, "offset_seconds": f.offset_seconds,
                          "sha256": f.sha256} for f in self.frames],
            "kernels": "woof/spectral_nudging surface.cu (sfc_density, sfc_tendencies on cells), "
                       "surface_forecast.cu (sf_clock)",
            "calls": self.calls,
        }
