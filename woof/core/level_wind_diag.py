"""Per-level interval-mean wind: ``[output] level_wind_mean = true``.

A history frame holds the wind at its own valid time only.  A reader that
wants the MEAN flow of the interval between two frames on every model
level (a resource assessment, a transport or wake study, a comparison
against an averaging instrument) cannot rebuild it from the frames.  This
diagnostic folds EVERY completed model step into a running window, the
same way :mod:`woof.core.hub_wind_diag` folds ``WSPD_HUB_MEAN``, and
publishes on every mass level (``Time, bottom_top, south_north,
west_east``):

``U_LEVMEAN`` / ``V_LEVMEAN``
    Time mean of the C-grid ``U``/``V`` destaggered to the mass point.
    GRID-relative, like WRF's ``U``/``V``: rotate them to earth-relative
    with ``SINALPHA``/``COSALPHA``
    (``ue = u COSALPHA - v SINALPHA``, ``ve = v COSALPHA + u SINALPHA``).
``W_LEVMEAN``
    Time mean of ``W`` interpolated to the mass level
    (``0.5 (W[k] + W[k+1])``).
``WSPD_LEVMEAN``
    Time mean of the horizontal speed ``sqrt(u^2 + v^2)`` at the mass
    point: the mean of the speed, never the speed of the mean, so
    ``WSPD_LEVMEAN >= sqrt(U_LEVMEAN^2 + V_LEVMEAN^2)`` everywhere.
``LEVMEAN_WINDOW_S``
    How many model seconds the window covers.

The names are not WRF's.  WRF's nearest relatives are different fields:
``do_avgflx_em``'s ``AVGFLX_RUM/RVM/WWM`` (mu-coupled fluxes on the
staggered faces, for offline transport), CLWRF's ``U10MEAN``/``V10MEAN``/
``SPDUV10MEAN`` (10 m only, over the CLWRF interval) and the
``nwp_diagnostics`` ``W_MEAN`` (one column mean of w over eta 0.5-0.8).

THE ARITHMETIC, PINNED (mirrored operation for operation by
:func:`level_wind_np` and :func:`fold_mean_np`; the kernel is compiled
with ``--fmad=false``)::

    u[k] = 0.5 * (U[k, j, i] + U[k, j, i+1])
    v[k] = 0.5 * (V[k, j, i] + V[k, j+1, i])
    w[k] = 0.5 * (W[k, j, i] + W[k+1, j, i])
    s[k] = sqrt(u*u + v*v)

and the window, a TIME-WEIGHTED running mean held in float32::

    first step of a window:  m = x
    every later step:        m = m + (x - m) * a,   a = dt_n / (T_n)

where ``T_n`` is the window length including step ``n`` and ``a`` is
formed in float64 on the host and rounded once to float32.  This is
``sum(x_n dt_n) / sum(dt_n)`` (what ``WSPD_HUB_MEAN`` writes) evaluated
incrementally: the buffer always holds the mean, so a frame reads it
without a division and without a second set of volumes, and an extra
reader of the frame fields (the simulated radar, a trajectory sampler)
cannot disturb it.  Against a float64 sum the float32 running mean
differs by a few ulp of the mean over thousands of steps
(``tests/test_level_wind_diag.py`` grades 2000 steps).

WHEN IT FOLDS, AND WHEN IT RESETS.  Exactly as the hub-height window
(``docs/energy-hindcast/hub-wind.md``, "The window"): folded in the dycore
epilogue of every completed step through
:mod:`woof.core.interval_diagnostics`, restarted immediately after each
history frame is captured.  A frame with no step behind it (the
cold-start frame, the first frame after a resume) reports the
instantaneous values and ``LEVMEAN_WINDOW_S = 0``.

RESTART SEMANTICS (documented, not checkpointed), the hub-wind rule: the
window is output, not model state, and is not written into checkpoints.
A resumed run starts a fresh window at the restart instant, so the first
frame after a resume covers ``(T_restart, T_frame]`` and says so in
``LEVMEAN_WINDOW_S``.  With the restart interval a multiple of the history
interval every window matches an uninterrupted run.

NOT SUPPORTED, AND REFUSED BY NAME (:class:`LevelWindUnsupportedRoad`):
``[tiles]``-streamed domains, ensemble member capture and nest
relocation, the roads the hub-height window refuses for the same reasons.

DEVICE MEMORY.  Four float32 volumes ``(nz, ny, nx)`` per domain; they
are not scratch slots, so the preflight VRAM plan does not price them
(50 levels on 1500 x 1500 is 1.8 GB).  The disk planner
(``history_frame_bytes``) does count them.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np

from woof.io.wrf_output_schema import LEVEL_WIND_MEAN_OUTPUT_FIELDS

DTYPE = np.float32

#: The registry name (:mod:`woof.core.interval_diagnostics`).
DIAGNOSTIC_NAME = "level_wind_mean"

_F05 = DTYPE(0.5)
_THREADS = 256

#: Mode argument of the kernel: start a window (or evaluate an instant),
#: fold one more step.
MODE_START = 0
MODE_FOLD = 1


class LevelWindError(RuntimeError):
    """The per-level wind mean cannot run as configured."""


class LevelWindUnsupportedRoad(LevelWindError):
    """A run road that would bypass the window (streamed, captured, moved)."""


# ---------------------------------------------------------------------------
# The CUDA kernel.  Inline, the hub_wind_diag precedent: one element per
# thread, no local arrays, so it is not a woof/core/kernels/*.cu unit with a
# per-architecture frame row.  Its bytes are pinned by SHA-256 in
# tests/test_level_wind_diag.py.  The Metal facade translates the same
# source (woof.backend.facade.RawModule).
# ---------------------------------------------------------------------------

KERNEL_SOURCE = r"""
extern "C" {

__global__ void level_wind_mean_fold(
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ w,
    const int nz, const int ny, const int nx,
    const float a, const int mode,
    float* mu, float* mv, float* mw, float* ms)
{
    const long long plane = (long long)ny * nx;
    const long long n = (long long)nz * plane;
    const long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n) return;
    const int k = (int)(o / plane);
    const long long c = o - (long long)k * plane;
    const int j = (int)(c / nx);
    const int i = (int)(c - (long long)j * nx);
    const long long urow = ((long long)k * ny + j) * (long long)(nx + 1);
    const long long vlo = ((long long)k * (ny + 1) + j) * (long long)nx;
    const float um = 0.5f * (u[urow + i] + u[urow + i + 1]);
    const float vm = 0.5f * (v[vlo + i] + v[vlo + nx + i]);
    const float wm = 0.5f * (w[o] + w[o + plane]);
    const float s = sqrtf(um * um + vm * vm);
    if (mode == 0) {
        mu[o] = um;
        mv[o] = vm;
        mw[o] = wm;
        ms[o] = s;
    } else {
        mu[o] = mu[o] + (um - mu[o]) * a;
        mv[o] = mv[o] + (vm - mv[o]) * a;
        mw[o] = mw[o] + (wm - mw[o]) * a;
        ms[o] = ms[o] + (s - ms[o]) * a;
    }
}

}
"""

#: NVRTC options: no FMA contraction, so the kernel rounds exactly as the
#: NumPy mirror's separate operators do.
KERNEL_OPTIONS = ("--fmad=false",)

#: SHA-256 of the source, pinned by tests/test_level_wind_diag.py.
KERNEL_SOURCE_SHA256 = hashlib.sha256(KERNEL_SOURCE.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def _kernel(device_id: int):
    """The compiled kernel for one device (CuPy modules are per device)."""
    import cupy as cp

    with cp.cuda.Device(device_id):
        module = cp.RawModule(code=KERNEL_SOURCE, options=KERNEL_OPTIONS)
        return module.get_function("level_wind_mean_fold")


# ---------------------------------------------------------------------------
# NumPy reference (the mirror the kernel is graded against)
# ---------------------------------------------------------------------------

def level_wind_np(u, v, w) -> tuple[np.ndarray, ...]:
    """``(u, v, w, speed)`` at the mass points, each ``(nz, ny, nx)``."""
    u = np.asarray(u, dtype=DTYPE)
    v = np.asarray(v, dtype=DTYPE)
    w = np.asarray(w, dtype=DTYPE)
    um = _F05 * (u[:, :, :-1] + u[:, :, 1:])
    vm = _F05 * (v[:, :-1, :] + v[:, 1:, :])
    wm = _F05 * (w[:-1] + w[1:])
    speed = np.sqrt(um * um + vm * vm)
    return (um.astype(DTYPE), vm.astype(DTYPE), wm.astype(DTYPE),
            speed.astype(DTYPE))


def fold_weight(dt: float, window_s: float) -> np.float32:
    """``a = dt / window_s`` (``window_s`` INCLUDING this step), in float64
    and rounded once to float32: the weight kernel and mirror both use."""
    return DTYPE(float(dt) / float(window_s))


def fold_mean_np(values, means, a, mode) -> None:
    """The kernel's window update on host arrays, in place."""
    a = DTYPE(a)
    for value, mean in zip(values, means):
        if mode == MODE_START:
            mean[...] = value
        else:
            mean[...] = mean + (value - mean) * a


# ---------------------------------------------------------------------------
# The diagnostic
# ---------------------------------------------------------------------------

def _array_module(state):
    if isinstance(state.u, np.ndarray):
        return np
    import cupy as cp
    return cp


class LevelWindMeanDiagnostic:
    """One domain's per-level wind-mean window (module docstring).

    Construct through :func:`attach_level_wind_mean`.
    """

    name = DIAGNOSTIC_NAME

    def __init__(self, *, nz: int, ny: int, nx: int, xp=np,
                 device_id: int | None = None, grid_id: int = 1):
        self.nz, self.ny, self.nx = int(nz), int(ny), int(nx)
        self.xp = xp
        self.device_id = device_id
        self.grid_id = int(grid_id)
        shape = (self.nz, self.ny, self.nx)
        with self._device():
            self.u_mean = xp.zeros(shape, dtype=DTYPE)
            self.v_mean = xp.zeros(shape, dtype=DTYPE)
            self.w_mean = xp.zeros(shape, dtype=DTYPE)
            self.speed_mean = xp.zeros(shape, dtype=DTYPE)
        #: Model seconds folded into the open window, and its step count.
        self.window_s = 0.0
        self.window_steps = 0

    def _device(self):
        if self.xp is np or self.device_id is None:
            from contextlib import nullcontext
            return nullcontext()
        import cupy as cp
        return cp.cuda.Device(self.device_id)

    def _means(self):
        return (self.u_mean, self.v_mean, self.w_mean, self.speed_mean)

    def _compute(self, state, mode: int, a) -> None:
        """One evaluation over the domain, folded by ``mode``."""
        if self.xp is np:
            fold_mean_np(level_wind_np(state.u, state.v, state.w),
                         self._means(), a, mode)
            return
        nz, ny, nx = self.nz, self.ny, self.nx
        want = {"u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx),
                "w": (nz + 1, ny, nx)}
        for label in ("u", "v", "w"):
            array = getattr(state, label)
            if array.dtype != DTYPE or not array.flags.c_contiguous:
                raise LevelWindError(
                    f"level_wind_mean needs contiguous float32 {label}, got "
                    f"{array.dtype} (contiguous={array.flags.c_contiguous})")
            if tuple(array.shape) != want[label]:
                raise LevelWindError(
                    f"level_wind_mean: {label} has shape {array.shape}; this "
                    f"diagnostic was built for {want[label]} on "
                    f"d{self.grid_id:02d}")
        n = nz * ny * nx
        blocks = (n + _THREADS - 1) // _THREADS
        _kernel(int(state.u.device.id))(
            (blocks,), (_THREADS,),
            (state.u, state.v, state.w, np.int32(nz), np.int32(ny),
             np.int32(nx), DTYPE(a), np.int32(mode),
             self.u_mean, self.v_mean, self.w_mean, self.speed_mean))

    # -- the registry protocol ----------------------------------------------

    def on_step(self, state, dt: float) -> None:
        """Fold one completed step of length ``dt`` into the window."""
        with self._device():
            if self.window_steps == 0:
                self._compute(state, MODE_START, DTYPE(1.0))
                self.window_s = float(dt)
            else:
                self.window_s += float(dt)
                self._compute(state, MODE_FOLD,
                              fold_weight(dt, self.window_s))
            self.window_steps += 1

    def history_fields(self, state) -> dict:
        """The frame's fields: the window's means (read-only, repeatable)."""
        if self.window_steps == 0:
            # No step behind this frame (cold start, first frame after a
            # resume, an activating nest): the instant it describes.
            with self._device():
                self._compute(state, MODE_START, DTYPE(1.0))
        fields = {
            "LEVMEAN_WINDOW_S": np.asarray(self.window_s, dtype=DTYPE),
            "U_LEVMEAN": self.u_mean,
            "V_LEVMEAN": self.v_mean,
            "W_LEVMEAN": self.w_mean,
            "WSPD_LEVMEAN": self.speed_mean,
        }
        assert tuple(fields) == LEVEL_WIND_MEAN_OUTPUT_FIELDS
        return fields

    def close_interval(self, state, *, valid_time, output_dir,
                       grid_id: int) -> None:
        """The frame is captured: restart the window (no sidecar)."""
        self.window_s = 0.0
        self.window_steps = 0

    def refuse_publisher(self, reason: str) -> None:
        raise LevelWindUnsupportedRoad(
            f"[output] level_wind_mean is configured on d{self.grid_id:02d}, "
            f"but {reason}.  The window folds every step in the dycore "
            "epilogue and restarts at every history write; this road would "
            "publish frames without it.  Remove level_wind_mean from this "
            "domain's [output], or run it on the resident road.")


def attach_level_wind_mean(state, selection, *, nx: int, ny: int,
                           grid_id: int, streamed: bool = False):
    """Attach the window ``selection`` asks for to ``state`` (or nothing).

    ``selection`` is the domain's resolved
    :class:`woof.io.history_selection.HistorySelection`.  Refuses a
    streamed domain by name.  Returns the attached diagnostic, or ``None``
    when ``level_wind_mean`` is off.
    """
    from woof.core import interval_diagnostics

    if not getattr(selection, "level_wind_mean", False):
        return None
    if streamed or getattr(state, "_streamed_domain", None) is not None:
        raise LevelWindUnsupportedRoad(
            f"[output] level_wind_mean is configured on d{int(grid_id):02d}, "
            "which runs [tiles]-streamed: the step is a tile sweep that never "
            "reaches the dycore epilogue the window folds in, and the frame "
            "is built from the host store.  Run the domain resident (its "
            "own tiles = { mode = \"off\" }) or remove level_wind_mean.")
    existing = interval_diagnostics.get(state, DIAGNOSTIC_NAME)
    if existing is not None:
        return existing
    xp = _array_module(state)
    device_id = None if xp is np else int(state.u.device.id)
    nz = int(state.u.shape[0])
    diagnostic = LevelWindMeanDiagnostic(nz=nz, ny=ny, nx=nx, xp=xp,
                                         device_id=device_id, grid_id=grid_id)
    interval_diagnostics.attach(state, diagnostic)
    return diagnostic


def level_wind_history_shapes(selection, nz: int, ny: int, nx: int
                              ) -> dict[str, tuple]:
    """On-disk shapes the diagnostic adds to a frame (disk pricing)."""
    if not getattr(selection, "level_wind_mean", False):
        return {}
    volume = (int(nz), int(ny), int(nx))
    shapes = {"LEVMEAN_WINDOW_S": ()}
    for name in LEVEL_WIND_MEAN_OUTPUT_FIELDS[1:]:
        shapes[name] = volume
    return shapes


__all__ = [
    "DIAGNOSTIC_NAME",
    "KERNEL_OPTIONS",
    "KERNEL_SOURCE",
    "KERNEL_SOURCE_SHA256",
    "LevelWindError",
    "LevelWindMeanDiagnostic",
    "LevelWindUnsupportedRoad",
    "attach_level_wind_mean",
    "fold_mean_np",
    "fold_weight",
    "level_wind_history_shapes",
    "level_wind_np",
]
