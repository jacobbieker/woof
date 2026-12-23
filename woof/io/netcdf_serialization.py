"""The one lock every netCDF4/HDF5 session in this process takes.

netCDF4 releases the GIL around HDF5 calls and the shipped HDF5 library
is not thread-safe, so two Python threads inside it at once is a crash,
not a race that merely produces wrong numbers.  :mod:`woof.io.wrfout`
has serialized its own writer sessions on this basis since the async
writer landed; the lock lived there, which meant it protected the writer
against itself and against nothing else.

THE BREAKAGE THIS PREVENTS, measured: a two-domain run with a relocating
1 km child died with SIGSEGV or SIGBUS immediately after
``wrfout_d01_..._12_40_00`` was written, in 3 of 8 full runs, always at
the same point -- the 2400 s relocation.  ``faulthandler`` on the SIGBUS
put the main thread at ``woof/core/rrtmgp.py`` opening
``rfmip-clear-sky-inputs.nc`` inside the RRTMGP state being rebuilt for
the moved child, while a ``gpuwm-wrfout-*`` writer thread sat in
``validate_wrfout_file`` reopening the tape it had just published.  Two
threads inside HDF5, one of them holding a lock the other had never
heard of.  Nine frames on disk out of fourteen, on both the release line
and the lane, so it is neither adaptive- nor relocation-specific: any
netCDF4 read that lands beside a publish can do it.

The rule this module exists to make enforceable: EVERY netCDF4 session
in this process is opened under :data:`NETCDF4_IO_LOCK`.  It lives here
rather than in ``woof.io.wrfout`` so that a reader in
``woof.core`` can take it without importing the writer.
"""
from __future__ import annotations

import contextlib
import subprocess
import threading
import time

#: The process-wide netCDF4/HDF5 session lock.  Re-entrant: what it must
#: guarantee is ONE THREAD in HDF5 at a time, and a thread that already
#: holds it (the async domain writer, the member-column store, the level
#: tapes, each around a whole WrfoutWriter) reaches the writer's own
#: publish check, which takes it too.  A plain Lock there is a hang; a
#: "held" flag passed down is how the next unlocked call gets written.
#:
#: The module-local locks that predated this one (``woof.render``'s
#: history reads, ``woof.earth2_run``'s member checks) ARE this lock now:
#: a lock of its own excludes nobody else.  THE BREAKAGE (3.0.15 E4, a home
#: RTX 5090): rc 139 with no message in an ensemble gate -- the run's main
#: thread in ``validate_wrfout_file`` (runtime.write_case_output) with no
#: lock, beside the member-column writer validating under this one; 7 of
#: 8 reruns of that gate died (SIGSEGV, SIGBUS or SIGABRT).
NETCDF4_IO_LOCK = threading.RLock()


class _DeferredNetCDF4:
    """The ``netCDF4`` module, imported the first time it is used.

    THE BREAKAGE THIS PREVENTS (D-10, 2.8.8 acceptance): netCDF4 has no
    free-threaded build, and importing it switches a free-threaded
    interpreter's lock back on for the rest of the process ("The global
    interpreter lock (GIL) has been enabled to load module
    'netCDF4._netCDF4'").  Six modules imported it at module scope, so a
    preparation hosted in-process by the site's ``engine_prepare.py`` --
    which reads every byte through the Rust route and never opens a
    netCDF4 dataset -- turned the lock on just by importing the parser
    (``woof.downscale``), the domain-artifact reader
    (``woof.wrf_direct``) and the memory estimate (``woof.core.rrtmgp``).

    ``from woof.io.netcdf_serialization import netCDF4`` is the spelling
    for a module that uses netCDF4 on some path: its call sites read
    ``netCDF4.Dataset(...)`` unchanged, and the import happens on the
    first attribute asked for, which is the first real use.
    """

    __slots__ = ()

    def __getattr__(self, name: str):
        import netCDF4 as library

        return getattr(library, name)

    def __repr__(self) -> str:
        return "<netCDF4, imported on first use>"


#: ``netCDF4``, deferred to its first use (:class:`_DeferredNetCDF4`).
netCDF4 = _DeferredNetCDF4()


@contextlib.contextmanager
def netcdf4_session():
    """Hold the process-wide netCDF4 lock for one open/read/close.

    Wrap the whole ``with Dataset(...)`` block, not just the open: HDF5
    is entered again on every variable read, so releasing at the open
    would serialize nothing that matters.
    """
    with NETCDF4_IO_LOCK:
        yield


# ---------------------------------------------------------------------------
# processes started beside a write
# ---------------------------------------------------------------------------
# HDF5 holds an flock on a file while it is open for writing.  A process started by another thread in that time
# has a copy of the descriptor until it runs its own program, and the lock lasts as long as any copy: the file is
# written and closed, and opening it still fails with "[Errno -101] NetCDF: HDF error".
# THE BREAKAGE (22 Dec 2026): with threads starting short processes, 42 of 369 files on Linux and 34 of 641 on
# macOS could not be opened right after they were written; all read 0.2 s later.  Two guards:
# :func:`start_process` keeps a start out of this process's netCDF sessions, and :func:`open_written` waits for a
# lock that another process still holds.

#: The longest a process start waits for a netCDF session to end.  Bounded, because a session may itself wait for
#: the starter (a frame written under the lock fetches a device array, whose kernel the starter is building).
#: A start that goes ahead early is covered by open_written.
START_WAIT_S = 0.5
#: The longest :func:`open_written` waits for another process to let go of a file.
OPEN_WAIT_S = 5.0
#: netCDF-C's NC_EHDFERR, which a held lock and a damaged file both give.
_HDF_ERROR = -101


class StillLocked(OSError):
    """A file another process kept locked for the whole wait: no evidence that the file is damaged."""


def start_process(*args, **kwargs) -> subprocess.Popen:
    """``subprocess.Popen``, started between this process's netCDF sessions; the lock is not held while it runs."""
    held = NETCDF4_IO_LOCK.acquire(timeout=START_WAIT_S)
    try:
        return subprocess.Popen(*args, **kwargs)
    finally:
        if held:
            NETCDF4_IO_LOCK.release()


def run_process(*args, input=None, capture_output=False, timeout=None, check=False, **kwargs):
    """``subprocess.run`` on :func:`start_process`."""
    if input is not None:
        kwargs["stdin"] = subprocess.PIPE
    if capture_output:
        kwargs["stdout"] = kwargs["stderr"] = subprocess.PIPE
    with start_process(*args, **kwargs) as process:
        try:
            out, err = process.communicate(input, timeout=timeout)
        except BaseException:
            process.kill()
            process.wait()
            raise
    if check and process.returncode:
        raise subprocess.CalledProcessError(process.returncode, process.args, output=out, stderr=err)
    return subprocess.CompletedProcess(process.args, process.returncode, out, err)


def _write_locked(path) -> bool:
    """Whether a descriptor somewhere still holds HDF5's write lock on ``path``."""
    try:
        import fcntl
    except ImportError:
        return False
    try:
        with open(path, "rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


def open_written(path, *args, wait_s: float = OPEN_WAIT_S, **kwargs):
    """``netCDF4.Dataset(path)`` for reading a file this run has just written.

    Waits, at most ``wait_s``, only while the file is locked, and then names the file and the wait.  A file that is not locked and does not open is
    damaged: its error is raised at once."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            return netCDF4.Dataset(path, *args, **kwargs)
        except OSError as error:
            if error.errno != _HDF_ERROR:
                raise
            if not _write_locked(path):
                break
            if time.monotonic() >= deadline:
                raise StillLocked(
                    error.errno,
                    f"{path} is still locked by another process after {wait_s:g} s, so HDF5 will not open it. The "
                    "file itself may be fine: open it again once that process has ended") from error
        time.sleep(0.01)
    # Not locked now; the lock may have gone between the open and the look at it, so this open decides.
    return netCDF4.Dataset(path, *args, **kwargs)
