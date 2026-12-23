"""A process started beside a netCDF write must not leave the finished file unreadable (woof.io.netcdf_serialization)."""
import fcntl
import os
import subprocess
import sys
import threading
import time

import netCDF4
import numpy as np
import pytest

from woof.io import netcdf_serialization as ns

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="HDF5's lock is an flock")


def _write(path):
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("x", 200)
        d.createVariable("v", "f8", ("x",))[:] = np.arange(200.0)


def _held(path, seconds):
    """A child that holds the writer's descriptor, and so HDF5's lock, for ``seconds`` after the file is closed."""
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("x", 200)
        d.createVariable("v", "f8", ("x",))[:] = np.arange(200.0)
        return subprocess.Popen(["sleep", str(seconds)], close_fds=False)


def test_a_finished_file_opens_while_a_child_still_holds_its_lock(tmp_path):
    path = tmp_path / "held.nc"
    child = _held(path, 1.0)
    try:
        with pytest.raises(OSError) as error:
            netCDF4.Dataset(path)
        assert error.value.errno == ns._HDF_ERROR
        with ns.open_written(path) as d:
            assert d["v"][:].sum() == np.arange(200.0).sum()
    finally:
        child.wait()


def test_the_wrfout_check_waits_too(tmp_path):
    from woof.io.wrfout import _validation_reader
    path = tmp_path / "held.nc"
    child = _held(path, 0.5)
    try:
        reader, _ = _validation_reader(path)
        reader(path).close()
    finally:
        child.wait()


def test_a_frame_that_stays_locked_is_not_swept_aside(tmp_path, monkeypatch):
    from woof.io import wrfout
    frame = tmp_path / "wrfout_d01_2026-12-20_00:00:00"
    _write(frame)                                # no completion attribute: unlocked, the sweep moves it
    monkeypatch.setitem(ns.open_written.__kwdefaults__, "wait_s", 0.2)
    with open(frame, "rb") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.warns(RuntimeWarning, match="left in place, not checked.*still locked"):
            assert wrfout.quarantine_orphan_wrfouts(tmp_path) == ()
        assert frame.exists()
    assert len(wrfout.quarantine_orphan_wrfouts(tmp_path)) == 1 and not frame.exists()


def test_a_damaged_file_is_refused_at_once_and_a_lock_not_waited_for_without_end(tmp_path):
    path = tmp_path / "cut.nc"
    _write(path)
    os.truncate(path, path.stat().st_size // 2)
    began = time.monotonic()
    with pytest.raises(OSError):
        ns.open_written(path, wait_s=30.0)
    assert time.monotonic() - began < 5.0
    whole = tmp_path / "locked.nc"
    _write(whole)
    with open(whole, "rb") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(ns.StillLocked, match=r"locked\.nc is still locked by another process after 0\.2 s") as error:
            ns.open_written(whole, wait_s=0.2)
        assert error.value.errno == ns._HDF_ERROR
    with pytest.raises(FileNotFoundError):
        ns.open_written(tmp_path / "absent.nc")


def test_a_start_waits_for_a_netcdf_session_but_never_without_end(monkeypatch):
    started, entered, leave = [], threading.Event(), threading.Event()

    def session():
        with ns.NETCDF4_IO_LOCK:
            entered.set()
            leave.wait(30)

    def start():
        ns.start_process([sys.executable, "-c", ""]).wait()
        started.append(time.monotonic())

    holder = threading.Thread(target=session)
    holder.start()
    entered.wait()
    try:
        starter = threading.Thread(target=start)
        starter.start()
        time.sleep(0.3)
        assert not started                       # the session is still open
        leave.set()
        starter.join(30)
        assert started
        holder.join(30)
        # a session that waits for the starter: the start goes ahead after START_WAIT_S
        monkeypatch.setattr(ns, "START_WAIT_S", 0.2)
        entered.clear(), leave.clear()
        holder = threading.Thread(target=session)
        holder.start()
        entered.wait()
        start()
        assert len(started) == 2
    finally:
        leave.set()
        holder.join(30)


def test_the_lock_is_free_while_the_process_runs():
    process = ns.start_process(["sleep", "0.5"])
    taken = []

    def take():
        if ns.NETCDF4_IO_LOCK.acquire(timeout=0.2):
            taken.append(process.poll())
            ns.NETCDF4_IO_LOCK.release()

    other = threading.Thread(target=take)
    other.start(), other.join()
    assert taken == [None]                       # taken, and the process still ran
    process.wait()


def test_run_process_is_subprocess_run():
    echo = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read()); sys.exit(3)"]
    done = ns.run_process(echo, input="a", capture_output=True, text=True)
    assert (done.returncode, done.stdout, done.stderr) == (3, "a", "")
    with pytest.raises(subprocess.CalledProcessError):
        ns.run_process(echo, input="a", capture_output=True, text=True, check=True)
    with pytest.raises(subprocess.TimeoutExpired):
        ns.run_process(["sleep", "30"], timeout=0.1)


def test_the_hex_route_shares_the_one_lock():
    from woof.hex.netcdf_lock import NETCDF
    assert NETCDF is ns.NETCDF4_IO_LOCK
