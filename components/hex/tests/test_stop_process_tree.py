# SPDX-License-Identifier: Apache-2.0
"""Stopping a child's process group: macOS answers EPERM for a group that holds only exited processes."""
from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest

from woof.hex.moving_run import start_child, stop_process_tree
from woof.proc_identity import group_has_live_member

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")

# The child leaves, in its own group, one process that has exited and is not reaped: that process's parent moves to
# another group, prints its PID and never waits for it.
ZOMBIE_ONLY_GROUP = """
import os, signal, sys, time
read, write = os.pipe()
if os.fork() == 0:
    if os.fork() == 0:
        os._exit(0)
    os.setpgid(0, 0)
    os.write(write, str(os.getpid()).encode())
    os.close(write)
    os.close(1)
    time.sleep(60)
    os._exit(0)
os.close(write)
holder = os.read(read, 32)
signal.signal(signal.SIGTERM, lambda *a: os._exit(143))
print(holder.decode(), flush=True)
time.sleep(60)
"""


def test_a_group_of_exited_processes_stops_cleanly():
    """Breakage: a cancelled run's controller died in clean-up with "Operation not permitted" (macOS)."""
    proc = start_child([sys.executable, "-c", ZOMBIE_ONLY_GROUP], stdout=subprocess.PIPE)
    holder = int(proc.stdout.readline())
    try:
        assert stop_process_tree(proc, grace_seconds=20)["rc"] == 143
    finally:
        os.kill(holder, signal.SIGKILL)
        proc.stdout.close()


def test_a_refusal_with_a_live_member_is_not_hidden(monkeypatch):
    proc = start_child([sys.executable, "-c",
                        "import os, signal, time\n"
                        "signal.signal(signal.SIGTERM, lambda *a: os._exit(143))\n"
                        "if os.fork() == 0:\n"
                        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        "    print(os.getpid(), flush=True)\n"
                        "    os.close(1)\n"
                        "time.sleep(60)\n"], stdout=subprocess.PIPE)
    member = int(proc.stdout.readline())

    def refuse(pgid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "killpg", refuse)
    try:
        with pytest.raises(PermissionError):
            stop_process_tree(proc, grace_seconds=20)
    finally:
        os.kill(member, signal.SIGKILL)
        proc.stdout.close()


# The child exits on SIGTERM; the process it leaves in the group ignores it.
TERM_IGNORING_DESCENDANT = """
import os, signal, sys, time
read, write = os.pipe()
if os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.write(write, str(os.getpid()).encode())
    os.close(write)
    os.close(1)
    time.sleep(60)
    os._exit(0)
os.close(write)
descendant = os.read(read, 32)
signal.signal(signal.SIGTERM, lambda *a: os._exit(143))
print(descendant.decode(), flush=True)
time.sleep(60)
"""


def test_a_descendant_that_ignores_sigterm_is_killed_after_a_normal_exit():
    """Breakage: the child exited at once and the process it started ran on."""
    proc = start_child([sys.executable, "-c", TERM_IGNORING_DESCENDANT], stdout=subprocess.PIPE)
    descendant = int(proc.stdout.readline())
    try:
        result = stop_process_tree(proc, grace_seconds=2)
        assert result["rc"] == 143 and result["killed"]
        assert not group_has_live_member(proc.pid)
    finally:
        try:
            os.kill(descendant, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.stdout.close()
