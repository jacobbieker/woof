"""A response dropped while its thread is inside the connection pool gives its connection back.

THE BREAKAGE THIS PREVENTS: ``StreamedResponse.__del__`` takes the pool's lock, so one delivered to a thread
already holding it waited for itself. Found by reading; no run has been seen to hang."""
from __future__ import annotations

import sys
import threading

import pytest

from woof import probe_connections as pc


class _Connection:
    closed = False

    def close(self):
        self.closed = True


class _ReadResponse:
    status, reason, headers, will_close = 200, "OK", {}, False

    def isclosed(self):
        return True

    def close(self):
        pass


def _drop_inside(name, call, step, monkeypatch):
    """Run ``call`` and drop a finished response before the ``step``th instruction of ``name``."""
    monkeypatch.setattr(pc, "_idle", {})
    # its own lock of the same kind: a thread this test catches waiting leaves it held
    monkeypatch.setattr(pc, "_lock", type(pc._lock)())
    key, late = ("http", "host", 80), _Connection()
    pc._give_back(key, _Connection())
    held = {"response": pc.StreamedResponse("u", key, late, _ReadResponse())}
    seen, delivered = [0], []

    def trace(frame, event, arg):
        if frame.f_code.co_name != name:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            if seen[0] == step:
                delivered.append(True)
                held.clear()
            seen[0] += 1
        return trace

    def run():
        sys.settrace(trace)
        try:
            call(key)
        finally:
            sys.settrace(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), f"the finaliser waited for the lock its thread holds (instruction {step})"
    if delivered:
        pooled = [connection for _, connection in pc._idle.get(key, [])]
        assert late in pooled or late.closed, f"the connection was lost (instruction {step})"
    return bool(delivered)


@pytest.mark.parametrize("name, call", [
    ("_give_back", lambda key: pc._give_back(key, _Connection())),
    ("close_idle", lambda key: pc.close_idle()),
])
def test_a_response_dropped_inside_the_pool(name, call, monkeypatch):
    step = 0
    while _drop_inside(name, call, step, monkeypatch):
        step += 1
    assert step > 0, f"{name} was never traced"
