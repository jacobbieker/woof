"""A shared frame's lease goes back exactly once when one buffer finaliser runs inside the other.

THE BREAKAGE THIS PREVENTS: the two finalisers of one frame counted under a plain lock, so one delivered to a
thread already inside the other waited for itself. Found by reading; no run has been seen to hang here."""
from __future__ import annotations

import sys
import threading

from woof.hex import frame_transport as ft


def _mapped_frame(returned):
    """A two-segment shared frame on a bare receiver: the two arrays that keep its lease out."""
    receiver = object.__new__(ft.DataReceiver)
    receiver.rank, receiver.shared, receiver.failure, receiver._closing = 1, True, None, False
    receiver._condition = threading.Condition()
    receiver._segments = {ident: ft.Segment(ident, 4096) for ident in (0, 1)}
    receiver._frames, receiver._active_leases, receiver.history = {}, {7}, []
    receiver.give_back = returned.append
    fields = {name: (ident, 0, "float32", (4,), (4,)) for ident, name in enumerate("ab")}
    ack = ft.FrameAck(rank=1, frame=0, kind="capture", lease=7, order=["a", "b"], shared=True, fields=fields)
    frame = ft.RankFrame(ack, receiver)
    receiver._map_frame(frame, ack)
    return receiver, {name: frame.field(name).result() for name in "ab"}


def _free_b_inside_a(step):
    """Drop array ``a``, and drop ``b`` before the ``step``th instruction of ``a``'s finaliser."""
    returned, seen, delivered = [], [0], []
    receiver, arrays = _mapped_frame(returned)

    def trace(frame, event, arg):
        if frame.f_code.co_name != "gone":
            return None
        frame.f_trace_opcodes = True
        if event == "opcode":
            if seen[0] == step:
                delivered.append(True)
                del arrays["b"]
            seen[0] += 1
        return trace

    def run():
        sys.settrace(trace)
        try:
            del arrays["a"]
        finally:
            sys.settrace(None)
        arrays.pop("b", None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), f"the finaliser inside another waited for it (instruction {step})"
    assert returned == [7] and not receiver._active_leases, (step, returned)
    return bool(delivered)


def test_a_frame_finaliser_inside_another_returns_the_lease_once():
    step = 0
    while _free_b_inside_a(step):
        step += 1
    assert step > 0, "the finaliser was never traced"
