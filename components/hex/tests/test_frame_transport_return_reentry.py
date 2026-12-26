"""A lease returned by a finaliser that lands on the return thread itself still reaches the rank.

THE BREAKAGE THIS PREVENTS: the return loop copied and then cleared its queue under a re-entrant lock, so a lease
queued between the two was never sent, and one queued just before the wait was not sent until the next. Found by
reading; no run has been seen to lose one."""
from __future__ import annotations

import socket
import sys
import threading

from woof.hex import frame_transport as ft


def _return_one_more_at(step):
    """Return lease 1 while the return thread itself returns lease 2 before its ``step``th instruction."""
    seen, delivered, sent = [0], [], set()
    holder = {}
    here, there = socket.socketpair()
    there.settimeout(5)

    def trace(frame, event, arg):
        if frame.f_code.co_name != "_return_loop":
            return None
        frame.f_trace_opcodes = True
        if event == "opcode" and "receiver" in holder:
            if seen[0] == step:
                delivered.append(True)
                holder["receiver"].give_back(2)
            seen[0] += 1
        return trace

    threading.settrace(trace)
    try:
        receiver = ft.DataReceiver(here, rank=1, shared=True)
    finally:
        threading.settrace(None)
    try:
        holder["receiver"] = receiver
        receiver.give_back(1)
        while not {1} | ({2} if delivered else set()) <= sent:
            try:
                sent |= set(ft._recv_message(there)[0][1])
            except TimeoutError:
                raise AssertionError(f"lease not sent (instruction {step}): got {sorted(sent)}") from None
    finally:
        receiver.close()
        there.close()
    return bool(delivered)


def test_a_lease_returned_on_the_return_thread_is_sent():
    step = 0
    while _return_one_more_at(step):
        step += 1
    assert step > 0, "the return loop was never traced"
