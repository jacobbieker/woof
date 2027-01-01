"""Reads the records libvdfdump.so writes (tools/ifs_vdf_oracle/vdfdump.F90): a list of calls, each a
dict stage -> {name: array}.  Arrays keep Fortran order (column first) and their lower bounds are dropped
(half-level arrays declared 0:KLEV start at index 0)."""
from __future__ import annotations

import numpy as np

KINDS = {1: np.float64, 2: np.int32, 3: np.int32}


def read(path):
    raw = open(path, "rb").read()
    calls, pos, stage = [], 0, None
    while pos < len(raw):
        name = raw[pos:pos + 32].decode().strip()
        kind, rank = np.frombuffer(raw, np.int32, 2, pos + 32)
        pos += 40
        shape = tuple(np.frombuffer(raw, np.int32, rank, pos))
        pos += 8 * rank
        if kind == 0:
            stage = name[1:]
            if stage == "in":
                calls.append({})
            calls[-1][stage] = {}
            continue
        n = int(np.prod(shape)) if rank else 1
        dt = KINDS[int(kind)]
        a = np.frombuffer(raw, dt, n, pos).copy()
        pos += n * np.dtype(dt).itemsize
        a = a.reshape(shape, order="F") if rank else a[0]
        calls[-1][stage][name] = a
    return calls
