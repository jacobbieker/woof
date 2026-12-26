# WOOF-OPTIN: noahmp-v5
"""Read, write and compare the Noah-MP v5.0 oracle's NoahmpIO dumps (gen_io.py's format; UCAR's terms).

    python dump.py compare A.dump B.dump     every member, word for word; exit 1 on any difference
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

DTYPE = {0: np.int32, 1: np.float32, 2: np.float64, 3: np.int32}


class Member:
    __slots__ = ("name", "kind", "lb", "value", "clen")

    def __init__(self, name, kind, lb, value, clen=0):
        self.name, self.kind, self.lb, self.value, self.clen = name, kind, lb, value, clen


def read(path) -> dict[str, Member]:
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    data = path.read_bytes()
    if path.suffix == ".gz":
        import gzip
        data = gzip.decompress(data)
    pos, out = 0, {}
    while pos < len(data):
        (nlen,) = struct.unpack_from("<I", data, pos)
        pos += 4
        name = data[pos:pos + nlen].decode()
        pos += nlen
        kind, rank = struct.unpack_from("<bb", data, pos)
        pos += 2
        lb = list(struct.unpack_from(f"<{rank}i", data, pos)) if rank else []
        pos += 4 * rank
        ext = list(struct.unpack_from(f"<{rank}i", data, pos)) if rank else []
        pos += 4 * rank
        clen = 0
        if kind == 4:
            (clen,) = struct.unpack_from("<i", data, pos)
            pos += 4
            value = data[pos:pos + clen]
            pos += clen
        else:
            dt = np.dtype(DTYPE[kind])
            count = int(np.prod(ext)) if rank else 1
            value = np.frombuffer(data, dtype=dt, count=count, offset=pos).copy()
            pos += count * dt.itemsize
            if rank:
                value = value.reshape(ext, order="F")
            else:
                value = value[0]
        out[name] = Member(name, kind, lb, value, clen)
    return out


def write(path, members: dict[str, Member]):
    chunks = []
    for m in members.values():
        value = m.value
        rank = 0 if m.kind == 4 or np.ndim(value) == 0 else np.ndim(value)
        chunks.append(struct.pack("<I", len(m.name)) + m.name.encode() + struct.pack("<bb", m.kind, rank))
        if rank:
            chunks.append(struct.pack(f"<{rank}i", *m.lb) + struct.pack(f"<{rank}i", *np.shape(value)))
        if m.kind == 4:
            raw = value if isinstance(value, bytes) else str(value).encode()
            chunks.append(struct.pack("<i", len(raw)) + raw)
        else:
            arr = np.asarray(value, dtype=DTYPE[m.kind])
            chunks.append(arr.tobytes(order="F"))
    Path(path).write_bytes(b"".join(chunks))


def zero_sign_only(x: "Member", y: "Member") -> int:
    """Words that differ only as +0.0 against -0.0 (gfortran -O3 leaves the sign of MAX/MIN of a signed-zero
    pair to instruction selection: MAX_EXPR is commutative in GCC and maxss returns its second operand on a tie,
    so the same source line gives +0 at one call site and -0 at another)."""
    if x.kind not in (1, 2):
        return 0
    xv, yv = np.asarray(x.value), np.asarray(y.value)
    bits = np.uint32 if x.kind == 1 else np.uint64
    differ = xv.view(bits) != yv.view(bits)
    return int((differ & (xv == 0) & (yv == 0)).sum())


def compare(a: dict, b: dict, *, skip=(), zero_sign=True) -> dict[str, tuple]:
    """Members whose words differ: name -> (differing words, total words, first differing index).

    With ``zero_sign`` (the default) a word that is +0.0 in one and -0.0 in the other is not counted here;
    :func:`zero_signs` counts those."""
    out = {}
    for name in sorted(set(a) | set(b)):
        if name in skip:
            continue
        if name not in a or name not in b:
            out[name] = ("missing", 0, None)
            continue
        x, y = a[name], b[name]
        if x.kind == 4:
            if x.value.rstrip(b" \0") != y.value.rstrip(b" \0"):
                out[name] = (1, 1, 0)
            continue
        xv = np.asarray(x.value).view(np.uint32 if x.kind != 2 else np.uint64)
        yv = np.asarray(y.value).view(np.uint32 if y.kind != 2 else np.uint64)
        if xv.shape != yv.shape or list(x.lb) != list(y.lb):
            out[name] = ("shape", xv.shape, yv.shape)
            continue
        differ = xv != yv
        if zero_sign and x.kind in (1, 2):
            differ &= ~((np.asarray(x.value) == 0) & (np.asarray(y.value) == 0))
        diff = np.flatnonzero(differ.ravel(order="F"))
        if diff.size:
            out[name] = (int(diff.size), int(xv.size), int(diff[0]))
    return out


def zero_signs(a: dict, b: dict) -> dict[str, int]:
    out = {}
    for name in sorted(set(a) & set(b)):
        n = zero_sign_only(a[name], b[name])
        if n:
            out[name] = n
    return out


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        result = compare(read(sys.argv[2]), read(sys.argv[3]))
        for name, (n, total, first) in result.items():
            print(f"{name}: {n} of {total} words differ (first at {first})")
        print(f"{len(result)} members differ")
        sys.exit(1 if result else 0)
