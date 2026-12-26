# SPDX-License-Identifier: Apache-2.0
"""The CUDA text of a woof.ad source: its ``#ifdef __WOOF_METAL__`` branches removed.

The AD headers carry Metal-only branches (the float64 atomic scatter's refusal,
code 2 in the reverse sweeps) that NVRTC never sees.  The pins that record what a
CUDA proof ran on (``woof/ad/regional/PROVEN.json``, the surface twins'
``FORWARD_SHA256``, the radiation step twin's header digest) hash this text, so a
Metal-only edit leaves them, and the CUDA kernels, as proven; any other edit
changes the digest as before.  A file with no Metal branch hashes as its bytes."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

__all__ = ["cuda_view", "cuda_sha256"]

_METAL = "#ifdef__WOOF_METAL__"


def cuda_view(text: str) -> str:
    """``text`` with each ``#ifdef __WOOF_METAL__`` block's Metal branch and its
    directives removed, its ``#else`` branch kept; every other line as it is."""
    if "__WOOF_METAL__" not in text:
        return text
    out, stack = [], []          # per open #if: [is a Metal block, in its #else]
    for line in text.splitlines(keepends=True):
        d = line.strip()
        if re.match(r"#\s*if", d):
            stack.append([d.replace(" ", "").replace("\t", "") == _METAL, False])
            if stack[-1][0]:
                continue
        elif re.match(r"#\s*else", d) and stack and stack[-1][0]:
            stack[-1][1] = True
            continue
        elif re.match(r"#\s*endif", d) and stack:
            if stack.pop()[0]:
                continue
        if any(metal and not in_else for metal, in_else in stack):
            continue
        out.append(line)
    return "".join(out)


def cuda_sha256(path: Path) -> str:
    """sha256 of a file's CUDA text (its bytes when it has no Metal branch)."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return hashlib.sha256(raw).hexdigest()
    view = cuda_view(text)
    return hashlib.sha256(raw if view == text else view.encode("utf-8")).hexdigest()
