"""Does a text hold code of an opt-in (``optional/`` and the opt-ins under ``tools/``)?

A kernel image in a wheel says nothing of the source it was compiled from, and a
copy without its licence header escapes a search for licences.  So the lines
themselves are compared: every code line of 30 characters or more of an opt-in,
without comments and spaces.  A text holds an opt-in when it has 20 lines of one
of its files, or a fifth of them (and at least five).  C, C++, CUDA, Rust and PTX
are compared, and kernels written as strings in Python; Fortran and plain Python
are not.

The rule (user, 2026-12-27): code copied or transcribed from NVIDIA is an opt-in
and in no wheel or image; WOOF's own kernels compiled by NVIDIA's compiler are
not, and may be in both.
"""
from __future__ import annotations

import functools
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: Where the opt-ins are (deploy/Dockerfile.dockerignore keeps the same out of images).
FOLDERS = ("optional", "tools/glibc239_libm_gpu", "tools/glibc239_libm_proof", "tools/rustwx/crates/glibc239-libm/src",
           "tools/cuda_powf", "tools/cuda_libm64")
CODE = {".cu", ".cuh", ".h", ".hpp", ".rs", ".c", ".cpp", ".inc", ".ptx", ".py"}
#: Arm's own MIT sources, which every wheel may carry, kept beside glibc's.
PERMISSIVE = "SPDX-License-Identifier: MIT"
LINES, SHARE, LEAST = 20, 0.2, 5


def kernel_text(name: str, text: str) -> str:
    """``text``; of a Python file, only the kernels written in it as strings."""
    if not name.endswith(".py"):
        return text
    strings = (a or b for a, b in re.findall(r'"""(.*?)"""|\'\'\'(.*?)\'\'\'', text, flags=re.S))
    return "\n".join(string for string in strings if "__device__" in string or "__global__" in string)


def code_lines(text: str) -> set[str]:
    # in one pass: a "/*" inside a "//" comment opens nothing
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    lines = (re.sub(r"\s+", "", line) for line in text.split("\n"))
    return {line for line in lines if len(line) >= 30 and not line.startswith("#")}


@functools.lru_cache(maxsize=1)
def _known() -> tuple[dict[str, set[str]], dict[str, int]]:
    """``{line: files that hold it}`` and how many such lines each file has."""
    holders, sizes = defaultdict(set), {}
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*")):
            inside = path.relative_to(ROOT)
            if path.suffix not in CODE or {"tests", "oracle"} & set(inside.parts):
                continue
            text = kernel_text(path.name, path.read_text(encoding="utf-8", errors="replace"))
            if not text:
                continue
            if PERMISSIVE in text[:2000]:
                continue
            lines = code_lines(text)
            sizes[inside.as_posix()] = len(lines)
            for line in lines:
                holders[line].add(inside.as_posix())
    if not sizes:
        raise RuntimeError("the opt-ins' sources are not here, so nothing can be compared with them: use a source checkout")
    return holders, sizes


def held_in(text: str) -> str | None:
    """The opt-in file whose code ``text`` holds, or None."""
    holders, sizes = _known()
    shared = Counter(path for line in code_lines(text) for path in holders.get(line, ()))
    for path, count in shared.most_common():
        if count >= LINES or (count >= LEAST and count >= SHARE * sizes[path]):
            return path
    return None
