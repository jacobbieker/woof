"""Helpers the E3SM coupler oracles share: the draws their inputs are built
from, and the fixture readers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def uniform(rng, low: float, high: float, n) -> np.ndarray:
    """Uniform draws built from ``rng.random`` with separate numpy operations:
    ``Generator.uniform`` and ``normal`` are C code a compiler may contract
    into fused multiply-adds (clang does on arm64), so their words differ
    between machines; ``random`` is exact and numpy's ufuncs round each
    operation."""
    return (rng.random(n) * (high - low)) + low


def load_cases(directory: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """``(case -> name -> array, aborts)`` of ``oracle-r8.npz``."""
    with np.load(directory / "oracle-r8.npz") as z:
        arrays = {k: z[k] for k in z.files}
    outputs: dict[str, dict[str, np.ndarray]] = {}
    for key, value in arrays.items():
        case, _, name = key.partition("/")
        outputs.setdefault(case, {})[name] = value
    aborts = json.loads((directory / "aborts.json").read_text(encoding="utf-8"))
    return outputs, aborts


def load_calls(directory: Path) -> tuple[dict[str, list[np.ndarray]], dict]:
    """``(case -> one array per call, aborts)``; the aborts are the Fortran's
    stderr lines."""
    data = np.load(directory / "oracle-r8.npz")
    outputs: dict[str, list[np.ndarray]] = {}
    for key in sorted(data.files, key=lambda k: (k.split("/")[0], int(k.split("/call")[1]))):
        outputs.setdefault(key.split("/")[0], []).append(data[key])
    aborts = json.loads((directory / "aborts.json").read_text(encoding="utf-8"))
    return outputs, aborts


def word_mismatches(a: np.ndarray, b: np.ndarray) -> int:
    """Words that differ as bit patterns (so -0.0 != 0.0)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype.itemsize != b.dtype.itemsize:
        return int(max(a.size, b.size))
    word = np.dtype(f"u{a.dtype.itemsize}")
    return int(np.count_nonzero(a.view(word) != b.view(word)))
