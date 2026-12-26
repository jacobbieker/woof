"""Shared pieces of the oracle modules: the per-case mismatch report, the word
comparison and the fixture reader."""

from __future__ import annotations

import numpy as np


def measure_report(cases, run_gpu, mismatch, reference, *, runs=None, over="want") -> dict[str, dict[str, int]]:
    """Per case and field, ``mismatch(got, want)`` of the GPU output against ``reference``.

    ``runs`` skips cases it rejects; ``over`` picks whether the fields come from
    the reference (``"want"``) or from the GPU outputs (``"got"``).
    """
    report: dict[str, dict[str, int]] = {}
    for case in cases:
        if runs is not None and not runs(case):
            continue
        got = run_gpu(case)
        want = reference[case["name"]]
        report[case["name"]] = {name: mismatch(got[name], want[name]) for name in (got if over == "got" else want)}
    return report


def word_mismatches(a: np.ndarray, b: np.ndarray) -> int:
    """Words that differ as bit patterns (so -0.0 != 0.0)."""
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    if a.shape != b.shape or a.dtype.itemsize != b.dtype.itemsize:
        return int(max(a.size, b.size))
    word = np.dtype(f"u{a.dtype.itemsize}")
    return int(np.count_nonzero(a.view(word) != b.view(word)))


def load_by_case(path) -> dict[str, dict[str, np.ndarray]]:
    """An ``.npz`` of ``case/field`` keys as case -> field -> array."""
    with np.load(path) as data:
        out: dict[str, dict[str, np.ndarray]] = {}
        for key in data.files:
            case, field = key.split("/", 1)
            out.setdefault(case, {})[field] = data[key]
    return out
