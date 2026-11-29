"""Shared per-case mismatch report used by the oracle ``measure`` helpers."""

from __future__ import annotations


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
