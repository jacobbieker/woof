"""Fail a wheel above PyPI's file limit right after the build, and warn from 95 % of it.

Usage: python wheel_under_limit.py WHEEL...
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.verify_release_artifacts import PYPI_FILE_CAP_BYTES as LIMIT  # noqa: E402

WARN_FROM = 0.95


def verdict(name: str, size: int, limit: int = LIMIT) -> tuple[bool, str]:
    """(fits, message) of one file."""
    says = f"{name} is {size:,} bytes, {100 * size / limit:.1f} % of PyPI's limit of {limit:,} bytes per file"
    if size > limit:
        return False, f"::error::{says}: {size - limit:,} bytes too many, so PyPI would refuse it"
    if size >= WARN_FROM * limit:
        return True, f"::warning::{says}: only {limit - size:,} bytes left"
    return True, says


def main(paths: list[str]) -> int:
    if not paths:
        raise SystemExit(__doc__)
    fits = True
    for path in map(Path, paths):
        ok, message = verdict(path.name, path.stat().st_size)
        print(message)
        fits &= ok
    return 0 if fits else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
