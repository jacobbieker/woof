#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage the externalized Thompson tables into a development checkout.

    python tools/stage_dev_tables.py [--from DIR] [--copy]

``freezeH2O.dat`` (243 MiB) is externalized: neither git nor the
recast-woof-data wheel carries it, so a fresh checkout's package table root
(``recast-woof-data/woof_data/data/thompson/tables``) lacks it.  Since
upstream 1.2.0, ``woof run`` with mp_physics = 28 stages the tables into the
user table root on first use, and tests that point HOME at a temporary
directory (tests/test_mp28_runtime_reachability.py) therefore need the
package root to hold it: their downloads are blocked by design.

This links (or with ``--copy`` copies) each externalized table from ``--from``
(default ``~/.woof/tables/thompson``, where ``woof fetch-tables`` stages them)
into the package root after checking its SHA-256 against the root's
MANIFEST.sha256.  A table missing from ``--from`` is reported with the command
that stages it.  The staged files are git-ignored; never commit them.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "recast-woof-data" / "woof_data" / "data" / "thompson" / "tables"
EXTERNALIZED = ("freezeH2O.dat",)


def _pins() -> dict[str, str]:
    pins = {}
    for line in (TABLES / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition(" *")
        if name:
            pins[name] = digest
    return pins


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="source", type=Path, default=Path.home() / ".woof" / "tables" / "thompson",
                    help="directory holding the staged tables (default ~/.woof/tables/thompson)")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlinking")
    args = ap.parse_args(argv)
    pins = _pins()
    status = 0
    for name in EXTERNALIZED:
        target = TABLES / name
        if target.exists() and _sha256(target) == pins[name]:
            print(f"{name}: already staged at {target}")
            continue
        source = args.source / name
        if not source.is_file():
            print(f"{name}: not in {args.source}; stage it first with `woof fetch-tables` "
                  f"(or `woof fetch-tables --from DIR` offline)", file=sys.stderr)
            status = 1
            continue
        if _sha256(source) != pins[name]:
            print(f"{name}: {source} does not match the pinned SHA-256 {pins[name][:12]}...; refusing",
                  file=sys.stderr)
            status = 1
            continue
        if target.is_symlink() or target.exists():
            target.unlink()
        if args.copy:
            shutil.copyfile(source, target)
        else:
            target.symlink_to(source.resolve())
        print(f"{name}: staged {'copy' if args.copy else 'link'} {target} <- {source}")
    return status


if __name__ == "__main__":
    sys.exit(main())
