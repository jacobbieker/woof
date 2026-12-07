#!/usr/bin/env python3
# WOOF-OPTIN: gsi_lightning
"""GSI lightning-proxy heating windows for a prepared root (opt-in, LGPL-3.0).

    WOOF_ENABLE_GSI_LIGHTNING=1 python optional/gsi_lightning/tools/lightning_ref_windows.py \\
        --prepared PREPARED_ROOT --flashes 'LI-2-LFL/*.nc' --out WINDOWS \\
        --start 2026-02-09T12:00Z --window-minutes 10 --windows 1

Loads the opt-in through ``woof.optin.load`` (which refuses by name unless
``WOOF_ENABLE_GSI_LIGHTNING=1``) and runs :func:`woof_gsi_lightning.windows.main`.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv=None) -> int:
    from woof import optin

    try:
        optin.load("gsi_lightning")
    except optin.OptInUnavailable as refusal:
        print(f"lightning_ref_windows: {refusal}", file=sys.stderr)
        return 2
    from woof_gsi_lightning import windows

    return windows.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
