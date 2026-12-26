#!/usr/bin/env python3
"""Build the ``sm86`` supplement: sm_86 (Ampere RTX A6000 / RTX 3090) images for the requests the DA lanes record.

The shipped packs hold sm_89, sm_90, sm_100 and sm_120.  On an sm_86 card every request they would serve compiles
through NVRTC at first use: a cold RDA 4dvar spent about 283 s of its model_build there, and the WRF-exact 4D-Var
lanes about 30 s.  This pack holds only sm_86 images, for one exact compiler identity, for the requests recorded from
real runs (``tools/record_sm86_requests.sh``).  It rides the unit-family route (``woof.kernel_aot.UNIT_PACK_FAMILIES``):
same identity, source, option, header-tree and image checks, and it never substitutes another compiler's image.
Nothing else changes: a request it lacks compiles as before, and no arithmetic or option differs from the JIT build
(the images are the same NVRTC compile of the same source, so a run's output is the same bytes).

    python tools/build_sm86_pack.py --recordings rec-*.json --workers 4

Run it in each exact pinned CuPy/NVRTC environment (the compiler identity names the file), with the build capped on a
shared host, e.g. ``systemd-run --user -p MemoryMax=16G``.  It compiles on CPU workers without a CUDA context.
Sources that carry NVIDIA-derived code (``cuda_powf``, an opt-in) are never put in the pack.
Without ``--output`` it writes ``sm86-<compiler digest>.json.xz`` beside the other unit packs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

#: opt-in sources whose images never ship in a default pack (NVIDIA-derived)
OPT_IN_MARKERS = ("cuda_powf",)


def build_hex(args):
    from woof.hex.cuda_backend import aot
    from woof.hex.cuda_backend.aot_build import build
    from woof.hex.kernel_pack import read, write
    identity = aot.compiler_identity()
    rows, skipped = {}, {"unsupported_route": 0, "opt_in": 0}
    for catalog in args.recordings:
        for entry in read(catalog, identity):
            try:
                row = aot.recipe(entry)
            except ValueError:
                skipped["unsupported_route"] += 1
                continue
            if any(marker in row["source"] for marker in OPT_IN_MARKERS):
                skipped["opt_in"] += 1
                continue
            rows.setdefault((row["module_key"], tuple(row["options"]), json.dumps(row["compile_request"], sort_keys=True)),
                            row)
    if not rows:
        raise SystemExit("no recorded request this pack can serve")
    output = args.output or aot.supplement_path(identity)
    result = build(output, entries=list(rows.values()), architectures=aot.EXTRA_ARCHITECTURES, workers=args.workers,
                   base_pack=args.base_pack)
    print(json.dumps(dict(result, output=str(output), skipped=skipped, compiler=identity), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True,
                        help="WOOF_AOT_RECORD catalogs written in this environment")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--hex", action="store_true",
                        help="the hex (MPAS) core's requests, recorded with WOOF_HEX_AOT_RECORD (it has its own "
                             "pack loader and compiler path: RDA's model build compiles through it); writes "
                             "sm86hex-<compiler digest>.json.xz")
    parser.add_argument("--base-pack", type=Path, help="an earlier sm86 pack for this compiler whose images are kept")
    args = parser.parse_args()
    if args.hex:
        return build_hex(args)
    try:
        from tools.build_firstrun_pack import unbindable
    except ImportError:  # run as a path: tools/ itself is on sys.path
        from build_firstrun_pack import unbindable
    from woof import kernel_aot as aot
    from woof.kernel_aot_build import build
    from woof.kernel_pack import read, write
    identity = aot.compiler_identity()
    entries, skipped, snapshots = {}, {"unsupported_route": 0, "unbound_headers": 0, "opt_in": 0}, {}
    for catalog in args.recordings:
        for entry in read(catalog, identity):
            try:
                row = aot.recipe(entry)
            except ValueError:
                skipped["unsupported_route"] += 1
                continue
            if any(marker in row["source"] for marker in OPT_IN_MARKERS):
                skipped["opt_in"] += 1
                continue
            if unbindable(row, snapshots):
                skipped["unbound_headers"] += 1
                continue
            entries[json.dumps(entry, sort_keys=True)] = entry
    if not entries:
        raise SystemExit("no recorded request this pack can serve")
    output = args.output or aot.unit_pack_path("sm86", identity)
    with tempfile.TemporaryDirectory() as work:
        catalog = Path(work) / "catalog.json"
        write(catalog, identity, list(entries.values()))
        result = build(output, [catalog], architectures=aot.EXTRA_ARCHITECTURES, workers=args.workers,
                       base_pack=args.base_pack)
    rows = read(output, identity)
    for row in rows:
        row["effective_compile"]["options"] = aot.portable_options(row["effective_compile"]["options"])
    write(output, identity, rows)
    print(json.dumps(dict(result, output=str(output), skipped=skipped, compiler=identity), sort_keys=True))


if __name__ == "__main__":
    main()
