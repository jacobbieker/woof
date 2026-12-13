#!/usr/bin/env python3
"""Compute the opt-in glibc TEMPO tables on a Linux glibc host (see woof/hex/mpasphys/rrfs/tempo_glibc_tables.py).

    python tools/tempo_glibc_tables.py --out DIR                # every hail-aware / melting combination's input
    python tools/tempo_glibc_tables.py --out DIR --input X.in   # an input a refused macOS run saved

Writes DIR/<sha256 of the input>.f64 (tempo_table_compute's stdout, unchanged) and DIR/<sha256>.json. Copy DIR to
the Mac and set WOOF_TEMPO_GLIBC_TABLES=DIR there. The words are glibc libm's (LGPL-derived): keep them out of
the repository and the wheels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def reference_inputs(tools: dict) -> dict[tuple[bool, bool], bytes]:
    """tempo_table_compute's stdin for each (hailaware, refl10cm_from_melting), as initialize_tempo_tables builds it."""
    from woof.hex.mpasphys.rrfs import framework_init_rrfs as fi
    from woof.hex.mpasphys.rrfs.framework_rrfs import DATA

    constants = {}
    for name, row in json.loads((DATA / 'metadata.json').read_text())['tempo_constants'].items():
        words = np.array(row['words'], np.uint64 if row['dtype'] == 'float64' else np.uint32)
        value = words.view(np.dtype(row['dtype']).newbyteorder('<')).astype(row['dtype'])
        constants[name] = value.reshape(row['shape']) if row['shape'] else value.reshape(())
    out = {}
    for hail in (False, True):
        for melt in (False, True):
            tables = dict(constants)
            parts = [np.array([hail, melt, True], '<i4').tobytes()]
            parts += [np.float32(tables[name]).tobytes() for name in fi.TEMPO_CONSTANT_SCALARS]
            parts += [np.asarray(tables[name], np.float32).tobytes(order='F') for name in fi.TEMPO_CONSTANT_ARRAYS]
            raw = subprocess.run([str(tools['tempo_table_init'])], input=b''.join(parts), check=True,
                                 capture_output=True).stdout
            offset = 0
            for name, dtype, shape in (*fi.TEMPO_DERIVED, *fi.TEMPO_HAIL_BINS, *(fi.TEMPO_RADAR_BINS if melt else ())):
                count = math.prod(shape) if shape else 1
                value = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
                offset += count * value.itemsize
                tables[name] = value.reshape(shape, order='F') if shape else value.reshape(())
            if offset != len(raw):
                raise SystemExit('tempo_table_init wrote words the tables do not hold')
            scalars, f32, f64 = fi.FrameworkInitializationRRFS.TEMPO_COMPUTE_INPUTS
            parts = [np.float32(tables[name]).tobytes() for name in scalars]
            parts += [np.asarray(tables[name], np.float32).tobytes(order='F') for name in f32]
            parts += [np.asarray(tables[name], np.float64).tobytes(order='F') for name in f64]
            out[(hail, melt)] = b''.join(parts)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True, type=Path, help='table directory (WOOF_TEMPO_GLIBC_TABLES on the Mac)')
    parser.add_argument('--input', action='append', type=Path, default=[],
                        help='a saved tempo_table_compute input (<sha256>.in); repeatable')
    args = parser.parse_args(argv)
    libc, version = platform.libc_ver()
    if sys.platform != 'linux' or libc != 'glibc':
        raise SystemExit(f'run this on a Linux glibc host (this is {sys.platform}, libc {libc or "unknown"})')
    from woof.hex.mpasphys.resources_build import default_cache, locate_decoders
    from woof.hex.mpasphys.rrfs.tempo_glibc_tables import write_entry

    tools = locate_decoders(default_cache())
    compute = Path(tools['tempo_table_compute'])
    if args.input:
        inputs = {str(path): path.read_bytes() for path in args.input}
    else:
        inputs = {f'hailaware={h} melt={m}': payload for (h, m), payload in reference_inputs(tools).items()}
    meta = dict(glibc=version, machine=platform.machine(),
                tempo_table_compute_sha256=hashlib.sha256(compute.read_bytes()).hexdigest())
    done = {}
    for label, payload in inputs.items():
        key = hashlib.sha256(payload).hexdigest()
        if key not in done:
            output = subprocess.run([str(compute)], input=payload, check=True, capture_output=True).stdout
            write_entry(args.out, payload, output, **meta)
            done[key] = hashlib.sha256(output).hexdigest()
        print(f'{label}: input {key} -> output {done[key]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
